// CPU checks of the P3 budget guard for engine-direct consumers
// (src/mem/promise_cap_guard.hpp, MC3 slice M3). The guard is coded
// against W10's header (mem::PromiseCapGuard, commit 7f014a60 on the
// guard branch): Status kInstalled/kNoBudget/kAlreadyCapped, and the
// destructor restores SetPromiseCap(0) only if this guard installed
// the cap. Real process ledger, real StateAccounts, no mocks: the
// charge-boundary assertions mirror CapAndAccounts in ledger_test.cpp.
#include "src/mem/promise_cap_guard.hpp"

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>

#include "src/mem/account.hpp"
#include "src/mem/ledger.hpp"

namespace {

using gufo::mem::kPageBytes;
using gufo::mem::ParseStateBudgetBytes;
using gufo::mem::PromiseCapGuard;
using gufo::mem::RegionShape;
using gufo::mem::StateAccount;
using gufo::mem::StateBudgetFromEnv;
using gufo::mem::StateLedger;
using gufo::mem::StateReservation;
using Status = PromiseCapGuard::Status;

// 64 MiB of KV rows: 32 pages at full need (as in ledger_test.cpp).
const RegionShape kKv{.row_bytes = 1 << 10, .rows = 64 * 1024};

void AssertClean() {
  auto& ledger = StateLedger::Process();
  assert(ledger.ChargedBytes() == 0);
  assert(ledger.PromiseCap() == 0);
}

// (1) Inertness: no budget configured -> the guard makes no ledger
// call at all, and charges behave exactly as uncapped today. A guard
// destructor that called SetPromiseCap(0) "to be safe" would fail
// the stand-down test below, not this one; here the point is that
// nothing changes before, during, or after an inert guard's life.
void InertWithoutBudget() {
  AssertClean();
  auto& ledger = StateLedger::Process();
  {
    PromiseCapGuard guard;  // default: nothing installed yet
    assert(guard.status() == Status::kNoBudget);
    assert(!guard.active());
    assert(guard.budget_bytes() == 0);
    assert(ledger.PromiseCap() == 0);
    PromiseCapGuard zero(0);  // explicit zero is "no budget", too
    assert(zero.status() == Status::kNoBudget);
    assert(!zero.active());
    assert(ledger.PromiseCap() == 0);
    {
      StateAccount account(/*margin_tokens=*/1024);
      account.AddRegion(kKv, 1, {});
      // The full 32-page claim succeeds uncapped, as before P3.
      assert(account.Claim(64 * 1024));
      assert(account.charged_bytes() == 32 * kPageBytes);
      assert(ledger.ChargedBytes() == 32 * kPageBytes);
      assert(ledger.PromiseCap() == 0);
      assert(account.SetNeed(0));
      assert(ledger.ChargedBytes() == 0);
    }
    assert(ledger.PromiseCap() == 0);
  }  // Both inert guards destroyed: still no ledger change.
  AssertClean();
}

// (2) Install + charge boundary: with a cap installed via the guard,
// real StateAccount charges succeed up to the cap and the charge that
// would cross it is refused with the need unchanged -- the
// CapAndAccounts assertions of ledger_test.cpp, driven by the guard
// instead of a raw SetPromiseCap.
void InstallChargeBoundary() {
  AssertClean();
  auto& ledger = StateLedger::Process();
  constexpr std::size_t kBudget = 40 * kPageBytes;
  {
    PromiseCapGuard guard(kBudget);
    assert(guard.status() == Status::kInstalled);
    assert(guard.active());
    assert(guard.budget_bytes() == kBudget);
    assert(ledger.PromiseCap() == kBudget);
    {
      StateAccount a, b;
      a.AddRegion(kKv, 1, {});
      b.AddRegion(kKv, 1, {});
      assert(a.Claim(64 * 1024));   // 32 pages
      assert(!b.Claim(32 * 1024));  // 16 more pages: over the cap
      assert(b.need_tokens() == 0);  // refusal leaves the need unchanged
      assert(b.charged_bytes() == 0);
      assert(b.Claim(16 * 1024));  // 8 pages fit, exactly to the cap
      assert(ledger.ChargeableBytes() == 0);
      assert(!b.OnMap(9 * kPageBytes));  // past its need and the cap
      assert(b.OnMap(8 * kPageBytes));   // within its need: no new charge
      // A reservation taken ahead of the session: the claim draws on it.
      assert(a.SetNeed(32 * 1024));
      assert(ledger.ChargeableBytes() == 16 * kPageBytes);
      StateReservation reservation(16 * kPageBytes);
      assert(reservation.ok());
      assert(ledger.ChargeableBytes() == 0);
      assert(!StateReservation(kPageBytes).ok());
      assert(a.Claim(64 * 1024, &reservation));
      assert(reservation.bytes() == 0);
    }  // Accounts destroyed: every charge released.
    assert(ledger.ChargedBytes() == 0);
    // The cap outlives the sessions; only the guard removes it.
    assert(ledger.PromiseCap() == kBudget);
  }  // Guard destroyed.
  AssertClean();
}

// (3) Restore: guard destruction returns PromiseCap() to 0 (and the
// process ledger ends uncharged). Release() is the same restore,
// early and idempotent, and a guard that already released must not
// clear a cap a later owner installed after it.
void RestoreOnDestruction() {
  AssertClean();
  auto& ledger = StateLedger::Process();
  {
    PromiseCapGuard guard(40 * kPageBytes);
    assert(ledger.PromiseCap() == 40 * kPageBytes);
  }
  assert(ledger.PromiseCap() == 0);
  {
    PromiseCapGuard guard(40 * kPageBytes);
    assert(guard.active());
    guard.Release();
    assert(!guard.active());
    assert(ledger.PromiseCap() == 0);
    guard.Release();  // idempotent
    assert(ledger.PromiseCap() == 0);
    // A later owner (serve's SharedStateCap, say) installs its cap
    // after this guard released; the guard's destructor is a no-op.
    ledger.SetPromiseCap(7 * kPageBytes);
  }
  assert(ledger.PromiseCap() == 7 * kPageBytes);
  ledger.SetPromiseCap(0);
  AssertClean();
}

// (4) Stand-down: when a cap is already installed (here a raw
// SetPromiseCap standing in for serve's SharedStateCap), the guard
// reports kAlreadyCapped, does not overwrite the cap, charges are
// governed by the pre-existing cap, and the guard's destruction does
// NOT clear it. A repeated Install on that same stood-down guard
// still returns kAlreadyCapped: it never became active, so the S4
// same-guard no-op (W10R, commit 1236c153) does not apply to it.
// The own-guard case is split out in OwnGuardReinstallIsNoOp below.
void StandsDownWhenCapped() {
  AssertClean();
  auto& ledger = StateLedger::Process();
  constexpr std::size_t kServeCap = 24 * kPageBytes;
  ledger.SetPromiseCap(kServeCap);  // simulate serve's SharedStateCap
  {
    PromiseCapGuard guard(40 * kPageBytes);
    assert(guard.status() == Status::kAlreadyCapped);
    assert(!guard.active());
    assert(guard.budget_bytes() == 40 * kPageBytes);
    assert(ledger.PromiseCap() == kServeCap);  // not overwritten
    {
      StateAccount account;
      account.AddRegion(kKv, 1, {});
      assert(account.Claim(32 * 1024));   // 16 pages: under serve's cap
      assert(!account.Claim(64 * 1024));  // 32 pages: over serve's cap
      assert(account.need_tokens() == 32 * 1024);
    }
    assert(ledger.ChargedBytes() == 0);
    assert(ledger.PromiseCap() == kServeCap);
    // A repeated Install on this stood-down guard still stands down:
    // it never became active, so the S4 same-guard no-op (which only
    // covers a guard that itself installed) does not apply here.
    assert(guard.Install(8 * kPageBytes) == Status::kAlreadyCapped);
    assert(!guard.active());
    assert(ledger.PromiseCap() == kServeCap);  // still not overwritten
  }  // The stood-down guard's destructor must not clear serve's cap.
  assert(ledger.PromiseCap() == kServeCap);
  ledger.SetPromiseCap(0);
  AssertClean();
}

// (4b) Own live guard (S4 reconciliation, W10R commit 1236c153): a
// second Install() on a guard that ITSELF already installed is a
// no-op returning kInstalled -- returning kAlreadyCapped while
// active() is true would misreport ownership and contradict
// status(). The cap value is unchanged, and destruction restores
// PromiseCap() to 0.
void OwnGuardReinstallIsNoOp() {
  AssertClean();
  auto& ledger = StateLedger::Process();
  {
    PromiseCapGuard guard;
    assert(guard.Install(40 * kPageBytes) == Status::kInstalled);
    assert(guard.Install(8 * kPageBytes) == Status::kInstalled);
    assert(guard.status() == Status::kInstalled);
    assert(guard.active());
    assert(guard.budget_bytes() == 40 * kPageBytes);  // unchanged
    assert(ledger.PromiseCap() == 40 * kPageBytes);   // first cap stands
  }  // Guard destroyed: its own cap is restored to 0.
  AssertClean();
}

// (5) Parser: a valid bare-bytes value parses; malformed values are
// named errors (the message names the source channel and the offending
// value); a configured 0 is an error, never a budget.
void Parser() {
  std::string error;
  const auto ok = ParseStateBudgetBytes("4096", "GUFO_STATE_BUDGET_BYTES",
                                        &error);
  assert(ok.has_value() && *ok == 4096);
  const auto big = ParseStateBudgetBytes("24634242088",
                                         "GUFO_STATE_BUDGET_BYTES", &error);
  assert(big.has_value() && *big == 24634242088ull);
  // A successful parse does not touch the error string.
  error = "sentinel";
  assert(ParseStateBudgetBytes("1", "GUFO_STATE_BUDGET_BYTES", &error));
  assert(error == "sentinel");

  // Zero is an error: at the ledger layer zero already means uncapped.
  error.clear();
  assert(!ParseStateBudgetBytes("0", "GUFO_STATE_BUDGET_BYTES", &error));
  assert(error.find("GUFO_STATE_BUDGET_BYTES") != std::string::npos);
  assert(error.find("zero is not a budget") != std::string::npos);
  assert(!ParseStateBudgetBytes("00", "GUFO_STATE_BUDGET_BYTES", &error));

  // Malformed: named error carrying source, value, and the grammar.
  error.clear();
  assert(!ParseStateBudgetBytes("12GiB", "GUFO_STATE_BUDGET_BYTES", &error));
  assert(error.find("GUFO_STATE_BUDGET_BYTES") != std::string::npos);
  assert(error.find("'12GiB'") != std::string::npos);
  assert(error.find("not a bare byte count") != std::string::npos);
  assert(error.find("positive bare byte count") != std::string::npos);
  for (const char* bad :
       {"", "-4096", "+4096", " 4096", "4096 ", "4_096", "0x1000", "ten"}) {
    assert(!ParseStateBudgetBytes(bad, "GUFO_STATE_BUDGET_BYTES", &error));
  }
  error.clear();
  assert(!ParseStateBudgetBytes("", "GUFO_STATE_BUDGET_BYTES", &error));
  assert(error.find("it is empty") != std::string::npos);
  error.clear();
  assert(!ParseStateBudgetBytes("99999999999999999999999999",
                                "GUFO_STATE_BUDGET_BYTES", &error));
  assert(error.find("overflows") != std::string::npos);
  // A null error pointer is tolerated on both paths.
  assert(ParseStateBudgetBytes("7", "GUFO_STATE_BUDGET_BYTES", nullptr));
  assert(!ParseStateBudgetBytes("x", "GUFO_STATE_BUDGET_BYTES", nullptr));
}

// (5, env channel) GUFO_STATE_BUDGET_BYTES: unset/empty is no budget
// (not an error), a bare count installs through InstallFromEnv, and a
// malformed or zero value is a named error that installs nothing.
void EnvChannel() {
#ifdef _WIN32
  return;  // setenv/unsetenv are POSIX; the parser is covered above.
#else
  AssertClean();
  auto& ledger = StateLedger::Process();
  const std::string name(gufo::mem::kStateBudgetEnv);
  assert(name == "GUFO_STATE_BUDGET_BYTES");
  std::optional<std::size_t> budget;
  std::string error;
  unsetenv(name.c_str());
  assert(StateBudgetFromEnv(&budget, &error));
  assert(!budget.has_value());
  assert(setenv(name.c_str(), "", 1) == 0);
  assert(StateBudgetFromEnv(&budget, &error));
  assert(!budget.has_value());
  assert(setenv(name.c_str(), "12345", 1) == 0);
  assert(StateBudgetFromEnv(&budget, &error));
  assert(budget.has_value() && *budget == 12345);
  assert(setenv(name.c_str(), "0", 1) == 0);
  error.clear();
  assert(!StateBudgetFromEnv(&budget, &error));
  assert(error.find("GUFO_STATE_BUDGET_BYTES") != std::string::npos);
  assert(error.find("'0'") != std::string::npos);
  assert(setenv(name.c_str(), "ten", 1) == 0);
  assert(!StateBudgetFromEnv(&budget, &error));

  // InstallFromEnv with a real budget: installs, restores on death.
  const std::string value = std::to_string(40 * kPageBytes);
  assert(setenv(name.c_str(), value.c_str(), 1) == 0);
  {
    PromiseCapGuard guard;
    Status status = Status::kNoBudget;
    std::string env_error;
    assert(guard.InstallFromEnv(&env_error, &status));
    assert(status == Status::kInstalled);
    assert(ledger.PromiseCap() == 40 * kPageBytes);
  }
  assert(ledger.PromiseCap() == 0);
  // InstallFromEnv with a malformed value: false, nothing installed,
  // the caller's status is left as it was.
  assert(setenv(name.c_str(), "bogus", 1) == 0);
  {
    PromiseCapGuard guard;
    Status status = Status::kNoBudget;
    std::string env_error;
    assert(!guard.InstallFromEnv(&env_error, &status));
    assert(status == Status::kNoBudget);
    assert(!guard.active());
    assert(env_error.find("bogus") != std::string::npos);
    assert(ledger.PromiseCap() == 0);
  }
  unsetenv(name.c_str());
  AssertClean();
#endif
}

// (6) Refusal message content. W10's guard header exposes no message
// formatter -- the design's refusal text (W7 section 5.2) is composed
// at the session-creation layer from exactly four numbers: the
// requested bytes, the budget (PromiseCap), the charged total
// (ChargedBytes), and the remainder (ChargeableBytes). This test pins
// those inputs at the moment of refusal, so the message built from
// them names the true numbers; the parser's error messages, which the
// header does expose, are content-asserted in Parser() above.
void RefusalNumbers() {
  AssertClean();
  auto& ledger = StateLedger::Process();
  constexpr std::size_t kBudget = 40 * kPageBytes;
  constexpr std::size_t kRequested = 16 * kPageBytes;
  {
    PromiseCapGuard guard(kBudget);
    assert(guard.status() == Status::kInstalled);
    StateAccount a, b;
    a.AddRegion(kKv, 1, {});
    b.AddRegion(kKv, 1, {});
    assert(a.Claim(64 * 1024));    // charges 32 pages
    assert(!b.Claim(32 * 1024));   // requests kRequested more: refused
    // The numbers the refusal message must name, at refusal time:
    assert(ledger.PromiseCap() == kBudget);             // budget
    assert(ledger.ChargedBytes() == 32 * kPageBytes);   // charged
    assert(ledger.ChargeableBytes() == 8 * kPageBytes); // remaining
    assert(ledger.ChargedBytes() + ledger.ChargeableBytes() == kBudget);
    assert(kRequested > ledger.ChargeableBytes());  // why it was refused
    assert(b.need_tokens() == 0);  // the refusal changed nothing
  }
  AssertClean();
}

}  // namespace

int main() {
  InertWithoutBudget();
  InstallChargeBoundary();
  RestoreOnDestruction();
  StandsDownWhenCapped();
  OwnGuardReinstallIsNoOp();
  Parser();
  EnvChannel();
  RefusalNumbers();
  AssertClean();
  std::puts("mem_budget_guard_test: ok");
  return 0;
}
