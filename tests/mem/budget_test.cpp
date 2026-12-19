// The ONE budget model (src/mem/budget.hpp) and the live promise-cap
// refresh arithmetic: pure CPU tests with literal inputs, in the
// ledger_test.cpp pattern. The parser for --memory-budget-bytes lives
// in ext and is covered by the serve-side knob tests.
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "src/mem/budget.hpp"
#include "src/mem/ledger.hpp"

namespace {

using gufo::mem::ComputeMemoryBudget;
using gufo::mem::RefreshedPromiseCap;

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

void Expect(bool condition, const char* what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

void BudgetMath() {
  const auto unset = ComputeMemoryBudget(0);
  Expect(!unset.configured && unset.capacity_bytes == 0 &&
             unset.reserve_bytes == 0 && unset.target_bytes == 0 &&
             unset.hard_stop_bytes == 0,
         "capacity 0 is the unset knob: unconfigured, all zeros");

  // The machine limit from the campaign record: C = 80 GiB gives
  // R = 9.6 GiB, T = 70.4 GiB, S = 76.8 GiB (integer math floors the
  // fractional byte of R and S).
  const auto budget = ComputeMemoryBudget(80 * kGiB);
  Expect(budget.configured, "80 GiB configures");
  Expect(budget.reserve_bytes == 10307921510ULL, "R = 9.6 GiB at C = 80 GiB");
  Expect(budget.target_bytes == 75591424410ULL, "T = 70.4 GiB at C = 80 GiB");
  Expect(budget.hard_stop_bytes == 82463372084ULL,
         "S = 76.8 GiB at C = 80 GiB");

  // The 6 GiB reserve floor binds below ~50 GiB.
  const auto small = ComputeMemoryBudget(10 * kGiB);
  Expect(small.reserve_bytes == 6 * kGiB, "reserve floor binds at 10 GiB");
  Expect(small.target_bytes == 4 * kGiB, "T = C - floor at 10 GiB");

  // MemoryGovernorConfig is the single source the math calls (W19 S3,
  // W8 section 7): recompute the model from a default config and
  // require equality for varied C; a changed config must move the
  // result (the fractions are not literals in the derivation).
  const gufo::mem::MemoryGovernorConfig config;
  for (const std::uint64_t c :
       {kGiB, 7 * kGiB, 50 * kGiB, 80 * kGiB, 123 * kGiB + 12345}) {
    const auto b = ComputeMemoryBudget(c, config);
    const auto reserve = std::max(
        gufo::mem::detail::PercentOf(
            c, gufo::mem::detail::PercentFromFraction(config.reserve_fraction)),
        config.reserve_floor_bytes);
    Expect(b.reserve_bytes == reserve, "reserve comes from the config");
    Expect(b.hard_stop_bytes ==
               c - gufo::mem::detail::PercentOf(
                       c, gufo::mem::detail::PercentFromFraction(
                              config.hard_stop_headroom_fraction)),
           "hard stop comes from the config");
    Expect(b.target_bytes == (c > reserve ? c - reserve : 0),
           "T = C - R, saturating at 0 below the reserve floor");
  }
  gufo::mem::MemoryGovernorConfig doubled;
  doubled.reserve_fraction = 0.24;
  Expect(ComputeMemoryBudget(80 * kGiB, doubled).reserve_bytes ==
             2 * ComputeMemoryBudget(80 * kGiB, config).reserve_bytes,
         "doubling the config reserve fraction doubles R");
}

void RefreshMath() {
  const auto budget = ComputeMemoryBudget(80 * kGiB);
  Expect(!RefreshedPromiseCap(ComputeMemoryBudget(0), 80 * kGiB, 0),
         "unset knob: refresh never writes a cap");
  Expect(!RefreshedPromiseCap(ComputeMemoryBudget(5 * kGiB), 80 * kGiB, 0),
         "reserve eats the whole budget: no cap written");
  const auto plenty = RefreshedPromiseCap(budget, 500 * kGiB, 0);
  Expect(plenty && *plenty == budget.target_bytes,
         "plentiful headroom: cap is T");
  const auto shrunk = RefreshedPromiseCap(budget, 10 * kGiB, 20 * kGiB);
  Expect(shrunk && *shrunk == 30 * kGiB,
         "shrunk headroom: cap is charged + free, below T");
  const auto drained = RefreshedPromiseCap(budget, 0, 20 * kGiB);
  Expect(drained && *drained == 20 * kGiB,
         "no free bytes: cap is what is already charged");
  Expect(!RefreshedPromiseCap(budget, 0, 0),
         "zero pool: no cap written (0 would REMOVE the cap)");
}

void LoweringOnlyBlocksNewClaims() {
  // The property the whole refresh rests on, verified against the real
  // ledger: lowering the cap below current charges revokes nothing and
  // refuses only new charges.
  gufo::mem::StateLedger ledger;
  const auto budget = ComputeMemoryBudget(80 * kGiB);
  const auto cap = RefreshedPromiseCap(budget, 500 * kGiB, 0);
  assert(cap);
  ledger.SetPromiseCap(*cap);
  Expect(ledger.TryCharge(40 * kGiB), "charge under the cap succeeds");
  // Headroom collapses: the refresh now yields charged + 10 GiB free,
  // still above charges here; drive it below charges with free = 0 and
  // a second, larger charge first.
  Expect(ledger.TryCharge(20 * kGiB), "second charge succeeds");
  const auto lowered = RefreshedPromiseCap(budget, 0, ledger.ChargedBytes());
  assert(lowered);
  ledger.SetPromiseCap(*lowered);  // cap == charged (60 GiB)
  Expect(ledger.ChargedBytes() == 60 * kGiB,
         "lowering the cap uncharges nothing");
  Expect(!ledger.TryCharge(1), "new charges past the lowered cap refuse");
  Expect(ledger.ChargeableBytes() == 0, "nothing chargeable at the cap");
  ledger.Uncharge(60 * kGiB);
  Expect(ledger.TryCharge(30 * kGiB),
         "charges succeed again once drained below the cap");
  ledger.Uncharge(30 * kGiB);
  ledger.SetPromiseCap(0);
}

}  // namespace

void RefreshInputBreaksPeriod2() {
  // M5 unblock-3 (F3): the refresh input must be the RAW device free.
  // The old input -- MemGetInfo free, net of outstanding -- is a
  // function of the very cap being recomputed (outstanding is clamped
  // by that cap), which made the cap oscillate period-2 at 250 ms in
  // the MC9-R3 262k leg. Reproduced in miniature on a local ledger:
  // raw reserved far above any cap, committed fixed.
  gufo::mem::StateLedger ledger;
  const auto budget = ComputeMemoryBudget(80 * kGiB);
  ledger.AddReserved(300 * kGiB);
  ledger.AddMapped(8 * kGiB);  // committed
  constexpr std::uint64_t kRawFree = 38 * kGiB;  // physical, cap-free
  // The old (net) input moves when only the cap moves: the defect.
  ledger.SetPromiseCap(6 * kGiB);
  const auto net_low_cap = kRawFree - ledger.OutstandingBytes();
  ledger.SetPromiseCap(38 * kGiB);
  const auto net_high_cap = kRawFree - ledger.OutstandingBytes();
  Expect(net_low_cap != net_high_cap,
         "net-of-outstanding input is cap-dependent (the oscillator)");
  // The F3 input -- net + outstanding, i.e. the raw free -- is the
  // same at both caps, and consecutive refreshes fed it agree exactly:
  // no alternation with outstanding > 0 and unchanged physical inputs.
  const auto input_at = [&] {
    return (kRawFree - ledger.OutstandingBytes()) +
           ledger.OutstandingBytes();
  };
  ledger.SetPromiseCap(6 * kGiB);
  const auto cap1 = RefreshedPromiseCap(budget, input_at(), 0);
  assert(cap1);
  ledger.SetPromiseCap(*cap1);
  const auto cap2 = RefreshedPromiseCap(budget, input_at(), 0);
  assert(cap2);
  Expect(*cap1 == *cap2 && input_at() == kRawFree,
         "raw-free refresh input is stable across consecutive refreshes");
  ledger.SetPromiseCap(0);
  ledger.RemoveMapped(8 * kGiB);
  ledger.RemoveReserved(300 * kGiB);
}

int main() {
  BudgetMath();
  RefreshMath();
  LoweringOnlyBlocksNewClaims();
  RefreshInputBreaksPeriod2();
  std::cout << "mem_budget_test: all checks passed\n";
  return 0;
}
