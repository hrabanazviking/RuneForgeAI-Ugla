// KV shed battery (MC6 KV-05/KV-06; W12 section 2.2, W08 design).
//
// Policy clauses under test, pre-registered before the first run:
//  1. Exactly one quantum per executed step: a step over victims whose
//     oldest tail alone fills the 1 GiB quantum frees exactly 1 GiB and
//     does not touch the next victim (a shed-to-target implementation
//     fails here by construction).
//  2. The 5 s re-evaluation gate: a call before the deadline is a no-op
//     too-soon outcome (not executed, logs nothing); at exactly 5 s the
//     next step executes.
//  3. Oldest-first: victims presented out of order are walked by
//     ascending admission id; bytes come from the oldest sessions only.
//  4. Ledger agreement after each step: ChargedBytes() delta equals
//     the step's released bytes (sum of TrimTo returns), checked
//     against the real process StateLedger -- real accounts, no mocks.
//  5. Partial-quantum edge: sheddable < quantum frees exactly the
//     sheddable amount (the quantum is a step size, not a minimum).
//  6. Zero-byte steps still emit exactly one event=kv_shed line.
//  7. F3 cursor: after a step touches the oldest victim, the next step
//     starts after it, so the oldest cannot be first in every step.
//  8. Tier B (KV-06): whole idle frontiers taken whole past the
//     quantum (overshoot reported, never split); busy / keep-excluded /
//     pinned-ineligible victims refused; write-in-flight victims
//     deferred this step only; floor refusal yields kNothingSheddable
//     plus one log line, and repeated refusals do not erode.
//  9. F6b eval_ms wall-time gate (Survey C section 3): the gate
//     predicate fires strictly over the threshold (5000 ms default,
//     no number named in the W08/W10 records -- see kv_shed.hpp);
//     an over-threshold step emits exactly one extra Warn escalation
//     line (event=kv_shed_eval_slow) after its step line, and an
//     under-threshold step emits none. End-to-end legs drive the gate
//     through ShedConfig (0 ms / 1 h) so no test sleeps or reads a
//     wall clock for its verdict.
// Fixture: real mem::StateAccount objects over a fake region whose
// trim callback unmaps pages exactly as a real region reports through
// OnUnmap (the tests/mem/ledger_test.cpp pattern). One token = one
// 2 MiB page, so 512 tokens = 1 GiB. Fake clock: steady_clock time
// points are constructed, never slept on.
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "src/cli/serve/kv_shed.hpp"
#include "src/mem/account.hpp"
#include "src/mem/ledger.hpp"

namespace {
using gufo::mem::kPageBytes;
using gufo::mem::StateAccount;
using gufo::server::KvShedder;
using gufo::server::ShedConfig;
using gufo::server::ShedEvaluation;
using gufo::server::ShedOutcome;
using gufo::server::ShedVictim;

int failures = 0;
void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << '\n';
  if (!ok) ++failures;
}

constexpr std::size_t kTokensPerGiB = (std::size_t{1} << 30) / kPageBytes;

struct FakeSession {
  std::shared_ptr<StateAccount> account;
  std::size_t mapped_tokens = 0;
  explicit FakeSession(std::size_t pinned = 0) {
    account = std::make_shared<StateAccount>(0, pinned);
    const gufo::mem::RegionShape shape{.row_bytes = kPageBytes,
                                       .rows = 64 * 1024, .segments = 1};
    account->AddRegion(shape, 1, [this](std::size_t rows) {
      if (rows < mapped_tokens) {
        const std::size_t bytes = (mapped_tokens - rows) * kPageBytes;
        mapped_tokens = rows;
        account->OnUnmap(bytes);
      }
    });
  }
  // Maps `mapped` tokens of pages; the session needs `need` of them and
  // has written `written`. Pages past max(need, written) are the tail.
  void Map(std::size_t need, std::size_t written, std::size_t mapped) {
    account->Claim(mapped);
    account->OnMap(mapped * kPageBytes);
    mapped_tokens = mapped;
    account->SetNeed(need);
    written_ = written;
  }
  std::size_t written_ = 0;
};

ShedVictim Victim(FakeSession& s, std::uint64_t id, bool busy = false) {
  ShedVictim v;
  v.admission_id = id;
  v.has_admission_id = id != 0;
  v.account = s.account;
  v.observed_written_tokens = s.written_;
  v.busy = busy;
  return v;
}

ShedEvaluation Eval(std::int64_t at_ms) {
  return ShedEvaluation{gufo::mem::PressureRung::kShed1,
                        std::chrono::steady_clock::time_point{} +
                            std::chrono::milliseconds(at_ms)};
}

ShedConfig Config() {
  gufo::mem::MemoryGovernorConfig cfg;  // defaults: 1 GiB, 5000 ms
  return gufo::server::ShedConfigFrom(cfg);
}

auto& Ledger() { return gufo::mem::StateLedger::Process(); }

void ExactlyOneQuantum() {
  FakeSession a, b;
  a.Map(100, 100, 100 + kTokensPerGiB);       // tail = exactly 1 GiB
  b.Map(100, 100, 100 + kTokensPerGiB);       // tail = exactly 1 GiB
  const std::size_t b_charged = b.account->charged_bytes();
  const std::size_t before = Ledger().ChargedBytes();
  KvShedder shedder(Config());
  auto r = shedder.ShedOneStep(Eval(0), {Victim(a, 1), Victim(b, 2)});
  Check(r.executed && r.outcome == ShedOutcome::kShed, "quantum: shed");
  Check(r.released_bytes == (std::size_t{1} << 30),
        "quantum: exactly 1 GiB freed");
  Check(b.account->charged_bytes() == b_charged,
        "quantum: second victim untouched");
  Check(before - Ledger().ChargedBytes() == r.released_bytes,
        "quantum: ledger agreement");
  Check(r.tier_a_bytes == r.released_bytes && r.tier_b_bytes == 0,
        "quantum: tiers a only");
  Check(shedder.log_lines().size() == 1 &&
            shedder.log_lines()[0].find("event=kv_shed") == 0 &&
            shedder.log_lines()[0].find("tiers=a=1073741824,b=0,c=unavailable") !=
                std::string::npos &&
            shedder.log_lines()[0].find("tier_c=unavailable") !=
                std::string::npos &&
            shedder.log_lines()[0].find("ledger_check=ok") !=
                std::string::npos,
        "quantum: one log line, tier_c=unavailable, ledger ok");
}

void FiveSecondGate() {
  FakeSession a, b;
  a.Map(10, 10, 10 + kTokensPerGiB);
  b.Map(10, 10, 10 + kTokensPerGiB);
  KvShedder shedder(Config());
  auto r1 = shedder.ShedOneStep(Eval(0), {Victim(a, 1), Victim(b, 2)});
  Check(r1.executed && r1.released_bytes == (std::size_t{1} << 30),
        "gate: first step executes");
  auto r2 = shedder.ShedOneStep(Eval(4999), {Victim(b, 2)});
  Check(!r2.executed && r2.released_bytes == 0 &&
            shedder.log_lines().size() == 1,
        "gate: pre-deadline call is a silent no-op");
  auto r3 = shedder.ShedOneStep(Eval(5000), {Victim(b, 2)});
  Check(r3.executed && r3.released_bytes == (std::size_t{1} << 30) &&
            shedder.log_lines().size() == 2,
        "gate: step at exactly 5 s executes");
}

void OldestFirst() {
  FakeSession a, b, c;
  a.Map(10, 10, 10 + kTokensPerGiB / 2);
  b.Map(10, 10, 10 + kTokensPerGiB / 2);
  c.Map(10, 10, 10 + kTokensPerGiB / 2);
  const std::size_t c_charged = c.account->charged_bytes();
  KvShedder shedder(Config());
  // Presented newest-first; the walk must sort by admission id.
  auto r = shedder.ShedOneStep(Eval(0),
                               {Victim(c, 3), Victim(a, 1), Victim(b, 2)});
  Check(r.released_bytes == (std::size_t{1} << 30) &&
            r.first_victim_id == 1 && r.victims_touched == 2,
        "oldest-first: ids 1+2 fill the quantum");
  Check(c.account->charged_bytes() == c_charged,
        "oldest-first: youngest untouched");
}

void PartialQuantum() {
  FakeSession a;
  const std::size_t tail_tokens = 205;  // 410 MiB < 1 GiB quantum
  a.Map(10, 10, 10 + tail_tokens);
  const std::size_t before = Ledger().ChargedBytes();
  KvShedder shedder(Config());
  auto r = shedder.ShedOneStep(Eval(0), {Victim(a, 1)});
  Check(r.executed && r.released_bytes == tail_tokens * kPageBytes &&
            !r.overshot_quantum,
        "partial: frees exactly the sheddable tail");
  Check(before - Ledger().ChargedBytes() == r.released_bytes,
        "partial: ledger agreement");
}

void ZeroByteStepLogs() {
  FakeSession a;
  a.Map(10, 10, 10);  // no tail at all
  KvShedder shedder(Config());
  auto r = shedder.ShedOneStep(Eval(0), {Victim(a, 1)});
  Check(r.executed && r.outcome == ShedOutcome::kNothingSheddable &&
            r.released_bytes == 0 && shedder.log_lines().size() == 1 &&
            shedder.log_lines()[0].find("step_bytes=0") != std::string::npos,
        "zero-byte: kNothingSheddable plus exactly one log line");
}

void CursorAntiStarvation() {
  FakeSession a, b;
  a.Map(10, 10, 10 + kTokensPerGiB);
  b.Map(10, 10, 10 + kTokensPerGiB);
  KvShedder shedder(Config());
  auto r1 = shedder.ShedOneStep(Eval(0), {Victim(a, 1), Victim(b, 2)});
  Check(r1.first_victim_id == 1, "cursor: first step starts at oldest");
  a.Map(10, 10, 10 + kTokensPerGiB);  // oldest grows a fresh tail
  auto r2 = shedder.ShedOneStep(Eval(5000), {Victim(a, 1), Victim(b, 2)});
  Check(r2.first_victim_id == 2,
        "cursor: next step starts after the last touched victim");
}

// ---- KV-06 Tier B cases (W12 section 2.2 cases 3-6, session granularity)

ShedVictim FrontierVictim(FakeSession& s, std::uint64_t id,
                          bool prompt_retained = true,
                          bool checkpoint = false, bool busy = false,
                          bool write_in_flight = false) {
  ShedVictim v = Victim(s, id, busy);
  v.write_in_flight = write_in_flight;
  v.pinned_tokens = s.account->pinned_tokens();
  v.prompt_retained = prompt_retained;
  v.checkpoint_covers_pinned = checkpoint;
  v.release_frontier = [&s]() { return s.account->TrimTo(0); };
  return v;
}

void TierBOvershoot() {
  FakeSession a, b;
  a.Map(600, 600, 600);  // whole frontier, no tail: 600 pages > quantum
  b.Map(600, 600, 600);
  const std::size_t b_charged = b.account->charged_bytes();
  const std::size_t before = Ledger().ChargedBytes();
  KvShedder shedder(Config());
  auto r = shedder.ShedOneStep(Eval(0),
                               {FrontierVictim(b, 2), FrontierVictim(a, 1)});
  Check(r.outcome == ShedOutcome::kShed &&
            r.tier_b_bytes == 600 * kPageBytes &&
            r.released_bytes == 600 * kPageBytes && r.overshot_quantum &&
            r.first_victim_id == 1,
        "tier B: oldest frontier taken whole, overshoot reported");
  Check(b.account->charged_bytes() == b_charged,
        "tier B: step stops after the atomic victim");
  Check(before - Ledger().ChargedBytes() == r.released_bytes,
        "tier B: ledger agreement");
  Check(shedder.log_lines().size() == 1 &&
            shedder.log_lines()[0].find("overshoot=1") != std::string::npos &&
            shedder.log_lines()[0].find("pinned_via=reprefill") !=
                std::string::npos,
        "tier B: log carries overshoot=1 and pinned_via=reprefill");
}

void TierBPinnedEligibility() {
  FakeSession a(/*pinned=*/37), b(/*pinned=*/37);
  a.Map(100, 100, 100);
  b.Map(100, 100, 100);
  const std::size_t a_charged = a.account->charged_bytes();
  KvShedder shedder(Config());
  // a: neither re-prefill nor checkpoint -> ineligible. b: checkpoint.
  auto r = shedder.ShedOneStep(
      Eval(0), {FrontierVictim(a, 1, false, false),
                FrontierVictim(b, 2, false, true)});
  Check(r.tier_b_bytes == 100 * kPageBytes && r.refused_floor == 1 &&
            a.account->charged_bytes() == a_charged,
        "tier B: INV-PIN-2 refusal, checkpoint victim sheds");
  Check(shedder.log_lines()[0].find("pinned_via=checkpoint") !=
            std::string::npos,
        "tier B: pinned_via=checkpoint recorded");
}

void TierBDeferredWrite() {
  FakeSession a;
  a.Map(100, 100, 100);
  KvShedder shedder(Config());
  auto r1 = shedder.ShedOneStep(
      Eval(0), {FrontierVictim(a, 1, true, false, false, true)});
  Check(r1.released_bytes == 0 && r1.deferred == 1 &&
            a.account->charged_bytes() == 100 * kPageBytes,
        "tier B: write-in-flight victim deferred, not dropped");
  auto r2 = shedder.ShedOneStep(Eval(5000), {FrontierVictim(a, 1)});
  Check(r2.tier_b_bytes == 100 * kPageBytes &&
            a.account->charged_bytes() == 0,
        "tier B: deferred victim sheds on the next step");
}

void FloorRefusalDoesNotErode() {
  FakeSession a;
  a.Map(100, 100, 100);  // busy, no tail: nothing sheddable at any tier
  const std::size_t charged = a.account->charged_bytes();
  KvShedder shedder(Config());
  auto r1 = shedder.ShedOneStep(
      Eval(0), {FrontierVictim(a, 1, true, false, /*busy=*/true)});
  Check(r1.outcome == ShedOutcome::kNothingSheddable &&
            r1.released_bytes == 0 && r1.refused_floor >= 1 &&
            shedder.log_lines().size() == 1,
        "floor: refusal is kNothingSheddable plus one log line");
  auto r2 = shedder.ShedOneStep(
      Eval(5000), {FrontierVictim(a, 1, true, false, /*busy=*/true)});
  Check(r2.outcome == ShedOutcome::kNothingSheddable &&
            a.account->charged_bytes() == charged &&
            shedder.log_lines().size() == 2,
        "floor: repeated refusals do not erode");
}

// ---- F6b eval_ms wall-time gate (clause 9)

void EvalMsGate() {
  Check(!KvShedder::EvalMsExceedsGate(4999.0, 5000.0) &&
            !KvShedder::EvalMsExceedsGate(5000.0, 5000.0) &&
            KvShedder::EvalMsExceedsGate(5000.5, 5000.0),
        "eval gate: under/at threshold does not fire, over fires");
  Check(Config().eval_ms_gate_ms == 5000.0,
        "eval gate: default threshold is 5000 ms");
  {
    FakeSession a;
    a.Map(100, 100, 100 + kTokensPerGiB);  // tail = exactly 1 GiB
    ShedConfig cfg = Config();
    cfg.eval_ms_gate_ms = 0.0;  // any real step's eval_ms exceeds this
    KvShedder shedder(cfg);
    auto r = shedder.ShedOneStep(Eval(0), {Victim(a, 1)});
    Check(r.executed && r.eval_over_gate &&
              shedder.log_lines().size() == 2 &&
              shedder.log_lines()[0].find("event=kv_shed ") == 0 &&
              shedder.log_lines()[1].find("event=kv_shed_eval_slow") == 0 &&
              shedder.log_lines()[1].find("eval_ms_gate_ms=") !=
                  std::string::npos,
          "eval gate: over-threshold step emits one Warn escalation line");
  }
  {
    FakeSession a;
    a.Map(10, 10, 10 + kTokensPerGiB);
    ShedConfig cfg = Config();
    cfg.eval_ms_gate_ms = 3600000.0;  // 1 h: no real step reaches this
    KvShedder shedder(cfg);
    auto r = shedder.ShedOneStep(Eval(0), {Victim(a, 1)});
    Check(r.executed && !r.eval_over_gate &&
              shedder.log_lines().size() == 1 &&
              shedder.log_lines()[0].find("event=kv_shed_eval_slow") ==
                  std::string::npos,
          "eval gate: under-threshold step emits no escalation line");
  }
}

}  // namespace

int main() {
  Check(Ledger().ChargedBytes() == 0, "fixture: ledger starts empty");
  ExactlyOneQuantum();
  FiveSecondGate();
  OldestFirst();
  PartialQuantum();
  ZeroByteStepLogs();
  CursorAntiStarvation();
  TierBOvershoot();
  TierBPinnedEligibility();
  TierBDeferredWrite();
  FloorRefusalDoesNotErode();
  EvalMsGate();
  Check(Ledger().ChargedBytes() == 0, "fixture: ledger ends empty");
  std::cout << (failures == 0 ? "ALL PASS" : "FAILURES") << '\n';
  return failures == 0 ? 0 : 1;
}
