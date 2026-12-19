// MC4-W15 — core unit tests for the MC5 pure ladder evaluator
// (src/mem/pressure_ladder.{hpp,cpp} over src/mem/pressure_contract.hpp),
// the seam W8 section 0-C2 designates as THE rung decision logic, run by
// MC4's governor shell. Sibling battery: governor_core_test.cpp covers
// the PSI parser, the budget model, and W12's PressureGovernor shell.
//
// House style (W7): standalone executable, plain checks kept live by
// -UNDEBUG, no gtest. Pure machine: snapshots are scripted values, time
// enters only through PressureSnapshot::sampled_at. No GPU, no /proc.
//
// Expectations encode the joint contract (swarm-state MC4 section + W8).
// Cases a current implementation is known to fail are marked with the
// W19 Pass-1 finding they evidence (S9: the ladder hard-codes dwell = 0
// where W8 section 0-C4 mandates a config dwell, default 3000 ms).

#include "src/mem/pressure_contract.hpp"
#include "src/mem/pressure_ladder.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace {
int g_checks = 0;
int g_failures = 0;

void Expect(bool ok, const char* what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
  }
}

using gufo::mem::FormatLadderTransition;
using gufo::mem::LadderTrigger;
using gufo::mem::PressureLadder;
using gufo::mem::PressureRung;
using gufo::mem::PressureSnapshot;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
constexpr std::uint64_t kC80 = 80 * kGiB;      // 85899345920
constexpr std::uint64_t kR80 = 10307921510ull;
constexpr std::uint64_t kT80 = 75591424410ull;
constexpr std::uint64_t kS80 = 82463372084ull;

std::uint64_t UsedOver(double frac) {
  return static_cast<std::uint64_t>(static_cast<long double>(frac) *
                                    static_cast<long double>(kT80)) +
         1;
}
std::uint64_t UsedUnder(double frac) {
  return static_cast<std::uint64_t>(static_cast<long double>(frac) *
                                    static_cast<long double>(kT80)) -
         1;
}

struct Feed {
  std::uint64_t seq = 0;
  std::int64_t at_ms = 0;
  PressureSnapshot Next(std::uint64_t used, std::int64_t advance_ms = 250) {
    at_ms += advance_ms;
    PressureSnapshot s;
    s.sequence = ++seq;
    s.sampled_at = Clock::time_point{} + std::chrono::milliseconds(at_ms);
    s.budget_c_bytes = kC80;
    s.reserve_r_bytes = kR80;
    s.target_t_bytes = kT80;
    s.hard_stop_s_bytes = kS80;
    s.gtt_used_bytes = used;
    return s;
  }
};

void LadderThresholdsAndCaps() {
  PressureLadder ladder(1024, 8);
  Feed feed;
  int transitions = 0;
  ladder.SetTransitionCallback(
      [&](const gufo::mem::LadderTransition&) { ++transitions; });

  auto r = ladder.Step(feed.Next(UsedOver(0.50)));
  Expect(r.output.rung == PressureRung::kNormal, "ladder: 0.50 is NORMAL");
  Expect(!r.output.pass_width_cap && !r.output.micro_batch_cap,
         "ladder: NORMAL imposes no caps");
  Expect(r.output.sample_rate_request == std::chrono::milliseconds(1000),
         "ladder: NORMAL sample request 1000 ms");
  Expect(!r.transition.occurred && transitions == 0,
         "ladder: a stay produces no transition");

  r = ladder.Step(feed.Next(UsedUnder(0.85)));
  Expect(r.output.rung == PressureRung::kNormal,
         "ladder: just under 0.85 does not enter WATCH");
  r = ladder.Step(feed.Next(UsedOver(0.85)));
  Expect(r.output.rung == PressureRung::kWatch, "ladder: over 0.85 is WATCH");
  Expect(r.transition.occurred && r.transition.trigger == LadderTrigger::kUsage,
         "ladder: WATCH entry is a usage transition");
  Expect(r.output.sample_rate_request == std::chrono::milliseconds(250),
         "ladder: WATCH sample request 250 ms (W8 cadence)");
  Expect(!r.output.pass_width_cap, "ladder: WATCH arms only, no cap");

  r = ladder.Step(feed.Next(UsedOver(0.93)));
  Expect(r.output.rung == PressureRung::kShed1, "ladder: 0.93 is SHED_1");
  Expect(r.output.pass_width_cap == 512u, "ladder: pass cap halved to 512");
  Expect(!r.output.micro_batch_cap, "ladder: SHED_1 has no micro cap");
  Expect(!r.output.admission_hold, "ladder: SHED_1 raises no hold");
  const int after_shed1 = transitions;
  r = ladder.Step(feed.Next(UsedOver(0.93)));
  Expect(r.output.rung == PressureRung::kShed1 && !r.transition.occurred,
         "ladder: staying in SHED_1 is not a new entry");
  Expect(r.output.pass_width_cap == 512u && transitions == after_shed1,
         "ladder: cap is NOT re-halved per tick");

  r = ladder.Step(feed.Next(UsedOver(0.96)));
  Expect(r.output.rung == PressureRung::kShed2, "ladder: 0.96 is SHED_2");
  Expect(r.output.micro_batch_cap == 4u, "ladder: micro cap halved to 4");
  Expect(r.output.pass_width_cap == 512u, "ladder: pass cap persists");
  Expect(r.output.admission_hold, "ladder: SHED_2 raises admission_hold");

  r = ladder.Step(feed.Next(UsedUnder(0.84)));
  Expect(r.output.rung == PressureRung::kShed1,
         "ladder: descent steps SHED_2 -> SHED_1 only");
  Expect(!r.output.micro_batch_cap,
         "ladder: micro cap restored one doubling to baseline and lifted");
  Expect(r.output.pass_width_cap == 512u, "ladder: pass cap still in force");
  Expect(!r.output.admission_hold, "ladder: hold clears below SHED_2");

  r = ladder.Step(feed.Next(UsedUnder(0.80)));
  Expect(r.output.rung == PressureRung::kWatch,
         "ladder: descent steps SHED_1 -> WATCH only");
  Expect(!r.output.pass_width_cap, "ladder: pass cap restored and lifted");

  r = ladder.Step(feed.Next(UsedUnder(0.50)));
  Expect(r.output.rung == PressureRung::kNormal,
         "ladder: descent completes WATCH -> NORMAL");
}

void LadderCapsFloorsAndCascade() {
  PressureLadder ladder(200, 1);
  Feed feed;
  auto r = ladder.Step(feed.Next(UsedOver(0.93)));
  Expect(r.output.pass_width_cap == 128u,
         "ladder floors: pass halving stops at 128");
  r = ladder.Step(feed.Next(UsedOver(0.96)));
  Expect(r.output.micro_batch_cap == 1u,
         "ladder floors: micro halving stops at 1");

  PressureLadder cascade(1024, 8);
  Feed feed2;
  std::vector<gufo::mem::LadderTransition> seen;
  cascade.SetTransitionCallback(
      [&](const gufo::mem::LadderTransition& t) { seen.push_back(t); });
  r = cascade.Step(feed2.Next(UsedOver(0.96)));
  Expect(r.output.rung == PressureRung::kShed2, "cascade: reaches SHED_2");
  Expect(seen.size() == 1, "cascade: exactly one transition record");
  Expect(r.output.pass_width_cap == 512u && r.output.micro_batch_cap == 4u,
         "cascade: both caps halved on the single entry");
  Expect(FormatLadderTransition(seen[0]) ==
             "event=ladder_rung from=NORMAL to=SHED_2 usage=72567767434 "
             "frac=0.960 trigger=usage",
         "cascade: transition log line format (W5 section 10)");
}

void LadderHardStopUnclamped() {
  PressureLadder ladder(1024, 8);
  Feed feed;
  auto r = ladder.Step(feed.Next(kS80 - 1));
  Expect(r.output.rung == PressureRung::kShed2,
         "B2 ladder: just under S is SHED_2 by usage");
  Expect(r.transition.trigger == LadderTrigger::kUsage,
         "B2 ladder: just under S reports the usage trigger");
  Expect(r.output.usage_fraction_of_t > 1.09 &&
             r.output.usage_fraction_of_t < 1.10,
         "B2 ladder: fraction 1.0909 is carried unclamped");
  Expect(r.publication.usage_fraction_of_t ==
             r.output.usage_fraction_of_t,
         "B2 ladder: publication echoes the unclamped fraction");

  PressureLadder ladder2(1024, 8);
  Feed feed2;
  r = ladder2.Step(feed2.Next(kS80));
  Expect(r.hard_stop_active && r.transition.trigger == LadderTrigger::kHardStop,
         "B2 ladder: at S the hard-stop trigger fires");
  Expect(r.output.rung == PressureRung::kShed2 && r.output.admission_hold,
         "B2 ladder: hard stop forces SHED_2 + admission_hold");
}

void LadderThrashGapAware() {
  const std::uint64_t kLow = UsedOver(0.10);
  {
    PressureLadder ladder(1024, 8);
    Feed feed;
    gufo::mem::LadderStepResult r;
    for (int i = 0; i < 19; ++i) {
      auto s = feed.Next(kLow);
      s.restore_rate_per_s = 60.0;
      r = ladder.Step(s);
    }
    Expect(!r.thrash_active && r.output.rung == PressureRung::kNormal,
           "thrash ladder: span under the sustain window does not trip");
    auto s = feed.Next(kLow);
    s.restore_rate_per_s = 60.0;
    r = ladder.Step(s);
    Expect(r.thrash_active && r.output.rung == PressureRung::kShed1,
           "thrash ladder: sustained span trips to SHED_1");
    Expect(r.transition.trigger == LadderTrigger::kThrash,
           "thrash ladder: entry reports the thrash trigger");
  }
  {
    PressureLadder ladder(1024, 8);
    Feed feed;
    auto s1 = feed.Next(kLow, 250);
    s1.restore_rate_per_s = 60.0;
    ladder.Step(s1);
    auto s2 = feed.Next(kLow, 5000);
    s2.restore_rate_per_s = 60.0;
    const auto r = ladder.Step(s2);
    Expect(!r.thrash_active && r.output.rung == PressureRung::kNormal,
           "thrash ladder (a): sparse samples across a gap never trip");
  }
  {
    PressureLadder ladder(1024, 8);
    Feed feed;
    gufo::mem::LadderStepResult r;
    for (int i = 0; i < 8; ++i) {
      auto s = feed.Next(kLow);
      s.restore_rate_per_s = 60.0;
      r = ladder.Step(s);
    }
    for (int i = 0; i < 18; ++i) {
      auto s = feed.Next(kLow, i == 0 ? 2000 : 250);
      s.restore_rate_per_s = 60.0;
      r = ladder.Step(s);
    }
    Expect(!r.thrash_active,
           "thrash ladder (b): span 4250 ms after the restart, no trip");
    auto s = feed.Next(kLow);
    s.restore_rate_per_s = 60.0;
    r = ladder.Step(s);
    Expect(!r.thrash_active,
           "thrash ladder (b): span 4500 ms after the restart, no trip");
    s = feed.Next(kLow);
    s.restore_rate_per_s = 60.0;
    r = ladder.Step(s);
    Expect(r.thrash_active && r.output.rung == PressureRung::kShed1,
           "thrash ladder (b): trip comes 5 s after the restart");
  }
  {
    PressureLadder ladder(1024, 8);
    Feed feed;
    gufo::mem::LadderStepResult r;
    for (int i = 0; i < 20; ++i) {
      auto s = feed.Next(kLow);
      s.restore_rate_per_s = 60.0;
      r = ladder.Step(s);
    }
    Expect(r.output.rung == PressureRung::kShed1,
           "thrash ladder (c): tripped before the feed dies");
    auto s = feed.Next(kLow);
    r = ladder.Step(s);
    Expect(!r.thrash_active && r.degraded,
           "thrash ladder (c): unavailable feed clears THRASH, degraded set");
    Expect(r.output.rung == PressureRung::kWatch,
           "thrash ladder (c): rung steps down once the floor lifts");
  }
}

void LadderEvictAndPersistence() {
  PressureLadder ladder(1024, 8);
  Feed feed;
  const std::uint64_t kLow = UsedOver(0.10);
  auto s = feed.Next(kLow);
  s.evict_fault_events_10s = 2;
  auto r = ladder.Step(s);
  Expect(r.output.rung == PressureRung::kNormal && !r.evict_fault_active,
         "evict ladder: two faults do not trip");
  s = feed.Next(kLow);
  s.evict_fault_events_10s = 3;
  r = ladder.Step(s);
  Expect(r.output.rung == PressureRung::kShed2 &&
             r.transition.trigger == LadderTrigger::kEvictFault,
         "evict ladder: three faults in the window force SHED_2");
  s = feed.Next(kLow);
  s.evict_fault_events_10s = 3;
  r = ladder.Step(s);
  Expect(r.output.rung == PressureRung::kShed2,
         "evict ladder: rung held while the trigger persists");
  s = feed.Next(kLow);
  s.evict_fault_events_10s = 0;
  r = ladder.Step(s);
  Expect(r.output.rung == PressureRung::kShed1,
         "evict ladder: trigger cleared, one-step descent resumes");
}

void LadderRejectionAndPublication() {
  PressureLadder ladder(1024, 8);
  Feed feed;
  PressureSnapshot zero;
  zero.sequence = 0;
  zero.sampled_at = Clock::time_point{} + std::chrono::milliseconds(250);
  zero.target_t_bytes = kT80;
  zero.hard_stop_s_bytes = kS80;
  zero.gtt_used_bytes = UsedOver(0.96);
  auto r = ladder.Step(zero);
  Expect(r.snapshot_rejected && r.output.rung == PressureRung::kNormal,
         "reject: sequence 0 is never evaluated");

  const auto good = feed.Next(UsedOver(0.86));
  r = ladder.Step(good);
  Expect(!r.snapshot_rejected && r.output.rung == PressureRung::kWatch,
         "reject: first real snapshot evaluates");
  const auto entered_at = r.publication.entered_at;
  r = ladder.Step(good);
  Expect(r.snapshot_rejected && r.output.rung == PressureRung::kWatch,
         "reject: replayed sequence is not re-evaluated");
  auto bad = feed.Next(UsedOver(0.96));
  bad.target_t_bytes = 0;
  r = ladder.Step(bad);
  Expect(r.snapshot_rejected && r.output.rung == PressureRung::kWatch,
         "reject: malformed budget is not evaluated");
  r = ladder.Step(feed.Next(UsedOver(0.86)));
  Expect(r.publication.rung == PressureRung::kWatch &&
             r.publication.entered_at == entered_at &&
             !r.transition.occurred,
         "publication: stay re-publishes with the original entered_at");
}

void LadderDwellConformance() {
  PressureLadder ladder(1024, 8);
  Feed feed;
  auto r = ladder.Step(feed.Next(UsedOver(0.86)));
  Expect(r.output.rung == PressureRung::kWatch, "dwell ladder: in WATCH");
  r = ladder.Step(feed.Next(UsedUnder(0.77)));
  Expect(r.output.rung == PressureRung::kWatch,
         "S9: brief dip below exit must not drop the rung (W8 dwell)");
  for (int i = 0; i < 12; ++i)
    r = ladder.Step(feed.Next(UsedUnder(0.77)));
  Expect(r.output.rung == PressureRung::kNormal,
         "dwell ladder: sustained below exit past the dwell drops");
}

}  // namespace

int main() {
  LadderThresholdsAndCaps();
  LadderCapsFloorsAndCascade();
  LadderHardStopUnclamped();
  LadderThrashGapAware();
  LadderEvictAndPersistence();
  LadderRejectionAndPublication();
  LadderDwellConformance();
  std::fprintf(stderr, "governor_ladder_core_test: %d checks, %d failures\n",
               g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
