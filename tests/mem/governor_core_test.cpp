// MC4-W15 — core unit tests for the M4 runtime pressure governor:
// the budget model (MC4-W11 budget.hpp + W12's shared derivation) and
// the governor state machine (MC4-W12 PressureGovernor over the W8
// contract types in src/mem/pressure_contract.hpp). Sibling batteries:
// psi_core_test.cpp (W10's PSI parser) and
// governor_ladder_core_test.cpp (MC5's pure ladder evaluator).
//
// House style (W7): standalone executable, plain checks kept live by
// -UNDEBUG, no gtest. No GPU, no /proc, no real clock waits: snapshots
// are scripted HeadroomSnapshot values, tripwire feeds are posted with
// scripted timestamps, and time is injected as steady_clock points.
// Tripwire posts only land when a snapshot is evaluated (the governor
// drains its accumulators inside Evaluate/RefreshIfDue, W19-B5), so
// every feed step below is post-then-evaluate.
//
// Expectations encode the JOINT CONTRACT (swarm-state MC4 section +
// W8 interface design). Cases marked with a W19 Pass-1 finding id are
// regression cases for that finding.

#include "src/mem/budget.hpp"
#include "src/mem/pressure_governor.hpp"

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

using gufo::mem::BudgetHardStopBytes;
using gufo::mem::BudgetTargetBytes;
using gufo::mem::ComputeMemoryBudget;
using gufo::mem::FormatPressureRungTransition;
using gufo::mem::HeadroomSnapshot;
using gufo::mem::MemoryGovernorConfig;
using gufo::mem::PressureGovernor;
using gufo::mem::PressureRung;
using gufo::mem::PsiAvailability;
using gufo::mem::RefreshedPromiseCap;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
// Budget model at C = 80 GiB, byte-exact (integer arithmetic; 9.6 GiB
// and 70.4 GiB are not whole bytes, so the model's floors are the only
// honest literals — both derivation sites state the same values):
//   R = floor(0.12 * C) = 10307921510          (9.6 GiB = 10307921510.4)
//   T = C - R           = 75591424410          (70.4 GiB = 75591424409.6)
//   S = C - floor(0.04 * C) = 82463372084      (76.8 GiB = 82463372083.2)
constexpr std::uint64_t kC80 = 80 * kGiB;  // 85899345920
constexpr std::uint64_t kR80 = 10307921510ull;
constexpr std::uint64_t kT80 = 75591424410ull;
constexpr std::uint64_t kS80 = 82463372084ull;

void BudgetMathByteExact() {
  // W11's integer model (src/mem/budget.hpp) at the machine limit.
  const auto b80 = ComputeMemoryBudget(kC80);
  Expect(b80.configured, "budget 80: configured");
  Expect(b80.capacity_bytes == kC80, "budget 80: C verbatim");
  Expect(b80.reserve_bytes == kR80, "budget 80: R = 9.6 GiB byte-exact");
  Expect(b80.target_bytes == kT80, "budget 80: T = 70.4 GiB byte-exact");
  Expect(b80.hard_stop_bytes == kS80, "budget 80: S = 76.8 GiB byte-exact");
  Expect(b80.reserve_bytes + b80.target_bytes == kC80,
         "budget 80: R + T == C exactly");

  // The 6 GiB reserve floor governs below C = 50 GiB: at C = 40 GiB,
  // 12% is 5153960755 bytes, so R is the floor and T = C - 6 GiB.
  const auto b40 = ComputeMemoryBudget(40 * kGiB);
  Expect(b40.reserve_bytes == 6 * kGiB, "budget 40: reserve floor governs");
  Expect(b40.target_bytes == 36507222016ull, "budget 40: T byte-exact");
  Expect(b40.hard_stop_bytes == 41231686042ull, "budget 40: S byte-exact");

  // Unset knob (C = 0): unconfigured, all zeros — today's behaviour.
  const auto b0 = ComputeMemoryBudget(0);
  Expect(!b0.configured && b0.target_bytes == 0 && b0.hard_stop_bytes == 0,
         "budget 0: unset knob is unconfigured");

  // W12's shared derivation must agree byte-for-byte with W11's model
  // on the same C (W19 S3: one derivation site at integration; until
  // then the copies must at least agree).
  Expect(BudgetTargetBytes(kC80) == kT80,
         "budget 80: W12 BudgetTargetBytes agrees byte-exact");
  Expect(BudgetHardStopBytes(kC80) == kS80,
         "budget 80: W12 BudgetHardStopBytes agrees byte-exact");
  Expect(BudgetTargetBytes(40 * kGiB) == 36507222016ull,
         "budget 40: W12 target agrees at the reserve floor");
  Expect(BudgetTargetBytes(4 * kGiB) == 0,
         "budget tiny: reserve floor saturates T at 0");

  // RefreshedPromiseCap (W11): cap is T bounded by charged + live
  // free, never issued as 0, never issued for an unconfigured budget.
  Expect(RefreshedPromiseCap(b80, kT80, 0) == kT80,
         "cap refresh: full headroom reaches T");
  Expect(RefreshedPromiseCap(b80, 10 * kGiB, 5 * kGiB) == 15 * kGiB,
         "cap refresh: shrunk headroom lowers the cap below T");
  Expect(RefreshedPromiseCap(b80, 0, 0) == std::nullopt,
         "cap refresh: zero cap is never issued (0 removes the cap)");
  Expect(RefreshedPromiseCap(b0, kT80, 0) == std::nullopt,
         "cap refresh: unconfigured budget issues no cap");
}

// A scripted snapshot at a usage fraction, with the full C=80 GiB
// budget attached and PSI present (some avg10 = 1.17%, the W5
// idle-boot fixture value). Sequence 0 = unsequenced feed.
HeadroomSnapshot Snap(double frac, Clock::time_point at,
                      std::uint64_t seq = 0) {
  HeadroomSnapshot s;
  s.sequence = seq;
  s.sampled_at = at;
  s.budget_c_bytes = kC80;
  s.reserve_r_bytes = kR80;
  s.target_t_bytes = kT80;
  s.hard_stop_s_bytes = kS80;
  s.usage_fraction_of_t = frac;
  s.psi_memory.availability = PsiAvailability::kOk;
  s.psi_memory.some_avg10_cpc = 117;
  return s;
}

void SnapshotFractionOfT() {
  const auto t0 = Clock::time_point{} + std::chrono::seconds(10000);
  // usage_bytes against T: the governor computes usage_bytes / T
  // itself (W8 section 1, the one governing formula).
  {
    PressureGovernor g;
    HeadroomSnapshot half = Snap(0.0, t0);
    half.usage_bytes = kT80 / 2;
    Expect(g.Evaluate(half, t0) == PressureRung::kNormal,
           "fraction: half of T is NORMAL");
    Expect(g.Latest().usage_fraction_of_t > 0.499 &&
               g.Latest().usage_fraction_of_t < 0.501,
           "fraction: used fraction of T computed from bytes");
    HeadroomSnapshot shed = Snap(0.0, t0);
    shed.usage_bytes = (kT80 / 100) * 93;
    Expect(g.Evaluate(shed, t0) == PressureRung::kShed1,
           "fraction: 93 percent of T enters SHED_1");
  }
  // B2 REGRESSION (W19 B2; W8 section 1): the fraction is NEVER
  // clamped. Usage at the hard stop S is S/T = 1.0909 of T at
  // C = 80 GiB; the overshoot must survive into the snapshot, force
  // SHED_2, and raise the level-triggered admission hold.
  {
    PressureGovernor g;
    HeadroomSnapshot at_stop = Snap(0.0, t0);
    at_stop.usage_bytes = kS80;
    Expect(g.Evaluate(at_stop, t0) == PressureRung::kShed2,
           "B2: usage at S forces SHED_2");
    Expect(g.Latest().usage_fraction_of_t > 1.09 &&
               g.Latest().usage_fraction_of_t < 1.10,
           "B2: fraction above 1.0 is representable, not clamped");
    Expect(g.AdmissionHold() && g.LatestOutput().admission_hold,
           "B2: hard stop raises admission_hold");
  }
  // The hard stop is a BYTE comparison: it fires on usage_bytes >= S
  // even when the fraction field was left at 0 by the sampler.
  {
    PressureGovernor g;
    HeadroomSnapshot bytes_only = Snap(0.0, t0);
    bytes_only.usage_bytes = kS80;
    bytes_only.usage_fraction_of_t = 0.0;
    Expect(g.Evaluate(bytes_only, t0) == PressureRung::kShed2,
           "hard stop: bytes at S force SHED_2 regardless of the field");
  }
  // The same overshoot supplied as a fraction (usage_bytes unset)
  // reaches the state machine unclamped too.
  {
    PressureGovernor g;
    Expect(g.Evaluate(Snap(1.0909, t0), t0) == PressureRung::kShed2,
           "B2: supplied fraction 1.0909 forces SHED_2");
    Expect(g.Latest().usage_fraction_of_t > 1.09,
           "B2: supplied fraction preserved in Latest()");
  }
}

void GovernorThresholdsAndDwell() {
  // Default config IS the W8 config: dwell 3000 ms, refresh 250 ms,
  // staleness 1000 ms, thrash gap bound 500 ms.
  MemoryGovernorConfig cfg;
  Expect(cfg.exit_dwell == std::chrono::milliseconds(3000),
         "config: default exit dwell is 3000 ms (W8 C4)");
  Expect(cfg.refresh_interval == std::chrono::milliseconds(250),
         "config: default refresh interval is 250 ms (W8 C3)");
  Expect(cfg.snapshot_stale == std::chrono::milliseconds(1000),
         "config: default staleness bound is 1000 ms (W8)");
  Expect(cfg.thrash_max_gap == std::chrono::milliseconds(500),
         "config: default thrash gap bound is 500 ms (W8 section 5)");

  PressureGovernor g(cfg);
  const auto t0 = Clock::time_point{} + std::chrono::seconds(20000);
  const auto ms = [](long long v) { return std::chrono::milliseconds(v); };

  // WATCH: enter is strict > 0.85; exit is < 0.78 sustained for dwell.
  Expect(g.Evaluate(Snap(0.85, t0), t0) == PressureRung::kNormal,
         "watch: 0.85 exactly does not enter (strict >)");
  Expect(g.Evaluate(Snap(0.86, t0), t0) == PressureRung::kWatch,
         "watch: 0.86 enters immediately");
  Expect(g.Evaluate(Snap(0.80, t0), t0) == PressureRung::kWatch,
         "watch: 0.80 is above the 0.78 exit, rung holds");
  Expect(g.Evaluate(Snap(0.77, t0), t0) == PressureRung::kWatch,
         "watch: dip below exit starts the dwell, no drop yet");
  Expect(g.Evaluate(Snap(0.77, t0 + ms(2999)), t0 + ms(2999)) ==
             PressureRung::kWatch,
         "watch: 2999 ms below exit is inside the dwell, no drop");
  Expect(g.Evaluate(Snap(0.77, t0 + ms(3000)), t0 + ms(3000)) ==
             PressureRung::kNormal,
         "watch: 3000 ms sustained below exit drops the rung");

  // SHED_1: enter >= 0.92; exit < 0.82 sustained; a bounce above the
  // exit line restarts the dwell.
  const auto t1 = t0 + std::chrono::seconds(100);
  Expect(g.Evaluate(Snap(0.92, t1), t1) == PressureRung::kShed1,
         "shed1: 0.92 enters (>=)");
  Expect(g.Evaluate(Snap(0.83, t1), t1) == PressureRung::kShed1,
         "shed1: 0.83 is above the 0.82 exit, rung holds");
  Expect(g.Evaluate(Snap(0.81, t1), t1) == PressureRung::kShed1,
         "shed1: brief dip below exit does not drop");
  Expect(g.Evaluate(Snap(0.90, t1 + ms(1500)), t1 + ms(1500)) ==
             PressureRung::kShed1,
         "shed1: bounce above exit keeps the rung");
  Expect(g.Evaluate(Snap(0.81, t1 + ms(1600)), t1 + ms(1600)) ==
             PressureRung::kShed1,
         "shed1: dwell restarted by the bounce, still holding");
  Expect(g.Evaluate(Snap(0.81, t1 + ms(4599)), t1 + ms(4599)) ==
             PressureRung::kShed1,
         "shed1: restarted dwell not yet met");
  // W8 section 4: downward moves are ONE rung per evaluation (W19 S1
  // regression): the down-leg steps SHED_1 -> WATCH, never straight
  // to the usage target.
  Expect(g.Evaluate(Snap(0.81, t1 + ms(4600)), t1 + ms(4600)) ==
             PressureRung::kWatch,
         "S1: sustained exit steps down exactly one rung (W8)");

  // SHED_2: enter >= 0.95; exit < 0.85 sustained; upward cascade
  // from NORMAL in a single fresh sample is immediate.
  PressureGovernor g2(cfg);
  const auto t2 = Clock::time_point{} + std::chrono::seconds(30000);
  Expect(g2.Evaluate(Snap(0.96, t2), t2) == PressureRung::kShed2,
         "shed2: cascade NORMAL -> SHED_2 in one sample");
  Expect(g2.Evaluate(Snap(0.86, t2), t2) == PressureRung::kShed2,
         "shed2: 0.86 is above the 0.85 exit, rung holds");
  Expect(g2.Evaluate(Snap(0.84, t2), t2) == PressureRung::kShed2,
         "shed2: dip below exit inside dwell holds");
  Expect(g2.Evaluate(Snap(0.84, t2 + ms(3000)), t2 + ms(3000)) ==
             PressureRung::kShed1,
         "S1: sustained exit steps SHED_2 -> SHED_1 only (W8)");
}

void GovernorTripwires() {
  MemoryGovernorConfig cfg;  // thrash 50/s sustain 5 s; evict 3 per 10 s
  const auto t0 = Clock::time_point{} + std::chrono::seconds(40000);
  const auto ms = [](long long v) { return std::chrono::milliseconds(v); };
  const auto sec = [](long long v) { return std::chrono::seconds(v); };

  // EVICT_FAULT: >= 3 faults inside the trailing 10 s window force
  // SHED_2. Posts land on the next Evaluate (drain), stamped then.
  {
    PressureGovernor g(cfg);
    Expect(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal,
           "evict: baseline normal");
    g.ObserveEvictFaults(1);
    Expect(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal,
           "evict: one fault does not trip");
    g.ObserveEvictFaults(1);
    Expect(g.Evaluate(Snap(0.10, t0 + sec(4)), t0 + sec(4)) ==
               PressureRung::kNormal,
           "evict: two faults do not trip");
    g.ObserveEvictFaults(1);
    Expect(g.Evaluate(Snap(0.10, t0 + sec(9)), t0 + sec(9)) ==
               PressureRung::kShed2,
           "evict: third fault inside 10 s forces SHED_2");
    Expect(g.Evaluate(Snap(0.10, t0 + sec(21)), t0 + sec(21)) ==
               PressureRung::kNormal,
           "evict: window slides past all faults, rung releases");
  }
  // The contract feed is batched: one post of 3 events trips at once.
  {
    PressureGovernor g(cfg);
    Expect(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal,
           "evict batch: baseline normal");
    g.ObserveEvictFaults(3);
    Expect(g.Evaluate(Snap(0.10, t0 + sec(1)), t0 + sec(1)) ==
               PressureRung::kShed2,
           "evict batch: ObserveEvictFaults(3) forces SHED_2");
  }
  // Faults spread wider than the window never accumulate to a trip.
  {
    PressureGovernor g(cfg);
    Expect(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal,
           "evict spread: baseline normal");
    g.ObserveEvictFaults(1);
    g.Evaluate(Snap(0.10, t0), t0);
    g.ObserveEvictFaults(1);
    g.Evaluate(Snap(0.10, t0 + sec(6)), t0 + sec(6));
    g.ObserveEvictFaults(1);
    Expect(g.Evaluate(Snap(0.10, t0 + sec(11)), t0 + sec(11)) ==
               PressureRung::kNormal,
           "evict spread: first fault aged out, no trip");
  }

  // THRASH, gap-aware (W8 section 5; W19 B4 regression). The sustain
  // window is built from CONSECUTIVE qualifying samples: an
  // inter-sample gap over 500 ms, a low sample, or an unavailable
  // sample clears it, and a silent feed expires the active level.
  //
  // (a) Two isolated 50+/s samples 5 s apart, nothing between: the
  // drain sees only the latest post, whose window starts with
  // itself — NO tripwire. (W12's first implementation tripped here;
  // its own first test pinned the buggy expectation.)
  {
    PressureGovernor g(cfg);
    Expect(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal,
           "B4a: baseline normal");
    g.ObserveRestoreRate(60.0, t0);
    g.ObserveRestoreRate(60.0, t0 + sec(5));
    Expect(g.Evaluate(Snap(0.10, t0 + sec(5)), t0 + sec(5)) ==
               PressureRung::kNormal,
           "B4a: sparse samples across an unobserved gap never trip");
  }
  // (b) A mid-window gap restarts the sustain window: dense samples
  // for 2 s, a 2 s silence, then dense samples again — the trip
  // comes 5 s after the RESTART, not 5 s after the first sample.
  {
    PressureGovernor g(cfg);
    Expect(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal,
           "B4b: baseline normal");
    for (long long d = 0; d <= 2000; d += 250) {
      g.ObserveRestoreRate(60.0, t0 + ms(d));
      g.Evaluate(Snap(0.10, t0 + ms(d)), t0 + ms(d));
    }
    Expect(g.Rung() == PressureRung::kNormal,
           "B4b: 2 s of dense samples does not trip");
    for (long long d = 4000; d <= 8900; d += 250) {
      g.ObserveRestoreRate(60.0, t0 + ms(d));
      g.Evaluate(Snap(0.10, t0 + ms(d)), t0 + ms(d));
    }
    Expect(g.Rung() == PressureRung::kNormal,
           "B4b: gap restarted the window; 4.9 s after restart, no trip");
    g.ObserveRestoreRate(60.0, t0 + ms(9000));
    Expect(g.Evaluate(Snap(0.10, t0 + ms(9000)), t0 + ms(9000)) ==
               PressureRung::kShed1,
           "B4b: 5 s sustained after the restart trips THRASH");
    // A low sample lifts the floor on the next evaluation.
    g.ObserveRestoreRate(10.0, t0 + ms(9250));
    Expect(g.Evaluate(Snap(0.10, t0 + ms(9250)), t0 + ms(9250)) ==
               PressureRung::kNormal,
           "B4b: rate drop lifts the THRASH floor");
  }
  // (b2) An unavailable sample mid-window also clears the sustain.
  {
    PressureGovernor g(cfg);
    Expect(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal,
           "B4b2: baseline normal");
    for (long long d = 0; d <= 2000; d += 250) {
      g.ObserveRestoreRate(60.0, t0 + ms(d));
      g.Evaluate(Snap(0.10, t0 + ms(d)), t0 + ms(d));
    }
    g.ObserveRestoreRate(std::nullopt, t0 + ms(2250));
    g.Evaluate(Snap(0.10, t0 + ms(2250)), t0 + ms(2250));
    for (long long d = 2500; d <= 7400; d += 250) {
      g.ObserveRestoreRate(60.0, t0 + ms(d));
      g.Evaluate(Snap(0.10, t0 + ms(d)), t0 + ms(d));
    }
    Expect(g.Rung() == PressureRung::kNormal,
           "B4b2: unavailable sample restarted the window, no trip yet");
    g.ObserveRestoreRate(60.0, t0 + ms(7500));
    Expect(g.Evaluate(Snap(0.10, t0 + ms(7500)), t0 + ms(7500)) ==
               PressureRung::kShed1,
           "B4b2: trip comes 5 s after the unavailable sample");
  }
  // (c) The feed dies after activation: the active THRASH level
  // expires on a later evaluation (W8 section 8 — a missing feed
  // disables THRASH; it must not force SHED_1 forever).
  {
    PressureGovernor g(cfg);
    Expect(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal,
           "B4c: baseline normal");
    for (long long d = 0; d <= 5000; d += 250) {
      g.ObserveRestoreRate(60.0, t0 + ms(d));
      g.Evaluate(Snap(0.10, t0 + ms(d)), t0 + ms(d));
    }
    Expect(g.Rung() == PressureRung::kShed1,
           "B4c: dense sustained rate trips THRASH");
    Expect(g.Evaluate(Snap(0.10, t0 + sec(30)), t0 + sec(30)) ==
               PressureRung::kNormal,
           "B4c: dead feed expires; rung returns to the usage rung");
  }
  // THRASH forces AT LEAST SHED_1 and never lowers a higher usage
  // rung: usage alone at SHED_2 stays SHED_2 while THRASH is active.
  {
    PressureGovernor g(cfg);
    Expect(g.Evaluate(Snap(0.96, t0), t0) == PressureRung::kShed2,
           "thrash floor: usage SHED_2 baseline");
    for (long long d = 0; d <= 5000; d += 250) {
      g.ObserveRestoreRate(60.0, t0 + ms(d));
      g.Evaluate(Snap(0.96, t0 + ms(d)), t0 + ms(d));
    }
    Expect(g.Rung() == PressureRung::kShed2,
           "thrash floor: floor never lowers the usage rung");
  }
}

void GovernorLogLines() {
  PressureGovernor g;
  std::vector<std::string> lines;
  g.SetLogSink([&](const std::string& line) { lines.push_back(line); });
  const auto t0 = Clock::time_point{} + std::chrono::seconds(50000);
  g.Evaluate(Snap(0.50, t0), t0);
  g.Evaluate(Snap(0.50, t0), t0);
  Expect(lines.empty(), "log: no transition, no line");
  g.Evaluate(Snap(0.86, t0), t0);
  g.Evaluate(Snap(0.86, t0), t0);
  g.Evaluate(Snap(0.87, t0), t0);
  Expect(lines.size() == 1, "log: one transition, exactly one line");
  Expect(lines[0] ==
             "event=pressure_rung from=NORMAL to=WATCH used_frac=0.860 "
             "psi_some=1.17",
         "log: contract line format with the snapshot's PSI value");
  Expect(g.LastTransitionLine() == lines[0],
         "log: LastTransitionLine mirrors the sink line");
  g.Evaluate(Snap(0.96, t0), t0);
  Expect(lines.size() == 2, "log: cascade transition adds exactly one line");
  Expect(lines[1].find("from=WATCH to=SHED_2") != std::string::npos,
         "log: second line names the cascade step");

  // W19 S4: when PSI is unavailable the line says so — a fabricated
  // psi_some=0.00 for "no data" is never emitted. A REAL zero (PSI
  // present, no stall) still renders as 0.00.
  PressureGovernor g2;
  std::vector<std::string> lines2;
  g2.SetLogSink([&](const std::string& line) { lines2.push_back(line); });
  HeadroomSnapshot no_psi = Snap(0.86, t0);
  no_psi.psi_memory.availability = PsiAvailability::kUnavailable;
  g2.Evaluate(no_psi, t0);
  Expect(lines2.size() == 1 &&
             lines2[0] ==
                 "event=pressure_rung from=NORMAL to=WATCH "
                 "used_frac=0.860 psi_some=unavailable",
         "S4: unavailable PSI is named, never fabricated as zero");
  Expect(FormatPressureRungTransition(PressureRung::kNormal,
                                      PressureRung::kWatch, 0.5,
                                      std::nullopt)
                 .find("psi_some=unavailable") != std::string::npos,
         "S4: formatter renders nullopt as unavailable");
  Expect(FormatPressureRungTransition(PressureRung::kNormal,
                                      PressureRung::kWatch, 0.5,
                                      std::optional<std::uint32_t>(0))
                 .find("psi_some=0.00") != std::string::npos,
         "S4: a measured zero still renders as 0.00");
}

void RefreshCadence() {
  // Throttle behaviour at the default 250 ms cadence, driven through
  // the fake snapshot source (the W7 seam pattern).
  PressureGovernor g;
  const auto t0 = Clock::time_point{} + std::chrono::seconds(60000);
  int pulls = 0;
  g.SetSnapshotSource([&] {
    ++pulls;
    return Snap(0.10, t0);
  });
  g.RefreshIfDue(t0);
  Expect(pulls == 1, "refresh: first call samples");
  g.RefreshIfDue(t0 + std::chrono::milliseconds(249));
  Expect(pulls == 1, "refresh: inside the interval, no new sample");
  g.RefreshIfDue(t0 + std::chrono::milliseconds(250));
  Expect(pulls == 2, "refresh: at the interval, samples again");
  PressureGovernor no_source;
  no_source.RefreshIfDue(t0);  // must be a harmless no-op
  Expect(no_source.Rung() == PressureRung::kNormal,
         "refresh: missing source is a no-op, never an abort");
}

void StaleAndReplayedSnapshots() {
  // W8 sections 3/8 (W19 S10 regression): stale, replayed, or
  // out-of-order snapshots are ignored — they move nothing, and the
  // governor stays live for the next fresh snapshot.
  PressureGovernor g;
  const auto t0 = Clock::time_point{} + std::chrono::seconds(70000);
  const auto ms = [](long long v) { return std::chrono::milliseconds(v); };
  Expect(g.Evaluate(Snap(0.86, t0, 5), t0) == PressureRung::kWatch,
         "stale: first sequenced snapshot evaluates");
  Expect(g.Evaluate(Snap(0.96, t0 + ms(250), 5), t0 + ms(250)) ==
             PressureRung::kWatch,
         "stale: replayed sequence is ignored");
  Expect(g.Evaluate(Snap(0.96, t0 + ms(250), 4), t0 + ms(250)) ==
             PressureRung::kWatch,
         "stale: regressed sequence is ignored");
  Expect(g.Evaluate(Snap(0.96, t0 - ms(500), 9), t0 + ms(250)) ==
             PressureRung::kWatch,
         "stale: out-of-order sampled_at is ignored");
  Expect(g.Evaluate(Snap(0.96, t0 + ms(250), 9), t0 + ms(1251)) ==
             PressureRung::kWatch,
         "stale: snapshot older than the staleness bound is ignored");
  Expect(g.Latest().sequence == 5, "stale: Latest() still holds seq 5");
  Expect(g.Evaluate(Snap(0.96, t0 + ms(1251), 10), t0 + ms(1251)) ==
             PressureRung::kShed2,
         "stale: the next fresh snapshot evaluates normally");
}

void PublicationAndOutput() {
  // RungPublication is produced on EVERY evaluation; entered_at moves
  // only on transitions (W8 section 2). LatestOutput carries the
  // level-triggered hold and the WATCH sampler-rate request.
  PressureGovernor g;
  const auto t0 = Clock::time_point{} + std::chrono::seconds(80000);
  const auto ms = [](long long v) { return std::chrono::milliseconds(v); };
  g.Evaluate(Snap(0.86, t0, 1), t0);
  Expect(g.Publication().rung == PressureRung::kWatch &&
             g.Publication().entered_at == t0,
         "publication: entry stamps entered_at");
  Expect(g.LatestOutput().sample_rate_request ==
             std::chrono::milliseconds(250),
         "publication: WATCH requests 250 ms sampling");
  Expect(!g.LatestOutput().admission_hold && !g.AdmissionHold(),
         "publication: no hold at WATCH");
  g.Evaluate(Snap(0.87, t0 + ms(250), 2), t0 + ms(250));
  Expect(g.Publication().entered_at == t0 &&
             g.Publication().evaluated_at == t0 + ms(250) &&
             g.Publication().usage_fraction_of_t > 0.869,
         "publication: stay re-publishes, entered_at unmoved");
  Expect(g.RungAtomic() == g.Rung(),
         "publication: atomic read agrees with the scheduler read");
  PressureGovernor g2;
  g2.Evaluate(Snap(0.50, t0, 1), t0);
  Expect(!g2.LatestOutput().sample_rate_request.has_value(),
         "publication: NORMAL carries no sampler-rate request");
}

}  // namespace

int main() {
  BudgetMathByteExact();
  SnapshotFractionOfT();
  GovernorThresholdsAndDwell();
  GovernorTripwires();
  GovernorLogLines();
  RefreshCadence();
  StaleAndReplayedSnapshots();
  PublicationAndOutput();
  std::fprintf(stderr, "governor_core_test: %d checks, %d failures\n",
               g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
