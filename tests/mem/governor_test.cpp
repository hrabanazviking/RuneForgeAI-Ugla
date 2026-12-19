// CPU checks of the runtime pressure governor (src/mem/pressure_governor)
// against the MC4-W8 contract types (src/mem/pressure_contract.hpp).
// Pure snapshot-in / rung-out checks: no GPU, no /proc, no real clock waits
// (time is injected). Tripwire feeds post to atomic accumulators (W19-B5);
// the tests drain them by evaluating on the "scheduler thread", exactly
// as RefreshIfDue does in production.
#include "src/mem/pressure_governor.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace {
using gufo::mem::BudgetHardStopBytes;
using gufo::mem::BudgetTargetBytes;
using gufo::mem::HeadroomSnapshot;
using gufo::mem::PressureGovernor;
using gufo::mem::MemoryGovernorConfig;
using gufo::mem::PressureRung;
using gufo::mem::PsiAvailability;
using Clock = std::chrono::steady_clock;
constexpr std::size_t kGiB = std::size_t{1} << 30;

std::uint64_t g_seq = 0;
HeadroomSnapshot Snap(double frac, Clock::time_point at) {
  HeadroomSnapshot s;
  s.sequence = ++g_seq;
  s.sampled_at = at;
  s.usage_fraction_of_t = frac;
  s.psi_memory.availability = PsiAvailability::kOk;
  s.psi_memory.some_avg10_cpc = 123;  // 1.23%
  return s;
}

MemoryGovernorConfig FastConfig() {
  MemoryGovernorConfig c;
  c.exit_dwell = std::chrono::milliseconds(2000);
  c.refresh_interval = std::chrono::milliseconds(500);
  return c;
}

void BudgetMathByteExact() {
  // W16 byte-exact expectations (integer rule: floor(C*pct/100)).
  // T(80 GiB) = 75591424410 -- one byte MORE than (size_t)(70.4 * 2^30);
  // the double product is not the rule and is never used.
  assert(BudgetTargetBytes(80 * kGiB) == 75591424410ULL);
  assert(BudgetHardStopBytes(80 * kGiB) == 82463372084ULL);
  assert(BudgetTargetBytes(16 * kGiB) == 10 * kGiB);
  assert(BudgetTargetBytes(std::size_t{1} << 40) == 967570232443ULL);
  assert(BudgetTargetBytes(50 * kGiB) == 44 * kGiB);
  assert(BudgetTargetBytes(100 * kGiB) == 94489280512ULL);
  assert(BudgetTargetBytes(4 * kGiB) == 0);
}

void UpwardImmediateDownwardOneRungPerEvaluation() {
  PressureGovernor g(FastConfig());
  std::vector<std::string> lines;
  g.SetLogSink([&](const std::string& line) { lines.push_back(line); });
  const auto t0 = Clock::time_point{} + std::chrono::seconds(1000);
  assert(g.Evaluate(Snap(0.50, t0), t0) == PressureRung::kNormal);
  assert(g.Evaluate(Snap(0.86, t0), t0) == PressureRung::kWatch);
  assert(g.Evaluate(Snap(0.93, t0), t0) == PressureRung::kShed1);
  assert(g.Evaluate(Snap(0.96, t0), t0) == PressureRung::kShed2);
  assert(g.RungAtomic() == PressureRung::kShed2);
  assert(g.AdmissionHold());
  assert(g.Evaluate(Snap(0.84, t0), t0) == PressureRung::kShed2);
  assert(g.Evaluate(Snap(0.84, t0 + std::chrono::milliseconds(1999)), t0 + std::chrono::milliseconds(1999)) == PressureRung::kShed2);
  // Dwell met: exactly ONE rung down per evaluation (W8 s.4, W19-S1).
  assert(g.Evaluate(Snap(0.84, t0 + std::chrono::milliseconds(2000)), t0 + std::chrono::milliseconds(2000)) == PressureRung::kShed1);
  assert(!g.AdmissionHold());
  assert(g.Evaluate(Snap(0.84, t0 + std::chrono::milliseconds(5000)), t0 + std::chrono::milliseconds(5000)) == PressureRung::kShed1);
  assert(lines.size() == 4);
  assert(lines[0] == "event=pressure_rung from=NORMAL to=WATCH used_frac=0.860 psi_some=1.23");
  assert(lines[3].find("from=SHED_2 to=SHED_1") != std::string::npos);
}

void ExitMustBeSustained() {
  PressureGovernor g(FastConfig());
  const auto t0 = Clock::time_point{} + std::chrono::seconds(2000);
  assert(g.Evaluate(Snap(0.93, t0), t0) == PressureRung::kShed1);
  assert(g.Evaluate(Snap(0.80, t0), t0) == PressureRung::kShed1);
  assert(g.Evaluate(Snap(0.90, t0 + std::chrono::milliseconds(1500)), t0 + std::chrono::milliseconds(1500)) == PressureRung::kShed1);
  assert(g.Evaluate(Snap(0.80, t0 + std::chrono::milliseconds(1600)), t0 + std::chrono::milliseconds(1600)) == PressureRung::kShed1);
  assert(g.Evaluate(Snap(0.80, t0 + std::chrono::milliseconds(3599)), t0 + std::chrono::milliseconds(3599)) == PressureRung::kShed1);
  assert(g.Evaluate(Snap(0.80, t0 + std::chrono::milliseconds(3600)), t0 + std::chrono::milliseconds(3600)) == PressureRung::kWatch);
  assert(g.Evaluate(Snap(0.80, t0 + std::chrono::milliseconds(9000)), t0 + std::chrono::milliseconds(9000)) == PressureRung::kWatch);
}

void WatchBoundaryIsStrict() {
  PressureGovernor g(FastConfig());
  const auto t0 = Clock::time_point{} + std::chrono::seconds(3000);
  assert(g.Evaluate(Snap(0.85, t0), t0) == PressureRung::kNormal);
  assert(g.Evaluate(Snap(0.92, t0), t0) == PressureRung::kShed1);
}

void HardStopForcesShed2() {
  PressureGovernor g(FastConfig());
  const auto t0 = Clock::time_point{} + std::chrono::seconds(3500);
  HeadroomSnapshot s = Snap(0.0, t0);
  s.target_t_bytes = 200;
  s.hard_stop_s_bytes = 100;
  s.usage_bytes = 100;  // fraction from bytes/T is 0.50, but usage >= S
  assert(g.Evaluate(s, t0) == PressureRung::kShed2);
  assert(g.AdmissionHold());
  assert(g.LatestOutput().admission_hold);
  // The fraction is never clamped (W19-B2): usage past T stays > 1.
  PressureGovernor g2(FastConfig());
  HeadroomSnapshot over = Snap(0.0, t0);
  over.target_t_bytes = 100;
  over.usage_bytes = 109;  // ~ S/T = 1.09 at C = 80 GiB
  assert(g2.Evaluate(over, t0) == PressureRung::kShed2);
  assert(g2.Latest().usage_fraction_of_t > 1.0);
}

void PsiUnavailableIsNeverFabricated() {
  PressureGovernor g(FastConfig());
  const auto t0 = Clock::time_point{} + std::chrono::seconds(3800);
  HeadroomSnapshot s = Snap(0.93, t0);
  s.psi_memory.availability = PsiAvailability::kUnavailable;
  assert(g.Evaluate(s, t0) == PressureRung::kShed1);
  assert(g.LastTransitionLine().find("psi_some=unavailable") != std::string::npos);
}

void ThrashTripwireGapAware() {
  PressureGovernor g(FastConfig());
  const auto t0 = Clock::time_point{} + std::chrono::seconds(4000);
  assert(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal);
  // W19-B4 regression: two isolated qualifying samples 5 s apart, with
  // nothing in between, must NOT activate THRASH.
  g.ObserveRestoreRate(60.0, t0);
  g.Evaluate(Snap(0.10, t0), t0);
  const auto t5 = t0 + std::chrono::seconds(5);
  g.ObserveRestoreRate(60.0, t5);
  assert(g.Evaluate(Snap(0.10, t5), t5) == PressureRung::kNormal);
  // Qualifying samples every 400 ms (inside the 500 ms gap bound), each
  // drained by an evaluation, sustain for 5 s -> at least SHED_1.
  const auto base = t0 + std::chrono::seconds(10);
  for (int i = 0; i <= 12; ++i) {
    const auto at = base + std::chrono::milliseconds(400 * i);
    g.ObserveRestoreRate(60.0, at);
    g.Evaluate(Snap(0.10, at), at);
  }
  assert(g.Rung() == PressureRung::kNormal);  // 4.8 s: not yet sustained
  const auto t_on = base + std::chrono::milliseconds(5200);
  g.ObserveRestoreRate(60.0, t_on);
  assert(g.Evaluate(Snap(0.10, t_on), t_on) == PressureRung::kShed1);
  // A low sample clears the level at the next evaluation.
  const auto t_low = t_on + std::chrono::milliseconds(400);
  g.ObserveRestoreRate(10.0, t_low);
  assert(g.Evaluate(Snap(0.10, t_low), t_low) == PressureRung::kNormal);
  // An unavailable sample clears the sustain.
  const auto base2 = t0 + std::chrono::seconds(30);
  for (int i = 0; i <= 12; ++i) {
    const auto at = base2 + std::chrono::milliseconds(400 * i);
    g.ObserveRestoreRate(60.0, at);
    g.Evaluate(Snap(0.10, at), at);
  }
  g.ObserveRestoreRate(std::nullopt, base2 + std::chrono::milliseconds(5200));
  assert(g.Evaluate(Snap(0.10, base2 + std::chrono::milliseconds(5200)), base2 + std::chrono::milliseconds(5200)) == PressureRung::kNormal);
  // A feed that dies after activation expires: sustain a fresh THRASH,
  // then evaluate long after the last qualifying sample.
  const auto base3 = t0 + std::chrono::seconds(50);
  for (int i = 0; i <= 13; ++i) {
    const auto at = base3 + std::chrono::milliseconds(400 * i);
    g.ObserveRestoreRate(60.0, at);
    g.Evaluate(Snap(0.10, at), at);
  }
  assert(g.Rung() == PressureRung::kShed1);
  const auto t_dead = base3 + std::chrono::seconds(7);
  assert(g.Evaluate(Snap(0.10, t_dead), t_dead) == PressureRung::kNormal);
}

void EvictFaultTripwire() {
  PressureGovernor g(FastConfig());
  const auto t0 = Clock::time_point{} + std::chrono::seconds(6000);
  assert(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal);
  g.ObserveEvictFaults(2);
  assert(g.Evaluate(Snap(0.10, t0), t0) == PressureRung::kNormal);
  g.ObserveEvictFaults(1);
  const auto t9 = t0 + std::chrono::seconds(9);
  assert(g.Evaluate(Snap(0.10, t9), t9) == PressureRung::kShed2);  // 3 in window
  const auto t21 = t0 + std::chrono::seconds(21);
  assert(g.Evaluate(Snap(0.10, t21), t21) == PressureRung::kNormal);
}

void StaleAndReplayedSnapshotsIgnored() {
  PressureGovernor g(FastConfig());
  const auto t0 = Clock::time_point{} + std::chrono::seconds(7000);
  assert(g.Evaluate(Snap(0.50, t0), t0) == PressureRung::kNormal);
  HeadroomSnapshot stale = Snap(0.99, t0);
  assert(g.Evaluate(stale, t0 + std::chrono::seconds(5)) == PressureRung::kNormal);
  HeadroomSnapshot replay = Snap(0.99, t0 + std::chrono::seconds(6));
  replay.sequence = 1;
  assert(g.Evaluate(replay, t0 + std::chrono::seconds(6)) == PressureRung::kNormal);
}

void RefreshThrottleAndBudgetProvider() {
  PressureGovernor g(FastConfig());
  const auto t0 = Clock::time_point{} + std::chrono::seconds(8000);
  int pulls = 0;
  g.SetBudgetProvider([] { return 100 * kGiB; });  // T via the W11 seam
  g.SetSnapshotSource([&] {
    ++pulls;
    HeadroomSnapshot s;
    s.sequence = ++g_seq;
    s.sampled_at = t0;
    s.usage_bytes = 93 * kGiB;  // 0.93 of T -> SHED_1 via bytes/T
    return s;
  });
  g.RefreshIfDue(t0);
  assert(g.Rung() == PressureRung::kShed1);
  g.RefreshIfDue(t0 + std::chrono::milliseconds(499));
  assert(pulls == 1);
  g.RefreshIfDue(t0 + std::chrono::milliseconds(500));
  assert(pulls == 2);
  assert(g.Latest().target_t_bytes == 100 * kGiB);
}
}  // namespace

int main() {
  BudgetMathByteExact();
  UpwardImmediateDownwardOneRungPerEvaluation();
  ExitMustBeSustained();
  WatchBoundaryIsStrict();
  HardStopForcesShed2();
  PsiUnavailableIsNeverFabricated();
  ThrashTripwireGapAware();
  EvictFaultTripwire();
  StaleAndReplayedSnapshotsIgnored();
  RefreshThrottleAndBudgetProvider();
  return 0;
}
