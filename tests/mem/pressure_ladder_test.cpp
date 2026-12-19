// CPU checks of the conformed pure ladder (src/mem/pressure_ladder)
// against the ONE W8 contract (src/mem/pressure_contract.hpp,
// MemoryGovernorConfig). Replaces the MC5 draft skeleton: the draft's
// PressureSnapshot / dwell=0 / literal thresholds are superseded by the
// Gate 0 signed contract -- dwell is config (default 3000 ms), every
// number comes from MemoryGovernorConfig, the snapshot is
// HeadroomSnapshot. Trace obligations T1-T12 from MC5-W5 section 11 are
// implemented below in conformed form (dwell-gated descent).
//
// Standard trace constants: T = 1000 B, S = 1100 B (S/T = 1.1, the
// C = 80 GiB shape), baselines pass 1024 / micro 8 (config defaults),
// dt injected, no real clock waits.
#include "src/mem/pressure_ladder.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <optional>

namespace {
using gufo::mem::HeadroomSnapshot;
using gufo::mem::LadderEvaluator;
using gufo::mem::MemoryGovernorConfig;
using gufo::mem::PressureRung;
using gufo::mem::TripwireConditioner;
using Clock = std::chrono::steady_clock;

std::uint64_t g_seq = 0;
HeadroomSnapshot Snap(double frac, Clock::time_point at) {
  HeadroomSnapshot s;
  s.sequence = ++g_seq;
  s.sampled_at = at;
  s.target_t_bytes = 1000;
  s.hard_stop_s_bytes = 1100;
  s.usage_bytes = static_cast<std::uint64_t>(frac * 1000.0);
  s.restore_rate_per_s = 0.0;
  s.evict_fault_events_10s = 0;
  return s;
}

void ClimbAndCaps() {  // T1 conformed
  LadderEvaluator ev(MemoryGovernorConfig{});
  const auto t0 = Clock::time_point{} + std::chrono::seconds(100);
  auto r = ev.Evaluate(Snap(0.50, t0), t0);
  assert(r.output.rung == PressureRung::kNormal);
  assert(!r.output.pass_width_cap && !r.output.micro_batch_cap);
  assert(!r.output.admission_hold);
  r = ev.Evaluate(Snap(0.86, t0), t0);
  assert(r.output.rung == PressureRung::kWatch);
  assert(r.output.sample_rate_request == std::chrono::milliseconds(250));
  r = ev.Evaluate(Snap(0.93, t0), t0);
  assert(r.output.rung == PressureRung::kShed1);
  assert(r.output.pass_width_cap == 512u);  // 1024 / 2, once per entry
  assert(!r.output.micro_batch_cap);
  r = ev.Evaluate(Snap(0.96, t0), t0);
  assert(r.output.rung == PressureRung::kShed2);
  assert(r.output.pass_width_cap == 512u);  // not re-halved
  assert(r.output.micro_batch_cap == 4u);   // cumulative on top of SHED_1
  assert(r.output.admission_hold);          // iff rung == kShed2
  assert(r.transition.occurred && r.transition.to == PressureRung::kShed2);
}

void DwellGatedOneRungDescent() {  // T2 conformed (dwell 3000 ms)
  LadderEvaluator ev(MemoryGovernorConfig{});
  const auto t0 = Clock::time_point{} + std::chrono::seconds(200);
  assert(ev.Evaluate(Snap(0.96, t0), t0).output.rung == PressureRung::kShed2);
  // Exit fraction for SHED_2 is < 0.85; 0.84 qualifies but must sustain.
  assert(ev.Evaluate(Snap(0.84, t0), t0).output.rung == PressureRung::kShed2);
  const auto t1 = t0 + std::chrono::milliseconds(2999);
  assert(ev.Evaluate(Snap(0.84, t1), t1).output.rung == PressureRung::kShed2);
  const auto t2 = t0 + std::chrono::milliseconds(3000);
  auto r = ev.Evaluate(Snap(0.84, t2), t2);
  assert(r.output.rung == PressureRung::kShed1);  // exactly ONE rung down
  assert(!r.output.micro_batch_cap);              // 4 doubled to 8 = baseline
  assert(r.output.pass_width_cap == 512u);
  assert(!r.output.admission_hold);
  // Bounce above the exit line restarts the dwell.
  const auto t3 = t2 + std::chrono::milliseconds(100);
  assert(ev.Evaluate(Snap(0.90, t3), t3).output.rung == PressureRung::kShed1);
  const auto t4 = t3 + std::chrono::milliseconds(100);
  assert(ev.Evaluate(Snap(0.80, t4), t4).output.rung == PressureRung::kShed1);
  const auto t5 = t4 + std::chrono::milliseconds(3000);
  r = ev.Evaluate(Snap(0.80, t5), t5);
  assert(r.output.rung == PressureRung::kWatch);
  assert(!r.output.pass_width_cap);  // 512 doubled to 1024 = baseline
  const auto t6 = t5 + std::chrono::milliseconds(3000);
  // WATCH exit needs < 0.78 sustained; 0.80 does not qualify.
  assert(ev.Evaluate(Snap(0.80, t6), t6).output.rung == PressureRung::kWatch);
  const auto t7 = t6 + std::chrono::milliseconds(3000);
  assert(ev.Evaluate(Snap(0.50, t7), t7).output.rung == PressureRung::kWatch);
  const auto t8 = t7 + std::chrono::milliseconds(3000);
  assert(ev.Evaluate(Snap(0.50, t8), t8).output.rung == PressureRung::kNormal);
}

void Boundaries() {  // T10: 0.85 strict >, 0.92/0.95 inclusive, exits strict <
  LadderEvaluator ev(MemoryGovernorConfig{});
  const auto t0 = Clock::time_point{} + std::chrono::seconds(300);
  assert(ev.Evaluate(Snap(0.85, t0), t0).output.rung == PressureRung::kNormal);
  assert(ev.Evaluate(Snap(0.92, t0), t0).output.rung == PressureRung::kShed1);
  LadderEvaluator ev2(MemoryGovernorConfig{});
  assert(ev2.Evaluate(Snap(0.95, t0), t0).output.rung == PressureRung::kShed2);
  // 0.82 does NOT exit SHED_1 (exit is < 0.82), even past the dwell.
  const auto t1 = t0 + std::chrono::seconds(10);
  assert(ev.Evaluate(Snap(0.82, t1), t1).output.rung == PressureRung::kShed1);
}

void Floors() {  // T11: pass floor 128, micro floor 1
  MemoryGovernorConfig c;
  c.baseline_pass_width = 256;
  c.baseline_micro_batch = 1;
  LadderEvaluator ev(c);
  const auto t0 = Clock::time_point{} + std::chrono::seconds(400);
  auto r = ev.Evaluate(Snap(0.96, t0), t0);
  assert(r.output.rung == PressureRung::kShed2);
  assert(r.output.pass_width_cap == 128u);
  assert(r.output.micro_batch_cap == 1u);
}

void ThrashGapAware() {  // T5/T6 conformed via the snapshot feed
  LadderEvaluator ev(MemoryGovernorConfig{});
  const auto t0 = Clock::time_point{} + std::chrono::seconds(500);
  // Two isolated qualifying samples 5 s apart must NOT activate THRASH.
  HeadroomSnapshot a = Snap(0.10, t0);
  a.restore_rate_per_s = 60.0;
  assert(ev.Evaluate(a, t0).output.rung == PressureRung::kNormal);
  const auto t5 = t0 + std::chrono::seconds(5);
  HeadroomSnapshot b = Snap(0.10, t5);
  b.restore_rate_per_s = 60.0;
  assert(ev.Evaluate(b, t5).output.rung == PressureRung::kNormal);
  // Sustained qualifying samples every 400 ms for 5 s => at least SHED_1.
  const auto base = t0 + std::chrono::seconds(10);
  gufo::mem::LadderStepResult r;
  for (int i = 0; i <= 13; ++i) {
    const auto at = base + std::chrono::milliseconds(400 * i);
    HeadroomSnapshot s = Snap(0.10, at);
    s.restore_rate_per_s = 60.0;
    r = ev.Evaluate(s, at);
  }
  assert(r.output.rung == PressureRung::kShed1);
  assert(r.thrash_active);
  // An unavailable sample clears the level.
  const auto t6 = base + std::chrono::milliseconds(5600);
  HeadroomSnapshot u = Snap(0.10, t6);
  u.restore_rate_per_s = std::nullopt;
  assert(ev.Evaluate(u, t6).output.rung == PressureRung::kNormal);
  // Feed death expires: conditioner level dies after the gap bound.
  TripwireConditioner tc(MemoryGovernorConfig{});
  for (int i = 0; i <= 13; ++i)
    tc.ObserveRestoreRate(60.0, base + std::chrono::milliseconds(400 * i));
  assert(tc.ThrashActive(base + std::chrono::milliseconds(5200)));
  assert(!tc.ThrashActive(base + std::chrono::seconds(8)));
}

void EvictFault() {  // T7 conformed: MC4 pre-windowed count as a level
  LadderEvaluator ev(MemoryGovernorConfig{});
  const auto t0 = Clock::time_point{} + std::chrono::seconds(600);
  HeadroomSnapshot s = Snap(0.10, t0);
  s.evict_fault_events_10s = 2;
  assert(ev.Evaluate(s, t0).output.rung == PressureRung::kNormal);
  HeadroomSnapshot s3 = Snap(0.10, t0);
  s3.evict_fault_events_10s = 3;
  auto r = ev.Evaluate(s3, t0);
  assert(r.output.rung == PressureRung::kShed2);
  assert(r.evict_fault_active && r.output.admission_hold);
  // Conditioner windowing: 3 in 10 s active, aged out after the window.
  TripwireConditioner tc(MemoryGovernorConfig{});
  tc.ObserveEvictFaults(2, t0);
  assert(!tc.EvictActive(t0));
  tc.ObserveEvictFaults(1, t0 + std::chrono::seconds(9));
  assert(tc.EvictActive(t0 + std::chrono::seconds(9)));
  assert(!tc.EvictActive(t0 + std::chrono::seconds(21)));
}

void HardStopUnclamped() {  // T8: usage >= S forces SHED_2, frac > 1.0
  LadderEvaluator ev(MemoryGovernorConfig{});
  const auto t0 = Clock::time_point{} + std::chrono::seconds(700);
  HeadroomSnapshot s = Snap(0.0, t0);
  s.usage_bytes = 1100;  // == S, fraction 1.10 of T
  auto r = ev.Evaluate(s, t0);
  assert(r.output.rung == PressureRung::kShed2);
  assert(r.hard_stop_active && r.output.admission_hold);
  assert(r.output.usage_fraction_of_t > 1.0);  // never clamped
  assert(r.output.pass_width_cap == 512u && r.output.micro_batch_cap == 4u);
}

void RejectedSnapshots() {  // T12: seq 0, replay, stale hold state
  LadderEvaluator ev(MemoryGovernorConfig{});
  const auto t0 = Clock::time_point{} + std::chrono::seconds(800);
  HeadroomSnapshot zero = Snap(0.96, t0);
  zero.sequence = 0;
  auto r = ev.Evaluate(zero, t0);
  assert(r.snapshot_rejected && r.output.rung == PressureRung::kNormal);
  HeadroomSnapshot good = Snap(0.93, t0);
  assert(ev.Evaluate(good, t0).output.rung == PressureRung::kShed1);
  HeadroomSnapshot replay = Snap(0.10, t0);
  replay.sequence = good.sequence;
  r = ev.Evaluate(replay, t0);
  assert(r.snapshot_rejected && r.output.rung == PressureRung::kShed1);
  HeadroomSnapshot stale = Snap(0.10, t0);
  r = ev.Evaluate(stale, t0 + std::chrono::seconds(5));  // age > stale_ms
  assert(r.snapshot_rejected && r.output.rung == PressureRung::kShed1);
}
}  // namespace

int main() {
  ClimbAndCaps();
  DwellGatedOneRungDescent();
  Boundaries();
  Floors();
  ThrashGapAware();
  EvictFault();
  HardStopUnclamped();
  RejectedSnapshots();
  return 0;
}
