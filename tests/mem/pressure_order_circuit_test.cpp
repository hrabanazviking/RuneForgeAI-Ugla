// D5: pressure behaviour order + operation-rate budget + GPU circuit.
#include <cassert>
#include <cstdint>

#include "src/mem/gpu_admission_circuit.hpp"
#include "src/mem/op_rate_budget.hpp"
#include "src/mem/pressure_behaviour.hpp"
#include "src/mem/pressure_governor.hpp"
namespace {
using namespace gufo::mem;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
using Clock = std::chrono::steady_clock;
Clock::time_point T0() {
  return Clock::time_point{} + std::chrono::hours(1);
}
Clock::time_point At(Clock::time_point t, std::int64_t ms) {
  return t + std::chrono::milliseconds(ms);
}

// ---------- 1. Pressure behaviour order ----------
void RungMapping() {
  assert(TargetStageForRung(PressureRung::kNormal) == PressureStage::kNone);
  assert(TargetStageForRung(PressureRung::kWatch) ==
         PressureStage::kSpeculationPaused);
  assert(TargetStageForRung(PressureRung::kShed1) ==
         PressureStage::kThroughputReduced);
  assert(TargetStageForRung(PressureRung::kShed2) ==
         PressureStage::kPersistentShed);
}
void OrderingStages() {
  PressureBehaviourOrder o;
  assert(o.stage() == PressureStage::kNone);
  assert(!o.CanShedPersistent());
  auto a0 = o.Actions();
  assert(!a0.pause_speculation && !a0.shed_persistent);
  // Stage 1 first: speculation + prefix publications pause.
  auto t1 = o.Engage(PressureStage::kSpeculationPaused);
  assert(t1.engaged.size() == 2);
  assert(t1.engaged[0] == BehaviourAction::kPauseSpeculation);
  assert(t1.engaged[1] == BehaviourAction::kPausePrefixPublications);
  assert(t1.released.empty());
  assert(!o.CanShedPersistent());  // stage 3 unreachable from stage 1 API
  auto a1 = o.Actions();
  assert(a1.pause_speculation && a1.pause_prefix_publications);
  assert(!a1.reduce_prefill_chunk && !a1.shed_persistent);
  // Jump 1 -> 3 passes through stage 2 in order.
  auto t3 = o.Engage(PressureStage::kPersistentShed);
  assert(t3.engaged.size() == 3);
  assert(t3.engaged[0] == BehaviourAction::kReducePrefillChunk);
  assert(t3.engaged[1] == BehaviourAction::kReduceConcurrency);
  assert(t3.engaged[2] == BehaviourAction::kShedPersistent);
  assert(o.CanShedPersistent());
  auto a3 = o.Actions();
  assert(a3.pause_speculation && a3.reduce_prefill_chunk && a3.shed_persistent);
  // Re-engaging the same stage is a no-op.
  auto tn = o.Engage(PressureStage::kPersistentShed);
  assert(!tn.moved() && tn.engaged.empty() && tn.released.empty());
}
void DirectJumpEngagesEveryStageInOrder() {
  PressureBehaviourOrder o;
  auto t = o.Engage(PressureStage::kPersistentShed);
  assert(t.engaged.size() == 5);
  assert(t.engaged[0] == BehaviourAction::kPauseSpeculation);
  assert(t.engaged[1] == BehaviourAction::kPausePrefixPublications);
  assert(t.engaged[2] == BehaviourAction::kReducePrefillChunk);
  assert(t.engaged[3] == BehaviourAction::kReduceConcurrency);
  assert(t.engaged[4] == BehaviourAction::kShedPersistent);
}
void UnwindIsExactReverse() {
  PressureBehaviourOrder o;
  o.Engage(PressureStage::kPersistentShed);
  // Partial unwind to stage 2: only shedding ceases.
  auto p = o.Engage(PressureStage::kThroughputReduced);
  assert(p.released.size() == 1);
  assert(p.released[0] == BehaviourRelease::kCeasePersistentShed);
  assert(!o.CanShedPersistent());
  assert(o.Actions().pause_speculation);  // stage 1 still engaged
  // Full unwind: reverse order -- stage 2 releases before stage 1.
  o.Engage(PressureStage::kPersistentShed);
  auto t = o.Engage(PressureStage::kNone);
  assert(t.released.size() == 5);
  assert(t.released[0] == BehaviourRelease::kCeasePersistentShed);
  assert(t.released[1] == BehaviourRelease::kRestoreConcurrency);
  assert(t.released[2] == BehaviourRelease::kRestorePrefillChunk);
  assert(t.released[3] == BehaviourRelease::kResumePrefixPublications);
  assert(t.released[4] == BehaviourRelease::kResumeSpeculation);
  assert(o.stage() == PressureStage::kNone);
}

// ---------- 2. Operation-rate budget ----------
MemoryGovernorConfig SmallRateConfig() {
  MemoryGovernorConfig c;
  c.op_rate_migration_capacity = 4;
  c.op_rate_migration_refill_per_s = 2;
  c.op_rate_registration_capacity = 2;
  c.op_rate_registration_refill_per_s = 1;
  c.op_rate_map_unmap_capacity = 3;
  c.op_rate_map_unmap_refill_per_s = 3;
  return c;
}
void RateBudgetLegs() {
  OpRateBudget b(SmallRateConfig());
  const auto t0 = T0();
  // Burst admitted exactly to budget.
  auto d = b.TryConsume(OpClass::kMigration, 4, t0);
  assert(d.admitted && d.reason == "admitted");
  assert(d.available_milli_tokens == 0);
  // Excess deferred whole, with reason and exact retry delay:
  // deficit 1000 milli-tokens at 2 milli/ms = 500 ms.
  d = b.TryConsume(OpClass::kMigration, 1, t0);
  assert(!d.admitted && d.reason == kOpRateBudgetExceeded);
  assert(d.retry_after_ms == 500);
  auto cm = b.CountersFor(OpClass::kMigration);
  assert(cm.consumed_ops == 4 && cm.deferred_ops == 1 &&
         cm.deferred_calls == 1);
  // Per-class isolation: registration budget untouched.
  d = b.TryConsume(OpClass::kRegistration, 2, t0);
  assert(d.admitted);
  d = b.TryConsume(OpClass::kMapUnmap, 3, t0);
  assert(d.admitted);
  // Refill restores: +500 ms refills exactly 1 migration token.
  d = b.TryConsume(OpClass::kMigration, 1, At(t0, 500));
  assert(d.admitted);
  // Refill caps at capacity: after 10 s idle, only 4 fit.
  d = b.TryConsume(OpClass::kMigration, 5, At(t0, 10500));
  assert(!d.admitted && d.reason == kOpRateBudgetExceeded);
  d = b.TryConsume(OpClass::kMigration, 4, At(t0, 10500));
  assert(d.admitted);
  cm = b.CountersFor(OpClass::kMigration);
  assert(cm.consumed_ops == 9 && cm.deferred_ops == 6);
  // Peek agrees with the bucket without consuming.
  assert(b.AvailableMilliTokens(OpClass::kRegistration, At(t0, 10500)) == 2000);
}

// ---------- 3. GPU admission circuit ----------
MemoryGovernorConfig CircuitConfig() {
  MemoryGovernorConfig c;
  c.gpu_wedge_stall_bound_ms = 1000;
  c.gpu_circuit_close_dwell_ms = 500;
  return c;
}
FenceProgressSample Sample(std::uint64_t seq, std::uint64_t out) {
  FenceProgressSample s;
  s.fence_seq_completed = seq;
  s.work_outstanding = out;
  return s;
}
void CircuitSuspectedOnlyDoesNotOpen() {
  GpuAdmissionCircuit c(CircuitConfig());
  const auto t0 = T0();
  c.Observe(Sample(10, 3), t0);           // baseline
  c.Observe(Sample(10, 3), At(t0, 400));  // stall timing starts
  c.Observe(Sample(10, 3), At(t0, 900));  // 500 ms frozen < 1000 bound
  assert(c.state() == CircuitState::kClosed);
  assert(c.SuspectedStall(At(t0, 900)));
  assert(c.StalledDurationMs(At(t0, 900)) == 500);
  auto d = c.CheckAdmission();
  assert(d.admitted && d.reason == "admitted");
  assert(c.counters().verified_wedges == 0);
}
void CircuitVerifiedWedgeOpensAndClosesOnProgress() {
  GpuAdmissionCircuit c(CircuitConfig());
  const auto t0 = T0();
  c.Observe(Sample(10, 3), t0);
  c.Observe(Sample(10, 3), At(t0, 100));   // stall starts
  c.Observe(Sample(10, 3), At(t0, 1100));  // 1000 ms frozen = verified
  assert(c.state() == CircuitState::kOpen);
  assert(c.counters().verified_wedges == 1 && c.counters().circuit_opens == 1);
  auto d = c.CheckAdmission();
  assert(!d.admitted && d.reason == kGpuAdmissionCircuitOpen);
  assert(c.counters().refused_admissions == 1);
  // Memory-side recovery is invisible here: work draining (no
  // outstanding) does NOT close the circuit; only progress does.
  c.Observe(Sample(10, 0), At(t0, 2000));
  assert(c.state() == CircuitState::kOpen);
  assert(!c.CheckAdmission().admitted);
  // Progress resumes: dwell state, still open.
  c.Observe(Sample(11, 2), At(t0, 3000));
  assert(c.state() == CircuitState::kOpenDwell);
  assert(!c.CheckAdmission().admitted);
  // Dwell not yet held: still open at +250 ms.
  c.Observe(Sample(11, 0), At(t0, 3250));
  assert(c.state() == CircuitState::kOpenDwell);
  // Progress again after the dwell held: circuit closes, admissions
  // resume.
  c.Observe(Sample(12, 1), At(t0, 3500));
  assert(c.state() == CircuitState::kClosed);
  assert(c.counters().circuit_closes == 1);
  d = c.CheckAdmission();
  assert(d.admitted);
}
void CircuitDwellVoidedByRefreeze() {
  GpuAdmissionCircuit c(CircuitConfig());
  const auto t0 = T0();
  c.Observe(Sample(1, 1), t0);
  c.Observe(Sample(1, 1), At(t0, 10));
  c.Observe(Sample(1, 1), At(t0, 1010));  // verified wedge, open
  assert(c.state() == CircuitState::kOpen);
  c.Observe(Sample(2, 1), At(t0, 2000));  // progress -> dwell
  assert(c.state() == CircuitState::kOpenDwell);
  c.Observe(Sample(2, 1), At(t0, 2100));     // frozen again with work
  assert(c.state() == CircuitState::kOpen);  // dwell void
  assert(!c.CheckAdmission().admitted);
}
void CircuitIdleNeverWedges() {
  GpuAdmissionCircuit c(CircuitConfig());
  const auto t0 = T0();
  c.Observe(Sample(5, 0), t0);
  c.Observe(Sample(5, 0), At(t0, 60000));  // frozen fence, nothing owed
  assert(c.state() == CircuitState::kClosed);
  assert(c.CheckAdmission().admitted);
  assert(c.counters().verified_wedges == 0);
}

// ---------- Governor composition ----------
HeadroomSnapshot Snap(std::uint64_t seq, std::uint64_t T, std::uint64_t u,
                      Clock::time_point at) {
  HeadroomSnapshot s;
  s.sequence = seq;
  s.sampled_at = at;
  s.target_t_bytes = T;
  s.usage_bytes = u;
  return s;
}
void GovernorLegs() {
  const auto t0 = T0();
  PhaseForecastInputs small;
  small.kv_reservation_bytes = 1 * kGiB;
  // Ample headroom + healthy fences: admitted, circuit closed.
  {
    PressureGovernor gov;
    gov.Evaluate(Snap(1, 100 * kGiB, 10 * kGiB, t0), t0);
    gov.ObserveFenceProgress(Sample(7, 1), t0);
    gov.ObserveFenceProgress(Sample(8, 1), At(t0, 100));
    auto d = gov.CheckPhaseAdmissionWithCircuit(small, false, t0);
    assert(d.admitted());
    assert(d.circuit_evaluated && d.circuit.admitted);
    assert(gov.Circuit().state() == CircuitState::kClosed);
    // Behaviour surface follows the published rung (NORMAL here).
    auto bt = gov.ApplyCurrentRungBehaviour();
    assert(!bt.moved() && gov.BehaviourOrder().stage() == PressureStage::kNone);
    auto bt2 = gov.ApplyPressureBehaviour(PressureRung::kShed2);
    assert(bt2.engaged.size() == 5 && gov.BehaviourOrder().CanShedPersistent());
    // Governor-owned op budget consumes and defers by reason.
    auto od = gov.TryConsumeOp(OpClass::kMigration, 64, t0);
    assert(od.admitted);
    od = gov.TryConsumeOp(OpClass::kMigration, 1, t0);
    assert(!od.admitted && od.reason == kOpRateBudgetExceeded);
  }
  // Ample headroom + VERIFIED wedge: refused with the wedge reason.
  {
    PressureGovernor gov;  // default bound 10000 ms, dwell 5000 ms
    gov.Evaluate(Snap(1, 100 * kGiB, 10 * kGiB, t0), t0);
    gov.ObserveFenceProgress(Sample(3, 2), t0);
    gov.ObserveFenceProgress(Sample(3, 2), At(t0, 100));
    gov.ObserveFenceProgress(Sample(3, 2), At(t0, 10100));  // verified
    assert(gov.Circuit().state() == CircuitState::kOpen);
    auto d = gov.CheckPhaseAdmissionWithCircuit(small, false, t0);
    assert(d.phase.admitted());  // memory side would admit
    assert(d.circuit_evaluated && !d.circuit.admitted);
    assert(!d.admitted() && d.reason() == kGpuAdmissionCircuitOpen);
  }
  // Memory-full + fences healthy: refused with the MEMORY reason,
  // circuit leg unevaluated and circuit stays closed.
  {
    PressureGovernor gov;
    gov.Evaluate(Snap(1, 100 * kGiB, 95 * kGiB, t0), t0);
    gov.ObserveFenceProgress(Sample(3, 1), t0);
    gov.ObserveFenceProgress(Sample(4, 1), At(t0, 100));
    PhaseForecastInputs big;
    big.kv_reservation_bytes = 10 * kGiB;  // headroom is 5 GiB
    auto d = gov.CheckPhaseAdmissionWithCircuit(big, false, t0);
    assert(!d.admitted());
    assert(!d.circuit_evaluated);
    assert(d.reason() == "phase_forecast_exceeds_headroom");
    assert(gov.Circuit().state() == CircuitState::kClosed);
  }
}
void ConfigValidation() {
  std::string err;
  MemoryGovernorConfig good;
  assert(ValidateMemoryGovernorConfig(good, 0, &err));
  MemoryGovernorConfig bad = good;
  bad.op_rate_migration_refill_per_s = 0;
  assert(!ValidateMemoryGovernorConfig(bad, 0, &err));
  assert(err.find("op_rate") != std::string::npos);
  bad = good;
  bad.gpu_wedge_stall_bound_ms = 0;
  assert(!ValidateMemoryGovernorConfig(bad, 0, &err));
  assert(err.find("gpu_wedge_stall_bound_ms") != std::string::npos);
}
}  // namespace
int main() {
  RungMapping();
  OrderingStages();
  DirectJumpEngagesEveryStageInOrder();
  UnwindIsExactReverse();
  RateBudgetLegs();
  CircuitSuspectedOnlyDoesNotOpen();
  CircuitVerifiedWedgeOpensAndClosesOnProgress();
  CircuitDwellVoidedByRefreeze();
  CircuitIdleNeverWedges();
  GovernorLegs();
  ConfigValidation();
  return 0;
}
