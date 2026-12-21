#include "src/mem/pressure_governor.hpp"

#include <algorithm>
#include <cstdio>

namespace gufo::mem {
namespace {
[[nodiscard]] std::int64_t ToNs(PressureGovernor::Clock::time_point t) noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}
[[nodiscard]] PressureGovernor::Clock::time_point FromNs(std::int64_t ns) noexcept {
  return PressureGovernor::Clock::time_point(std::chrono::nanoseconds(ns));
}
}  // namespace

const char* PressureRungName(PressureRung rung) noexcept {
  switch (rung) {
    case PressureRung::kNormal: return "NORMAL";
    case PressureRung::kWatch: return "WATCH";
    case PressureRung::kShed1: return "SHED_1";
    case PressureRung::kShed2: return "SHED_2";
  }
  return "NORMAL";
}

std::string FormatPressureRungTransition(PressureRung from, PressureRung to, double used_frac, std::optional<std::uint32_t> psi_some_avg10_cpc) {
  char buffer[224];
  if (psi_some_avg10_cpc.has_value()) {
    std::snprintf(buffer, sizeof(buffer), "event=pressure_rung from=%s to=%s used_frac=%.3f psi_some=%.2f", PressureRungName(from), PressureRungName(to), used_frac, static_cast<double>(*psi_some_avg10_cpc) / 100.0);
  } else {
    // W19-S4: unavailable is printed as unavailable, never as 0.00 -- zero
    // is a real measurement ("no stall"), not a stand-in for "no data".
    std::snprintf(buffer, sizeof(buffer), "event=pressure_rung from=%s to=%s used_frac=%.3f psi_some=unavailable", PressureRungName(from), PressureRungName(to), used_frac);
  }
  return std::string(buffer);
}

namespace {
// Exact floor(C * pct / 100) with no overflow and no floating point:
// (C/100)*pct + (C%100)*pct/100 == floor(C*pct/100) for all C, pct <= 100.
[[nodiscard]] constexpr std::size_t PercentFloor(std::size_t c, std::size_t pct) noexcept {
  return (c / 100) * pct + ((c % 100) * pct) / 100;
}
constexpr std::size_t kReserveFloorBytes = std::size_t{6} << 30;  // 6 GiB
}  // namespace

std::size_t BudgetTargetBytes(std::size_t cap_bytes) noexcept {
  const std::size_t reserve = std::max(PercentFloor(cap_bytes, 12), kReserveFloorBytes);
  return cap_bytes > reserve ? cap_bytes - reserve : 0;
}

std::size_t BudgetHardStopBytes(std::size_t cap_bytes) noexcept {
  const std::size_t stop = PercentFloor(cap_bytes, 4);
  return cap_bytes > stop ? cap_bytes - stop : 0;
}

PressureGovernor::PressureGovernor(MemoryGovernorConfig config)
    : config_(config),
      op_budget_(config_),
      circuit_(config_),
      evaluator_(config_),
      tripwires_(config_) {}

// ---- Tripwire posts (any thread; atomics only, W19-B5) ---------------------

void PressureGovernor::ObserveRestoreRate(double events_per_sec) noexcept { ObserveRestoreRate(events_per_sec, Clock::now()); }

void PressureGovernor::ObserveRestoreRate(double events_per_sec, Clock::time_point now) noexcept {
  ObserveRestoreRate(std::optional<double>(events_per_sec), now);
}

void PressureGovernor::ObserveRestoreRate(std::optional<double> events_per_sec, Clock::time_point now) noexcept {
  rate_post_value_.store(events_per_sec.value_or(0.0), std::memory_order_relaxed);
  rate_post_at_ns_.store(ToNs(now), std::memory_order_relaxed);
  rate_post_available_.store(events_per_sec.has_value(), std::memory_order_relaxed);
  rate_post_seq_.fetch_add(1, std::memory_order_release);
}

void PressureGovernor::ObserveEvictFaults(std::uint32_t new_events) noexcept {
  evict_post_count_.fetch_add(new_events, std::memory_order_release);
}

// ---- Scheduler-thread internals --------------------------------------------

void PressureGovernor::DrainTripwires(Clock::time_point now) {
  const std::uint64_t seq = rate_post_seq_.load(std::memory_order_acquire);
  if (seq != rate_drained_seq_) {
    const double value = rate_post_value_.load(std::memory_order_relaxed);
    const auto at = FromNs(rate_post_at_ns_.load(std::memory_order_relaxed));
    const bool available = rate_post_available_.load(std::memory_order_relaxed);
    if (rate_post_seq_.load(std::memory_order_acquire) == seq) {
      rate_drained_seq_ = seq;
      tripwires_.ObserveRestoreRate(
          available ? std::optional<double>(value) : std::nullopt, at);
    }
  }
  const std::uint32_t faults = evict_post_count_.exchange(0, std::memory_order_acq_rel);
  if (faults > 0) tripwires_.ObserveEvictFaults(faults, now);
}

void PressureGovernor::ApplyRung(PressureRung next, const HeadroomSnapshot& snapshot, Clock::time_point now) {
  publication_.usage_fraction_of_t = snapshot.usage_fraction_of_t;
  publication_.evaluated_at = now;
  publication_.snapshot_sequence = snapshot.sequence;
  if (next == rung_) return;
  const std::optional<std::uint32_t> psi = snapshot.psi_memory.availability == PsiAvailability::kOk
      ? std::optional<std::uint32_t>(snapshot.psi_memory.some_avg10_cpc) : std::nullopt;
  last_transition_line_ = FormatPressureRungTransition(rung_, next, snapshot.usage_fraction_of_t, psi);
  rung_ = next;
  rung_atomic_.store(next, std::memory_order_release);
  publication_.rung = next;
  publication_.entered_at = now;
  if (sink_) sink_(last_transition_line_);
}

LadderOutput PressureGovernor::LatestOutput() const noexcept {
  LadderOutput out = last_output_;
  out.rung = rung_;
  out.admission_hold = AdmissionHold();
  out.usage_fraction_of_t = publication_.usage_fraction_of_t;
  out.snapshot_sequence = publication_.snapshot_sequence;
  out.evaluated_at = publication_.evaluated_at;
  return out;
}

AdmissionLeaseDecision PressureGovernor::CheckAdmission(
    const AdmissionLeaseRequest& request, Clock::time_point now) const {
  return CheckAdmissionLease(latest_, request, config_, now);
}

PhaseAdmissionDecision PressureGovernor::CheckPhaseAdmission(
    const PhaseForecastInputs& inputs, bool high_cost_class,
    Clock::time_point now) const {
  const PhaseForecast forecast = ComputePhaseForecast(inputs);
  PhaseAdmissionDecision out;
  out.old_generation_charged_bytes = forecast.old_generation_charged_bytes;
  out.headroom_bytes = PhaseHeadroomBytes(latest_);
  if (!forecast.ok()) {
    // A forecast that cannot be computed is refused whatever the
    // snapshot says: an overflowed sum must never wrap into a small,
    // admittable number.
    out.status = PhaseAdmissionStatus::kRefusedForecastOverflow;
    return out;
  }
  out.forecast_bytes = forecast.peak_bytes;
  // D1 lease second, with the computed peak as its byte forecast: a
  // stale snapshot refuses high-cost work with D1 own reasons before
  // any byte is compared against headroom.
  const AdmissionLeaseRequest lease_request{
      .forecast_bytes = forecast.peak_bytes,
      .new_session_or_model_load = high_cost_class};
  const AdmissionLeaseDecision lease = CheckAdmission(lease_request, now);
  if (!lease.admitted()) {
    out.status = lease.status == AdmissionLeaseStatus::kRefusedNoSnapshot
                     ? PhaseAdmissionStatus::kRefusedNoSnapshot
                     : PhaseAdmissionStatus::kRefusedLeaseStale;
    return out;
  }
  return CheckPhaseForecastAgainstHeadroom(latest_, inputs);
}

PressureRung PressureGovernor::Evaluate(const HeadroomSnapshot& snapshot_in, Clock::time_point now) {
  DrainTripwires(now);
  // Stale / replayed snapshots are ignored by the ladder (W8 sections 3, 8).
  if (have_sample_) {
    if (snapshot_in.sampled_at < latest_.sampled_at) return rung_;
    if (snapshot_in.sequence != 0 && snapshot_in.sequence <= latest_.sequence) return rung_;
  }
  if (snapshot_in.sampled_at != Clock::time_point{} && now - snapshot_in.sampled_at > std::chrono::milliseconds(config_.snapshot_stale_ms)) return rung_;
  HeadroomSnapshot snapshot = snapshot_in;
  // One governing usage formula (W8 section 1): when T and usage_bytes are
  // both known the fraction is usage_bytes / T, NEVER clamped (W19-B2).
  std::size_t budget_t = snapshot.target_t_bytes;
  if (budget_t == 0 && provider_) budget_t = provider_();
  snapshot.target_t_bytes = budget_t;
  if (budget_t > 0 && snapshot.usage_bytes > 0) {
    snapshot.usage_fraction_of_t = static_cast<double>(snapshot.usage_bytes) / static_cast<double>(budget_t);
  }
  latest_ = snapshot;
  have_sample_ = true;
  // B1 CLOSED (Gate 0 ruling 2): the rung decision is MC5's LadderEvaluator
  // and nothing else. The governor supplies the conditioned tripwire
  // levels (drained from the atomic posts above) and publishes the one
  // resulting rung. Hard stop, dwell, one-rung descent, caps and the
  // admission hold all live in pressure_ladder.cpp.
  const LadderStepResult result = evaluator_.Evaluate(
      snapshot, tripwires_.ThrashActive(now), tripwires_.EvictActive(now), now);
  last_output_ = result.output;
  latest_.usage_fraction_of_t = result.output.usage_fraction_of_t;
  snapshot.usage_fraction_of_t = result.output.usage_fraction_of_t;
  ApplyRung(result.output.rung, snapshot, now);
  return rung_;
}

void PressureGovernor::RefreshIfDue(Clock::time_point now) noexcept {
  try {
    if (!source_) { DrainTripwires(now); return; }
    if (have_sample_ && now - last_refresh_ < std::chrono::milliseconds(config_.governor_refresh_interval_ms)) return;
    last_refresh_ = now;
    Evaluate(source_(), now);
  } catch (...) {
    // Degrade, never abort (W8 section 8): a failing source, ladder step
    // or sink must never kill the scheduler loop. The previous rung stands.
  }
}

PressureGovernor::ByteClassPhaseDecision PressureGovernor::CheckPhaseAdmissionWithByteClasses(
    const PhaseForecastInputs& inputs, bool high_cost_class, Clock::time_point now,
    std::uint64_t driver_demand_bytes, std::uint64_t host_demand_bytes,
    std::uint64_t driver_budget_bytes, const std::string& device_guid) const {
  ByteClassPhaseDecision out;
  out.phase = CheckPhaseAdmission(inputs, high_cost_class, now);
  if (!out.phase.admitted()) return out;  // D2/D1 refusal stands unchanged
  DualConstraintRequest req;
  req.driver_demand_bytes = driver_demand_bytes;
  req.driver_used_bytes = byte_class_ledger_.TotalForViewDevice(ByteView::kDriverBudget, device_guid);
  req.driver_budget_bytes = driver_budget_bytes;
  req.host_demand_bytes = host_demand_bytes;
  req.host_pressure_bytes = latest_.usage_bytes;
  req.system_available_bytes = latest_.mem_available_bytes.value_or(0);
  out.dual = CheckDualConstraint(req);
  out.dual_evaluated = true;
  return out;
}

PressureGovernor::CircuitPhaseDecision
PressureGovernor::CheckPhaseAdmissionWithCircuit(
    const PhaseForecastInputs& inputs, bool high_cost_class,
    Clock::time_point now) {
  CircuitPhaseDecision out;
  out.phase = CheckPhaseAdmission(inputs, high_cost_class, now);
  if (!out.phase.admitted())
    return out;  // memory refusal stands unchanged
  out.circuit = circuit_.CheckAdmission();
  out.circuit_evaluated = true;
  return out;
}

}  // namespace gufo::mem
