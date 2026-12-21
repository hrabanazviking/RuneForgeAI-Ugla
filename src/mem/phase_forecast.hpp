#ifndef GUFO_MEM_PHASE_FORECAST_HPP_
#define GUFO_MEM_PHASE_FORECAST_HPP_

// Phase forecasts in admission (Strix memory stability study, slice D2,
// 2026-12-21). PURE computation over caller-supplied phase inputs plus
// a PURE admission decision against a HeadroomSnapshot: no
// world-reading, no threshold literals, no exceptions -- refusals are
// VALUES with machine-readable reasons, in the style of
// admission_lease.hpp (D1).
//
// THE STUDY REQUIREMENT. For a phase transition or new job the
// admission forecast is the estimated worst-case peak:
//
//   peak = incremental device weights
//        + KV reservation + next-block commitment
//        + scratch at the chosen batch/context
//        + transient staging
//        + graph/speculation allowance
//        + eviction overlap
//        + old-generation weights + caches   (model switch only)
//
// MODEL SWITCH. While a model switch is in flight the OLD generation
// weights and caches are charged IN FULL on top of the new work until
// retirement of the old generation is CONFIRMED. Confirmation is an
// input, not something this header can observe: the caller passes
// old_generation_retirement_confirmed=true only when it holds a real
// confirmation signal (a completed free/fence for the old generation;
// the acknowledgement machinery itself is slice D3 work). Absence of
// the signal is treated as unconfirmed, so an uninstrumented caller
// gets the conservative answer by construction, never an optimistic
// one. Once confirmed, the old generation contributes zero.
//
// ARITHMETIC (study section 1: express all internal sizes in bytes,
// check overflow and reject negative/NaN budgets). Every component is
// an unsigned byte count, so a negative or NaN component is
// inexpressible by construction; the sum is accumulated with checked
// addition and any overflow refuses the forecast explicitly
// (kForecastOverflow) instead of wrapping into a small, admittable
// number. A refused forecast carries peak_bytes = 0 and is never
// admitted by the decision below.
//
// HEADROOM DECISION. CheckPhaseForecastAgainstHeadroom compares the
// forecast peak against the governor current headroom: headroom =
// target T minus the snapshot governing usage (usage_bytes, the
// confirmed charges the ladder thresholds compare against T),
// saturating at zero when usage already meets or exceeds T. The
// forecast ADMITS through this layer iff peak <= headroom -- the
// boundary itself fits (a forecast exactly equal to the remaining
// headroom leaves usage exactly at T, which the ladder still
// governs). When T is unknown (0) the governor imposes no budget and
// this layer fabricates no verdict: the headroom test is inert and
// the forecast passes, exactly as D1 size test is inert at T == 0.
// Layering matches D1: this decision sits ABOVE the existing
// allocation guard (StateLedger::TryCharge / promise cap), is
// refusal-only, never re-evaluates a rung, and the guard stays the
// last word. PressureGovernor::CheckPhaseAdmission composes D1
// freshness lease FIRST (a stale snapshot refuses high-cost work with
// D1 own reason strings before any byte is compared) and this
// headroom test second.

#include <cstdint>
#include <limits>
#include <string_view>

#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

enum class PhaseForecastStatus {
  kOk,                // peak_bytes is the checked worst-case peak
  kForecastOverflow,  // a component sum overflowed uint64; refused
};

struct PhaseForecastInputs {
  std::uint64_t incremental_device_weights_bytes = 0;
  std::uint64_t kv_reservation_bytes = 0;
  std::uint64_t kv_next_block_commitment_bytes = 0;
  std::uint64_t scratch_bytes = 0;  // at the chosen batch/context
  std::uint64_t transient_staging_bytes = 0;
  std::uint64_t graph_speculation_bytes = 0;
  std::uint64_t eviction_overlap_bytes = 0;
  // Model switch only: the retiring generation. Charged in full
  // unless old_generation_retirement_confirmed is true.
  std::uint64_t old_generation_weights_bytes = 0;
  std::uint64_t old_generation_caches_bytes = 0;
  bool old_generation_retirement_confirmed = false;
};

struct PhaseForecast {
  PhaseForecastStatus status = PhaseForecastStatus::kForecastOverflow;
  std::uint64_t peak_bytes = 0;  // valid only when status == kOk
  // What the old generation contributed to the peak (0 once
  // retirement is confirmed, or when no switch is in flight).
  std::uint64_t old_generation_charged_bytes = 0;
  [[nodiscard]] bool ok() const noexcept {
    return status == PhaseForecastStatus::kOk;
  }
};

[[nodiscard]] inline PhaseForecast ComputePhaseForecast(
    const PhaseForecastInputs& inputs) noexcept {
  PhaseForecast out;
  std::uint64_t sum = 0;
  bool overflow = false;
  const auto add = [&sum, &overflow](std::uint64_t v) noexcept {
    if (overflow)
      return;
    if (v > std::numeric_limits<std::uint64_t>::max() - sum) {
      overflow = true;
      return;
    }
    sum += v;
  };
  add(inputs.incremental_device_weights_bytes);
  add(inputs.kv_reservation_bytes);
  add(inputs.kv_next_block_commitment_bytes);
  add(inputs.scratch_bytes);
  add(inputs.transient_staging_bytes);
  add(inputs.graph_speculation_bytes);
  add(inputs.eviction_overlap_bytes);
  std::uint64_t old_charged = 0;
  if (!inputs.old_generation_retirement_confirmed) {
    // Summed separately so the decision can name the old generation
    // contribution; an overflow here refuses the whole forecast too.
    if (inputs.old_generation_weights_bytes >
        std::numeric_limits<std::uint64_t>::max() -
            inputs.old_generation_caches_bytes)
      overflow = true;
    else
      old_charged = inputs.old_generation_weights_bytes +
                    inputs.old_generation_caches_bytes;
  }
  add(old_charged);
  out.old_generation_charged_bytes = old_charged;
  if (overflow) {
    out.status = PhaseForecastStatus::kForecastOverflow;
    out.peak_bytes = 0;
    return out;
  }
  out.status = PhaseForecastStatus::kOk;
  out.peak_bytes = sum;
  return out;
}

/// Headroom the snapshot leaves under target T: T minus the governing
/// usage, saturating at zero. T == 0 means no budget is imposed; the
/// caller treats the headroom test as inert (see header contract).
[[nodiscard]] constexpr std::uint64_t PhaseHeadroomBytes(
    const HeadroomSnapshot& snapshot) noexcept {
  return snapshot.usage_bytes < snapshot.target_t_bytes
             ? snapshot.target_t_bytes - snapshot.usage_bytes
             : 0;
}

enum class PhaseAdmissionStatus {
  kAdmitted,
  kRefusedForecastOverflow,         // forecast arithmetic overflowed
  kRefusedForecastExceedsHeadroom,  // peak > headroom under T
  kRefusedLeaseStale,               // D1 lease lapsed (composition)
  kRefusedNoSnapshot,               // D1: governor never refreshed
};

/// Machine-readable refusal reason for logs / status surfaces. The
/// two lease spellings are D1 contract vocabulary, reused verbatim;
/// do not paraphrase any of these at call sites.
[[nodiscard]] constexpr std::string_view PhaseAdmissionReasonName(
    PhaseAdmissionStatus status) noexcept {
  switch (status) {
    case PhaseAdmissionStatus::kAdmitted:
      return "admitted";
    case PhaseAdmissionStatus::kRefusedForecastOverflow:
      return "phase_forecast_overflow";
    case PhaseAdmissionStatus::kRefusedForecastExceedsHeadroom:
      return "phase_forecast_exceeds_headroom";
    case PhaseAdmissionStatus::kRefusedLeaseStale:
      return "admission_lease_stale";
    case PhaseAdmissionStatus::kRefusedNoSnapshot:
      return "admission_lease_no_snapshot";
  }
  return "phase_forecast_unknown";
}

struct PhaseAdmissionDecision {
  PhaseAdmissionStatus status = PhaseAdmissionStatus::kRefusedForecastOverflow;
  std::uint64_t forecast_bytes = 0;  // checked peak (0 on overflow)
  std::uint64_t headroom_bytes = 0;  // T - usage at decision time
  std::uint64_t old_generation_charged_bytes = 0;
  [[nodiscard]] bool admitted() const noexcept {
    return status == PhaseAdmissionStatus::kAdmitted;
  }
  [[nodiscard]] std::string_view reason() const noexcept {
    return PhaseAdmissionReasonName(status);
  }
};

/// The headroom half of the decision, pure over one snapshot. The
/// governor composes this with D1 lease check; see
/// PressureGovernor::CheckPhaseAdmission.
[[nodiscard]] inline PhaseAdmissionDecision CheckPhaseForecastAgainstHeadroom(
    const HeadroomSnapshot& snapshot,
    const PhaseForecastInputs& inputs) noexcept {
  PhaseAdmissionDecision out;
  const PhaseForecast forecast = ComputePhaseForecast(inputs);
  out.old_generation_charged_bytes = forecast.old_generation_charged_bytes;
  out.headroom_bytes = PhaseHeadroomBytes(snapshot);
  if (!forecast.ok()) {
    out.status = PhaseAdmissionStatus::kRefusedForecastOverflow;
    return out;
  }
  out.forecast_bytes = forecast.peak_bytes;
  if (snapshot.target_t_bytes == 0) {
    // No budget imposed: this layer fabricates no verdict (D1 rule).
    out.status = PhaseAdmissionStatus::kAdmitted;
    return out;
  }
  out.status = forecast.peak_bytes <= out.headroom_bytes
                   ? PhaseAdmissionStatus::kAdmitted
                   : PhaseAdmissionStatus::kRefusedForecastExceedsHeadroom;
  return out;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_PHASE_FORECAST_HPP_
