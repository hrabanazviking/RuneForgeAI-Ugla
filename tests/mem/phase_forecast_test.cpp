// CPU checks of the D2 phase forecast in admission
// (src/mem/phase_forecast.hpp + PressureGovernor::CheckPhaseAdmission).
// Pure inputs-in / decision-out checks: no GPU, no /proc, no real
// clock waits (time is injected), exactly the admission_lease_test
// idiom. Legs: per-component and summed forecast arithmetic
// byte-exact on fixtures; checked-arithmetic refusal on overflow;
// model switch charges the old generation in full until retirement
// is confirmed and drops it only after; forecast over headroom is
// refused with the machine-readable reason naming forecast and
// headroom while forecast under headroom admits; boundary equality
// (peak == headroom) admits per the stated contract; the D1 lease
// composition refuses stale high-cost work before bytes compare.
#include "src/mem/phase_forecast.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <limits>

#include "src/mem/pressure_governor.hpp"

namespace {
using gufo::mem::CheckPhaseForecastAgainstHeadroom;
using gufo::mem::ComputePhaseForecast;
using gufo::mem::HeadroomSnapshot;
using gufo::mem::MemoryGovernorConfig;
using gufo::mem::PhaseAdmissionStatus;
using gufo::mem::PhaseForecastInputs;
using gufo::mem::PhaseForecastStatus;
using gufo::mem::PressureGovernor;
using gufo::mem::PressureRung;
using Clock = std::chrono::steady_clock;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();

HeadroomSnapshot Snap(std::uint64_t seq, std::uint64_t target_t,
                      std::uint64_t usage, Clock::time_point at) {
  HeadroomSnapshot s;
  s.sequence = seq;
  s.sampled_at = at;
  s.target_t_bytes = target_t;
  s.usage_bytes = usage;
  return s;
}

// Per-component arithmetic, byte-exact: each component alone is the
// peak; the full fixture sums exactly.
void ComponentArithmeticByteExact() {
  PhaseForecastInputs in;
  assert(ComputePhaseForecast(in).peak_bytes == 0);
  assert(ComputePhaseForecast(in).ok());
  in.incremental_device_weights_bytes = 11;
  assert(ComputePhaseForecast(in).peak_bytes == 11);
  in.kv_reservation_bytes = 101;
  assert(ComputePhaseForecast(in).peak_bytes == 112);
  in.kv_next_block_commitment_bytes = 1009;
  assert(ComputePhaseForecast(in).peak_bytes == 1121);
  in.scratch_bytes = 10007;
  assert(ComputePhaseForecast(in).peak_bytes == 11128);
  in.transient_staging_bytes = 100003;
  assert(ComputePhaseForecast(in).peak_bytes == 111131);
  in.graph_speculation_bytes = 1000003;
  assert(ComputePhaseForecast(in).peak_bytes == 1111134);
  in.eviction_overlap_bytes = 10000019;
  const auto full = ComputePhaseForecast(in);
  assert(full.ok() && full.peak_bytes == 11111153);
  assert(full.old_generation_charged_bytes == 0);
  // A realistic fixture in GiB units, still byte-exact.
  PhaseForecastInputs gib;
  gib.incremental_device_weights_bytes = 40 * kGiB;
  gib.kv_reservation_bytes = 8 * kGiB;
  gib.kv_next_block_commitment_bytes = 64 * (std::uint64_t{1} << 20);
  gib.scratch_bytes = 2 * kGiB;
  gib.transient_staging_bytes = 512 * (std::uint64_t{1} << 20);
  gib.graph_speculation_bytes = 256 * (std::uint64_t{1} << 20);
  gib.eviction_overlap_bytes = 128 * (std::uint64_t{1} << 20);
  const auto g = ComputePhaseForecast(gib);
  assert(g.ok());
  assert(g.peak_bytes == 40 * kGiB + 8 * kGiB + 2 * kGiB +
                             (64 + 512 + 256 + 128) * (std::uint64_t{1} << 20));
}

// Checked arithmetic: any overflowing sum refuses the forecast
// explicitly; a single maximal component is still exact.
void OverflowRefusedExplicitly() {
  PhaseForecastInputs in;
  in.incremental_device_weights_bytes = kMax;
  const auto solo = ComputePhaseForecast(in);
  assert(solo.ok() && solo.peak_bytes == kMax);
  in.kv_reservation_bytes = 1;
  const auto over = ComputePhaseForecast(in);
  assert(!over.ok());
  assert(over.status == PhaseForecastStatus::kForecastOverflow);
  assert(over.peak_bytes == 0);
  // Overflow inside the old-generation sum refuses too.
  PhaseForecastInputs sw;
  sw.old_generation_weights_bytes = kMax - 3;
  sw.old_generation_caches_bytes = 4;
  assert(!ComputePhaseForecast(sw).ok());
  // And the decision surface refuses an overflowed forecast even
  // against an enormous headroom.
  const auto t0 = Clock::time_point{} + std::chrono::seconds(1000);
  const auto snap = Snap(1, kMax, 0, t0);
  const auto d = CheckPhaseForecastAgainstHeadroom(snap, in);
  assert(!d.admitted());
  assert(d.status == PhaseAdmissionStatus::kRefusedForecastOverflow);
  assert(d.reason() == "phase_forecast_overflow");
  assert(d.forecast_bytes == 0);
}

// Model switch: the old generation is charged in full until
// retirement is confirmed, and dropped only after confirmation.
void ModelSwitchCountsOldGenerationUntilConfirmed() {
  PhaseForecastInputs in;
  in.incremental_device_weights_bytes = 30 * kGiB;  // new generation
  in.kv_reservation_bytes = 4 * kGiB;
  in.old_generation_weights_bytes = 28 * kGiB;
  in.old_generation_caches_bytes = 6 * kGiB;
  const auto unconfirmed = ComputePhaseForecast(in);
  assert(unconfirmed.ok());
  assert(unconfirmed.old_generation_charged_bytes == 34 * kGiB);
  assert(unconfirmed.peak_bytes == 68 * kGiB);
  in.old_generation_retirement_confirmed = true;
  const auto confirmed = ComputePhaseForecast(in);
  assert(confirmed.ok());
  assert(confirmed.old_generation_charged_bytes == 0);
  assert(confirmed.peak_bytes == 34 * kGiB);
  // No switch in flight: old fields zero, confirmation irrelevant.
  PhaseForecastInputs plain;
  plain.kv_reservation_bytes = 7;
  assert(ComputePhaseForecast(plain).peak_bytes == 7);
}

// Headroom decision: over refuses with the reason and both numbers
// named; under admits; peak == headroom admits (boundary contract);
// usage past T saturates headroom to zero; T unknown is inert.
void HeadroomDecisionAndBoundary() {
  const auto t0 = Clock::time_point{} + std::chrono::seconds(2000);
  const auto snap = Snap(1, 100 * kGiB, 30 * kGiB, t0);  // headroom 70
  PhaseForecastInputs in;
  in.kv_reservation_bytes = 69 * kGiB;
  const auto under = CheckPhaseForecastAgainstHeadroom(snap, in);
  assert(under.admitted() && under.reason() == "admitted");
  assert(under.forecast_bytes == 69 * kGiB);
  assert(under.headroom_bytes == 70 * kGiB);
  in.kv_reservation_bytes = 70 * kGiB;  // boundary: exactly headroom
  const auto edge = CheckPhaseForecastAgainstHeadroom(snap, in);
  assert(edge.admitted());
  assert(edge.forecast_bytes == edge.headroom_bytes);
  in.kv_reservation_bytes = 70 * kGiB + 1;  // one byte over
  const auto over = CheckPhaseForecastAgainstHeadroom(snap, in);
  assert(!over.admitted());
  assert(over.status == PhaseAdmissionStatus::kRefusedForecastExceedsHeadroom);
  assert(over.reason() == "phase_forecast_exceeds_headroom");
  assert(over.forecast_bytes == 70 * kGiB + 1);
  assert(over.headroom_bytes == 70 * kGiB);
  // Usage already past T: headroom saturates to zero; only a zero
  // forecast fits.
  const auto saturated = Snap(2, 100 * kGiB, 130 * kGiB, t0);
  PhaseForecastInputs zero;
  assert(CheckPhaseForecastAgainstHeadroom(saturated, zero).admitted());
  zero.kv_reservation_bytes = 1;
  const auto no_room = CheckPhaseForecastAgainstHeadroom(saturated, zero);
  assert(!no_room.admitted() && no_room.headroom_bytes == 0);
  // T unknown: no budget imposed, the headroom test is inert even
  // for a huge forecast (D1 rule: never fabricate a verdict).
  const auto no_t = Snap(3, 0, 0, t0);
  PhaseForecastInputs huge;
  huge.incremental_device_weights_bytes = 500 * kGiB;
  const auto inert = CheckPhaseForecastAgainstHeadroom(no_t, huge);
  assert(inert.admitted());
  assert(inert.forecast_bytes == 500 * kGiB);
}

// Through the governor: fresh snapshot + forecast under headroom
// admits; over headroom refuses with forecast and headroom named;
// a model switch is refused while the old generation is unconfirmed
// and admitted once its retirement is confirmed; D1 lease refuses
// stale high-cost work before bytes compare, and a never-refreshed
// governor holds no lease at all.
void GovernorComposition() {
  PressureGovernor g(MemoryGovernorConfig{});
  const auto t0 = Clock::time_point{} + std::chrono::seconds(3000);
  assert(g.Evaluate(Snap(1, 100 * kGiB, 30 * kGiB, t0), t0) ==
         PressureRung::kNormal);
  PhaseForecastInputs in;
  in.kv_reservation_bytes = 10 * kGiB;
  in.kv_next_block_commitment_bytes = 2 * kGiB;
  const auto admitted = g.CheckPhaseAdmission(in, true, t0);
  assert(admitted.admitted());
  assert(admitted.forecast_bytes == 12 * kGiB);
  assert(admitted.headroom_bytes == 70 * kGiB);
  // Over headroom through the governor.
  in.kv_reservation_bytes = 71 * kGiB;
  const auto refused = g.CheckPhaseAdmission(in, true, t0);
  assert(!refused.admitted());
  assert(refused.reason() == "phase_forecast_exceeds_headroom");
  assert(refused.forecast_bytes == 73 * kGiB);
  assert(refused.headroom_bytes == 70 * kGiB);
  // Model switch: new work fits alone, but with the old generation
  // charged in full it does not -- until retirement is confirmed.
  PhaseForecastInputs sw;
  sw.incremental_device_weights_bytes = 30 * kGiB;
  sw.kv_reservation_bytes = 10 * kGiB;
  sw.old_generation_weights_bytes = 28 * kGiB;
  sw.old_generation_caches_bytes = 6 * kGiB;
  const auto switch_refused = g.CheckPhaseAdmission(sw, true, t0);
  assert(!switch_refused.admitted());
  assert(switch_refused.old_generation_charged_bytes == 34 * kGiB);
  assert(switch_refused.forecast_bytes == 74 * kGiB);
  sw.old_generation_retirement_confirmed = true;
  const auto switch_admitted = g.CheckPhaseAdmission(sw, true, t0);
  assert(switch_admitted.admitted());
  assert(switch_admitted.old_generation_charged_bytes == 0);
  assert(switch_admitted.forecast_bytes == 40 * kGiB);
  // D1 composition: past the lease window, high-cost work is refused
  // with D1 reason even when its forecast would fit the headroom.
  const MemoryGovernorConfig cfg;
  const auto past =
      t0 + std::chrono::milliseconds(cfg.admission_lease_freshness_ms + 1);
  PhaseForecastInputs small;
  small.kv_reservation_bytes = 1 * kGiB;
  const auto stale = g.CheckPhaseAdmission(small, true, past);
  assert(!stale.admitted());
  assert(stale.status == PhaseAdmissionStatus::kRefusedLeaseStale);
  assert(stale.reason() == "admission_lease_stale");
  assert(stale.forecast_bytes == 1 * kGiB);
  // Overflow beats freshness: refused as overflow even when stale.
  PhaseForecastInputs bad;
  bad.incremental_device_weights_bytes = kMax;
  bad.kv_reservation_bytes = 1;
  const auto bad_stale = g.CheckPhaseAdmission(bad, true, past);
  assert(bad_stale.status == PhaseAdmissionStatus::kRefusedForecastOverflow);
  // Never refreshed: no lease exists (distinct D1 reason).
  PressureGovernor fresh_governor(MemoryGovernorConfig{});
  const auto none = fresh_governor.CheckPhaseAdmission(small, true, t0);
  assert(!none.admitted());
  assert(none.status == PhaseAdmissionStatus::kRefusedNoSnapshot);
  assert(none.reason() == "admission_lease_no_snapshot");
  // Recovery: a fresh snapshot re-admits on the same governor.
  const auto t1 = t0 + std::chrono::hours(2);
  assert(g.Evaluate(Snap(2, 100 * kGiB, 30 * kGiB, t1), t1) ==
         PressureRung::kNormal);
  assert(g.CheckPhaseAdmission(small, true, t1).admitted());
}
}  // namespace

int main() {
  ComponentArithmeticByteExact();
  OverflowRefusedExplicitly();
  ModelSwitchCountsOldGenerationUntilConfirmed();
  HeadroomDecisionAndBoundary();
  GovernorComposition();
  return 0;
}
