// CPU checks of the D1 admission lease freshness interlock
// (src/mem/admission_lease.hpp + PressureGovernor::CheckAdmission).
// Pure snapshot-in / decision-out checks: no GPU, no /proc, no real
// clock waits (time is injected), exactly the governor_test idiom.
// The four study legs: fresh admits high-cost; aged past the window
// refuses high-cost with the explicit reason while existing work and
// the allocation guard behave unchanged; a frozen NORMAL rung during
// a refresh outage leaks no admissions over time; freshness recovery
// re-admits without restart.
#include "src/mem/admission_lease.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <string>

#include "src/mem/ledger.hpp"
#include "src/mem/pressure_governor.hpp"

namespace {
using gufo::mem::AdmissionLeaseRequest;
using gufo::mem::AdmissionLeaseStatus;
using gufo::mem::CheckAdmissionLease;
using gufo::mem::HeadroomSnapshot;
using gufo::mem::MemoryGovernorConfig;
using gufo::mem::PressureGovernor;
using gufo::mem::PressureRung;
using gufo::mem::StateLedger;
using Clock = std::chrono::steady_clock;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

HeadroomSnapshot Snap(std::uint64_t seq, double frac, std::uint64_t target_t,
                      Clock::time_point at) {
  HeadroomSnapshot s;
  s.sequence = seq;
  s.sampled_at = at;
  s.usage_fraction_of_t = frac;
  s.target_t_bytes = target_t;
  return s;
}

AdmissionLeaseRequest ClassWork() {
  return AdmissionLeaseRequest{.forecast_bytes = 0,
                               .new_session_or_model_load = true};
}
AdmissionLeaseRequest ForecastWork(std::uint64_t forecast) {
  return AdmissionLeaseRequest{.forecast_bytes = forecast,
                               .new_session_or_model_load = false};
}

// Leg 1: a fresh snapshot admits high-cost work (class and forecast).
void FreshSnapshotAdmitsHighCost() {
  const MemoryGovernorConfig cfg;
  const auto t0 = Clock::time_point{} + std::chrono::seconds(1000);
  const auto snap = Snap(1, 0.10, 100 * kGiB, t0);
  const auto by_class = CheckAdmissionLease(
      snap, ClassWork(), cfg, t0 + std::chrono::milliseconds(100));
  assert(by_class.admitted() && by_class.high_cost);
  assert(by_class.reason() == "admitted");
  const auto by_forecast = CheckAdmissionLease(
      snap, ForecastWork(10 * kGiB), cfg, t0 + std::chrono::milliseconds(4999));
  assert(by_forecast.admitted() && by_forecast.high_cost);
  // Boundary: age exactly at the lease window is still fresh.
  const auto at_window = CheckAdmissionLease(
      snap, ClassWork(), cfg,
      t0 + std::chrono::milliseconds(cfg.admission_lease_freshness_ms));
  assert(at_window.admitted());
}

// Leg 2 (policy half): aged past the window, high-cost is refused with
// the explicit machine-readable reason; low-cost work passes this layer.
void StaleSnapshotRefusesHighCostOnly() {
  const MemoryGovernorConfig cfg;
  const auto t0 = Clock::time_point{} + std::chrono::seconds(2000);
  const auto snap = Snap(7, 0.10, 100 * kGiB, t0);
  const auto past =
      t0 + std::chrono::milliseconds(cfg.admission_lease_freshness_ms + 1);
  const auto refused = CheckAdmissionLease(snap, ClassWork(), cfg, past);
  assert(!refused.admitted());
  assert(refused.status == AdmissionLeaseStatus::kRefusedLeaseStale);
  assert(refused.reason() == "admission_lease_stale");
  assert(refused.snapshot_age_ms == cfg.admission_lease_freshness_ms + 1);
  const auto refused_forecast =
      CheckAdmissionLease(snap, ForecastWork(50 * kGiB), cfg, past);
  assert(!refused_forecast.admitted() && refused_forecast.high_cost);
  // Low-cost: 1% of T forecast, no class flag -- admitted by this layer
  // even with the snapshot an hour old.
  const auto low = CheckAdmissionLease(snap, ForecastWork(1 * kGiB), cfg,
                                       t0 + std::chrono::hours(1));
  assert(low.admitted() && !low.high_cost);
}

// Never refreshed: no lease exists at all (distinct reason).
void NoSnapshotRefusesHighCostOnly() {
  const MemoryGovernorConfig cfg;
  const auto t0 = Clock::time_point{} + std::chrono::seconds(3000);
  const HeadroomSnapshot never;  // sequence 0
  const auto refused = CheckAdmissionLease(never, ClassWork(), cfg, t0);
  assert(!refused.admitted());
  assert(refused.status == AdmissionLeaseStatus::kRefusedNoSnapshot);
  assert(refused.reason() == "admission_lease_no_snapshot");
  const auto low = CheckAdmissionLease(never, ForecastWork(0), cfg, t0);
  assert(low.admitted() && !low.high_cost);
}

// Forecast classification: strictly greater than the fraction of T.
// 0.25 is exact in binary, so the boundary is byte-exact here.
void ForecastClassificationBoundary() {
  MemoryGovernorConfig cfg;
  cfg.admission_high_cost_fraction = 0.25;
  const auto t0 = Clock::time_point{} + std::chrono::seconds(4000);
  const auto snap = Snap(3, 0.10, 400, t0);
  assert(!CheckAdmissionLease(snap, ForecastWork(100), cfg, t0).high_cost);
  assert(CheckAdmissionLease(snap, ForecastWork(101), cfg, t0).high_cost);
  // T unknown: the size test is inert, the class flag alone decides.
  const auto no_t = Snap(3, 0.10, 0, t0);
  assert(
      !CheckAdmissionLease(no_t, ForecastWork(1'000'000), cfg, t0).high_cost);
  assert(CheckAdmissionLease(no_t, ClassWork(), cfg, t0).high_cost);
}

// Legs 2 (system half), 3 and 4, through the governor itself: a frozen
// NORMAL rung during a refresh outage leaks no high-cost admissions
// over time; existing charges and the allocation guard are untouched
// by every refusal; a fresh snapshot re-admits with no restart.
void FrozenRungLeaksNothingAndRecoveryReadmits() {
  PressureGovernor g(MemoryGovernorConfig{});
  const auto t0 = Clock::time_point{} + std::chrono::seconds(5000);
  // One healthy refresh at low usage: rung NORMAL, lease granted.
  assert(g.Evaluate(Snap(1, 0.10, 100 * kGiB, t0), t0) ==
         PressureRung::kNormal);
  assert(g.CheckAdmission(ClassWork(), t0).admitted());
  // Existing work: charge the process ledger under a promise cap (the
  // allocation guard). This charge is already-admitted work.
  auto& ledger = StateLedger::Process();
  ledger.SetPromiseCap(1 * kGiB);
  assert(ledger.TryCharge(512 * (std::size_t{1} << 20)));
  const std::size_t charged_before = ledger.ChargedBytes();
  // The refresh source now dies. Time passes; the rung stays frozen at
  // NORMAL and the hold stays down -- yet every repeated high-cost
  // attempt past the lease window is refused, for an hour of attempts.
  const MemoryGovernorConfig cfg;
  for (const auto extra : {1, 1'000, 60'000, 3'600'000}) {
    const auto at = t0 + std::chrono::milliseconds(
                             cfg.admission_lease_freshness_ms + extra);
    const auto d = g.CheckAdmission(ClassWork(), at);
    assert(!d.admitted());
    assert(d.reason() == "admission_lease_stale");
    assert(g.Rung() == PressureRung::kNormal);        // frozen, unchanged
    assert(!g.AdmissionHold());                       // rung layer untouched
    assert(ledger.ChargedBytes() == charged_before);  // nothing revoked
  }
  // The guard itself behaves exactly as before: a charge that fits is
  // still granted, one past the cap is still refused.
  assert(ledger.TryCharge(256 * (std::size_t{1} << 20)));
  assert(!ledger.TryCharge(512 * (std::size_t{1} << 20)));
  ledger.Uncharge(256 * (std::size_t{1} << 20));
  ledger.Uncharge(512 * (std::size_t{1} << 20));
  ledger.SetPromiseCap(0);
  // Leg 4: freshness recovers (next sequence, sampled now) and
  // high-cost admission resumes on the same governor -- no restart.
  const auto t1 = t0 + std::chrono::hours(2);
  assert(g.Evaluate(Snap(2, 0.10, 100 * kGiB, t1), t1) ==
         PressureRung::kNormal);
  const auto readmitted = g.CheckAdmission(ClassWork(), t1);
  assert(readmitted.admitted() && readmitted.high_cost);
}

// Config validation: the lease fields are named on failure, never
// silently clamped (house validation voice).
void ConfigValidationNamesLeaseFields() {
  std::string error;
  assert(ValidateMemoryGovernorConfig(MemoryGovernorConfig{}, 0, &error));
  MemoryGovernorConfig zero;
  zero.admission_lease_freshness_ms = 0;
  assert(!ValidateMemoryGovernorConfig(zero, 0, &error));
  assert(error.find("admission_lease_freshness_ms") != std::string::npos);
  MemoryGovernorConfig lapse;
  lapse.admission_lease_freshness_ms = lapse.governor_refresh_interval_ms;
  assert(!ValidateMemoryGovernorConfig(lapse, 0, &error));
  assert(error.find("admission_lease_freshness_ms") != std::string::npos);
  MemoryGovernorConfig bad_frac;
  bad_frac.admission_high_cost_fraction = 0.0;
  assert(!ValidateMemoryGovernorConfig(bad_frac, 0, &error));
  assert(error.find("admission_high_cost_fraction") != std::string::npos);
  bad_frac.admission_high_cost_fraction = 1.5;
  assert(!ValidateMemoryGovernorConfig(bad_frac, 0, &error));
}
}  // namespace

int main() {
  FreshSnapshotAdmitsHighCost();
  StaleSnapshotRefusesHighCostOnly();
  NoSnapshotRefusesHighCostOnly();
  ForecastClassificationBoundary();
  FrozenRungLeaksNothingAndRecoveryReadmits();
  ConfigValidationNamesLeaseFields();
  return 0;
}
