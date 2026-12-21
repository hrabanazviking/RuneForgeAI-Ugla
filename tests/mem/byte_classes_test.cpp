// D4 byte classes: per-view accounting (never summed) + dual constraint.
#include "src/mem/byte_classes.hpp"

#include <cassert>
#include <cstdint>

#include "src/mem/pressure_governor.hpp"
namespace {
using namespace gufo::mem;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
using Clock = std::chrono::steady_clock;
ByteClassKey Key(ByteClass c, ByteBackend b, ByteView v, const char* g) {
  ByteClassKey k;
  k.byte_class = c;
  k.backend = b;
  k.view = v;
  k.device_guid = g;
  return k;
}
void SameBytesTwoViewsCountedOncePerView() {
  ByteClassLedger l;
  // One UMA allocation of 16 GiB: in the driver (GTT) view AND the
  // host-resident view. Each view counts it once; no accessor adds
  // the views (the API offers per-view totals only).
  auto gtt = Key(ByteClass::kGttMapped, ByteBackend::kHip,
                 ByteView::kDriverBudget, "gfx1151-0");
  auto host = Key(ByteClass::kDeviceWeights, ByteBackend::kHip,
                  ByteView::kHostResident, "gfx1151-0");
  assert(l.Charge(gtt, 16 * kGiB) == ByteClassOpStatus::kOk);
  assert(l.Charge(host, 16 * kGiB) == ByteClassOpStatus::kOk);
  assert(l.TotalForView(ByteView::kDriverBudget) == 16 * kGiB);
  assert(l.TotalForView(ByteView::kHostResident) == 16 * kGiB);
  assert(l.TotalForView(ByteView::kLogicalReservation) == 0);
  assert(l.TotalForViewDevice(ByteView::kDriverBudget, "gfx1151-0") ==
         16 * kGiB);
  assert(l.TotalForViewDevice(ByteView::kDriverBudget, "other-dev") == 0);
}
void PerClassConservation() {
  ByteClassLedger l;
  auto kv =
      Key(ByteClass::kKv, ByteBackend::kHip, ByteView::kDriverBudget, "d0");
  auto pin = Key(ByteClass::kHostPinned, ByteBackend::kHip,
                 ByteView::kHostResident, "");
  auto man = Key(ByteClass::kManaged, ByteBackend::kHip,
                 ByteView::kHostResident, "d0");
  assert(l.Charge(kv, 10 * kGiB) == ByteClassOpStatus::kOk);
  assert(l.Charge(kv, 2 * kGiB) == ByteClassOpStatus::kOk);
  assert(l.Charge(pin, 1 * kGiB) == ByteClassOpStatus::kOk);
  assert(l.Charge(man, 3 * kGiB) == ByteClassOpStatus::kOk);
  assert(l.BytesFor(kv) == 12 * kGiB);
  assert(l.TotalForViewClass(ByteView::kHostResident, ByteClass::kHostPinned) ==
         1 * kGiB);
  assert(l.Refund(kv, 5 * kGiB) == ByteClassOpStatus::kOk);
  assert(l.BytesFor(kv) == 7 * kGiB);
  // Underflow refund refused, state unchanged.
  assert(l.Refund(kv, 8 * kGiB) == ByteClassOpStatus::kRefusedUnderflow);
  assert(l.BytesFor(kv) == 7 * kGiB);
  assert(l.Refund(kv, 7 * kGiB) == ByteClassOpStatus::kOk);
  assert(l.BytesFor(kv) == 0);
  // Overflow charge refused, nothing recorded.
  auto big = Key(ByteClass::kScratch, ByteBackend::kHip,
                 ByteView::kDriverBudget, "d0");
  assert(l.Charge(big, UINT64_MAX) == ByteClassOpStatus::kOk);
  assert(l.Charge(big, 1) == ByteClassOpStatus::kRefusedOverflow);
  assert(l.BytesFor(big) == UINT64_MAX);
}
void DualConstraintLegs() {
  DualConstraintRequest r;
  r.driver_budget_bytes = 100 * kGiB;
  r.driver_used_bytes = 90 * kGiB;
  r.driver_demand_bytes = 5 * kGiB;
  r.system_available_bytes = 118 * kGiB;
  r.host_pressure_bytes = 10 * kGiB;
  r.host_demand_bytes = 5 * kGiB;
  auto d = CheckDualConstraint(r);
  assert(d.admitted && d.driver_pass && d.system_pass);
  // Driver full, host ample -> refuse (driver reason).
  r.driver_demand_bytes = 11 * kGiB;
  d = CheckDualConstraint(r);
  assert(!d.admitted && !d.driver_pass && d.system_pass &&
         d.reason == kByteClassDriverBudgetExceeded);
  // Host pressured, GTT spare -> refuse (system reason): spare GTT is
  // not permission.
  r.driver_demand_bytes = 5 * kGiB;
  r.host_pressure_bytes = 115 * kGiB;
  r.host_demand_bytes = 5 * kGiB;
  d = CheckDualConstraint(r);
  assert(!d.admitted && d.driver_pass && !d.system_pass &&
         d.reason == kByteClassSystemAvailableExceeded);
  // Boundary equality admits in both legs.
  r.host_pressure_bytes = 113 * kGiB;
  r.driver_demand_bytes = 10 * kGiB;
  d = CheckDualConstraint(r);
  assert(d.admitted);
  // Unknown constraints are inert, never guessed.
  DualConstraintRequest u;
  u.driver_demand_bytes = 999 * kGiB;
  u.host_demand_bytes = 999 * kGiB;
  d = CheckDualConstraint(u);
  assert(d.admitted && d.driver_pass && d.system_pass);
}
HeadroomSnapshot Snap(std::uint64_t seq, std::uint64_t T, std::uint64_t u,
                      std::uint64_t avail, Clock::time_point at) {
  HeadroomSnapshot s;
  s.sequence = seq;
  s.sampled_at = at;
  s.target_t_bytes = T;
  s.usage_bytes = u;
  s.mem_available_bytes = avail;
  return s;
}
void GovernorComposition() {
  PressureGovernor gov;
  auto t0 = Clock::now();
  // T=100 GiB, usage=10 GiB (host pressure), MemAvailable=50 GiB.
  gov.Evaluate(Snap(1, 100 * kGiB, 10 * kGiB, 50 * kGiB, t0), t0);
  PhaseForecastInputs in;
  in.kv_reservation_bytes = 1 * kGiB;
  // Both legs pass: driver demand 5 (budget 100, used 0), host 5 <= 50-10.
  auto ok = gov.CheckPhaseAdmissionWithByteClasses(
      in, false, t0, 5 * kGiB, 5 * kGiB, 100 * kGiB, "gfx1151-0");
  assert(ok.admitted() && ok.dual_evaluated && ok.dual.admitted);
  // Charge the driver view to near the GTT ceiling via the ledger:
  // driver leg now refuses while the host leg still passes.
  auto gtt = Key(ByteClass::kGttMapped, ByteBackend::kHip,
                 ByteView::kDriverBudget, "gfx1151-0");
  assert(gov.ChargeBytes(gtt, 97 * kGiB) == ByteClassOpStatus::kOk);
  auto full = gov.CheckPhaseAdmissionWithByteClasses(
      in, false, t0, 5 * kGiB, 5 * kGiB, 100 * kGiB, "gfx1151-0");
  assert(!full.admitted() && full.phase.admitted() && !full.dual.driver_pass &&
         full.dual.system_pass);
  // Refund restores admission (exact conservation through the governor).
  assert(gov.RefundBytes(gtt, 97 * kGiB) == ByteClassOpStatus::kOk);
  auto again = gov.CheckPhaseAdmissionWithByteClasses(
      in, false, t0, 5 * kGiB, 5 * kGiB, 100 * kGiB, "gfx1151-0");
  assert(again.admitted());
  // Host pressure leg: demand 45 GiB > 50-10 headroom refuses even
  // with the whole GTT budget spare.
  auto hp = gov.CheckPhaseAdmissionWithByteClasses(
      in, false, t0, 1 * kGiB, 45 * kGiB, 100 * kGiB, "gfx1151-0");
  assert(!hp.admitted() && hp.dual.driver_pass && !hp.dual.system_pass);
  // D2 refusal stands unchanged and the dual leg is not evaluated.
  PhaseForecastInputs big;
  big.kv_reservation_bytes = 95 * kGiB;
  auto refused = gov.CheckPhaseAdmissionWithByteClasses(
      big, false, t0, 1 * kGiB, 1 * kGiB, 100 * kGiB, "gfx1151-0");
  assert(!refused.admitted() && !refused.phase.admitted() &&
         !refused.dual_evaluated);
}
}  // namespace
int main() {
  SameBytesTwoViewsCountedOncePerView();
  PerClassConservation();
  DualConstraintLegs();
  GovernorComposition();
  return 0;
}
