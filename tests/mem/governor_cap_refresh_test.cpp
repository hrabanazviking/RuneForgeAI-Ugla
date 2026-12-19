// MC4-W16: cap-refresh semantics for the M4 runtime pressure governor.
//
// The governor (MC4-W11) re-issues StateLedger::SetPromiseCap on its
// cadence. These tests pin the ledger semantics that refresh relies on,
// using a LOCAL StateLedger (the ledger_test.cpp pattern) so no process
// singleton state leaks between cases:
//   * lowering the cap below current charges blocks only NEW charges --
//     existing charges are untouched and drain normally via Uncharge;
//   * raising the cap restores headroom for new charges;
//   * a refresh can INSTALL a cap where none existed (the FitSessions
//     kFits case, where SharedStateCap never sets one) when headroom
//     shrinks, and removing it (cap 0) restores today's uncapped
//     behaviour exactly.
//
// Pure CPU: no device, no /proc reads. Registered as
// mem_governor_cap_refresh_test (labels cpu;mem).

#include <cassert>
#include <cstddef>
#include <cstdio>

#include "src/mem/ledger.hpp"

namespace {
using gufo::mem::StateLedger;
constexpr std::size_t kGiB = std::size_t{1} << 30;
int failures = 0;
void Expect(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

// Lowering below current charges: existing charges survive, new charges
// block until charges drain below the new cap.
void LowerBelowChargesBlocksOnlyNew() {
  StateLedger ledger;
  ledger.SetPromiseCap(100 * kGiB);
  Expect(ledger.TryCharge(80 * kGiB), "charge 80 under cap 100");
  ledger.SetPromiseCap(50 * kGiB);  // the refresh: cap now below charges
  Expect(ledger.ChargedBytes() == 80 * kGiB, "existing charges untouched by lowering");
  Expect(ledger.ChargeableBytes() == 0, "no chargeable bytes while over cap");
  Expect(!ledger.TryCharge(1), "new 1-byte charge blocked while over cap");
  Expect(!ledger.TryCharge(kGiB), "new 1 GiB charge blocked while over cap");
  ledger.Uncharge(30 * kGiB);  // normal drain still works over the cap
  Expect(ledger.ChargedBytes() == 50 * kGiB, "drain to exactly the new cap");
  Expect(!ledger.TryCharge(1), "at cap: 1 more byte still blocked");
  ledger.Uncharge(10 * kGiB);
  Expect(ledger.TryCharge(10 * kGiB), "charge up to the lowered cap succeeds");
  Expect(ledger.ChargedBytes() == 50 * kGiB, "charged back to lowered cap");
  Expect(!ledger.TryCharge(1), "lowered cap is a hard ceiling for new charges");
}

// Raising the cap restores headroom immediately.
void RaisingRestoresHeadroom() {
  StateLedger ledger;
  ledger.SetPromiseCap(50 * kGiB);
  Expect(ledger.TryCharge(50 * kGiB), "fill to cap 50");
  Expect(!ledger.TryCharge(1), "full at cap 50");
  ledger.SetPromiseCap(100 * kGiB);  // the refresh: headroom returned
  Expect(ledger.ChargeableBytes() == 50 * kGiB, "headroom is cap minus charged");
  Expect(ledger.TryCharge(50 * kGiB), "charge into restored headroom");
  Expect(ledger.ChargedBytes() == 100 * kGiB, "charged to raised cap");
}

// kFits case: no cap was ever installed (cap == 0, uncapped = today's
// behaviour). A refresh installs one when headroom shrinks; setting 0
// again removes it and restores uncapped behaviour bit-for-bit.
void RefreshInstallsCapInFitsCase() {
  StateLedger ledger;
  Expect(ledger.PromiseCap() == 0, "fresh ledger is uncapped");
  Expect(ledger.TryCharge(1000 * kGiB), "uncapped charge always succeeds (today)");
  ledger.Uncharge(1000 * kGiB);
  ledger.SetPromiseCap(600 * kGiB);  // refresh installs a cap in the kFits case
  Expect(ledger.PromiseCap() == 600 * kGiB, "cap installed");
  Expect(!ledger.TryCharge(601 * kGiB), "over installed cap refused");
  Expect(ledger.TryCharge(600 * kGiB), "charge to installed cap succeeds");
  Expect(ledger.ChargeableBytes() == 0, "installed cap exhausted");
  ledger.SetPromiseCap(0);  // refresh removes the cap again
  Expect(ledger.ChargeableBytes() == static_cast<std::size_t>(-1), "uncapped chargeable is SIZE_MAX");
  Expect(ledger.TryCharge(1000 * kGiB), "uncapped again after removal");
}

// Totals() reports reserved clamped at the cap, and follows refreshes.
void TotalsFollowRefresh() {
  StateLedger ledger;
  ledger.AddReserved(100 * kGiB);
  Expect(ledger.Totals().reserved_bytes == 100 * kGiB, "uncapped totals report full reserved");
  ledger.SetPromiseCap(40 * kGiB);
  Expect(ledger.Totals().reserved_bytes == 40 * kGiB, "totals clamp reserved at lowered cap");
  ledger.SetPromiseCap(200 * kGiB);
  Expect(ledger.Totals().reserved_bytes == 100 * kGiB, "totals unclamp when cap raised past reserved");
}
}  // namespace

int main() {
  LowerBelowChargesBlocksOnlyNew();
  RaisingRestoresHeadroom();
  RefreshInstallsCapInFitsCase();
  TotalsFollowRefresh();
  if (failures != 0) { std::fprintf(stderr, "%d expectation(s) failed\n", failures); return 1; }
  std::printf("governor_cap_refresh_test: all expectations passed\n");
  return 0;
}
