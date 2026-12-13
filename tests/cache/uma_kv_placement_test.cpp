// Divya R3 gate: UMA KV placement and admission [single-node].
//
// The tiered KV placement and admission design in this slice draws on the placement-tier taxonomy in Divya Chukkapalli's (@divya0795) *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion), adapted from its multi-tier systems to Ugla's unified-memory hardware.
//
// Gate: placement ON vs OFF A/B on identical fixtures. ON: hot/cold
// tiers, GTT-style admission budget charged at MEASURED occupancy
// (F16-009 amendment factor 5.15 over arithmetic KV bytes), demotion of
// cold sessions, promotion on re-access. OFF: flat LRU tier with only
// the hot-sized budget. Assertions: the resident working set is never
// starved by an oversized arrival (refused, in both modes); a demoted
// session re-accesses at promotion cost, not full prefill; an evicted
// session in OFF mode pays full prefill; budgets are never exceeded;
// and every served payload is byte-identical to the oracle in both
// modes (any byte change is a defect).
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/cache/uma_kv_placement.hpp"
using namespace gufo::cache;
namespace {
int failures{};
void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}
bool Near(double a, double b) { return std::fabs(a - b) < 0.01; }
std::vector<std::uint8_t> Payload(const std::string& name) {
  std::vector<std::uint8_t> out(64);
  std::uint64_t s = 1469598103934665603ull;
  for (char c : name) { s ^= static_cast<std::uint8_t>(c); s *= 1099511628211ull; }
  for (auto& b : out) { s *= 1099511628211ull; b = static_cast<std::uint8_t>(s >> 56); }
  return out;
}
constexpr std::size_t kUnit = 1000;  // tokens per fixture session
std::size_t UnitCharge() { return OccupancyCharge(kUnit, kKvBytesPerTokenZen); }
}  // namespace

int main() {
  // Census constants carry their sources (header): assert them.
  Check(kKvBytesPerTokenZen == 147456, "Zen KV B/token (MEMORY_BASELINE)");
  Check(kKvBytesPerTokenSmolLM2 == 393216, "SmolLM2 KV B/token");
  Check(kKvBytesPerTokenGemma4E4B == 57344, "gemma4 E4B KV B/token");
  Check(kGttBudgetBytesPurpleraider == 107374182400ull, "GTT total (F16-117)");
  Check(Near(kMeasuredOccupancyFactor, 5.15), "occupancy factor (F16-009 amend.)");
  // Measured anchor: Zen arithmetic at ctx 4096 = 603,979,776 B of KV;
  // charged at the factor it must exceed 5x arithmetic (conservative).
  const std::size_t arith4096 = 4096 * kKvBytesPerTokenZen;
  Check(OccupancyCharge(4096, kKvBytesPerTokenZen) > arith4096 * 5,
        "charge uses measured occupancy, not arithmetic");
  const double prefill1000 = kUnit * kPrefillMsPerToken;   // ~371.57 ms
  const double promote1000 = PromotionMs(kUnit, kKvBytesPerTokenZen);  // ~1.76 ms
  Check(promote1000 < prefill1000 / 100.0, "promotion << prefill");

  const std::size_t hot_budget = 2 * UnitCharge();
  const std::size_t total_budget = 6 * UnitCharge();

  // ---- Placement ON ----
  UmaKvPlacement on(hot_budget, total_budget);
  Check(on.Admit(0, "W", kUnit, kKvBytesPerTokenZen, Payload("W"), true) ==
            AdmitResult::kAdmittedHot, "ON: W admitted hot");
  Check(on.Admit(1, "F", kUnit, kKvBytesPerTokenZen, Payload("F"), false) ==
            AdmitResult::kAdmittedHot, "ON: F admitted hot");
  auto w_use = on.Access(1.5, "W", kUnit, kKvBytesPerTokenZen, Payload("W"));
  Check(w_use.hit && Near(w_use.ttft_ms, kHotHitTtftMs), "ON: W hot hit");
  // B arrives: F (non-pending) demotes before pending-step W.
  Check(on.Admit(2, "B", kUnit, kKvBytesPerTokenZen, Payload("B"), false) ==
            AdmitResult::kAdmittedHot, "ON: B admitted hot");
  Check(on.IsHot("W") && !on.IsHot("F") && on.Contains("F"),
        "ON: F demoted to cold, W stays hot");
  Check(on.Stats().demotions == 1, "ON: exactly one demotion");
  Check(on.HotCharge() <= hot_budget && on.TotalCharge() <= total_budget,
        "ON: budgets respected after demotion");
  // F re-access: cold hit, promoted at copy-ceiling cost, byte-identical.
  auto f_use = on.Access(3, "F", kUnit, kKvBytesPerTokenZen, Payload("F"));
  Check(f_use.hit && f_use.promoted, "ON: F promoted on re-access");
  Check(Near(f_use.ttft_ms, promote1000), "ON: F re-access at promotion cost");
  Check(f_use.payload == Payload("F"), "ON: F payload byte-identical");
  Check(on.IsHot("F") && !on.IsHot("B"), "ON: promotion demoted B");
  // Oversized long-context arrival is refused; the working set survives.
  Check(on.Admit(4, "HUGE", 10000, kKvBytesPerTokenZen, Payload("HUGE"), false) ==
            AdmitResult::kRefused, "ON: HUGE refused by admission budget");
  Check(on.Contains("W") && on.Contains("F") && on.Contains("B"),
        "ON: refusal starved nobody");
  auto w_use2 = on.Access(5, "W", kUnit, kKvBytesPerTokenZen, Payload("W"));
  Check(w_use2.hit && Near(w_use2.ttft_ms, kHotHitTtftMs),
        "ON: W still hot after HUGE");
  // Fill the total budget, then one more: coldest cold entry (B) evicts,
  // pending-step W survives.
  on.Admit(6, "D", kUnit, kKvBytesPerTokenZen, Payload("D"), false);
  on.Admit(7, "E", kUnit, kKvBytesPerTokenZen, Payload("E"), false);
  on.Admit(8, "G", kUnit, kKvBytesPerTokenZen, Payload("G"), false);
  Check(on.TotalCharge() == total_budget, "ON: total budget exactly filled");
  on.Admit(9, "H", kUnit, kKvBytesPerTokenZen, Payload("H"), false);
  Check(!on.Contains("B") && on.Contains("W"),
        "ON: cold LRU (B) evicted, W survives");
  Check(on.Stats().evictions == 1, "ON: exactly one eviction");
  Check(on.TotalCharge() <= total_budget && on.HotCharge() <= hot_budget,
        "ON: budgets respected at end");
  Check(on.Stats().byte_mismatches == 0, "ON: zero byte mismatches");
  std::cout << "ON: demotions=" << on.Stats().demotions
            << " promotions=" << on.Stats().promotions
            << " evictions=" << on.Stats().evictions
            << " refusals=" << on.Stats().refusals
            << " hot_hits=" << on.Stats().hot_hits
            << " cold_hits=" << on.Stats().cold_hits
            << " byte_mismatches=" << on.Stats().byte_mismatches
            << " F_reaccess_ms=" << f_use.ttft_ms << '\n';

  // ---- Placement OFF (flat LRU, hot-sized budget only) ----
  FlatKvPlacement off(hot_budget);
  off.Admit(0, "W", kUnit, kKvBytesPerTokenZen, Payload("W"), true);
  off.Admit(1, "F", kUnit, kKvBytesPerTokenZen, Payload("F"), false);
  auto w_off = off.Access(1.5, "W", kUnit, kKvBytesPerTokenZen, Payload("W"));
  Check(w_off.hit, "OFF: W hit before pressure");
  off.Admit(2, "B", kUnit, kKvBytesPerTokenZen, Payload("B"), false);
  Check(!off.Contains("F"), "OFF: B arrival evicted F (no cold tier)");
  auto f_off = off.Access(3, "F", kUnit, kKvBytesPerTokenZen, Payload("F"));
  Check(!f_off.hit && Near(f_off.ttft_ms, prefill1000),
        "OFF: F re-access pays full prefill");
  Check(off.Admit(4, "HUGE", 10000, kKvBytesPerTokenZen, Payload("HUGE"), false) ==
            AdmitResult::kRefused, "OFF: HUGE refused");
  Check(off.Stats().byte_mismatches == 0, "OFF: zero byte mismatches");
  std::cout << "OFF: evictions=" << off.Stats().evictions
            << " misses=" << off.Stats().misses
            << " byte_mismatches=" << off.Stats().byte_mismatches
            << " F_reaccess_ms=" << f_off.ttft_ms << '\n';
  // The A/B headline: same fixture, demoted-then-promoted vs evicted.
  Check(f_use.ttft_ms < f_off.ttft_ms / 100.0,
        "A/B: promotion at least 100x cheaper than re-prefill");
  std::cout << "A/B: F re-access ON=" << f_use.ttft_ms
            << " ms vs OFF=" << f_off.ttft_ms << " ms\n";

  if (failures) {
    std::cerr << failures << " CHECK(S) FAILED\n";
    return 1;
  }
  std::cout << "ALL CHECKS PASSED\n";
  return 0;
}
