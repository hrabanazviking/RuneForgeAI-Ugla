#ifndef GUFO_CACHE_UMA_KV_PLACEMENT_HPP_
#define GUFO_CACHE_UMA_KV_PLACEMENT_HPP_

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gufo::cache {
// Divya R3: UMA KV placement and admission [single-node].
//
// The tiered KV placement and admission design in this slice draws on the placement-tier taxonomy in Divya Chukkapalli's (@divya0795) *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion), adapted from its multi-tier systems to Ugla's unified-memory hardware.
//
// Original inventor systems credited as well: tiered KV offload /
// placement follows InfiniGen, CachedAttention and Pensieve (HBM+DRAM
// hierarchies) and KVDrive's tier-orchestrated placement, all catalogued
// in the companion above; the GTT-style admission budget follows the
// house's own F16-117 GTT budget slice (driver-published GTT ceiling
// wired into engine admission). Divya credit does not replace inventor
// credit.
//
// What this is: a standalone session-KV placement layer for unified
// memory. It does NOT modify the production engine admission of F16-117
// (gtt_budget.hpp / Model::Load) or the F16-118 placement verdict
// (device-local KV won the scan A/B); it is the session-level policy
// those slices do not cover: which sessions' KV sits in the hot
// working-set tier, which cold sessions are demoted out of it, when a
// demoted session is promoted back on re-access, and when an arriving
// long-context request is refused (or demotes cold KV) instead of
// starving the resident working set.
//
// Measured occupancy census -- every number carries its source:
//  * Per-token KV costs (header arithmetic, trace-evidenced dtypes;
//    MEMORY_BASELINE.md, F16-009): Zen/qwen3 147,456 B/token (36 layers
//    x 8 KV heads x 128 head_dim x 2 B, F16 KV); SmolLM2/llama
//    393,216 B/token (F32 KV); gemma4 E4B 57,344 B/token (F16-118 doc,
//    from the F16-115 census).
//  * Measured occupancy (F16-009 AMENDMENT, proven-load runs under the
//    GPU flock): a Zen IQ3_XXS load drops MemAvailable by 10.92 GiB
//    (keeper re-run) / 10.79 GiB (amendment-closure run) at depth 4096,
//    and 13.67 GiB (median) at depth 32000, recovering fully after.
//    Weights+KV arithmetic for the same fixture is 2.12 GiB at ctx 4096
//    (weights 1.556 GiB + KV 0.563 GiB) -- measured occupancy is
//    ~5.15x the arithmetic total at depth 4096 and ~2.26x at depth
//    32000 (13.67 / 6.06). Admission therefore charges the CONSERVATIVE
//    anchor: kMeasuredOccupancyFactor = 5.15 applied to arithmetic KV
//    bytes. The factor shrinks with depth, so the shallow-depth anchor
//    is the safe side at every depth; this is stated, not hidden.
//  * GTT budget (F16-117, driver-published): GTT total 107,374,182,400 B
//    (100 GiB) on purpleraider while ~118 GiB RAM exists -- the budget
//    is the GTT ceiling, not MemAvailable. The gate uses a scaled-down
//    budget so the policy arithmetic is exercised deterministically on
//    CPU; the constants below keep the real figure on record.
//  * Promotion cost model: demoted KV is still in the same unified
//    memory; promotion is a copy-class movement priced at the measured
//    UMA copy ceiling, 83.97 GB/s H2D at 256 MiB (F16-115 UMA census),
//    over the session's arithmetic KV bytes. A miss is priced with the
//    landed cache's prefill model (R1): tokens x (3005.66/8088) ms.
//    A hot hit is priced at the landed cache's hit cost, 5.92 ms.
//
// Fidelity: placement never changes arithmetic. Every access returns
// the session payload and the gate compares it byte for byte against
// the caller's oracle payload, in both placement modes; any difference
// increments byte_mismatches and is a defect, never a trade-off.
inline constexpr std::size_t kKvBytesPerTokenZen = 147456;
inline constexpr std::size_t kKvBytesPerTokenSmolLM2 = 393216;
inline constexpr std::size_t kKvBytesPerTokenGemma4E4B = 57344;
inline constexpr double kMeasuredOccupancyFactor = 5.15;
inline constexpr std::uint64_t kGttBudgetBytesPurpleraider = 107374182400ull;
inline constexpr double kUmaCopyCeilingGBs = 83.97;
inline constexpr double kPrefillMsPerToken = 3005.66 / 8088.0;
inline constexpr double kHotHitTtftMs = 5.92;

// Charge of one session against the admission budget, in measured-
// occupancy bytes: arithmetic KV bytes scaled by the conservative
// measured factor from the F16-009 amendment (see header).
inline std::size_t OccupancyCharge(std::size_t tokens,
                                   std::size_t bytes_per_token) {
  const double arithmetic = static_cast<double>(tokens) * bytes_per_token;
  return static_cast<std::size_t>(arithmetic * kMeasuredOccupancyFactor + 0.5);
}
// Promotion (demoted -> hot) time for a session's arithmetic KV bytes
// at the measured UMA copy ceiling.
inline double PromotionMs(std::size_t tokens, std::size_t bytes_per_token) {
  const double bytes = static_cast<double>(tokens) * bytes_per_token;
  return bytes / (kUmaCopyCeilingGBs * 1e9) * 1000.0;
}

enum class PlacementTier : std::uint8_t { kHot, kCold };

enum class AdmitResult : std::uint8_t {
  kAdmittedHot,   // placed in the hot tier (possibly after demotions)
  kAdmittedCold,  // placed directly in the cold tier
  kRefused        // would breach the total budget; nothing changed
};

struct PlacementAccessResult {
  bool hit{false};          // session present (either tier)
  bool promoted{false};     // this access promoted a cold session
  double ttft_ms{};         // priced by the models in the header
  std::vector<std::uint8_t> payload;  // served bytes (empty on miss)
};

struct PlacementStats {
  std::size_t admissions{}, refusals{}, demotions{}, promotions{},
      evictions{}, hot_hits{}, cold_hits{}, misses{}, byte_mismatches{};
  double total_ttft_ms{};
};

// Placement-enabled manager: hot tier bounded by hot_budget_bytes,
// hot+cold bounded by total_budget_bytes (both in occupancy-charge
// bytes). Demotion is LRU within the hot tier, except that a session
// whose next step is pending (agent loop paused on a tool call) is
// demoted only after every non-pending session -- the R1 workflow-aware
// lesson applied to placement. Eviction (from cold, LRU first) happens
// only when a new admission cannot fit even after demoting everything
// demotable; a single session whose charge alone exceeds the total
// budget is refused outright.
class UmaKvPlacement {
 public:
  UmaKvPlacement(std::size_t hot_budget_bytes, std::size_t total_budget_bytes);
  AdmitResult Admit(double now_s, const std::string& session, std::size_t tokens,
                    std::size_t bytes_per_token,
                    const std::vector<std::uint8_t>& payload, bool step_pending);
  // Access a session. On a hit the stored payload is compared byte for
  // byte against `oracle_payload`; a difference is a byte_mismatches
  // defect. A cold hit promotes the session to hot (demoting others as
  // needed). A miss is priced at full prefill.
  PlacementAccessResult Access(double now_s, const std::string& session,
                               std::size_t tokens, std::size_t bytes_per_token,
                               const std::vector<std::uint8_t>& oracle_payload);
  [[nodiscard]] bool Contains(const std::string& session) const;
  [[nodiscard]] bool IsHot(const std::string& session) const;
  [[nodiscard]] std::size_t HotCharge() const { return hot_charge_; }
  [[nodiscard]] std::size_t TotalCharge() const { return total_charge_; }
  [[nodiscard]] const PlacementStats& Stats() const { return stats_; }

 private:
  struct Entry {
    std::size_t tokens{};
    std::size_t bytes_per_token{};
    std::size_t charge{};
    bool step_pending{false};
    double last_used_s{};
    std::uint64_t seq{};
    PlacementTier tier{PlacementTier::kHot};
    std::vector<std::uint8_t> payload;
  };
  void DemoteOne();
  bool MakeHotRoom(std::size_t charge);
  std::size_t hot_budget_, total_budget_;
  std::size_t hot_charge_{}, total_charge_{};
  std::uint64_t next_seq_{};
  std::map<std::string, Entry> entries_;
  PlacementStats stats_;
};

// Placement-OFF baseline for the A/B gate: one flat tier, LRU eviction,
// same total budget, no demotion/promotion. A session evicted here is
// gone: its next access is a full-prefill miss. This is the control the
// placement mode must beat on cold-session re-access.
class FlatKvPlacement {
 public:
  explicit FlatKvPlacement(std::size_t total_budget_bytes);
  AdmitResult Admit(double now_s, const std::string& session, std::size_t tokens,
                    std::size_t bytes_per_token,
                    const std::vector<std::uint8_t>& payload, bool step_pending);
  PlacementAccessResult Access(double now_s, const std::string& session,
                               std::size_t tokens, std::size_t bytes_per_token,
                               const std::vector<std::uint8_t>& oracle_payload);
  [[nodiscard]] bool Contains(const std::string& session) const;
  [[nodiscard]] const PlacementStats& Stats() const { return stats_; }

 private:
  struct Entry {
    std::size_t charge{};
    double last_used_s{};
    std::uint64_t seq{};
    std::vector<std::uint8_t> payload;
  };
  std::size_t total_budget_;
  std::size_t total_charge_{};
  std::uint64_t next_seq_{};
  std::map<std::string, Entry> entries_;
  PlacementStats stats_;
};
}  // namespace gufo::cache
#endif
