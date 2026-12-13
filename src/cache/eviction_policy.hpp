#ifndef GUFO_CACHE_EVICTION_POLICY_HPP_
#define GUFO_CACHE_EVICTION_POLICY_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace gufo::cache {
// Divya R1: prefix-cache eviction policy study (LRU baseline, TTL retention,
// and one workflow-aware policy), replayed over a fixed trace fixture in
// tests/cache/divya_r1_trace.txt by tests/cache/eviction_policy_test.cpp.
//
// The KV retention policy in this slice follows the workflow-aware retention
// designs surveyed in Divya Chukkapalli's (@divya0795) *Distributed Shared
// KV-Cache for LLM Workflows* companion
// (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion), whose evidence
// matrix catalogues the TTL- and step-graph-based retention systems it is
// modelled on.
//
// Original inventors are credited as well: TTL retention follows Continuum's
// TTL-based retention for paused agent jobs, and the workflow-aware policy
// follows KVFlow's agent-step-graph retention (both catalogued in the
// companion's evidence matrix above). LRU is the baseline policy of the
// incumbent cache literature (vLLM / SGLang radix-cache practice).
//
// This is a policy-study layer over abstract cache entries (key, byte size,
// token count, stored payload bytes). It does not replace the production
// RetentionPolicy in retention.hpp; the study's adopt/reject record decides
// which, if any, of these policies earns integration into it.
//
// Measured constants of the landed RAM prefix cache, from the F16 campaign
// record (repeat-send on the resident): a full repeat prefill of 8,088
// tokens took 3,005.66 ms before the cache and 5.92 ms on a cache hit, with
// byte-identical output. The replay therefore prices a miss at
// tokens * (3005.66 / 8088) ms and a hit at 5.92 ms. These are the study's
// TTFT model inputs, stated here so every reported number can be re-derived.
inline constexpr double kLandedCacheHitTtftMs = 5.92;
inline constexpr double kLandedCacheMissTtftMsPerToken = 3005.66 / 8088.0;

enum class EvictionPolicyKind : std::uint8_t {
  kLru,
  kTtl,
  kWorkflowAware
};

struct EvictionAccess {
  std::string key;
  std::size_t bytes{};
  std::uint32_t tokens{};
  // The sending session declares, at this access, whether it will return for
  // a further agent step that reuses this entry. This is the step-graph edge
  // the workflow-aware policy retains on; the other policies ignore it.
  bool step_pending{false};
  // The payload a correct (re)computation of this entry must produce. On a
  // hit the stored payload must equal this byte for byte.
  std::vector<std::uint8_t> payload;
};

struct EvictionStats {
  std::size_t accesses{}, hits{}, misses{}, evictions{}, expirations{},
      refusals{}, byte_mismatches{}, repeat_accesses{}, repeat_hits{};
  double total_ttft_ms{}, repeat_ttft_ms{};
  [[nodiscard]] double HitRate() const {
    return accesses ? static_cast<double>(hits) / accesses : 0.0;
  }
  [[nodiscard]] double MeanRepeatTtftMs() const {
    return repeat_accesses ? repeat_ttft_ms / repeat_accesses : 0.0;
  }
};

class EvictionPolicyCache {
 public:
  EvictionPolicyCache(EvictionPolicyKind kind, std::size_t capacity_bytes,
                      double ttl_seconds);
  // One replayed access at logical time `now_s` (seconds, non-decreasing).
  // Returns true on a hit. On a hit the stored payload is compared against
  // spec.payload and any difference is counted in stats.byte_mismatches
  // (a defect, never a trade-off). On a miss the entry is admitted subject
  // to the policy; admission may be refused (TTL protection) or evict.
  bool Access(double now_s, const EvictionAccess& spec);
  [[nodiscard]] const EvictionStats& Stats() const { return stats_; }
  [[nodiscard]] std::size_t Size() const { return entries_.size(); }
  [[nodiscard]] std::optional<std::vector<std::uint8_t>> StoredPayload(
      const std::string& key) const;

 private:
  struct Entry {
    std::string key;
    std::size_t bytes{};
    double inserted_s{}, last_used_s{};
    std::uint64_t sequence{};
    bool step_pending{false};
    std::vector<std::uint8_t> payload;
  };
  void Expire(double now_s);
  bool Admit(double now_s, const EvictionAccess& spec);
  std::size_t VictimIndex(bool workflow) const;
  EvictionPolicyKind kind_;
  std::size_t capacity_bytes_{};
  double ttl_seconds_{};
  std::size_t used_bytes_{};
  std::uint64_t sequence_{};
  std::vector<Entry> entries_;
  EvictionStats stats_;
};
}  // namespace gufo::cache
#endif
