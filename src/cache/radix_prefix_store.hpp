#ifndef GUFO_CACHE_RADIX_PREFIX_STORE_HPP_
#define GUFO_CACHE_RADIX_PREFIX_STORE_HPP_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <vector>

#include "src/cache/eviction_policy.hpp"
#include "src/cache/types.hpp"

namespace gufo::cache {
// Divya R2: radix-structured prefix sharing [single-node].
//
// This slice's radix-structured prefix sharing was designed from the
// prefix-reuse systems catalogued in Divya Chukkapalli's (@divya0795)
// *Distributed Shared KV-Cache for LLM Workflows* companion
// (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion) and the Memory
// pillar of her *Distributed LLM Serving* taxonomy
// (distributed-llm-serving-companion).
//
// Original inventors are credited as well: the radix tree over shared
// prefixes with LRU eviction is SGLang's RadixAttention design; block-
// granular KV allocation and sharing follow PagedAttention (vLLM). Both
// are catalogued in the companions above. Divya credit does not replace
// inventor credit.
//
// What this is: a block-structured prefix store that underlies the
// whole-prompt RAM cache. Token sequences are split into blocks of
// kRadixBlockTokens tokens (the final block of a sequence may be short).
// Blocks form a radix tree: a node per block, children keyed by block
// content, so sequences that share a prefix share the nodes (and the
// stored KV payload) for every whole block they have in common, and
// branch into sibling subtrees where they diverge. Sharing is therefore
// at block granularity: a divergence inside a block shares everything
// before that block and nothing of it. A lookup returns the deepest
// matched prefix (partial-prefix hits), the concatenated payload of the
// reused blocks, and a TTFT estimate.
//
// Reference counting: Acquire/Release pin and unpin every node on a
// matched path; a node with a non-zero refcount is never evicted, and a
// node with children is never evicted (eviction removes leaves, so a
// shared prefix survives while any branch below it survives).
//
// Poison-tested restore (the F16-026 pattern): every block payload is
// stored twice, a live copy and a shadow (checkpoint) copy, plus a
// checksum of the payload. A lookup verifies the checksum of every
// reused block before serving it; a mismatch is counted as poison,
// the block is restored from its shadow, the restore is counted, and
// the restored bytes are then compared against the caller's expected
// payload. A restored block that still differs is a byte mismatch, a
// defect that fails the gate; it is never served silently.
//
// Eviction composes Divya R1's winning policy layer (eviction_policy.hpp,
// on main): the store takes an EvictionPolicyKind. kWorkflowAware (the R1
// winner) evicts leaves whose session declared no pending step before
// step-pending leaves, LRU within each class; kLru is plain LRU; kTtl
// additionally expires leaves unused past the TTL before evicting. The
// production PrefixIndex / RetentionPolicy are not modified by this
// slice; this store is the radix layer the whole-prompt cache can be
// re-based on, proven by its own branched-fixture gate.
//
// TTFT model (same landed-cache constants as R1, see eviction_policy.hpp):
// a full hit costs kLandedCacheHitTtftMs; a partial hit costs that plus
// suffix prefill at kLandedCacheMissTtftMsPerToken per unreused token;
// the baseline is full prefill of every token.
inline constexpr std::size_t kRadixBlockTokens = 16;
inline constexpr std::size_t kRadixBlockPayloadBytes = 256;

struct RadixInsertResult {
  bool admitted{false};
  std::size_t new_blocks{};
  std::size_t reused_blocks{};
};

struct RadixLookupResult {
  std::size_t matched_tokens{};
  std::size_t matched_blocks{};
  bool full_hit{false};
  // Concatenated payload of the reused blocks, in path order.
  std::vector<std::uint8_t> payload;
  double ttft_ms{};
  double baseline_ttft_ms{};
};

struct RadixStats {
  std::size_t inserts{}, lookups{}, full_hits{}, partial_hits{}, misses{},
      matched_tokens{}, evictions{}, expirations{}, refusals{},
      poison_detected{}, poison_restored{}, byte_mismatches{};
};

class RadixPrefixStore {
 public:
  RadixPrefixStore(std::size_t capacity_bytes, EvictionPolicyKind kind,
                   double ttl_seconds);
  // Insert a sequence. `payload` must hold one kRadixBlockPayloadBytes
  // block per block of `tokens` (ceil(tokens/16) blocks), in order: the KV
  // bytes a correct computation of each block must produce.
  RadixInsertResult Insert(double now_s, std::span<const Token> tokens,
                           std::span<const std::uint8_t> payload,
                           bool step_pending);
  // Find the deepest reusable prefix of `tokens`. `expected_payload` is
  // the caller's oracle payload for the whole sequence (same layout as
  // Insert); the reused prefix of it is compared byte for byte against
  // the (verified, restored if poisoned) stored blocks.
  RadixLookupResult Lookup(double now_s, std::span<const Token> tokens,
                           std::span<const std::uint8_t> expected_payload);
  // Pin every node on the matched path of `tokens`; returns matched
  // tokens. Release unpins the same path.
  std::size_t Acquire(std::span<const Token> tokens);
  void Release(std::span<const Token> tokens);
  // Test hook in the F16-026 pattern: corrupt the live payload copy of
  // the deepest node on the path of `tokens` (its shadow stays intact).
  // Returns false when the path is not fully present.
  bool PoisonForTest(std::span<const Token> tokens);
  [[nodiscard]] const RadixStats& Stats() const { return stats_; }
  [[nodiscard]] std::size_t NodeCount() const { return node_count_; }
  [[nodiscard]] std::size_t UsedBytes() const { return used_bytes_; }

 private:
  struct Node {
    std::vector<Token> block;
    std::vector<std::uint8_t> payload;
    std::vector<std::uint8_t> shadow;
    std::uint64_t checksum{};
    Node* parent{};
    std::map<std::vector<Token>, std::unique_ptr<Node>> children;
    std::uint32_t refcount{};
    double last_used_s{};
    std::uint64_t sequence{};
    bool step_pending{false};
    std::size_t bytes{};
  };
  static std::size_t BlockCount(std::size_t tokens);
  static std::size_t NodeBytes(std::size_t block_tokens);
  static std::uint64_t Checksum(std::span<const std::uint8_t> payload);
  Node* FindDeepest(std::span<const Token> tokens, std::size_t* matched);
  Node* PickVictim(Node* exclude);
  bool EvictLeaf(Node* victim);
  void Expire(double now_s);
  std::size_t capacity_bytes_{};
  EvictionPolicyKind kind_;
  double ttl_seconds_{};
  std::unique_ptr<Node> root_;
  std::size_t used_bytes_{};
  std::size_t node_count_{};
  std::uint64_t sequence_{};
  RadixStats stats_;
};
}  // namespace gufo::cache
#endif
