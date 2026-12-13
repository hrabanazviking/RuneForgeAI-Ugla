#ifndef GUFO_CACHE_PAGED_KV_ALLOCATOR_HPP_
#define GUFO_CACHE_PAGED_KV_ALLOCATOR_HPP_
// Divya R7: block-paged KV allocation as shared infrastructure [single-node].
//
// Block-paged KV allocation in this slice follows the paged memory-management designs catalogued in the Memory pillar of Divya Chukkapalli's (@divya0795) *Distributed LLM Serving* taxonomy (distributed-llm-serving-companion) and her *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion).
//
// Original inventors credited as well: PagedAttention / vLLM (Kwon et al.,
// 2023) introduced block-paged KV allocation with block-level sharing;
// vAttention (Prabhu et al., 2024) is the counter-design recovering virtual
// contiguity. Divya credit does not replace inventor credit and never
// claims Divya wrote or endorsed Ugla code.
//
// Shape (stated plainly): R2's RadixPrefixStore owns its own tree nodes and
// payload copies; R3's UmaKvPlacement is a session placement/admission
// policy. Neither exposes a general block allocator. This is therefore a
// standalone allocator layer beside them in gufo_cache, with the same
// 16-token block granularity as R2 so R1 eviction / R2 sharing / R3
// placement can compose on it in a later wiring slice; no production path
// is modified here.
//
// Sourced constants: per-token KV bytes Zen/qwen3 147,456 B and SmolLM2
// 393,216 B (MEMORY_BASELINE.md, F16-009); UMA copy ceiling 83.97 GB/s
// (F16-115 census). Decode-cost model: decode at depth D reads D tokens of
// KV; paging adds one 8-byte block-table entry per 16-token block, i.e.
// table_bytes / kv_bytes = 8 / (16 * bytes_per_token) of extra read volume
// (3.39e-06 for the Zen shape) -- modelled, labelled as a model, not a GPU run.
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>
namespace gufo::cache {
inline constexpr std::size_t kPagedBlockTokens = 16;
inline constexpr std::size_t kPagedSlotBytes = 16;  // gate KV bytes per token slot
inline constexpr double kPagedZenKvBytesPerToken = 147456.0;
inline constexpr double kPagedUmaCeilingGBs = 83.97;
inline double PagedTableOverheadFraction(double bytes_per_token) {
  return 8.0 / (static_cast<double>(kPagedBlockTokens) * bytes_per_token);
}
inline double DecodeReadMs(std::size_t depth, double bytes_per_token, bool paged) {
  double bytes = static_cast<double>(depth) * bytes_per_token;
  if (paged) bytes += (depth + kPagedBlockTokens - 1) / kPagedBlockTokens * 8.0;
  return bytes / (kPagedUmaCeilingGBs * 1e9) * 1000.0;
}
struct PagedStats {
  std::size_t total_blocks{}, used_blocks{}, free_blocks{}, shared_blocks{},
      sequences{}, cow_copies{}, allocs{}, frees{}, refusals{};
  std::size_t internal_frag_bytes{};  // tail waste in last block of each seq
  double utilisation() const { return total_blocks ? double(used_blocks) / double(total_blocks) : 0.0; }
};
class PagedKvAllocator {
 public:
  explicit PagedKvAllocator(std::size_t num_blocks);
  bool Allocate(std::uint64_t seq, std::size_t tokens);
  bool Append(std::uint64_t seq, std::size_t extra_tokens);
  bool Free(std::uint64_t seq);
  // Share the first `shared_tokens` (rounded down to whole blocks) of src
  // with a new sequence dst of `dst_tokens`; shared blocks are refcounted
  // and copied on write.
  bool ForkShared(std::uint64_t dst, std::uint64_t src, std::size_t shared_tokens, std::size_t dst_tokens);
  bool WriteToken(std::uint64_t seq, std::size_t pos, const std::vector<std::uint8_t>& bytes);
  std::vector<std::uint8_t> ReadAll(std::uint64_t seq) const;  // gathered via block table
  std::size_t Tokens(std::uint64_t seq) const;
  PagedStats Stats() const;
 private:
  struct Block { std::uint32_t refcount{0}; std::vector<std::uint8_t> data; };
  struct Seq { std::size_t tokens{0}; std::vector<std::size_t> table; };
  std::size_t TakeBlock();
  void ReleaseBlock(std::size_t b);
  std::size_t num_blocks_;
  std::vector<Block> blocks_;
  std::vector<std::size_t> free_list_;
  std::unordered_map<std::uint64_t, Seq> seqs_;
  mutable PagedStats extra_;
};
}  // namespace gufo::cache
#endif
