#include "src/cache/paged_kv_allocator.hpp"
#include <algorithm>
namespace gufo::cache {
PagedKvAllocator::PagedKvAllocator(std::size_t n) : num_blocks_(n), blocks_(n) {
  for (std::size_t i = n; i-- > 0;) free_list_.push_back(i);
  for (auto& b : blocks_) b.data.assign(kPagedBlockTokens * kPagedSlotBytes, 0);
}
std::size_t PagedKvAllocator::TakeBlock() {
  std::size_t b = free_list_.back(); free_list_.pop_back();
  blocks_[b].refcount = 1; std::fill(blocks_[b].data.begin(), blocks_[b].data.end(), 0);
  return b;
}
void PagedKvAllocator::ReleaseBlock(std::size_t b) {
  if (--blocks_[b].refcount == 0) free_list_.push_back(b);
}
static std::size_t BlocksFor(std::size_t t) { return (t + kPagedBlockTokens - 1) / kPagedBlockTokens; }
bool PagedKvAllocator::Allocate(std::uint64_t seq, std::size_t tokens) {
  if (seqs_.count(seq) || BlocksFor(tokens) > free_list_.size()) { ++extra_.refusals; return false; }
  Seq s; s.tokens = tokens;
  for (std::size_t i = 0; i < BlocksFor(tokens); ++i) s.table.push_back(TakeBlock());
  seqs_.emplace(seq, std::move(s)); ++extra_.allocs; return true;
}
bool PagedKvAllocator::Append(std::uint64_t seq, std::size_t extra) {
  auto it = seqs_.find(seq); if (it == seqs_.end()) return false;
  std::size_t need = BlocksFor(it->second.tokens + extra) - it->second.table.size();
  if (need > free_list_.size()) { ++extra_.refusals; return false; }
  for (std::size_t i = 0; i < need; ++i) it->second.table.push_back(TakeBlock());
  it->second.tokens += extra; return true;
}
bool PagedKvAllocator::Free(std::uint64_t seq) {
  auto it = seqs_.find(seq); if (it == seqs_.end()) return false;
  for (auto b : it->second.table) ReleaseBlock(b);
  seqs_.erase(it); ++extra_.frees; return true;
}
bool PagedKvAllocator::ForkShared(std::uint64_t dst, std::uint64_t src, std::size_t shared_tokens, std::size_t dst_tokens) {
  auto it = seqs_.find(src);
  if (it == seqs_.end() || seqs_.count(dst)) return false;
  std::size_t shared_blocks = std::min(BlocksFor(shared_tokens), it->second.table.size());
  std::size_t need = BlocksFor(dst_tokens) - shared_blocks;
  if (BlocksFor(dst_tokens) < shared_blocks || need > free_list_.size()) { ++extra_.refusals; return false; }
  Seq s; s.tokens = dst_tokens;
  for (std::size_t i = 0; i < shared_blocks; ++i) { s.table.push_back(it->second.table[i]); ++blocks_[s.table.back()].refcount; }
  for (std::size_t i = 0; i < need; ++i) s.table.push_back(TakeBlock());
  seqs_.emplace(dst, std::move(s)); ++extra_.allocs; return true;
}
bool PagedKvAllocator::WriteToken(std::uint64_t seq, std::size_t pos, const std::vector<std::uint8_t>& bytes) {
  auto it = seqs_.find(seq);
  if (it == seqs_.end() || pos >= it->second.tokens || bytes.size() != kPagedSlotBytes) return false;
  std::size_t bi = pos / kPagedBlockTokens, off = (pos % kPagedBlockTokens) * kPagedSlotBytes;
  std::size_t b = it->second.table[bi];
  if (blocks_[b].refcount > 1) {  // copy-on-write
    if (free_list_.empty()) { ++extra_.refusals; return false; }
    std::size_t nb = TakeBlock(); blocks_[nb].data = blocks_[b].data;
    ReleaseBlock(b); it->second.table[bi] = nb; b = nb; ++extra_.cow_copies;
  }
  std::copy(bytes.begin(), bytes.end(), blocks_[b].data.begin() + off); return true;
}
std::vector<std::uint8_t> PagedKvAllocator::ReadAll(std::uint64_t seq) const {
  std::vector<std::uint8_t> out; auto it = seqs_.find(seq); if (it == seqs_.end()) return out;
  out.reserve(it->second.tokens * kPagedSlotBytes);
  for (std::size_t p = 0; p < it->second.tokens; ++p) {
    const auto& blk = blocks_[it->second.table[p / kPagedBlockTokens]];
    std::size_t off = (p % kPagedBlockTokens) * kPagedSlotBytes;
    out.insert(out.end(), blk.data.begin() + off, blk.data.begin() + off + kPagedSlotBytes);
  }
  return out;
}
std::size_t PagedKvAllocator::Tokens(std::uint64_t seq) const { auto it = seqs_.find(seq); return it == seqs_.end() ? 0 : it->second.tokens; }
PagedStats PagedKvAllocator::Stats() const {
  PagedStats s = extra_; s.total_blocks = num_blocks_; s.free_blocks = free_list_.size();
  s.used_blocks = num_blocks_ - s.free_blocks; s.sequences = seqs_.size();
  for (const auto& b : blocks_) if (b.refcount > 1) ++s.shared_blocks;
  for (const auto& [id, sq] : seqs_) s.internal_frag_bytes += (BlocksFor(sq.tokens) * kPagedBlockTokens - sq.tokens) * kPagedSlotBytes;
  return s;
}
}  // namespace gufo::cache
