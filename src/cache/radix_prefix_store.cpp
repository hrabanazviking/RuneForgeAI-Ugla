#include "src/cache/radix_prefix_store.hpp"

#include <algorithm>
#include <stdexcept>

namespace gufo::cache {
RadixPrefixStore::RadixPrefixStore(std::size_t capacity_bytes,
                                   EvictionPolicyKind kind,
                                   double ttl_seconds)
    : capacity_bytes_(capacity_bytes), kind_(kind), ttl_seconds_(ttl_seconds) {
  root_ = std::make_unique<Node>();
}

std::size_t RadixPrefixStore::BlockCount(std::size_t tokens) {
  return (tokens + kRadixBlockTokens - 1) / kRadixBlockTokens;
}

std::size_t RadixPrefixStore::NodeBytes(std::size_t block_tokens) {
  return kRadixBlockPayloadBytes + block_tokens * sizeof(Token);
}

std::uint64_t RadixPrefixStore::Checksum(
    std::span<const std::uint8_t> payload) {
  std::uint64_t hash = 1469598103934665603ull;
  for (std::uint8_t byte : payload) {
    hash ^= byte;
    hash *= 1099511628211ull;
  }
  return hash;
}

RadixPrefixStore::Node* RadixPrefixStore::FindDeepest(
    std::span<const Token> tokens, std::size_t* matched) {
  Node* node = root_.get();
  std::size_t done = 0;
  while (done < tokens.size()) {
    const std::size_t take = std::min(kRadixBlockTokens, tokens.size() - done);
    const std::vector<Token> block(tokens.begin() + done,
                                   tokens.begin() + done + take);
    auto child = node->children.find(block);
    if (child == node->children.end())
      break;
    node = child->second.get();
    done += take;
  }
  if (matched)
    *matched = done;
  return node;
}

RadixPrefixStore::Node* RadixPrefixStore::PickVictim(Node* exclude) {
  // Leaves only, never the root, never a pinned (refcount > 0) node, never
  // the excluded node (the deepest existing node on an insert path).
  // Order: workflow-aware prefers leaves with no pending step, then LRU
  // (last_used, then insertion sequence for determinism); plain policies
  // are pure LRU.
  Node* best = nullptr;
  std::vector<Node*> stack{root_.get()};
  while (!stack.empty()) {
    Node* node = stack.back();
    stack.pop_back();
    for (auto& entry : node->children)
      stack.push_back(entry.second.get());
    if (node == root_.get() || !node->children.empty() || node->refcount > 0 ||
        node == exclude)
      continue;
    if (!best) {
      best = node;
      continue;
    }
    if (kind_ == EvictionPolicyKind::kWorkflowAware &&
        node->step_pending != best->step_pending) {
      if (!node->step_pending)
        best = node;
      continue;
    }
    if (node->last_used_s < best->last_used_s ||
        (node->last_used_s == best->last_used_s &&
         node->sequence < best->sequence))
      best = node;
  }
  return best;
}

bool RadixPrefixStore::EvictLeaf(Node* victim) {
  if (!victim || !victim->parent || !victim->children.empty() ||
      victim->refcount > 0)
    return false;
  Node* parent = victim->parent;
  used_bytes_ -= victim->bytes;
  --node_count_;
  ++stats_.evictions;
  parent->children.erase(victim->block);
  return true;
}

void RadixPrefixStore::Expire(double now_s) {
  if (kind_ != EvictionPolicyKind::kTtl)
    return;
  // Expire stale leaves repeatedly: removing a leaf can expose its parent
  // as a stale leaf in the same sweep.
  while (Node* victim = PickVictim(nullptr)) {
    if (now_s - victim->last_used_s <= ttl_seconds_)
      return;
    // PickVictim returns the LRU leaf; under TTL the LRU leaf is the only
    // expiry candidate worth checking first, but a step order difference
    // does not apply to the TTL kind, so this is the oldest leaf.
    used_bytes_ -= victim->bytes;
    --node_count_;
    ++stats_.expirations;
    Node* parent = victim->parent;
    parent->children.erase(victim->block);
  }
}

RadixInsertResult RadixPrefixStore::Insert(
    double now_s, std::span<const Token> tokens,
    std::span<const std::uint8_t> payload, bool step_pending) {
  ++stats_.inserts;
  RadixInsertResult result;
  const std::size_t blocks = BlockCount(tokens.size());
  if (payload.size() != blocks * kRadixBlockPayloadBytes)
    throw std::invalid_argument("radix insert payload size mismatch");
  Expire(now_s);
  std::size_t matched = 0;
  Node* deepest = FindDeepest(tokens, &matched);
  result.reused_blocks = BlockCount(matched);
  // Refresh the reused path; the terminal node carries the step flag.
  for (Node* at = deepest; at != root_.get(); at = at->parent)
    at->last_used_s = now_s;
  if (matched == tokens.size() && !tokens.empty()) {
    deepest->step_pending = step_pending;
    result.admitted = true;
    return result;
  }
  // Price the new blocks, then make room before creating any node, so a
  // refusal leaves the tree untouched.
  std::size_t needed = 0;
  for (std::size_t done = matched; done < tokens.size();) {
    const std::size_t take =
        std::min(kRadixBlockTokens, tokens.size() - done);
    needed += NodeBytes(take);
    done += take;
  }
  if (needed > capacity_bytes_) {
    ++stats_.refusals;
    return result;
  }
  while (used_bytes_ + needed > capacity_bytes_) {
    Node* victim = PickVictim(deepest);
    if (!victim) {
      ++stats_.refusals;
      return result;
    }
    EvictLeaf(victim);
  }
  Node* node = deepest;
  for (std::size_t done = matched; done < tokens.size();) {
    const std::size_t take =
        std::min(kRadixBlockTokens, tokens.size() - done);
    const std::size_t block_index = done / kRadixBlockTokens;
    auto fresh = std::make_unique<Node>();
    fresh->block.assign(tokens.begin() + done, tokens.begin() + done + take);
    const auto block_payload =
        payload.subspan(block_index * kRadixBlockPayloadBytes,
                        kRadixBlockPayloadBytes);
    fresh->payload.assign(block_payload.begin(), block_payload.end());
    fresh->shadow = fresh->payload;
    fresh->checksum = Checksum(fresh->payload);
    fresh->parent = node;
    fresh->last_used_s = now_s;
    fresh->sequence = sequence_++;
    fresh->bytes = NodeBytes(take);
    Node* raw = fresh.get();
    node->children.emplace(raw->block, std::move(fresh));
    used_bytes_ += raw->bytes;
    ++node_count_;
    ++result.new_blocks;
    node = raw;
    done += take;
  }
  node->step_pending = step_pending;
  result.admitted = true;
  return result;
}

RadixLookupResult RadixPrefixStore::Lookup(
    double now_s, std::span<const Token> tokens,
    std::span<const std::uint8_t> expected_payload) {
  ++stats_.lookups;
  RadixLookupResult result;
  result.baseline_ttft_ms =
      static_cast<double>(tokens.size()) * kLandedCacheMissTtftMsPerToken;
  Expire(now_s);
  // Walk the matched path root-down, verifying every reused block.
  std::vector<Node*> path;
  Node* node = root_.get();
  std::size_t done = 0;
  while (done < tokens.size()) {
    const std::size_t take = std::min(kRadixBlockTokens, tokens.size() - done);
    const std::vector<Token> block(tokens.begin() + done,
                                   tokens.begin() + done + take);
    auto child = node->children.find(block);
    if (child == node->children.end())
      break;
    node = child->second.get();
    path.push_back(node);
    done += take;
  }
  result.matched_tokens = done;
  result.matched_blocks = path.size();
  result.full_hit = done == tokens.size() && !tokens.empty();
  stats_.matched_tokens += done;
  if (result.full_hit)
    ++stats_.full_hits;
  else if (done > 0)
    ++stats_.partial_hits;
  else
    ++stats_.misses;
  for (std::size_t i = 0; i < path.size(); ++i) {
    Node* at = path[i];
    at->last_used_s = now_s;
    if (Checksum(at->payload) != at->checksum) {
      // Poisoned live copy: restore from the shadow (F16-026 pattern) and
      // only then compare against the caller's oracle bytes.
      ++stats_.poison_detected;
      at->payload = at->shadow;
      if (Checksum(at->payload) == at->checksum)
        ++stats_.poison_restored;
    }
    const std::size_t offset = i * kRadixBlockPayloadBytes;
    if (expected_payload.size() >= offset + kRadixBlockPayloadBytes) {
      const auto expected =
          expected_payload.subspan(offset, kRadixBlockPayloadBytes);
      if (!std::ranges::equal(at->payload, expected))
        ++stats_.byte_mismatches;
    }
    result.payload.insert(result.payload.end(), at->payload.begin(),
                          at->payload.end());
  }
  const std::size_t unreused = tokens.size() - done;
  result.ttft_ms = static_cast<double>(unreused) *
                       kLandedCacheMissTtftMsPerToken +
                   (done > 0 ? kLandedCacheHitTtftMs : 0.0);
  if (result.full_hit)
    result.ttft_ms = kLandedCacheHitTtftMs;
  return result;
}

std::size_t RadixPrefixStore::Acquire(std::span<const Token> tokens) {
  std::size_t matched = 0;
  Node* node = FindDeepest(tokens, &matched);
  for (Node* at = node; at != root_.get(); at = at->parent)
    ++at->refcount;
  return matched;
}

void RadixPrefixStore::Release(std::span<const Token> tokens) {
  std::size_t matched = 0;
  Node* node = FindDeepest(tokens, &matched);
  for (Node* at = node; at != root_.get(); at = at->parent)
    if (at->refcount > 0)
      --at->refcount;
}

bool RadixPrefixStore::PoisonForTest(std::span<const Token> tokens) {
  std::size_t matched = 0;
  Node* node = FindDeepest(tokens, &matched);
  if (matched != tokens.size() || node == root_.get())
    return false;
  node->payload[0] ^= 0xff;
  return true;
}
}  // namespace gufo::cache
