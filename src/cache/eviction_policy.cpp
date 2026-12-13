#include "src/cache/eviction_policy.hpp"

#include <algorithm>
#include <limits>

namespace gufo::cache {
EvictionPolicyCache::EvictionPolicyCache(EvictionPolicyKind kind,
                                         std::size_t capacity_bytes,
                                         double ttl_seconds)
    : kind_(kind), capacity_bytes_(capacity_bytes), ttl_seconds_(ttl_seconds) {}

void EvictionPolicyCache::Expire(double now_s) {
  if (kind_ != EvictionPolicyKind::kTtl)
    return;
  for (std::size_t i = 0; i < entries_.size();) {
    if (now_s - entries_[i].last_used_s > ttl_seconds_) {
      used_bytes_ -= entries_[i].bytes;
      entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
      ++stats_.expirations;
    } else {
      ++i;
    }
  }
}

std::size_t EvictionPolicyCache::VictimIndex(bool workflow) const {
  // Least recently used first; insertion sequence breaks ties so the choice
  // is deterministic. The workflow-aware order prefers entries whose
  // session declared no pending step (completed or single-shot work), then
  // falls back to plain LRU among step-pending entries.
  std::size_t best = std::numeric_limits<std::size_t>::max();
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    if (best == std::numeric_limits<std::size_t>::max()) {
      best = i;
      continue;
    }
    const Entry& a = entries_[i];
    const Entry& b = entries_[best];
    if (workflow && a.step_pending != b.step_pending) {
      if (!a.step_pending)
        best = i;
      continue;
    }
    if (a.last_used_s < b.last_used_s ||
        (a.last_used_s == b.last_used_s && a.sequence < b.sequence))
      best = i;
  }
  return best;
}

bool EvictionPolicyCache::Admit(double now_s, const EvictionAccess& spec) {
  if (spec.bytes > capacity_bytes_) {
    ++stats_.refusals;
    return false;
  }
  while (used_bytes_ + spec.bytes > capacity_bytes_) {
    if (entries_.empty()) {
      ++stats_.refusals;
      return false;
    }
    if (kind_ == EvictionPolicyKind::kTtl) {
      // TTL retention (Continuum pattern): an entry inside its TTL window is
      // protected, because the pause it is retained across has not elapsed.
      // Expired entries were already swept by Expire(), so if nothing here
      // is expired the new entry is refused rather than evicting a retained
      // one. The refusal is the policy working, and it is counted as such.
      ++stats_.refusals;
      return false;
    }
    const std::size_t victim =
        VictimIndex(kind_ == EvictionPolicyKind::kWorkflowAware);
    used_bytes_ -= entries_[victim].bytes;
    entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(victim));
    ++stats_.evictions;
  }
  entries_.push_back(Entry{spec.key, spec.bytes, now_s, now_s, sequence_++,
                           spec.step_pending, spec.payload});
  used_bytes_ += spec.bytes;
  return true;
}

bool EvictionPolicyCache::Access(double now_s, const EvictionAccess& spec) {
  ++stats_.accesses;
  Expire(now_s);
  for (auto& entry : entries_) {
    if (entry.key != spec.key)
      continue;
    ++stats_.hits;
    if (entry.payload != spec.payload)
      ++stats_.byte_mismatches;
    entry.last_used_s = now_s;
    entry.step_pending = spec.step_pending;
    return true;
  }
  ++stats_.misses;
  Admit(now_s, spec);
  return false;
}

std::optional<std::vector<std::uint8_t>> EvictionPolicyCache::StoredPayload(
    const std::string& key) const {
  for (const auto& entry : entries_)
    if (entry.key == key)
      return entry.payload;
  return std::nullopt;
}
}  // namespace gufo::cache
