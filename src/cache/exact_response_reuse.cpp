#include "src/cache/exact_response_reuse.hpp"

#include <cstring>
#include <limits>

namespace gufo::cache {
namespace {

void AppendU64(std::string& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}
void AppendField(std::string& out, const std::string& s) {
  AppendU64(out, static_cast<std::uint64_t>(s.size()));
  out += s;
}
std::uint64_t DoubleBits(double d) {
  std::uint64_t u;
  std::memcpy(&u, &d, sizeof(u));
  return u;
}
bool WellFormed(const SamplingParameters& p) {
  if (p.temperature != p.temperature || p.top_p != p.top_p) return false;  // NaN
  if (p.temperature < 0.0 || p.temperature == std::numeric_limits<double>::infinity()) return false;
  if (p.top_p <= 0.0 || p.top_p > 1.0) return false;
  if (p.top_k < 0 || p.max_tokens < 0) return false;
  return true;
}
bool Admissible(const ResponseKey& key) {
  return !key.prompt.empty() && !key.rung.empty() &&
         ClassifyCall(key.params) != CallClass::kRefused;
}

}  // namespace

CallClass ClassifyCall(const SamplingParameters& p) {
  if (!WellFormed(p)) return CallClass::kRefused;
  if (p.temperature == 0.0) return CallClass::kGreedy;
  if (p.has_seed) return CallClass::kSeedPinned;
  return CallClass::kRefused;
}

std::string CanonicalResponseKey(const ResponseKey& key) {
  std::string out;
  out += "ERR1";
  AppendField(out, key.prompt);
  AppendField(out, key.rung);
  AppendU64(out, DoubleBits(key.params.temperature));
  AppendU64(out, DoubleBits(key.params.top_p));
  AppendU64(out, static_cast<std::uint64_t>(key.params.top_k));
  AppendU64(out, key.params.has_seed ? 1 : 0);
  AppendU64(out, key.params.has_seed ? key.params.seed : 0);
  AppendU64(out, static_cast<std::uint64_t>(key.params.max_tokens));
  return out;
}

std::uint64_t ResponseKeyDigest(const ResponseKey& key) {
  const std::string c = CanonicalResponseKey(key);
  std::uint64_t h = 1469598103934665603ULL;
  for (unsigned char ch : c) { h ^= ch; h *= 1099511628211ULL; }
  return h;
}

bool ExactResponseReuse::Store(const ResponseKey& key,
                               std::vector<std::uint8_t> response) {
  if (capacity_ == 0 || !Admissible(key)) { ++stats_.refused_stores; return false; }
  const std::string canonical = CanonicalResponseKey(key);
  for (auto& e : entries_) {
    if (e.canonical == canonical) {
      if (e.response == response) { e.last_used = ++tick_; return true; }
      ++stats_.determinism_conflicts;
      return false;
    }
  }
  if (entries_.size() >= capacity_) {
    std::size_t victim = 0;
    for (std::size_t i = 1; i < entries_.size(); ++i)
      if (entries_[i].last_used < entries_[victim].last_used) victim = i;
    entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(victim));
    ++stats_.evictions;
  }
  entries_.push_back(Entry{canonical, std::move(response), ++tick_});
  ++stats_.stores;
  return true;
}

std::optional<std::vector<std::uint8_t>> ExactResponseReuse::Lookup(
    const ResponseKey& key) {
  if (!Admissible(key)) { ++stats_.refused_lookups; return std::nullopt; }
  const std::string canonical = CanonicalResponseKey(key);
  (void)ResponseKeyDigest(key);  // index digest; equality below governs
  for (auto& e : entries_) {
    if (e.canonical == canonical) {
      e.last_used = ++tick_;
      ++stats_.hits;
      return e.response;
    }
  }
  ++stats_.misses;
  return std::nullopt;
}

}  // namespace gufo::cache
