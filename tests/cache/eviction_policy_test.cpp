// Divya R1 replay gate: LRU baseline vs TTL retention vs workflow-aware
// (agent-step-aware) retention over the fixed trace in divya_r1_trace.txt.
//
// The KV retention policy in this slice follows the workflow-aware retention
// designs surveyed in Divya Chukkapalli's (@divya0795) *Distributed Shared
// KV-Cache for LLM Workflows* companion
// (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion), whose evidence
// matrix catalogues the TTL- and step-graph-based retention systems it is
// modelled on. TTL retention follows Continuum; step-graph retention
// follows KVFlow (original inventors, both catalogued in that matrix).
//
// Gate: byte-identical payload on every hit (any mismatch fails the test),
// and the printed per-policy hit rate / repeat-send TTFT table is the
// evidence the slice record's adopt/reject verdicts rest on. TTFT uses the
// landed cache's measured constants (see eviction_policy.hpp).
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "src/cache/eviction_policy.hpp"
using namespace gufo::cache;
namespace {
int failures{};
void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}
// Deterministic 256-byte payload for a (key, tokens) pair: the bytes a
// correct recomputation of this prefix's KV must produce, for the
// byte-identity check on hits.
std::vector<std::uint8_t> Payload(const std::string& key, std::uint32_t tokens) {
  std::uint64_t state = 1469598103934665603ull;
  for (char c : key) {
    state ^= static_cast<std::uint8_t>(c);
    state *= 1099511628211ull;
  }
  state ^= tokens + 0x9e3779b97f4a7c15ull;
  std::vector<std::uint8_t> out(256);
  for (auto& b : out) {
    state += 0x9e3779b97f4a7c15ull;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    b = static_cast<std::uint8_t>(z ^ (z >> 31));
  }
  return out;
}
struct Row {
  double t{};
  std::string key;
  std::uint32_t tokens{};
  std::size_t bytes{};
  bool pending{};
};
std::vector<Row> LoadTrace(const char* path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error(std::string("cannot open trace ") + path);
  std::vector<Row> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream ss(line);
    Row r;
    int pending{};
    if (!(ss >> r.t >> r.key >> r.tokens >> r.bytes >> pending))
      throw std::runtime_error("bad trace line: " + line);
    r.pending = pending != 0;
    rows.push_back(r);
  }
  return rows;
}
struct Result {
  std::string name;
  EvictionStats stats;
  double total_ttft{};
  std::size_t repeats{}, repeat_hits{};
  double repeat_ttft{};
};
Result Replay(EvictionPolicyKind kind, const char* name,
              const std::vector<Row>& rows) {
  EvictionPolicyCache cache(kind, 300, 30.0);
  Result r;
  r.name = name;
  std::set<std::string> seen;
  for (const auto& row : rows) {
    const bool repeat = seen.count(row.key) != 0;
    seen.insert(row.key);
    const bool hit = cache.Access(
        row.t, EvictionAccess{row.key, row.bytes, row.tokens, row.pending,
                               Payload(row.key, row.tokens)});
    const double ttft =
        hit ? kLandedCacheHitTtftMs
            : row.tokens * kLandedCacheMissTtftMsPerToken;
    r.total_ttft += ttft;
    if (repeat) {
      ++r.repeats;
      r.repeat_hits += hit ? 1 : 0;
      r.repeat_ttft += ttft;
    }
  }
  r.stats = cache.Stats();
  std::cout << "policy=" << name << " accesses=" << r.stats.accesses
            << " hits=" << r.stats.hits << " misses=" << r.stats.misses
            << " hit_rate=" << r.stats.HitRate()
            << " evictions=" << r.stats.evictions
            << " expirations=" << r.stats.expirations
            << " refusals=" << r.stats.refusals
            << " byte_mismatches=" << r.stats.byte_mismatches
            << " repeat_accesses=" << r.repeats
            << " repeat_hits=" << r.repeat_hits
            << " mean_repeat_ttft_ms="
            << (r.repeats ? r.repeat_ttft / r.repeats : 0.0)
            << " mean_ttft_ms="
            << (r.stats.accesses ? r.total_ttft / r.stats.accesses : 0.0)
            << '\n';
  return r;
}
}  // namespace
int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: cache_eviction_policy_test <trace>\n";
    return 2;
  }
  const auto rows = LoadTrace(argv[1]);
  Check(rows.size() == 22, "trace has 22 accesses");
  const auto lru = Replay(EvictionPolicyKind::kLru, "lru", rows);
  const auto ttl = Replay(EvictionPolicyKind::kTtl, "ttl", rows);
  const auto wf = Replay(EvictionPolicyKind::kWorkflowAware, "workflow", rows);
  for (const auto* r : {&lru, &ttl, &wf}) {
    Check(r->stats.byte_mismatches == 0,
          r->name + ": byte-identical output on every hit");
    Check(r->stats.accesses == rows.size(), r->name + ": all accesses seen");
    Check(r->stats.hits + r->stats.misses == r->stats.accesses,
          r->name + ": hits+misses == accesses");
  }
  // Expected replay outcomes on this fixture (hand-derived in the slice
  // record and verified against this run): the pause-and-resume shape is
  // exactly the case LRU loses, TTL partly saves, and step-graph retention
  // saves in full.
  Check(lru.stats.hits == 4, "lru hits == 4");
  Check(ttl.stats.hits == 6, "ttl hits == 6");
  Check(wf.stats.hits == 8, "workflow hits == 8");
  Check(wf.repeat_hits == wf.repeats, "workflow: every repeat hits");
  Check(wf.stats.hits > ttl.stats.hits && ttl.stats.hits > lru.stats.hits,
        "workflow > ttl > lru on this trace");
  // Unit checks: TTL expiry, oversize refusal, pending protection.
  {
    EvictionPolicyCache c(EvictionPolicyKind::kTtl, 300, 30.0);
    const auto p = Payload("x", 10);
    Check(!c.Access(0, {"x", 100, 10, false, p}), "ttl: first access misses");
    Check(c.Access(10, {"x", 100, 10, false, p}), "ttl: inside TTL hits");
    Check(!c.Access(100, {"x", 100, 10, false, p}), "ttl: after TTL misses");
    Check(c.Stats().expirations == 1, "ttl: one expiration counted");
    Check(!c.Access(101, {"big", 301, 10, false, p}), "oversize misses");
    Check(c.Stats().refusals == 1, "oversize refused");
  }
  {
    EvictionPolicyCache c(EvictionPolicyKind::kWorkflowAware, 200, 30.0);
    const auto pa = Payload("a", 10), pb = Payload("b", 10),
               pc = Payload("c", 10);
    Check(!c.Access(0, {"a", 100, 10, true, pa}), "wf: a misses");
    Check(!c.Access(1, {"b", 100, 10, false, pb}), "wf: b misses");
    Check(!c.Access(2, {"c", 100, 10, false, pc}), "wf: c admitted");
    Check(!c.StoredPayload("b").has_value(),
          "wf: completed entry evicted before pending one");
    Check(c.StoredPayload("a").has_value(), "wf: pending entry retained");
    Check(c.Access(3, {"a", 100, 10, false, pa}), "wf: pending entry hits");
    Check(c.Stats().byte_mismatches == 0, "wf: byte-identical");
  }
  if (failures) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "ALL CHECKS PASSED\n";
  return 0;
}
