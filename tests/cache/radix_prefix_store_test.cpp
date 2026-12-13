// Divya R2 gate: radix-structured prefix sharing over branched fixtures.
//
// This slice's radix-structured prefix sharing was designed from the
// prefix-reuse systems catalogued in Divya Chukkapalli's (@divya0795)
// *Distributed Shared KV-Cache for LLM Workflows* companion
// (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion) and the Memory
// pillar of her *Distributed LLM Serving* taxonomy
// (distributed-llm-serving-companion). The radix tree with LRU eviction is
// SGLang's RadixAttention design; block-granular sharing follows
// PagedAttention (vLLM) -- original inventors, both catalogued there.
//
// Gate: per-branch oracle grading of matched depth on branched fixtures
// (shared prefix, divergent suffixes, a sub-branch), byte-identity on
// every reused block, poison-and-restore in the F16-026 pattern,
// reference-count pinning under eviction pressure, and R1's
// workflow-aware eviction composing as the store's eviction layer
// (contrasted against plain LRU). TTFT uses the landed cache's measured
// constants (see src/cache/eviction_policy.hpp).
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/cache/radix_prefix_store.hpp"
using namespace gufo::cache;
namespace {
int failures{};
void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}
std::vector<Token> Seq(Token base, std::size_t n) {
  std::vector<Token> out;
  for (std::size_t i = 0; i < n; ++i)
    out.push_back(base + static_cast<Token>(i));
  return out;
}
std::vector<Token> Cat(std::vector<Token> a, const std::vector<Token>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}
// Deterministic 256-byte payload for one block of tokens: the bytes a
// correct computation of that block's KV must produce.
std::vector<std::uint8_t> BlockPayload(const std::vector<Token>& block) {
  std::uint64_t state = 1469598103934665603ull;
  for (Token t : block) {
    state ^= t + 0x9e3779b97f4a7c15ull;
    state *= 1099511628211ull;
  }
  std::vector<std::uint8_t> out(kRadixBlockPayloadBytes);
  for (auto& b : out) {
    state += 0x9e3779b97f4a7c15ull;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    b = static_cast<std::uint8_t>(z ^ (z >> 31));
  }
  return out;
}
std::vector<std::uint8_t> SeqPayload(const std::vector<Token>& tokens) {
  std::vector<std::uint8_t> out;
  for (std::size_t done = 0; done < tokens.size();) {
    const std::size_t take =
        std::min(kRadixBlockTokens, tokens.size() - done);
    const std::vector<Token> block(tokens.begin() + done,
                                   tokens.begin() + done + take);
    const auto payload = BlockPayload(block);
    out.insert(out.end(), payload.begin(), payload.end());
    done += take;
  }
  return out;
}
bool Near(double a, double b) { return std::fabs(a - b) < 1e-9; }
constexpr std::size_t kBlockBytes = kRadixBlockPayloadBytes + 16 * 4;

void BranchedFixture() {
  RadixPrefixStore store(1 << 20, EvictionPolicyKind::kWorkflowAware, 0.0);
  const auto prefix = Seq(1000, 64);          // 4 shared blocks
  const auto branch_a = Cat(prefix, Seq(2000, 32));   // +2 blocks
  const auto branch_b = Cat(prefix, Seq(3000, 48));   // +3 blocks
  const auto branch_c = Cat(prefix, Seq(4000, 16));   // +1 block
  const auto branch_a2 = Cat(Cat(prefix, Seq(2000, 16)), Seq(5000, 16));
  double t = 0.0;
  auto ins_a = store.Insert(++t, branch_a, SeqPayload(branch_a), true);
  auto ins_b = store.Insert(++t, branch_b, SeqPayload(branch_b), false);
  auto ins_c = store.Insert(++t, branch_c, SeqPayload(branch_c), true);
  auto ins_a2 = store.Insert(++t, branch_a2, SeqPayload(branch_a2), false);
  Check(ins_a.admitted && ins_a.new_blocks == 6, "A inserts 6 blocks");
  Check(ins_b.admitted && ins_b.new_blocks == 3 && ins_b.reused_blocks == 4,
        "B reuses the 4 shared blocks, adds 3");
  Check(ins_c.admitted && ins_c.new_blocks == 1, "C adds 1 block");
  Check(ins_a2.admitted && ins_a2.new_blocks == 1 && ins_a2.reused_blocks == 5,
        "A2 sub-branch reuses 5 blocks, adds 1");
  Check(store.NodeCount() == 11, "tree holds 11 block nodes");
  struct Case {
    std::vector<Token> tokens;
    std::size_t matched;
    const char* name;
  };
  const std::vector<Case> cases = {
      {branch_a, 96, "exact A"},
      {branch_b, 112, "exact B"},
      {branch_c, 80, "exact C"},
      {branch_a2, 96, "exact A2"},
      {prefix, 64, "prefix alone"},
      {Cat(Cat(prefix, Seq(3000, 16)), Seq(6000, 16)), 80,
       "B first suffix block then novel"},
      {Seq(9000, 32), 0, "fully novel"},
      {Cat(Seq(1000, 32), Seq(7000, 16)), 32, "two shared blocks then diverge"},
  };
  for (const auto& c : cases) {
    const auto got = store.Lookup(++t, c.tokens, SeqPayload(c.tokens));
    Check(got.matched_tokens == c.matched,
          std::string("oracle matched depth: ") + c.name);
    Check(got.full_hit == (c.matched == c.tokens.size()),
          std::string("full-hit flag: ") + c.name);
    Check(got.payload.size() == (c.matched / 16) * kRadixBlockPayloadBytes ||
              c.matched == 64 || c.matched == 32,
          std::string("payload size: ") + c.name);
    const auto oracle = SeqPayload(c.tokens);
    const std::vector<std::uint8_t> want(oracle.begin(),
                                         oracle.begin() + got.payload.size());
    Check(got.payload == want, std::string("byte identity: ") + c.name);
    Check(got.ttft_ms <= got.baseline_ttft_ms &&
              (c.matched == 0 || got.ttft_ms < got.baseline_ttft_ms),
          std::string("TTFT beats baseline: ") + c.name);
    std::cout << "  branch " << c.name << ": matched=" << got.matched_tokens
              << "/" << c.tokens.size() << " ttft=" << got.ttft_ms
              << "ms baseline=" << got.baseline_ttft_ms << "ms\n";
  }
  // Block granularity: diverging inside a block shares nothing of it.
  auto mid = Cat(Seq(1000, 40), Seq(8000, 8));
  mid = Cat(mid, Seq(8100, 16));
  const auto mid_got = store.Lookup(++t, mid, SeqPayload(mid));
  Check(mid_got.matched_tokens == 32,
        "mid-block divergence stops at the block boundary (32)");
  const auto full_a = store.Lookup(++t, branch_a, SeqPayload(branch_a));
  Check(Near(full_a.ttft_ms, kLandedCacheHitTtftMs),
        "full hit TTFT is the landed hit cost");
  Check(store.Stats().byte_mismatches == 0, "zero byte mismatches");
  // Poison-and-restore, F16-026 pattern: deepest block of A, then a
  // shared prefix block reached through B.
  Check(store.PoisonForTest(branch_a), "poison A deepest block");
  const auto healed_a = store.Lookup(++t, branch_a, SeqPayload(branch_a));
  Check(healed_a.full_hit && healed_a.payload == SeqPayload(branch_a),
        "A byte-identical after poison + restore");
  Check(store.PoisonForTest(prefix), "poison shared prefix block");
  const auto healed_b = store.Lookup(++t, branch_b, SeqPayload(branch_b));
  Check(healed_b.full_hit && healed_b.payload == SeqPayload(branch_b),
        "B byte-identical after shared-block poison + restore");
  Check(store.Stats().poison_detected == 2 && store.Stats().poison_restored == 2,
        "both poisons detected and restored");
  Check(store.Stats().byte_mismatches == 0,
        "zero byte mismatches after restore");
}

void RefcountPinning() {
  // Capacity for exactly 6 full blocks.
  RadixPrefixStore store(6 * kBlockBytes, EvictionPolicyKind::kLru, 0.0);
  const auto s1 = Seq(100, 64);                        // 4 blocks
  const auto s2 = Cat(s1, Seq(200, 32));               // +2 = 6 blocks
  double t = 0.0;
  Check(store.Insert(++t, s1, SeqPayload(s1), false).admitted, "S1 admitted");
  Check(store.Insert(++t, s2, SeqPayload(s2), false).admitted, "S2 admitted");
  Check(store.NodeCount() == 6, "pinning fixture fills the store");
  Check(store.Acquire(s1) == 64, "acquire pins the S1 path");
  const auto s3 = Seq(500, 32);                        // 2 novel blocks
  Check(store.Insert(++t, s3, SeqPayload(s3), false).admitted,
        "S3 admitted by evicting unpinned leaves");
  const auto s1_hit = store.Lookup(++t, s1, SeqPayload(s1));
  Check(s1_hit.full_hit, "pinned S1 survives eviction pressure");
  const auto s2_hit = store.Lookup(++t, s2, SeqPayload(s2));
  Check(s2_hit.matched_tokens == 64, "S2 keeps only its pinned prefix");
  store.Release(s1);
  const auto s4 = Seq(700, 64);                        // 4 novel blocks
  Check(store.Insert(++t, s4, SeqPayload(s4), false).admitted,
        "S4 admitted after release");
  const auto s1_after = store.Lookup(++t, s1, SeqPayload(s1));
  Check(s1_after.matched_tokens == 32,
        "released S1 chain partially evicted (32 remain)");
  Check(store.Stats().byte_mismatches == 0, "pinning: zero byte mismatches");
}

void WorkflowVsLru() {
  const auto m = Seq(10000, 32);  // completed branch, 2 blocks
  const auto n = Seq(20000, 32);  // step-pending branch, 2 blocks
  const auto o = Seq(30000, 32);  // newcomer, 2 blocks
  {
    RadixPrefixStore store(4 * kBlockBytes,
                           EvictionPolicyKind::kWorkflowAware, 0.0);
    double t = 0.0;
    store.Insert(++t, m, SeqPayload(m), false);
    store.Insert(++t, n, SeqPayload(n), true);
    Check(store.Insert(++t, o, SeqPayload(o), false).admitted, "WF: O admitted");
    Check(store.Lookup(++t, n, SeqPayload(n)).full_hit,
          "WF: step-pending branch retained");
    Check(store.Lookup(++t, m, SeqPayload(m)).matched_tokens == 0,
          "WF: completed branch evicted first");
  }
  {
    RadixPrefixStore store(4 * kBlockBytes, EvictionPolicyKind::kLru, 0.0);
    double t = 0.0;
    store.Insert(++t, n, SeqPayload(n), true);
    store.Insert(++t, m, SeqPayload(m), false);
    // Refresh both branches in N-then-M order, so N's blocks are the
    // least recently used when O arrives.
    store.Lookup(++t, n, SeqPayload(n));
    store.Lookup(++t, m, SeqPayload(m));
    Check(store.Insert(++t, o, SeqPayload(o), false).admitted, "LRU: O admitted");
    Check(store.Lookup(++t, m, SeqPayload(m)).full_hit,
          "LRU: most-recent branch retained");
    Check(store.Lookup(++t, n, SeqPayload(n)).matched_tokens == 0,
          "LRU: least-recent branch evicted regardless of pending step");
  }
}

void TtlExpiry() {
  RadixPrefixStore store(1 << 20, EvictionPolicyKind::kTtl, 30.0);
  const auto q = Seq(40000, 32);
  store.Insert(0.0, q, SeqPayload(q), false);
  Check(store.Lookup(10.0, q, SeqPayload(q)).full_hit, "TTL: hit inside window");
  const auto r = Seq(50000, 16);
  store.Insert(100.0, r, SeqPayload(r), false);
  Check(store.Stats().expirations == 2, "TTL: both stale blocks expired");
  Check(store.Lookup(101.0, q, SeqPayload(q)).matched_tokens == 0,
        "TTL: expired branch no longer hits");
}
}  // namespace
int main() {
  std::cout << "branched fixture:\n";
  BranchedFixture();
  std::cout << "refcount pinning:\n";
  RefcountPinning();
  std::cout << "workflow vs LRU eviction:\n";
  WorkflowVsLru();
  std::cout << "TTL expiry:\n";
  TtlExpiry();
  if (failures) {
    std::cerr << failures << " FAILURES\n";
    return 1;
  }
  std::cout << "ALL CHECKS PASSED\n";
  return 0;
}
