// Divya R9 gate -- exact response reuse for deterministic repeated
// calls [single-node, narrow]. Deterministic CPU gate in the
// R1-R8 pattern. Pre-registered criteria, stated before the run:
//  C1 ADMISSION: greedy (temperature == 0) and seed-pinned
//     (temperature > 0 with a seed) classes classify as admitted;
//     unpinned sampling, NaN parameters, and top_p outside (0,1]
//     classify kRefused; refused stores/lookups never serve bytes.
//  C2 EXACT HIT + BYTE-IDENTICAL REPLAY: an identical repeated
//     call (prompt bytes, rung, all sampling parameters) hits on
//     every repetition, and every replayed byte sequence equals
//     the stored bytes exactly.
//  C3 ZERO FALSE HITS: every labelled near-duplicate in the
//     fixture (one-token prompt change, trailing-space prompt,
//     case change, temperature change, top_p change, top_k
//     change, seed change, rung change, max_tokens change) MISSES.
//     Headline number: false_hits == 0.
//  C4 DETERMINISM CONFLICT: different bytes offered for an
//     existing key are refused, counted, and the original entry
//     still replays byte-identically afterwards.
//  C5 SEED-PINNED CLASS: a seed-pinned call stores and hits;
//     the same call without the seed is refused (no store, no hit).
//  C6 BOUNDS: the store never exceeds its capacity; LRU eviction
//     removes the least-recently-used entry (an evicted key
//     misses, a retained key still hits byte-identically).
// There is NO similarity threshold anywhere in this gate: every
// near-duplicate is a full miss by key construction.
//
// Attribution (Divya study 08-ugla-applicability.md S4, R9 line):
// > The exact-only response-reuse design in this slice, and its refusal of similarity-threshold reuse, follow the correctness analysis in Divya Chukkapalli's (@divya0795) *Semantic Caching for LLMs* companion (semantic-caching-llm-companion), whose evidence matrix records which response-caching designs carry a correctness guarantee and which do not.
// Inventor credit: GPTCache (Bang et al., 2023) is the
// similarity-threshold design this slice deliberately does NOT
// follow.

#include "src/cache/exact_response_reuse.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int g_failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) { std::printf("FAIL: %s\n", what); ++g_failures; }
}
using gufo::cache::CallClass;
using gufo::cache::ClassifyCall;
using gufo::cache::ExactResponseReuse;
using gufo::cache::ResponseKey;
using gufo::cache::SamplingParameters;
std::vector<std::uint8_t> Bytes(const std::string& s) {
  return std::vector<std::uint8_t>(s.begin(), s.end());
}
SamplingParameters Greedy() { SamplingParameters p; p.temperature = 0.0; p.top_p = 1.0; p.top_k = 0; p.max_tokens = 64; return p; }
}  // namespace

int main() {
  // C1: classification.
  Check(ClassifyCall(Greedy()) == CallClass::kGreedy, "C1 greedy admitted");
  { SamplingParameters p = Greedy(); p.temperature = 0.7; p.has_seed = true; p.seed = 42;
    Check(ClassifyCall(p) == CallClass::kSeedPinned, "C1 seed-pinned admitted");
    p.has_seed = false;
    Check(ClassifyCall(p) == CallClass::kRefused, "C1 unpinned sampling refused");
    p.temperature = std::nan(""); p.has_seed = true;
    Check(ClassifyCall(p) == CallClass::kRefused, "C1 NaN refused");
    p = Greedy(); p.top_p = 0.0;
    Check(ClassifyCall(p) == CallClass::kRefused, "C1 top_p=0 refused"); }

  ExactResponseReuse store(8);
  const ResponseKey base{"What is the capital of France?", "qwen3-f16", Greedy()};
  const auto resp = Bytes("Paris.");
  Check(store.Store(base, resp), "store base");
  Check(!store.Store(ResponseKey{"", "qwen3-f16", Greedy()}, resp), "empty prompt refused");

  // C2: exact hits, byte-identical replay, repeated.
  int hits = 0;
  for (int i = 0; i < 5; ++i) {
    auto got = store.Lookup(base);
    Check(got.has_value() && *got == resp, "C2 byte-identical replay");
    if (got) ++hits;
  }

  // C3: labelled near-duplicates -- ALL must miss.
  std::vector<ResponseKey> near;
  { ResponseKey k = base; k.prompt = "What is the capital of Francia?"; near.push_back(k); }        // one token
  { ResponseKey k = base; k.prompt = "What is the capital of France? "; near.push_back(k); }        // trailing space
  { ResponseKey k = base; k.prompt = "what is the capital of France?"; near.push_back(k); }        // case
  { ResponseKey k = base; k.params.temperature = 0.0; k.params.top_p = 0.9; near.push_back(k); }    // top_p (greedy-admissible, different key)
  { ResponseKey k = base; k.params.top_k = 40; near.push_back(k); }                                  // top_k
  { ResponseKey k = base; k.rung = "llama-f16"; near.push_back(k); }                                 // rung
  { ResponseKey k = base; k.params.max_tokens = 128; near.push_back(k); }                            // max_tokens
  { ResponseKey k = base; k.params.temperature = 0.7; k.params.has_seed = true; k.params.seed = 43; near.push_back(k); }  // seed-pinned, no entry
  int false_hits = 0;
  for (const auto& k : near) if (store.Lookup(k).has_value()) ++false_hits;
  // A parameter-differing unpinned variant is refused, not served:
  { ResponseKey k = base; k.params.temperature = 0.1;
    Check(!store.Lookup(k).has_value(), "C3 unpinned temperature variant not served"); }
  Check(false_hits == 0, "C3 zero false hits");

  // C4: determinism conflict.
  Check(!store.Store(base, Bytes("Lyon.")), "C4 conflicting bytes refused");
  Check(store.stats().determinism_conflicts == 1, "C4 conflict counted");
  { auto got = store.Lookup(base); Check(got && *got == resp, "C4 original still replays"); if (got) ++hits; }
  Check(store.Store(base, resp), "C4 identical re-store idempotent");

  // C5: seed-pinned class.
  ExactResponseReuse s2(4);
  ResponseKey pinned{"Name a prime.", "qwen3-f16", Greedy()};
  pinned.params.temperature = 0.7; pinned.params.has_seed = true; pinned.params.seed = 42;
  Check(s2.Store(pinned, Bytes("7")), "C5 seed-pinned store");
  { auto got = s2.Lookup(pinned); Check(got && *got == Bytes("7"), "C5 seed-pinned hit byte-identical"); }
  { ResponseKey unpinned = pinned; unpinned.params.has_seed = false;
    Check(!s2.Store(unpinned, Bytes("7")), "C5 unpinned store refused");
    Check(!s2.Lookup(unpinned).has_value(), "C5 unpinned lookup refused");
    ResponseKey other_seed = pinned; other_seed.params.seed = 43;
    Check(!s2.Lookup(other_seed).has_value(), "C5 different seed misses"); }

  // C6: capacity + LRU eviction.
  ExactResponseReuse s3(2);
  ResponseKey a{"A", "r", Greedy()}, b{"B", "r", Greedy()}, c{"C", "r", Greedy()};
  Check(s3.Store(a, Bytes("a")) && s3.Store(b, Bytes("b")), "C6 stores");
  Check(s3.Lookup(a).has_value(), "C6 touch a");
  Check(s3.Store(c, Bytes("c")), "C6 store c evicts LRU (b)");
  Check(s3.size() == 2 && s3.stats().evictions == 1, "C6 bounded + one eviction");
  Check(!s3.Lookup(b).has_value(), "C6 evicted key misses");
  { auto got = s3.Lookup(a); Check(got && *got == Bytes("a"), "C6 retained key hits"); }

  std::printf("hits=%d near_duplicates=%zu false_hits=%d conflicts=%zu refused_stores=%zu refused_lookups=%zu\n",
              hits, near.size(), false_hits, store.stats().determinism_conflicts,
              store.stats().refused_stores, store.stats().refused_lookups);
  if (g_failures == 0) std::printf("ALL CHECKS PASSED\n");
  return g_failures == 0 ? 0 : 1;
}
