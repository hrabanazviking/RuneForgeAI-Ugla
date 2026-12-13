#ifndef GUFO_CACHE_EXACT_RESPONSE_REUSE_HPP_
#define GUFO_CACHE_EXACT_RESPONSE_REUSE_HPP_

// Divya R9 -- exact response reuse for deterministic repeated calls
// [single-node, narrow]. Standalone layer in src/cache/, the home of
// the R1-R6 cache layers (all in gufo_cache). Nothing in the
// production serve path calls this yet; the slice's job is the
// admissibility discipline, the exact key, and the gate evidence.
//
// Attribution (Divya study 08-ugla-applicability.md S4, R9 line):
// > The exact-only response-reuse design in this slice, and its refusal of similarity-threshold reuse, follow the correctness analysis in Divya Chukkapalli's (@divya0795) *Semantic Caching for LLMs* companion (semantic-caching-llm-companion), whose evidence matrix records which response-caching designs carry a correctness guarantee and which do not.
//
// Original inventor system, credited alongside (the Divya credit
// does not replace inventor credit): GPTCache (Bang et al., 2023)
// is the similarity-threshold semantic response cache this slice
// deliberately does NOT follow -- its embedding-indexed threshold
// mechanism is exactly the design the companion's evidence matrix
// records as carrying no correctness guarantee. vCache (partial
// exception in the matrix: per-prompt learned thresholds over
// verified entries) is likewise a threshold design and is not
// followed. This slice keeps only the exact-match subset.
//
// Mechanism (study S2.10, S3 R9, S5): response-level reuse ONLY
// where prompt bytes, model rung, and sampling parameters are
// identical AND the call class is provably deterministic. There is
// NO similarity threshold, no embedding, no approximate match of
// any kind: a lookup is a hit only on full canonical-key equality
// (the digest is an index; the stored canonical key is compared
// byte for byte, so even a digest collision cannot produce a hit).
//
// Admitted call classes (the determinism proof obligation, per
// class -- a class is admitted only if, given identical prompt
// bytes, rung, and parameters, the engine's output is a function
// of the key alone):
//  - kGreedy: temperature == 0.0 exactly. Argmax decoding has no
//    sampling randomness; the next token is determined by the
//    model state, which the key fixes (prompt + rung).
//  - kSeedPinned: temperature > 0 with an explicit seed present.
//    The sampling stream is then a deterministic function of the
//    seed and the parameters, all of which are in the key.
// REFUSED (never stored, never served -- counted as refusals):
//  - temperature > 0 with no seed (unpinned sampling randomness);
//  - NaN or infinite temperature / top_p; top_p outside (0, 1];
//  - empty prompt or empty rung (no identified call to reuse);
//  - a second, different response offered for an existing key:
//    under the determinism premise that cannot happen, so the
//    store refuses it and counts a determinism conflict instead
//    of silently overwriting (the first response stands).
// Any difference in prompt bytes, rung, temperature bit pattern,
// top_p bit pattern, top_k, seed presence/value, or max_tokens
// is a different key and therefore a miss -- by construction, not
// by a threshold.
//
// Sourced constants: the campaign record's landed-cache
// measurement (DIVYA-R1_RECORD.md, from the campaign record):
// a landed-cache hit costs 5.92 ms against a miss cost of
// 3,005.66 ms at 8,088 tokens. Those are the prefix-cache's own
// measured constants, cited here as the cost scale a response hit
// must beat-or-match in spirit; this slice claims no new latency
// measurement (its gate is the CPU correctness gate below).

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace gufo::cache {

struct SamplingParameters {
  double temperature = 0.0;  // 0.0 == greedy
  double top_p = 1.0;
  std::int64_t top_k = 0;    // 0 == disabled
  bool has_seed = false;
  std::uint64_t seed = 0;
  std::int64_t max_tokens = 0;  // 0 == rung default; part of the key
};

enum class CallClass { kRefused, kGreedy, kSeedPinned };

// Classifies a call. kGreedy iff temperature == 0.0 exactly (and
// the remaining parameters are well-formed); kSeedPinned iff
// temperature > 0, finite, top_p in (0,1], and a seed is present;
// kRefused otherwise. Prompt/rung emptiness is checked by the
// store/lookup, not here.
[[nodiscard]] CallClass ClassifyCall(const SamplingParameters& params);

struct ResponseKey {
  std::string prompt;  // exact prompt bytes
  std::string rung;    // model rung identifier
  SamplingParameters params;
};

// Canonical serialisation of a key: length-prefixed prompt and
// rung, then the sampling parameters with doubles carried as
// their exact IEEE-754 bit patterns. Two keys serialise equally
// iff every keyed field is identical (note: +0.0 and -0.0 differ
// as bit patterns and therefore as keys -- the conservative
// direction). Exposed for the gate and for callers that need to
// log or persist keys.
[[nodiscard]] std::string CanonicalResponseKey(const ResponseKey& key);

// FNV-1a 64 digest of the canonical key. An index only: lookups
// always verify the full canonical key before serving.
[[nodiscard]] std::uint64_t ResponseKeyDigest(const ResponseKey& key);

struct ExactResponseReuseStats {
  std::size_t hits = 0;
  std::size_t misses = 0;             // admissible lookups, no entry
  std::size_t stores = 0;             // admissible first stores
  std::size_t refused_stores = 0;     // inadmissible class / empty id
  std::size_t refused_lookups = 0;    // inadmissible class / empty id
  std::size_t determinism_conflicts = 0;  // differing bytes, same key
  std::size_t evictions = 0;
};

// Bounded exact-response store with LRU eviction. Deterministic:
// same operation sequence, same contents and stats.
class ExactResponseReuse {
 public:
  explicit ExactResponseReuse(std::size_t capacity) : capacity_(capacity) {}

  // Stores response bytes under the key. Returns false (and counts
  // the refusal) if the call class is refused, the prompt/rung is
  // empty, capacity is zero, or different bytes already exist for
  // the key (determinism conflict; the original entry stands).
  // Re-storing identical bytes is an idempotent success.
  bool Store(const ResponseKey& key, std::vector<std::uint8_t> response);

  // Returns the stored bytes iff the call is admissible AND an
  // entry with a byte-identical canonical key exists. The returned
  // bytes are the stored bytes unmodified (byte-identical replay).
  [[nodiscard]] std::optional<std::vector<std::uint8_t>> Lookup(
      const ResponseKey& key);

  [[nodiscard]] const ExactResponseReuseStats& stats() const { return stats_; }
  [[nodiscard]] std::size_t size() const { return entries_.size(); }

 private:
  struct Entry {
    std::string canonical;
    std::vector<std::uint8_t> response;
    std::uint64_t last_used = 0;
  };
  std::size_t capacity_;
  std::vector<Entry> entries_;
  std::uint64_t tick_ = 0;
  ExactResponseReuseStats stats_;
};

}  // namespace gufo::cache

#endif  // GUFO_CACHE_EXACT_RESPONSE_REUSE_HPP_
