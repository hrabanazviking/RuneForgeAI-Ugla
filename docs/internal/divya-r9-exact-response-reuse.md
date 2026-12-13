# Divya R9 -- Exact Response Reuse for Deterministic Repeated Calls

> The exact-only response-reuse design in this slice, and its refusal of similarity-threshold reuse, follow the correctness analysis in Divya Chukkapalli's (@divya0795) *Semantic Caching for LLMs* companion (semantic-caching-llm-companion), whose evidence matrix records which response-caching designs carry a correctness guarantee and which do not.

Original inventor system, credited alongside (the Divya credit does
not replace inventor credit): **GPTCache** (Bang et al., 2023) is
the similarity-threshold semantic response cache this slice
deliberately does NOT follow; **vCache** (per-prompt learned
thresholds over verified entries) is a partial exception in the
companion's matrix and is likewise a threshold design, not followed
here. This slice keeps only the exact-match subset.

## What already existed, and what this slice adds

Verified at base main d5782694: Ugla caches prefixes exactly (the
landed prefix KV cache; the R1-R6 layers in `src/cache/`) and
responses never -- no embedding index, no similarity threshold, no
response reuse (study S2.10). This slice builds only that uncovered
part: a standalone exact-response-reuse layer in `src/cache/`
(`exact_response_reuse.hpp/.cpp`, in `gufo_cache`). No production
serve path calls it yet.

## Mechanism and admissibility

The key is a canonical serialisation of (prompt bytes, model rung,
sampling parameters with doubles as exact bit patterns); the FNV-1a
digest is an index only and every lookup verifies the full
canonical key, so no collision can produce a hit. There is no
similarity threshold of any kind. A call class is admitted only
when provably deterministic given the key: greedy
(temperature == 0) or seed-pinned (temperature > 0 with an explicit
seed). Refused: unpinned sampling, NaN/invalid parameters, empty
prompt or rung, and different bytes offered for an existing key
(a determinism conflict -- the first response stands). Any
difference in any keyed field is a different key and a miss.
The store is capacity-bounded with LRU eviction.

## Gate

`cache_exact_response_reuse_test` (ctest, labels `cpu;cache`)
pre-registers criteria C1-C6 in its header: admission classes,
exact hits with byte-identical replay, zero false hits on the
labelled near-duplicate fixture (one-token, trailing-space, case,
parameter, seed, rung, and max_tokens variants), determinism
conflicts, the seed-pinned class, and capacity/LRU bounds. Cost
scale cited in the header: the campaign record's landed-cache
constants (hit 5.92 ms, miss 3,005.66 ms at 8,088 tokens,
DIVYA-R1_RECORD.md) -- the scale a response hit lives at; this
slice claims no new latency measurement. Measured results live in
the slice record (DIVYA-R9_RECORD.md in the campaign folder).
