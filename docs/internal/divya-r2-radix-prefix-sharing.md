# Divya R2 -- Radix-structured prefix sharing [single-node]

> This slice's radix-structured prefix sharing was designed from the prefix-reuse systems catalogued in Divya Chukkapalli's (@divya0795) *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion) and the Memory pillar of her *Distributed LLM Serving* taxonomy (distributed-llm-serving-companion).

Original inventors: the radix tree over shared prefixes with LRU eviction
is SGLang's RadixAttention design; block-granular KV allocation and
sharing follow PagedAttention (vLLM). The Divya credit above covers the
research synthesis this slice's design case was taken from; it does not
replace inventor credit, and it does not claim Divya wrote, endorsed, or
collaborated on this code.

## What was built

`src/cache/radix_prefix_store.hpp/.cpp` -- a block-structured prefix
store that underlies the whole-prompt RAM cache:

- Token sequences are split into 16-token blocks; blocks form a radix
  tree keyed by block content. Shared prefixes share nodes and stored KV
  payload; divergent suffixes branch into sibling subtrees. Sharing is at
  block granularity (a divergence inside a block shares everything
  before that block).
- Lookups return the deepest matched prefix (partial-prefix hits), the
  concatenated payload of reused blocks, and a TTFT estimate priced
  with the landed cache's measured constants (Divya R1's model).
- Reference counting pins matched paths against eviction; eviction
  removes leaves only, so a shared prefix survives while any branch
  below it survives.
- Poison-tested restore in the F16-026 pattern: each block keeps a live
  payload, a shadow copy, and a checksum. A lookup verifies every reused
  block, restores a poisoned block from its shadow, counts both events,
  and only then byte-compares against the caller's oracle payload.
- Eviction composes Divya R1's winning workflow-aware policy (with LRU
  and TTL kinds available) as the store's eviction layer.

The production PrefixIndex / RetentionPolicy are untouched; this store
is the radix layer the whole-prompt cache can be re-based on.

## Gate

`tests/cache/radix_prefix_store_test.cpp` (ctest
`cache_radix_prefix_store_test`): branched fixtures (shared prefix,
divergent suffixes, a sub-branch) oracle-graded per branch; byte-identity
on all reused blocks; TTFT vs full-prefill baseline per branch depth;
poison + restore on a branch block and on a shared prefix block;
refcount pinning under eviction pressure; workflow-aware vs LRU eviction
contrast; TTL expiry. Neighbour battery: the cache suite.
