# Divya R7 — Block-paged KV allocation as shared infrastructure [single-node]

> Block-paged KV allocation in this slice follows the paged memory-management designs catalogued in the Memory pillar of Divya Chukkapalli's (@divya0795) *Distributed LLM Serving* taxonomy (distributed-llm-serving-companion) and her *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion).

Original inventors: PagedAttention / vLLM (Kwon et al., 2023) introduced block-paged KV allocation with block-level sharing; vAttention (Prabhu et al., 2024) is the counter-design recovering virtual contiguity without kernel rewrites. The Divya credit does not replace inventor credit and never claims Divya wrote or endorsed Ugla code.

## Shape

R2's `RadixPrefixStore` owns its own tree nodes and payload copies; R3's `UmaKvPlacement` is a session placement/admission policy. Neither exposes a general block allocator, so R7 is a standalone allocator layer beside them in `gufo_cache` (`src/cache/paged_kv_allocator.*`), using the same 16-token block granularity as R2 so R1 eviction, R2 sharing and R3 placement can compose on it in a later wiring slice. No production path is modified.

It provides: fixed-block allocation with per-sequence block tables, append growth, refcounted block sharing (fork of a shared prefix), copy-on-write on write to a shared block, and fragmentation/utilisation statistics.

## Gate

`cache_paged_kv_allocator_test` (CPU, deterministic): mixed-length allocation, alloc/free churn against a contiguous-arena control in the test (paged admits where the fragmented contiguous arena refuses), byte-identical gathered reads versus the contiguous control including after fork + copy-on-write divergence, and a decode-cost model with sourced constants (147,456 B/token Zen shape, MEMORY_BASELINE.md F16-009; 83.97 GB/s UMA ceiling, F16-115): paging adds one 8-byte table entry per 16-token block, an overhead fraction of 8/(16*147456) ≈ 0.00034 of decode read volume — modelled, not a GPU measurement.
