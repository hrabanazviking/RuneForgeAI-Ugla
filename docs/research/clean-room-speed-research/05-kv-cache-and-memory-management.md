# 05 — KV Cache and Memory Management Across the Three Engines

If attention kernels are where tokens are spent, the KV cache is where they
are *kept* — and the three engines' KV designs are the clearest expression of
their product shapes. vLLM serves many strangers' requests on shared iron and
needs sharing, fairness, and preemption. Strata serves one user's returning
conversations on a small machine and needs persistence, tiering, and total
state capture. NInfer serves a bounded resident set on known hardware and
needs startup-planned certainty. Each KV design is correct; the volume's job
is to show exactly where they differ, mechanism by mechanism, so an adopter
can choose per mechanism rather than per engine.

## 1. Paging: the common foundation

All three engines page their KV. None allocates a contiguous per-request
KV region.

- **vLLM** invented the form the others echo: fixed-size blocks in one pool
  (`block_pool.py :: BlockPool`), per-request block tables, reference counts,
  and a free queue; allocation is index bookkeeping over preallocated
  tensors, so the hot loop performs zero GPU allocations.
- **NInfer** pages at 64 tokens (`kPagedKVPageSize = 64`) with planes inside
  pool records (K, V, and scale planes sharing one I64 byte-offset table per
  layer), addressed per lane by `kv_table_rows`. The page is a record in the
  context pool (Volume 11), so KV shares an allocator with recurrent state.
- **Strata** pages by cells (one token × one layer) in per-layer pools with a
  `page_table` + `step` index in every KV kernel signature; kernels never
  assume a sequence's cells are contiguous.

Block/page size is a three-way trade: larger pages mean less metadata and
better tile locality but more internal fragmentation (the last partial page
per request per layer) and coarser sharing granularity for prefix caching.
vLLM exposes it as configuration and even separates the *hash* block size
from the allocation block size; NInfer fixes 64 and recovers sub-page
granularity for compressed planes through `tokens_per_row` (a plane whose
rows each cover several tokens shares the page machinery at a coarser
ratio); Strata's cell granularity is the finest of the three, paid for with
more table entries — a sensible price when the same tables must also support
host streaming at block granules.

## 2. Prefix caching: three notions of "the same prefix"

Prefix caching is the highest-value KV feature after paging itself: a hit
converts prefill compute and KV writes into a table lookup. The engines
differ in what identity a hit requires and what a hit restores.

- **vLLM — chained block hashes.** Each full block's hash chains the previous
  block's hash with this block's token ids (plus LoRA/multimodal keys where
  relevant; `get_request_block_hasher` in `kv_cache_utils.py`). A hit shares
  physical blocks by refcount — no bytes are copied — and advances
  `num_computed_tokens` past the cached prefix. Eviction is LRU over
  unreferenced blocks; evicting a block removes its hash mapping so stale
  content cannot be resurrected. Hit length is aligned to legal boundaries
  (`resolve_cache_hit_alignment_tokens`) for partial blocks and per-kind
  constraints. Hashing begins in the frontend so the lookup is ready when the
  scheduler runs.
- **NInfer — exact semantic identity, state included.** `PrefixIndex` maps a
  `PrefixId` (computed at prepare time from the actual token/multimodal
  prefix identity) to retained entries; matching is exact, and a hit restores
  *everything* needed to continue: KV pages, the GDN/KDA state image at the
  frontier, QSA tail state, positions. Statistics distinguish shared prefixes
  from continuation prefixes, and a recovery-cost graph
  (`recovery_cost.h`, with `recovery_precedes` ordering) prices keeping,
  restoring, and replaying each retained prefix. Placement is scored
  (`placement_policy.h`: prefer local prefixes, then lighter loads) — a
  distributed refinement vLLM's single-node pool does not need and Strata's
  conversation cache handles by ownership instead.
- **Strata — conversations, not prefixes.** The unit of reuse is the parked
  conversation: a `ConversationCheckpoint` snapshots KV as byte prefixes of
  the cell-major pools plus GDN state, PLE history, QSA indexer tails, and
  block positions; a hit requires exact token-prefix equality plus image
  identity plus steering mode. Segment pools share unchanged message-boundary
  segments across reply branches; a `pin=N` shared-prefix pin makes a
  checkpoint unevictable for fan-out queries; cold conversations spill to
  disk (`conversation_spill.hpp`). Periodic checkpoints *inside* long prompts
  (`prompt_checkpoint_grid.hpp`) make even prefill resumable.

The spectrum is: block-hash sharing (cheapest to hit, restores KV only) →
exact-prefix retention with state (restores hybrid continuation) →
conversation objects (restores a user's whole session, branchable and
spillable). They compose: nothing stops an engine from doing block-level
sharing for serving *and* conversation checkpointing for persistence, and
Ugla's own cache layer (Volume 12) already has pieces of all three.

## 3. Quantised KV

KV quantisation is attention bandwidth reduction by storage format, and it is
covered as a format system in Volume 06; the cache-management facts are
these. NInfer stores BF16, INT8-G64, FP8-G128/UE8M0, NVFP4-G16, or K8V4,
chosen per deployment, with scale planes inside the same page records and
the rotation folded into stored keys (`R*K`, logits on `R*q`, `R^T` after the
value reduction) so in-kernel dequant is nearly free. Strata stores INT8 by
default (1,056 B/cell), rotated Q4_0 at 576 B/cell (~45% smaller, Hadamard
rotation making 4 bits usable, project-measured ~4% faster at 128K with a
published perplexity cost), K8V4 between them (23% under INT8), and FP8 where
native. vLLM stores FP8 KV with per-layer scales (`kv_cache.py` in the
quantization tree), halving KV bytes and doubling effective capacity, and its
long tail reaches TurboQuant for aggressive KV compression. In every case
the format is a *cache* property decided at startup/deployment, the codec is
applied once at append, and attention dequantises in-kernel — the three
invariants of Volume 04 §4 restated as storage policy. Capacity arithmetic
is the point: at fixed pool bytes, FP8 KV doubles token capacity over BF16;
rotated Q4 nearly quadruples it. On memory-bound machines KV format *is*
context length.

## 4. Alternative layouts for bounded horizons: cyclic caches and window managers

Not every layer needs a paged, growable cache. NInfer's cyclic KV
(`cyclic_kv_cache.h`) stores sliding-window layers in a dense ring —
position `p % capacity`, one `[D, capacity, H]` field per layer inside a
`StateImage` — with no page table, no append scatter, and no eviction
bookkeeping. vLLM reaches the same economy from the manager side: its
sliding-window single-type manager drops blocks that fall out of the window,
capping memory as well as compute. The design rule: pay for paging only
where the horizon is genuinely unbounded; where the architecture guarantees
a window, addressing should be arithmetic. Ugla already has sliding-window
model support (the Gemma4 family), which makes this one of the cheapest
adoptions in Volume 12.

## 5. Hybrid and recurrent state: the second cache

Hybrid models carry a second kind of continuation state — GDN/KDA recurrent
state, Mamba state, convolutional state, indexer tails — and the engines'
handling of it decides whether their prefix caching is real for hybrid
models or only for pure transformers.

- **NInfer** unifies: recurrent state lives in the same context pool, in the
  same state-image layout used for checkpoint/restore, addressed by record
  offsets. Prefix retention, pause/resume, and pool maintenance all cover it
  with no extra machinery, and GDN replay records give it a *third* state
  representation — transition records that can rebuild a frontier state by
  folding, cheaper than either copying or recomputing (Volume 01 §6.2).
- **Strata** checkpoints it: GDN state, PLE history, and QSA tails are part
  of `ConversationCheckpoint`, so conversation reuse is exact for hybrid
  models; the cost is checkpoint bytes, the gain is that resume never
  recomputes a stateful layer.
- **vLLM** types it: `MambaManager` and friends treat state as a fixed-size
  block-kind inside the KV group system, allocated and freed atomically with
  the attention groups by the coordinator, with hit-length alignment
  rounding reusable prefixes to state-legal boundaries.

Three mechanisms, one requirement: **recurrent state must be addressable,
movable bytes with the same lifetime discipline as KV**, or every cache
feature above it (prefix hits, preemption, checkpointing) silently degrades
to "works for dense models only".

## 6. Host tiers, streaming, and offload

When KV outgrows device memory, the engines demote rather than drop:

- **Strata's KV streaming** is the most developed: the full KV lives in a
  pinned host copy (`KvHostPools`); only blocks attention is about to read
  are VRAM-resident (`--kv-resident N`, default 32768); appends write through
  to the host copy and to VRAM only if resident. Cost ~13.7 KB of pinned RAM
  per context token; benefit, VRAM freed for thousands more experts. DMA
  batching (`dma_batch.hpp`, `docs/BATCHED_DMA.md`) and prefetch
  (`docs/KV_PREFETCH.md`) hide the promotion latency; setup enables streaming
  from 64K context when RAM allows.
- **NInfer's host tier** is a retention tier for its context cache: retained
  prefixes can spill to pinned host memory on RTX 5090 (on Spark, unified
  memory makes device the only tier), and paused requests checkpoint to
  pinned host. The tier serves *reuse and preemption*, not live attention —
  attention itself always reads device-resident pages.
- **vLLM's offload** is a cache tier for *prefix blocks*: `vllm/v1/kv_offload/`
  (tiered CPU/filesystem design, async lookup so scheduling never stalls on
  an offload check) and `vllm/v1/simple_kv_offload/` (pinned host buffers for
  fast promotion, disk backend behind). Evicted-from-GPU blocks demote to
  CPU RAM or disk instead of being dropped, extending effective prefix-cache
  capacity by an order of magnitude at PCIe/NVMe latency instead of
  recompute cost. Its KV *transfer* machinery (connectors, NIXL, Mooncake) is
  the multi-engine version of the same idea (Volume 10).

The distinction worth keeping: Strata streams KV that *live attention* will
read (promotion is on the critical path and must be prefetched); NInfer and
vLLM demote KV that *future requests* may reuse (promotion is on the
admission path and can be asynchronous). A unified-memory machine like Strix
Halo blurs the hardware tiers but not this logical one — the question is
still whether the read is scheduled (prefetchable) or speculative (cache).

## 7. Elastic growth and the KV/expert budget war

On any machine where KV and weights share memory, KV growth is a negotiation
with everything else. Strata makes the negotiation explicit and dynamic:
`--kv-grow` lets the KV pool take VRAM only for cells actually reached,
while the expert cache gives slots back as context grows
(`kv_grow_rules.hpp` — with checked preconditions), implemented on HIP over
VMM (reserve address space, commit pages on growth; the `pool_grow` ordering
race and its fix are documented at HEAD-adjacent commit `5173db096`). Its
`--vram-elastic` mode generalises the idea to coexistence with *other
programs*: the expert cache shrinks in 512 MiB segments on request and
regrows when released. vLLM makes the negotiation static and startup-time:
profile peak workspace, set `gpu_memory_utilization`, hold a watermark
reserve, and give the block pool everything else — the split never changes
while serving, which is what makes its "zero allocation in the hot loop"
guarantee easy to keep. NInfer makes it arithmetic: weights, then execution
resources, then the context pool takes the remainder under a headroom rule,
and admission consults the pool assessment before committing a request.

For an APU where "VRAM" is system RAM with a carve-out, Strata's two
mechanisms — MemAvailable-based accounting (`device_free_bytes()` uses
MemAvailable − 6 GiB on unified systems because `cudaMemGetInfo` ignores the
page cache) and rule-checked elastic growth — are the directly transferable
parts; vLLM's watermark and NInfer's assessment-before-admission are the
transferable policies. Volume 12 combines them into a concrete Ugla proposal.

## 8. Preemption and pressure: reclaim, pause, restore, replay, recompute

When memory runs out mid-generation, each engine has a designed order of
sacrifice:

- **NInfer:** stop admitting → reclaim unowned cached prefixes (ranked by the
  reclaim policy) → run pool maintenance (relocation/compaction) if the
  assessment says `NeedsMaintenance` → pause active requests, cheapest to
  restore first by the recovery-cost model → resume by restore (copy state
  back) or replay (fold/re-prefill), whichever the cost model prices lower.
  No request is dropped; generated tokens are never lost.
- **vLLM:** preempt the lowest-priority running request wholesale, free its
  blocks, return it to the waiting queue for *recompute*. All-or-nothing
  allocation keeps this deadlock-free. Prefix caching softens recompute: the
  preempted request's own blocks may still be cached when it is rescheduled.
- **Strata:** the question mostly does not arise — one conversation, elastic
  KV growth into expert slots, and conversation parking are its pressure
  valves; prefill yields to decode rather than requests being preempted.

The generalisable insight is NInfer's: **restore and replay are both real
options with computable costs, and the choice between them is a cost-model
lookup, not a policy coin flip** — with GDN transition folding making replay
far cheaper for hybrid layers than naive re-prefill. The second insight is
vLLM's: whatever the policy, allocation must be all-or-nothing per decision,
or the system can livelock under pressure.

## 9. Multimodal and auxiliary caches

Two auxiliary caches deserve mention because they share the same machinery.
vLLM's encoder cache (`EncoderCacheManager`) budgets multimodal encoder
outputs beside KV under the scheduler, so a repeated image is encoded once
and the two caches cannot overcommit the device together. Strata's PLE/engram
tables are the inverse pattern — a cache that is *never* resident, read from
the page cache a few rows at a time (Volume 10). Both are reminders that "KV
cache" is one instance of a general problem: sized, budgeted, evictable
storage for reusable intermediate state, with the scheduler/accountant aware
of every instance.

## 10. Summary of the design space

| Axis | NInfer | Strata | vLLM |
|---|---|---|---|
| Page unit | 64-token page, planes in pool records | 1-token cells, per-layer pools | Configurable blocks, one pool |
| Sharing identity | Exact semantic prefix id | Whole conversation + segment sharing | Chained block hash |
| State beyond KV | Pool records + replay transition records | Checkpoint bytes (GDN/PLE/QSA tails) | Typed fixed-size state blocks |
| KV formats | BF16/INT8/FP8/NVFP4/K8V4 | INT8/Q4-rot/K8V4/FP8 | FP8 (+ TurboQuant tail) |
| Host tier | Retention/checkpoint spill (pinned) | Live streaming (pinned, write-through) | Prefix-block offload (CPU/disk, async) |
| Growth | Startup-sized pool, assessment-gated admission | Elastic VMM growth into expert cache | Startup profile + watermark, static split |
| Pressure order | Reclaim → maintain → pause → restore/replay by cost | Grow/yield/park | Preempt lowest priority → recompute |

No row of that table is a ranking. Each column is a coherent optimum for its
product shape — and the mechanisms are separable, which is what Volume 12
exploits.
