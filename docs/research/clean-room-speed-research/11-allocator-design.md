# 11 — Allocator Design Across the Three Engines

Every allocator in this study exists to serve one master rule: **the hot
loop allocates nothing.** Decode steps run for months of cumulative time
across a deployment; any per-step allocation is a latency jitter source, a
fragmentation source, and eventually an out-of-memory with free memory
present. The engines differ in how they organise the *cold* allocation that
remains — startup planning, pool geometry, growth policy — and those
differences are the substance of this volume: generational record-class
pools (NInfer), block pools with refcounts (vLLM), dense arenas plus VMM
elastic pools (Strata), bump arenas for scratch (all three, in different
dress), and the pinned/workspace economies around them.

## 1. The bump arena: scratch as pointer arithmetic

NInfer's `MemoryArena` (`src/core/arena.h`) is the purest form: a non-owning
bump allocator over a startup-owned buffer. `alloc_bytes` aligns to 256 by
default; `Scope` RAII-rewinds the cursor; `peak_used()` tracks the
high-water mark. Every operator that needs scratch takes the arena plus a
precomputed capacity — the op contracts' `*_workspace_capacity_bytes()`
functions let the caller size the arena for the worst case at startup.
Per-step execution is therefore pointer arithmetic: zero allocator calls,
zero fragmentation by construction (the cursor rewinds wholesale), and a
peak signal that makes over-provisioning visible (a permanently low peak
means the arena is too big, and the bytes belong to the context pool).
Strata's workspaces are the same idea with a growth policy instead of a
fixed size: prompt workspace and verify scratch are persistent buffers
*grown monotonically to the high-water mark and then reused forever* — the
Metal `PromptBufs`/`pc_setup` machinery (whose growth behaviour is pinned by
the `prompt_workspace_growth` test at the studied HEAD) is the fully worked
example: ~90 named buffers, pushed into an `owned` vector, never freed on
regrow. vLLM reaches the same place through preallocated metadata/input
buffers in the GPU runner and a pooled CUDA-graph memory pool
(`cudagraph_pool.py`) shared across captured batch sizes.

Bump vs grow-to-high-water is a real choice: bump arenas need worst-case
sizing up front (NInfer can do this because its op contracts publish their
workspace functions); grow-to-high-water discovers the worst case
empirically (Strata's models vary too much for contracts) at the price of
early-life reallocations — which its grow-only, never-free policy confines
to warmup. Both are correct; mixing them carelessly (growing a bump arena
mid-capture, say) is how graph corruption happens.

## 2. The record-class pool: NInfer's context pool

The reference design for mixed-kind state is `src/core/context_pool.*`
(1,290 lines). Its elements, restated as a reusable pattern:

- **Classes by (bytes, alignment).** `RecordSpec`/`RecordClassGeometry`
  group allocations into classes; each class packs records into blocks with
  fixed stride and `records_per_block`. Class packing bounds internal
  fragmentation per class and makes whole-block reclaim possible.
- **Generational handles.** `AllocationId` = (pool_id, index, generation). A
  stale reference to a recycled record is *detectable* rather than silently
  aliasing a new tenant — the property that makes it safe for captured
  graphs to hold record offsets across maintenance moves (the graph is
  re-pointed; a stale handle fails loudly instead of corrupting silently).
- **Lifecycle states beyond live/free.** `reserved`, `pending_retirement`,
  and `future` records are accounted separately (`ContextPoolOccupancy`).
  Pending-retirement is the subtle one: state the host has logically freed
  but an in-flight GPU consumer may still read is retired only when the
  stream retires it. Any allocator serving asynchronous consumers needs this
  state or an equivalent (stream-ordered free lists); pretending free is
  instant is a use-after-free generator.
- **Assessment before admission.** `PoolAssessment` reports `Ready`,
  `NeedsMaintenance`, `WaitingForRetirement`, `InsufficientCapacity`, or
  `MaintenanceInProgress`, with `move_bytes`/`move_count` estimates and a
  `reclaim_bytes` bound defined as "whole-block excess after class packing;
  bounds reclaim ranking, not admission". Admission consults the assessment
  *before* committing — capacity decisions are made from a computed picture
  of the pool, not from a free-list length.
- **Maintenance as a designed operation.** Compaction/relocation
  (`RecordMove`) runs when the assessment says so, as a scheduled activity
  with estimated cost — not as an emergency inside an allocation that already
  failed.

Why one pool for all kinds (paged KV, cyclic KV, GDN/KDA state, QSA tails):
the memory *mix* adapts to the request mix instead of being statically
partitioned, and there is exactly one fragmentation problem to solve.
Volume 05 §5 and Volume 12 both build on this.

## 3. The block pool: vLLM's refcounted pages

`BlockPool` (`vllm/v1/core/block_pool.py`) is the serving-shaped counterpart:
one preallocated tensor set sliced into blocks; a free queue; per-block
refcount and (with prefix caching) content hash; LRU eviction over
unreferenced cached blocks. Its distinguishing property is that **a freed
block is not necessarily an empty block**: freeing drops the refcount, and
the block's content remains addressable by hash until eviction actually
recycles it — the allocator and the cache are the same data structure, which
is why prefix hits cost a hash lookup and a refcount increment rather than
an allocation plus a copy. The hybrid group system layers typed managers
over it (full attention, sliding window, Mamba state — each with its own
block semantics) coordinated atomically by `kv_cache_coordinator.py`, and
planning (`kv_cache_planning.py`) divides the pool's bytes between groups in
proportion to per-token footprint at startup. For the memory outside the
pool (activations, compile workspaces), PyTorch's caching allocator is
configured with expandable segments where supported — virtual space grows
smoothly instead of fragmenting — and `vllm/device_allocator/` adds
sleep/wake so the whole device allocation can be released and reclaimed for
co-located work.

## 4. Elastic VMM growth: Strata's virtual-memory pools

Strata's HIP elastic pools (`vmm.hpp`/`vmm.cpp`) reserve address space up
front and commit physical pages on growth — the mechanism under `--kv-grow`
(KV grows into expert-cache budget under the rules in `kv_grow_rules.hpp`)
and under VRAM elasticity (the expert cache shrinks/grows in 512 MiB
segments at runtime, `POST /v1/vram`). Two details mark it as production
machinery rather than a demo: the preconditions are *checked and reported*
(single GPU, profile present, whole KV in VRAM, all experts in RAM) before
elastic mode engages, and the HEAD-adjacent history contains its race fix —
"the elastic K/V maps a pool's chunks before it zeroes any of them"
(`pool_grow`, commit `5173db096`) — a reminder that growth ordering
(map-then-zero vs zero-then-map) is a correctness property, not a style
choice. VMM growth is the one allocator mechanism in this study that changes
the *device* footprint mid-session; both other engines deliberately keep
device footprints fixed after startup and move the elasticity into policy
(admission, eviction) instead. On unified-memory hardware the VMM approach
has a special appeal — the "device" pages are system pages, so committing
and releasing them is a page-table operation on one memory — and Volume 12
weighs it for Ugla on exactly that basis.

## 5. Arenas and placement for weights

Weights are allocated once, and the designs agree: Strata places all
non-expert weights in a **single dense arena** at load (nothing in the hot
loop allocates device memory — also a precondition for graph capture);
NInfer materialises `WeightBank`s with view-based subranges (no copies for
TP slices or expert sub-ranges); vLLM's tensors land through the loader's
hooks in their final sharded/packed form. The expert caches are the
interesting weight allocators: NInfer's is a slotted cache with explicit
256-byte-aligned placements and generation-tagged uses
(`ExpertPlacement`, `ExpertCacheUse{slot, generation}` — a slot's new tenant
cannot be confused with the old by an in-flight kernel); Strata's is a slot
table over the same idea plus a residency index (`(layer, expert) → slot |
−1`). **Fixed slots with generation tags** is the pattern that lets graphs
reference weights whose contents change (Volume 09 §7) — any engine planning
both graph capture and dynamic residency should adopt the slot indirection
before it needs it.

## 6. Host-side economies: pinned budgets, segment pools, heap return

Host memory has its own allocator politics. Pinning is a scarce, privileged
resource: Strata budgets it (`pin_budget.hpp`), reserves for the driver
(Windows ladder 640→160 MiB), recycles staging through a pinned ring, and
fails with a named `[pinned-memory-exhausted]` error instead of an OOM
crash. NInfer's host tier for context retention is pinned by design, and its
`TaskPool` bounds CPU work queues (`Accepted/Full/Closed` — backpressure is
explicit, never an unbounded queue). Conversation checkpoints in Strata use
segment pools (`conversation_segment_pool.hpp`) so parking/unparking many
conversations does not fragment the heap, and `release_free_heap()` (glibc
`malloc_trim`) hands freed checkpoint memory back to the OS when RAM gates
are tight — a detail that matters on the same unified-memory machines where
the page cache, the KV host pools (~13.7 KB/token of pinned RAM under
streaming), and the process heap all compete for one RAM. vLLM's host side
is mostly the offload tiers' pinned buffers (`host_buffer.py`) sized for
promotion bandwidth. The transferable rules: budget pinning like device
memory, pool anything with a conversation/request lifetime, and return heap
to the OS deliberately on memory-shared machines.

## 7. Startup planning: the allocator's first act

All three engines treat startup as the allocator's main event. NInfer:
budget in order — weights, execution resources (from op workspace contracts),
context pool remainder under a 512 MiB headroom — computed and reported
before the large allocations happen. vLLM: profile peak activation/workspace
with a real (or dummy-weight) run, set `gpu_memory_utilization`, hold a
watermark reserve against transient allocations, convert the remainder to
block counts per group. Strata: size from `device_free_bytes()` with
unified-memory-aware accounting (MemAvailable − 6 GiB where the device query
ignores the page cache), plus NVML cross-checks on WDDM. The watermark/headroom
idea deserves emphasis: every engine keeps a named reserve between "planned"
and "full", because the difference between a server that runs at 99% for
weeks and one that OOMs on an unusual step is exactly that reserve. An
allocator design that cannot state its headroom in one number has not
finished its startup planning.

## 8. Fragmentation: the honest taxonomy

The engines collectively exhibit every standard defence, each aimed at a
different fragmentation species:

- **Internal fragmentation** (wasted space inside an allocation): bounded by
  class packing (NInfer's record classes; page sizes vs `tokens_per_row`),
  by block sizing trades (vLLM), and by super-block formats on the weight
  side (Volume 06).
- **External fragmentation** (free space in unusable pieces): prevented by
  never returning pool memory to a general allocator (all three), attacked
  by whole-block reclaim and relocation/compaction (NInfer), by expandable
  segments in the caching allocator (vLLM), and by grow-only workspaces that
  simply stop participating once sized (Strata).
- **Temporal fragmentation** (the right memory held at the wrong time):
  pending-retirement states, LRU eviction of cached-but-unreferenced blocks,
  elastic give-back between KV and expert cache, and idle unload are all
  answers to this species — the one that dominates long-running local
  engines, and the one Ugla's own fragmentation endurance records
  (`docs/internal/FRAGMENTATION_ENDURANCE.md`) already track.

## 9. Decision rules

1. Allocate nothing in the hot loop; make scratch pointer arithmetic (bump
   arena) or a grow-to-high-water persistent workspace, and publish op
   workspace contracts if you choose the bump road.
2. One pool for continuation state, with classes per kind, generational
   handles, a pending-retirement state, and an assessment API that admission
   consults before committing.
3. Let the allocator *be* the prefix cache: freed-but-cached blocks stay
   addressable by content until eviction (refcount + hash + LRU).
4. Use VMM reserve/commit where the footprint must genuinely change
   mid-session; check preconditions, and map before you zero.
5. Slots with generation tags for anything dynamically resident that graphs
   or kernels reference.
6. Budget pinned memory, ring the staging buffers, pool per-conversation
   host state, and return heap to the OS on shared-memory machines.
7. Plan at startup, in a stated order, with a named headroom number — and
   report the plan.

## 10. Allocator observability is part of the design

A final shared trait deserves its own section because adopters consistently
under-build it: every allocator in this study *reports itself*. NInfer's
arena exposes `peak_used()` and its pool exposes `ContextPoolOccupancy`
with per-state record counts; the startup plan is a published
`StartupReport`. vLLM's KV planning converts budgets to per-group block
counts that operators can inspect, and its metrics tree tracks request and
pool behaviour in production. Strata's Monitor surfaces tier hit rates and
VRAM live, its sizing function is a named, testable unit
(`device_free_bytes()`), and its memory modes fail with named errors
(`[pinned-memory-exhausted]`) rather than generic allocation exceptions.
The pattern is that an allocator without an assessment/occupancy API forces
its callers to guess — and guessed capacity logic, scattered across a
codebase, is how engines end up simultaneously over-reserved (wasting the
memory that is their throughput) and under-reserved (OOMing on the unusual
step). The cheapest item in Volume 12's D section (D2) is therefore not a
data structure at all: it is the requirement that Ugla's existing account
and ledger machinery (`src/mem/account.*`, `src/mem/ledger.*`,
`src/cache/ledger.*`) expose one assessment — free, cached-reclaimable,
reserved, headroom — that admission, cache retention, and the GTT budget
record all read, so the number a user is told is the number the engine
believes.
