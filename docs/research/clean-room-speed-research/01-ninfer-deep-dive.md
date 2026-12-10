# 01 — NInfer Deep Dive

NInfer is the most uncompromising of the three engines in this study. It is a
native C++20 + CUDA inference engine for exactly two pieces of hardware — the
GeForce RTX 5090 (`sm_120a`) and the DGX Spark's GB10 (`sm_121a`) — and for a
closed list of model families: the Qwen3.5/Qwen3.6 line (dense 27B and MoE
35B-A3B), Qwen4-35B-A3B, Qwen3.8-Flash-Next, GLM-5.3-Flash, and Inkling-2-Mini.
Everything about it follows from those two restrictions. Because the hardware
is known, kernels are specialised per target. Because the model list is
closed, kernels are specialised per exact shape. Because the deployment shape
is one engine serving one model to a bounded resident set, memory is planned
completely at startup and the hot loop allocates nothing. NInfer's speed is
not one trick; it is the compound interest of refusing generality at every
layer where generality would cost a branch, a copy, a launch, or an
allocation.

Evidence throughout is the tree at
`dc60e8e94c3562386389b3ded024223e7000ffd1`. The public API is
`include/ninfer/engine.h` (`Engine`, `PreparedPrompt`, `GenerationHandle`) and
`include/ninfer/types.h`; operator contracts are the ~70 headers in
`include/ninfer/ops/`; implementations live under `src/ops/` organised first
by operator, then by format, then by target, then by exact shape.

## 1. Architecture and the request lifecycle

### 1.1 Prepare once, submit many

The API splits a request into two phases with very different costs, and the
split is itself a performance decision. `Engine::prepare(PromptInput)` returns
a `PreparedPrompt`: tokenisation (using the tokenizer embedded in the weight
artifact), chat-template application, vision/media preparation, and
prompt-identity computation all happen here, once. A prepared prompt is an
opaque, move-only, reusable object — the CLI and the offline perplexity scorer
both submit the same prepared prompt repeatedly, and `prepare_tokens()` exists
for raw-token measurement with no template overhead at all.
`Engine::submit(PreparedPrompt, RequestOptions)` establishes queue membership
synchronously and returns a `GenerationHandle`; destroying an unconsumed
handle cancels the request. `wait()` and `wait_for_admission()` are separate
calls, so a server can distinguish queueing delay (waiting for a lane) from
generation time — a distinction most engines blur, and one that matters when
you are trying to prove where latency actually lives.

`Engine` is a pImpl over a `shared_ptr<Impl>`; `request_stop()` is idempotent
and thread-safe, rejects new work immediately, and drains device consumers
before the worker terminates requests. Measurement is a first-class API:
`begin_measurement`/`end_measurement` are synchronous boundaries on the
execution thread that reset window peaks and start/stop the profiler on every
rank. The engine is built to be benchmarked honestly, and its published
performance documents (`docs/performance/`) are generated from the same
observability surface (`include/ninfer/observability/`, NVTX ranges from
`src/core/nvtx.h`) that operators see.

### 1.2 One engine, one model, planned capacity

The central scheduling invariant, from the README: one `Engine` serves one
model with a configurable resident-request capacity; startup checks the
resources required by that capacity; decode batches use the requests currently
ready to run. Concurrency is therefore not discovered at runtime and paid for
with mid-generation allocation failures. At startup
(`src/runtime/engine/startup.cpp`, `startup_memory.cpp`,
`context_capacity.cpp`) the engine budgets, in order: the rank's slice of the
weights; execution resources (workspaces sized by each operator's
`*_workspace_capacity_bytes()` contract, graph storage, communication
buffers); and then the context pool, which takes what remains under the `auto`
capacity policy, preserving a default 512 MiB headroom
(`kDefaultMemoryHeadroomBytes` in `include/ninfer/types.h`). If the configured
capacity cannot be resourced, startup fails — the hundredth request never
does.

### 1.3 The execution thread

Execution runs on a dedicated worker per rank (`src/runtime/engine/worker.*`,
`src/runtime/executor/worker_loop.h`, `execution_pool.h`, `local_executor.h`,
`distributed_executor.h`). Caller threads only enqueue. The worker owns the
GPU streams, the scheduler state, and all device-side bookkeeping, which is
why so much state can live in raw device buffers without locks: the scheduler,
the context resource manager, and the graph patcher all run on the one
execution thread, and host structures such as the scheduler's membership
vectors are preallocated to capacity and `clear()`ed per round rather than
reallocated (`Scheduler::RoundMembership` reserves lane capacity in its
constructor, `src/runtime/engine/scheduler.h`).

### 1.4 One request, end to end

1. **Prepare** (caller thread): text/media → tokens + prompt identity; no GPU
   work.
2. **Submit** (caller thread): a request record is created, queue membership
   established synchronously, a handle returned.
3. **Admission** (worker): the scheduler grants a *lane* — a fixed slot in the
   resident set — when lane capacity and context-pool feasibility allow.
4. **Prefix match** (worker): the request's exact prefix is looked up in the
   context cache (§4); matched tokens are not re-prefilled, and for hybrid
   models the linear-attention state at the frontier is restored rather than
   recomputed.
5. **Prefill** (worker): the unmatched suffix is prefilled in chunks
   (`engine.prefill_chunk`, a multiple of 128; default 4096 for
   Qwen4/GLM/Inkling2/CPU-offload paths, 1024 elsewhere —
   `docs/startup-configuration.md`), interleaved with other lanes' decode
   rounds so a long prompt never monopolises the GPU.
6. **Decode rounds** (worker): each round the scheduler builds decode
   membership from lanes that `is_decode_ready()`; the batch executes inside a
   patched CUDA Graph (§8); sampling happens on-device (§9); accepted
   speculative drafts advance a lane by several tokens in one round (§7).
7. **Pressure handling** (worker): if the context pool cannot satisfy growth,
   the resource manager first reclaims cached prefixes; if that is
   insufficient it pauses active requests, whose state is checkpointed and
   later restored or replayed (§4.4).
8. **Completion**: finish reason, usage, and the result are published through
   the handle; streaming consumers receive one exact `GenerationStart`
   followed by deltas. The lane and its context records are released — or
   retained as a cached prefix for the next identical request.

### 1.5 Model programs: plan once, execute statically

Each architecture under `src/models/<arch>/` separates `program/` (the static
execution plan: layer sequence, operator selection, buffer layout, graph
structure), `load/` (artifact → resident weights for this rank's slice),
`session/` (per-request state), `state/` (state-image layouts), and
`execution/` (the step functions the worker calls); `src/models/common/` holds
the shared machinery and `src/models/common/graph/` the shared graph building.
Per-token work therefore contains no model-shape discovery: shapes, dtypes,
kernel variants, and buffer offsets were all resolved when the program was
built at startup. The cost, paid willingly, is that adding a model means
writing a new program, not configuring a generic one. This is the exact
opposite trade from vLLM's registry-driven generality (Volume 03), and the
right trade for a closed model list.

## 2. Attention

NInfer does not have "an attention kernel". It has a family of attention
operators, each with a narrow registered profile, because each model family
attends differently. Contracts live in `include/ninfer/ops/`; kernels live
under `src/ops/softmax_attention/`.

### 2.1 Dense causal GQA: fused append-and-attend

The workhorse op (`include/ninfer/ops/softmax_attention.h`) appends the
current K/V rows into the paged cache *and* computes causal grouped-query
attention in the same call: "the current k/v row is appended before it is
observed." There is no separate cache-write pass over global memory between
projection and attention, and the append crosses the persistent codec boundary
— incoming rows are quantised into the cache's storage format inside the op.

The documented dense profiles are `[D,Hq,Hkv] = [256,24,4]` (group 6) and
`[256,16,2]` (group 8) with scale `1/sqrt(256)`. Grouped handling means one KV
head's tile is loaded once and reused across its whole query-head group; the
kernel files are literally named `grouped_mma.*` and `tiled_mma.*`, with a
`merge.*` stage combining partial results from split partitions — the
split-K-style decomposition with online-softmax merge that defines the
FlashAttention family: per-partition running max/sum rescaling in
`kernels/softmax.cuh`, final merge in `merge.cuh`/`merge.inl`.

Tile loading uses `cp.async` with out-of-bounds clearing:
`kernels/causal/bf16/tile_io.cuh` states that it "mirrors FA's predicated K/V
cp.async + Clear_OOB path", with 16-byte vectorised loads (`VecPerRow = D/8`).
Tiles stream global → shared asynchronously while tensor cores work on the
previous tile; out-of-bounds lanes are zeroed rather than branched on.

Batching is ragged without host round-trips. Batches are described by
device-resident `positions`, `valid_columns`, and `kv_table_rows` tensors, and
the contract stresses that dense/masked topology is chosen by the caller and
never inferred by copying device metadata to the host — a decode step never
stalls on a device→host copy just to learn the batch shape. Width domain:
B=1 accepts any positive width W (prefill); B>1 accepts W=1..16 (decode and
speculative verification widths).

Quantised caches are consumed natively: the same op accepts BF16,
INT8-G64, FP8-E4M3FN-G128/UE8M0, NVFP4-G16, and K8V4 caches, one kernel
directory per format under `kernels/causal/{bf16,fp8,int8,k8v4,nvfp4}/`. Keys
and values are dequantised inside the attention kernel as tiles are consumed —
there is no dequantise-to-BF16 pass over the cache. The codec semantics are
the subtle part: INT8/FP8 keys store `R*K` with `R = H256/16` (a per-head
rotation/scaling folded into the stored key), logits use `R*q`, and NVFP4/K8V4
store `R*V` and apply `R^T` after the complete value reduction. Folding the
rotation into the stored representation is what makes the quantised path
cheap: the rotation cost is paid once at append, and the query-side multiply
is a single scalar-vector scale. (Strata's Q4 KV uses the same orthonormal
rotation idea with a Walsh–Hadamard matrix; see Volume 04.)

### 2.2 QSA: quantised sparse attention

QSA (`include/ninfer/ops/qsa.h`; `src/ops/softmax_attention/qsa/` with
`indexer/`, `prepare/`, and `sparse_gqa/` containing `block_union.cu`,
`compact.cuh`, `grouped_tile.cuh`, `split_d.cuh`, plus per-target `dgx_spark/`
and `rtx5090/` variants) is a two-stage sparse attention for Qwen4. A
lightweight indexer scores index keys (head dim 128, with separate
`index_query`/`index_key` projections in `QsaProjectionView`) and selects a
subset of KV blocks; the sparse GQA kernel then attends only over the
selected blocks. Three mechanisms make it fast rather than merely sparse:

- **Block-union selection.** Per-query-head selections are unioned into shared
  64-row blocks (the "union8" and "sub4" kernels split the union work
  differently), so the main kernel loads each selected KV block once for the
  group rather than once per head.
- **Double-buffered K/V tiles.** The Spark kernels pipeline tile loads with
  two buffers so global-memory latency overlaps MMA work (HEAD-era commit:
  "pipeline double-buffered K/V tiles in 64-row union8 and sub4 kernels on
  Spark").
- **Graph-patchable chain.** `qsa.h` documents that the kernel chain supports
  `cudaGraphExecKernelNodeSetParams` and `cudaGraphExecUpdate` across
  buckets — the sparse kernels keep the same node count across context
  buckets, so decode graphs are re-parameterised rather than recaptured (§8).
- **Register-spill elimination as an explicit goal.** A named commit removes
  union8 spills; spilled registers in the inner loop would go to local memory
  and silently tax every tile.

### 2.3 KPool-MLA: sparse MLA with a pooled index

For GLM-style multi-head latent attention, KPool-MLA
(`include/ninfer/ops/kpool_mla.h`; `src/ops/softmax_attention/kpool_mla/` with
`indexer/`, `prepare/`, `sparse_mla/`) maintains a pooled key index and a
sparse MLA kernel that attends over selected latent entries. The header
documents the same graph discipline as QSA: a kernel chain with the same node
count across K2..M1 buckets, patchable by both graph APIs. Sparsity buys
attention cost proportional to selected entries rather than context length;
MLA's latent compression reduces the per-entry cost on top.

### 2.4 Sliding-window, relative, and packed attention

Sliding-window attention (`sliding_window_attention.h`) bounds the visible key
set per query — the dense header caps visible keys at the K256 context bucket
(`kCausalAttentionMaximumVisibleKeys`) — turning long-context attention from
O(T) per token into O(window). Relative attention
(`relative_attention.h`, with a separate prepare stage) serves the
architectures that use per-position relative geometry without contaminating
the main causal path. Vision and other bidirectional segments use packed
block-diagonal attention over `cu_seqlens` segments (profiles D ∈ {64,72},
Hq=Hkv=16); an equal-length overload needs no workspace or descriptor-setup
launch — segment descriptors are derived arithmetically. Even here the
pattern repeats: remove a launch and a metadata pass wherever the shape
allows it.

### 2.5 Context buckets: quantising the length axis

Attention, and the graphs containing it, are parameterised by discrete
context-length buckets (`include/ninfer/ops/context_bucket.h`:
`ContextBucket::K2`, …, up to M-scale buckets; `context_bucket_tokens`). A
request's frontier selects the smallest bucket covering it; kernels and graph
node parameters are specialised per bucket. Instead of padding to the maximum
or recapturing per length, the engine quantises length into a small set of
shapes it has already optimised — at the price of some padded work inside a
bucket. This one idea recurs everywhere: in the speculative cost model's
features, in graph patching, and in kernel selection.

## 3. The linear/GEMM system and quantisation formats

### 3.1 Fifteen formats, ten layouts, chosen per matrix

`src/core/weight.h` defines the format system. `QType` enumerates fifteen
weight encodings: groupwise integer (`Q4_G64_FP16`, `Q5_G64_FP16`,
`Q6_G64_FP16`, `Q8_G32_FP16`), unquantised (`BF16`, `FP32`, `INT32`), NVFP4 in
two scale-operation variants (`NVFP4` with Divide, `NVFP4_MUL` with Multiply —
Inkling-2's native format), `NF4_G16_E4M3FN` (NormalFloat-4, group 16, FP8
scales), FP8 in row-scaled and block-scaled forms
(`FP8_E4M3FN_ROW_BF16`, `FP8_E4M3FN_BLOCK128X128_BF16`/`_FP32`,
`FP8_E4M3FN_BLOCK64X64_BF16`), and `MXFP8` (OCP microscaling FP8).
`QuantLayout` is a separate axis — the physical arrangement (`Contiguous`,
`RowSplit`, `RowScale`, `RowGroupScale`, `BlockScaleK16M128x4`,
`BatchedBlockScaleK16M128x4`, `BlockScaleM128K128`, `BlockScaleM64K64`,
`RowPagedG16_4K`, `Csf32`). A `Weight` carries payload plus an optional high
plane (for split-bit formats), scale planes with their own shape/strides, a
scalar `weight_scale`/`input_scale`, group size, padded shape, and — for CSF —
a compressed-scale view (`Csf32ScaleView`: bases, nibbles, offsets, page
bases, and an exceptions list for outlier scales that do not fit the
compressed representation).

The format+layout pair is chosen **per matrix at conversion time**, so each
kernel reads exactly the layout it wants — scales interleaved or planar, rows
split across devices, blocks pre-tiled to the MMA tile shape. No runtime
transposition or repacking happens on the serving path. The
`MatrixScaleOperation` distinction (Divide vs Multiply) is folded into the
kernel's scale application so the two NVFP4 variants share kernel bodies with
one different arithmetic step. Mixed precision is per-component, not
per-model: published artifacts mix formats freely (Flash Next is "Mixed
NVFP4/Q8/NF4"; Qwen4 is "Calibrated NVFP4/FP8/NF4 PLE" with row-scaled FP8
projections and W4A4 NVFP4 routed experts). Calibration is a conversion-time
activity; the runtime never calibrates.

### 3.2 Operators decomposed by what is fused into the GEMM

The linear layer is decomposed by what else is fused into it
(`include/ninfer/ops/linear*.h`): plain `linear` projection; `linear_split`
(one GEMM producing two logical outputs — QKV-style and gate/up-style splits —
from a single weight/input pass); `linear_pair` (two projections sharing the
input, gate+up before SwiGLU); `linear_swiglu` (SwiGLU fused into the
epilogue, so the intermediate never round-trips global memory at full width);
`linear_add` (residual/bias in the epilogue); `linear_bias`; and `linear_topk`
— GEMM fused with a Top-K reduction over the output. The HEAD-era commit for
the last is precise: "row-parallel grouped Q4 MMA with CTA-end WarpMergeSort
for linear_topk" — each row's top-k is produced by warp-level merge sort at
CTA end, so a 248,320-row vocabulary projection emits its top-20 candidates
directly instead of materialising full logits for a separate sampling pass.
That single fusion is the bridge between GEMM and sampling (§9).

### 3.3 Specialisation discipline

The directory layout is the documentation:
`src/ops/linear/{projection,split,pair,swiglu,add,bias,topk}/{bf16,fp8,fp8_block,nvfp4,nvfp4_mul,mxfp8,q4,q5,q6,q8,q4_q5,…}/{rtx5090,dgx_spark}/shapes/{n…,k…}/`.
Tile sizes, pipeline depths, split-K factors, and vector widths are tuned per
shape, not parameterised at runtime; decode shapes (T=1..16) get GEMV-like
schedules utterly different from prefill shapes (T in the thousands), and both
exist side by side ("tune T=2..16 shared MMA"). Blackwell tensor cores are the
assumed substrate: block-scaled formats map onto the hardware's block-scaled
MMA (the MoE tree names this directly, `src/ops/moe/kernels/cuda/block_scaled/`).
The cost is binary size and conversion-time commitment — accepted because the
model list is closed.

### 3.4 Dequantisation: fused, on the fly, in-register

There is no dequantise-then-GEMM path for weights. Each format's kernel
dequantises weight tiles as they stream through shared memory/registers into
the MMA — group scales per group (G64/G32/G16), block scales per block, row
scales per row — so memory traffic is the quantised size (a quarter of BF16
for 4-bit) while compute runs at tensor-core rate. For decode, where GEMV is
purely bandwidth-bound, this is the entire game. Activation quantisation is
likewise fused where the format demands it ("vectorize FP8 A8 quantization",
"fuse shared FP8 quantization"): the input is quantised to FP8 inside the
preceding epilogue or a small fused kernel, feeding W8A8/W4A4 MMA without a
separate quantise pass. The CPU expert path has its own shape-specialised
kernels (`src/ops/moe/kernels/cpu/{groupwise_int,nvfp4}/`) so an offloaded
expert executes in its stored format on CPU cores too.

## 4. KV cache, the context pool, and prefix reuse

### 4.1 One byte pool for all continuation state

The single most consequential memory decision in NInfer: there is no
per-request KV allocation and no separate allocator per state kind. At
startup the engine sizes **one byte pool per rank**, and everything that lets
a request continue — paged KV records, cyclic KV records, GDN/KDA recurrent
state, QSA tail state — is carved from it as *records*
(`src/core/context_pool.h`/`.cpp`, 1,290 lines — the largest single core
file).

The pool is a record-class allocator, not a malloc clone. `RecordSpec` /
`RecordClassGeometry` group allocations into classes by (bytes, alignment);
each class packs records into blocks with a fixed stride and
`records_per_block`. `AllocationId` is (pool_id, index, **generation**) — a
generational handle, so a stale reference to a recycled record is detectable
rather than silently aliasing a new tenant. `RecordBinding` carries a
`binding_epoch`; `RecordMove` describes relocations. The pool supports
maintenance/compaction: `PoolAssessment` reports `Ready`,
`NeedsMaintenance`, `WaitingForRetirement`, `InsufficientCapacity`, or
`MaintenanceInProgress`, with `move_bytes`/`move_count` estimates and a
`reclaim_bytes` bound ("whole-block excess after class packing; bounds
reclaim ranking, not admission"). Admission consults the assessment *before*
committing. Records have lifecycles beyond live/free — `reserved`,
`pending_retirement`, and `future` records are accounted separately in
`ContextPoolOccupancy`; pending-retirement is what lets asynchronous GPU
consumers finish reading state the host has already logically freed.
Retirement is deferred until the stream retires it, never freed under an
in-flight kernel.

Why this is fast and lean: one pool means one fragmentation problem, solved
by class packing, whole-block reclaim, and occasional relocation, instead of
per-layer device-allocation traffic; startup sizing means the hot loop never
allocates device memory at all; and because KV, recurrent state, and
speculative state share the pool, a hybrid model's memory mix adapts to the
actual request mix instead of being statically partitioned. Volume 11 treats
this design as the reference record-class allocator.

### 4.2 Paged KV: 64-token pages, plane-per-record layout

A page holds **64 tokens** (`kPagedKVPageSize = 64`,
`src/core/paged_kv_geometry.h`). Each page is a record containing several
planes — K, V, and optional K-scale/V-scale planes (`PagedKVLayerView`) —
"dense in [feature, row, head] order on Device and Host alike" with 256-byte
alignment. The identical host/device layout is what makes host-tier context
storage a plain copy rather than a transcode. Pages are addressed through an
I64 byte-offset table shared by all planes of a layer; attention kernels take
the table row per batch lane (`kv_table_rows`) and resolve pages on-device —
no host-side block-table walk per step. `tokens_per_row` exposes sub-row
granularity ("a prefix of c original tokens exposes floor(c/tokens_per_row)
complete rows"), so compressed/pooled planes (scale planes, KPool entries)
share the page machinery with a coarser ratio instead of needing a second
allocator. Storage formats (`KvCacheStorage` in
`include/ninfer/kv_cache_format.h`): BF16, FP8-E4M3FN group-128 with UE8M0
scales, INT8, NVFP4, K8V4 — chosen per deployment (`--kv-dtype fp8`). FP8 KV
roughly halves cache bytes versus BF16, which directly doubles the pool's
token capacity at fixed bytes; the scale planes live inside the same page
records.

### 4.3 Cyclic KV: the ring alternative

For sliding-window layers NInfer offers a cyclic cache
(`src/core/cyclic_kv_cache.h`, `plan_cyclic_kv_cache()`): "absolute position p
resides at p % capacity", one dense `[D, capacity, H]` field per layer (plus
optional UE8M0 scale fields for FP8 storage), built inside a `StateImage` —
the same record/state-image machinery as linear-attention state. A ring needs
no page table, no append scatter, and no eviction bookkeeping; the write
position is arithmetic. Layers with a bounded window use the ring; layers
with full attention use pages. Choosing per layer avoids paying paging costs
where the architecture guarantees a bounded horizon.

### 4.4 Exact prefix caching with continuation state

The context cache (`src/runtime/engine/context_cache/`: `prefix_index.h`,
`resource_manager.h`, `placement_policy.*`, `reclaim_selection.h`,
`recovery_cost.h`, `capture_policy.*`, `context_cost.*`) retains exact
prefixes *including the state needed to continue them* (README). Matching is
exact and semantic: `PrefixIndex` maps a `PrefixId` to retained entries, and
its comment is explicit — "Runtime indexes cache visibility. Native owns
exact semantic prefix matching and lifetime." A hit is bit-exact
continuation, so no correctness is traded for reuse. A retained prefix keeps
everything needed to continue: KV pages **and** the recurrent/linear-attention
state image at the frontier, QSA tail state, and positions. For hybrid models
this is the difference between prefix caching as a minor TTFT optimisation
and prefix caching eliminating nearly all repeated prefill, because the GDN
state at token N cannot be reconstructed from KV alone.

The index tracks per-prefix statistics distinguishing *shared* prefixes (used
by multiple requests) from *continuation* prefixes (one request resumed);
the resource manager uses these, plus per-prefix costs (`context_cost.*`;
`recovery_cost.h` builds a cost graph over checkpoints with
`recovery_precedes` ordering), to decide what is worth keeping, what to
reclaim first, and whether restoring a paused request from a checkpoint is
cheaper than replaying it. Placement is tiered and scored
(`placement_policy.h` scores with `local_prefix_tokens` and load terms —
"prefer local prefixes, then lighter loads"): on two Sparks a prefix already
resident on a rank is worth more there; on RTX 5090, retained context can
spill to pinned host memory; on Spark it stays in device (unified) memory.

### 4.5 Reclaim, pause, restore, replay

Memory pressure is handled in a designed order: reclaim *unowned* cached
prefixes first (losing them costs recompute only for a future request), and
only then pause *active* requests. A paused request is checkpointed — its
records are the checkpoint, since state already lives in pool records, so
checkpointing is bookkeeping plus possibly a device→pinned-host copy — and on
resumption the manager chooses **restoration** (copy state back) versus
**replay** (re-prefill from retained tokens, cheapened for hybrid layers by
GDN transition folding, §6) by the recovery-cost model. This is preemption
without the swap-or-recompute coin flip: both paths exist and a cost model
picks. Appending itself is an operator family (`kv_cache_append.h`,
`context_kv_materialize.h`, `src/ops/kv_cache/`): incoming BF16 rows are
quantised into the storage format, rotated where the format requires, and
scattered into pages via the offset table; materialisation gathers a retained
context's pages into the dense layout a restore or a different kernel profile
needs, as a bulk device operation rather than per-page host copies.

## 5. Mixture of Experts and CPU offload

### 5.1 Routing fused with everything around it

The op taxonomy shows the fusion ladder explicitly
(`include/ninfer/ops/moe.h`, `src/ops/moe/`). At the bottom,
`topk_softmax_route`/`topk_sigmoid_route` compute routing weights and expert
indices. One rung up, `topk_softmax_swiglu_moe`/`topk_sigmoid_swiglu_moe` are
single operators spanning route → dispatch → expert gate/up GEMM → SwiGLU →
down GEMM → combine, specialised by format (fp8, nvfp4, q4_q5, q4_q6, q8_q8)
and by exact expert geometry (`shapes/h2560_i640_e512_k10` = hidden 2560,
intermediate 640, 512 experts, top-10; `h4096_i2048_e288_k8`;
`h2048_i512_e256_k8`). Fusing the whole MoE layer into one op removes every
intermediate global-memory round trip except the ones the schedule
deliberately keeps.

The routed-SwiGLU kernels are the expert-GEMM core: tokens are grouped by
expert, each expert's gate/up runs as a grouped GEMM in its stored format
with fused dequant, SwiGLU is applied in the epilogue, and the down
projection consumes the activated values. HEAD-era commits show the
micro-tuning level: "add contiguous K-burst vector gate/down for low-load
experts on Spark" (when an expert has few tokens, the schedule switches to a
vector/K-burst form instead of a tiled MMA that would starve), "prefetch
gathered NVFP4 TMA scales", "use Step=256 RowMajor Down", and "remove decode
gate-to-down PDL that caused SM contention" — Programmatic Dependent Launch
(§8) is applied empirically and removed where measurement says it hurts.
Shared experts get separate treatment: "fuse shared FP8 quantization, tune
T=2..16 shared MMA, and add decode PDL on Spark" — at decode widths the
shared expert is a fixed cost on every token, so its activation quantisation
is fused and its small-T MMA schedule tuned separately.

Deployments choose how experts map to hardware: resident on one GPU; TP2 with
expert-TP across two Sparks; EP2 as an option on top of TP2. The routing
op's output is placement-aware — dispatch targets are computed against the
rank's expert slice, and cross-rank traffic goes through the distributed
layer (§10).

### 5.2 The expert cache: offload as a designed path

On a 32 GB RTX 5090, a 35B MoE's experts do not all fit beside KV and
activations. NInfer's answer is a genuine expert cache, not demand-paging
(`src/core/expert_cache.h`/`.cpp`, 796 lines;
`src/models/common/moe/offload/{plan,execution,graph,resources,schedule}.*`):

- `ExpertCache` holds a bounded device-resident subset of expert matrices
  (gate_up and down banks, `ExpertBankCacheLayout`/`WeightBankLayout`),
  backed by the full bank in host memory. `ExpertCacheConfig` defaults:
  batches capped at 96 MiB and 4,096 copies, **3 upload slots**, up to 8
  in-flight uses — uploads are pipelined through multiple slots so H2D expert
  traffic overlaps compute instead of serialising behind it.
- Each round's routing produces an `ExpertCacheRequest` with two lists:
  `required` (experts this step cannot run without) and `prefetch` (experts
  predicted or worth warming). `ExpertCacheProgress` reports
  `required_published`, `prefetch_ready`, `waiting_for_uploads` — the
  executor proceeds the moment required experts are resident and lets
  prefetch land opportunistically.
- Placement is explicit (`ExpertPlacement`, 256-byte-aligned offsets) with
  generation-tagged uses (`ExpertCacheUse{slot, generation}`), so an expert
  being uploaded into a slot cannot be confused with the previous tenant by
  an in-flight kernel.
- The offload subsystem has its own `plan` (which experts, which slots,
  decided from routing statistics), `schedule` (when uploads issue relative
  to compute), `graph` (how offloaded execution composes with CUDA Graphs
  despite dynamic residency — the graph references cache *slots*, and slot
  contents are bound per round), and `execution` modules. The indirection
  through fixed slots is precisely what makes graph capture possible over a
  dynamically-resident weight set.

When an expert is not cached and not worth uploading, it can also execute on
CPU in its stored format via the shape-specialised CPU kernels (§3.4), with
results returned to the GPU stream. The plan layer chooses per expert per
round among {resident, upload-then-GPU, CPU-execute} by cost. Strata makes
the same three-way choice with a different balance (Volume 02, §7); the
convergence of two independent engines on this exact decision is one of the
strongest signals in this study.

### 5.3 PLE: per-layer embeddings as their own tier

Qwen4's per-layer-embedding tables are large, sparsely touched (one row per
token per layer), and latency-tolerant compared to expert weights — so they
get their own placement axis (`include/ninfer/ops/ple.h`, `src/ops/ple/`,
`src/models/qwen4/ple/{host,disk}/`, `PlePlacement {Auto, Host, Disk}`):
device-resident on Spark (unified memory makes this cheap), host-RAM-resident
on RTX 5090, or disk-backed, in NF4 format. Only the rows for the current
tokens are gathered. PLE bytes evicted from the GPU are bytes the context
pool gets back.

## 6. Linear attention, hybrid state, and replay

The Qwen3.5/Qwen4 and GLM families are hybrid: most layers are
linear-attention layers with a recurrent state, interleaved with full
softmax-attention layers. NInfer's handling of the recurrent side is as
engineered as its attention.

### 6.1 Gated DeltaNet, decomposed into fused stages

The GDN layer (`include/ninfer/ops/gated_delta_net.h` and companions) is
decomposed into fused stages, each its own op: **input projection +
convolution** (`gdn_input_proj`, `gdn_input_conv`, `causal_conv1d_silu` — the
short causal depthwise convolution with SiLU that precedes the recurrence;
the input-conv kernels are format-specialised like linears, so the conv
consumes projected values in the projection's output format without a format
round trip); **control** (`gdn_control` — per-token gating/decay/beta terms);
and the **recurrence** proper over a `[128,128,Hv]` state per sequence. The
recurrence contract specifies: internal state accumulation stays **FP32**
even when state storage is BF16 (storage widens on entry); Q/K normalisation
is optional per call (`normalize_qk`); heads follow `Hv % Hqk == 0` grouping.
A chunked implementation (`recurrence/chunked/`) processes long prefills in
chunks — the chunkwise form of the delta rule, where within-chunk computation
is matmul-shaped (tensor-core friendly) and cross-chunk state is carried
explicitly — while decode uses the single-step form. Same operator contract,
two schedules, chosen by width.

State lives in the context pool (§4.1) in the same state-image layout used
for checkpoint/restore, addressed through `StateFieldView`/record byte
offsets (device I64 `[B]` offset tensors) — so prefix retention and
pause/resume cover GDN layers with no extra machinery. A zero/inactive row
"reads no input values, offsets or state, writes exact BF16 zero output, and
preserves every state field" — masked lanes in a batch are free. This
zero-work-for-inactive-lanes clause is a written contract in op after op
(attention, GDN, sampling); it is a house style, not an accident.

### 6.2 Replay: folding transitions instead of recomputing tokens

The distinct-state recurrence overload *records transitions*
(`include/ninfer/ops/gdn_replay.h`, `src/core/gdn_replay_records.*`):
"private transition records bind that prefix to the initial state S0 for
`GdnReplayFoldPlan`." Reconstructing a GDN state at a frontier can then be
done by **folding recorded transitions** over the initial state instead of
re-running every layer's recurrence token by token — and folding can start
from a nearby checkpoint state. Replay is what the context resource manager
(§4.5) weighs against restoration: for hybrid models, "replay the tokens"
does not mean "redo all prefill"; it means applying compact transition
records whose size and cost are far below the original token stream's full
layer stack. This technique has no analogue in pure-transformer engines,
because pure transformers have nothing to fold — their state *is* the KV.
Kimi Delta Attention (KDA, `kimi_delta_attention.h`) mirrors the GDN
decomposition — input conv, chunked recurrence, replay records — sharing the
state-image and pool infrastructure.

### 6.3 Exotic layers as first-class fused ops

Newer architectures' extras are first-class fused ops rather than
compositions of primitives: `mhc` (manifold-constrained hyper-connections),
block attention-residual (`block_attn_res.h`), and the gated-residual family
whose `mix` and `norm_combine` stages are fused per format/target/shape
(HEAD-era: "fuse combine-norm-mix", "coalesce T=1 up loads in prefill",
"optimize GB10 h2048 decode up_stream_vec and L2 slab tiling" — note *L2 slab
tiling*: the kernel tiles its working set to reside in L2, a cache-residency
optimisation, not just a shared-memory one).

## 7. Speculative decoding and the fitted cost model

NInfer runs four speculative backends under one framework
(`include/ninfer/types.h`: `SpeculativeOptions`, `SpeculativeBackend`,
`ProposalHead`, `SpeculativeLengthPolicy`; machinery in
`src/models/common/speculative/`): **MTP** (multi-token prediction heads built
into the target artifact, draft length K = 1..5); **DFlash/DFlash2**
(companion draft weights; K = 1..15); **DSpark** (Inkling-2-Mini; K = 1..7,
query width K+1). K is startup-fixed — the graphs, buffers, and kernel shapes
for the speculative round are built once. What adapts at runtime is how much
of K each round actually uses. `ProposalHead {Full, Optimized}` selects the
full draft head or a cheaper optimised proposal path at startup.

A round proposes up to K drafts, runs the target once over the K+1-wide batch
(the extra column is the bonus position), and accepts the longest prefix of
drafts matching the target's own sampling decision, plus one correction/bonus
token. The sampling contract reveals the mechanism: RNG purposes include
`SpeculativeAccept`, `SpeculativeCorrection`, and `SpeculativeBonus` as
distinct counter-based subkeys (§9), and the vocabulary-candidate op takes a
`drafts` operand whose occurrences feed the penalty overlay per column —
acceptance is the standard speculative-sampling construction (rejection
sampling against the target distribution, preserving the target's exact
output distribution), implemented inside the device sampling path rather than
as host-side token comparison. Draft confidences are tracked per position
(`controller.h`: `accepts_` over `kMaxSpeculativeDrafts`,
`observe_speculative_round(...)`). For DFlash2 the controller "finalizes each
row in prefix order before choosing the physical route" — per-row acceptance
lengths differ within a batch, and the physical execution route (which graph
bucket / kernel shape the next round uses) is chosen after acceptance is
known, per row, in order.

The distinctive piece is the **fitted cost model**. Most engines fix the draft
length or adapt it with a heuristic. NInfer's `SpeculativeCostModel`
(`cost_model.h`) predicts a round's milliseconds from a 16-feature
description of the round (`CostQuery`: physical batch shape, logical rows,
width, MTP steps, head columns, active target tokens, proposal rows,
target/proposal context buckets, expert counts, hybrid token counts).
Calibration happens at startup: timed anchors are measured on the real
hardware (`TimedCostAnchor{query, total_ms}`, `fit(anchors, elapsed_ms)`;
`src/runtime/engine/speculative_calibration.h`) and feature weights fitted to
them. The model then updates online — "one coordinator owns the fit and
updates it once per retired step" (`observe_retired_step`, with `OnlineCell`
corrections keyed by rows/width/steps/head-columns/buckets/residency) — so it
tracks the actual deployment's behaviour, not just the startup
microbenchmark. The growth policy (`growth.*` + the controller) decides per
row/round how many drafts to attempt, growing the attempted extent when recent
acceptance is high and the cost model says the marginal draft is profitable,
shrinking it when either says otherwise. `SpeculativeLengthPolicy {Adaptive,
Fixed}` exposes the choice; Adaptive is the default, pinned by a
`static_assert`.

Why this matters: speculative profitability is a sharp function of acceptance
rate × draft cost versus target cost, and both vary with batch size, context
length, and content type. The published Qwen4 Spark results (the project's
own figures, `docs/performance/qwen4-35b-a3b.md`) show 80.1%–86.9% acceptance
under DFlash2 K=7 and decode at 1.34×–2.93× over MTP0 across context lengths —
the machinery sustains high acceptance at C=1..32 rather than only in a demo
configuration. Speculative rounds are also why decode widths run W=1..16
rather than W=1 (§2.1): verification is a small prefill-shaped pass, bucketed
accordingly. Rejected drafts must not pollute persistent state: KV appends
for unverified positions are speculative until acceptance fixes the frontier
(the paged layout's per-row valid-column discipline supports exactly this),
and GDN replay records give the recurrent layers a rollback mechanism — a
round's transitions bind to the pre-round state, so rejection discards
records rather than unscrambling state.

Absent, and checked: no n-gram/prompt-lookup drafting, no external draft
server, no tree attention (acceptance is a linear prefix per row), and no
Medusa-style multi-head sampling beyond what the artifacts provide. The
framework's bet is depth of cost-model control over breadth of draft sources.
Volume 08 compares this against Strata's four-source competition and vLLM's
dynamic schedule.

## 8. CUDA graphs, graph patching, PDL, and fusion

### 8.1 Captured once, patched per round

Decode is launch-bound: dozens of small kernels per layer × dozens of layers,
each launch costing microseconds of CPU time that rival the kernel's own
runtime at small widths. NInfer captures the decode step as a CUDA Graph and
replays it — but the important part is how it avoids recapture when the batch
changes (`src/core/decode_graph.h`/`.cpp`/`.cu`, `src/models/common/graph/`):

- **Node-parameter patching.** `DecodeGraph` keeps the captured node list;
  per round it rewrites kernel parameters in the instantiated exec graph via
  `cudaGraphExecKernelNodeSetParams` instead of recapturing. Batch width,
  record offsets, table rows, and bucket-dependent parameters are parameters,
  not structure.
- **Child graphs and slices.** Captured sub-graphs are embedded as child
  graph nodes, and kernel *slices* (contiguous kernel chains identified by
  `kernel_chain()` walking dependent nodes) can be re-parameterised as units
  — this is how one captured topology serves multiple context buckets. The
  QSA and KPool-MLA contracts both promise "the same node count across
  buckets", a constraint kernel authors maintain specifically so patching
  stays valid.
- **Switchable sections.** Sections can be toggled with
  `cudaGraphNodeSetEnabled` (e.g. speculative vs non-speculative tails). The
  source carries a hard-won platform note: switchable sections forbid memset
  nodes, because disabling a captured memset node triggers Xid 31 faults on
  native-Linux Blackwell; capture therefore rejects non-kernel/non-memcpy
  nodes in switchable sections and refuses cooperative kernels in patchable
  chains (detected via `cudaKernelNodeAttributeCooperative`).
- **Exec update with fallback.** `cudaGraphExecUpdate` is attempted for
  structural refreshes; on failure (other than OOM, which is fatal) the code
  falls back to destroying and re-instantiating the exec graph. Upload is
  explicit (`cudaGraphUpload`) before launch, keeping the launch itself
  minimal.

The generational `AllocationId`s of the context pool (§4.1) are what make
patching safe: a graph node parameterised by a record offset can be
re-pointed at a record's new location after pool maintenance moves it.

### 8.2 PDL: Programmatic Dependent Launch

PDL (`src/core/pdl.cuh`: `ninfer::pdl::launch_dependent`,
`trigger_dependents`, `wait_for_dependencies`) lets a consumer kernel begin
executing — and prefetch its inputs — while its producer is still finishing,
synchronising only at the point of first dependent access via
`cudaGridDependencySynchronize()`. NInfer wraps it in a tiny discipline:
producers must call `cudaTriggerProgrammaticLaunchCompletion()` at least once
or exit; consumers must call `wait_for_dependencies()` on *every* control
path before touching producer data; launches go through `launch_dependent()`,
which sets `cudaLaunchAttributeProgrammaticStreamSerialization`. In a decode
step with many small dependent kernels (norm → projection → attention → MoE),
PDL shaves the inter-kernel bubbles that graphs alone cannot remove: the
graph removes launch overhead, PDL removes the serialisation gaps. The commit
history shows it tuned empirically per site — enabled for grouped_up at
T=2..32, for shared-expert decode, for HC combine — and removed for MoE
gate-to-down where it "caused SM contention on Spark". PDL is a measured
tool here, not a religion. (HIP has no direct PDL equivalent on gfx1151;
Volume 09 discusses what that means for Ugla.)

### 8.3 Fusion as the default operator-design rule

Fusion in NInfer is primarily *static and structural* — there is no runtime
fusion pass searching a graph of primitive ops; instead the operator library
is defined at fused granularity from the start: the linear family (§3.2);
`residual_add_rmsnorm`, `rmsnorm_rope`, `paired_rmsnorm_concat`,
`rmsnorm_gathered_features`, `weighted_sum_rmsnorm`, `gated_rmsnorm_linear`
(norm fused with its neighbour — residual add, RoPE, concat, or the following
linear's input stage — so the normalised tensor is produced once, in the form
the next op wants); whole-MoE-layer fusion (§5.1); MHC norm-combine + mix
fusions (§6.3); KV append fused into attention (§2.1); and the LM-head
projection fused with candidate reduction via `linear_topk` (§3.2). Every
eliminated intermediate is an eliminated global-memory write+read of an
activation tensor and an eliminated kernel launch. At decode widths,
activations are small but launches and round trips dominate; at prefill
widths, the memory traffic dominates. Fusion attacks both. Absent, and
checked: no JIT kernel compilation at serve time, no Triton, no graph
*search*, and no CUDA-graph use for prefill (prefill shapes vary too much;
graphs are a decode/steady-state tool, with prefill chunk shapes regularised
to multiples of 128 to stay kernel-friendly).

## 9. Sampling

Sampling is split into a **vocabulary reduction** and a **decision**, both
on-device (`include/ninfer/ops/sampling.h`, `src/ops/sampling/`).
`vocabulary_candidates()` is the "sole O(V) vocabulary reduction Op": it
scans the full BF16 logits `[V,T,B]` exactly once and emits, per column,
either the single best candidate (K=1, greedy) or a sorted **Top-20** list.
Candidates are encoded as sortable 64-bit keys — the FP32 score bits are
order-transformed (the sign-bit flip trick documented in the header) and
packed as `(U64(u) << 32) | (UINT_MAX - global_id)`, so larger keys win and
ties prefer the smaller token id. Because keys are totally ordered integers,
"MAX combines greedy keys; concatenating sorted Top-20 lists preserves global
Top-20" — the reduction composes across vocabulary shards (TP ranks, split
projections) with integer max/merge instead of floating-point
re-normalisation. The `KeysWithLse` format additionally emits, per column,
the log-sum-exp of the adjusted scores (with the shard max factored out), so
the global softmax normaliser is recoverable from shard partials — this is
what makes exact top-p and exact top-1 probability readout
(`top1_probabilities`) possible over a sharded vocabulary without gathering
logits. The decision op then works on at most 20 candidates × up to 16 ranks
per row: it merges the shard lists, applies Top-K (contract-capped at 20),
min-p, top-p with renormalisation, and draws. Temperature, nucleus, and
penalties never touch the full vocabulary twice.

Penalties and masks are inside the scan, not after it. Presence and frequency
penalties are applied during candidate selection:
`adjusted_v = logits_v − presence·(c_v > 0) − frequency·c_v`, where `c_v` is
the device-resident committed occurrence-count array (`token_counts.cu`)
**plus** occurrences of v in the current speculative draft columns — so a
token drafted twice in one round is penalised as if already generated twice,
exactly matching sequential semantics. Constrained decoding's allowed-token
masks (`SamplingMask`, packed bitmask words per column) are also consumed
inside the scan: disallowed tokens simply never become candidates.
Grammar/JSON/regex constraints therefore cost a bitmask test per logit in a
kernel that was already reading every logit — not a separate filtering pass.

Randomness uses counter-based draws keyed by `(seed, logical_position,
purpose)` — `SamplePurpose` enumerates Prefill, Decode, SpeculativeAccept,
SpeculativeCorrection, SpeculativeBonus, DFlash2Proposal. Draws are
reproducible regardless of batch composition or scheduling order; speculative
draws are independent streams at the same position; and no RNG state has to
be checkpointed for pause/resume — the counter *is* the state. Greedy is a
fast path, not a bolt-on: temperature ≤ 0 selects argmax; K=1 with
`configs == nullptr` is "raw greedy mode" (no penalties, no mask) used by
scoring/measurement; K=20 handles mixed greedy and stochastic rows in one
launch. A Markov head (`markov_head.h` — a previous-token-conditioned bias
applied at decision time) and `target_logprobs` (exact log-probability
readout for chosen tokens, from the same LSE machinery) complete the family.

## 10. Weight artifacts, loading, transfers, and distributed execution

### 10.1 The `.ninfer` v3 artifact

An artifact is a single logical file (optionally split into storage parts
that must sit beside the entry file — Flash Next ships 4 files / 101 GiB, GLM
6 files / 178 GiB) containing everything: weights in their final quantised
encodings, model configuration, tokenizer, chat template, and component
resources (vision tower, MTP/DFlash draft weights, PLE tables)
(`src/artifact/`: `schema`, `framing`, `reader`, `materializer`, `layouts`,
`placement`, `binder`, `backing`, `encoded_slice`, `csf_selection`, `views`,
`formats`). Conversion from upstream checkpoints happens **offline** —
quantisation, calibration, layout packing, CSF scale compression, and rank
slicing are all conversion-time decisions, so the serving path never sees a
source-format checkpoint. The loader does not detect, transpose, interleave,
or re-quantise; the materializer maps stored encodings to device weights in
the exact layout the kernels registered. Rank slicing happens during loading:
for two-Spark deployments the complete artifact set sits on each node and
"rank-specific slicing happens during loading" — TP/EP partitions are cut
from the stored layout during materialisation, not pre-sharded into per-rank
files. `WeightView` handles submatrix views that "retain the original
geometry and a logical row origin", so TP slicing and expert sub-ranges are
views over one materialised bank, not copies. Where a stored encoding needs a
device-side transform (CSF scale expansion, layout conversion), it happens
once, at load, on the GPU — never per token.

### 10.2 The reader: lazy directory, segmented reads, no mmap

The `Reader` "owns the cold directory and lazily opened files. Runtime views
borrow materialized storage, never this Reader. Encodings are interpreted
only for requested objects." Reads are expressed as `ReadSegment` lists (file
index, offset, destination offset, bytes), so a multi-part artifact reads as
one logical stream. Underneath: files are read with **pread** into explicit
destinations (`src/core/io/file.cpp`, including a direct-IO mode) — there is
**no mmap** of the weight file in the loading path (grep-verified during the
study: no hits in `src/artifact` or `src/core/io`). The design deliberately
copies into owned, pinnable, registrable buffers instead of faulting pages
in. Bulk reads go through an **io_uring read queue**
(`src/core/io/read_queue.cpp`): the ring is initialised once, files and
destination buffers are registered (`io_uring_register_files`,
`io_uring_register_buffers`), and fixed-buffer reads
(`io_uring_prep_read_fixed`) are submitted in batches — registration removes
per-IO syscall overhead on the multi-gigabyte load path, and batched
submission overlaps reads across segments and files. Laziness is real:
objects are decoded only when requested, which is what allows optional
components (vision, speculative heads, scoring-only text loads) to cost
nothing when unused. Volume 10 contrasts this deliberately anti-mmap stance
with Strata's mmap-first loading; both are coherent, and the difference is
the memory model of the target machine.

### 10.3 Transfer discipline and the CPU substrate

Pinned host memory is the only host endpoint (`src/core/transfer.h`:
`CudaHostView` pairs a pinned host range with its device-mapping address, so
copies never stage through pageable memory). Copies are batched and
coalesced: `CudaCopyBatch` accumulates bounded copies and "adjacent
source/destination runs are coalesced" before submission; `try_append`
returns false on capacity or an *ordering dependency*, forcing the caller to
submit and start a new batch rather than silently serialising.
`CudaHostCopyBatch` preallocates descriptors for independent H2D copies whose
calls "within a batch are unordered". Row copies are first-class
(`copy_rows_async`, `copy_host_2d_async` with explicit pitches) because the
real workloads are row-shaped: KV/state record moves, expert rows, PLE
gathers. A pitched 2D copy replaces hundreds of per-row copy calls.
Synchronisation avoidance is contractual: the async overloads document that
ordering is the caller's, "through the stream or an event"; the synchronous
overload is the exception.

The CPU substrate is topology-aware: hwloc discovery (`src/core/cpu/system.cpp`:
topology init/load, allowed-cpuset intersection, per-PU cache mapping) builds
the machine model; worker CPU sets are validated against it
(`validate_cpu_affinity`) and applied as thread affinity. `TaskPool`
(`src/core/cpu/task_pool.h`) is a bounded FIFO pool: `try_enqueue` returns
`Accepted/Full/Closed` — backpressure is explicit, never an unbounded queue —
tasks own their results/exceptions, and shutdown drains and joins. CPU expert
execution, media decode, and IO run through this bounded, affinity-aware
machinery rather than ad-hoc threads.

### 10.4 Distributed: two Sparks, native RDMA first

Parallelism recipes per model: TP2 for dual-Spark Flash Next (including
expert TP) and GLM (TP2 + attention DP2), EP2 optional on both. Attention DP
— data-parallel attention with tensor-parallel rest — is notable: attention
is replicated-data-parallel while the MLPs shard, matching each stage's
communication profile instead of forcing one scheme on the whole model.
Communication is selected during preparation: "Two-rank Spark groups prefer
the Native RDMA backend; NCCL remains available for other supported routes."
The native backend (`src/distributed/communication/native/rdma.*` over
libibverbs, collectives in `collective.cu`) exists because at two nodes with
a direct interconnect, a hand-rolled RDMA collective tuned to the exact
message pattern (all-reduce of known shapes inside a graph-shaped step) beats
a general library's launch and protocol overhead. Prefix placement (§4.4) is
distribution-aware for the same reason: a prefix's value depends on which
rank holds its state.

## 11. Scheduling, batching, and memory discipline

Transient workspace is a bump arena (`src/core/arena.h`: `MemoryArena`). Every
op that needs scratch takes a `MemoryArena&` and a precomputed capacity (the
`*_workspace_capacity_bytes()` contracts let the caller size the arena for
the worst case at startup). The arena is a non-owning bump allocator:
`alloc_bytes` aligns to 256 by default, `Scope` RAII-rewinds the cursor,
`peak_used()` tracks the high-water mark. Per-step execution therefore
performs **zero allocator calls** — scratch is pointer arithmetic over a
startup-owned buffer, reused every round. Arena peaks and pool occupancy are
observable, so workspace sizing is verified against reality rather than
guessed.

The scheduler (`src/runtime/engine/scheduler.h`) is deliberately narrow — its
header comment says "Membership and fairness only. Native stores own every
physical reservation." It manages a fixed array of lanes and, per round,
builds three kinds of membership: **decode membership**
(`build_round_membership` — lanes that `is_decode_ready()`, not
capture-pending, each with a `RoundBudget` of remaining generated tokens;
recovery-pending requests are limited to exactly 1 token, so a recovering
request cannot monopolise a round); **control membership**
(`build_control_membership` — admission-side work, speculative control, state
transitions); and **prefill membership** (`build_prefill_membership` — each
lane with a `PrefillGrant` bounding how many prefill tokens it may run this
round, and an `is_replay` flag distinguishing replay-prefill from first
prefill). Membership vectors are capacity-preallocated and cleared per round.
Fairness is structural: rounds iterate lanes in order, budgets cap per-lane
consumption per round, and prefill grants bound how much prefill can displace
decode in any round.

This is continuous batching in the strict sense: the batch is rebuilt every
round from whichever lanes are ready; requests join at admission and leave at
completion without waiting for batch boundaries; decode rounds mix with
granted prefill chunks in the same step sequence. Chunked prefill bounds the
latency a long prompt can inflict: the published Qwen4 long-prefill figure
(the project's own) is 260,107 tokens at 37.14 s TTFT / 7,009.8 tok/s —
consumed as ~64 granted chunks of 4096 interleaved with other lanes' decode
rounds. Prefill chunks also bound the chunked-recurrence state transitions
for hybrid models (§6.1). Preemption under pressure follows §4.5's order —
stop admitting, reclaim cached prefixes, run pool maintenance, pause the
cheapest-to-restore requests — and no step drops a request or loses generated
tokens.

Absent, and checked: no priority classes or SLA tiers in the scheduler
(fairness is lane-order + budgets), no prefill/decode disaggregation (both
run on the one engine; chunking + grants are the interference control), and
no request migration between engines.

## 12. Where the speed comes from — summary

NInfer is fast because almost nothing in the hot path is generic. Weights
arrive in a bespoke binary artifact already encoded in one of fifteen
quantisation formats with layouts chosen per matrix. Every linear, MoE, and
attention operator is specialised by format × target × exact shape. Decode
runs inside patched CUDA Graphs whose kernel parameters are rewritten in
place per bucket instead of relaunched, and adjacent kernels are chained with
PDL so consumers start as producers finish. KV state lives in a single
startup-sized byte pool shared by paged KV pages, cyclic caches, and
linear-attention state, with exact-prefix reuse — including recurrent state —
across requests. Speculative decoding is governed by a fitted, online-updated
cost model rather than a fixed draft length. Sampling never materialises the
distribution: one O(V) scan produces twenty sortable integer keys per column,
and everything after is small. And the whole resident set is scheduled by a
lane scheduler that does continuous batching, chunked prefill,
preemption-by-restore-or-replay, and memory-pressure reclamation as
first-class operations — with startup planning guaranteeing that no round
ever faces an allocation failure, because every round's work was resourced
before the first token.
