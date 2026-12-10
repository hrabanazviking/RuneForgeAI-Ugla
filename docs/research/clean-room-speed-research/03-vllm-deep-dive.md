# 03 — vLLM Deep Dive

vLLM is a serving engine, not a model. Its job is to turn a stream of arriving
text-generation requests into GPU work with the least idle time, the least
wasted memory, and the least per-token overhead possible. Nearly every speed
technique in this volume serves one of three masters: (1) **keep the GPU
fed** — continuous batching, chunked prefill, CUDA graphs, async scheduling;
(2) **waste no memory** — PagedAttention block allocation, prefix caching,
quantization, hybrid KV management; (3) **waste no arithmetic** — fused
kernels, FlashAttention-family attention, fused MoE, speculative decoding. A
reader who holds those three masters in mind can predict where any new vLLM
subsystem will live. Where NInfer (Volume 01) achieves speed by refusing
generality and Strata (Volume 02) by refusing stasis in the memory hierarchy,
vLLM achieves it by *industrial organisation*: a registry for every choice
that varies by hardware or model, a process split that keeps Python off the
GPU's critical path, and a scheduler that treats every step as a joint
allocation problem solved exactly once.

Evidence throughout is the tree at
`974bded893a932e06b62e25f64b61b079d642c52` — upstream vLLM (Sky Computing
Lab, UC Berkeley), Apache-2.0, carried in the fork `RuneForgeAI-vllm-Hack`.
Language/runtime: Python ≥3.11,<3.15 (`pyproject.toml`, package `vllm`), a
large native extension tree in `csrc/` (CUDA/HIP C++), a `rust/` component,
and CMake driving the native build. Scale: 200+ Hugging Face model
architectures per its README — decoder-only LLMs, MoE LLMs, hybrid
attention/state-space models, multimodal, embedding, and reward models — on
NVIDIA, AMD, Intel GPUs, x86/ARM/PowerPC CPUs, and plugin backends.

## 1. Architecture: three processes, one contract

```
Client
  │
  ▼
Entrypoints  vllm/entrypoints/  (OpenAI-compatible API, Anthropic Messages,
  │                              gRPC, pooling, speech-to-text, offline LLM)
  ▼
Frontend process — tokenization, admission, detokenization, streaming
  │   vllm/v1/engine/llm_engine.py, async_llm.py, input_processor.py,
  │   detokenizer.py, output_processor.py — IPC: ZeroMQ + msgspec
  ▼
EngineCore process(es) — the scheduler lives here, no GPU work
  │   vllm/v1/engine/core.py, coordinator.py
  │   Scheduler: vllm/v1/core/sched/scheduler.py :: Scheduler
  │   KV: kv_cache_manager.py, block_pool.py, kv_cache_coordinator.py
  ▼
Worker process(es) — one per GPU rank; model execution
      vllm/v1/worker/gpu_worker.py, gpu/model_runner.py,
      gpu/input_batch.py, block_table.py, cudagraph_utils.py
      Attention: vllm/v1/attention/backends/ (30+ backends)
      Compilation: vllm/compilation/ (torch.compile, CUDA graphs, passes)
```

Separating the API/frontend, the scheduler (EngineCore), and the GPU workers
into different processes is itself a speed decision. Tokenization,
detokenization, HTTP handling, and Python-level request bookkeeping are CPU
work that would otherwise steal time from the GPU loop or block on the GIL in
the same process as kernel launches. By moving scheduling into its own
process and communicating over ZeroMQ sockets (`core_client.py` uses
`zmq.ROUTER`/`zmq.PULL` sockets and `zmq.asyncio`; `coordinator.py` fans work
out to multiple EngineCores for data parallelism), vLLM lets the CPU prepare
the next step while the GPU is still executing the current one, and lets a
crashed or slow frontend never stall the engine. Serialization across the
boundary uses `msgspec` (imported in `vllm/v1/engine/core.py`), a fast
msgpack-family serializer chosen over pickle/JSON for the hot request/output
path. Two smaller startup-hygiene details belong in the same picture: the
engine freezes the garbage-collector heap after startup (`freeze_gc_heap`
from `vllm/utils/gc_utils.py`, imported by `core.py`) so GC pauses do not
land in the scheduling loop, and `vllm download-kernels` fetches precompiled
kernels so users need not compile the native tree to get the fast paths.

The `vllm/v1/` tree is the current engine; there is no parallel `vllm/v0/`
engine tree of comparable standing at this HEAD — V1 *is* the engine. V1's
design departures, visible from the code layout alone, are: a clean
scheduler/worker split with a typed `SchedulerOutput` contract
(`vllm/v1/core/sched/output.py` — `NewRequestData`, `CachedRequestData`,
`SchedulerOutput`); a unified KV-cache manager that treats full attention,
sliding-window, Mamba/state-space, and chunked-local attention as different
*kinds* behind one coordinator; a persistent, block-table-driven GPU input
batch (`gpu/input_batch.py`, `block_table.py`) instead of rebuilding per-step
Python structures; and speculative decoding, structured output, and KV
transfer as first-class scheduler inputs rather than bolt-ons (all three are
imported directly by `scheduler.py`). The request lifecycle is: frontend
tokenizes and admits → EngineCore request → `Scheduler.schedule()` produces a
token-budgeted `SchedulerOutput` → worker model runner executes one forward
pass → sampler produces tokens → outputs return over ZMQ → output processor
incrementally detokenizes and streams → scheduler checks stop conditions
(`sched/utils.py :: check_stop`) and frees or retains KV blocks.

## 2. Attention backends: a zoo behind one interface

Attention is the memory-bound heart of decoding: every generated token
re-reads the entire key/value history. vLLM's answer is not one kernel but a
*backend abstraction* — a single `AttentionBackend`/`AttentionImpl` contract
(`vllm/v1/attention/backend.py`) with dozens of interchangeable
implementations, selected per model, per hardware, and per attention kind.
The scheduler and model runner never call a kernel directly; they build
*attention metadata* (block tables, sequence lengths, slot mappings) once per
step and hand it to whichever backend the registry chose.

`vllm/v1/attention/backends/registry.py` defines `AttentionBackendEnum` (with
a custom metaclass `_AttentionBackendEnumMeta` purely to produce better error
messages) and a parallel `MambaAttentionBackendEnum`. Each enum member lazily
resolves to its backend class via `get_class()`. Lazy resolution matters for
speed of *startup*: importing FlashInfer, ROCm AITER, and every vendor stack
eagerly would cost seconds and fail on machines lacking those libraries; the
enum defers the import until the backend is actually selected. Selection
inputs include GPU architecture, head size, KV dtype (including FP8 KV),
sliding-window use, and whether the layer is full attention, MLA, linear
attention, or a state-space layer.

The backends present in this tree (all under `vllm/v1/attention/backends/`):

- **FlashAttention** — `flash_attn.py :: FlashAttentionBackend` (class at
  line 414). The default high-performance path on NVIDIA: fused attention
  that tiles QK^T/softmax/PV in SRAM and never materializes the score matrix
  in HBM. `fa_utils.py` holds shared helpers; `vllm/vllm_flash_attn/` is the
  vendored FlashAttention package.
- **FlashInfer** — `flashinfer.py :: FlashInferBackend` (line 703), plus
  `flashinfer_ts.py :: FlashInferTSBackend` and `CakeBackend(FlashInferBackend)`
  (line 917). FlashInfer brings its own paged-KV kernels and, importantly, a
  *plan/run* split: expensive scheduling of the attention work (which blocks,
  which splits) is computed once in a plan phase and reused.
- **Triton attention** — `triton_attn.py :: TritonAttentionBackend` (line
  312): a portable paged-attention kernel written in Triton, the fallback
  that runs almost anywhere and the base for several derivatives
  (`triton_attn_diffkv.py`, `rocm_rdna_attn.py :: RocmRdnaAttentionBackend`).
- **ROCm family** — `rocm_attn.py :: RocmAttentionBackend`,
  `rocm_aiter_fa.py :: AiterFlashAttentionBackend` (AMD's AITER fused
  kernels), `rocm_aiter_unified_attn.py`, `rocm_segmented_attn.py`,
  `rocm_octave_attn.py`, `rocm_rdna_attn.py`. AMD gets first-class,
  separately tuned kernels rather than a portability shim — the ROCm AITER
  and RDNA paths are the vLLM evidence most relevant to a HIP engine like
  Ugla (Volume 12).
- **MLA** — an entire subpackage `backends/mla/` with prefill and decode
  separated: prefill implementations under `mla/prefill/` (FlashAttention,
  FlashInfer, AITER, TRTLLM ragged, CPU SDPA, and a `selector.py`/`registry.py`
  that picks among them) and decode kernels including `flashmla.py`,
  `cutlass_mla.py`, `flashinfer_mla.py`, sparse variants
  (`flashmla_sparse.py`, `flashinfer_mla_sparse*.py`, including SM90/SM120
  sparse kernels), `indexer.py` for the lightning-indexer top-k sparse
  selection, and ROCm AITER MLA. MLA compresses KV into a low-rank latent, so
  the win is twofold — far less KV memory per token and far less decode
  bandwidth — but it demands these specialized kernels to realize.
- **Hybrid / non-standard kinds** — `composite.py :: CompositeAttentionBackend`
  (line 367; a backend that dispatches different layers to different
  sub-backends — the mechanism behind hybrid models mixing full attention
  with sliding-window or linear layers), `gdn_attn.py :: GDNAttentionBackend`,
  `linear_attn.py :: LinearAttentionBackend` and
  `BailingLinearAttentionBackend`, `mamba2_attn.py :: Mamba2AttentionBackend`
  (line 95), and further backends for sparse/hierarchical attention
  (`vllm/v1/hisparse/`).

The pattern to carry away is not any single kernel; it is that *attention
kind* is a per-layer, registry-resolved property, and the metadata contract
(block tables, slot mappings) is the stable interface every kernel is written
against. NInfer and Strata both hard-wire their attention families per model
program/geometry; vLLM pays an abstraction tax per step (metadata building)
to buy a 200-model, multi-vendor matrix. Volume 04 compares the kernels
themselves.

## 3. KV cache: PagedAttention, block pool, prefix caching, hybrid management

A transformer's KV cache grows by one key/value pair per layer per token.
Naively reserving a contiguous, max-length region per request wastes most of
GPU memory on fragmentation and unused reservation — memory that could have
held more concurrent requests. PagedAttention, vLLM's founding technique,
borrows the operating-system virtual-memory playbook: split the cache into
fixed-size **blocks** (pages), allocate blocks on demand, and give each
request a **block table** translating its logical token positions to physical
blocks. Requests grow one block at a time; freed blocks return to a shared
pool instantly; identical prefixes can literally share physical blocks.

The components (all in `vllm/v1/core/`):

- **`block_pool.py :: BlockPool`** — owns all physical blocks. Free blocks
  live in a free queue; blocks that hold cacheable content are retained for
  prefix reuse and evicted least-recently-used-first when the pool needs
  space. A block carries a reference count and, when caching is on, a block
  hash; a block is only truly recycled when its refcount reaches zero *and*
  it is chosen for eviction.
- **`kv_cache_manager.py :: KVCacheManager`** — the scheduler-facing API:
  given a request and a number of tokens, find cached blocks, allocate new
  ones, free them on finish/preemption, and report how many tokens were
  served from cache. Returns `KVCacheBlocks` groupings.
- **`kv_cache_coordinator.py`** — coordinates allocation across multiple KV
  cache *groups* so a request gets a consistent allocation across all layer
  kinds at once, and a cache hit in one group is reconciled with the others.
- **`single_type_kv_cache_manager.py`** — per-kind managers:
  `FullAttentionManager` for ordinary attention, `MambaManager` for
  state-space state, and managers for sliding-window and chunked-local
  attention (`get_kv_cache_kind` classifies layers). Each kind knows its own
  block semantics: a sliding-window manager can drop blocks that have fallen
  out of the window; a Mamba manager treats state as a fixed-size object
  rather than a growing token sequence.
- **`kv_cache_utils.py`** — block hashing (`BlockHash`, the
  `hash_request_tokens` family, `get_request_block_hasher`,
  `init_none_hash`), block-size resolution (`resolve_kv_cache_block_sizes`),
  and capacity accounting (`update_kv_cache_capacity`). Hashing begins in the
  frontend (`frontend_block_hashes`, imported by `vllm/v1/engine/core.py`) so
  cache lookup is ready when the scheduler runs.
- **`kv_cache_config_builder.py` / `kv_cache_planning.py`** — startup
  planning: `get_kv_cache_configs`, `get_global_kv_cache_groups`,
  `resolve_mamba_block_size`, `generate_scheduler_kv_cache_config` — where
  the profiled memory budget (§9) becomes a concrete number of blocks per
  group.
- **`kv_cache_interface.py`** — the spec language: `KVCacheConfig` and
  per-layer cache specs (full attention, sliding window, MLA, Mamba), plus
  helpers like `get_reusable_prefix_length`.

**Prefix caching.** With prefix caching enabled, each full block's content is
identified by a hash chained from the previous block's hash and the block's
token ids (plus, where relevant, extra keys such as LoRA identity or
multimodal hashes — the hasher is constructed per request via
`get_request_block_hasher`). Chaining means two requests share a block only
if their *entire prefix* matches, which is exactly the correctness condition
for reusing KV. On arrival, the manager walks the request's blocks, looking
each hash up in the pool's hash-to-block map. The longest matching prefix is
*touched* (refcount incremented, LRU refreshed) and the request is scheduled
with `num_computed_tokens` already advanced past the cached prefix — prefill
work for those tokens simply never happens. This is why system prompts,
few-shot scaffolds, and multi-turn conversations are so cheap on vLLM: turn
two of a chat reuses turn one's entire KV. Eviction is LRU over unreferenced
cached blocks only; a block in use by any running request is untouchable.
When a cached block is evicted, its hash mapping is removed so no later
lookup can resurrect stale content. The scheduler also applies *hit-length
alignment* (`resolve_cache_hit_alignment_tokens`) so partial-block and
per-kind constraints (Mamba checkpoints, window boundaries) round the
reusable prefix to a legal boundary.

**Layout.** `vllm/v1/kv_cache_layout.py` and
`backends/utils.py :: resolve_kv_cache_layout` decide the physical tensor
layout (how K and V for a block are arranged — interleaved vs split,
head-major vs block-major) that the chosen backend's kernels expect. Layout
is a startup decision, not per-step: the whole pool is allocated in the
layout the backend wants, so kernels read with their preferred stride pattern
and no transposes occur in the hot loop. MLA models store the compressed
latent instead of separate full K/V — the single largest KV memory reduction
available for those architectures.

**Hybrid groups.** Modern models mix layer kinds: full attention next to
sliding-window attention next to Mamba. vLLM's answer is **KV cache groups**:
layers with identical cache specs share a group; each group gets its own
block size, block count, and single-type manager; the coordinator allocates
and frees across groups atomically from the scheduler's point of view. Memory
is divided between groups at planning time in proportion to their per-token
footprint, so a model that is 3/4 window layers does not waste
full-attention-sized allocations on them. Compare NInfer's single record
pool (Volume 01, §4.1): both solve "many state kinds, one memory", NInfer by
record classes inside one pool with generational handles, vLLM by typed
groups over one block pool with refcounts. Volume 05 develops the comparison.

**Offloading and transfer.** Two generations coexist: `vllm/v1/kv_offload/` —
a tiered offload subsystem with its own `ARCHITECTURE.md`, CPU and filesystem
tiers (`cpu/`, `fs/`, `tiering/`, `file_mapper.py`, `async_lookup.py`) — and
`vllm/v1/simple_kv_offload/` — a simpler manager with `copy_backend.py`,
`disk_backend.py`, `host_buffer.py`, `cuda_mem_ops.py`. Lookups are
asynchronous (`async_lookup.py`) so offload checks do not stall scheduling.
Cross-engine KV transfer for disaggregated prefill lives in
`vllm/distributed/kv_transfer/` (§8).

Why it is fast: on-demand block allocation pushes KV memory waste toward zero
(only the last, partially filled block per request is slack), which converts
directly into larger batches and higher throughput; prefix hits share
physical blocks by refcount, not by copying bytes; a cache hit removes both
the compute *and* the memory writes for the hit prefix; and sliding-window
groups cap per-request footprint regardless of nominal context length. Block
size trades lookup granularity and metadata size against internal
fragmentation; hybrid planning may use different sizes per group, with a
separate coarser `hash_block_size` for prefix hashing (the `Scheduler`
constructor takes both).

## 4. Scheduling and continuous batching

Static batching waits for every request in a batch to finish before starting
new ones — the GPU idles while long requests straggle. **Continuous
(iteration-level) batching** re-forms the batch at *every token step*:
finished requests leave immediately, waiting requests join immediately, and
the unit of scheduling is the token budget, not the request. vLLM's V1
scheduler is a token-budget scheduler: each step it decides, under several
simultaneous budgets, exactly which requests advance and by how many tokens.

`vllm/v1/core/sched/scheduler.py :: Scheduler` (implements
`SchedulerInterface` from `sched/interface.py`). Its constructor wiring alone
reveals the subsystem's breadth: it receives the `KVCacheManager`, a
`StructuredOutputManager`, the multimodal registry and budget, encoder cache
managers, KV-connector factories, and EC (encoder) transfer connectors.
Scheduling is therefore not "pick requests" — it is a joint allocation of
token budget, KV blocks, encoder cache, grammar state, and transfer state,
done in one pass so the worker never receives an infeasible step. Around it:
`sched/request_queue.py` (`RequestQueue`, `SchedulingPolicy`,
`create_request_queue` — arrival-order FCFS by default, priority policies
plug in); `sched/output.py` (`SchedulerOutput`, `NewRequestData`,
`CachedRequestData` — running requests are sent as *cached deltas*, only what
changed, an IPC and CPU saving that grows with batch size);
`sched/utils.py :: check_stop`; `sched/prefill_utils.py ::
WaitingPrefillEstimator` (estimates waiting-prefill cost so admission can
weigh queueing delay); `sched/dp_prefill_hold.py :: PrefillHold` and
`sched/pp_utils.py :: PPMicrobatchCap` (data-parallel prefill balancing and
pipeline-parallel microbatch caps); `sched/async_scheduler.py`; and
specialized schedulers for prefix-LM and diffusion models behind the same
interface.

**Token budgeting and chunked prefill.** Each step starts with a budget:
maximum tokens per step (`max_num_batched_tokens`), maximum sequences, and
per-request caps. The scheduler walks running requests first (decode must
never starve — a stalled decode is user-visible latency), granting each its
needed tokens, then spends the *remaining* budget on waiting requests'
prefills. **Chunked prefill** is the consequence: a 32k-token prompt need not
monopolize a step; it can be admitted for, say, 2,048 tokens per step across
many steps, interleaved with decodes. Long-prompt latency stops poisoning
short-request latency, and the GPU sees a steady, well-shaped workload
instead of alternating prefill spikes and decode trickles. A request
mid-prefill carries `num_computed_tokens`; the KV manager allocates blocks
incrementally as chunks advance, and prefix-cache hits shrink the remaining
prefill before chunking even begins.

**Preemption.** When KV blocks run out mid-decode, the scheduler preempts the
lowest-priority running request: its blocks are freed and it returns to the
waiting queue to be **recomputed** later. V1's policy is recompute rather
than swap — with prefix caching and fast prefill, recomputation is typically
cheaper than swapping gigabytes to CPU and back, and it keeps the worker free
of a swap code path. Preemption is by whole request, never partial, which
keeps block accounting simple and deadlock-free: allocation is all-or-nothing
per scheduling decision, so the scheduler can always make progress with at
least one request. (NInfer's restore-vs-replay cost model, Volume 01 §4.5, is
the richer version of this decision; Strata avoids the problem by serving
one conversation. Volume 07 compares all three.)

**Async scheduling.** `sched/async_scheduler.py` plus the EngineCore busy loop
implement the overlap: while the GPU executes step *N*, the CPU schedules
step *N+1* and processes step *N−1*'s outputs. The scheduler therefore works
one step *ahead* of known sampling results, speculatively assuming the common
case (that running requests continue). This hides the entire Python
scheduling cost — which at large batch sizes is milliseconds — behind GPU
execution. Microbatching support (`vllm/v1/worker/ubatching.py`,
`gpu/ubatch_utils.py`) goes further for pipeline/data-parallel setups: a step
can be split into microbatches so communication and compute overlap within
the step.

**Structured-output interplay.** Grammar-constrained generation needs a
bitmask over the vocabulary applied at sampling time, and compiling that mask
is CPU work that can stall a step. The `StructuredOutputManager`
(`vllm/v1/structured_output/`, backends `backend_xgrammar.py` /
`backend_guidance.py`) is driven *by the scheduler*: grammar compilation
happens ahead, for waiting requests, off the critical path; the scheduler
includes grammar work in its output (`GrammarOutput` in `sched/output.py`)
only when ready, and requests whose grammars are not yet compiled can be held
without blocking unconstrained requests. The scheduler is likewise spec-aware:
it imports `build_dynamic_sd_schedule_lookup`
(`vllm/v1/spec_decode/dynamic/utils.py`) and carries
`RequestSpecDecodeMetrics`; draft tokens inflate a request's token grant for
a step, and accepted/rejected outcomes feed back into `num_computed_tokens`
accounting.

Parameters that matter: `max_num_batched_tokens` (the master token budget —
raise for throughput, lower for latency), `max_num_seqs`, chunked-prefill
enablement and chunk size (derived from the token budget), preemption mode,
scheduling policy, async-scheduling enablement. Encoder/multimodal work has
its own budget (`MultiModalBudget`) so image encoding cannot silently consume
the text token budget.

## 5. Speculative decoding

Autoregressive decode produces one token per full model forward pass, yet
most forward passes are bandwidth-bound: the GPU spends its time *reading
weights*, not computing. Speculative decoding exploits that headroom: a cheap
drafter proposes *k* future tokens; the target model verifies all *k* in a
single forward pass (the pass costs barely more than one token's, because
weight reads dominate); accepted tokens are kept, the first mismatch is
corrected from the target's own distribution, and generation continues.
Correct rejection sampling guarantees the output distribution is *identical*
to non-speculative sampling — a pure speed technique with no quality trade.

Speculation is a worker-side subsystem with scheduler cooperation:
`vllm/v1/worker/gpu/spec_decode/` (the implementation zoo, including
per-method `speculator.py` variants, `draft_logits.py`,
`extract_hidden_states.py`, `acceptance_estimator.py`,
`adaptive_verification.py`) and `vllm/v1/spec_decode/` (scheduler-side
support: `metrics.py :: SpecDecodingStats`, `dynamic/` with
`dynamic/utils.py :: build_dynamic_sd_schedule_lookup`).

Methods present:

- **EAGLE / EAGLE-3** — `spec_decode/eagle/speculator.py` with
  `eagle/eagle3_utils.py`: a small draft head that consumes the target
  model's hidden states and predicts future tokens autoregressively at a
  fraction of target cost. EAGLE-3's use of multi-layer features raises
  acceptance rates, which is the whole game: expected tokens per step is a
  geometric function of per-token acceptance probability.
- **MTP** — models with native multi-token-prediction heads (e.g.
  DeepSeek-style) reuse the model's own prediction heads as the drafter
  (model-side support e.g. `vllm/models/deepseek_v4/common/spec_decode.py`).
- **Draft-model speculation** — `spec_decode/autoregressive/speculator.py`: a
  separate small model drafts; the target verifies. Simple, general, costs
  extra memory for the draft weights.
- **N-gram / prompt-lookup** — drafting by matching the recent token sequence
  against the prompt/context and proposing the continuation that followed
  last time. Zero model cost; excellent on repetitive, retrieval-like, and
  code-editing workloads.
- **Suffix decoding** — suffix-match drafting (named in the upstream feature
  list in `README.md`: "n-gram, suffix, EAGLE, DFlash").
- **DFlash and a research frontier** — `spec_decode/dflash/`, `dflash2/`,
  `dfly/`, `dspark/`, `dspine/`, `gemma4/` speculators: this tree carries
  multiple experimental draft architectures, each with its own
  `config.py`/`speculator.py` and CUDA-graph utilities (`dflash/cudagraph.py`,
  `autoregressive/cudagraph_utils.py`). Their presence shows speculation is
  treated as a pluggable draft-policy slot, not a single algorithm.
- **Dynamic speculation** — `vllm/v1/spec_decode/dynamic/`: the number of
  draft tokens is not fixed; a schedule lookup adapts speculation length to
  observed conditions (batch size, acceptance history), because speculation
  that wins at batch 1 (latency-bound) can *lose* at batch 256
  (compute-bound, verification tokens crowd out real work).
  `acceptance_estimator.py` and `adaptive_verification.py` close the loop by
  estimating acceptance online. This is vLLM's answer to the same problem
  NInfer solves with a fitted cost model (Volume 01, §7): a lookup table
  fitted offline and indexed by conditions, versus a regression fitted at
  startup and updated per retired step. Volume 08 compares the two.

Verification: the target forward pass over the drafted window yields target
logits at every position. Greedy verification accepts the longest prefix
matching the target's argmax and appends the target's next token. Sampling
verification uses the classic rejection rule: accept draft token *x* with
probability min(1, p_target(x)/p_draft(x)); on rejection, sample from the
normalized positive difference of the two distributions. Either way the step
yields between 1 and *k+1* tokens. All of this runs on-GPU in the worker; the
scheduler only sees the resulting accepted-token counts and adjusts each
request's computed-token accounting, including freeing KV blocks written for
rejected draft tokens — draft KV is written into the request's blocks
speculatively and rolled back by token count, not by copying. Draft and
verify passes have their own graph capture utilities so speculation does not
forfeit graph-mode decode speed (§6). Per-step cost rises slightly (longer
forward, draft pass), but tokens per step can rise 2–4× at high acceptance;
the win is largest for single/low-batch latency-sensitive serving and
predictable text, and inverts when the batch already compute-saturates the
GPU or acceptance is low — hence dynamic speculation rather than an
always-on default.

## 6. Compilation, CUDA graphs, and fusion passes

Two different systems hide under "compilation" in vLLM, and keeping them
apart is essential. **torch.compile / Inductor** transforms the model's
PyTorch graph ahead of execution: pattern-matching fusion passes
(`vllm/compilation/passes/` — `pass_manager.py`, `inductor_pass.py`,
`vllm_inductor_pass.py`, `passes/fusion/`) rewrite sequences of primitive ops
into single fused kernels. **CUDA graphs** capture an already-built step's
kernel launches into a replayable graph so per-step CPU launch cost collapses
to one launch. The compile stack lives in `vllm/compilation/` (`backends.py`,
`piecewise_backend.py`, `partition_rules.py`, `caching.py`, `cuda_graph.py`,
`cudagraph_pool.py`, `breakable_cudagraph.py`); the worker side in
`vllm/v1/worker/gpu/cudagraph_utils.py`, `cudagraph_warmup.py`, and
`vllm/v1/worker/encoder_cudagraph.py`.

The graph problem is shape variability: a captured graph is valid for one
batch shape, while serving batch sizes vary every step. vLLM's answer is the
**batch-size ladder plus padding**: graphs are captured at startup for a
ladder of batch sizes; each step is padded to the nearest captured size and
run through that graph. **Piecewise capture** (`piecewise_backend.py`,
`partition_rules.py`) splits the model graph at points that cannot be
captured (attention metadata ops, communication) and captures the capturable
segments, so graph mode survives subsystems that a whole-graph capture would
forfeit. **Breakable CUDA graphs** (`breakable_cudagraph.py`) go further for
the segments that must occasionally break out. Graph memory is pooled across
graphs (`cudagraph_pool.py`) rather than each captured batch size holding a
private pool. And **compile caching** (`compilation/caching.py`) keys
compiled artifacts by model/config on disk, so restarts skip the
minutes-long compile and capture-warmup path; `monitor.py` and `counter.py`
track compilation events for observability.

The fusion passes attack memory traffic, not launch count. Each fusion
removes one full read+write round trip of an intermediate activation through
HBM and one kernel launch. Norm+quant is the canonical example: layernorm
reads X, writes normalized X; quant reads it, writes FP8. Fused, X is read
once, normalized in registers, quantized, written once — half the traffic on
one of the most frequent op pairs in the network, repeated every layer, every
step. The fusion directory (`vllm/model_executor/layers/fusion/`) holds the
hand-written counterparts: `fused_act_quant.py`, `act_nvfp4_quant.py`,
`relu2_fp8_quant.py`, `quant_activation.py` — the activation function and the
quantize step become one kernel, so the intermediate tensor is neither
written nor re-read. Allreduce+RMSNorm fuses the norm into the communication
epilogue (the communication result feeds the norm without a round trip to
memory), and sequence-parallel-aware variants shard the norm regions between
TP communication points. `passes/ir/` and the `vllm/ir/` tree show a small
internal IR used to express these rewrites safely.

The custom-op discipline is what lets a compiled graph and hand-written
kernels coexist: Python-visible custom ops (`vllm/_custom_ops.py`) give
torch.compile a stable, opaque op boundary — Inductor does not try to
decompose a Marlin GEMM or a paged-attention call, and the fusion passes
pattern-match *around* them. Dynamic shapes fight graphs; the ladder +
padding + piecewise capture is the negotiated settlement. Compilation is
config-sensitive (mode, level, pass enablement in `vllm/config/`), and
changing model, parallelism, or quantization invalidates the cache key by
design. Volume 09 compares this compiler-mediated fusion with NInfer's and
Strata's authored fusion: same traffic arithmetic, three different places
where the fusion decision lives — a compile pass, an operator library, and a
kernel inventory.

## 7. Quantization

Decode is bandwidth-bound: tokens per second ≈ memory bandwidth ÷ bytes read
per token, and weights dominate those bytes. Storing weights at 8, 4, or
fewer bits — and dequantizing on the fly inside the GEMM kernel — therefore
buys near-proportional decode speed, and halves/quarters the memory available
for KV cache as a second-order win. vLLM treats quantization as a *layer-level
method system* (`vllm/model_executor/layers/quantization/`): each linear
layer's weights are wrapped by a quant method that owns storage format,
scales, and the kernel call.

- **`fp8.py`** — FP8 (E4M3) weight/activation quantization: per-tensor or
  block-wise scales, FP8 GEMM via CUTLASS/DeepGEMM-class kernels, the natural
  partner for Hopper/Blackwell tensor cores. `fbgemm_fp8.py`,
  `input_quant_fp8.py`, and `modelopt*.py` (NVIDIA ModelOpt checkpoints,
  including `modelopt_block_quant.py`) cover the FP8 ecosystem.
- **`kv_cache.py`** — FP8 **KV cache** quantization: K/V stored in FP8 with
  per-layer scales, halving KV bytes and doubling effective cache capacity /
  decode batch, at a small attention-side dequant cost inside the kernels
  that support it.
- **AWQ** (`auto_awq.py`, plus `awq_triton.py`) — activation-aware 4-bit
  weight quantization with per-group scales; salient channels are scaled up
  before rounding so 4-bit error lands where it hurts least.
- **GPTQ** (`auto_gptq.py`) — Hessian-aware one-shot 4/8-bit quantization.
  Both AWQ and GPTQ checkpoints are typically executed through **Marlin**.
- **Marlin kernels** — `csrc/quantization/marlin/` plus `machete/` (its
  successor for newer architectures) and `cutlass_w4a8/`, `w8a8/`, `gptq/`,
  `awq/`, `fp4/`: Marlin's trick is a weight *repacking* at load time into
  the exact interleaved layout the kernel's tensor-core pipeline wants, so
  dequantization (INT4→FP16 via fast integer-to-float tricks and LOP3 bit
  manipulation) hides inside the GEMM's inner loop with no separate dequant
  pass and no extra memory traffic.
- **compressed-tensors** (`quantization/compressed_tensors/`) — the
  format-agnostic framework path: a checkpoint declares its scheme (W8A8,
  W4A16, W4A8, FP8, NVFP4, MX formats…) and vLLM maps each layer to the
  matching kernel. This is where most new schemes land first.
- **The long tail** — `mxfp4.py` (microscaling FP4 with shared exponent
  blocks), `w4afp8.py` (4-bit weights, FP8 activations), `experts_int8.py`
  (INT8 MoE experts), `moe_wna16.py` (weight-only N-bit for MoE),
  `torchao.py`, `quark/` (AMD Quark), `inc/` (Intel Neural Compressor),
  `humming.py`, `turboquant/` (aggressive KV quantization, paired with the
  TurboQuant attention backend), GGUF support (named in `README.md`), and an
  `online/` directory for runtime (on-the-fly) quantization of unquantized
  checkpoints.

The recurring pattern is *never materialize the dequantized weight*.
Weight-only schemes dequantize registers inside the GEMM; weight+activation
schemes quantize activations with a fused preceding op (§6). MoE models
quantize per-expert (`experts_int8.py`, `moe_wna16.py`, and the fused-MoE
method system, §8) — FP8 block-quant experts are the DeepSeek-class standard.
Quantization costs are deliberately paid once, at load: weight repacking for
Marlin layout, scale reordering, shard-and-pack for tensor parallelism
(quantized weights are sharded *in their packed format* where the scheme
allows), and Hadamard rotation support (`input_hadamard.py`) for
rotation-based schemes that smooth activation outliers before quantization.
Group size is typically 128 for weight-only schemes; FP8 scaling is
per-tensor vs per-channel vs block-wise (e.g. 128×128); accuracy is a
checkpoint property the engine cannot verify at runtime — the engine's job
is faithful, fast execution of the declared scheme. Volume 06 compares this
method-system with NInfer's conversion-time format zoo and Strata's
pack-driven pluralism.

## 8. Parallelism, fused MoE, loading, and transfer

### 8.1 Parallel dimensions

When one GPU cannot hold the model, or one GPU's compute cannot meet the
latency target, work must split across devices — and every split buys
capacity at the price of communication. vLLM's stack
(`vllm/distributed/parallel_state.py`, `communication_op.py`,
`device_communicators/`) is engineered to pay that price in overlapped,
fused, or reduced form wherever possible.

- **Tensor parallelism (TP):** each linear layer is sharded — column-parallel
  for QKV/gate/up projections (each rank computes a slice, no communication),
  row-parallel for output/down projections (each rank computes a partial sum,
  one allreduce finishes). Embeddings are vocab-parallel
  (`vocab_parallel_embedding.py`). Per transformer layer the cost is two
  allreduces; the win is that weights *and* KV per rank shrink by the TP
  degree.
- **Pipeline parallelism (PP):** layers staged across ranks; microbatches
  flow through the pipeline so all stages stay busy
  (`sched/pp_utils.py :: PPMicrobatchCap` caps in-flight microbatches;
  `vllm/distributed/pp_transport/` carries inter-stage activations). PP adds
  capacity with minimal communication at the cost of pipeline bubbles, which
  microbatching shrinks.
- **Data parallelism (DP):** whole engine replicas behind the coordinator;
  for MoE models DP is commonly applied to the attention part while experts
  use EP. DP coordination includes prefill-load balancing (`dp_prefill_hold.py`).
- **Expert parallelism (EP):** experts distributed across ranks; tokens are
  dispatched to the ranks owning their chosen experts (all-to-all), computed,
  and combined back. `vllm/distributed/elastic_ep/` and `eplb/`
  (expert-parallel load balancing) handle the reality that expert popularity
  is skewed and dynamic: EPLB replicates hot experts and rebalances
  placement; `vllm/v1/worker/gpu/eplb_utils.py` and
  `fused_moe/eep_reconfigure.py` carry the runtime side.
- **Context/sequence parallelism:** long contexts split the *sequence* across
  ranks for prefill (the PCP machinery in `vllm/v1/worker/gpu/pcp_manager.py`,
  `cp_utils.py`), so a 1M-token prompt's prefill parallelizes instead of
  serializing on one rank.
- **Sequence parallelism (compile-level):** the fusion passes can shard the
  norm/dropout regions along the sequence dimension between TP communication
  points, reducing allreduce volume.

Communication discipline: custom allreduce kernels use one-shot, kernel-fused
reductions for the small message sizes typical of decode, where NCCL launch
overhead and latency dominate; large transfers still ride NCCL/RCCL.
Communication is overlapped — microbatching, DP prefill holding, and async
scheduling all exist to ensure an allreduce or all-to-all is in flight while
independent compute proceeds.

### 8.2 Fused MoE

A naive MoE layer is a routing softmax, a gather, dozens of small per-expert
GEMMs, a scatter, and a weighted sum — death by small kernels and memory
shuffles. The fused MoE system (`vllm/model_executor/layers/fused_moe/`)
collapses it: `layer.py` (the MoE layer); `router/` (top-k gating, including
grouped top-k for DeepSeek-style routing and bias-corrected variants);
`moe_align_block_size.py` (tokens are **sorted/permuted by expert** and padded
to kernel block boundaries so each expert's tokens form one dense GEMM);
`prepare_finalize/` and `prepare_megamoe.py` (dispatch/combine stages,
including EP all-to-all variants); `experts/` (the expert GEMM
implementations — Triton, CUTLASS, DeepGEMM `deep_gemm_mega_moe.py`,
FlashInfer `flashinfer_moe_ep.py`, ROCm FlyDSL `fused_flydsl_moe.py`);
`topk_weight_and_reduce.py` (the weighted combine fused into the output
stage); `moe_permute_unpermute.py`, `moe_output.py` (permutation bookkeeping
kept on-GPU). The modular method system (`fused_moe_modular_method.py`,
`fused_moe_method_base.py`, `oracle/` for backend selection) mirrors the
attention-backend pattern: routing/prepare/GEMM/finalize are composable
stages chosen per hardware and quantization scheme. Block alignment and token
sorting make per-expert GEMM sizes visible and schedulable (within-step
efficiency); EPLB attacks imbalance at placement level (across-step hot
experts). Both are needed.

TP trades two small allreduces per layer for an N-way split of the
bandwidth-bound weight reads — in decode, usually a straight win until
allreduce latency dominates (hence fused one-shot allreduce). Fused MoE
converts O(experts) small GEMMs into one grouped GEMM with tensor-core-friendly
shapes, and the permute is a single gather/scatter rather than per-expert
kernel traffic. EP + EPLB keep the all-to-all balanced so the slowest rank
does not set the step time.

### 8.3 Weight loading

Time-to-first-token starts at process launch. A 70B model is ~140 GB in FP16;
reading it naively through Python, tensor by tensor, can take longer than the
serving session's first minutes of work. The loader system
(`vllm/model_executor/model_loader/`) is built to stream weights from disk to
GPU with the disk, not the CPU, as the bottleneck:

- **`default_loader.py :: DefaultModelLoader`** — enumerates safetensors
  shards, memory-maps them, and copies each tensor through the model's
  weight-processing functions (which fuse, shard for TP, transpose, and
  repack for quantized kernels as they load — loading *is* the one-time
  transform stage for Marlin packing and FP8 scale handling).
- **`runai_streamer_loader.py :: RunaiModelStreamerLoader`** — streams
  weights with the RunAI streamer: multi-threaded, S3/direct-read aware
  loading designed to saturate storage bandwidth and overlap reads with GPU
  copies.
- **`sharded_state_loader.py :: ShardedStateLoader`** — loads a checkpoint
  already saved in per-rank sharded form, so TP workers read only their own
  shard.
- **`tensorizer_loader.py :: TensorizerLoader`** — serialized tensor streams
  optimized for fast deserialization, including from remote storage.
- **`ipc_weight_cache_loader.py :: IpcWeightCacheLoader`** — weights from an
  inter-process shared cache: a second engine on the same machine need not
  re-read disk at all.
- **`modelexpress_loader.py :: ModelExpressModelLoader`**, `dummy_loader.py`
  (profiling/sizing without real weights), `weight_utils.py`,
  `weight_tying.py`, `checkpoint_weight_patch.py`, `weight_checksum.py`, and
  a `reload/` subpackage for in-place weight reloading (RL training loops
  update weights without restarting the engine; see also
  `vllm/distributed/weight_transfer/`).

**Explicit absence:** there is **no fastsafetensors loader class** in this
directory at this HEAD (verified by full directory listing); the fast paths
present are the mmap-based default loader, RunAI streamer, sharded-state,
and tensorizer loaders. The mechanics that matter: safetensors + mmap lets
the loader issue direct, page-cache-assisted reads and slice tensors without
a parse pass; copies to GPU use pinned staging where the path benefits;
**shard during load, not after** — TP sharding is applied by the
weight-processing hooks *as tensors arrive*, so peak memory during load is
the sharded size, not the full model, and no post-load redistribution pass
exists; and the `load_format` registry (`model_loader/__init__.py`) resolves
auto/safetensors/pt/gguf/tensorizer/runai_streamer/sharded_state so new fast
formats plug in without touching model code.

### 8.4 Runtime transfer and disaggregation

Per-step inputs (token ids, positions) are tiny but latency-critical; the GPU
runner keeps them in preallocated pinned buffers and copies asynchronously on
the compute stream's schedule, and the persistent input batch means most
per-step "transfer" is a small in-place update, not a fresh allocation+copy.
Frontend↔EngineCore traffic rides ZeroMQ with `msgspec` serialization —
binary, zero-copy-friendly framing instead of HTTP/JSON anywhere near the hot
path; the OpenAI HTTP layer exists only at the outer edge. Tokens flow back
as small incremental messages; the output processor detokenizes incrementally
so first-token latency is not gated on full-response assembly.

`vllm/distributed/kv_transfer/` implements the **KV connector** abstraction
(`kv_connector/v1/` — `KVConnectorBase_V1`, `KVConnectorRole`, factory in
`kv_connector/factory.py`): a prefill instance computes KV for a prompt and
ships the blocks to a decode instance, which starts generating without
recomputing prefill. The scheduler is connector-aware (it imports
`KVConnectorFactory` and tracks connector block state in `SchedulerOutput`).
Backends include NIXL-based transfer (`vllm/distributed/nixl_utils.py`,
`mooncake_store.py` for a distributed KV store). The speed logic: prefill is
compute-bound and bursty, decode is bandwidth-bound and steady — separating
them lets each pool be sized, batched, and scheduled for its own regime, and
neither phase's tail latency contaminates the other. `ec_transfer/` does the
same for multimodal encoder outputs, and `kv_checksum/` guards transferred
blocks' integrity.

## 9. Memory management

On a serving GPU: `weights + activations/workspace + KV cache ≤ HBM`. Weights
are fixed by the model; everything else is a policy decision. vLLM's policy
is aggressive: give the KV cache essentially everything that is not weights
or a safety reserve, because KV capacity *is* concurrency, and concurrency is
throughput.

At startup the worker (`vllm/v1/worker/gpu_worker.py`, planning in
`startup_plan.py` and `workspace.py`) loads the model, runs a profiling pass
to measure peak activation/workspace memory, and computes the KV budget from
the configured **`gpu_memory_utilization`** fraction of total device memory.
A **watermark** reserve (a small fraction held back) prevents the block pool
from consuming the last bytes needed by transient allocations — the
difference between a server that runs at 99% for weeks and one that OOMs on
an unusual step. The measured budget flows into KV planning
(`kv_cache_planning.py :: get_kv_cache_configs`, `update_kv_cache_capacity`),
which converts bytes into per-group block counts. Dummy-weight profiling
(`DummyModelLoader`) lets the same sizing run before real weights arrive.

Once startup ends, KV memory is *preallocated* as the block pool's tensors
and never returned to the caching allocator during serving. The per-step hot
loop performs **zero GPU allocations** for KV — allocation is index
bookkeeping in the BlockPool. No allocator jitter, no fragmentation growth
over time, no `cudaMalloc` stalls mid-serving. The same philosophy drives the
persistent input batch and preallocated metadata buffers in the GPU runner.
For the memory vLLM does not preallocate (activations, compile workspaces),
the platform layer configures PyTorch's caching allocator — including
**expandable segments** where supported — so virtual-address space grows
smoothly instead of fragmenting into unusable holes. `vllm/device_allocator/`
carries device-side allocator support including sleep/wake: engines can
release and reclaim GPU memory for co-located training (the RL pattern), and
model sleep/wake offloads weights to CPU and restores them, enabling one GPU
to time-share serving with other work without process restart. Encoder
outputs (images) are cached under their own manager
(`vllm/v1/core/encoder_cache_manager.py :: EncoderCacheManager`) with a
dedicated budget, so a repeated image is encoded once and the scheduler
accounts encoder cache alongside KV so the two cannot overcommit the device
together.

## 10. Sampling, detokenization, structured output, and kernels

**Sampling.** After the final logits, sampling looks trivial and is not:
vocabularies exceed 100k tokens, batches exceed hundreds of requests, and
each request may carry its own temperature, top-p, top-k, min-p, and
penalties. Doing any of this on CPU would force a full logits transfer per
step. `vllm/v1/sample/ops/topk_topp_sampler.py` (+ `topk_topp_triton.py`) is
the fused sampler: top-k/top-p filtering and categorical sampling run in
Triton kernels on-GPU, over the logits in place; only the resulting token ids
(and optionally requested logprobs) cross back to CPU. Penalties are applied
to logits on-GPU from compact per-request state maintained in the persistent
input batch rather than shipping vocab-sized masks per step.
`vllm/v1/worker/gpu/sample/` integrates sampling with the model runner,
including speculative-decoding verification sampling sharing the same
machinery. Logprobs are priced honestly: returning top-k logprobs is cheap;
*prompt* logprobs require a vocab-wide log-softmax over every prompt position
and are kept off the default path (`vllm/v1/engine/logprobs.py`,
`vllm/logprobs.py`).

**Detokenization.** BPE tokenizers make token→text non-compositional (a token
can be half a UTF-8 character). `vllm/v1/engine/detokenizer.py` implements
**incremental detokenization**: per-request state tracks decoded prefix and
pending bytes, each step decodes only the new token(s), holds back incomplete
characters and potential stop-string suffixes, and emits the delta. The
output processor (`output_processor.py`) layers stop handling on top
(`check_stop` closes the loop engine-side), finished requests emit their
final delta and finish reason, and aborted/parallel-sampling fan-out
(`engine/parallel_sampling.py`) is reconciled before anything reaches the
client. All of this runs in the frontend process precisely so its Python cost
never touches the GPU loop.

**Structured output.** Grammar-constrained decoding
(`vllm/v1/structured_output/` — `StructuredOutputManager`,
`backend_xgrammar.py`, `backend_guidance.py`, `backend_outlines.py`) compiles
each request's schema/regex into a state machine whose per-step output is a
vocabulary bitmask applied to logits before sampling. Compilation is
asynchronous and scheduler-driven (§4) so a complex schema never blocks other
requests; the bitmask application is a cheap elementwise GPU op compared to a
step's forward pass; and grammar state advances per accepted token (including
speculative tokens, which must advance/rewind the state machine consistently
with acceptance). The alternative — generating freely and retrying invalid
output — costs whole requests; constrained decoding costs a mask.

**Kernel inventory and autotuning.** Hand-written CUDA/HIP lives in `csrc/`
(attention, quantization — `marlin/`, `machete/`, `gptq/`, `awq/`, `w8a8/`,
`cutlass_w4a8/`, `fp4/`, `fused_kernels/`, `hadamard/` — MoE, RoPE,
layernorm, activation, sampler; exported through `vllm/_custom_ops.py` with
`_aiter_ops.py`, `_cpu_ops.py`, `_xpu_ops.py` platform siblings).
`vllm/kernels/` holds `triton/` (activation, fused pre-FC norms,
sigmoid-gate-multiply, FP8 QKV quantization), `helion/`, and a C++ extension
module. `vllm/model_executor/kernels/` is the kernel *selection* layer:
`linear/` (per-scheme GEMM kernels — FP8 Triton, INT8 Triton, mixed-precision
W4A16 Triton, CUTLASS, DeepGEMM…), `attention/`, `mhc/` — classes that choose
an implementation per shape/dtype/architecture, mirroring the
attention-backend registry pattern at GEMM granularity. Triton kernels ship
multiple configurations (tile sizes, warp counts, pipeline stages) and
autotune per key shape at first use, caching the winner; MoE and GEMM kernels
carry per-shape config tables (`fused_moe/configs/` — JSON configs keyed by
model shape and device, the accumulated result of offline tuning). The
principle is consistent: *measure on the actual hardware and shape, cache the
decision, never re-derive it in the hot loop.* Multi-LoRA batching
(`vllm/lora/`: many adapters in one batch via grouped Triton kernels, with
per-request adapter indices in the input batch — `lora_model_runner_mixin.py`)
and chunked multimodal encoding with an encoder cache reuse the same
scheduler/block machinery rather than forking it. Study limits, stated
plainly: there is no standalone "kernel autotuner service" (autotuning is
in-process Triton/config-table machinery), and the 200+ model definitions
under `vllm/models/` were sampled, not read exhaustively.

## 11. Where the speed comes from — summary

vLLM's speed is organisational before it is numerical. The three-process
split keeps Python, HTTP, tokenization, and detokenization off the GPU loop;
msgspec/ZMQ deltas keep the per-step IPC cost sublinear in batch size; async
scheduling hides the scheduler itself behind the GPU's current step.
PagedAttention converts KV memory from a per-request reservation into a
shared, refcounted, hash-addressed block pool — so memory waste approaches
the last partial block, prefix hits skip prefill entirely by sharing physical
blocks, and hybrid layer kinds each get the block semantics they need under
one coordinator. The token-budget scheduler re-forms the batch every step,
grants decode first, chunks prefill into the remainder, preempts by recompute
under an all-or-nothing allocation rule that cannot deadlock, and treats
grammar compilation, speculative drafts, encoder work, and KV transfer as
budgeted inputs to the same single pass. Compilation removes the remaining
CPU and traffic costs: torch.compile fusion passes halve the traffic of the
most frequent op pairs, CUDA graphs collapse per-step launch cost to O(1)
over a padded batch-size ladder with piecewise capture for the parts that
cannot be captured, and compile caching makes the whole thing a per-deployment
cost instead of a per-process one. Quantization is a per-layer method system
whose kernels never materialize a dequantized weight, and parallelism —
TP/PP/DP/EP with EPLB, fused one-shot allreduce, and a modular fused-MoE —
spends communication only where the bandwidth arithmetic says it wins. Every
layer of that stack is a registry, because the problem vLLM set itself — 200+
models, every vendor's silicon, one engine — cannot be solved any other way.
Ugla's problem is the opposite shape (one architecture family, one vendor,
one machine class), which is exactly why Volume 12 adopts vLLM's
*mechanisms* selectively rather than its organisation wholesale.
