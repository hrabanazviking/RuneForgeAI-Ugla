# 12 — Adoption Ledger for Ugla

This is the volume the rest of the set exists to support. Every significant
technique from NInfer, Strata, and vLLM is mapped onto Ugla's own real
subsystems — named at the base head this set was banked against,
`98097c7c605b0b6148cfdf7fded519ed42e6f689` — with the source evidence, the
target subsystem, an expected gain, a risk, an effort estimate, and a
recommended order. **Every gain figure in this volume is an estimate**,
reasoned from the mechanism and from the source projects' own published
figures where they exist; none is a measurement of Ugla, and none should be
quoted as one. Effort is graded S (days), M (one to two weeks), L (a
campaign phase). Risk grades the chance the change destabilises existing,
proven paths if landed carelessly — not the chance the idea is wrong.

## Ugla's relevant subsystems, as they stand at the base head

- **HIP core** — `src/core/hip/`: graph decode execution
  (`detail/hip_graph_decode_executor.hpp`), dispatch
  (`detail/gemv_dispatcher.hpp`, `detail/dispatch_telemetry.hpp`), BLAS plan
  caching (`detail/hipblaslt_plan_database.hpp`,
  `hipblaslt_plan_database.cpp`, `rocblas_gemm.hpp`), scratch
  (`scratch_arena.cpp/.hpp`), state memory (`state_memory.hpp`,
  `state_page_pool.cpp/.hpp`, `state_region.cpp/.hpp`,
  `state_shared_page.cpp/.hpp`, `state_lendable_range.cpp/.hpp`), KV
  placement (`kv_placement.hpp`), admission (`admission_memory.hpp`,
  `admission_query.hpp`), expert streaming (`expert_stream/store.cpp/.hpp`),
  copies and transfers (`copy_engine.cpp/.hpp`, `transfer_pool.cpp`),
  backing (`committed_backing.cpp/.hpp`, `managed_alloc.hpp`,
  `host_allocations.cpp/.hpp`, `heap_placement.hpp`).
- **Cache layer** — `src/cache/`: `prefix_index.cpp/.hpp`, `token_trie.hpp`,
  `checkpoint.cpp/.hpp`, `retention.cpp/.hpp`, `cost.hpp`, `slot.cpp/.hpp`,
  `ledger.cpp/.hpp`, `identity.cpp/.hpp`, `completion.cpp/.hpp`,
  `disk.cpp/.hpp` + `disk_catalog`, `streaming.cpp/.hpp`, `stream.hpp`,
  `prefetch_cursor.hpp`, `events.hpp`, `adapter.hpp`.
- **Memory accounting** — `src/mem/`: `account.cpp/.hpp`, `ledger.cpp/.hpp`,
  `lendable.cpp/.hpp`, `shared_rows.cpp/.hpp`,
  `state_declaration.cpp/.hpp`, `remap_barrier.cpp/.hpp`; design records in
  `docs/internal/ARENA.md`, `KV_PLACEMENT.md`, `MEMORY_PRESSURE.md`,
  `FRAGMENTATION_ENDURANCE.md`, `GTT_BUDGET.md`, `RESIDENCY.md`,
  `state-memory.md` and `state-memory-shared-pages.md`.
- **Scheduling** — `src/sched/`: `policy.cpp/.hpp`, `prefill_rate.hpp`,
  `profile.hpp`.
- **Speculation** — `src/core/speculative/`: `draft_backend.hpp`,
  `prompt_lookup.hpp`, `speculative_verifier.cpp/.hpp`; Gemma4-side drafting
  in `extensions/gemma4/draft_policy.cpp/.hpp`, `draft_vocab.cpp/.hpp`.
- **Quant/GEMM** — `src/core/quant/`: `ggml_dequant.cpp/.hpp`,
  `ggml_gemm.cpp/.hpp`; per-model MMQ/MMVQ in
  `src/models/qwen38_flash_next/kernels/rocm/mmq/` (`mmvq.hip.cpp`,
  `moe_wave32.hip.cpp`, `mma.hpp`).
- **Models** — `src/models/qwen38_flash_next/` (engine, continuation
  machinery: `continuation_adapter`, `continuation_identity`,
  `continuation_layout`, `continuation_hooks`; ROCm kernels incl.
  `draft_head.hip.cpp`, `executor.cpp`, `kernels.hip.cpp`),
  `src/models/qwen/`, `src/models/inkling2/`, `src/models/deepseek_v4_flash/`,
  `src/models/llama/`, `src/families/`; and `extensions/gemma4/` with its HIP
  kernels (`hip/attention_wmma.hip.cpp`, `hip/attn_epilogue.hip.cpp`,
  `hip/gemv.hip.cpp`, `hip/candidates.hip.cpp`, `hip/logpartition.hip.cpp`),
  `gtt_budget.cpp/.hpp`, `graph_telemetry.hpp`.
- **Loading** — `src/core/gguf_reader.cpp/.hpp`, `src/core/safetensors.cpp/.hpp`,
  `src/core/mapped_prefetch.hpp`; design record `docs/internal/PLE_MMAP.md`,
  `docs/internal/LOAD_TIME.md`.
- **Sampling** — `src/core/sampling.cpp/.hpp`, `sampling_logit_row.cpp/.hpp`.

Ugla already has more of this study's machinery than a reader might expect —
a HIP graph decode executor, a prefix index with a token trie, checkpoints, a
cost header, prompt lookup, a verifier, plan databases, a scratch arena, and
state page pools. The ledger therefore mostly recommends *deepening and
governing* mechanisms Ugla already owns, in the places where the source
engines have a more developed form of the same idea, rather than importing
foreign subsystems.

## The ledger

### A. Attention and KV (Volumes 04–05)

**A1. Fused append-and-attend with in-kernel KV codec.**
*Source:* NInfer `include/ninfer/ops/softmax_attention.h` (append before
observe; codec crossed inside the op). *Target:*
`src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp` and
`extensions/gemma4/hip/attention_wmma.hip.cpp` + `attn_epilogue.hip.cpp`.
*Gain (estimate):* removes one full KV-row round trip and one launch per
layer per step; low single-digit % decode at short context, growing with
layer count. *Risk:* medium — touches the proven attention numerics; land
behind the existing parity/coherence gates. *Effort:* M. *Order:* 6.

**A2. QSA block-union selection.**
*Source:* NInfer `src/ops/softmax_attention/qsa/sparse_gqa/block_union.cu`
(union per-head selections into shared 64-row blocks before gather).
*Target:* the QSA path in `src/models/qwen38_flash_next/` (kernels/rocm).
*Gain (estimate):* up to the GQA group factor on selected-block loads in the
sparse kernel's gather phase; realistically 10–30% of QSA-layer time at long
context, where QSA layers dominate. *Risk:* medium. *Effort:* M. *Order:* 5 —
the flagship model family is Qwen3.8-Flash-Next; this is its home kernel.

**A3. QSA two-pass score/select and gfx1151 score-layout swizzle.**
*Source:* Strata `qsa_two_pass_*`, per-family query swizzles
(`gfx906_qsa_query_swizzle_probe.cpp` generalised). *Target:* same QSA path
as A2. *Gain (estimate):* a few % on indexer scoring at ≥64K context; more
if profiling shows score reads bank-conflicting on wave32. *Risk:* low.
*Effort:* S–M. *Order:* 7 (after A2, profile first).

**A4. Quantised KV: rotated Q4 / K8V4 as cache formats beside Q8.**
*Source:* Strata `kv_q4.hpp` (Hadamard-rotated Q4_0, 576 B/cell vs INT8
1,056 B; published perplexity cost) and `kv_q8.hpp`; NInfer's folded-rotation
codecs (`R*K` stored, `R^T` after reduction) and K8V4 in
`include/ninfer/kv_cache_format.h`. *Target:* `src/core/hip/kv_placement.hpp`,
`src/core/hip/state_page_pool.*`, `src/cache/` format plumbing;
`extensions/gemma4/campaign/KV_Q8_ROADMAP.md` is the existing Q8 precedent to
extend. *Gain (estimate):* ~45% fewer KV bytes than INT8 for Q4 — i.e.
roughly 1.8× the context capacity at fixed budget, or the same context with
the difference returned to weights/expert residency; a few % decode speed at
long context from reduced KV read traffic. *Risk:* medium-high — quality
cost is real and context-length-dependent; must ship with Strata-style
published perplexity accounting and a per-deployment format choice, never as
a silent default change. *Effort:* L. *Order:* 8.

**A5. Cyclic (ring) KV for sliding-window layers.**
*Source:* NInfer `src/core/cyclic_kv_cache.h` (position `p % capacity`, no
page table). *Target:* Gemma4 sliding-window layers in `extensions/gemma4/`
and any window layers in `src/models/`; state side in
`src/core/hip/state_region.*`. *Gain (estimate):* removes page-table
addressing and append scatter for window layers; small % per affected layer,
plus simpler state checkpointing for those layers. *Risk:* low — window
layers are already bounded. *Effort:* S–M. *Order:* 4.

**A6. Prefix hits that restore recurrent/indexer state, not just KV.**
*Source:* NInfer context cache (state image at the frontier is part of the
retained prefix); Strata `ConversationCheckpoint` (GDN state, PLE history,
QSA tails). *Target:* `src/cache/checkpoint.*`, `prefix_index.*`,
`src/models/qwen38_flash_next/continuation_*` (the continuation machinery is
exactly where frontier state is defined). *Gain (estimate):* for hybrid
models, converts prefix reuse from "skip some prefill" to "skip essentially
all repeated prefill" on returning conversations — TTFT on resumed hybrid
conversations improves by roughly the GDN layers' share of prefill cost.
*Risk:* medium — checkpoint format versioning. *Effort:* M. *Order:* 3.

**A7. Hit-length alignment and shared-prefix pinning in the cache.**
*Source:* vLLM `resolve_cache_hit_alignment_tokens`; Strata `pin=N`
unevictable shared-prefix pin. *Target:* `src/cache/prefix_index.*`,
`retention.*`, `token_trie.hpp`. *Gain (estimate):* correctness-adjacent —
prevents illegal partial hits at state boundaries (a latent bug class, not
just speed) and protects fan-out system prefixes from eviction. *Risk:* low.
*Effort:* S. *Order:* 2.

**A8. MLA latent KV storage for DeepSeek-class models.**
*Source:* all three (NInfer KPool-MLA `kpool_mla.h`; Strata
`mla_latent_attn.hpp`; vLLM `backends/mla/`). *Target:*
`src/models/deepseek_v4_flash/`. *Gain (estimate):* the largest single KV
reduction available for that family (latent width vs heads×dim per token —
multi-fold). *Risk:* medium. *Effort:* L. *Order:* 11 — scoped to the one
model family that needs it.

### B. Scheduling, batching, speculation (Volumes 07–08)

**B1. Prefill grants in the scheduler policy.**
*Source:* NInfer `PrefillGrant` in `build_prefill_membership`
(`src/runtime/engine/scheduler.h`); chunk defaults in its
`docs/startup-configuration.md`. *Target:* `src/sched/policy.cpp/.hpp`,
`src/sched/prefill_rate.hpp`. *Gain (estimate):* bounds decode latency
degradation during long prefills to the grant quantum; TTFT/interleave
fairness becomes a tunable rather than an emergent property. *Risk:* low.
*Effort:* S. *Order:* 1 — cheapest high-certainty item in the ledger.

**B2. Adaptive speculative length with acceptance telemetry.**
*Source:* NInfer's fitted cost model (`src/models/common/speculative/
cost_model.*`, `growth.*`, startup calibration + per-retired-step online
update) in its lookup-table form (vLLM `build_dynamic_sd_schedule_lookup`,
`acceptance_estimator.py`). *Target:* `src/core/speculative/draft_backend.hpp`,
`speculative_verifier.*`, `extensions/gemma4/draft_policy.*` (which already
owns draft policy on the Gemma4 side). *Gain (estimate):* speculative gains
in the sources run 1.34×–2.93× over no/low speculation at high acceptance
(projects' own figures); adaptive governance is what keeps those gains from
inverting at low acceptance or larger batch — estimate a 5–15% decode
improvement over a fixed draft length across mixed workloads. *Risk:* low —
policy only, behind existing verifier correctness. *Effort:* M (lookup form
first; the full fitted regression is a later refinement). *Order:* 3
(shared with A6).

**B3. Per-source draft competition (lookup + MTP + head) under one policy.**
*Source:* Strata `engine/src/spec/{controller,draft_policy,draft_source}.cpp`,
`draft_cap.hpp`, `gated_proposal.hpp`. *Target:* `src/core/speculative/`
(`prompt_lookup.hpp` already exists; `draft_backend.hpp` is the natural
policy point) and `src/models/qwen38_flash_next/kernels/rocm/draft_head.hip.cpp`.
*Gain (estimate):* workload-dependent; lookup drafting alone is
project-measured at +6–11% on code-edit workloads in Strata. *Risk:* low.
*Effort:* M. *Order:* 6 (after B2's telemetry exists to govern it).

**B4. Restricted draft vocabulary (script subsets).**
*Source:* Strata `--draft-vocab` (+10–26% on matching languages, ~110 MiB
saved; `terminal/tools/draft_vocab.py` builds subsets offline). *Target:*
`extensions/gemma4/draft_vocab.cpp/.hpp` (already present — extend with
subset construction), core draft paths in `src/core/speculative/`.
*Gain (estimate):* as sourced, on matching-language workloads only.
*Risk:* low. *Effort:* S. *Order:* 7.

**B5. Batch slots with contents-swap state exchange.**
*Source:* Strata Metal `window.cpp` (`run_slots`, `slot_copy`, `activate` —
slots swap buffer contents because captured dispatches point at fixed
buffers). *Target:* the HIP graph executor path
(`src/core/hip/detail/hip_graph_decode_executor.hpp`) and session state
(`src/core/hip/session_state.*`). *Gain (estimate):* enables true
multi-sequence serving without leaving graph mode; gain is the graph-mode
decode rate at concurrency 2–4 instead of an eager fallback. *Risk:* medium.
*Effort:* L. *Order:* 10 — only if multi-sequence serving becomes a product
priority; for single-conversation use, Strata's own judgement (Volume 07 §9)
says the machinery taxes the common case.

### C. Graphs, fusion, kernels (Volumes 04, 09)

**C1. Graph discipline formalisation: constant node count across buckets +
parameters-in-buffers.**
*Source:* NInfer `qsa.h`/`kpool_mla.h` chain contracts and `decode_graph.*`
patching; Strata `graph.hpp` rules (buffers, not arguments; fixed addresses;
event polling). *Target:* `src/core/hip/detail/hip_graph_decode_executor.hpp`,
`extensions/gemma4/graph_telemetry.hpp`. *Gain (estimate):* not a direct
speedup — it is the precondition that keeps A2/B5-class changes from forcing
recapture; recapture avoidance is worth whole milliseconds on shape changes
when it matters. *Risk:* low (discipline + telemetry, not new machinery).
*Effort:* S. *Order:* 1 (with B1).

**C2. Fusion parity harness.**
*Source:* Strata `engine/bench/micro/fusions_parity.cu` (every fused kernel
pinned bitwise/tolerance against its unfused reference). *Target:* Ugla's
test tree for `extensions/gemma4/hip/` and
`src/models/qwen38_flash_next/kernels/rocm/` fused paths (attn epilogue,
GEMV pair forms). *Gain (estimate):* no direct speedup; it is what makes
C3-class fusions safe to land at pace — count it as risk retirement for the
whole C section. *Risk:* none. *Effort:* S–M. *Order:* 2.

**C3. Gate+up paired GEMV and epilogue-accumulated down-projection.**
*Source:* Strata `s_gemv_pair.cu` (activation read once, both accumulations
in registers), down-projection epilogue into the residual. *Target:*
`extensions/gemma4/hip/gemv.hip.cpp`, `src/core/hip/detail/gemv_dispatcher.hpp`,
MMVQ paths in `src/models/qwen38_flash_next/kernels/rocm/mmq/`.
*Gain (estimate):* halves activation traffic on the SwiGLU pair; a few % of
decode on dense layers, more on MoE expert GEMVs at small row counts.
*Risk:* medium (numerics) — land under C2. *Effort:* M. *Order:* 5.

**C4. LM-head candidate reduction fused with sampling (top-k keys + LSE).**
*Source:* NInfer `linear_topk` (WarpMergeSort top-20 at CTA end) +
`vocabulary_candidates()` sortable-key reduction with `KeysWithLse`
(Volume 01 §9). *Target:* `src/core/sampling.cpp/.hpp`,
`sampling_logit_row.*`, `extensions/gemma4/hip/candidates.hip.cpp` and
`logpartition.hip.cpp` (the pieces already exist on the Gemma4 side — this
entry generalises them into the core sampler). *Gain (estimate):* removes a
full-logits materialisation + separate sampling pass per step; at 248K-class
vocabularies the head+sample complex is a visible decode fraction — estimate
3–8% decode at large vocab, less at small. *Risk:* medium. *Effort:* M.
*Order:* 6.

**C5. Per-shape kernel config tables with first-use autotune caching.**
*Source:* vLLM Triton autotune + `fused_moe/configs/` JSON tables; Strata's
hipBLASLt/rocBLAS tuning headers. *Target:*
`src/core/hip/detail/hipblaslt_plan_database.*` (already a plan database —
extend the pattern to MMQ/MMVQ tile configs), `src/sched/profile.hpp`.
*Gain (estimate):* shape-dependent; typically a few % on GEMM-bound prefill
shapes that are currently on generic configs. *Risk:* low. *Effort:* S–M.
*Order:* 4.

### D. Memory and allocation (Volumes 05, 11)

**D1. Generational record-class accounting for continuation state.**
*Source:* NInfer `src/core/context_pool.*` (`RecordClassGeometry`,
generational `AllocationId`, `PoolAssessment`, pending-retirement).
*Target:* `src/core/hip/state_page_pool.*`, `state_memory.hpp`,
`src/mem/state_declaration.*`, `src/mem/account.*` — as an *accounting and
handle* discipline over Ugla's existing pools, not a new allocator.
*Gain (estimate):* no direct tok/s; it removes a class of stale-handle and
use-after-retire hazards and makes admission arithmetic exact (fewer
conservative over-reserves → more usable context at the same budget).
*Risk:* medium — touches state plumbing broadly; land incrementally per
state kind. *Effort:* L. *Order:* 9.

**D2. Assessment-before-admission, stated as one number.**
*Source:* NInfer `PoolAssessment` + startup budget order (weights →
execution resources → pool remainder, 512 MiB headroom); vLLM's watermark.
*Target:* `src/core/hip/admission_memory.hpp`, `admission_query.hpp`,
`src/mem/account.*`, `docs/internal/GTT_BUDGET.md` (the budget record to
carry the number). *Gain (estimate):* converts capacity failures from
mid-generation events into startup/admission answers; indirect speed via
tighter safe budgets. *Risk:* low. *Effort:* S. *Order:* 2.

**D3. MemAvailable-based sizing on unified memory.**
*Source:* Strata `device_free_bytes()` UMA accounting (MemAvailable −
headroom where the device query ignores the page cache), `uma_cache.hpp`,
`hip_uma_guard.hpp`. *Target:* `src/core/hip/admission_memory.hpp`,
`src/mem/account.*`; records in `docs/internal/UMA_CENSUS.md` (already
present in the tree). *Gain (estimate):* on gfx1151, corrects systematic
over- or under-sizing of caches that device-query accounting produces —
worth real GiB of usable KV/expert budget on some configurations.
*Risk:* low. *Effort:* S. *Order:* 1 (with B1/C1).

**D4. Elastic KV growth into expert/residency budget under checked rules.**
*Source:* Strata `kv_grow_rules.hpp` + VMM `pool_grow` (map-before-zero
ordering, commit `5173db096`). *Target:* `src/core/hip/committed_backing.*`
(the VMM-shaped piece Ugla already has), `kv_placement.hpp`,
`src/mem/lendable.*` (Ugla's lending machinery is the natural give-back
mechanism), `docs/internal/KV_PLACEMENT.md`, `RESIDENCY.md`.
*Gain (estimate):* long-context sessions stop paying a fixed worst-case KV
reservation; the freed budget is expert residency (decode speed) until the
context actually grows. *Risk:* medium-high — growth ordering is a
correctness property; adopt Strata's precondition checks verbatim in spirit.
*Effort:* L. *Order:* 10.

**D5. Grow-to-high-water workspace policy, pinned by a growth test.**
*Source:* Strata `PromptBufs`/`pc_setup` + the `prompt_workspace_growth`
ctest (the studied HEAD's own subject). *Target:*
`src/core/hip/scratch_arena.*` and prompt-path workspaces in
`src/models/qwen38_flash_next/`. *Gain (estimate):* removes allocation and
re-derivation from the prompt path after warmup; small, steady latency win
on every prompt. *Risk:* low. *Effort:* S. *Order:* 3.

### E. Loading, I/O, transfers (Volume 10)

**E1. Lazy, segmented GGUF reading with registered/batched reads.**
*Source:* NInfer `src/artifact/reader.h` (lazy directory, `ReadSegment`
lists) + io_uring read queue (`src/core/io/read_queue.cpp`); Strata's
readahead discipline (`STRATA_READ_AHEAD`, 128 KiB WILLNEED steps).
*Target:* `src/core/gguf_reader.*`, `src/core/mapped_prefetch.hpp`;
record `docs/internal/LOAD_TIME.md`. *Gain (estimate):* load-time only —
but load time is user-visible on every cold start; batched registered reads
typically saturate NVMe where per-tensor reads do not (estimate: up to
1.5–2× cold-load throughput on fast drives, less on page-cache-warm loads).
*Risk:* low. *Effort:* M. *Order:* 7.

**E2. PLE/engram-class tables served from the page cache by row gather.**
*Source:* Strata `ngram.hpp`/`PleReader` (28.8 GB table never loaded, 16
rows/token); NInfer `PlePlacement {Auto, Host, Disk}`. *Target:* Ugla's PLE
path per `docs/internal/PLE_MMAP.md` (the design record already exists —
this entry is its implementation endorsement with the sources' hash/gather
details attached). *Gain (estimate):* removes GiB-scale tables from the
resident budget entirely at a few KB of page-cache reads per token.
*Risk:* low-medium (cold-cache first-touch latency; mitigate with
readahead on the gathered rows' neighbourhood where the hash allows).
*Effort:* M. *Order:* 8.

**E3. Pinned staging ring + batched/coalesced copy discipline.**
*Source:* Strata `pinned_ring.hpp` + `pin_budget.hpp`; NInfer
`CudaCopyBatch` coalescing and ordering-dependency refusal (`src/core/transfer.h`).
*Target:* `src/core/hip/copy_engine.*`, `transfer_pool.cpp`,
`host_allocations.*`, `expert_stream/store.*`. *Gain (estimate):* expert
streaming and state snapshot paths stop paying per-copy staging costs;
visible wherever expert streaming is on the critical path. *Risk:* low.
*Effort:* M. *Order:* 6.

**E4. Router lookahead prefetch for experts and KV.**
*Source:* Strata `router_lookahead_v2.hpp`, `route_prior.cu`,
`STRATA_IO_PREFETCH` with its usefulness judge. *Target:*
`src/cache/prefetch_cursor.hpp`, `src/core/hip/expert_stream/store.*`.
*Gain (estimate):* hides file/RAM-tier latency behind the current layer's
compute; in Strata's fault-bound regime this class of prefetch cut follow-up
turns from ~65 s to ~25 s (project's own figure) — Ugla's regime is
RAM-resident, so expect the smaller, overlap-only part of that win.
*Risk:* low (prefetch is speculative; the judge pattern keeps it honest).
*Effort:* M. *Order:* 9.

### F. Quantisation policy (Volume 06)

**F1. Per-matrix scheme map as a first-class, auditable artifact.**
*Source:* NInfer's conversion-time per-matrix format+layout choice (model
cards as scheme maps); Strata's per-tensor pack reality (Q8_0 islands,
F32 router); vLLM's compressed-tensors declarations. *Target:*
`src/core/quant/ggml_dequant.*`, `ggml_gemm.*`, GGUF metadata handling in
`src/core/gguf_reader.*`, per-model kernel dispatch in
`src/models/qwen38_flash_next/kernels/rocm/mmq/`. *Gain (estimate):* not a
kernel speedup — it is what lets F2-class precision islands be placed where
sensitivity demands instead of uniformly, buying quality headroom that can
be spent as speed elsewhere. *Risk:* low. *Effort:* M. *Order:* 4.

**F2. Activation quantisation once per row, reused across all experts.**
*Source:* Strata Q8_1 per-row activation blocks reused across the layer's
experts; vLLM `layers/fusion/` act-quant fusions. *Target:* MoE paths in
`src/models/qwen38_flash_next/kernels/rocm/mmq/mmvq.hip.cpp` and
`moe_wave32.hip.cpp`. *Gain (estimate):* at top-10 routing, removes up to
10× redundant activation quantisation work in the MoE layer; a few % of MoE
layer time. *Risk:* medium (numerics; land under C2). *Effort:* M.
*Order:* 5.

## Recommended order, consolidated

1. **B1** prefill grants · **C1** graph discipline formalisation · **D3**
   MemAvailable sizing — policy/discipline items, days each, no kernel risk.
2. **A7** hit alignment + prefix pinning · **D2** admission assessment ·
   **C2** fusion parity harness — correctness infrastructure.
3. **A6** state-restoring prefix hits · **B2** adaptive speculative length ·
   **D5** grow-to-high-water workspaces.
4. **A5** cyclic window KV · **C5** per-shape config tables · **F1** scheme
   map.
5. **A2** QSA block-union · **C3** paired GEMV · **F2** per-row activation
   quantisation — the kernel wave, under the parity harness.
6. **A1** fused append-attend · **B3** draft-source competition · **C4**
   head/sample fusion · **E3** pinned ring + copy batching.
7. **A3** QSA two-pass/swizzle · **B4** draft vocab subsets · **E1** lazy
   segmented loading.
8. **A4** rotated-Q4/K8V4 KV · **E2** page-cache PLE — the capacity wave,
   with published quality accounting for A4.
9. **D1** generational record accounting · **E4** router-lookahead prefetch.
10. **D4** elastic KV growth · **B5** batch slots (only if multi-sequence
    serving becomes a priority).
11. **A8** MLA latent KV (scoped to DeepSeek-class family).

## Do not adopt / poor fit for Strix-class HIP

- **PDL (Programmatic Dependent Launch).** CUDA-specific
  (`cudaLaunchAttributeProgrammaticStreamSerialization`); no HIP equivalent
  on gfx1151 in any studied tree. Adopt NInfer's *per-edge measurement
  discipline* for stream overlap instead; do not design kernels that assume
  PDL semantics.
- **vLLM's three-process architecture and ZMQ/msgspec IPC.** Solves a fleet
  problem (frontend crashes, multi-engine coordination, Python GIL at
  hundreds of concurrent requests) that a local single-process C++ engine
  does not have; the IPC and serialisation tax would be pure cost at Ugla's
  scale. Adopt the *principle* (keep non-GPU work off the step's critical
  path — Ugla's equivalent is thread discipline inside the process), not the
  topology.
- **torch.compile / Inductor fusion passes.** Ugla is a native C++20/HIP
  engine with no PyTorch runtime; a compiler-pass fusion layer has nothing
  to attach to. Authored fusion under a parity harness (C2/C3) is the same
  traffic arithmetic in the form that fits.
- **CUDA-graph node patching as the primary shape strategy.** HIP graph
  exec node-parameter APIs exist but are less battle-tested on ROCm/gfx1151
  than CUDA's; Strata's buffers-not-arguments discipline (C1) achieves most
  of the benefit with the HIP graph executor Ugla already has, without
  depending on patch-API maturity. Revisit if ROCm graph patching proves
  out on the proof machine.
- **Marlin-style W4A16 repacking for NVIDIA tensor cores, CUTLASS/DeepGEMM
  kernel families, FlashInfer.** Wrong silicon: these target NVIDIA MMA
  pipelines. Ugla's equivalents are its MMQ/MMVQ HIP kernels and hipBLASLt
  plan database; the transferable part of Marlin is the *idea* — repack once
  at load into the layout the kernel wants (already Ugla's GGUF practice).
- **Disaggregated prefill/decode serving and KV connectors (NIXL/Mooncake).**
  Multi-node fleet machinery; a single-APU local engine has no second pool
  to disaggregate to. Chunked prefill + grants (B1) is the local form of the
  same interference control.
- **Tensor/pipeline/expert parallelism across devices, EPLB.** One APU is
  one device for Ugla's purposes; there is no all-to-all to balance. The
  local echo of EPLB is expert *residency* adaptation (Strata's adaptive
  tier, §E4/D4 territory), not expert parallelism.
- **Block-scaled FP4 (NVFP4/MXFP4) as a near-term kernel target.** The
  studied NVFP4 fast paths lean on Blackwell block-scaled MMA; gfx1151 has
  no equivalent FP4 tensor path in any studied tree (Strata's NVFP4 CPU
  fallbacks exist precisely because of this). Keep NVFP4 as a *storage*
  curiosity only; Ugla's aggressive formats should be the GGUF
  groupwise/codebook family its kernels already execute well.
- **NInfer's exact-shape kernel directories.** Right for a closed list of
  six models on two SKUs; Ugla's model list is open-ended (extensions,
  community models), so per-exact-shape specialisation would explode its
  maintenance surface. Strata's per-*geometry* compile-time specialisation
  is the fitting granularity — adopt that line, not NInfer's.
- **A fixed draft length, anywhere.** Not a technique but a warning the
  ledger records as a non-adoption: all three engines govern speculation
  adaptively (Volume 08 §4); any Ugla draft path still running a bare fixed
  K should be treated as unfinished, per B2.

## Closing note on evidence

Every entry above names its source file or symbol and its Ugla target file;
both were verified against the trees at the heads recorded in Volume 00.
Where a source's gain figure is quoted, it is that project's own published
figure and is labelled as such; every other number is an estimate by the
reasoning stated in its entry. The ledger is a plan, not a result: each item
earns its place in Ugla's history only when it lands behind Ugla's own
parity, coherence, and endurance gates, measured on the proof machine.
