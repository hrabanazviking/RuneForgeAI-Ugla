# 04 — Attention Kernels Across the Three Engines

Attention is where the three engines' philosophies collide most directly,
because attention is the one subsystem whose cost grows with the conversation
itself. Weights are read once per token regardless of context; KV is read
*again* per token per layer, so at long context the KV read dominates
everything. Every technique in this volume is an answer to one of four
questions: How do we avoid materialising the score matrix? How do we avoid
reading KV we do not need? How do we make the KV we do read smaller? And how
do we keep the batch's shape irregularity from stalling the host? The engines
answer differently, and the differences are instructive.

## 1. The shared skeleton: tiled online softmax

All three engines' dense attention is FlashAttention-family, and the family
resemblance is exact. The KV history is processed in tiles; for each tile the
kernel computes partial scores, updates a running maximum `m` and running sum
`l` (the online-softmax state), rescales the accumulated output by
`exp(m_old − m_new)`, and accumulates the tile's contribution. No score
matrix ever exists in global memory; memory traffic is O(T·d) for the KV read
plus O(d) for the output, instead of O(T²) for a materialised score matrix.

- **NInfer** implements it first-party: per-partition running max/sum
  rescaling in `src/ops/softmax_attention/kernels/softmax.cuh`, partial
  results combined by `merge.cuh`/`merge.inl`, tile streaming by predicated
  `cp.async` with out-of-bounds clearing in `kernels/causal/bf16/tile_io.cuh`
  (16-byte vectorised loads, `VecPerRow = D/8`, tiles loading asynchronously
  while tensor cores work on the previous tile).
- **Strata** implements it as `native_flash_attn.cu` for families that need
  plain flash attention, and applies the same tiling discipline over
  *selected* cells in the QSA prompt path (`qsa_prompt_attn.cu`).
- **vLLM** mostly does not implement it at all: it *selects* an implementation
  — the vendored FlashAttention package (`vllm/vllm_flash_attn/`,
  `flash_attn.py :: FlashAttentionBackend`), FlashInfer's paged kernels with
  their plan/run split, a portable Triton kernel (`triton_attn.py`), or AMD's
  AITER kernels on ROCm (`rocm_aiter_fa.py`). The online-softmax skeleton is
  the same; what vLLM adds is the registry that picks which body executes it.

The lesson for a reader comparing engines: online softmax is now a commodity
identity, not a differentiator. Differentiation has moved to what surrounds
it — what is fed to the kernel (selected cells, latent vectors, quantised
pages), how partial results merge, and how the batch is described.

## 2. Split-K and the merge step

At decode, each request contributes one query row (or a small verify window)
against a long KV history: the natural parallelisation over query heads
underfills the GPU, so all three engines split the KV axis across thread
blocks and merge partials. NInfer's `merge.*` stage combines split partitions
with the standard log-sum-exp correction (each partition's output is
rescaled by its own `m`/`l` before summation). Strata's sampler exhibits the
same pattern in miniature (`sampler_split_merge_kernel`, §Volume 02 §11), and
its split `row_top_prob` kernel is *bitwise* identical to the unsplit one —
a reminder that split-merge is only free if the merge arithmetic is ordered
carefully; floating-point addition is not associative, and engines that care
about determinism (Strata documents a reproducible-output recipe) must fix
the reduction order explicitly. vLLM's FlashInfer backend makes the split a
*planning* decision: the plan phase decides which blocks and which splits a
step's attention work gets, once, and the run phase reuses the plan — the
split strategy becomes data, computed on the host side of the metadata
boundary, rather than a kernel-launch parameter re-derived per step.

## 3. Grouped-query handling: load once per group

Grouped-query attention (GQA) shares each KV head across a group of query
heads. The naive kernel loads the KV tile once per query head; the grouped
kernel loads it once per *group* and reuses it across the group's MMA
operations. NInfer's dense profiles are registered exactly for this:
`[256,24,4]` (group 6) and `[256,16,2]` (group 8), with kernel bodies named
`grouped_mma.*` beside `tiled_mma.*`. The saving is multiplicative with
everything else: at group 8, KV tile traffic for the score computation is
one eighth of the MHA-equivalent traffic before quantisation or sparsity
enter the picture. Strata's QSA KV heads are 256-wide with the same grouped
structure, and its MMVQ interleaved layout exists to keep grouped loads
bank-conflict-free. Any engine adopting GQA kernels should treat "KV tile
loads per group, not per head" as a correctness-of-performance requirement:
a kernel that does not group is leaving a factor of 6–8 of attention
bandwidth on the table at these profiles.

## 4. Fused append-and-attend, and the codec boundary

The append of the current token's K/V into the cache is a small write with a
large consequence: if it is a separate pass, the freshly written rows make a
round trip to global memory before attention reads them, and — more
importantly — the quantisation codec is applied in a separate kernel with
its own launch and its own read of the unquantised rows. NInfer fuses the
append into the attention op itself ("the current k/v row is appended before
it is observed"), crossing the persistent codec boundary inside the op: the
rotation `R` is applied, the group scales are computed, and the stored form
(BF16, INT8-G64, FP8-G128, NVFP4-G16, K8V4) is what attention then consumes,
dequantising tiles in-kernel as they are consumed. Strata's append kernels
(`kv_append_q4_step` in `kv_q4.hpp`) are separate kernels but carry a
different fusion: the append *writes through* to the pinned host pool and to
VRAM only if the block is resident — the fusion there is between the cache
write and the streaming tier's bookkeeping. vLLM's backends consume slot
mappings computed by the model runner; append is part of the backend's
paged-attention kernel contract (the metadata carries the slot for the new
token), which is the registry-era version of the same fusion: the write is
inside the kernel, the *decision* of where it lands is metadata.

The transferable principle: the codec boundary should be crossed exactly
once, at append, inside a kernel that is already running — never as a
standalone pass over the cache. An engine that dequantises its KV cache to
BF16 for attention, or quantises it in a separate sweep, pays a full extra
cache-sized read/write per step or per token for nothing.

## 5. Sparse attention I: QSA in two implementations

QSA is the rare case where two of the three engines implement the *same*
model-side architecture, which makes it the cleanest comparison in this
study. Both implement a two-stage select-then-attend: a lightweight indexer
(head dim 128, its own small KV) scores KV blocks; a top-k selection produces
a compact cell/block list; the main attention gathers only the selection.
Cost per token becomes roughly constant in context length once the context
exceeds the selection budget — Strata's budget is `idx_top_k 2048` cells
(`qsa.hpp`), and its project documents 262K contexts decoding at 50–60 tok/s
on a 12 GB card on the strength of it.

The implementations diverge in what they optimise around the selection:

- **NInfer optimises the union and the graph.** Per-head selections are
  unioned into shared 64-row blocks (`block_union.cu`; "union8"/"sub4"
  kernels) so the main kernel loads each selected block once per group;
  K/V tiles are double-buffered; register spills in the union kernels were
  hunted down by name in the commit history; and the whole chain
  (indexer → prepare → sparse GQA) keeps a constant node count across
  context buckets so CUDA graphs patch rather than recapture
  (`include/ninfer/ops/qsa.h`).
- **Strata optimises the gather and the score layout.** Its selection feeds a
  gather from paged, quantised, possibly host-resident KV pools; the indexer
  tail is part of conversation checkpoints (so a resumed conversation does
  not rebuild its index state); a two-pass variant splits score/select at
  very long contexts; and per-GPU-family query swizzles
  (`gfx906_qsa_query_swizzle_probe.cpp` generalised per family) reorder
  indexer queries so score computation reads KV in warp-friendly order.
  The gate epilogue is also fused: output = attn·sigmoid(gate), with the gate
  taken from the second half of the Q projection (`native_qsa_gate_apply`).

For Ugla — whose flagship extension models include Qwen3.8-Flash-Next with
exactly this architecture (`src/models/qwen38_flash_next/`) — the two
implementations are complementary checklists: union-before-gather and
constant-node-count graph discipline from NInfer; checkpointable indexer
tails, two-pass selection at extreme length, and per-family (read: gfx1151)
score-layout tuning from Strata. Volume 12 prices both.

## 6. Sparse attention II: MLA, latent compression, and indexers

Multi-head latent attention attacks the KV read from the other side: instead
of selecting *which* entries to read, it makes each entry smaller. K/V are
stored as a single compressed latent (the latent width rather than
heads×dim per token), and the up-projections are absorbed into the query side
or fused per kernel variant. All three engines implement it, because
DeepSeek-class models require it:

- **NInfer's KPool-MLA** adds sparsity on top of compression: a pooled key
  index selects latent entries, and the sparse MLA kernel attends over the
  selection (`kpool_mla.h`; `indexer/`, `prepare/`, `sparse_mla/`), under the
  same constant-node-count graph discipline as QSA. Compression × selection
  multiply: per-token attention cost is (selected entries) × (latent width),
  both factors reduced.
- **Strata's MLA** (`mla_latent_attn.hpp`, `mla_latent_attn.cu` with
  `mla_latent_attn_tc.inc` / `mla_latent_attn_wmma.inc` tensor-core/WMMA
  variants) keeps the absorbed/fused up-projection per variant and relies on
  the latent footprint for its memory-hierarchy argument — a smaller KV is a
  KV that stays resident.
- **vLLM's MLA** is a subpackage, not a kernel: prefill and decode are
  separate implementation sets with their own selector/registry
  (`backends/mla/prefill/selector.py`), decode kernels span FlashMLA,
  CUTLASS MLA, FlashInfer MLA, sparse variants for SM90/SM120, and ROCm
  AITER MLA, and `indexer.py` implements the lightning-indexer top-k sparse
  selection — the same select-then-attend pattern as QSA, standardised by
  the model rather than by one engine.

The pattern worth naming: **sparse MLA is where the field is converging** —
latent compression for bytes, indexer selection for entries, absorbed
projections to avoid materialising full K/V at all. An engine that
implements only dense attention over full K/V will be structurally slower on
every DeepSeek-class model regardless of kernel quality.

## 7. Paged and Flash backends: how the KV layout reaches the kernel

vLLM's contribution to attention is less a kernel than a *contract*: the
block table. Attention metadata (block tables, sequence lengths, slot
mappings) is built once per step by the runner and consumed identically by
every backend; the physical layout of the pool (`kv_cache_layout.py`,
`resolve_kv_cache_layout`) is chosen at startup to match the selected
backend, so no kernel ever transposes. FlashInfer's plan/run split pushes
more of the step's attention scheduling into a reusable plan. NInfer's paged
layout is the same idea with different constants: 64-token pages, planes
inside records, one shared I64 byte-offset table per layer, table rows passed
per lane (`kv_table_rows`) and resolved on-device. Strata's page table
(`page_table` + `step` arrays in every KV kernel signature) likewise frees
kernels from assuming contiguity — the precondition for its streaming and
elastic tiers.

Three consequences follow for any engine: (1) kernels must take their
addressing from a table, never from arithmetic on a base pointer, or paging,
sharing, and streaming all become impossible; (2) the table lookup cost is
paid once per tile, not once per element, if tiles are page-aligned or
page-contained — all three engines size their tiles/pages so this holds
(64-token pages in NInfer; block granules shared between INT8 and Q4 in
Strata); (3) batch topology must be device-resident — NInfer states it as a
contract ("never inferred by copying device metadata to the host"), vLLM
embodies it in the persistent input batch, Strata in its fixed-address graph
buffers. A decode step that copies metadata to the host to decide what to
launch has already lost the launch-overhead war before the kernel starts.

## 8. Windows, rings, and relative geometry

Bounded-horizon attention is the cheapest attention: sliding-window layers
cap the visible set at the window, so cost is O(window) regardless of
context. NInfer implements window layers over a *cyclic* cache (position
`p % capacity`, no page table at all) and full layers over pages, choosing
per layer. Strata's hybrid split is architectural (36 GDN + 12 QSA layers)
rather than windowed, but its sliding-window KV managers exist in vLLM's
world too: vLLM's `SlidingWindowManager` can *drop* blocks that have fallen
out of the window, so window layers' memory footprint is capped as well as
their compute. Relative attention (NInfer's `relative_attention.h`, with a
prepare stage) and multi-axis RoPE (Strata's `mrope.hpp`) are reminders that
"attention" includes geometry variants that should be separate ops/kernels
rather than flags inside the main kernel — every engine in this study
separates them, and every engine fuses RoPE into Q/K production rather than
paying a pass for it (Strata: `native_rope.cu`; YaRN's mscale folded into
the scaling header so long-context temperature correction costs no pass).

## 9. Hybrid mixers are attention too

A volume on attention kernels in 2026 must include the mixers that replaced
attention in most layers. GDN's chunked form (both NInfer and Strata) turns
the delta-rule recurrence into matmul-shaped intra-chunk work plus an
explicit inter-chunk state scan — the WY representation on Strata's Metal
path, `recurrence/chunked/` on NInfer's — while decode uses the single-step
recurrence over an FP32-accumulated state (NInfer's contract: state storage
may be BF16, accumulation stays FP32). vLLM registers these as attention
backends (`gdn_attn.py`, `linear_attn.py`, `mamba2_attn.py`) behind the same
metadata contract, and its `CompositeAttentionBackend` dispatches per layer —
the registry answer to hybrid models. The kernel-level facts that matter:
the recurrent state is fixed-size (attention cost O(1) per token), the state
must be checkpointable bytes (both native engines treat it so; vLLM's
MambaManager treats state as a fixed-size block), and the fused input
projection (one GEMM for QKV/z/a/b in Strata; format-specialised input conv
in NInfer) is where most of the layer's time actually goes at decode.

## 10. Cost accounting and selection rules

Pulling the mechanisms together into decision rules an implementer can use:

- **Dense decode attention cost** ≈ (KV bytes per token) × (context length) ÷
  (achieved bandwidth). Reduce it by grouping (÷ group size on tile loads),
  by quantisation (÷ 2 for FP8/INT8, ÷ ~3.7 for rotated Q4 vs BF16), by
  latency (MLA latent width), or by selection (QSA: replace context length
  with the selection budget). These multiply; the engines stack at least two
  wherever the model allows.
- **Append cost** is part of attention cost: fused append with in-kernel
  codec is the only version whose cost stays O(d) with a tiny constant.
- **Merge cost** is the price of split-K parallelism; it is worth paying
  exactly when the un-split kernel underfills the device, which at decode
  widths is almost always.
- **Metadata cost** is the hidden tax: device-resident tables, startup-chosen
  layouts, and plan reuse are how the three engines keep it near zero.
- **Bucketing** (NInfer's context buckets) trades a bounded amount of padded
  work for shape stability — the same trade vLLM makes with its CUDA-graph
  batch ladder and Strata with its compiled window widths. Attention kernels
  should be specialised per bucket/geometry (Strata's compile-time
  geometries; NInfer's registered profiles), not parameterised per call.

What none of the three does: there is no generic any-head-dim, any-group
attention kernel in any tree. Every fast path is a registered profile.
Generality, where it exists (vLLM's Triton fallback), is explicitly the slow
path you fall back to, not the path you tune.
