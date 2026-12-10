# 09 — Graph Capture and Operator Fusion Across the Three Engines

Decode is a death of a thousand launches: dozens of small kernels per layer,
dozens of layers, each launch costing microseconds of host time that — at
batch-small widths — rival the kernel's own runtime. Two families of
technique attack this. **Graph capture** collapses a step's launches into one
replayable object. **Operator fusion** reduces how many kernels and how much
memory traffic there are to launch in the first place. The three engines use
both, but they place the fusion decision in three different places — an
authored operator library (NInfer), an authored kernel inventory with
parity-checked fusions (Strata), and a compiler pass pipeline (vLLM) — and
their graph systems differ in how they survive shape change: patching
(NInfer), fixed buffers (Strata), ladder-plus-padding (vLLM). This volume
compares them mechanism by mechanism, including the HIP and Metal analogues
that matter for Ugla.

## 1. CUDA graphs: the three survival strategies

A captured graph freezes kernel nodes, their arguments, and their memory
addresses. Serving shapes refuse to freeze. Each engine negotiates:

**NInfer — capture once, patch parameters.** `DecodeGraph`
(`src/core/decode_graph.*`) keeps the captured node list and rewrites kernel
parameters in the instantiated exec graph per round via
`cudaGraphExecKernelNodeSetParams`. Batch width, record offsets, table rows,
and bucket parameters are parameters, not structure. Child graphs embed
captured sub-graphs as nodes; kernel *slices* (contiguous chains found by
`kernel_chain()`) are re-parameterised as units; sections toggle via
`cudaGraphNodeSetEnabled` (speculative vs non-speculative tails);
`cudaGraphExecUpdate` handles structural refresh with a destroy-and-recreate
fallback (OOM during update is fatal; other failures fall back). The design
imposes a discipline on kernel authors: chains that must patch together keep
**the same node count across context buckets** (a written contract in both
`qsa.h` and `kpool_mla.h`). Two platform scars are recorded in the source:
switchable sections forbid memset nodes (disabling one triggers Xid 31 on
native-Linux Blackwell), so capture rejects non-kernel/non-memcpy nodes in
switchable sections; and cooperative kernels are excluded from patchable
chains (detected via `cudaKernelNodeAttributeCooperative`). Generational
pool `AllocationId`s make patching safe under memory maintenance: a node
parameterised by a record offset is re-pointed when the record moves.

**Strata — fixed addresses, buffers as the interface.** `GraphRegistry`
(`engine/include/strata/core/graph.hpp`) captures layer bodies keyed by
`(LayerType, n_tokens)`, replayed via `CapturedGraph::launch`. Its three
measured rules (Volume 02 §11) are the design: poll an event, never spin on
memory (Windows driver batching measured: 5.9M spins in 500 ms vs a 0.021 ms
event poll); graphs re-read input *buffers* but not kernel *arguments*, so
anything that changes per step lives in device buffers; all buffers are
allocated before capture and never reallocated. MTP and DFlash2 keep their
own per-shape graph-exec arrays. Motivation, measured in-tree: 10–22 µs of
host cost per driver call, ~0.1 ms per 8-submission layer — at 48 layers,
the difference between launch-bound and compute-bound decode.

**vLLM — ladder, padding, piecewise capture.** Graphs are captured at startup
for a ladder of batch sizes; each step pads to the nearest captured size
(`vllm/compilation/cuda_graph.py`, worker-side `cudagraph_utils.py`,
`cudagraph_warmup.py`). Piecewise capture (`piecewise_backend.py`,
`partition_rules.py`) splits the model graph at uncapturable points
(attention metadata ops, communication) and captures the segments, so graph
mode survives subsystems a whole-graph capture would forfeit; breakable
graphs (`breakable_cudagraph.py`) handle segments that must occasionally
break out. Graph memory is pooled across graphs (`cudagraph_pool.py`).
Compile caching (`caching.py`) makes capture and compilation a
per-deployment cost. Speculative draft/verify passes and encoder passes get
their own capture utilities (`encoder_cudagraph.py`).

The three strategies are points on one axis — *how much shape variability do
you absorb by patching, by buffer indirection, or by padding?* — and they
compose: nothing prevents ladder + patching, and NInfer's buckets are a
coarse ladder whose rungs patch. The non-negotiables are shared: fixed
addresses during capture, no allocation inside a captured region, and a
fallback path (re-instantiation, piecewise break-out) whose cost is known
before it is needed.

## 2. HIP graphs and the gfx1151 reality

HIP exposes the same graph model (`hipGraphExecKernelNodeSetParams` and
kin), and Strata's HIP backend — whose kernel tree *is* its CUDA tree
recompiled — carries its graph discipline across. Two HIP-specific facts
shape adoption on Strix-class parts. First, module loading: Strata notes the
opposite loading economics from CUDA (HIP code objects load on first use),
so wider shape instantiations cost nothing until used — ladder strategies
are cheaper to provision on HIP. Second, launch overhead on the ROCm stack
is at least as significant relative to small-kernel runtimes as on CUDA,
which makes capture *more* valuable, not less, for a HIP decode loop.
Ugla already contains a HIP graph decode executor
(`src/core/hip/detail/hip_graph_decode_executor.hpp` — see Volume 12), so the
adoption question for Ugla is not whether to capture but how much of
NInfer's patching discipline and Strata's buffer discipline to formalise
around the executor it has.

## 3. Programmatic Dependent Launch and its analogues

CUDA graphs remove launch overhead; they do not remove the serialisation gap
*between* kernels, where a consumer waits for full producer drain before
starting. PDL closes that gap: a consumer kernel begins (and prefetches)
while its producer finishes, synchronising only at first dependent access
(`cudaGridDependencySynchronize()`). NInfer wraps it in a strict discipline
(`src/core/pdl.cuh`): producers must trigger programmatic launch completion;
consumers must wait on *every* control path; launches go through
`launch_dependent()` with
`cudaLaunchAttributeProgrammaticStreamSerialization`. Strata has PDL in its
kernel layer too (`pdl.hpp`, with a parity test). Both engines apply it
empirically: NInfer's commit history enables it per site (grouped_up at
T=2..32, shared-expert decode, HC combine) and *removes* it where it caused
SM contention (MoE gate-to-down on Spark). That removal is the lesson: PDL
is a per-edge decision with a measurable sign, not a global switch.

HIP on gfx1151 has no direct PDL equivalent in the studied trees. The
portable substitutes are: stream/event overlap between independent chains
(Strata's separate compute/copy streams with events only at true
dependencies), fusion (removing the edge entirely — always the first
choice), and graph capture (removing the launch gap, though not the drain
gap). Volume 12 marks PDL itself *do not adopt* for Ugla and adopts its
*measurement discipline* instead.

## 4. Fusion: where the decision lives

**NInfer — fusion is the operator library.** There is no runtime fusion pass;
operators are *defined* at fused granularity: the linear family
(`linear_swiglu`, `linear_add`, `linear_pair`, `linear_split`, `linear_topk`),
norm fusions (`residual_add_rmsnorm`, `rmsnorm_rope`, `paired_rmsnorm_concat`,
`weighted_sum_rmsnorm`, `gated_rmsnorm_linear`), whole-MoE-layer ops
(`topk_softmax_swiglu_moe`), MHC combine-norm-mix, KV-append-into-attention,
and the LM-head fused with candidate reduction. Fusion decisions are made by
the engine's authors, once, and are visible as the op taxonomy itself.

**Strata — fusion is the kernel inventory, parity-checked.** Gate+up pairing
(`s_gemv_pair.cu`), gated-residual + RMSNorm + hyper-connection
(`fused_gr.cu`), the GDN megakernel (`megakernel_gdn.cu`), router+top-k,
QSA gate-apply in the attention epilogue, RoPE into Q/K production, the
sampler chain, MTP head steps — each a hand-written fused kernel, and the
bench `engine/bench/micro/fusions_parity.cu` exists specifically to prove
fused kernels stay bitwise-faithful to unfused references. Fusion here is
safe to land aggressively *because* the parity harness exists.

**vLLM — fusion is a compiler pass, plus hand-written hot spots.**
torch.compile/Inductor passes (`vllm/compilation/passes/`, including
`passes/fusion/` and a small internal IR in `vllm/ir/`) pattern-match
primitive sequences into fused kernels: norm+quant, activation+quant,
allreduce+RMSNorm. Hand-written fusions cover what passes cannot
(`vllm/model_executor/layers/fusion/`: `fused_act_quant.py`,
`act_nvfp4_quant.py`, `relu2_fp8_quant.py`). Custom ops
(`vllm/_custom_ops.py`) give the compiler opaque boundaries so it neither
decomposes a Marlin GEMM nor misses the fusions *around* one.

The arithmetic is identical in all three: each fusion removes one full
read+write round trip of an intermediate activation through device memory
and one launch. Norm+quant is the canonical example — unfused, X is read and
written twice; fused, read once, written once, halving traffic on one of the
most frequent op pairs in the network, every layer, every step. What differs
is *who can add a fusion*: in NInfer, an engine author adding an op; in
Strata, a kernel author with a parity test; in vLLM, a pass author whose
pattern then applies to every model the engine serves. For a small,
fixed-model engine, authored fusion wins on precision; for a 200-model
engine, only the compiler scales. Ugla is the former kind (Volume 12).

## 5. Shape bucketing as a graph technology

Graphs need stable shapes; serving provides variable ones. The bucketing
solutions recur across volumes and belong to this one: NInfer's context
buckets (K2…M-scale) quantise the *length* axis so kernels and graph
parameters are specialised per bucket; vLLM's ladder quantises the *batch*
axis; Strata compiles window widths (`STRATA_WINDOW_MAX_T`: 64 Blackwell /
16 HIP / 8 CUDA) quantising the *verify/batch width* axis; and prefill in
all three is chunked to multiples of 128 so prefill shapes stay regular
enough for tuned kernels even though prefill itself is not graph-captured in
any of the three (shapes vary too much; graphs are a decode/steady-state
tool). The principle: **quantise every variable axis into a small set of
shapes you have already optimised, and pay the bounded padding cost inside
the bucket** — the padding is arithmetic; the alternative (per-shape capture
or generic kernels) costs launches or factors of performance.

## 6. Metal command discipline: the non-CUDA mirror

Metal has no CUDA graphs; Strata's Metal backend achieves the same ends with
command-buffer discipline (`engine/metal/src/engine/window.cpp`): dispatches
are cached pointing at fixed buffer objects, so batch slots swap buffer
*contents* rather than buffers, sampling parameters are set into the window
(`set_sampling`) rather than rebuilding encoders, and greedy sampling can
live *inside* the captured window as an in-graph argmax. The persistent
PromptBufs workspace (grow-only, never freed on regrow — the subject of the
studied HEAD commit) removes allocation from the prompt path. The mirror is
exact: fixed addresses, pre-bound arguments, state changes written into
buffers. Any backend with expensive launch/encode machinery — HIP included —
obeys the same physics; only the API names change.

## 7. Fusion and capture interact

Three interactions decide real systems. First, **fusion shrinks graphs**:
every fused op is a node that does not exist, so capture cost, patch surface,
and replay overhead all shrink with the fusion inventory. Second, **capture
constrains fusion**: a captured region cannot contain data-dependent control
flow or allocations, so fusions that introduce either (dynamic routing
shapes, variable draft lengths) must be structured as fixed-shape nodes with
buffer-resident parameters — NInfer's constant-node-count QSA chain and
slot-indirected expert cache (the graph references slots; contents bind per
round) are the reference patterns. Third, **dynamic residency and graphs
compose only through indirection**: Strata's Metal slots, NInfer's expert
cache slots, and vLLM's pooled graph memory are all the same move — the
graph names a *place*, and the runtime decides what the place holds this
round. An engine that captures pointers to weights directly has excluded
itself from expert caching, KV elasticity, and weight swapping in one
decision.

## 8. Decision rules

1. Capture the decode step; do not capture prefill. Bucket every variable
   axis feeding the captured region.
2. Keep captured node counts constant across buckets, or use a ladder —
   pick one discipline and enforce it as a kernel-authoring contract.
3. Everything that changes per step lives in device buffers, never in kernel
   arguments (Strata's rule 2) — this single rule enables both patching and
   Metal-style dispatch caching.
4. Fuse by authorship where the model list is closed; verify every fusion
   against its unfused reference with a parity harness (Strata's
   `fusions_parity.cu` pattern) so fusion stays safe to land.
5. Treat dependent-launch overlap (PDL and analogues) as a per-edge,
   measured decision — and record removals as carefully as additions.
6. Indirection through slots/places wherever residency is dynamic; never
   capture a pointer you may need to move.

## 9. Failure modes the three designs are shaped by

Graph systems fail in characteristic ways, and each engine's rules read as
scar tissue from one of them. **Stale-address replay** — a buffer freed and
reallocated between capture and replay — is the failure Strata's
"allocated before capture, never reallocated" rule and grow-only workspace
policy exist to prevent; its HIP/VMM growth machinery is careful for the
same reason (growth happens between steps, at points where no captured
graph references the region, or through slots whose addresses do not
change). **Argument staleness** — the graph faithfully replaying last
step's position or page-table base — is the failure behind Strata's
buffers-not-arguments rule and NInfer's parameter patching: the two are
opposite cures (write the new value into the buffer the graph reads, or
rewrite the node's parameter to point at the new value), and an engine
should pick one cure per graph system and apply it uniformly, because
mixed discipline is how one field in one op ends up patched while its
neighbour is buffer-read. **Capture-time allocation** — an op allocating
inside the captured region, making replay addresses depend on allocator
state — is excluded by all three engines' zero-allocation hot loops
(Volume 11), which is a further reason allocator design and graph design
cannot be specified independently. **Shape creep** — a new model variant
introducing a node the chain did not have — is what NInfer's
constant-node-count contract and vLLM's partition rules police. Finally,
**the fallback that was never tested**: NInfer's destroy-and-recreate path
on `cudaGraphExecUpdate` failure and vLLM's breakable graphs both exist
because capture *will* occasionally fail in production conditions; an
engine whose fallback is "crash and restart" has not finished its graph
system. Ugla's ledger entry C1 is written to import exactly this checklist
into the HIP graph executor's design record before new consumers (batch
slots, expert-slot indirection) are built on it.
