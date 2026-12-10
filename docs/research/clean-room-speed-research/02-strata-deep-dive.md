# 02 — Strata Deep Dive

Strata is a memory-hierarchy engine disguised as an inference engine. Its
central problem is deliberately hostile: run very large sparse
Mixture-of-Experts models — headline Qwen3.8-Flash-Next / Qwen4-35B-A3B class
models with 24,576 routed experts (512 per layer × 48 layers), plus Tencent
Hy4-Flash, Ling, Inkling-2-Mini, Qwen3.5/3.6-35B-A3B, DeepSeek-style MLA
models, and an image (DiT) pipeline — on a consumer desktop with 6–32 GiB of
VRAM, 32–128 GiB of RAM, and an NVMe SSD, at speeds a datacentre engine would
be proud of. Its answer, stated in `docs/HOW_IT_WORKS.md`, is tiering: the GPU
holds what every token needs plus the hottest experts; RAM holds every expert
pinned; the CPU computes cache misses *in parallel* with the GPU instead of
feeding them over PCIe; and the SSD holds only a giant n-gram/PLE lookup
table read a few 90-byte rows at a time.

Everything else follows from that one decision. Most of Strata's 2,983 files
under `engine/` exist to decide *where* a byte lives, *when* it moves, and
*which processor* touches it — and to make the common case (the expert is
already resident, the prefix is already cached, the draft is accepted) cost
almost nothing. Where NInfer (Volume 01) refuses generality, Strata refuses
*stasis*: nothing in its memory hierarchy is allowed to sit in the wrong tier
when measurement says it should move.

Evidence throughout is the tree at
`7db50583baa0cb355bcb156cd51651260c771546`. Strata is by Niko1221 and
contributors, MIT-licensed, vendoring llama.cpp/ggml parts under their own
MIT notices (see Volume 00 for the full licence catalogue). Two design habits
explain most of the tree's size. First, **policy as headers**: hundreds of
tiny headers under `engine/include/strata/core/` (`kv_grow_rules.hpp`,
`pin_budget.hpp`, `low_vram_rules.hpp`, `draft_cap.hpp`, `q4_arch_switch.hpp`,
…) each encode one measured decision rule as pure, unit-tested functions, so
the hot loops stay free of heuristics and every rule has a `*_test.cpp`
beside the code that uses it. Second, **parity as a way of life**: nearly
every kernel has a `*_parity.cpp` pinning its arithmetic bit-for-bit (or to a
stated tolerance) against a reference — which is what makes aggressive kernel
rewrites safe to land.

## 1. Product shape and architecture

| Layer | Location | What it is |
|---|---|---|
| Desktop app | `app/desktop/` (Tauri) | One installer per OS; downloads the correct engine build for the detected GPU on first start. |
| Web host / UI | `app/host/` (Node) | Chat UI, Monitor (live tok/s, tier hit rates, VRAM), file handling. |
| Terminal + server | `terminal/` (Python) | `strata launch` / `strata connect`, the OpenAI- and Anthropic-compatible HTTP server on `127.0.0.1:8080`, MCP server, calibration and profiling tools. |
| Engine | `engine/` (C++20, CMake ≥3.24) | The subject of this volume. One source tree, six backends. |
| Tools | `tools/` | Profile builders (`make_profile.py`), quant/pack tools (`tools/squant/`, `tools/qwen4_mtp_strata_rt.py`), layout and release tooling. |

Supported model families each get a geometry and, where needed, a dedicated
engine path: Qwen Flash-Next/Qwen4 (`engine/src/core/`, `engine/src/kernels/`,
geometries in `engine/include/strata/core/geometries/` — `flash_next`,
`q4_lite`, `q4_mid`, `q4_big`, `q4_deep`), Qwen3.5/3.6 (`engine/src/qwen35/`),
Hy4-Flash GGUF (`engine/src/hy4flash_gguf/`), Hy4 native `.strata`
(`engine/src/hy4flash/`), Ling-2.5 (`engine/src/ling32/`), Inkling-2-Mini
(`engine/src/inkling2/`), DeepSeek-style MLA/spark (`engine/src/spark/`,
`engine/include/strata/kernels/mla_latent_attn.hpp`), and image generation
(`engine/src/image/`).

The build (`engine/CMakeLists.txt`, project `strata 0.1.78`, C++20) is a thin
orchestrator including per-backend files from `engine/cmake/backends/`, plus
`strata_geometry.cmake` (compile-time model geometry, `-DSTRATA_GEOMETRY=`,
default `flash_next`), `strata_ggml.cmake` (vendored ggml vs oracle ggml for
tests), and `strata_symbols.cmake`. Backends are mutually exclusive options.
CUDA requires sm_80+ and the build *refuses* older arches rather than
silently producing a slow binary. `STRATA_WINDOW_MAX_T` (auto = 64 on
Blackwell builds, 16 on HIP, 8 on CUDA) compiles the verify/batch window
width. A portable release mode pins an AVX2 baseline for ggml-cpu while
Strata's own AVX-512 kernels remain runtime-dispatched per file.

Headline measured results (the project's own docs, `docs/DETAILS.md`, RTX
5070 12 GB, Ryzen 5 7600, Qwen3.8-Flash-Next, MTP on): prompt processing
1,300–2,200 tok/s from 4K–128K context (≈1,300 at the full 262K), decode
43–93 tok/s depending on quant and context, speculative acceptance 2.4–3.2
tokens per verify pass, and the rule of thumb the whole design follows —
*more VRAM beats a faster GPU*, because each extra GiB holds ≈700 more
experts and every resident expert is CPU work that never happens.

## 2. Backends: six targets, one host codebase

| Backend | Build | Source strategy | Hardware |
|---|---|---|---|
| CUDA | `STRATA_ENABLE_CUDA` | Native `.cu` kernels in `engine/src/kernels/cuda/`, `engine/src/prefill/` | NVIDIA sm_80+ for the mainline (dedicated paths reach back to Pascal) through sm_120 |
| HIP (wave32) | `STRATA_ENABLE_HIP` | Same engine, HIP toolchain, RDNA-tuned kernels (`rdna_mmvq.cu`, `rdna_gr.cu`, `hip_unsloth_wmma.cu`, `hip_unsloth_dp4a.cu`) | gfx1010–gfx1201, Strix Halo gfx1151 |
| HIP (wave64 compat) | `STRATA_HIP_GFX906` | The CUDA sources themselves compiled as HIP through `include/strata/hip_compat/` | gfx906 (MI50 / Radeon VII), wave64 |
| SYCL | `STRATA_ENABLE_SYCL` → `engine/sycl/` | Separate CMake project; unported host sources + SYCL kernels; icpx + oneMKL | Intel Arc (Battlemage/Xe2 focus), experimental |
| Metal | `engine/metal/` (own project) | Shared host sources unchanged over a `metal_compat` shim + MSL kernels compiled at runtime | Apple Silicon M1+, macOS ≥15 |
| CPU-only | default | ggml-cpu experts + Strata AVX kernels, runtime ISA dispatch | AVX2 floor portable |

The porting strategy is the lesson: **compat shim, not fork**. The Metal
project compiles the shared host sources from `engine/src/` *unchanged*,
putting `include/metal_compat` first on the include path so CUDA-runtime
names resolve to a Metal device runtime (`engine/metal/src/gpu/runtime.cpp`,
metal-cpp). HIP does the identical trick with
`engine/include/strata/hip_compat/` (its own `cuda_runtime.h`, `cublas_v2.h`,
`cuda_fp16.h`, plus `dp4a_rdna1.hpp` intrinsics). SYCL follows the same
pattern. The payoff is that scheduling, caching, speculation, and sampling
logic exist once; only kernels and the device runtime are per-backend. An
optimisation to the shared loop — a better swap policy, a new draft source —
lands on every backend at once.

Inside CUDA/HIP, per-architecture specialisation is selected at runtime by
arch probes (`arch_probe.hpp`, `arch_defaults.hpp`, `sm75_series.hpp`,
`sm120_series.hpp`, `volta_forever.hpp`, `tc_sm75.hpp`): Pascal gets int8
paths and TQ lookup-table i8; Volta gets WMMA prompt attention; Turing gets
tensor-core GEMV; Ampere→Hopper gets tf32 MMA and cp.async double-buffered
dequant (`dense_q6k_cpasync.cuh`); Blackwell gets native NVFP4 decode and
64-row verify windows; AMD families get their own treatment (gfx906 wave64
DP4A/WMMA compat, RDNA2 community SDWA signed-byte dot under
`STRATA_AMD_COMMUNITY_TUNING`, RDNA3/4 fused prompt KQ and QSA score
swizzles, hipBLASLt/rocBLAS tuning tables in
`engine/src/prefill/hipblaslt_tuning.hpp` / `rocblas_tuning.hpp`). Runtime
arch probing with per-device default tables means the *same binary* picks
sane switches per card instead of shipping per-card builds. Absent, and
checked: no Vulkan, OpenCL, DirectML, or WebGPU backend — `engine/cmake/backends/`
contains only bridge, clean_p2(+neon), comm, cpu, cuda, hip, metal, mgpu,
quant, sycl.

For Ugla — a HIP-only engine on one AMD architecture family — Strata is the
only one of the three sources that has already solved Ugla's exact porting
problem, and its compat-shim discipline plus its gfx1151-tuned kernel
families are the most directly relevant backend evidence in this study
(Volume 12).

## 3. The request lifecycle

1. **Admission & conversation match.** The server hands tokens to the engine
   session (`engine/src/core/session.cpp`, `SessionState`). The conversation
   cache (§5) tries to reuse a parked conversation: exact token-prefix
   equality plus image identity plus steering mode are all required for a
   hit. Checkpoints snapshot not just KV but the GDN recurrent state, PLE
   history, QSA indexer tails, and block positions
   (`ConversationCheckpoint` in `conversation_cache.hpp`), so a resumed
   conversation recomputes *no* stateful layer. Periodic checkpoints are also
   taken *inside* long prompts (`prompt_checkpoint_grid.hpp`), so an
   interrupted 200K prompt resumes mid-prefill.
2. **Prefill.** New tokens are processed in chunks of up to 8,192 by the
   prompt kernels (§9): fused QSA/GDN prompt attention, BLAS or fused-KQ
   expert GEMMs, expert streaming over PCIe overlapped with attention, and a
   CPU share of expert rows computed on host cores concurrently. Only the new
   suffix is read.
3. **Decode — verify windows, not single tokens.** Decode never runs one
   token at a time. A window of up to `STRATA_VERIFY_MAX_T` rows (8 default
   CUDA, 16 HIP, 64 Blackwell) is assembled from drafts (MTP head, DFlash2
   block drafter, suffix/prompt lookup, n-gram — §10), then **one** pass over
   all layers verifies the whole window (`engine/src/core/verify.cpp`,
   `verify_kernels.hpp`). Accepted tokens commit; the first rejected
   position is corrected by the model's own logits. This is the single
   largest decode-speed lever: it amortises the per-token fixed cost of 48
   layers over 2.4–3.2 accepted tokens.
4. **Per layer, per window:** hyper-connection gated residual (`fused_gr`
   kernels) → mixer (GDN recurrent scan on 36 of 48 layers, QSA sparse
   attention on 12 — §4) → router (top-10 of 512) → expert split three ways:
   VRAM-resident grouped kernel, PCIe-share streamed to GPU, CPU pool in
   pinned RAM (§7) → shared expert + PLE embedding add → next layer.
5. **Head & sampling.** The LM head runs over the window rows; sampling is a
   fused GPU chain (§11). Emitted tokens stream back to the server;
   per-request tier statistics (`ram_blobs`, `file_blobs`,
   `drafts_offered/accepted`, `hit_rate`, `pcie_share`) are recorded for
   `/metrics` and the Monitor.
6. **Adaptation between windows.** The adaptive expert tier observes routing
   counts and swaps VRAM cache slots toward the current conversation (§7);
   the KV pool may grow into freed expert slots (`--kv-grow`, §5);
   conversation state is checkpointed for the next turn.

Why this shape is fast: state reuse is *total* (prefix reuse covers KV and
recurrent, convolutional, and indexer state, because all of it is
checkpointable bytes, not recomputed activations); the serial bottleneck is
attacked directly — `expert_cache.hpp`'s header records the measurement that
shaped the engine: CPU expert bytes were ~663 MB/token at ~40 GB/s ≈ 16 ms
of a ~53 ms token, 96% exposed because the residual chain is serial, so every
subsystem (VRAM expert cache, PCIe share, CPU/GPU overlap, speculative
windows) exists to shrink or hide that one term; and fixed costs are paid
once per window, not per token.

## 4. Attention and sequence mixers: QSA, GDN, MLA

Strata's headline models are hybrid: of 48 layers, 36 are Gated DeltaNet
(GDN) recurrent layers and 12 are attention layers (`graph.hpp`: "36 GDN
layers and 12 QSA, at indices 3, 7, … 47"). That hybrid is itself the biggest
attention saving: three quarters of layers carry O(1)-per-token recurrent
state instead of a growing KV cache.

### 4.1 QSA — sparse attention by selection

QSA does not attend to the whole context. An **indexer** first scores KV
blocks and selects a budget of cells; attention then runs only over the
selection. Contracts: `engine/include/strata/kernels/qsa.hpp` (indexer heads,
`idx_dim 128`, `idx_block 4`, `idx_top_k 2048` selection budget; selection
width `min(n_kv, idx_top_k + idx_block − 1)`), `native_qsa.hpp`,
`native_qsa_indexer.hpp`, `native_qsa_score.hpp`, `qsa_decode_attn.hpp`,
`qsa_prompt_attn.hpp`, `qsa_select.hpp`. Kernels: `qsa.cu`, `native_qsa.cu`,
`native_qsa_indexer.cu`, `native_qsa_score.cu`, `qsa_decode_attn.cu`,
`qsa_pattn.cu`, `qsa_prompt_attn.cu`, `qsa_select.cu`; Metal: `qsa.metal`,
`qsa2.metal`, `qsab.metal`, `qsa_prompt.metal`.

Mechanism: indexer scores are computed cheaply (a low-dim, 128-wide indexer
head with its own small KV — the "indexer tail" kept in checkpoints), top-k
block selection produces a compact id list, and the attention kernel gathers
only those cells from the paged KV pools. Cost per token is therefore roughly
constant in context length once the context exceeds the selection budget —
this is how 262K contexts decode at 50–60 tok/s on a 12 GB card (project's
own figures). A two-pass variant (`qsa_two_pass_*` tests) splits score/select
for very long contexts. Attention output is multiplied by a sigmoid gate from
the second half of the Q projection (`native_qsa_gate_apply`: q_full rows are
[query channels, gate channels], output = attn·sigmoid(gate)) — fused into
the attention epilogue rather than a separate pass. Per-family query-layout
swizzles (`gfx906_qsa_query_swizzle_probe.cpp`, bench
`2026-10-11-gfx1100-qsa-scores`) reorder indexer queries so score computation
reads KV in warp-friendly order — a small, very Strata detail: the *layout of
the question* is tuned per GPU family. RoPE carries YaRN scaling
(`rope_scaling.hpp`: the `mscale` temperature correction `1 + 0.1·ln(F)` is
applied in the scaling header, keeping long-context attention temperature at
its trained value without extra passes); `mrope.hpp` covers multi-axis RoPE
for vision.

Compared with NInfer's QSA (Volume 01, §2.2), the mechanism is the same
two-stage select-then-attend, but the engineering emphasis differs: NInfer
optimises the *union* of per-head selections and the graph-patchability of
the chain; Strata optimises the *gather* from a paged, quantised,
possibly host-resident KV pool and the per-family score layout. Volume 04
puts the two side by side.

### 4.2 GDN — Gated DeltaNet recurrent layers

Contracts/kernels: `gdn.hpp`, `fused_gdn.hpp`, `native_gdn.hpp`,
`native_gdn_preprocess.hpp`, `gdn_pairing.hpp`; CUDA `gdn.cu`, `fused_gdn.cu`,
`native_gdn.cu`, `megakernel_gdn.cu`; prefill `engine/src/prefill/gdn_chunk.cu`
(bench `engine/bench/gdn_chunk_bench.cpp`); Metal `gdn.metal`,
`gdn_prompt.metal`.

Decode is a recurrent state update: fixed-size state per layer, no KV growth,
fused into a megakernel variant (`megakernel_gdn.cu`) that keeps the whole
layer's small ops in one launch. Prefill uses the chunked parallel form
(`gdn_chunk.cu`): the sequence is split into chunks, each chunk's intra-chunk
part computed as matmuls (tensor-core friendly, WY representation — Metal
names its variant `gdn_cprep2`/`gdn_cstate2` with GC=32 simdgroup-matrix
scan) while inter-chunk state is carried by a scan. This converts an
inherently serial recurrence into GEMM-shaped work for long prompts — the
same chunkwise identity NInfer exploits (Volume 01, §6.1), arrived at
independently. The GDN layer's QKV/z/a/b projections are issued as *one* GEMM
(`gdn_fused_inputs` on Metal; `fused_gdn` on CUDA), and the gated-residual +
norm epilogues are fused (`native_gr_norm.hpp`, `native_gr_postops.hpp`,
`fused_gr.hpp`; kernels `fused_gr.cu`, `gr.cu`, `rdna_gr.cu`) — the "GR"
(gated residual / hyper-connection) machinery that wraps every layer.

### 4.3 MLA — latent attention

`engine/include/strata/kernels/mla_latent_attn.hpp` with
`mla_latent_attn.cu` (plus `mla_latent_attn_tc.inc` /
`mla_latent_attn_wmma.inc` tensor-core/WMMA variants) implements multi-head
latent attention: K/V are stored as a single compressed latent, so the KV
footprint per cell is the latent width rather than heads×dim, and the
up-projections are absorbed/fused per variant. Ling-2.5 additionally mixes
KDA (Zucchini Delta Attention) layers (`engine/src/ling32/`). For families that
need it, `native_flash_attn.hpp`/`.cu` provides a native flash-attention
(online-softmax, tiled) implementation — running max/sum rescaling over KV
tiles so no full score matrix is ever materialised — and the QSA prompt path
applies the same tiling discipline over the *selected* cells for prompt
chunks.

### 4.4 Shape specialisation

Kernels are compiled per **geometry** (`STRATA_GEOMETRY`,
`engine/include/strata/core/geometry.hpp`, `geometries/*.hpp`): head counts,
head_dim (256 for QSA KV heads; indexer dim 128), GDN dims, and expert shapes
are compile-time constants for the target family, letting compilers unroll
and size shared memory exactly. Runtime "native" variants (`native_*`) pin
llama.cpp-derived F32 arithmetic where bitwise parity with the reference
matters (headers state the pinned upstream commit). This is NInfer's
specialisation discipline in a softer form: per-family compile-time geometry
rather than per-exact-shape directories, traded for a much wider model list.

## 5. KV cache: quantised, paged, streamed, elastic

KV lives in per-layer pools addressed through a **page table** (`page_table`
+ `step` index arrays appear in every KV kernel signature, e.g.
`kv_append_q4_step` in `kv_q4.hpp`). Cells are one token × one layer. Kernels
never assume contiguity of a sequence's cells, which is what enables prefix
sharing, streaming residency, and elastic growth. Contracts: `kv_q8.hpp`,
`kv_q4.hpp`, `kv_fp8.hpp`, `kv_stream.hpp`; kernels `kv_q4.cu`, `kv_q8.cu`,
`kv_stream.cu`; Hy4 has its own `hy4flash_gguf/kv_cache.hpp`/`.cu`; Inkling's
variant is documented in `docs/INKLING_KV.md`.

### 5.1 Three storage precisions (plus FP8)

1. **INT8 (default, `--kv int8`).** Per-cell K and V in 8-bit with scales;
   1,056 B per cell (both heads, K+V) per the `kv_q4.hpp` header's
   accounting.
2. **Q4_0 with Hadamard rotation (`--kv q4_0`).** K and V are rotated by the
   orthonormal 256-point Walsh–Hadamard matrix H before q4_0 quantisation
   (block of 32: fp16 scale + 16 B codes = 18 B; 144 B per head per cell,
   576 B per cell total — ~45% smaller than INT8). Rotation spreads outlier
   channels over all 256 dims, making 4 bits usable. Because H is
   orthonormal and self-inverse, the query is rotated the same way
   (`<Hq,Hk> = <q,k>`, scores unchanged), attention output is rotated back,
   and only the rounding is lossy (project-measured: ~4% *faster* at 128K;
   perplexity +8–12% on long documents, needle tests pass —
   `docs/DETAILS.md`). The FWHT itself is a GPU kernel (`fwht256_cuda`,
   scale 1/16).
3. **K8V4 (`--kv k8v4`).** Keys stay 8-bit, values are rotated 4-bit: 23%
   less memory than INT8, more precise than q4_0 on long documents, prompts
   2–5% slower. A precision/memory middle point chosen per deployment.
4. **FP8 KV** (`kv_fp8.hpp`) for families/hardware where E4M3 storage is
   native.

The honest perplexity accounting in the project's own docs is worth noting:
Strata publishes the quality cost of its KV formats beside the speed gain,
which is the only way a per-deployment format choice can be made rationally.
Volume 06 compares this rotation approach with NInfer's folded-rotation
codecs and vLLM's FP8 KV.

### 5.2 KV streaming (host-resident KV)

`--kv-streaming` + `--kv-resident N` (default N=32768): the full KV lives in
a **pinned host copy** (`KvHostPools` in `kv_stream.hpp`); only the blocks
attention is about to read are resident in VRAM, in the same block granule
for both INT8 and Q4 ("the codes live in the host copy and the resident slots
like INT8's"). Append kernels write through to the host copy and to VRAM only
if the block is resident (`kv_append_q4_step(..., host)`). Cost: ~13.7 KB of
pinned RAM per context token (1.7 GB at 128K); benefit: VRAM that would hold
cold KV instead holds thousands more experts. Setup enables it from 64K
context when RAM allows; never under WSL (driver pinning limits). Host
registration strategy is tunable (`STRATA_KV_HOST_REGISTER`,
`kv_host_dma.hpp`, DMA batching in `dma_batch.hpp` / `docs/BATCHED_DMA.md`,
prefetch in `docs/KV_PREFETCH.md`).

### 5.3 Elastic KV growth (`--kv-grow`)

The KV pool takes VRAM only for cells actually reached; the expert cache
holds the rest and **gives slots back as the context grows**
(`kv_grow_rules.hpp`, `ink_kv_grow.hpp`, `ink_kv_reserve.hpp`).
Preconditions are checked and reported (single GPU, expert profile present,
whole KV in VRAM, all experts in RAM). On HIP it is implemented over virtual
memory management (`vmm.hpp`/`vmm.cpp` — reserve address space, commit pages
on growth); the HEAD-adjacent commit `5173db096` fixed its race: "the elastic
K/V maps a pool's chunks before it zeroes any of them" (`pool_grow`). It pays
on ≤24 GB cards at ≥128K context. On a unified-memory Strix machine the same
idea reads differently — the "tiers" share one physical memory — but the
*accounting* discipline (KV grows into expert-cache budget under explicit
rules, never by allocation failure) transfers directly; Volume 05 and
Volume 12 take this up.

### 5.4 Prefix and conversation caching

Checkpoints store KV as byte prefixes of the cell-major pools; segment pools
(`conversation_segment_pool.hpp`) share unchanged message-boundary segments
across branches (`docs/MESSAGE_BOUNDARY_CACHE.md`, reply-branch support in
`engine/src/program/`); spill to disk (`conversation_spill.hpp`,
`conversation_file.cpp`) parks cold conversations; and a shared-prefix pin
(`pin=N`) makes a checkpoint unevictable for fan-out queries. Eviction is LRU
over parked conversations with pinned exemptions (`window_evict.hpp`,
`park_pool_policy.hpp`). The contrast with NInfer is instructive: NInfer
caches *prefixes of token streams* inside one engine's pool with a
recovery-cost graph; Strata caches *whole conversations* (with all their
state) as parkable, spillable, branchable objects. The first optimises a
serving fleet's repeated prefixes; the second optimises a single user's
returning to a conversation — each correct for its product shape.

## 6. Quantisation: formats, codebooks, fused dequant

Strata is format-plural because its models arrive from many quantisers
(ISTA-DASLab GSQ-RCO, Unsloth, Gyro, its own SQ/S packs). Supported weight
formats include: **GGML K-quants** (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q5_0,
Q5_1, Q8_0 — super-block formats with per-block scales/mins; kernels templated
per format in `iq_kernels.cu` for grouped experts, ggml-cpu for host
experts); **I-quants** (IQ1_M, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL —
codebook formats; nibble/codebook decode in `iq_kernels.hpp`,
`expert_nibble.hpp`, CPU codebooks in `cpu/iq_avx{1,2,512}.hpp`); **GSQ /
Strata-native "S" formats** (S2/S4/S5/S6/S8 packs; the `.strata` container's
own quant layer in `engine/src/quant/`, built with *no ggml dependency* —
enforced by `tools/check_no_ggml.py`; Q4S, the SYCL/HIP parity target,
`q4s_header.hpp`; Q4M, Metal `.strata` experts); **FP formats** (FP16/BF16
dense, FP8 E4M3, MXFP8 prompt GEMM, **NVFP4** with a native Blackwell decode
path `nvfp4_decode_sm120.cu` and CPU AVX2/AVX-512 fallbacks); **Trellis/TQP**
(TQP5/6/7 pair-trellis on Metal, TurboQuant-style TQ on CPU); and **INT8
experts** (dense i8 tensor-core path `dense_i8_tc.cu`).

Per-file reality (from `docs/QUANTS.md`): in Unsloth packs the routed experts
differ per file (e.g. UD-Q4_K_XL: gate/up Q4_K, down Q5_1, with Q8_0 islands
in layers 2/4/30/46/47) while attention/SSM/shared/PLE/embedding stay Q8_0 and
the router stays F32 — the engine dispatches *per tensor, per layer*, not per
file. This per-matrix scheme selection is the same conclusion NInfer reaches
by conversion-time layout choice and vLLM by compressed-tensors scheme
declaration (Volume 06).

The core trick is identical across all three engines: weights are **never
dequantised to a scratch buffer for decode**. The grouped expert kernels and
GEMV kernels read packed bytes and expand values in registers/shared memory
inside the multiply loop (§8). The activation side is quantised once per row
(Q8_1 blocks) and reused across all experts of the layer — dequant cost is
paid on weights only, and even that is folded into the dot product. The
prompt path is the deliberate exception: for large token counts the FP16 path
(dequantise experts to FP16, call BLAS) or fused-KQ MMQ-style kernels win,
and `docs/QUANTS.md` tabulates per-format × per-backend which prompt path
runs. Formats cost nothing unless used: kernels for unused formats are still
loaded (the engine loads its whole binary's kernels at start so no launch
ever waits on module load), and format instances are added per grouped kernel
only where a shipped file needs them (e.g. the Q6_K gate/up instance: +19 KB
of sm_60 code, measured to change expert-cache slot counts by zero).

Strata's own packs are produced by its quant tooling (`tools/squant/`,
`terminal/tools/quant_formats.py`, the `.strata` writer) using routing-aware
calibration in the GSQ-RCO style: experts are quantised with error
compensation informed by real routing/activation data, and per-layer mixed
precision (the Q8_0 islands above) is allocated where sensitivity demands it.
Expert *pruning* is also a pack-level technique: the Coder pack keeps 256 of
512 experts per layer chosen on code/agent/vision data, halving RAM with the
same top-10 routing. Host dequant references (`dequant.hpp`, `dequant_bf16.hpp`,
`dequant_s2.hpp`) plus golden-vector parity (`quant_parity.cpp`,
`golden_x86.txt`) pin x86 and GPU dequant to identical results, which is what
allows the same pack to run on every backend.

Why it is fast: decode of an MoE token is pure weight-bandwidth — a token
reads ~1.2–2.5 GB of expert bytes depending on format (`docs/QUANTS.md`
table). Every bit removed from the format is a bit not read from
RAM/VRAM/PCIe. Fusing dequant into the dot product means the *packed* size is
also the *traffic* size — there is no FP16 shadow copy doubling bandwidth —
and codebook formats (i-quants) trade a register LUT for bytes, the right
trade when bandwidth, not ALU, is the wall.

## 7. MoE expert tiering: the heart of Strata

A Flash-Next-class model has 24,576 experts; a token routes to 10 per layer ×
48 layers = 480 expert evaluations, but the union over a conversation is
Zipf-distributed — a few thousand experts do most of the work. Strata's whole
design is an exploitation of that distribution.

### 7.1 The tiers

1. **VRAM expert cache** (`engine/src/core/expert_cache.cpp`,
   `expert_cache.hpp`). Slots of packed expert blobs in VRAM, indexed by a
   residency table answering `(layer, expert) → slot | −1` (`kNotResident`).
   Filled initially from a **profile** (`profile.bin`, magic `STRP`, written
   by `tools/make_profile.py` from routing traces): pairs ranked by routing
   frequency. The header records why: leave-one-out cross-validated hit rate
   0.6447 at 4,105 slots, vs 0.4864 for naive compulsory-miss filling — the
   profile is worth ~4 ms/token of CPU drain. Only 4.6% of (layer,token)
   pairs have all ten experts resident, so the design is a per-expert
   three-way split, never a per-layer grouped shortcut.
2. **PCIe share** (`--pcie-frac`, `pcie_share_rule.hpp`). A tunable fraction
   of misses is *copied to the GPU and computed there* instead of computed on
   CPU — the right choice depends on link speed vs CPU speed, hence
   `--calibrate` measures it per machine.
3. **CPU pool in pinned RAM** (`cpu/pool.hpp`, `pool_plan.hpp`,
   `engine/src/core/pinned.cu`). All experts live in page-locked RAM; the CPU
   computes misses **in place, concurrently with the GPU's resident
   experts**, and results join at the layer's accumulation. Thread placement
   is deliberate: `--pool-workers`, NUMA-aware pool (`cpu/numa_pool.hpp`),
   cgroup awareness (`cpu/cgroup_cpu.hpp`).
4. **File tier** (low-RAM modes): experts mmap'd from `experts.bin`/GGUF;
   Linux adds zero-copy page-cache compute (`STRATA_COLD_OVERLAP` — compute
   CPU experts *directly from the page cache* when all three tensors' pages
   are resident, with no staging copy at all), I/O prefetch threads with
   router lookahead (`STRATA_IO_PREFETCH`, gated by a usefulness judge every
   16 windows), and sequential readahead — measured in `docs/DETAILS.md` as
   cutting follow-up turns from ~65 s to ~25 s in the fault-bound regime.
5. **Peer/remote experts** (multi-GPU, §12): experts resident on another card
   computed there (`peer_experts.cpp`, UniEP multicast).

### 7.2 The adaptive tier

The static profile is only the starting point. With `--adapt-every N`,
routing counts (decayed, `--adapt-decay`) are accumulated per window and
every N windows the cache **swaps**: cold resident experts are evicted for
hot non-resident ones (`--adapt-swaps`; default curves differ for tiny
(<15%) and mid (15–65%) caches and per backend — CUDA's mid curve is on,
HIP's off, both from measurements quoted in `docs/DETAILS.md`).
`--adapt-async 1` moves swaps to a helper thread between windows. The
learned state can be persisted (`expert_profile_save`,
`rank_learned_profile` in `expert_cache.hpp`: residents first, then by heat,
then by prior rank) so the next start begins where the last ended. An
exchange-rotation mode (`STRATA_EXCHANGE_ROTATE`,
`docs/EXCHANGE_ROTATION.md`, `exchange_storage.hpp`) hands buffer ownership
over instead of copying the evicted blob back to RAM. A parallel RAM-side
adaptation (`STRATA_RAM_ADAPT`) keeps the *host* copy's hot set aligned too.
Disjoint-cache and foresight variants are also in-tree
(`docs/DISJOINT_EXPERT_CACHE.md`, `foresight_swap.hpp` — swap decisions that
look at predicted future routing), plus router lookahead
(`router_lookahead_v2.hpp`, `route_prior.cu`) which predicts next layers'
experts early enough to prefetch them from file/RAM tiers while the current
layer computes.

Routing itself is fused: router kernels (`router_top10.cu`,
`native_router.cu`) compute the gate GEMV + top-10 in one pass; grouped
execution then sorts/batches the window's routed experts by residency and by
expert id (`mmq_resident_sort.hpp`, `moe_wave_plan.hpp`) so each resident
expert is launched once for all rows that need it, and CPU rows are packed
into per-expert batches for the pool (`batch_rows.hpp`). Sizing is decided by
`device_free_bytes()` in `expert_cache.hpp`: free VRAM after dense weights,
KV plan, and reserves — with special accounting on unified-memory systems
(MemAvailable − 6 GiB headroom instead of `cudaMemGetInfo`, which ignores the
page cache there) and an NVML cross-check option on Windows/WDDM.

Why it is fast: the expected cost of a token is
`hit_rate × GPU_cost + (1−hit_rate) × max(CPU_cost overlapped, PCIe_cost)`
instead of the sum of all experts from the slowest tier. Raising hit rate
(profile + adaptation), overlapping the miss path (CPU pool beside GPU), and
shrinking miss cost (PCIe share, prefetch, zero-copy) are three independent
multipliers on the same term — and Strata pursues all three, with
measurements, per machine, via `--calibrate`. NInfer's expert cache
(Volume 01, §5.2) pursues the first and third with a slotted upload pipeline;
Strata adds the second — *computing* the miss where it lies — which is the
option that only exists because its CPU kernels are first-class (§13).

## 8. GEMM/GEMV kernels and fusion

Decode is GEMV/small-GEMM shaped: a handful of rows against huge weight
matrices. The kernel inventory (`engine/src/kernels/cuda/`): `s_gemv.cu` /
`s_gemv_pair.cu` — the S-format GEMV; the *pair* variant processes gate+up
together, reading the activation row once and keeping both accumulations in
registers, halving activation traffic for the SwiGLU pair. `s2_gemv.cu`,
`s2_gemv_fast.cu`, `s2_gemv_q8.cu`, `s2_gemv_quads.cu` — successive
refinements: Q8-activation dots, quad-row processing (four output rows share
one weight read where the window allows). `bf16_gemv.cu` — dense BF16 GEMV.
`native_mmvq.cu` — MMVQ kernels: the verify window's rows are processed as a
small matrix against quantised weights, with an interleaved activation
layout (`docs/MMVQ_IL_TABLE.md`) chosen so each warp's lanes read consecutive
nibbles without bank conflicts. `vhead_bitplane.cu` — the LM head over a
248K vocabulary using a bit-plane weight layout: the head is the single
largest dense GEMV per token, and bit-planing lets the kernel stream it as
integer planes with DP4A dots. Tensor-core decode variants exist where the
arch pays (`moe_tc_kq_w64.cuh` wave64 KQ, `dense_i8_tc.cu`, Blackwell NVFP4
TC decode).

Inner loops are built on 128-bit vector loads of packed weights, DP4A
(`dp4a.hpp`, `hip_unsloth_dp4a.hpp`) for integer formats on pre-TC hardware,
WMMA/MMA fragments on TC hardware, and `__shfl` warp reductions. Prompt GEMM
(`engine/src/prefill/gemm.cu`, `wmma_gemm.cu`, `gdn_tc.cuh`,
`gemm_mxfp8.cuh`) uses tiled tensor-core GEMMs for dense projections, with
three expert strategies — FP16-dequant+BLAS (cuBLAS/hipBLASLt/rocBLAS with
per-arch tuning tables), fused-KQ MMQ-style kernels that keep weights packed,
and TC-native formats (`moe_fp8_mxf_tc.cu`, `moe_fp4_tc.cu`,
`dense_fp4_tc.cu`) — chosen by rule headers (`fused_tile_rule`,
`fp16_rows_rule`, `fewrows_rule`): below a row threshold the "few-rows" route
sends a chunk back to decode-style kernels because a full GEMM tile would be
mostly padding.

The fusion inventory (each removes a full read+write of an intermediate):
gate+up pairing and down-projection epilogue accumulation into the residual;
gated-residual + RMSNorm + hyper-connection mixing (`fused_gr.cu`, `gr.cu`);
the GDN whole-layer megakernel (`megakernel_gdn.cu`) and fused GDN; the
router chain (GEMV + top-10 + prior/lookahead); QSA gate-apply fused into the
attention output; RoPE fused into Q/K production; elementwise glue
(`elementwise.cu`, `cvec.cu`). Launch discipline: all modules loaded at
engine start on CUDA (lazy loading would make first-use latency
unpredictable; on HIP the opposite choice is exploited — code objects load on
first use, so wider window instantiations cost nothing until used); separate
compute/copy streams with events only at true dependencies; and PDL
(`pdl.hpp`/`pdl_parity.cpp`) letting a kernel's successor start before full
drain on supporting hardware.

## 9. Prefill: reading long prompts at 1,000–2,200 tok/s

Prompts are processed in chunks of up to **8,192 tokens**
(`docs/HOW_IT_WORKS.md`). Chunk size is not fixed: a host-memory planner
(Linux file tier) picks chunk and ring sizes minimising predicted bytes read
given page-cache size, drive class, and PCIe link (`STRATA_PREFILL_HOST_PLAN`,
logging e.g. "chunk 8192 -> 3840"), and `--prefill N` /
`STRATA_PREFILL_RING` override. On layer splits, `--prefill-pipe` pipelines
chunks across cards.

Per chunk, per layer (`engine/src/prefill/prefill.cpp`, `gemm.cu`,
`moe_fused*.cu`, `gdn_chunk.cu`): dense projections as tiled TC GEMMs; GDN
layers in their chunked WY form; QSA layers with prompt attention over
selected cells; **expert streaming overlapped with attention** — the next
layer's experts stream over PCIe *while* the current layer's attention runs,
implemented via stage/lend machinery (prompt stages borrow expert-cache slots
as staging — "lend regions" — and the resident-budget logic reserves RAM for
exactly those borrowed slots' experts so a long prompt reads them from RAM,
not file: `docs/DETAILS.md` on `STRATA_SPLIT_LEND_RESERVE`); a **CPU share**
of prompt expert rows computed by the CPU pool concurrently
(`STRATA_PREFILL_CPU_SHARE`, on by default where it applies) — prefill, like
decode, uses the whole machine; and expert GEMM strategy per chunk chosen by
rows-per-expert (few-rows route vs real GEMM).

Prefill of a 262K prompt takes minutes, so it is *preemptible*:
`engine/src/program/prefill_yield.hpp` lets decode requests interleave, and
periodic prompt checkpoints (`prompt_checkpoint_grid.hpp`) persist mid-prompt
state — including the prompt plan (chunk size, lend layout, pipe value) — so
a resumed read continues in identical chunks. Conversation reuse means
follow-up turns only prefill their new suffix. Numbers (project's own,
`docs/DETAILS.md`, Q2_0 pack): 2,171 tok/s at 32K, 2,126 at 64K, 2,107 at
128K, 1,304 at 262K on an RTX 5070/Ryzen 7600 — prompt cost grows far slower
than context, because QSA selection caps attention work and expert streaming
is bandwidth-pipelined rather than latency-exposed.

## 10. Speculative decoding: four draft sources, one verifier

Strata's decode is *verify-centric*: the main model always has the last word,
and four independent draft sources compete to fill the verify window.
Controller: `engine/src/spec/controller.cpp`; policy: `draft_policy.cpp`;
sources: `draft_source.cpp`; contracts in `spec_proposal.hpp`, `spec_prob.hpp`,
`draft_cap.hpp`, `gated_proposal.hpp`.

**Source 1 — the model's own MTP layer** (`engine/src/core/mtp.cpp`,
`mtp_head_rule.hpp`). The built-in multi-token-prediction head drafts up to 3
tokens (`--spec 4 --spec-min-p 0.5` are setup defaults: depth and the
confidence threshold for extending a draft). The MTP head itself is heavily
optimised: its forward is captured into CUDA graphs per step count
(`prefill_exec_`, `round_exec_`, `step_exec_` arrays in `mtp.cpp`), its hidden
norm can be per-stream (`--mtp-hnorm stream`), and its draft vocabulary can
be restricted to a script subset (`--draft-vocab`: en/cyrillic/fr/latin —
worth +10–26% on matching languages in `docs/DETAILS.md`, ~110 MiB VRAM
saved, because the draft head's output projection shrinks). Measured
end-to-end (project's own): 2.4–3.2 tokens accepted per verify pass,
1.6–1.8× wall-clock.

**Source 2 — DFlash2 block-diffusion drafter** (`engine/src/core/dflash2.cpp`,
kernels `dflash2.cu`; weights by Inco AI/z-lab, Apache-2.0; two kernels
adapted from tjm8874's MIT implementation, per `notices/`). Instead of
drafting autoregressively, it denoises a whole block of future tokens in
parallel, conditioned on **taps** — hidden states harvested from selected
layers of the main model during its forward (the Metal window exposes the
same tap machinery: `taps_enable`, `tap_deliver`). Its drafts are also
graph-captured per block size (`exec_`, `exec_tree_` — a tree mode verifies
branching drafts). Used by the Inkling engine as its primary drafter and
available to the Qwen path.

**Source 3 — suffix / prompt lookup** (`engine/src/spec/suffix_drafter.cpp`).
When the reply repeats the context (code edits, quoted text), the
continuation is drafted by matching the recent suffix against the
prompt/history and copying what followed last time — up to 5 tokens. It is
*gated by measurement*: the controller tracks acceptance and cost per source
and only offers lookup drafts where they pay (docs: code edits 6–11% faster,
other text unchanged). `--lookup-chain-min` sets the shortest match the chain
extension uses (default 3).

**Source 4 — n-gram / PLE-coupled drafts.** The n-gram machinery of the PLE
table (§11) doubles as a statistical drafter (`coupled_draft.hpp`,
`ink_draft_rule.hpp`): cheap host-side proposals from token n-gram
statistics, verified like everything else. Hy4's engram system plays the
same role there.

Verification (`engine/src/core/verify.cpp`, `verify_kernels.hpp/.cu`,
`tree_verify_kernels.cu`): one forward pass over the window rows produces
logits for every drafted position; acceptance is the standard speculative
rule (accept while the target's sampled/greedy token matches the draft, emit
the target's own token at the first divergence, plus the bonus token).
`row_top_prob` and its split variant (8 blocks/row, bitwise-identical
reduction order — the header is explicit that the split kernel is *bitwise*
`row_top_prob`) give the probabilities the probabilistic acceptance test
needs without a second pass. Tree verification handles branching draft sets
(DFlash2 tree mode). Admission control (`gated_proposal.hpp`) decides whether
a proposal is even worth a window slot, and per-source statistics feed the
draft policy that sizes each source's contribution (`draft_cap.hpp`).

A determinism note the project documents honestly: drafting changes *which
kernel shapes* run, and for i-quant CPU experts one-token and multi-token
groups round differently — so temperature-0 output can legitimately differ
between draft configurations. `STRATA_IQ_MT_MIN=1` forces multi-token kernels
everywhere to remove that dependence (at 1–3% decode cost).

Why it is fast: verification cost is dominated by expert bytes, which are
*shared* across window rows (a resident expert is read once for the whole
window). Drafting therefore converts spare arithmetic into tokens at
near-zero marginal bandwidth — the exact opposite trade from naive decoding,
and the reason acceptance rate, not draft cost, is the metric the controller
optimises. Volume 08 compares this competitive multi-source design with
NInfer's cost-model-governed single framework and vLLM's pluggable
speculators.

## 11. Sampling, graph capture, and launch discipline

The sampler's chain order is pinned to llama.cpp's (issue #53, both headers
say so): **penalties → top-k → top-p → min-p → temperature → pick**, one
penalties stage, temperature *after* truncation. Contract:
`engine/include/strata/kernels/sampler.hpp`; kernel: `sampler.cu`; Metal:
`sample.metal`. Three implementations share one tail: **split top-k**
(default) — the vocabulary (248,320 logits) is cut into 4,096-logit blocks
spread over the whole GPU; each warp keeps the top-k of its 1,024 logits in
registers, blocks merge, and `sampler_split_merge_kernel` runs the tail (this
exists because the naive one-block-per-row sampler kept a row on one SM of
170 and walked the full vocab k times); **one-block sampler** (k rounds of
block argmax, kept for small cases); and the **warp tail**
(`sampled_tail_warp`) — top-p (double-precision cumulative), min-p,
temperature scaling, and a single Philox draw, executed identically by all
lanes so there is no divergence in the pick. Top-k is capped at 64
(`kSelMax`); greedy (temperature ≤ 0) bypasses to argmax — on Metal, sampling
can be *inside* the captured window graph with greedy as "the in-graph
argmax". Penalties read a per-row history window. A prior bug is preserved in
the header as a lesson: an early version ran sampling in *one thread per
token* and made temperature-bearing requests ~30× slower than greedy.

Graph capture (`engine/include/strata/core/graph.hpp`, `graph.cpp`): a
`GraphRegistry` capturing layer bodies keyed by `(LayerType, n_tokens)`,
replayed via `CapturedGraph::launch`. The header records three *measured*
rules that define the design: (1) the completion wait must **poll an event**
(a driver query), never spin on memory — on Windows the display driver
batches submissions and a pure memory spin never flushes (5.9M spins in
500 ms measured; the event poll costs 0.021 ms); (2) a graph re-reads its
**input buffers** at replay but **not its kernel arguments** — so anything
that changes per step (position, page-table base, token id) must live in
device buffers, never in arguments; (3) all buffers a captured body touches
must be allocated before capture and never reallocated — fixed addresses are
the caller's obligation. Motivation, measured: 10–22 µs of host cost *per
driver call*, ~0.1 ms per 8-submission layer — at 48 layers that is the
difference between a launch-bound and a compute-bound decode. MTP and
DFlash2 keep their own per-shape graph-exec arrays for the same reason.
Metal's equivalent discipline is command-buffer reuse with pre-bound buffers
(§14); SYCL uses its own session windows (`bmg_window_session.hpp`).

Absent, and checked: no torch.compile, Triton, or XLA anywhere in the engine
build — "graph capture" in this tree always means CUDA graphs (or Metal
command-buffer caching), never a compiler graph transform. All kernels are
hand-written CUDA/HIP/MSL/SYCL.

## 12. Weight loading, I/O, memory management, and scheduling

### 12.1 Formats and readers

**GGUF** (native packs): `gguf_reader.hpp`, `gguf_split.hpp` (multi-shard);
Metal's lean reader `gguf_lite.cpp`; the vendored converter
`engine/third_party/strata-gguf-py/` turns HF checkpoints into GGUF.
**`.strata`** (Strata's own container): `strata_reader.hpp`,
`strata_layout.hpp` — a sectioned file (6 sections) with 4 KiB-page alignment
in v1.x files up to 0.2.22 and a 16 KiB layout for newer Inkling packs; the
layout header's job is to *prove* which layout a file is (strict checks on
section ids, alignment, ranges, overlap) and refuse ambiguity rather than
guess — alignment is what makes direct mmap/pinned registration of sections
possible. Sections hold dense weights, experts (`experts.bin` companion in
some packs), the profile, and an engram/PLE hash. `model_family.hpp` /
`family_layout.hpp` detect family and per-tensor layout so one loader serves
all packs; safetensors is read directly only where a family ships it
(Inkling's `ink_safetensors_loader.h`, DFlash2's `dflash2.safetensors`).

### 12.2 Loading discipline: mmap first — the opposite of NInfer

Experts are memory-mapped from `experts.bin` or the GGUF shards in place;
what happens next depends on the memory mode (normal: copy all experts into
pinned RAM; resident: copy only the non-GPU ones; budget: copy the hottest N
GiB of the missing ones; mapped: compute from the mapping). Startup readahead
(`madvise`/`posix_fadvise` WILLNEED in 128 KiB steps over weights and MTP
files, `STRATA_READ_AHEAD`, `STRATA_FILL_AHEAD=256`) hides cold-drive
latency; downloads are SHA-256-verified, 16-connection, resumable. The
`.strata`/GGUF layouts are designed so tensor bytes can be consumed at their
file offsets — GPU uploads go straight from mapped/pinned source to device,
and the Linux cold-overlap path computes CPU experts directly from the page
cache with no staging copy at all.

Pinning is budgeted (`pin_budget.hpp`, `pinned.hpp`, `pinned_ring.hpp` — a
ring of staging buffers reused for PCIe transfers), with reserves kept for
the driver (Windows: 640→160 MiB ladder, `STRATA_PIN_RESERVE_MIB`) and a named
failure (`[pinned-memory-exhausted]`) instead of an OOM crash. Large pages
are used where the OS grants them.

### 12.3 Allocators and arenas

All non-expert weights are placed once in a single **dense arena** at load;
nothing in the hot loop allocates device memory (a precondition for graph
capture). On HIP, elastic pools are built on virtual memory (`vmm.hpp`):
address space reserved up front, physical pages committed on growth — the
mechanism under `--kv-grow` and elastic VRAM. Workspace arenas (prompt
workspace, §14; verify scratch such as `row_top_prob_scratch_bytes`) are
persistent buffers grown monotonically to the high-water mark and then reused
forever. The expert RAM copy is one pinned allocation; conversation
checkpoints use segment pools so parking/unparking many conversations does
not fragment the heap; `release_free_heap()` (glibc `malloc_trim`) hands
freed checkpoint memory back to the OS when RAM gates are tight. The
fragmentation stance is uniform: long-lived, size-classed pools everywhere;
per-request allocation confined to host-side metadata. VRAM elasticity
(`--vram-elastic`, 512 MiB segments) is the one place device memory is
deliberately returned mid-session.

### 12.4 The SSD tier: the PLE n-gram table

The largest single structure in the system is not a weight: the
per-layer-token-embedding table is 51.2e9 elements / 28.8 GB
(`engine/include/strata/kernels/ngram.hpp`: 320,001,536 rows of 160 values,
90 B/row as IQ4_NL). It is *never* loaded. Each token needs 16 rows (from a
host-side hash of the last 3 token ids — multiply/xor in 64-bit, `%
vocab_size` against prime-ish vocab sizes, EOS propagation rules all pinned
by `ple_parity.cpp`), read through the OS page cache from the mmap'd GGUF
shard (`PleTable`, `PleReader` in `engine/src/ngram/`). A few KB of random
reads per token against an OS-cached file is the entire cost — a deliberate
trade of SSD capacity for 28.8 GB of RAM nobody has to buy. Hy4's engram
(`engram.hpp`, `engram_io.hpp`) is the same idea for its hash-embedding
table. I/O prefetch runs on its own threads (`STRATA_IO_PF_THREADS=8`) doing
whole-blob `pread`s; file reads use a direct-file layer
(`engine/src/platform/direct_file.cpp`) with I/O priority control so expert
streaming does not starve the OS; NUMA and cgroup topology are probed before
budgets are set.

### 12.5 Scheduling and batching — and a deliberate absence

Strata is a local engine: its primary regime is **one interactive
conversation**, and its "batch" is first of all the speculative window (§10).
On top of that, `--serve` supports true multi-sequence batching: **batch
slots** (`--batch N`) — N independent sequences share one engine, each slot
owning its session state, windows formed per slot and run through the same
kernels with per-slot sampling (on Metal, `run_slots` runs S one-token rows
each in its own state; slot state is swapped by exchanging buffer *contents*
because cached dispatches point at fixed buffers); and **batch groups**
(`--batch-groups`) — slots grouped so their rows form one wider window (up
to the compiled `STRATA_VERIFY_MAX_T` — 64 on Blackwell builds, built for
"four pipelined groups of 16 slots = 64 slots on a four-card split",
`docs/BATCHING.md`), amortising dense-layer cost across users.

There is **no preemption/priority scheduler** in the vLLM sense: no priority
queue, no preempt-and-recompute, no chunked-prefill scheduler thread (checked
in `engine/src/program/`: `generate.cpp` plus yield/checkpoint logic).
Preemption exists only as *prefill yielding* (`prefill_yield.hpp` — a long
prompt yields between chunks to decode work) and request-level unload/load.
For a single-user desktop engine this is a deliberate absence: the latency
target is one user's token stream, and continuous-batching machinery would
tax exactly that. The default serve loop is serial per request — `adapt wait
+ verify + commit/emit + draft + adapt join + other` (the
`STRATA_DECODE_TIMING` breakdown in `docs/DETAILS.md`) — and adaptation
(expert swaps) is scheduled *between* windows, optionally on a helper thread
(`--adapt-async`), so cache maintenance never blocks a token.

### 12.6 Multi-GPU: three strategies

1. **Layer split** (`engine/src/split/`, `docs/SPLIT_ENGINE.md`): layers
   partitioned across cards; activations flow card→card; prompt chunks
   pipeline (`--prefill-pipe`). Per-card defaults and split rules are policy
   headers. This is the consumer route (mixed cards, e.g. 4090+3090).
2. **Expert parallelism / UniEP** (`engine/src/comm/uniep.hpp`,
   `uniep_kernels.cu`): experts sharded across cards, routed tokens
   dispatched to the owning card, with multicast
   (`STRATA_UNIEP_MULTICAST`) when several cards need the same expert. Peer
   experts are the two-card special case: a miss on card A can be computed on
   card B where it is resident.
3. **Tensor/data parallel** (`engine/src/tp/`): NCCL/MPI runtimes with packet
   tests — present, tested at transport level, clearly the least productised
   of the three.

Supporting all three is the **mgpu layer** (`engine/src/mgpu/`): topology
probe (PCIe link widths *measured*, not assumed — `pcie_link.cpp`,
`probe_kernels.cu`), placement planner (`placement.cpp`), transport choice
(`transport_choice.cpp` — P2P vs staged-by-host per link), and per-device
guards. The planner, not the user, decides which strategy a given card set
gets. VRAM elasticity as scheduling: `--vram-elastic` allocates the expert
cache in 512 MiB segments; `POST /v1/vram {"reserve_mib": N}` shrinks it
between requests (those experts fall back to CPU) and `null` regrows it —
the engine trades decode speed for coexistence with other GPU programs
without a restart. Idle unload + lazy load + `min_free_vram_mib` gating
complete the "good citizen on a shared desktop" story.

Transfer discipline across all of it: pinned staging rings for all H2D
expert traffic; async copies on separate streams with event joins only at
layer boundaries; KV host pools written through during append rather than
copied back; on unified-memory backends (Metal, GB10) the copy disappears
entirely and budgeting switches to MemAvailable accounting (`uma_cache.hpp`,
`hip_uma_guard.hpp`). Synchronisation avoidance is a stated invariant — the
graph header's "zero synchronization calls in the layer loop" rule, and
decode timing separates `adapt wait` precisely so accidental syncs are
visible.

## 13. CPU kernels, threading, and precomputation

The CPU pool is a first-class compute backend, not a fallback
(`engine/include/strata/kernels/cpu/`). ISA-tiered quant dots:
`iq_avx512.hpp`, `iq_avx2.hpp`, `iq_avx1.hpp` and the matching `kq_avx*.hpp`
(K-quant) families, plus `nvfp4_avx512/avx2` — dispatch at runtime per CPU
(CPUID); portable release builds ggml-cpu at an AVX2 baseline while Strata's
own kernels keep their AVX-512 variants behind checks. The vendored
strata-ggml CPU backend (with AMX support) computes i-quant expert rows on
x86; on aarch64 (GB10) `portable.cpp` stands in for the AVX kernels and NEON
dot products in ggml-cpu do the work. Pool mechanics: `pool.hpp` (worker
pool), `pool_plan.hpp` (row partitioning), `pool_quant.hpp`,
`expert.hpp`/`native_expert.hpp` (one expert row's computation),
`expert_layout.hpp`, `row_prefetch.hpp` (software prefetch of the next expert
rows — CPU caches are managed explicitly because expert access is random),
`hadamard.hpp` (CPU FWHT for KV-Q4/PLE rotations), `tq_cpu.hpp`. Worker count
is a tuned parameter (`--pool-workers`; on hybrid CPUs fewer can be faster —
E-cores are detected and calibration measures it), with NUMA-aware sharding
(`numa_pool.hpp`) and cgroup CPU limits respected (`cgroup_cpu.hpp`).

Precomputation is a technique in its own right: the expert profile (§7);
activation scales/sums (per-16 sums precomputed in the prepared-activation
layout, §14); RoPE tables; draft-vocab subsets (`terminal/tools/draft_vocab.py`
builds the script subsets offline); BLAS tuning tables (rocBLAS/hipBLASLt
per-shape choices shipped as headers); router priors (`route_prior.cu` —
per-layer routing priors folded into the router kernel); and eager kernel
loading so no first-use cost lands inside a request. Lookup tables recur as
a speed technique: codebook quantisation (i-quant LUTs in registers/shared
memory), TQ LUT int8 (`tq_lut_i8.cuh`), the MMVQ interleaving table, per-series
default tables, and the giant PLE table itself — the engine repeatedly trades
a table read for arithmetic or for bytes moved, whichever is scarcer on the
target.

The threading model is one serial decode thread per request (the residual
chain is serial; parallelism lives *inside* layers: GPU kernels + CPU pool),
plus CPU pool workers, I/O prefetch threads, an optional adapt-async helper,
the server's request threads, and per-card threads in multi-GPU modes —
synchronisation by events/futures at window boundaries only. Determinism
engineering (bitwise-parity harnesses for nearly every kernel, a documented
reproducible-output recipe in `docs/DETERMINISTIC.md`) is performance
infrastructure in disguise: it is what makes it safe to keep landing kernel
rewrites at this pace. Absent, and checked: no JIT code generation (Metal's
runtime MSL compilation is the only runtime compilation); no external
inference framework (the only borrowed compute substrate is the vendored
ggml, used for CPU i-quant experts, GGUF parsing heritage, and as a parity
oracle, `STRATA_ORACLE_GGML_DIR`); and no disk-based KV cache tier à la
LMCache — KV persistence is the conversation-checkpoint spill to disk, which
is session state, not a reusable cross-request KV store.

## 14. The Metal backend and the prompt workspace

The HEAD commit itself (`7db50583b`) is a Metal test-only merge — "Metal
prompt_workspace_growth fixture follows the architecture work's PromptBufs
and pc_setup" — whose parents (`5dcc1fed6`, `8eb55ca2c`) adjust the fixture
for optional WY scan buffers and for `rot_` / the `q4_arch_flag` header that
`pc_setup` now reads. That a test fixture for *workspace growth policy* is
what HEAD is about tells you how seriously this tree takes the unglamorous
machinery.

`engine/metal/` is a standalone CMake project (macOS-only, deployment target
15.0): runtime face `src/mtl_rt.mm/.h` (metal-cpp); MSL kernels in
`kernels/*.metal` **compiled at runtime** from source, so kernel variants are
selected per machine/M-series generation without shipping binaries; CPU
references `src/ref_quant.cpp`; the `gguf_lite.cpp` reader; parity/bench
programs in `tests/*.cpp`. The engine proper is `src/engine/`: `window.cpp`
(the Window class — the whole decode/prompt machine, exposing `run / commit /
finish / sample_rows / checkpoint_save / checkpoint_restore / run_slots /
mtp_* / taps_*`), `stream.cpp`, `setup_host.cpp`, `mmvq_host.cpp`,
`iq_host.cpp`, `msl_libs.h` (runtime MSL library assembly), plus `.inc`
bodies (`loop.inc`, `prompt_chain.inc`, `dflash2.inc`) and a long tail of
`stubs_*.cpp` satisfying the shared host code's backend surface. Hy4-Flash
GGUF Metal is an opt-in separate target deliberately *not* linked against
the shared host library.

Because Metal dispatch encoders are expensive to rebuild, dispatches are
**cached pointing at fixed buffer objects** — which dictates two visible
design rules: batch slots swap buffer *contents* rather than buffers
(`slot_copy`/`activate`), and sampling parameters are set into the window
(`set_sampling`) rather than rebuilding the graph. This is Metal's analogue
of the CUDA-graph fixed-address rule (§11).

`struct PromptBufs` (window.cpp, ~line 224) is the persistent prompt
workspace: ~90 named `mtl::Buffer`s covering a chunk's entire working set —
activations (`R`, `R2`, `xn`, `xnh`), QKV and GDN intermediates (`qkv`, `z`,
`al`, `be`, `gqn`, `gkn`, `gvc`), QSA scorer state (`iqr`, `ikr`, `scores`,
`qids`, `part`), expert staging (`XS`, `HS`, `YE`, tile metadata `tiles`,
`meta`, `bcnt`, `boff`, `eoff`), PLE (`pemb`, `pkey`, `pval`), logits, and
per-variant weight views. Two comments in the struct are load-bearing:
"Buffer has no releasing destructor. Keep each allocation once for workspace
growth" — buffers are pushed into an `owned` vector and **never freed on
regrow**; `pc_setup(int C)` (re)builds the workspace for a chunk of C rows,
growing allocations monotonically. The `prompt_workspace_growth` ctest (a
Python-driven compile-and-run fixture, timeout 180 s) pins exactly this
growth behaviour — the test the HEAD commit updates. The variant flags record
how per-generation Apple silicon is: `k4` (MPP matrix-unit prompt experts on
macOS 26, `.strata` experts as `matmul2d` GEMMs in `q4m_mm.metal`), `sxsg`
(M1–M4 simdgroup `half8x8` path in `q4m_moe.metal`), `v6` (ragged expert
tiles: groups of 16-row subtiles share one weight decode), `sxhl`
(activations split as fp16 hi+lo, two matmuls, for precision), `gwy` (WY
chunked GDN scan, GC=32 simdgroup_matrix), `rot_act` (rotate fp16
*activations* instead of de-rotating dense weights — the same Hadamard trick
as KV-Q4, applied to weights' dual), `fused` (GDN input projections as one
GEMM).

A prepared activation (`struct Act`) is stored as **4 planes of MAXT rows
plus per-16 sums**, with an optional fp16 half-plane copy (`x16_bytes()`,
`STRATA_METAL_F16`). This is the Q8-style blocked activation layout the MMVQ
kernels consume: pre-scaling activations once into planes lets every expert
kernel read them in the exact vector order it wants, with the sums needed for
quantised dot products already computed. The MSL kernel inventory mirrors the
CUDA tree's roles: `gemv.metal`/`gemvu.metal`, `mma.metal`/`dense_mm.metal`/
`mm_i8.metal`, `q4m_mm.metal`/`q4m_moe.metal`, `moe.metal`/`moe_mm.metal`,
`qsa*.metal` + `qsa_prompt.metal`, `gdn.metal`/`gdn_prompt.metal`,
`gr.metal`/`gr2.metal`/`hcf.metal`, `router.metal`, `sample.metal`,
`quant.metal`, `glue.metal`, `sk_codes.metal` (S-format codebooks).

On Apple silicon there is no H2D copy to optimise away — instead the runtime
uses shared buffers throughout, the CPU expert pool reads the same physical
pages the GPU dispatches read, and budgeting follows the UMA rule
(MemAvailable-based). The streaming arena for oversize models is sized by
`src/engine/arena_budget.h` (pinned by `arena_budget_test` "on the sizes of
the Macs it was measured on"). Why it is fast: runtime MSL compilation buys
per-generation kernel selection (MPP on new silicon, simdgroup paths on old)
from one source; the persistent, grow-only PromptBufs workspace removes
allocation and encoder-rebuild costs from the prompt path entirely; and
unified memory collapses the three-tier MoE design into two tiers with zero
copy cost between them. That last point is the one that transfers to Strix
Halo: gfx1151 is also a unified-memory APU, and Strata's UMA accounting
(`uma_cache.hpp`, `hip_uma_guard.hpp`) is the only treatment of that fact
among the three engines that was designed for it from the start.

## 15. Where the speed comes from — summary

Strata's speed is a memory-hierarchy argument executed consistently. The
hybrid architecture removes three quarters of attention cost before any
kernel runs (36 GDN layers, 12 QSA layers, and QSA itself caps the remaining
attention at a 2048-cell selection budget). Quantised KV (INT8 by default,
rotated Q4 at ~45% fewer bytes, K8V4 between) makes long contexts cheap
enough to stream from host RAM, and elastic growth lets KV and the expert
cache trade the same VRAM under explicit rules. The expert tiers turn a
24,576-expert model into a working set problem with a measured solution: a
cross-validated profile (0.6447 hit rate vs 0.4864 naive), online adaptation
with persisted learning, a PCIe share calibrated per machine, a CPU pool that
computes misses in place on ISA-tiered kernels, and a file tier with
zero-copy page-cache compute and lookahead prefetch. Verify-window decode
amortises every fixed cost over 2.4–3.2 accepted tokens from four competing
draft sources. Prefill streams experts under attention, lends cache slots as
staging, yields to decode, and checkpoints mid-prompt. And underneath all of
it: policy as unit-tested headers, parity as a way of life, one host codebase
over six backends, and a published willingness to state the quality cost of
every byte saved.
