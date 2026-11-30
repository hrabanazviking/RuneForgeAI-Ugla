# SmolLM2-1.7B speed baseline -- F3 CPU forward (2026-11-30)

The standing program's per-model baseline, first landing. Surface:
the F3 CPU forward (`LlamaForward`, this branch) on purpleraider
(Z13, Strix Halo), warm runs, f16-KV line read as: the CPU cache is
fp32 (no GPU KV exists for this family yet -- stated, not implied).
Method: gate harness timings (prefill of the recorded prompts;
decode steps timed individually inside the grade/gen runs).

| File | pp (tok/s) | tg (tok/s) | measured as |
|---|---|---|---|
| IQ2_M | 0.166 | 0.167 | pp: 5 tok / 30.13 s and 24 tok / 144.16 s; tg: 20 decode steps at 5.99-6.04 s each |
| IQ1_S | 0.476 | 0.459 | pp: 5 tok / 10.50 s; tg: 13 decode steps, 28.40 s total |

Reference column (same machine, same file): llama-bench
(build dd6b945, backend as reported by the tool: Vulkan, ngl 0)
pp128 = 2530.30 t/s, tg32 = 105.65 t/s on the IQ2_M file.

Depth spot (d8192): NOT RUN. At the measured pp rate an 8192-token
prefill is a ~13.7 h run on this path; the spot lands with the GPU
route table or the materialized-dequant cache, not before. d0 rows
above are the whole honest baseline for this surface.

**Physics line.** Steady-state decode of a 0.58 GB (IQ2_M) /
0.41 GB (IQ1_S) weight stream on this machine's UMA bandwidth has
a streaming floor in the hundreds of tok/s (the reference column's
tg32 = 105.65 t/s sits under it). This implementation is nowhere
near the floor because it is COMPUTE-bound, not streaming-bound:

Named scalar pockets (in cost order):
1. **Per-token full-model dequant** -- `LlamaMatVec` dequantizes
   every weight row for every token; nothing is materialized or
   cached between tokens. This alone is most of the 6.0 s/token.
2. **Scalar fp64 dot loop** -- one lane at a time, no SIMD, no
   quantized-domain dot (ggml computes IQ dots in-domain).
3. **Single thread** -- qwen's CPU forward uses OpenMP row
   parallelism; this path does not yet.

The speed road for the family is the HIP route table (F3 record,
remaining item 1); the cheap CPU win is a materialized fp32/bf16
dequant cache behind the same route admission.

## F4 GPU update (2026-11-30): the HIP surface lands

Surface: `LlamaGpuForward` (this branch) on purpleraider (Z13,
Strix Halo, gfx1151), warm methodology: one warmup prefill (32
tokens) + 4 decode steps before each measured cell, in-process
bench driver (`gufo bench`), f16-KV line read as: the GPU KV cache
is fp32 (f16 KV not yet implemented for this family -- stated,
not implied). Decode runs packed-quant GEMV direct through the
family's own Sub16 HIP decoders; prefill runs the dequant-fallback
(weights dequantized per chunk to fp32, tiled dense GEMM).

| File | test | t/s | notes |
|---|---|---|---|
| IQ2_M | pp2048 (d0) | 149.24 | bench driver, GPU |
| IQ2_M | tg128 (d0) | 58.84 | after the 2048-token prefill |
| IQ1_S | pp2048 (d0) | 144.83 | bench driver, GPU |
| IQ1_S | tg128 (d0) | 61.30 | after the 2048-token prefill |
| IQ2_M | pp2048 (d8192) | 24.15 | depth spot (cache extended to 10480; RoPE extrapolation) |
| IQ2_M | tg128 (d8192) | 19.66 | depth spot; O(pos) attention over ~10K cache |

Short-prompt decode (5-token prompt, tg over 20 tokens) measured
124.47 t/s on IQ2_M through the prompt driver -- tg128 at d0 is
lower because every decode step attends over the full 2048-token
cache with the family's O(pos) attention kernel.

Depth spot (d8192): the file's trained context is 8192, so
depth 8192 + pp2048 = 10240 positions exceeds it; the bench sizes
the KV cache for depth+prompt+gen and the spot therefore measures
RoPE extrapolation past the trained length (no YaRN exists for
this family yet -- the Mistral slice's item, unchanged). First
attempt refused by name ("prefill beyond context") before the
cache sizing landed; that refusal is kept in F4_RECORD.md.

Reference column (same machine, same file, unchanged from F3):
llama-bench (dd6b945, Vulkan, ngl 0) pp128 = 2530.30 t/s,
tg32 = 105.65 t/s on IQ2_M. The GPU surface beats the reference
tg32 on short prompts (124.47) and trails it on pp (149 vs 2530
at pp128) and on tg-at-depth.

**Physics line.** Decode streams 0.58 GB (IQ2_M) of packed weights
per token from UMA; at the measured short-prompt tg the surface is
GEMV-launch-bound (one 32-thread warp per row, no row tiling),
not bandwidth-bound. Prefill is bound by (1) the dequant fallback
re-dequantizing every tensor per 4096-token chunk through the
element decoder and (2) the tiled-but-naive fp32 GEMM (no hipBLAS,
no WMMA). Named pockets, in cost order:
1. **Prefill dequant redundancy** -- per-chunk full-model dequant;
   a materialized dequant cache (the CPU baseline's named item,
   still open on the CPU side too) or a native quant GEMM closes it.
2. **Decode GEMV shape** -- one warp per row; the qwen family's
   multi-warp row split is the proven shape to adopt.
3. **Attention O(pos) per token** with no split-K / flash form;
   tg-at-depth pays it linearly.
4. **CPU side (unchanged from F3)**: per-token full dequant,
   scalar fp64 dots, single thread; the materialized-dequant cache
   remains the named cheap CPU win, still unbuilt.
