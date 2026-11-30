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
