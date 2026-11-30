# T5 — CPU reference-path scalar-pocket audit (Aesir S-150 shape)

**Slice:** T5 of the Aesir⇄Gufo forward-work campaign (transfer roadmap P3).
**Base:** fork `yrsa/our-gufo` @ `5438fa98`. **Site:** purpleraider (Z13,
AMD Ryzen AI MAX+ 395, AVX-512). **Date:** 2026-11-30.
**Scope:** `src/core/quant/` — `ggml_dequant.cpp` (all `Dequantize*` /
`DequantizeRow`) and `ggml_gemm.cpp` (`quant::Dot` → `DotProduct*`), the
CPU grading reference for every campaign in this house.

## The pocket shape (from Aesir's record)

Aesir S-150 / court D-11: `gemm_q8_0`'s fast range decoded blocks with a
**scalar per-lane loop into a full-width f32 scratch**, unlike the K kinds'
width-16 SIMD super-block decode; in single-row GEMMs the scalar IQ decode
was ~90% of cost until S-030's lane-vectorized decode fixed it (~3×).
Standing rule (Aesir retrospective): *scalar dequant decode dominates
single-row GEMM cost.* This audit checks Gufo's CPU reference for the same
shape and fixes only what timings prove.

## Where the reference is consumed (the grading shape)

- `src/models/qwen/forward.cpp:101` — `kCpuQuantDot` route: `quant::Dot`
  per row (fused scalar decode + accumulate for the K/Q8 types).
- `src/models/qwen38_flash_next/cpu_ops.cpp:86-105` — `DotRow`/`MatVec`:
  `DequantizeRow` per row into a full-width `std::vector<float>` scratch,
  then a scalar double dot. **This is the S-150 harness shape verbatim**,
  driven by core's scalar dequant.
- `tests/quality/iq_fixture_gate_test.cpp` — `DequantizeRow` on every row
  of every quantized tensor (the T2 corpus gate).
- `src/families/qwen/hip_common/gemm_route.hpp:100` — CPU direct stays
  unadmitted for the IQ types because `quant::Dot` has **no CPU dispatch**
  for them: IQ1/IQ2/IQ3_XXS grading always takes the
  dequantize-to-scratch path above.

## Classification (base `5438fa98`, `ggml_dequant.cpp` line numbers)

Classes: **VEC** = lane-vectorized · **POCKET** = S-150-shaped (scalar
per-lane decode with redundant per-element scale work, feeding f32 scratch
or a fused dot) · **CHEAP** = scalar but tight (scale hoisted, simple
per-element math) · **MOD** = scalar, group-structured, moderate cost.

| Type | Dequantize (base line) | Dot (base line) | Class | Per-element decode evidence |
|---|---|---|---|---|
| Q4_K | :277 via `Q4Value` :75 | :333 via `Q4Value` | **POCKET** | `Q4Value` recomputes div/mod group math, `GetQ4ScaleMin`, and **two `Fp16ToFloat`** per element |
| Q5_K | :288 via `Q5Value` :90 | :349 via `Q5Value` | **POCKET** | same shape as Q4_K |
| Q6_K | :299 via `Q6Value` :110 | :365 via `Q6Value` | **POCKET** | per-element div/mod + `Fp16ToFloat(d)` + switch |
| Q3_K | :310 via `Q3Value` :146 | :381 via `Q3Value` | **POCKET** | per-element div/mod + `Fp16ToFloat(d)` (scales array already hoisted) |
| IQ3_S | :701 via `Iq3sValue` :610 | :739 via `Iq3sValue` | **POCKET** | per-element div/mod, grid-index rebuild, `db` recomputed per element |
| IQ4_XS | :691 via `Iq4XsValue` :596 | :725 via `Iq4XsValue` | **POCKET** | per-element sub-block scale decode + `Fp16ToFloat(d)` |
| IQ4_NL | :674 → AVX-512 :653 | :711 via `Iq4NlValue` :588 | **VEC** (dequant) / scalar dot | the in-tree control: `vpermps` codebook decode, bit-exact by construction |
| Q8_0 | :414 | :451 | CHEAP | `d` hoisted per 32-block; one multiply per element. **No S-150 pocket** — Aesir's named suspect is clean here |
| Q8_K | :322 | :398 | CHEAP | `d * qs[i]`, scale is f32 in-block |
| Q2_K | :837 | no dispatch | CHEAP | straight-line ggml-order loops, scales derived per 16-lane group |
| Q4_0 / Q4_1 | :790 / :804 | no dispatch | CHEAP | 16-lane nibble loops, `d`/`m` hoisted |
| Q5_0 / Q5_1 | :819 / :426 | no dispatch | CHEAP | as Q4_0/Q4_1 plus high-bit unpack per lane |
| IQ2_XXS / IQ2_XS / IQ2_S | :867 / :891 / :916 | no dispatch | CHEAP | grid + sign lookup per group of 8, `db` hoisted per group |
| IQ3_XXS | :948 | no dispatch | CHEAP | as IQ2 family |
| IQ1_S / IQ1_M | :978 / :1002 | no dispatch | MOD | `dl` hoisted per group, but `Iq1sGrid(index, j)` nibble extraction runs per element |

Build context that keeps scalar scalar: the `cpu-test` preset is
RelWithDebInfo with **no `-march` flag** (generic x86-64 baseline), so the
branchy per-element helpers cannot auto-vectorize as compiled for grading.

## Measurement

**Harness:** standalone bench (`bench2.cpp`, kept with the campaign
scratch) compiling the in-tree `ggml_dequant.cpp` + `ggml_gemm.cpp` at
`-O2` (preset-equivalent optimization, generic baseline), pinned to one
core (`taskset -c 2`). Per type: 16 pinned rows extracted byte-for-byte
from on-disk fixture GGUFs (extractor + manifest retained in scratch;
sources per row below), three shapes timed per type — `DequantizeRow`
alone, `DequantizeRow` + f32 dot (the grading composition), and the fused
`DotProduct*`/`quant::Dot` where a dispatch exists — plus an f32-dot-only
control on pre-dequantized scratch. Each shape: 5 runs, median reported.

**Contention discipline (court class: site contention):** the Z13 was
shared throughout (a widening crew benching `llama-completion`, the live
resident serve). Single windows disagreed wildly — unchanged types swung
up to 3× between two windows, and one run showed dequant+f32dot *faster*
than dequant alone. Those windows are discarded as baselines. The table
below is **min-of-medians across 5 base runs and 4 fixed runs in
alternating order**, the contention-resistant estimator: every untouched
type lands at 0.99–1.03× between the two binaries, which is the control
that validates the comparison.

**Census note:** no on-disk fixture carries a Q3_K or Q8_K tensor, and no
legacy-quant (Q4_0/Q4_1/Q5_0/Q5_1) file exists in the fixture corpus at
all (checked: Qwen3-8B-Q4_K_M = Q4_K+Q6_K only; SmolLM2/zen IQ files;
synth512/stories260K sets) — those four legacy rows and Q3_K/Q8_K were
timed on deterministic synthetic blocks and are **labelled synthetic**;
their classifications rest on the code read above.

### Base timings (min-of-medians, ns/row) and dequant share

| Type | K | Dequant | Deq+f32dot | Fused dot | f32dot only | Dequant share | ns/elem dequant |
|---|---|---|---|---|---|---|---|
| Q4_K | 4096 | 12265.7 | 13849.4 | 12290.0 | 1575.1 | 88.5% | 2.99 |
| Q5_K | 512 | 1843.9 | 2037.9 | 1784.6 | 177.2 | 90.5% | 3.60 |
| Q6_K | 4096 | 10263.8 | 11852.2 | 10353.1 | 1574.8 | 86.6% | 2.51 |
| Q3_K (synth) | 512 | 1135.5 | 1331.4 | 1231.7 | 177.3 | 85.3% | 2.22 |
| IQ3_S | 512 | 1570.5 | 1765.6 | 1810.9 | 177.0 | 89.7% | 3.07 |
| IQ4_XS | 512 | 1017.9 | 1209.3 | 1023.3 | 177.1 | 84.2% | 1.99 |
| IQ4_NL | 512 | 21.5 | 218.3 | 277.5 | 177.2 | — | **0.04** |
| Q8_0 | 1024 | 287.1 | 706.8 | 406.2 | 376.8 | 40.6% | 0.28 |
| Q8_K (synth) | 512 | 125.8 | 330.7 | 191.5 | 177.2 | — | 0.25 |
| Q2_K | 512 | 198.1 | 396.0 | n/a | 177.3 | — | 0.39 |
| IQ1_S | 512 | 332.6 | 528.7 | n/a | 177.0 | 62.9% | 0.65 |
| IQ1_M | 512 | 452.8 | 639.5 | n/a | 177.0 | 70.8% | 0.88 |
| IQ2_XXS | 512 | 241.9 | 434.6 | n/a | 177.0 | — | 0.47 |
| IQ2_XS | 512 | 266.6 | 457.9 | n/a | 177.0 | — | 0.52 |
| IQ2_S | 512 | 210.3 | 405.2 | n/a | 177.0 | — | 0.41 |
| IQ3_XXS | 512 | 193.1 | 389.5 | n/a | 177.1 | — | 0.38 |
| Q4_0 / Q4_1 (synth) | 512 | 149.6 / 161.7 | 349.0 / 360.3 | n/a | 177.2 | — | 0.29 / 0.32 |
| Q5_0 / Q5_1 (synth) | 512 | 231.7 / 236.5 | 430.3 / 435.0 | n/a | 177.2 | — | 0.45 / 0.46 |

Pinned-row sources: Q4_K/Q6_K ← Qwen3-8B-Q4_K_M.gguf
(`token_embd.weight` / `output.weight`); Q8_0 ← Qwen3-0.6B-Q8_0.gguf
(`token_embd.weight`); Q5_K/Q2_K/IQ1_M/IQ2_XXS ← synth512.IQ1_M.gguf;
IQ1_S/IQ3_XXS ← synth512.IQ3_XXS.gguf family files; IQ2_XS ←
synth512.IQ2_XS.gguf; IQ2_S/IQ3_S ← synth512.IQ2_S.gguf; IQ4_NL/IQ4_XS ←
synth512.IQ4_NL.gguf / synth512.IQ4_XS.gguf (all in
`tests/fixtures/iq/` or `~/src/gufo-widen-models/`,
`~/src/gufo-fixtures-models/`).

**Reading:** the six POCKET types reproduce Aesir's ~90% signature almost
exactly (84–90% of the composed dot path is decode; the fused dot costs
the same as dequant alone, i.e. the multiply-accumulate is free next to
the decode). IQ4_NL's AVX-512 dequant at 0.04 ns/elem — 50–85× faster per
element than the scalar pockets — is the in-tree proof of what the shape
costs. Q8_0, Aesir's original S-150 suspect, is **not** pocketed in Gufo:
its decode is 0.28 ns/elem and only ~41% of its composed path.

## Fix (only the proven pockets)

S-030/S-042-shaped, inside `ggml_dequant.cpp` only: the six pocket types'
`Dequantize*` and `DotProduct*` bodies are restructured into sub-block
loops that hoist everything the old per-element helpers recomputed —
`Fp16ToFloat(d)`/`(dmin)` once per block, each sub-block's
`(d*scale)` / `(dmin*minimum)` once per 32 lanes (16 for Q3_K/Q6_K scale
groups), grid/sign/scale state once per group for IQ3_S — while keeping
each element's float expression **identical in operands and order**
(`(d*scale)*quant - (dmin*minimum)` etc.) and every dot's accumulation in
ascending element order. No intrinsics, no `-march` change, no arithmetic
reordering: the reference stays the reference, just without the redundant
per-lane scale work. The old `*Value` helpers remain as the arithmetic
specification in comments' terms (Q4/Q5/Q6/Q3 helpers are retained in the
file; IQ helpers likewise).

### After timings (min-of-medians, same harness, same pinned rows)

| Type | Dequant before → after | × | Fused dot before → after | × |
|---|---|---|---|---|
| Q4_K | 12265.7 → 2514.6 | **4.88×** | 12290.0 → 1770.5 | **6.94×** |
| Q5_K | 1843.9 → 336.6 | **5.48×** | 1784.6 → 231.9 | **7.70×** |
| Q6_K | 10263.8 → 3266.7 | **3.14×** | 10353.1 → 2946.4 | **3.51×** |
| Q3_K (synth) | 1135.5 → 343.1 | **3.31×** | 1231.7 → 274.3 | **4.49×** |
| IQ3_S | 1570.5 → 238.0 | **6.60×** | 1810.9 → 279.3 | **6.48×** |
| IQ4_XS | 1017.9 → 281.3 | **3.62×** | 1023.3 → 288.6 | **3.55×** |

Untouched types, same comparison: 0.99–1.03× (IQ1_S 1.00×, Q8_0 1.00×,
Q2_K 1.02×, IQ4_NL dequant 1.03×) — the deltas are the fix, not the window.

### Bit-identity proof (the gate)

- FNV-1a hash over the full f32 dequantization of all 16 pinned rows,
  per type, computed by both binaries in every run (9 runs total):
  **identical for all 20 types** (e.g. Q4_K `2ae013a192e674ad`, Q5_K
  `6171dbebc0fd2ca0`, IQ3_S `a0cada28156f375d`, IQ4_XS
  `e1a44552f12674e3`) — max_abs_diff = 0 by construction and by hash.
- In-tree gates at the cpu-test preset (nix develop shell), all PASS:
  `ggml_dequant_test`, `ggml_gemm_parity_test` (Q3_K/Q4_K/Q6_K parity +
  Q5_K/Q8_0/Q8_K canonical-dequant checks), `iq_fixture_gate_test`
  (synth512 + stories260K IQ sets), `gguf_reader_test` (neighbour).
  (`gemm_route_test` is not a cpu-test target; the proven base failures
  `http_server_test` / `qwen_chat_template_test` are outside this slice's
  build set and untouched by it.)

## Not fixed, with reasons

- **IQ1_S / IQ1_M (MOD):** decode is 63–71% of the composed path but the
  per-element work is grid-nibble extraction with scales already hoisted
  per group — no redundant scale recomputation to remove. A lane-vector
  grid unpack is possible future work; it is not an S-150 pocket and the
  bit-exactness risk to the grid arithmetic is not justified by a
  ≤0.9 ns/elem reference cost in this slice.
- **IQ4_NL fused dot** stays scalar (`DotProductIQ4_NL` :711) while its
  dequant is AVX-512: noted as an asymmetry, not a pocket — its composed
  path is dominated by the f32 dot control, and no grading shape calls
  the fused IQ4_NL dot per-row at K-quant rates. Carried open.
- **CHEAP types:** no action; their loops are already the ggml-order
  straight-line form.

## Verdict

**Pocket found and fixed.** Six types (Q3_K, Q4_K, Q5_K, Q6_K, IQ3_S,
IQ4_XS) carried the exact S-150 shape — scalar per-lane decode with
per-element scale recomputation feeding the f32 scratch / fused dot of
the grading reference, at 84–90% of dot-path cost — and now decode
3.1–6.6× faster (fused dots 3.5–7.7×) with bit-identical outputs.
Q8_0 — the type Aesir's pocket was named for — is clean in Gufo, as are
Q8_K, Q2_K, the legacy quants, and the IQ2/IQ3_XXS grid paths; IQ4_NL was
already vectorized. Every campaign that grades against this reference
now pays 3–7× less for the privilege on the K-quant/IQ3_S/IQ4_XS rows.
