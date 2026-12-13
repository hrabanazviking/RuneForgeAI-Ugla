# DISPATCH RULES — dense F16 GEMM: hand WMMA vs hipBLASLt (F16-089)

Measured on purpleraider (gfx1151, ROCm 10.1) with the yardstick bench
(`~/src/gufo-f16-bench/yardstick89/yardstick_bench.hip`; raw data
`validate.csv` / `sweep.csv` in the same directory). Shapes are
(N tokens, M out, K in): the F16-085 census projections of the Zen 4B
fixture at pp512/2048/4096, the F16-088 measured shapes, the 8192^3
yardstick, and boundary shapes. All numbers are median TFLOPS
(hipEvent; LT timing is per-algo, best/first of the heuristic set).
The machine-readable form of this document is
`src/families/qwen/hip_common/gemm_dispatch_rules.hpp`
(`kDenseGemmDispatchTable` + `ResolveDenseGemmDispatch`), and the
production launcher `LaunchBatchedDenseGEMMF16` selects its WMMA
variant through it. This file is the human record behind that data.

## Fidelity first (A-111, before any routing)

The library path was graded against a CPU FP32 scalar oracle in
validate mode, on six shapes including the edge-masked (300,400,528)
and the admission-floor (256,256,256):

| Shape | hipBLASLt-first err | hipBLASLt-best err | WMMA (best var) err |
|---|---|---|---|
| 300, 400, 528 | 2.80e-06 | 2.80e-06 | 2.77e-06 |
| 256, 256, 256 | 1.54e-06 | 1.54e-06 | 1.52e-06 |
| 512, 1024, 2560 | 1.10e-05 | 1.09e-05 | 1.10e-05 |
| 512, 2560, 2560 | 1.14e-05 | 1.10e-05 | 1.12e-05 |
| 256, 4096, 2560 | 1.11e-05 | 1.12e-05 | 1.12e-05 |
| 1024, 1024, 1024 | 4.74e-06 | 4.88e-06 | 4.90e-06 |

Max rel err (denominator max(1,|ref|), the F16-088 metric). The
library's oracle error is indistinguishable from the hand kernel's at
the same shapes -- both are FP32-accumulation reassociation noise
that grows with K. **Library path graded A-111: PASS.** (F16-088's
smaller 4.9e-06 bound was measured at its own validate shapes; at
K=2560 shapes both roads sit at ~1.1e-05, filed here plainly.)

## Per-shape winners (sweep, median TFLOPS)

| Shape (N,M,K) | LT first | LT best | rocBLAS | WMMA v7 (was production) | WMMA best (variant) | Owner |
|---|---|---|---|---|---|---|
| 512, 4096, 2560 | 5.53 | 26.89 | 4.25 | 31.95 | 31.95 (v7) | hand v7 |
| 512, 1024, 2560 | 5.21 | 25.33 | 4.37 | 18.29 | 32.64 (v10) | hand v10 |
| 512, 2560, 4096 | 5.53 | 25.34 | 4.04 | 35.66 | 35.66 (v7) | hand v7 |
| 512, 9728, 2560 | 5.42 | 22.25 | 3.94 | 27.53 | 28.75 (v2) | hand v2 |
| 512, 2560, 9728 | 5.42 | 19.07 | 2.74 | 29.12 | 29.18 (v2) | hand v2 |
| 512, 2560, 2560 | 5.48 | 28.86 | 3.98 | 38.25 | 38.25 (v7) | hand v7 |
| 2048, 4096, 2560 | 5.40 | 22.89 | 3.94 | 29.59 | 29.59 (v7) | hand v7 |
| 2048, 1024, 2560 | 5.40 | 29.99 | 4.43 | 30.13 | 30.58 (v10) | hand v10 |
| 2048, 2560, 4096 | 5.41 | 22.39 | 3.99 | 29.73 | 29.73 (v7) | hand v7 |
| 2048, 9728, 2560 | 5.33 | 22.59 | 3.67 | 29.72 | 30.09 (v2) | hand v2 |
| 2048, 2560, 9728 | 5.18 | 17.61 | 2.39 | 29.66 | 30.04 (v2) | hand v2 |
| 4096, 4096, 2560 | 5.27 | 23.15 | 3.83 | 30.82 | 30.82 (v7) | hand v7 |
| 4096, 1024, 2560 | 5.33 | 25.50 | 4.16 | 25.45 | 26.86 (v10) | hand v10 |
| 4096, 2560, 4096 | 5.30 | 21.12 | 3.77 | 29.19 | 29.19 (v7) | hand v7 |
| 4096, 9728, 2560 | 5.24 | 22.12 | 3.50 | 29.95 | 31.17 (v2) | hand v2 |
| 4096, 2560, 9728 | 5.27 | 15.10 | 2.31 | 30.49 | 31.39 (v2) | hand v2 |
| 8192, 8192, 8192 | 5.43 | 17.16 | 3.23 | 22.04 | 24.80 (v1) | hand v1 |
| 1024, 1024, 1024 | 5.25 | 23.33 | 4.62 | 29.41 | 29.48 (v2) | hand v2 |
| 300, 400, 528 (edge) | 2.97 | 6.70 | 3.41 | 2.98 | 6.89 (v10) | hand v10 |
| 256, 256, 256 | 0.43 | 2.58 | 1.97 | 1.26 | 2.43 (v1) | hand v1 * |
| 256, 4096, 2560 | 5.26 | 23.79 | 4.06 | 29.36 | 29.36 (v7) | hand v7 |
| 128, 4096, 2560 | 5.04 | 13.66 | 3.85 | -- | 25.65 (v10) | hand v10 (below floor, GEM-10) |
| 64, 2560, 2560 | 5.20 | 13.24 | 2.96 | -- | 14.57 (v10) | hand v10 (below floor, GEM-10) |

* (256,256,256) is the single shape where hipBLASLt-best beats the
best hand variant at all: 2.58 vs 2.43, +6% -- under the gate's 20%
routing threshold, so the shape stays hand-owned (variant 1). Every
other admitted shape is hand-owned outright.

## The dispatch rule (as data)

1. Exact table row (above) wins: owner + variant from
   `kDenseGemmDispatchTable`.
2. Admitted shape (F16-088 predicate: k%16==0, N/M/K >= 256) with no
   row: hand-owned; variant by the general rule -- M==1024 or any
   non-256-multiple dimension -> variant 10 (128-tile stack); cube
   (N==M==K >= 4096) or tiny (all <= 256) -> variant 1; else variant 7.
3. Below the admission floor: hand-owned by variant 10 when the
   hand kernel can stage the shape (k%16==0, non-zero extents) --
   GEM-10 / REG-022; library-owned only when it cannot.

## Where the library wins by >20%, and what happened about it

Against the F16-088 *production* variant (v7 everywhere), hipBLASLt-
best won by >20% at four shapes: (512,1024,2560) +38%,
(300,400,528) +125%, (256,256,256) +105%, (64,2560,2560) +145%.
None of those is a library victory over the hand kernels -- at each
one a measured hand variant beats or matches the library (v10:
32.64 / 6.89 / --, v1: 2.43). The gap was variant selection, not
ownership, and it is closed by the dispatch data above: production
now routes those shape classes to the winning hand variant. The
(64,256,2560) shape is below the WMMA floor; its remedy is the
below-floor hand ownership in rule 3 (GEM-10).

**Exception -- CLOSED by GEM-10 / REG-022 (2026-12-13):** the
F16-089 remainder stood because below-floor shapes were
library-owned in the data while production wired only the rocBLAS
GemmEx fallback (2.96-3.85 TFLOPS) for them. The remedy taken is
the hand kernel, not a new F16 hipBLASLt launcher: the yardstick's
own un-admitted variant 10 measured 25.65 / 14.57 TFLOPS at the two
below-floor shapes -- ahead of hipBLASLt-best (13.66 / 13.24) and
4-8x the rocBLAS fallback -- and the kernel's only hard staging
requirement is k%16==0. `ResolveDenseGemmDispatch` now returns
hand ownership (variant 10) for every below-floor shape with
k%16==0, the prefill chunk routes those shapes to
`LaunchBatchedDenseGEMMF16`, and the dense-GEMM dispatch telemetry
names the path taken (`hand_wmma_below_floor`). A below-floor
shape with k%16!=0 remains on the hipBLAS (rocBLAS) route: the
hand kernel throws on such a k, and no F16 hipBLASLt launcher
exists in-tree -- that narrower remainder is stated, not hidden.

## Yardstick note (F16-088 remainder #1, closed as far as it goes)

The recorded 39.07 TFLOPS hipBLASLt yardstick at 8192^3 is again NOT
reproduced: heuristic selection returns only 7 algorithms even when
32 are requested, best-of-7 measures 17.16 TFLOPS, first-result
5.43. The vendor `hipblaslt-bench` binary in the nix benchmark
package fails identically to F16-088's finding (liblapack
`cherk_64_` symbol lookup error, re-verified this slice), so no
exhaustive Tensile search is available on this build. The hand
kernel's best cube variant (v1, 24.80) beats every live library
number at the cube by >=44%. The 39.07 figure remains *not
reproduced under heuristic selection on ROCm 10.1/gfx1151*.
