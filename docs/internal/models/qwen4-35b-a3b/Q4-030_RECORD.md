# Q4-030 FP64 per-site oracle results

**Pass on gfx1151, December 15, 2026.** All eight pinned gates passed at full size. Yrsa ran the neighbour battery outside the Codex session. All 18 tests passed in 122.02 s with `EXIT=0` (`neighbours.log`). The site tests use synthetic tensors. The separate Heretic run exercised the FP32 model reference.

## Evidence and scope

Logs and bench sources live in `~/src/gufo-f16-bench/qwen4/q4-030/`. Log suffixes after a filename identify lines. `extract.log` counts cases and locates maxima at the precision printed. A case is one fixture invocation per listed variant, unless the row says otherwise. `provenance.log` records sizes, loops and byte comparisons.

- **Gate** means the unchanged source under `tests/families/qwen/qwen4exp/` printed the result. The eight gate logs, `build.log` and `restore.log` end in `EXIT=0`.
- **Bench** means a separate executable printed the result. Yrsa approved these measurements after the plan was presented. The earlier pinned runs proceeded under the task’s fallback while awaiting a reply. The Q4-030 harness in `measure/` records maxima inside existing comparisons and adds the MoE combine formula. `instrument.log` records the pristine input comparisons and the diff. `measure_build.log` and every reporter log end in `EXIT=0`.
- Base `94049e276e0e7968f0a7d1b9d19c6d6f6097cfaa`, pin `3a21d3c3d14bad64860834fca31e5bd2a192bcd1`. All 15 checked files matched via `git show <pin>:<path> | cmp - <path>` (`provenance.log`, lines 1–18). Two earlier inventories stopped on a grep with no matches after the comparisons passed (`provenance_initial.log`, `provenance_exact.log`). Including `main` completed the inventory.
- The whole-tree search found FP64 adapter updates in `text_lora_test.cpp` and `tests/support/dense_lora_oracle.hpp`. The reference and GPU probes expose FP32 logits. The MTP audit traces the predictor. No probe emits FP64 trunk values for these sites (`pin_search.log`). The tables isolate operator arithmetic and route agreement. They cannot establish per-layer error on Heretic activations, end-to-end FP64 accuracy or generation quality.

## Real Heretic input

`reference_probe.cpp` read `/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf` and processed “The capital of France is”. The 40-layer model has width 2048 and uses 8 of 256 experts. All 5 × 248320 FP32 logits in `heretic.f32` were finite. The final top token was 11751 (“Paris”). See `heretic.log:1–14` and `extract.log`. This run has no FP64 comparator.

Heretic's geometry includes HC rank 256, 32 GDN value heads and 16 query heads (`pin_search.log`, `provenance.log:20–21`). Some family fixtures use the wider Flash-Next geometry. The sizes below describe the actual runs.

## GDN and DeltaNet

`gdn_ops_test.cpp` uses synthetic 16-key-head, 48-value-head rows of width 128 and a 4-tap convolution. `RunCase` covers 1, 8, 37 and 99 tokens plus extreme gates at 1 and 8 (`provenance.log:22–45`). The double recurrence consumes the GPU convolution output. It rounds raw and state references to FP32 before comparison. The gated output uses the rounded raw rows.

| Origin | Comparison | Cases | Worst error | Log |
| --- | --- | ---: | --- | --- |
| Gate | Convolution vs double SiLU | 6 × 2 routes | 1.85963e-05 relative with denominator floor 1e-3 | `gdn_ops.log:17–18` |
| Gate | Raw route 0 vs recurrence | 6 | 0.000179303 absolute / row RMS | `gdn_ops.log:27` |
| Gate | Gated output vs double, routes 0 / 1 | 6 each | 0.000346089 / 8.4014e-05 absolute / row RMS | `gdn_ops.log:27` |
| Gate | Final state vs recurrence, routes 0 / 1 | 6 each | 4.29002e-06 / 3.20251e-06 absolute / head RMS | `gdn_ops.log:9` |
| Gate | GPU route 0 vs 1, output / state | 6 each | 0.000246386 / 1.66121e-05 relative with floor 1e-3 | `gdn_ops.log:20,28` |
| Gate | GPU route 0 vs 1, output / state | 6 each | 5.95979e-06 / 3.42105e-06 absolute / tensor RMS | `gdn_ops.log:15,20` |

## Hyper-connection routing

`hc_route_ops_test.cpp` checks synthetic width 2560, 4 streams, rank 320 and 10 routed slots. `CheckInjectLogits` sums GPU partials and compares with a double dot over host weights and the pass's F16 norm rows. The denominator is the sum of absolute products plus 1e-30 (`provenance.log:69–95`, `pin_search.log`).

| Origin | Comparison | Cases | Worst error | Log |
| --- | --- | --- | --- | --- |
| Gate | FFN injection vs double | F32 1619 and 1549 rows, BF16 1619 rows | 6.58e-09 normalized absolute | `hc_route_ops.log:52` |
| Gate | Attention injection vs double | Same 3 passes | 7.04e-09 normalized absolute | `hc_route_ops.log:19` |
| Gate | GPU route bytes at head, middle and tail | 45 passes of 1, 7, 9, 95 or 96 rows | 0 differing rows | `hc_route_ops.log`, `extract.log` |

## Sparse selection

`select_ops_test.cpp` uses synthetic 4 × 128 queries, F16 keys, 4 tokens per block and a 512-block budget. `Run` samples scores on selected large fixtures while checking all masks. Sampled rows rank stored GPU scores. Other rows rank the F32 reduction. Both score and pooling errors divide the absolute difference by the larger of 1 and the reference magnitude (`provenance.log:97–150`, `pin_search.log`).

| Origin | Comparison | Cases | Worst error | Log |
| --- | --- | --- | --- | --- |
| Gate | Short scores vs double | 8, 1–7 rows | 1.66032e-06 scaled absolute | `select_ops.log:7` |
| Gate | Prompt scores vs double | 7, 40–257 rows | 0.00399703 scaled absolute | `select_ops.log:6` |
| Gate | Selection masks | 15, starts 2040–409533 | 0 mismatches | `select_ops.log:6–20` |
| Gate | Pooled keys vs double | 4 × 7 rows, rings 16/64, starts 29/65533 | 0.000729429 scaled absolute at factor 2.5 | `select_ops.log:2–5` |

## Attention and YaRN

`attention_ops_test.cpp` uses synthetic F32 queries and gates with 2 F16 KV heads of width 256. `Fp64Attention` computes gated softmax over visible keys. The general matrix uses 16 and 24 query heads. Lists, structured masks and the wide extension use 24 (`provenance.log:151–334`). WMMA is compared with the GPU reference.

| Origin | Comparison | Cases | Worst error | Log |
| --- | --- | --- | --- | --- |
| Gate | General and wide vs FP64, single / split-8 | 35 each, 3–100 rows, starts through 409595 | 2.8211e-07 absolute for both | `attention_ops.log:70–71` |
| Gate | Compacted lists vs FP64, single / split-8 | 12 each, 1/3/8 rows, depths 1500–163840 | 1.52959e-07 absolute for both | `attention_ops.log:33–44` |
| Gate | Structured vs FP64, single / split-1/3/8 | 18 each, 1/3 rows, ratios 1/4 | 1.23154e-07 absolute for all four | `attention_ops.log:45–62` |
| Gate | GPU split vs single | 35 | 1.49012e-07 absolute | `attention_ops.log:123` |
| Gate | WMMA vs GPU reference | 35 | 0.000392325 absolute | `attention_ops.log:116` |

The phase reporter runs only the pinned text and vision phase calls. `CheckPhase` wraps angular differences modulo a full turn. CPU checks use `rope_scaling_golden.hpp` from Hugging Face, with factors 1.5625, 2.5 and 4. The disabled CPU path matched the legacy loop (`rope_scaling.log`, `rope_scaling_oracle.log`, `provenance.log:555`).

| Origin | Comparison | Synthetic cases | Worst error | Log |
| --- | --- | --- | --- | --- |
| Gate | GPU vs F32 CPU RoPE, off / on | 3 positions each, 1000–650000 | 0.00416951 / 0.0041695 relative RMS | `attention_ops.log:30–32` |
| Gate | F16 re-rotation vs direct write | 4 one-hop and 2 three-hop paths over 300000 positions | 1 / 2 ULP at pair magnitude | `attention_ops.log:24–29` |
| Gate | RopeSinCos vs device sincosf | 5883619 arguments | 0 bit differences | `attention_ops.log:12` |
| Bench | GPU phase vs HF formula in double | 10 text + 1 vision, 32 pairs each | 0.0113654438016 rad wrapped absolute, 1.66893005416e-07 magnitude absolute | `measure_attention_ops.log:1–22` |
| Bench | `rope_scaling_test.cpp` vs HF parameters | 3 factors × 32 pairs | 2.35228193802e-07 frequency relative, 4.48671029218e-08 scale absolute | `measure_rope_scaling.log:1–3` |
| Bench | `rope_scaling_oracle_test.cpp` vs double HF rotation | 3 factors × 4 heads × 64 rotary lanes of 128 at position 1000 | 2.89504291286e-05 absolute | `measure_rope_scaling_oracle.log:1–3` |

## MoE epilogue

`moe_epilogue_ops_test.cpp` uses 37 synthetic tokens, 10 slots, width 2560 and gate stride 513 (`provenance.log:335–339`). The bench computes the weighted sum of routed outputs plus the shared output times sigmoid of the first gate logit in double. This extra measurement has no upstream tolerance. Fused residual, norm and injection checks retain their original equality contracts.

| Origin | Comparison | Cases | Worst error | Log |
| --- | --- | --- | --- | --- |
| Gate | GPU scalar vs vec4 | 1 fixture | 0 absolute | `moe_epilogue_ops.log:1` |
| Bench | GPU scalar and vec4 vs independent FP64 combine | 1 fixture, 94720 outputs each | 5.74196510339e-07 absolute for both | `measure_moe_epilogue_ops.log:1` |

## MoE routed IDs

`moe_ids_ops_test.cpp` checks synthetic logits against double softmax, lower-ID tie breaking and top-k renormalization. `CheckRouter` checks IDs exactly and weights numerically. The bench records the existing weight difference before the assertion. Replay is checked separately (`provenance.log:507–527`, `pin_search.log`).

| Origin | Comparison | Cases | Worst error | Log |
| --- | --- | --- | --- | --- |
| Gate | Fused router vs separate launches | 1–8 rows × F32/F16 weights | Exact logits, IDs and weights | `moe_ids_ops.log:1` |
| Gate | IDs vs sorted reference, guards and replay | 16 fixtures | 0 ID mismatches (pass requires equality) | `moe_ids_ops.log:2` |
| Gate | Gate/up and down maps vs host maps | 6 maps, 37/512/2048 tokens × 10 slots | 0 mismatches | `moe_ids_ops.log:3–8` |
| Bench | Weights vs double, top 10 of 512 | 4 patterns × 1/8/2048 tokens | 3.12303732319e-08 absolute | `measure_moe_ids_ops.log:2–13` |
| Bench | Weights vs double, top-k/expert pairs 8/8, 32/513, 32/1024, 1/1024 | 4 × 17 tokens | 9.02210575138e-08 absolute, also worst overall | `measure_moe_ids_ops.log:14–17` |

## Reproduction

Use the pinned Nix development shell, CMake preset `gpu-test` and `-j 8` (`build.log`, `measure_build.log`). Run each gate and reporter under `flock ~/src/.gufo-sr-gpu.lock`. The bench's `measure/measure.py` generates instrumented copies from `measure/pin/`. Its `measure.patch` shows every change. Configure with `CMAKE_PROJECT_TOP_LEVEL_INCLUDES` pointing to `measure/measure.cmake` for the reporters, then unset it as in `restore.log`. Run `python3 measure/extract.py` from the bench to recover maxima. No production code or pinned tests changed.

Yrsa supplied `neighbours.log` for the requested `ctest --test-dir build/gpu-test -R qwen4exp --output-on-failure` battery. The campaign inputs are `GUFO_QWEN4_GGUF` set to the Heretic file above and `GUFO_QWEN4_CORRUPT_DIR` set to `~/src/gufo-f16-bench/qwen4/q4-013/corrupt`. CTest's summary confirms the passes but does not print the environment or lock state.

The repository docs check produced identical output with and without this record. The existing public Qwen4 page lacks an index entry and links to missing benchmark and quality files (see the before and after reports in `docs_check.log`).
