# Q4-035 PLE projections live in-engine

**Verdict: PASS — PLE is live in the engine, and it is not a no-op.** On the real Heretic GGUF, through the real ROCm engine, removing PLE changes the logits at every one of 32 teacher-forced steps (mean RMSE 1.876, mean KL 1.041 nats on identical prefixes) and changes the very first greedy token; free-running generation diverges completely (top-1 agreement 0/32, mean KL 17.0 nats). The falsification counter proves the off state is a true off: PLE-on gathered 576 n-gram rows (440 disk reads + 136 cache hits), PLE-off gathered exactly 0.

Phase 4 — PLE workstream. Base and banking base: fork main `34c8b153`. Model: `/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf`, sha256 `ea8d8436010048759950f20954f78be20a5fea315982053ec70a0609f214a0ab` (re-verified on disk this slice; see EVIDENCE.md). Bench dir: `~/src/gufo-f16-bench/qwen4/q4-035/`. Full forward-path trace: INVESTIGATION.md in the bench dir.

## How PLE enters the forward computation (trace, from disk at 34c8b153)

- `Config::FromGguf` (`qwen4exp_model/config.cpp`) parses GGUF `qwen4exp.ple.layers = [1]`: `ple_layer=1`, `ple_heads=(3-1)*8=16`, `ple_head_dim=128` (`embedding_length_per_layer_input`), `PleEmbeddingDim()=2048`, hashed row space `ple_rows=160,003,086` (the file's `per_layer_token_embd.weight` carries 160,003,584 rows x 128; Q4-033 proved the reader serves its rows).
- `ModelWeights::Bind` binds the table (disk-only) and, only for blk.1, `ple_key`, `ple_value`, `ple_norm_key`, `ple_norm_query`, `ple_norm_conv`, `ple_conv1d` (`weights.cpp:240-253, 328-347`). Missing `ple_*` on the named layer would fail the load, not skip silently.
- Per forward pass, the executor hashes each token's n-gram rows and starts an async table read (`PleFetch` / batch.cpp prologue); at layer 1 only, `Executor::Ple` (`rocm/executor_layers.cpp:970`) waits for the rows, quantizes them, runs `Dense(ple_key)` + `Dense(ple_value)`, RmsNorms key and query (the residual), `PleGate`, RmsNorm, the dilated causal `PleConv` over `ple_history_`, and `PleInject` — mutating the residual `res` in place before blk.1's own mixer. Everything downstream of layer 1 therefore sees PLE.
- No PLE toggle existed (no env var, no `ModelOptions` field, no config flag; INVESTIGATION.md section 3).

## The switch (the slice's only engine change)

`src/families/qwen/qwen4exp_model/config.cpp`, +11/-1: when env `GUFO_QWEN4_PLE_OFF=1`, `FromGguf` skips the `ple.layers` block, leaving `ple_layer=-1` — the engine's native "artifact carries no PLE" state. Every consumer keys on `ple_layer>=0` / `IsPleLayer`, so the off run takes exactly the code a no-PLE artifact takes: no table bind, no `ple_*` bind, no gather, no `Ple()`. Unset (default), parsing and behaviour are bit-identical to base (the neighbours battery and the run3 reproduction below both ran the default path). This is an A/B audit switch, recorded here, not a product feature.

Contamination audit (the Q4-038 warning — `EnsureRes32` at `executor_passes.cpp:658` is keyed on `IsPleLayer`): the non-PLE-compute behaviours keyed on `ple_layer` are (1) `EnsureRes32` at the PLE layer — a value-exact BF16->F32 widening (`executor_layers.cpp:1824`); every F32 reader of the residual calls it before reading, and BF16 readers read `res16` directly, so the residual values entering blk.1 are the same BF16 values in both modes, and `res16_ok_` (re-narrowing) is not PLE-keyed; (2) fused next-norm placement for the PLE layer's mixer (same RmsNorm, same F16 `xn` storage — placement only); (3) graph split point and snapshot/scratch sizing (no arithmetic). The measured effect (below) is also ~7.5x the engine's own numeric distance from its FP32 reference (Q4-032: overall logit RMSE 0.2518), far above any placement-level rounding.

## Proof runs (one flock hold, 08:01:57-08:02:25 EST; run_all.log, run2/)

Bench harness `ple_ab.cpp` (bench-only, built via `ple_ab.cmake` on the q4-032 pattern): fixed prompt `The capital of France is` (tokens 760 6511 314 9338 369), fresh autoregressive session, 4,096 context, MTP/DFlash2 off. Four runs: greedy 32 steps and teacher-forced (TF) 32 steps over the PLE-on greedy tokens, each PLE-on and PLE-off, saving all 248,320 logits per step.

| Observable | PLE-on | PLE-off |
| --- | ---: | ---: |
| config ple_layer | 1 | -1 |
| ple_heads / head_dim / embedding_dim | 16 / 128 / 2048 | 0 / 0 / 0 |
| resident bytes | 37,279,605,248 | 37,257,069,056 |
| snapshot bytes | 67,152,112 | 66,857,200 |
| n-gram rows after Sync (5 tokens) | 80 (= 5 x 16 heads) | 0 |
| n-gram rows final (36 tokens) | 576 (440 disk + 136 cache + 0 dedup) | 0 |

Resident delta is 22,536,192 B — the blk.1 `ple_*` projections only; the 21,760,487,424 B table is disk-resident and never counted in resident bytes. Snapshot delta is 294,912 B, exactly `PleConvHistory() (9) x HcDim() (8192) x 4` — the PLE conv history leaving the snapshot, as predicted before the run. (Consequence: snapshots must not be exchanged between PLE-on and PLE-off models.) The counter invariant `rows = dedup + cache_hits + disk_reads` holds (576 = 0 + 136 + 440).

## Graded difference (grade.py over the saved logits; grade.log)

Teacher-forced — identical prefix at every step, so each row is the pure PLE effect at that depth:

| TF metric (32 steps) | Value |
| --- | ---: |
| Logit RMSE mean / median / max | 1.87625889 / 1.74884944 / 3.10529764 |
| KL(on\|\|off) mean / median / max (nats) | 1.04125768 / 0.199331903 / 7.25026687 |
| Top-1 agreement | 27/32 (flips at steps 1, 2, 4, 6, 13) |
| Step 1 (predicting ` Paris`) | RMSE 3.0912017, max abs 15.2934709, KL 7.25026687; on argmax 11751 (` Paris`), off argmax 2894 |

Every TF step's RMSE is >= 1.277 — the effect is present at all 32 depths, largest in the first steps. Free-running greedy compounds it: top-1 agreement 0/32 from step 1, RMSE mean 3.37401749, KL mean 17.0009103 nats. PLE-on text: ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital` (matches Q4-032's generation token-for-token). PLE-off text: ` important ___ (Finance - International Monetary Fund, Inc. (Serbian) Limited - Eu Roifort International, Inc. (Serbian) International - Sy` — a different, incoherent continuation, which is expected: the model was trained with PLE, so a PLE-less forward is off-distribution. The gate asks for a real graded difference, not for PLE-off to stay coherent.

Determinism/reproduction: PLE-on greedy logits and PLE-on TF logits are byte-identical (sha256 `976e9e024ff617c54997afd1b2ef0cad71518bd19956ee00a32f28d118ecc3f1`); the first run of the day (run/, pre-counter binary) produced the same greedy tokens; and after a whitespace-only clang-format fix to the switch, a rebuilt binary reproduced both greedy logit files bit-for-bit (run3/: on `976e9e02...`, off `ff7b4819b89d338ae62f7ed9af025db6e16bb111dc376c86d15ed425c06dd755`).

## Neighbour battery

`ctest --test-dir build/gpu-test -R qwen4exp --output-on-failure`, flock-held, `GUFO_QWEN4_GGUF` = Heretic, `GUFO_QWEN4_CORRUPT_DIR` = q4-013 corrupt fixtures, switch unset: **19/19 passed in 121.68 s** (neighbours.log, LastTest.log), EXIT=0. Read against the day's baseline (q4-038 BASELINE.md): under today's heavy multi-crew contention the base itself measured 18/19, the one failure being `qwen4exp_load_test`'s page-cache-sensitive mincore check (78.5% vs 99.9% required); Q4-033 passed 19/19 in 120.88 s on a calm box at this same commit. This slice's 19/19 matches the calm-box count; absolute times today are contention times, not calm-machine times.

## Machine notes (honest context for the timings)

purpleraider rebooted ~04:35 EST; no heavy run was started until the box had settled, MemAvailable was ~110-120 GB throughout, and every GPU run held `flock ~/src/.gufo-sr-gpu.lock`. The lock queue was the day's bottleneck: the first greedy run waited ~50 min behind other crews' batteries, and the consolidated four-run script queued from 06:05 to 08:01 behind (among others) the c6 baseline's 425-test continuation, which held the lock through CPU and sanitizer phases. Once the lock was held with a warm page cache, all four A/B runs completed inside a single 28 s hold. Queue waits are reported here so no wall-clock above is mistaken for engine time.

## Scope

Proven: PLE projections are consumed live by the ROCm engine's single-session path (Sync/Evaluate) at blk.1 on the real Heretic file, with a graded, counter-verified on/off difference on one fixed prompt over 32 steps. Not claimed: batched-path (`batch.cpp`) A/B (it shares the same config gate and `Ple()`; not separately exercised), other prompts, long contexts, sampling modes, or speed (Q4-038 owns PLE timing). The env switch defaults to stock behaviour and changes no artifact.

Evidence in `~/src/gufo-f16-bench/qwen4/q4-035/`: CODEX_TASK.md (brief + addendum), INVESTIGATION.md, EVIDENCE.md, ple_ab.cpp/.cmake, build logs, run_ab.log + run/ (first pair), run_all.log + run2/ (graded set), run3.log + run3/ (post-format reproduction), grade.py/.sh/.log, neighbours.sh/.log, LastTest.log.
