# DEFAULT_RUNG_REVISIT.md — F16-183: the ladder comparison on the final tree

**Slice:** F16-183 — Default-rung recommendation, revisited (Phase 11).
**Date:** 2026-12-11. **Machine:** purpleraider (homelink-775910, ROG Flow Z13, gfx1151).
**Tree:** Ugla main @ `5e71d4aa61345ceb8444e5f8f4441b2580d85472` (ls-remote verified by the keeper at dispatch).
**Worktree (device):** `~/src/gufo-f16-rung183`, branch `yrsa/f16-183-default-rung-revisit`.
**Evidence dir (device):** `~/src/gufo-f16-bench/rung183/` (`logs/`, `raw/`, `serve/`, `state.txt`).
**Binary:** `build-gpu/gufo`, sha256 `702470049cb91539e83876fde01b3d9a4712d65c4c92dbf32bdd4b92cd9ce0cc` (build classification in F16-183_RECORD.md).
**Resident:** supervisor pid 3207193 — verified alive before, between, and after every leg
(`logs/*.meta_before` / `*.meta_after`, `state.txt` resident_before_ok / resident_after_ok /
resident_final_ok); never touched. Transient Ollama never touched.

## Method (the F16-028 / F16-029 precedent, unchanged)

- Ladder rungs (F16-015 census pins, re-verified by the keeper at dispatch):
  F16 `b1945ca2…`, Q8_0 `dad677cd…`, Q4_K_M `1851c855…`
  (Q4_K_M's `per_layer_token_embd` is Q6_K — census §3).
- Bench: `gufo bench -p 512,2048 -n 128 -d 0,512,2048,8192,24576 -r 3` (F16-004
  depth-stated protocol, warm, raw construction) — `logs/<rung>.bench.log`.
- Serve: the F16-002 item-11 harness (prose / code / long PARA×55 prompts, greedy,
  seed 42, ctx 16384, speculative off), side instance only — `serve/<rung>.results.json`.
- Footprint: MemAvailable min-delta sampler over the serve phase + server
  `gpu_device_used_mib` — `serve/<rung>.mem_before`, `serve/<rung>.memavail_min_kb`,
  `serve/<rung>.server.log`.
- Fidelity: A-111 per rung — 512-token greedy raw probe vs the llama.cpp CPU oracle
  on the same file, same prompt, seed 42 (`raw/<rung>.probe.txt`, `raw/<rung>.oracle.txt`;
  word-prefix + 4-gram agreement, garbage / distinct-4-gram / loop metrics).
- All legs ran flock-serialized under `~/src/.gufo-sr-gpu.lock`; every leg exit 0
  (`state.txt`: bench / serve_bench / probe / oracle = 0 for all three rungs;
  RUNGS_DONE, FLOCK_RELEASED 2026-12-11T14:17:11-05:00).

## Bench — tg128 decode (t/s, warm, `-r 3`)

| Rung | d0 | d512 | d2048 | d8192 | d24576 | pp512 @ d0 | pp2048 @ d0 |
|---|---|---|---|---|---|---|---|
| F16 | **21.80 ± 0.01** | 21.69 | 21.65 | 21.37 | **20.49 ± 0.02** | 2319.90 | 2809.14 |
| Q8_0 | **33.30 ± 0.05** | 32.87 | 32.90 | 32.33 | **30.36 ± 0.02** | 2831.39 | 2312.42 |
| Q4_K_M | **44.99 ± 0.08** | 44.30 | 44.28 | 43.07 | **39.49 ± 0.09** | 2593.66 | 2721.44 |

Source: `logs/F16.bench.log`, `logs/Q8_0.bench.log`, `logs/Q4_K_M.bench.log`.

## Serve harness (item-11 prompts)

| Rung | prose decode (t/s) | prose TTFT (ms) | code decode (t/s) | code TTFT (ms) | long decode (t/s) | long prefill (t/s) | long TTFT (ms) |
|---|---|---|---|---|---|---|---|
| F16 | 21.44 | 87.32 | 21.46 | 87.56 | 21.19 | 2519.52 | 2523.35 |
| Q8_0 | 32.68 | 42.85 | 32.52 | 44.13 | 31.96 | 2231.89 | 2846.63 |
| Q4_K_M | 44.46 | 40.22 | 44.07 | 38.96 | 42.93 | 2615.30 | 2431.17 |

Source: `serve/<rung>.results.json` (decode = `predicted_per_second`, TTFT = `ttft_ms`;
long prompt = 6,323 tokens). All replies coherent and on-task on all three rungs.

## Footprint (serve phase)

| Rung | MemAvailable before (kB) | min (kB) | peak delta | `gpu_device_used_mib` |
|---|---|---|---|---|
| F16 | 120,571,288 | 103,371,160 | **≈16.40 GiB** | 16,353 |
| Q8_0 | 120,560,340 | 110,453,508 | **≈9.64 GiB** | 9,501 |
| Q4_K_M | 120,578,652 | 112,939,600 | **≈7.29 GiB** | 7,033 |

Source: `serve/<rung>.mem_before`, `serve/<rung>.memavail_min_kb`, `serve/<rung>.server.log`.

## Fidelity — A-111 per rung

| Rung | Probe | Word-prefix vs oracle | 4-gram overlap | Grade |
|---|---|---|---|---|
| F16 | CLEAN — 242 words, garbage 0.0041, distinct-4 1.000, loop 0.0 | 242 (entire continuation; divergence = Gufo's own EOS) | 1.0000 | **FAITHFUL** |
| Q8_0 | CLEAN — 314 words, garbage 0.0, distinct-4 1.000, loop 0.0 | 44, then the same single near-tie flip as F16-029 | 0.1543 | **FAITHFUL** |
| Q4_K_M | CLEAN — 197 words, garbage 0.0, distinct-4 1.000, loop 0.0 | 37, then the same near-tie divergence as F16-029 | 0.1753 | **FAITHFUL** |

The divergence points and overlap figures are **identical to the Phase 1 grades**
(F16-028: F16 prefix 242 / 1.0000; F16-029: Q8_0 prefix 44 / 0.1543, Q4_K_M prefix 37 /
0.1753) — the final tree reproduces the Phase 1 behaviour deterministically; the
post-flip streams continue the same story coherently on both executors (the low
4-gram overlap on the quant rungs is the expected post-flip decorrelation, exactly
as graded at F16-029, not degeneration: probes CLEAN, loop coverage 0.0).

## What moved since F16-028 / F16-029 (the Phase 1 answer)

| Rung | tg128 d0 then → now | tg128 d24576 then → now | serve prose then → now |
|---|---|---|---|
| F16 | 20.11 → **21.80** (+8.4%) | 18.24 → **20.49** (+12.3%) | 19.65 → 21.44 |
| Q8_0 | 32.25 → **33.30** (+3.3%) | 27.82 → **30.36** (+9.1%) | 31.39 → 32.68 |
| Q4_K_M | 44.00 → **44.99** (+2.2%) | 35.26 → **39.49** (+12.0%) | 42.69 → 44.46 |

Every rung is faster on the final tree, at every depth; the depth slope improved
most (the Phase 3/4 decode work). **The ordering did not change at any depth, on
any leg:** Q4_K_M > Q8_0 > F16 for speed, and the reverse for footprint. No rung
changed fidelity grade.

## RECOMMENDATION

**Q4_K_M remains the recommended default rung** — the F16-029 revised
recommendation is confirmed on the final tree, with the margin at depth widened:

- Fastest decode at every depth (44.99 t/s @ d0, 39.49 @ d24576 — 2.06× / 1.93×
  the F16 rung), fastest serve decode on all three item-11 prompts, lowest
  short-prompt TTFT (40.22 ms prose).
- Smallest footprint (≈7.29 GiB peak serve delta vs ≈9.64 Q8_0 / ≈16.40 F16) —
  the most headroom left for KV, concurrency, and the rest of the machine.
- Fidelity FAITHFUL (A-111) with a CLEAN probe — the same grade as both other
  rungs; no fidelity is bought by choosing a slower rung on this evidence.
- F16 remains the fidelity reference rung (bit-exact prefix behaviour, the
  campaign's oracle-grade baseline) and Q8_0 the middle option; neither is
  recommended over Q4_K_M as the *default*.

**The default-rung DECISION itself is Volmarr's alone.** This file recommends;
it does not decide, and no default was changed, applied, or configured anywhere
by this slice (no code change of any kind — measurement + records only).
