# VISION_GATE_F16.md — F16-172 vision gate: baseline correction and final check

**Slice:** F16-172 — the standing vision path (/v1/chat/completions)
on the resident model must survive the whole campaign's changes.
Gate: vision outputs byte-identical to the campaign-start record
(F16-097 fixed set). Fidelity: byte-identical.
**Date:** 2026-12-12 EST (probe 23:43 EST; battery and reruns
completed 2026-12-13 00:11 EST). **Machine:** purpleraider
(homelink-775910, ROG Flow Z13, gfx1151).
**Tree gated:** Ugla main @
`b53fd8d76f5d4f46b73497d9444192d86e366289` — branch
`yrsa/f16-172-vision-final` fast-forwarded from its original base
`ac806793` to current main (the branch carries no commits of its
own; F16-172 changes no engine code — pure measurement slice).
Build: configure_exit=0, build_exit=0; binary `build-gpu/gufo`
sha256 `9a595db90bfeaffa6c317b22d6cd0a8e58b4d89f29db78d0977c21bde74ceb42`.
Resident supervisor pid 3207193 verified alive before and after
every run; never touched.

## Verdict: GATE PASS — on the corrected gate (see below)

F16-172 originally GATE-FAILED (2026-12-10) on the red case alone:
the tree's output hashed `ba19e9c3…` against the F16-097 fixed-set
value `5285cbaa…`. The investigation that followed (bisect endpoint
verification + the client-road experiment, both filed as addenda
to F16-172_RECORD.md) proved the failure is a **baseline
bookkeeping artefact**: the F16-097 red fixed-set value is a hash
of a client-written file, not of model output. On the corrected
gate banked by this document, the standing vision path's model
output is byte-identical at both ends of the campaign, and
F16-172's purpose is met.

## The artefact — what the F16-097 red baseline actually hashed

- F16-097 measured through the campaign's `ext-parity/client.py`
  (the F16-040 parity-harness client). In vision mode that client
  writes **`'OK: ' + <model content>`** to its output file — a
  harness success marker (its failure branch writes `ERROR: …`).
  The F16-097 gate hashed those client-written files.
- `printf 'OK: Red' | sha256sum` =
  `5285cbaaf57dd769e5c3a4986f25616f335ff241ed3477c471fb73c4e235fd64`
  — the F16-097 red "baseline". `printf 'Red' | sha256sum` =
  `ba19e9c3d5f49882ddaafed4f286a8a81491150426d321179270e27e74a89097`
  — the model's actual red-case content. The two differ by exactly
  the client's 4-byte prefix.
- F16-097's own archived raw response JSONs record model content
  `Red` on **both** its bases (`a2e6d4d8` "before" and `fe71fccb`
  "after"). The model never produced the `OK: ` prefix, on any
  base, ever.
- Live re-probes (2026-12-12) through both roads, on fresh builds
  of `fe71fccb` and on `ac806793`, are deterministic and identical:
  raw road -> content `Red` (`ba19e9c3…`); recovered client road
  -> client file `OK: Red` (`5285cbaa…`) with response-JSON content
  `Red`. 282 prompt tokens and image sha256 `5503ff8f…` at every
  point. **There is no culprit commit and no engine regression.**
- The photo case baseline is genuine model output: the F16-097
  photo road wrote unprefixed content, and the photo case passes
  byte-identical under the raw road. It is unchanged by this
  correction.
- The recovered client (sha256
  `eabe1543873980c30f1bd47449bbf29bd42e52d97eb7e5c29a14d9659073d546`)
  and all experiment evidence live on purpleraider under
  `~/src/gufo-f16-bench/vision172/` (`clientroad/`,
  `clientroad_steps/`, `bisect_steps/`, `bisect_log.txt`,
  `clientroad_log.txt`). The historical F16-097 record stands as
  written; `5285cbaa…` remains the correct hash of the
  client-written file — it is simply not a hash of model output.
  This document corrects the gate going forward; it does not
  rewrite F16-097.

## The ruling (main agent, Yrsa, 2026-12-12 ~23:40 EST)

> The F16-172 gate failure is a baseline bookkeeping artefact:
> the red fixed-set value hashed client output, not model output.
> The gate is re-baselined honestly on the model's raw output —
> red case fixed-set value = `Red` (sha256
> ba19e9c3d5f49882ddaafed4f286a8a81491150426d321179270e27e74a89097),
> photo case unchanged (sha256 4fef0914…) — with the reason and
> evidence recorded in full. On the corrected gate, F16-172's
> purpose is met: the standing vision path's model output is
> byte-identical across the whole campaign. Bank F16-172 and
> integrate it, closing the F16 road at 188/188 and REG-001.

## Corrected fixed set (the gate, from this slice forward)

Profile: side instance only; 26B-A4B Q8_0 + mmproj BF16 + MTP,
KV f16, `--cache-ram-bytes off`, greedy temp 0 / seed 42,
ctx 16384. Values are hashes of the model's raw response content
(raw OpenAI-shaped JSON road — no client prefix on either side).

| Case | Prompt tokens | Fixed-set sha256 | Content |
|---|---|---|---|
| red.png (sha256 `5503ff8f…`) | 282 | `ba19e9c3d5f49882ddaafed4f286a8a81491150426d321179270e27e74a89097` | `Red` |
| IMG_0884.JPG (sha256 `7b443498…`) | 280 | `4fef09144cf88377b0642dd249177105d55da8a487848fd859684b05fcdbd93b` | (photo description, 60 completion tokens) |

## Banking run on current main (2026-12-12 23:43 EST)

Harness: `~/src/gufo-f16-bench/vision172/banking/probe_bank.py`
(the F16-172 raw-road probe with the corrected red fixed-set
value); side instance :18776; 1 warmup + 2 graded reps per case.
Evidence: `~/src/gufo-f16-bench/vision172/banking/`
(`probe_results.txt`, `probe_state.txt`, per-rep outputs,
`serve_vision.log`).

| Case | Reps | Result |
|---|---|---|
| red | 3/3 identical, sha256 `ba19e9c3…`, 282 prompt tokens, 1 completion token, finish stop | **PASS** |
| photo | 3/3 identical, sha256 `4fef0914…`, 280 prompt tokens, 60 completion tokens, finish stop | **PASS** |

**VISION_VERDICT: PASS.**

## Battery (flock held, one heavy job at a time)

- Neighbour build exit 0; neighbour ctest
  (`http_server|http_serve_hardening|openai_chat|metrics_golden`):
  **100% passed, 5/5**.
- `ctest -L gemma4` (GUFO_KV_CACHE_TYPE=f16): **59 passed /
  3 skipped / 3 failed of 65** (skipped: gemma4.vision_encoder,
  gemma4.vision_session, gemma4.decode_regression — the same
  three skips as the original F16-172 run). Classification:
  1. `gemma4.artifact` — **pre-existing allowed failure**
     (F16-159 allowed set; signature `FAIL: 31B dimensions`,
     identical on record at F16-187's banking battery).
  2. `gemma4.target` — **pre-existing allowed failure**
     (F16-159 allowed set; clean-MTP near-tie family, REG-027;
     signature `greedy MTP differs from AR`, as on record).
  3. `gemma4.memory_regression` — **stale artefact, not a
     regression.** As-is FAIL line is exactly
     `FAIL: resident supervisor not alive before/after` — the
     test tooling's stale default resident pid (REG-019); every
     memory leg passes (used memory, idle GTT byte-identical,
     serve GTT growth in band). Solo rerun with
     `RESIDENT_PID=3207193` (no code change): rerun 1 — resident
     leg and all memory legs pass, but one churn cycle (the
     first Q6_K load) failed transiently at model creation
     (`weight upload staging allocation failed`); the identical
     Q6_K cycle later in the same run passed. Rerun 2 —
     **PASS, exit 0, 100%**. The same test passed in-suite at
     F16-187's banking battery on this same main with the
     override set.
- `gemma4.kv_q8_recheck` **Passed in-suite** (44.77 s) — the
  F16-187 heal's post-heal state holds on current main.
- `gemma4.prefill_regression`, an extra failure in the original
  F16-172 battery, did **not** fail here (passed in-suite).
- No failure is slice-caused (this slice changes no engine code)
  and none is new against the recorded baselines.

## Disposition

F16-172 is BANKED on this corrected gate and integrated into
main. REG-001 closes with this verdict: no bisect target exists,
because no flip ever occurred. The F16 road stands complete at
188/188.
