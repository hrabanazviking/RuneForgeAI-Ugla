# W7 — Down-Ramp Design Notes (MC9, Ugla Memory Campaign, M5 staging)

Worker: W7, MC9 crew. Date: 2026-12-19. **STAGING — design only. No engine
runs, no builds, no GPU work, no sampler runs were performed.**
Deliverables (both in `~/src/gufo-f16-bench/memory-campaign/mc9/`):

- `fixtures/sequence.json` — the machine-readable DOWN sequence (this file
  is its human companion)
- `W7_DOWNRAMP_NOTES.md` — this file

Sources read for this design (every number below carries one):

- W5 spec on the VM: `W5_METRIC_AND_CRITERIA_SPEC.md` — §4 (baseline/flat),
  §5 (rise), §6 (shed entry/exit, E1–E4), §7 (post-trim return), §8
  (parameter defaults). **The spec is a PROPOSAL pending MC8 ratification**;
  all thresholds/timings below use the §8 proposed defaults and must be
  re-read from the ratified table at arm time.
- On purpleraider: `W4_FIXTURE_RECON.md` (§3.3 down-ramp reuses the same
  fixture files descending with short interleaves; §3.4 file layout;
  sr8 `sequence.json` [path, max_tokens, kind] precedent) and
  `W8_HARNESS_NOTES.md` + `m5-sweep.sh` (W8's files **were** present at
  read time; UP/DOWN/IDLE per-depth serve lifetime, session close =
  HTTP client disconnect, `DOWN_SETTLE_SECONDS=20`, `IDLE_SECONDS=60`,
  `DOWN_GEN_TOKENS=64`, `IDLE_GEN_TOKENS=32` defaults in the script).
- `sweep.env` (W16): `DEPTHS=32768,131072,262144,524288`,
  `FIXTURE_LABELS=32k,128k,262k,500k`, `CONTEXT_<depth>` = depth + 8192,
  `YARN_524288=1` only.

## 1. Fixture / generation status (dependency, not a blocker)

Verified on purpleraider 2026-12-19: **`fixtures/` does not exist yet** —
W6's fixture files and manifest are not landed. `sequence.json` therefore
references fixtures **by manifest name** (W8's `fixtures/manifest.tsv`
contract: `name, tokens, path, sha256`), with W4 §3.4 file names alongside:

| Manifest name | File (W4 §3.4) | Target tokens | Status |
|---|---|---|---|
| `32k` | `prompt_032768.txt` | 32,768 | PENDING_GENERATION |
| `128k` | `prompt_131072.txt` | 131,072 | PENDING_GENERATION |
| `262k` | `prompt_262144.txt` | 262,144 | PENDING_GENERATION |
| `500k` | `prompt_500000.txt` | 500,000 | PENDING_GENERATION |
| `short` | `prompt_short0128.txt` | 128 | PENDING_GENERATION |

Note the deliberate mismatch: the deepest **fixture** is 500,000 tokens
(W4) while the deepest **serve depth/context** is 524,288 / 532,480
(sweep.env). Do not "fix" either number to match the other. No soak-family
file may be substituted (W4 §2.4: none is token-exact for Qwen4).

## 2. The descent shape

Per depth run, inside ONE serve lifetime (W8): UP → DOWN → IDLE.
DOWN reuses the same fixture files **descending**, with a 128-token
`short` interleave between rungs (W4 §3.3, sr8/soak146 house precedent):

- 32768: `32k → short`
- 131072: `128k → short → 32k → short`
- 262144: `262k → short → 128k → short → 32k → short`
- 524288: `500k → short → 262k → short → 128k → short → 32k → short`
  — **this is the `waydown_run`**; criteria (e) and (f) are judged only here.

Every transition is three explicit steps in `sequence.json`:
`close_session` (≥1 s) → `dwell_no_load` (≥45 s) → `open_session_steady`
(≥30 s at the next fixture, `max_tokens=64`, matching W8's
`DOWN_GEN_TOKENS`). The final leg of every run is followed by
`close_session` → final IDLE (≥120 s, split into three named segments) →
`idle_probe` (`short`, `max_tokens=32`, matching W8's `IDLE_GEN_TOKENS`).

Honest limit (carried from W8): session close is HTTP client disconnect —
the only close the serve path exposes. Whether the serve process actually
releases session/KV memory on disconnect is exactly what the run measures;
this design asserts nothing about it in advance.

## 3. Why the dwell is 45 s and the steady is 30 s

- **Dwell 45 s.** A counted exit (W5 §6.3) needs: E1 — 3 consecutive
  sampler samples below the exit threshold (≥3 s at 1 Hz); E2 — ≥10 s
  dwell in the rung; E3 — run-alive proven **30 s after** the exit.
  Worst case the exit transition logs ~3 s into the dwell, so E3 completes
  at ~33 s. A 45 s dwell covers 3 + 30 with 12 s of margin for the 2 s
  log/CSV join tolerance and sampler jitter — and it guarantees the E3
  window completes **before** the next session opens and re-raises usage.
  **W8's current `DOWN_SETTLE_SECONDS=20` cannot satisfy E3 and must be
  raised to ≥45 for a judged run** (see §6).
- **Down-steady 30 s.** Long enough to be a real occupation of the rung:
  ≥ `MIN_DWELL_S` (10) for any rung it enters, and equal to
  `RISE_SUSTAIN_S` (30), the spec's shortest "sustained, not a spike"
  window. That session's own exit continuation (30 s) is covered by the
  following 45 s dwell — or, for the last leg, by the 120 s final IDLE.
- **Final IDLE 120 s** = `TRIM_SETTLE_S` 30 (discard) + `POST_TRIM_WINDOW_S`
  60 (judged window) + 30 s run-alive tail (§7.3 requires run-alive at the
  end of `W_post` **and** for `POST_EXIT_CONTINUATION_S` beyond it).
  30 + 60 + 30 = 120, no segment shortenable. **W8's current
  `IDLE_SECONDS=60` covers only the settle + half the window and must be
  raised to ≥120** (see §6).

## 4. Spec-window mapping table

| Spec window (W5) | Value | Where the sequence produces it |
|---|---|---|
| §4.1 warmup discard `BASELINE_WARMUP_S` | 30 s | UP constraint UP-1: first 30 s of every STEADY discarded |
| §4.1 `MIN_STEADY_S` (STEADY′) | ≥60 s | UP-1: STEADY total ≥90 s post-prefill, every run |
| §4.2 baseline B | 32k STEADY′ median | UP-2: 32768 run only; no idle/cross-run contribution |
| §5.1 `RISE_SUSTAIN_S` at 262k | ≥30 s consecutive | UP-3: inside the 262144 run's ≥60 s STEADY′ |
| §6.2 SHED_1/SHED_2 entries | log + sampler agree | UP-4: must occur on the 524288 run's UP/WAYDOWN; DOWN cannot manufacture them |
| §6.3 E1 exit confirm | 3 consecutive U < 0.85 (SHED_2) / 0.82 (SHED_1) | 524288 DOWN dwells, esp. steps D500-2 (SHED_2) and D500-8 (SHED_1 if occupied) |
| §6.3 E2 `MIN_DWELL_S` | ≥10 s | Subsumed by every 45 s dwell + 30 s steady occupation |
| §6.3 E3 `POST_EXIT_CONTINUATION_S` | 30 s alive after exit | Remainder of the 45 s dwell after the exit; final exits covered by the 120 s IDLE |
| §6.3 E4 no termination in window | none in (t_x, t_x+30 s] | Failure semantics §5: serve shutdown only after the final `idle_probe` |
| §6.3 final descent | WATCH/NORMAL held ≥10 s, alive | Steps D500-19…D500-21 (close 32k → 45 s dwell → short leg) |
| §6.3 direct descent `SHED_2 → WATCH` | counts for SHED_2; for SHED_1 only if SHED_1 never occupied on the way down | D500-2 is designed as the direct-descent window; D500-8 exists precisely for the through-SHED_1 case |
| §7.2 `TRIM_SETTLE_S` | 30 s after last trim | `idle_settle` segment (D500-23 and analogues) |
| §7.3 `POST_TRIM_WINDOW_S` | 60 s, alive at end + 30 s beyond | `idle_window` (60 s) + `idle_alive_tail` (30 s), D500-24/D500-25 |
| §3.3 coverage / `GAP_MAX_S` | ≥0.95, no gap >3 s | UP-5: sampler runs continuously through UP/DOWN/IDLE; phase stamps from the manifest, never inferred |

For the three non-waydown runs the same windows are produced as
analogues/rehearsal (their DOWN data is evidence for the record; (e)/(f)
are judged only on the 524288 run, per W5 §6/§7).

## 5. Failure semantics — FAILED_TO_DESCEND, never a manufactured exit

- Each dwell carries `timeout_s: 120` (45 s minimum + 75 s grace). If by
  timeout there is **no run of 3 consecutive sampler samples** with usage
  fraction `U` below the relevant exit threshold (0.85 SHED_2 / 0.82
  SHED_1 / 0.78 WATCH, fractions of `T`), the harness marks the step
  **`FAILED_TO_DESCEND`** in the manifest (with the last `U` values),
  **keeps recording**, and proceeds to the next scheduled step. A late
  descent in a later step is still real evidence.
- **The harness must never kill, TERM, unload, or restart the serve
  process to make usage fall.** W5 §6.3 E4 classifies any exit with a
  termination in its 30 s window as `EXIT_BY_TERMINATION` — it does not
  count. A manufactured exit is a false pass, the exact failure this
  campaign exists to catch ("a ladder that cannot come back down is a
  ratchet"). Serve shutdown happens only after a depth run's final
  `idle_probe`, in W8/W3 stop order.
- The only aborts remain W8's pre-existing **safety** tripwires (engine
  lost, MemAvailable floor, extreme restore rate). An aborted run's
  partial DOWN data is not descent evidence.
- **Trim timing (524288 run):** if the last logged trim lands so late
  that settle 30 + window 60 + alive-tail 30 cannot complete before run
  end, the harness must **extend** the idle (record `idle_extended_s`)
  rather than end the run — ending early is FAIL
  `RUN_ENDED_BEFORE_RETURN_PROVEN` (W5 §7.3), not a shortcut.
- A `FAILED_TO_DESCEND` step does not block later steps or later depths
  (never-block-banking).

## 6. Required harness changes for W8 (sequence constraints)

1. `DOWN_SETTLE_SECONDS`: 20 → **≥45** (per-dwell minimum in
   `sequence.json`; the dwell is per-transition, not per-phase).
2. `IDLE_SECONDS`: 60 → **≥120**, structured as settle 30 / window 60 /
   alive-tail 30, then the short probe.
3. Consume `fixtures/sequence.json`: `m5-sweep.sh` currently derives the
   DOWN leg list from `manifest.tsv` sorted descending (which yields
   `500k → 262k → 128k → 32k → short`, **no short interleaves** and a
   single settle per leg). The adapter must instead follow the step list
   (interleaves, per-step timeouts, `FAILED_TO_DESCEND` marking,
   idle extension on late trim).
4. UP steady enforcement (UP-1): do not stamp `t_steady_end` before
   90 s post-prefill even if the 512-token decode finishes sooner —
   extend decode or add a same-depth session without resetting
   `t_steady_start`. Otherwise (c)/(d) and the baseline are
   `INCONCLUSIVE (SEGMENT_TOO_SHORT)` by construction.
5. Manifest additions per DOWN step: step id, start/end `date -Ins`
   stamps, outcome (`descended` / `FAILED_TO_DESCEND`), and
   `idle_extended_s` when §5's trim rule fires.

## 7. Per-depth timing budget (minimum wall time, arithmetic shown)

Constants: close 1 s, dwell 45 s, down-steady 30 s, final IDLE 120 s,
idle probe 15 s, UP steady ≥90 s per run. Prefill/decode execution,
serve startup/readiness, and sampler start/stop are **excluded** (real
wall time on top; prefill at 500k will dominate them). Each
`FAILED_TO_DESCEND` dwell adds up to +75 s beyond its minimum.

| Run | DOWN steps sum | Final IDLE | Probe | DOWN+IDLE total |
|---|---|---|---|---|
| 32768 | 1+45+30+1 = **77** | 120 | 15 | **212 s** |
| 131072 | 1+45+30+1+45+30+1+45+30+1 = **229** | 120 | 15 | **364 s** |
| 262144 | (1+45+30+1)+(45+30+1)+(45+30+1)+(45+30+1)+(45+30)+1 = **381** | 120 | 15 | **516 s** |
| 524288 | 8×1 + 7×45 + 7×30 = 8+315+210 = **533** | 120 | 15 | **668 s** |

- DOWN+IDLE sweep total: 212 + 364 + 516 + 668 = **1,760 s**
- UP steady minimum: 4 × 90 = **360 s**
- **Sweep minimum wall time: 1,760 + 360 = 2,120 s = 35 min 20 s**,
  plus the excluded items above. Worst case if every one of the 16
  dwells times out: +16 × 75 = +1,200 s → ≈ 55 min 20 s plus exclusions.

## 8. Dependencies / open items

- **W6 fixtures + manifest** — not landed (see §1); sequence is written
  against manifest names so it stands when they land. If W6 names the
  short fixture anything other than `short`, only the manifest name in
  `sequence.json` changes.
- **MC8 ratification of W5** — all thresholds are §8 proposals until
  ratified; a checker must label verdicts from unratified defaults
  `UNRATIFIED_PARAMETERS` (W5 §8).
- **W8 harness changes** — §6 above; until they land, a run under the
  current defaults (20 s settle / 60 s idle / no interleaves) cannot
  produce judgeable (e)/(f) evidence, however the engine behaves.
- **YaRN at 524288** — `yarn_serve=unverified` (W8); the pre-flight
  verification leg in the run book is owed before that depth is proven.
  This design does not change that status.

— W7, MC9 crew, 2026-12-19. Design only; staged for MC9 coordinator review.
