# W11 — Criteria Checker Part 2: SHED Entry/Exit + Post-Trim Return (MC9)

Author: MC9-W11, 2026-12-19. STAGING only: code + synthetic-fixture
self-check. No engine runs, no builds, no GPU work. Self-check results are
**tool validation only, not ladder evidence.**

## Deliverables (all on purpleraider, `~/src/gufo-f16-bench/memory-campaign/mc9/`)

- `checker/crit_shed_return.py` — Python 3, stdlib only.
- `checker/selfcheck/make_fixtures.py`, `checker/selfcheck/run_selfcheck.py`,
  and fixture dirs `case1_genuine_exit/`, `case2_exit_by_termination/`,
  `case3_no_trim_lines/` (each: sampler.csv, engine.log, sampler.stdout.log,
  manifest.json, sweep.env, expected.json).
- This file.

## Spec sections implemented (W5_METRIC_AND_CRITERIA_SPEC.md)

- **§6 / criterion (e) — SHED entry/exit.** Entry counts only with a
  `event=pressure_rung from=<lower> to=SHED_1|SHED_2` log transition inside
  STEADY/WAYDOWN **plus** sampler corroboration within `JOIN_TOL_S` (2 s):
  SHED_1 `U ≥ 0.92` or THRASH (smoothed primary ≥ `THRASH_PER_S` sustained
  `THRASH_SUSTAIN_S`); SHED_2 `U ≥ 0.95` or ≥ `EVICT_FAULT_COUNT` (3)
  EVICT_FAULT log events in 10 s. Uncorroborated entries are reported as
  `ENTRY_UNCORROBORATED` and do not count. Missing SHED_1/SHED_2 entry ⇒
  FAIL (`NEVER_ENTERED` / `ENTRY_MISSING_*`).
- **Exit = E1–E4, all required** (§6.3): E1 `EXIT_CONFIRM_SAMPLES` (3)
  consecutive samples with `U < 0.82` (SHED_1) / `0.85` (SHED_2), last joined
  to the exit transition, first after the paired entry; E2 dwell
  `t_x − t_e ≥ MIN_DWELL_S` (10 s); E3 run-alive at `t_x + 30 s`
  (`POST_EXIT_CONTINUATION_S`); E4 no sampler stop / last CSV row /
  shutdown line / `t_run_end` in `(t_x, t_x+30 s]` — any such event
  classifies the transition `EXIT_BY_TERMINATION` and it does not count.
  If the only candidate exits are termination exits, criterion (e) returns
  **FAIL with reason `EXIT_BY_TERMINATION`** (the anti-ratchet rule).
- **Direct-descent rule** (§6.3/R6): a counted `SHED_2 → WATCH|NORMAL` exit
  also satisfies the SHED_1 exit iff SHED_1 was never occupied on the way
  down after that SHED_2 entry; otherwise SHED_1 needs its own E1–E4 exit.
- **Final-descent condition**: after the last counted exit the rung must be
  WATCH/NORMAL, no later SHED re-entry, run-alive through `MIN_DWELL_S`;
  else FAIL `ENDED_IN_SHED`.
- **§7 / criterion (f) — post-trim return.** `t_trim` = last WAYDOWN log
  line matching the manifest's `trim_log_pattern`; settle
  `TRIM_SETTLE_S` (30 s) discarded; window `POST_TRIM_WINDOW_S` (60 s) of
  smoothed primary `R` (§3.1/§3.2 parsing + trailing-mean smoothing,
  cumulative-column derivation included): PASS iff median ≤
  `max(1.5·B, B+5/s)`, ≥95% (`RETURN_SUSTAIN_FRAC`) of samples ≤ that bound,
  no sample ≥ THRASH, run-alive at window end and 30 s beyond, and §6's
  final-descent holds. Window truncated by run end ⇒ FAIL
  `RUN_ENDED_BEFORE_RETURN_PROVEN`. Below-band medians are flagged
  `BELOW_BASELINE`, never failed (R7 one-sided band).
- **Usage fractions** are `mem_info_gtt_used / T` with `T` from the run
  manifest's `cap_C_bytes`: `R = max(0.12·C, 6 GiB)`, `T = C − R`.
- **All thresholds/parameters come from config**: `DEFAULT_CONFIG` (spec §8
  proposed defaults + Vince-fixed ladder fractions) overlaid by the first
  found `sweep.env` (`config_path` arg → `$MC9_SWEEP_ENV` →
  `<run_dir>/sweep.env` → mc9-dir `sweep.env`). No bare literals in logic.

## W3 log-contract findings applied

- `event=pressure_rung …` is MC4-CONTRACTED but **MISSING in source today**:
  if a run has no parseable transition lines, (e) is `INCONCLUSIVE`
  (`NO_TRANSITION_LOG`), never guessed.
- Context trim is MC6-EXPECTED with **format unratified** (W3 §2.4): if the
  manifest records no `trim_log_pattern` (no log source), (f) is
  `INCONCLUSIVE` with reason `NO_LOG_SOURCE` — never PASS, never FAIL.
  Only when a pattern *was* recorded pre-run and no line matches does §7.1
  apply: FAIL `NO_TRIM_LOGGED`. `event=ram_cache_trimmed` is never matched
  as a context trim (it does not contain the recorded pattern by
  construction; harness must not record it as the pattern).
- Log timestamps: W3 Logger format (`YYYY-MM-DD HH:MM:SS`, local, 1 s) is
  parsed via same-box `mktime`; ISO-8601-with-offset, leading-epoch, and
  explicit `ts_epoch=` forms are also accepted (fixtures use ISO-offset
  for timezone determinism).
- Run-alive (§6.1) requires a post-`t` non-shutdown log line carrying a
  progress/token field (`PROGRESS_FIELDS`, config; default
  `generated_tokens=/prompt_tokens=/token_count=/tokens_generated=`);
  shutdown patterns are config/manifest-carried (`SHUTDOWN_PATTERNS`).

## Interface conformance (W10 dependency — OPEN)

W10's `W10_CHECKER_NOTES.md`, `checker/series.py`, and `checker/__main__.py`
were **not on disk** on purpleraider at build time (mc9 dir held only
W1–W4 docs). Per brief, work did not block: the module implements the
interface the spec implies, in a shape a W10 aggregator can adapt cheaply:

- `load_config(run_dir=None, config_path=None) -> dict`
- `load_run(run_dir, cfg) -> RunData`
- `check_shed_entry_exit(run, cfg) -> verdict dict`
- `check_post_trim_return(run, cfg, baseline_B, shed=None) -> verdict dict`
- `evaluate(context) -> [verdict_e, verdict_f]` (context keys:
  `run_dir | run`, `config | cfg`, `baseline_B`)
- `CRITERIA = {"e": fn(run, cfg, B), "f": fn(run, cfg, B)}`
- Verdict dict: `{criterion, verdict: PASS|FAIL|INCONCLUSIVE, reason,
  details, flags}` — details carry counted/rejected entries and exits with
  rejection reasons, `T_bytes`, trim instant, window stats, coverage.
- Standalone: `python3 crit_shed_return.py <run_dir> [baseline_B]` prints
  both verdicts as JSON.

When W10 lands, the only expected change is a thin adapter in W10's
`__main__`/registry naming (function names above are the contract offered);
no criterion logic should need to move.

## W9 timeline dependency

`load_run` consumes `<run_dir>/timeline.json` when present, else raw
CSV/log. Assumed timeline schema (tolerant loader; W9 file was not on disk
either): `{manifest, samples|rows|timeline: [{ts, mem_info_gtt_used,
kfd_svm_range_restore_work_per_s}], transitions: [{ts, from, to}],
log_lines|log: [{ts, text} | str], sampler_start_ts, sampler_stop_ts}`.
Verified: case-1 fixture converted to this schema in /tmp re-evaluates to
(e) PASS / (f) PASS with `source: timeline.json`. If W9's real schema
differs, only `_load_timeline` changes.

## Self-check results (2026-12-19, purpleraider, tool validation only)

`python3 make_fixtures.py && python3 run_selfcheck.py` → **SELFCHECK PASS**:

| Case | (e) | (f) |
|---|---|---|
| case1_genuine_exit (SHED_2 entry, in-run E1–E4 exits SHED_2→SHED_1→WATCH, trim + return at B=2.0) | PASS/OK | PASS/OK |
| case2_exit_by_termination (only "exit" at +155 s; shutdown +160 s, sampler stop / run end +170 s, inside the continuation window) | FAIL/EXIT_BY_TERMINATION | not asserted |
| case3_no_trim_lines (no `trim_log_pattern`, no trim lines) | PASS/OK | INCONCLUSIVE/NO_LOG_SOURCE |

Module import check and timeline-path check also pass (see above).

## Open items / dependencies

1. **W10** module interface not yet landed — adapter may be needed (above).
2. **W9** timeline.json schema assumed — confirm against W9's real output.
3. **MC6** trim log format unratified → (f) stays `NO_LOG_SOURCE`
   INCONCLUSIVE on real runs until MC6 posts a format and the manifest
   records `trim_log_pattern` pre-run (W3 §4 item 2).
4. **MC4** rung-token spelling (NORMAL/WATCH/SHED_1/SHED_2 vs enum
   kWatch/kShed1…) unratified (W3 §4 item 1); parser matches the §2.1
   spellings only, per spec §6.1 (no pattern-guessing).
5. **MC8 ratification** of spec §8 defaults and R6/R7/R9 still pending;
   verdicts from this checker must be labelled `UNRATIFIED_PARAMETERS`
   by the aggregating report until then (flagging is the caller's layer;
   the config actually used is recoverable via `load_config`).
6. Baseline `B` is an input (from W-criteria part 1 / §4.2, the 32k run);
   this module never derives it — `baseline_B=None` ⇒ (f) INCONCLUSIVE
   `BASELINE_UNDEFINED`.
7. EVICT_FAULT corroboration counts log lines containing `evict_fault`
   (case-insensitive); no contracted EVICT_FAULT log format exists in W3 —
   if MC4/MC5 contract a different token, it is a one-line change in
   `check_shed_entry_exit`.

## UPDATE 2026-12-19 — W10/W9 landed during this build; integration verified

The sections above were written while W10/W9 files were still absent.
They landed concurrently; the module was adapted and verified against
the real interfaces the same session:

- **W10 interface (checker/__main__.py contract) — now implemented
  exactly:** `CRITERIA = [("shed_entry_exit", criterion_shed),
  ("post_trim_return", criterion_return)]`, each
  `fn(runs, config, timeline) -> {name, verdict, numbers, notes}` where
  runs is `{label: series.RunData}`, config is `series.Config`, and
  timeline is W10's segment-times dict. The waydown run is selected by
  manifest `waydown_run` (fallback: label `500k`, else max
  `context_tokens`). For (f), baseline `B` comes from
  `crit_flat_rise.compute_baseline(runs, config, timeline)` (spec §4.2);
  `B=None` ⇒ INCONCLUSIVE `BASELINE_UNDEFINED`. The standalone
  `evaluate(context)` / `check_*` functions remain for direct use.
- **End-to-end proof:** `python3 checker/__main__.py
  checker/selfcheck/case_pass --out-dir /tmp/w11_out_case_pass` runs the
  full aggregator with this module present: flat PASS, rise PASS,
  shed_entry_exit INCONCLUSIVE (`NO_TRANSITION_LOG` — that fixture
  carries no rung-transition evidence, by W10's design), post_trim_return
  INCONCLUSIVE (`POST_TRIM_WINDOW_UNJUDGEABLE`), overall INCONCLUSIVE
  with `UNRATIFIED_PARAMETERS` + `THRASH_BINDING_UNRATIFIED` flags —
  matching that fixture's expected overall. No CRITERION_ERROR.
- **W9 timeline.json schema (real, from rung_tracker.py):** loader now
  also accepts `sampler_rows`, a non-dict (path-string) `manifest`, and
  top-level `cap_C_bytes`. Note W9's rows carry usage but not the restore
  primary, so a timeline-only run dir can judge (e) but (f) will be
  coverage-INCONCLUSIVE — correct per §3.3, not a defect.
- **Rung spellings:** following W9's resolution of the W3 §2.1 ambiguity,
  the transition parser accepts BOTH `NORMAL/WATCH/SHED_1/SHED_2` and
  `kNormal/kWatch/kShed1/kShed2`, normalised internally (MC4 ratification
  still owed; recorded here as a deviation from a strict reading of
  spec §6.1, taken to match the crew's tracker).
- **sweep.env (W16):** the real mc9 `sweep.env` uses the same key names
  this module reads (`SHED_1_ENTER_FRAC`, `RESERVE_FRAC`, §8 names, …);
  `series.Config` values overlay `DEFAULT_CONFIG` in the W10 adapter.
- **File-collision note:** `checker/selfcheck/run_selfcheck.py` is now
  W10's crew runner (it replaced the W11 runner of the same name in the
  shared selfcheck dir; it asserts (c)/(d) and prints (e)/(f) verdicts).
  W11's fixtures (`case1_*`, `case2_*`, `case3_*`, `make_fixtures.py`)
  are untouched and were re-verified directly against the final module
  after the W10 adaptation: all 5 assertions PASS (table above).
