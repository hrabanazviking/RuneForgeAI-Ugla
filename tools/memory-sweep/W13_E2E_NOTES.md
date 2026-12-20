# W13 — Checker End-to-End Assembly Verification (MC9, M5 staging)

Worker W13, 2026-12-19. LIGHT staging work only: synthetic fixtures +
tool runs. No engine runs, no builds, no GPU work.

**SYNTHETIC DATA VALIDATES TOOLS ONLY. The fixtures below are synthetic
sampler CSVs / engine logs; they are NOT ladder evidence and prove
nothing about any real run.**

## Deliverables (verified from disk on purpleraider)

- `checker/selfcheck_e2e/` — `gen_e2e.py` (deterministic fixture
generator), three sweep cases (`case_pass/`,
`case_mutant_exit_by_termination/`, `case_mutant_primary_unavailable/`),
`expected_verdicts.json`, `verify_e2e.py`, `run_e2e.sh` (regenerates
fixtures, runs rung_tracker -> checker __main__ -> verify; exit 0 =
all expectations met), plus generated `timelines/` and `output/`.
- One glue fix in `checker/__main__.py` (see Seam S2).
- This file.

## Fixture design

- Four run dirs per case (32k/128k/262k/500k), manifests per W2/W3/W5
sect.1 (all `series.REQUIRED_MANIFEST_FIELDS` present;
`missing_manifest_fields` is empty for every run in every verdict).
- Sampler CSVs carry the FULL Vince-spec header (W2 sect.3, verbatim
order, all 33 columns — including the cumulative
`kfd_svm_range_restore_work` listed BEFORE the per-second primary), so
header-name loading is exercised on the real shape.
- Engine logs use leading-epoch timestamps (accepted by both the W9
tracker parser and the W11 parser; the W3 local-time form is
timezone-fragile) and the NORMAL/WATCH/SHED_1/SHED_2 spellings.
- Phases: load 0-120 s, steady 120-300 s (STEADY' 150-300), waydown
300-700. 500k waydown: usage 0.50 -> WATCH 0.87 @400 -> SHED_1 0.93
@410 -> SHED_2 0.96 @420 -> genuine exits SHED_2->SHED_1 @452
(3 samples 0.84/0.83/0.82 < 0.85) and SHED_1->WATCH @472
(0.80/0.79/0.78 < 0.82), trim `event=context_trim` @500, post-trim
primary ~2.0 in the 530-590 window, run alive to 700.
- Config: each case dir carries a copy of mc9 `sweep.env` (found by
both __main__ and W11's load_config; checker-relevant values match the
spec sect.8 defaults). Verdicts carry UNRATIFIED_PARAMETERS +
THRASH_BINDING_UNRATIFIED, as designed, until MC8 ratifies.

## Final verdicts (live runs, 2026-12-19, purpleraider)

Pipeline per case: `rung_tracker.py` per run (--out-dir outside the
case dir) -> `python3 checker/__main__.py <case>` (report.py renders)
-> verdict.json + verdict.md checked against expected_verdicts.json.
`./run_e2e.sh` from a clean tree: **E2E VERIFY PASS**.

| Case | flat | rise | shed (e) | return (f) | Overall |
|---|---|---|---|---|---|
| case_pass | PASS | PASS | PASS/OK | PASS/OK | **PASS** |
| mutant A: 500k SHED_2 exit by termination | PASS | PASS | FAIL/EXIT_BY_TERMINATION | FAIL/NO_TRIM_LOGGED | **FAIL** |
| mutant B: primary `unavailable` throughout | INCONCLUSIVE | INCONCLUSIVE | PASS | INCONCLUSIVE/BASELINE_UNDEFINED | **INCONCLUSIVE** |

Deciding numbers, case_pass: B=2.2; L32=2.2, L128=2.4, L262=30.2,
L_pred(262)=2.667, rise threshold 10.0, sustained 151 samples;
L500=34.2 reported-not-judged; shed entries SHED_1@+410 / SHED_2@+420
(via usage), exits @+452 / @+472 counted; return window [530,590],
median 2.1 <= B_hi 7.2, frac 1.0, coverage 1.0. Tracker stage,
case_pass 500k: 3 entries ENTRY_CORROBORATED, 2 exits EXIT_COUNTED,
0 unlogged crossings. Mutant A tracker: SHED_2->WATCH classified
EXIT_BY_TERMINATION. Mutant B: shed (e) PASSes on usage evidence
alone while flat/rise/return go INCONCLUSIVE — the unavailable
discipline (never PASS by substitution) holds end to end.

## Seams found

- **S1 — W11 interface mismatch (pre-bridged by W10, verified).**
W11's `evaluate(context)` / verdict-dict shape vs the documented
(runs, config, timeline) interface: W10's `shed_results()` adapter
bridges it. Assembled run shows no CRITERION_ERROR; both shed
criteria evaluate from real evidence. No W13 change needed.
- **S2 — timeline.json placement flips the assembled verdict
(GLUE FIX MADE).** rung_tracker's default output is IN the run dir.
W11's `load_run()` prefers `<run_dir>/timeline.json` over raw
CSV/log, and W10's adapter called `evaluate()` without a run, so a
tracker-processed sweep was judged from W9's timeline instead of the
primary evidence. W9's timeline.json carries no log lines, no
restore primary in `sampler_rows`, and `manifest` as a path string,
so on identical evidence (case_pass copy, tracker run in-place on
500k): shed_entry_exit FAIL (both genuine exits rejected, reason
E3_NO_CONTINUATION only — run-alive unprovable without log lines;
verdict reason EXIT_MISSING_SHED_2) and post_trim_return
INCONCLUSIVE/NO_LOG_SOURCE (trim pattern lost with the manifest
dict) — overall FAIL instead of PASS.
- **S3 — tracker output inside a sweep dir would be loaded as a run.**
`series.load_sweep` treats every subdir of the sweep dir as a run
dir; a `timelines/` folder inside a case dir would appear as a
spurious MISSING_MANIFEST run. run_e2e.sh keeps tracker output
outside the case dirs. No code change (invocation hygiene).
- **S4 — W12 report conformance (the open item in W12's notes):
CONFIRMED.** __main__'s payload keys (`criteria`, `parameters`,
`run_manifests`, `timelines`) are all accepted by
report.build_verdict; render_md renders all four criteria incl.
W11's nested-dict numbers; `reporter` field reads `report.py (W12)`
(not the fallback) in all three cases; verdict.md headline overall
agrees with verdict.json overall in all three cases. Standalone
`report.py <__main__ verdict.json>` also works and agrees (overall
PASS, schema mc9.verdict/1). Observation, not a failure: the
assembled verdict.json keeps W10's doc shape; report.py's own
mc9.verdict/1 document is used only for overall/what_would_change/md
when invoked through __main__.
- **S5 — config loading asymmetry (observed, no divergence).**
series.Config loads only DEFAULTS keys from sweep.env; W11's
load_config loads every key. On the real mc9 sweep.env both paths
produced consistent verdicts (all checker-relevant values equal the
spec defaults / Vince fractions in both loaders).

## Glue fix made (adapter only; no criterion logic touched)

- File: `checker/__main__.py`, `shed_results()`, lines 77-89
(comment + ctx construction, replacing the single evaluate() call
at former line ~76). Why: S2. The adapter now builds the context
with a RAW-loaded run — `ctx["run"] = mod._load_raw(way.dir, cfg11)`
when W11 exposes it (evaluate() already accepts a `run` key) — so
the assembled pipeline always judges the primary evidence (sampler
CSV + engine log), exactly as W11's own CRITERIA-path loader
(_run_from_w10) does. Falls back to the previous evaluate() call if
_load_raw is unavailable or raises. Retest: the S2 seam copy now
verdicts PASS (all four criteria), identical to the clean case; all
three E2E cases unchanged. py_compile clean.

## Defects recorded (NOT fixed — module logic, for the coordinator)

- **D1 (W9/W11, verbatim evidence):** W11 `load_run()` prefers
timeline.json, but W9's timeline.json cannot support W11's own
criteria: it has no `log_lines` (so `run_alive()` E3 can never be
proven), its `sampler_rows` carry no
`kfd_svm_range_restore_work_per_s` (so (f) coverage is unjudgeable),
and its `manifest` value is a path string, not a dict (so
`trim_log_pattern` / phase fields are lost). Measured on
case_pass evidence with timeline.json in the 500k run dir, pre-fix:
`shed_entry_exit FAIL reason= EXIT_MISSING_SHED_2`,
rejected_exits `[{'rung': 'SHED_2', 'ts': 1700000452.0, 'to':
'SHED_1', 'reasons': ['E3_NO_CONTINUATION']}, {'rung': 'SHED_1',
'ts': 1700000472.0, 'to': 'WATCH', 'reasons':
['E3_NO_CONTINUATION']}]`, `post_trim_return INCONCLUSIVE reason=
NO_LOG_SOURCE`. This contradicts W11's note that a timeline-only
run "can judge (e)" — it cannot judge exits. The assembled pipeline
is protected by the S2 adapter fix, but W11 standalone use on a
tracker-processed run dir still silently degrades. Owner call:
either W9 emits log lines + manifest dict + primary in
timeline.json, or W11's load_run stops preferring it.
- No other module-logic defects found: W9 tracker, W10 flat/rise,
W11 shed/return, and W12 report each produced exactly their
specified verdicts on all three cases.

## Early device note

First two device.invoke calls to purpleraider timed out at 125 s
(machine busy/unresponsive, last_seen stale ~25 min); it recovered
on its own and all subsequent commands ran in <1 s. No work was lost.
