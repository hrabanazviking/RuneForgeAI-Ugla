# W10 — Checker part 1: package skeleton + flat/rise criteria (MC9)

Worker W10, 2026-12-19 ~00:10 EST. Staging only: code + synthetic-fixture
self-check. No engine runs, no builds, no GPU work. All files verified
from disk on purpleraider after writing; self-check run live (below).

## Files (all in `memory-campaign/mc9/checker/`)

- `series.py` — shared series layer (spec (a) / sect.3).
- `crit_flat_rise.py` — criteria (b) baseline, (c) flat, (d) rise.
- `__main__.py` — CLI skeleton: `checker <sweep-run-dir> [--config sweep.env]
  [--out-dir DIR]`; loads all run dirs, runs registered criteria, writes
  `verdict.json` + `verdict.md` (rendering delegated to W12's `report.py`
  when present — it is, and was used in the verification run — with a
  basic internal renderer as fallback).
- `selfcheck/` — synthetic fixtures + `gen_fixtures.py` (deterministic
  generator) + `run_selfcheck.py`. TOOL VALIDATION ONLY — synthetic
  sampler CSVs, not ladder evidence, not an engine run.
- NOT written by W10 (file ownership respected): `rung_tracker.py` (W9),
  `crit_shed_return.py` (W11), `report.py` (W12) — all three landed
  concurrently during this slice and interoperate as below.

## Module interface (the contract for W11/W12)

A criterion function takes `(runs, config, timeline)` and returns:

```
{"name": str, "verdict": "PASS"|"FAIL"|"INCONCLUSIVE",
 "numbers": {...}, "notes": [str, ...]}
```

- `runs`: `{label: series.RunData}` — label from manifest `label`/`fixture`
  (32k/128k/262k/500k). RunData carries `.manifest`, `.csv` (CsvData,
  columns BY HEADER NAME), `.primary_raw`, `.R` (smoothed series),
  `.primary_source` ('per_s'|'cumulative'|None), `.errors`.
- `config`: `series.Config` — `.f(key)` / `.i(key)`; every threshold is
  read through it. No bare literals in criterion logic.
- `timeline`: `{label: {"load": (a,b), "steady": (a,b),
  "steady_prime": (a,b), "waydown": (a,b)}}` built from manifest phase
  times + BASELINE_WARMUP_S.
- A module registers `CRITERIA = [(name, fn), ...]`.
- Aggregation (spec sect.10 + skeleton extension): FAIL if any FAIL;
  PASS iff ALL criteria PASS; otherwise INCONCLUSIVE. NOT_EVALUATED
  blocks PASS exactly as INCONCLUSIVE does.

### W11 integration — interface mismatch found and bridged (not edited)

W11's `crit_shed_return.py` landed with a different native interface:
`evaluate(context)` with context `{run_dir, cfg, baseline_B}`, verdict
dicts `{criterion, verdict, reason, details, flags}`, and
`CRITERIA = {'e': fn, 'f': fn}` taking `(run, cfg, B)` over W11's own
RunData. `__main__.py`'s `shed_results()` adapter bridges it: prefers
`evaluate()` on the waydown run (manifest `waydown_run: true`, else the
500k run), passes W11's own `load_config()` output and the baseline B
from `crit_flat_rise.compute_baseline()`, and normalizes results to the
interface above (details->numbers, reason+flags->notes, 'e'->
`shed_entry_exit`, 'f'->`post_trim_return`). Fallbacks: CRITERIA
dict/list with either signature; unrecognized/crashing module ->
INCONCLUSIVE, never PASS.
**If `crit_shed_return.py` is ABSENT, the CLI reports both shed criteria
as NOT_EVALUATED, never PASS** — verified by the self-check's bare-copy
skeleton test (W10 files copied to a temp dir without W11's module).

## Spec sections implemented (W5_METRIC_AND_CRITERIA_SPEC.md)

- **(a) sect.2/3 — restore-rate series** (`series.py`): primary column
  `kfd_svm_range_restore_work_per_s` loaded by header name (W2 contract:
  never by position; `#` marker lines skipped). Validity per sect.3.1
  (finite, >= 0; `unavailable`/empty/non-numeric/negative/NaN/Inf all
  invalid). Cumulative-column derivation with reset=>invalid interval
  (sect.3.1 rule 3). **No interpolation/fill, ever.** Smoothing per
  sect.3.2: trailing 5 s mean, defined iff >= 4 valid. Coverage per
  sect.3.3: coverage >= 0.95 AND no hole > 3 s else segment unjudgeable
  => INCONCLUSIVE (COVERAGE). Duplicate/non-increasing ts dropped and
  counted (sect.3.1 rule 1). Cross-check divergence per sect.3.4
  (CROSSCHECK_MISSING flags, CROSSCHECK_DIVERGENT => INCONCLUSIVE).
- **(b) sect.4.2 — baseline**: `B = med(STEADY')` of the 32k run ONLY,
  and only if 32k STEADY' is judgeable, n >= MIN_STEADY_S, and 32k
  passes its own flat test; else B undefined => dependent criteria
  INCONCLUSIVE (BASELINE_UNDEFINED). B_raw also reported.
- **(c) sect.4.3 — flat at 32k/128k**: three-part test — level
  (p95 <= max(B*1.5, B+5.0)), slope (OLS beta <= 0.05/s AND total drift
  <= max(B*0.5, 5.0); one-sided), no hidden storm (no 5 consecutive
  defined samples >= THRASH_PER_S). PASS iff both runs FLAT.
- **(d) sect.5.1 — non-linear rise at 262k**: linear extrapolation
  from (32k,128k) medians over manifest `context_tokens` (labels never
  used as numbers); PASS iff L262 >= 2.0 * max(L_pred, 5.0) AND
  L262 - L_pred >= 10.0 AND >= 30 consecutive defined samples at/above
  that threshold AND (c) PASSed. (c) FAIL => (d) FAIL by dependence;
  (c) INCONCLUSIVE => (d) INCONCLUSIVE. **500k reported, not judged**
  (sect.5.2): L500 + L_pred(500) in numbers as `*_reported_not_judged`.
- **sect.3.3 unavailable discipline**: a run whose primary is
  unavailable/absent for every sample => PRIMARY_UNAVAILABLE;
  dependent criteria INCONCLUSIVE, never PASS by substitution
  (cross-check / restore_count / occupancy are never substituted).
- **(e)/(f)**: W11's module, integrated via the adapter above.

## Parameter sourcing

- Primary source: **W16's `sweep.env`** (landed at `mc9/sweep.env`
  during this slice). CLI resolution: `--config` > `<sweep>/sweep.env`
  > `<sweep>/../sweep.env`. Its W5-parameter keys match the spec sect.8
  names/defaults exactly (SMOOTH_W_S=5, COVERAGE_MIN=0.95, RISE_FACTOR=2.0,
  RISE_ABS=10.0, ...). Verified live: run with `--config ../sweep.env`
  produced identical verdicts and echoed the full parameter set.
- Fallback: `series.DEFAULTS` = the spec sect.8 defaults table, used
  only for keys a config file does not supply.
- **Ratification**: the sect.8 table is a PROPOSAL pending MC8 (spec
  sect.9, R8/R3). sweep.env carries no PARAMS_RATIFIED key, so every
  output is flagged `UNRATIFIED_PARAMETERS` + `THRASH_BINDING_UNRATIFIED`
  until MC8 ratifies and the config records it. Full parameter set is
  echoed in every verdict.json / verdict.md.

## Self-check (live run, 2026-12-19, purpleraider)

`python3 gen_fixtures.py && python3 run_selfcheck.py` -> **SELFCHECK PASS**

- `case_pass` (flat 32k/128k ~2/s, 262k ~30/s): flat **PASS**, rise
  **PASS** (L32=2.2, L128=2.4, L262=30.2, L_pred(262)=2.67, threshold
  10.0, sustained 151 samples; L500=34.2 reported-not-judged). Overall
  INCONCLUSIVE — correct at skeleton stage: W11's (e)/(f) are
  INCONCLUSIVE on these fixtures (no rung-transition evidence in the
  synthetic logs; (f) window judgeable but run-alive unproven).
- `case_drift128` (128k ramps 2->12/s over STEADY'): flat **FAIL**
  (slope/drift), rise **FAIL** by dependence, overall FAIL.
- `case_unavailable` (primary `unavailable` in every row of every run):
  flat **INCONCLUSIVE**, rise **INCONCLUSIVE** (PRIMARY_UNAVAILABLE) —
  never PASS by substitution, per spec sect.3.3 / W2 sect.4.
- Absent-module skeleton test: shed criteria **NOT_EVALUATED**.

## Open items / dependencies

1. **MC8 ratification** of the sect.8 defaults + R2 (unavailable-primary
   road) + R3 (THRASH binding) — until then all verdicts carry
   UNRATIFIED_PARAMETERS. Coordinator records ratification; then set
   PARAMS_RATIFIED=1 in sweep.env.
2. **Manifest shape**: the checker accepts spec sect.1 `manifest.json`
   (or W3 `manifest*.txt` key=value). It requires the sect.1 fields and
   reports missing ones per run in verdict.json (`missing_manifest_fields`)
   rather than guessing; the harness (W6/W7) must emit them — notably
   phase times and `trim_log_pattern` — before M5 arms.
3. W11 verdict-dict key `criterion` uses "(e) shed_entry_exit" style
   names; the adapter canonicalizes them. If W11 later adopts the
   (runs, config, timeline) interface + CRITERIA list form, the adapter
   handles that too — no CLI change needed.
4. W12's `report.py` renders verdict.json/.md from the assembled
   results (used in the verification run); `__main__.render_md_basic`
   is only a fallback if report.py is absent/broken.
5. Self-check fixtures use a subset of the sampler's columns (header-
   name loading makes that legal); a full-column fixture would be a
   useful addition once MC1's sampler lands and its exact header is
   verified against W2 sect.3.
