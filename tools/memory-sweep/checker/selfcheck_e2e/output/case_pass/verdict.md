# Overall verdict: PASS (UNRATIFIED_PARAMETERS)

Sweep: case_pass

Aggregation rule: overall PASS only if every judged criterion PASSes; any FAIL -> overall FAIL; INCONCLUSIVE/NOT_EVALUATED with no FAIL -> overall INCONCLUSIVE (never PASS).

## Criterion verdicts

| Criterion | Verdict | Deciding numbers |
|---|---|---|
| flat_low_end | PASS | baseline={'B': 2.2, 'B_raw': 2.2, 'n_defined': 151, 'coverage': 1.0, 'flat32': {'segment': (1700000150.0, 1700000300.0), 'coverage': 1.0, 'max_hole_s': 0, 'n_defined': 151, 'xcheck_P': 2.2, 'xcheck_X': 2.92, 'median': 2.2, 'p95': 2.2, 'slope_per_s': 0.0, 'level_cap': 7.2, 'drift_cap': 5.0, 'level_ok': True, 'slope_ok': True, 'hidden_storm': False, 'storm_run_samples': 0}, 'flat32_notes': []}; per_run={'32k': {'segment': (1700000150.0, 1700000300.0), 'coverage': 1.0, 'max_hole_s': 0, 'n_defined': 151, 'xcheck_P': 2.2, 'xcheck_X': 2.92, 'median': 2.2, 'p95': 2.2, 'slope_per_s': 0.0, 'level_cap': 7.2, 'drift_cap': 5.0, 'level_ok': True, 'slope_ok': True, 'hidden_storm': False, 'storm_run_samples': 0}, '128k': {'segment': (1700000150.0, 1700000300.0), 'coverage': 1.0, 'max_hole_s': 0, 'n_defined': 151, 'xcheck_P': 2.4, 'xcheck_X': 3.1399999999999997, 'median': 2.4, 'p95': 2.4, 'slope_per_s': 0.0, 'level_cap': 7.2, 'drift_cap': 5.0, 'level_ok': True, 'slope_ok': True, 'hidden_storm': False, 'storm_run_samples': 0}}; B=2.2 |
| nonlinear_rise_262k | PASS | flat_verdict=PASS; L32=2.2; L128=2.4; L262=30.2; L_pred_262=2.666666666666666; rise_threshold=10.0; exceed_ok=True; sustained_samples_at_threshold=151; sustain_ok=True; x_tokens={'32k': 32768.0, '128k': 131072.0, '262k': 262144.0, '500k': 500000.0}; L500_reported_not_judged=34.2; L_pred_500_reported_not_judged=3.150585937499999 |
| shed_entry_exit | PASS | T_bytes=120946279055.36; entries=[{'rung': 'SHED_1', 'ts': 1700000410.0, 'via': 'usage'}, {'rung': 'SHED_2', 'ts': 1700000420.0, 'via': 'usage'}]; rejected_entries=[]; exits=[{'rung': 'SHED_2', 'ts': 1700000452.0, 'to': 'SHED_1', 'paired_entry_ts': 1700000420.0}, {'rung': 'SHED_1', 'ts': 1700000472.0, 'to': 'WATCH', 'paired_entry_ts': 1700000410.0}]; rejected_exits=[]; final_descent={'rung_after_last_exit': 'WATCH', 'ts': 1700000472.0} |
| post_trim_return | PASS | t_trim=1700000500.0; window=[1700000530.0, 1700000590.0]; B=2.2; coverage=1.0; max_gap_s=0.0; median=2.1; B_hi=7.2; B_lo=0.0; frac_le_B_hi=1.0; n=60; shed_verdict=PASS:OK |

## Config snapshot

- BASELINE_WARMUP_S: 30.0
- BASE_TOL_ABS: 5.0
- BASE_TOL_MULT: 1.5
- COVERAGE_MIN: 0.95
- EXIT_CONFIRM_SAMPLES: 3.0
- FLAT_DRIFT_FRAC: 0.5
- FLAT_LEVEL_ABS: 5.0
- FLAT_LEVEL_MULT: 1.5
- FLAT_SLOPE_PER_S: 0.05
- GAP_MAX_S: 3.0
- JOIN_TOL_S: 2.0
- MIN_DWELL_S: 10.0
- MIN_STEADY_S: 60.0
- PARAMS_RATIFIED: 0
- POST_EXIT_CONTINUATION_S: 30.0
- POST_TRIM_WINDOW_S: 60.0
- RETURN_SUSTAIN_FRAC: 0.95
- RISE_ABS: 10.0
- RISE_FACTOR: 2.0
- RISE_FLOOR_ABS: 5.0
- RISE_SUSTAIN_S: 30.0
- SMOOTH_MIN_VALID: 4.0
- SMOOTH_W_S: 5.0
- THRASH_PER_S: 50.0
- THRASH_SUSTAIN_S: 5.0
- TRIM_SETTLE_S: 30.0
- XCHECK_FACTOR: 3.0
- XCHECK_FLOOR: 5.0

## Evidence

### flat_low_end -- PASS

Deciding numbers: baseline={'B': 2.2, 'B_raw': 2.2, 'n_defined': 151, 'coverage': 1.0, 'flat32': {'segment': (1700000150.0, 1700000300.0), 'coverage': 1.0, 'max_hole_s': 0, 'n_defined': 151, 'xcheck_P': 2.2, 'xcheck_X': 2.92, 'median': 2.2, 'p95': 2.2, 'slope_per_s': 0.0, 'level_cap': 7.2, 'drift_cap': 5.0, 'level_ok': True, 'slope_ok': True, 'hidden_storm': False, 'storm_run_samples': 0}, 'flat32_notes': []}; per_run={'32k': {'segment': (1700000150.0, 1700000300.0), 'coverage': 1.0, 'max_hole_s': 0, 'n_defined': 151, 'xcheck_P': 2.2, 'xcheck_X': 2.92, 'median': 2.2, 'p95': 2.2, 'slope_per_s': 0.0, 'level_cap': 7.2, 'drift_cap': 5.0, 'level_ok': True, 'slope_ok': True, 'hidden_storm': False, 'storm_run_samples': 0}, '128k': {'segment': (1700000150.0, 1700000300.0), 'coverage': 1.0, 'max_hole_s': 0, 'n_defined': 151, 'xcheck_P': 2.4, 'xcheck_X': 3.1399999999999997, 'median': 2.4, 'p95': 2.4, 'slope_per_s': 0.0, 'level_cap': 7.2, 'drift_cap': 5.0, 'level_ok': True, 'slope_ok': True, 'hidden_storm': False, 'storm_run_samples': 0}}; B=2.2.

### nonlinear_rise_262k -- PASS

Deciding numbers: flat_verdict=PASS; L32=2.2; L128=2.4; L262=30.2; L_pred_262=2.666666666666666; rise_threshold=10.0; exceed_ok=True; sustained_samples_at_threshold=151; sustain_ok=True; x_tokens={'32k': 32768.0, '128k': 131072.0, '262k': 262144.0, '500k': 500000.0}; L500_reported_not_judged=34.2; L_pred_500_reported_not_judged=3.150585937499999.

### shed_entry_exit -- PASS

Deciding numbers: T_bytes=120946279055.36; entries=[{'rung': 'SHED_1', 'ts': 1700000410.0, 'via': 'usage'}, {'rung': 'SHED_2', 'ts': 1700000420.0, 'via': 'usage'}]; rejected_entries=[]; exits=[{'rung': 'SHED_2', 'ts': 1700000452.0, 'to': 'SHED_1', 'paired_entry_ts': 1700000420.0}, {'rung': 'SHED_1', 'ts': 1700000472.0, 'to': 'WATCH', 'paired_entry_ts': 1700000410.0}]; rejected_exits=[]; final_descent={'rung_after_last_exit': 'WATCH', 'ts': 1700000472.0}.
Note: OK
Reason: OK

### post_trim_return -- PASS

Deciding numbers: t_trim=1700000500.0; window=[1700000530.0, 1700000590.0]; B=2.2; coverage=1.0; max_gap_s=0.0; median=2.1; B_hi=7.2; B_lo=0.0; frac_le_B_hi=1.0; n=60; shed_verdict=PASS:OK.
Note: OK
Reason: OK

Sweep flags: THRASH_BINDING_UNRATIFIED, UNRATIFIED_PARAMETERS.

## What would change this verdict

- Unratified-parameter / unratified-binding flags are present (see flags); MC8 ratification (W5 spec sect.9) could change how the criteria are judged.
- Trim / log-source material is referenced as missing or pending: the trim log pattern and related log sources are MC6-owned (W5 spec sect.9); until they are supplied/ratified, criteria depending on them cannot rise above INCONCLUSIVE.
