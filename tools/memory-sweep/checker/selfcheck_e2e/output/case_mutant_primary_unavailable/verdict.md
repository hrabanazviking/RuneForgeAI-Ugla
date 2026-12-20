# Overall verdict: INCONCLUSIVE (UNRATIFIED_PARAMETERS)

Sweep: case_mutant_primary_unavailable

Aggregation rule: overall PASS only if every judged criterion PASSes; any FAIL -> overall FAIL; INCONCLUSIVE/NOT_EVALUATED with no FAIL -> overall INCONCLUSIVE (never PASS).

## Criterion verdicts

| Criterion | Verdict | Deciding numbers |
|---|---|---|
| flat_low_end | INCONCLUSIVE | baseline={'reason': 'PRIMARY_UNAVAILABLE'}; per_run={'32k': {}, '128k': {}} |
| nonlinear_rise_262k | INCONCLUSIVE | flat_verdict=INCONCLUSIVE |
| shed_entry_exit | INCONCLUSIVE | source=raw csv/log; note=MC9-R F5/R2 ruling |
| post_trim_return | INCONCLUSIVE | ABSENT |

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

### flat_low_end -- INCONCLUSIVE

Deciding numbers: baseline={'reason': 'PRIMARY_UNAVAILABLE'}; per_run={'32k': {}, '128k': {}}.
Note: 32k:PRIMARY_UNAVAILABLE
Note: 128k:PRIMARY_UNAVAILABLE

### nonlinear_rise_262k -- INCONCLUSIVE

Deciding numbers: flat_verdict=INCONCLUSIVE.
Note: PRIMARY_UNAVAILABLE
Note: run:32k

### shed_entry_exit -- INCONCLUSIVE

Deciding numbers: source=raw csv/log; note=MC9-R F5/R2 ruling.
Note: PRIMARY_UNAVAILABLE
Reason: PRIMARY_UNAVAILABLE

### post_trim_return -- INCONCLUSIVE

Deciding numbers: ABSENT (none supplied in the criterion result; none recomputed here).
Note: BASELINE_UNDEFINED
Reason: BASELINE_UNDEFINED

Sweep flags: PRIMARY_UNAVAILABLE:128k, PRIMARY_UNAVAILABLE:262k, PRIMARY_UNAVAILABLE:32k, PRIMARY_UNAVAILABLE:500k, THRASH_BINDING_UNRATIFIED, UNRATIFIED_PARAMETERS.

## What would change this verdict

- Criterion flat_low_end is INCONCLUSIVE (32k:PRIMARY_UNAVAILABLE; 128k:PRIMARY_UNAVAILABLE) -- the overall verdict cannot become PASS until this criterion is judged PASS on supplied evidence.
- Criterion nonlinear_rise_262k is INCONCLUSIVE (PRIMARY_UNAVAILABLE; run:32k) -- the overall verdict cannot become PASS until this criterion is judged PASS on supplied evidence.
- Criterion shed_entry_exit is INCONCLUSIVE (PRIMARY_UNAVAILABLE) -- the overall verdict cannot become PASS until this criterion is judged PASS on supplied evidence.
- Criterion post_trim_return is INCONCLUSIVE (BASELINE_UNDEFINED) -- the overall verdict cannot become PASS until this criterion is judged PASS on supplied evidence.
- Criterion post_trim_return: deciding numbers are ABSENT in the supplied result; supplying them (with run id, file and segment sources) could change this verdict.
- One or more counters/inputs were reported 'unavailable' in the supplied results; if those counters become available and the affected criteria are re-judged, this verdict could change.
- Unratified-parameter / unratified-binding flags are present (see flags); MC8 ratification (W5 spec sect.9) could change how the criteria are judged.
- Trim / log-source material is referenced as missing or pending: the trim log pattern and related log sources are MC6-owned (W5 spec sect.9); until they are supplied/ratified, criteria depending on them cannot rise above INCONCLUSIVE.
