# Overall verdict: INCONCLUSIVE

Label: tool validation only, not ladder evidence -- synthetic fixture (W12 self-check)

Sweep: selfcheck-inconclusive

Aggregation rule: overall PASS only if every judged criterion PASSes; any FAIL -> overall FAIL; INCONCLUSIVE/NOT_EVALUATED with no FAIL -> overall INCONCLUSIVE (never PASS).

## Criterion verdicts

| Criterion | Verdict | Deciding numbers |
|---|---|---|
| flat_low_end | PASS | baseline_B=2.1 (source: run_id=syn-32k, file=syn-32k.csv, segment=STEADY') |
| nonlinear_rise_262k | INCONCLUSIVE | ABSENT |
| post_trim_return | NOT_EVALUATED | ABSENT |

## Config snapshot

- CAP_C_bytes: 137438953472
- T_bytes: 120000000000
- S_bytes: 131000000000

## Evidence

### flat_low_end -- PASS

Deciding numbers: baseline_B=2.1 (source: run_id=syn-32k, file=syn-32k.csv, segment=STEADY').
Note: synthetic

### nonlinear_rise_262k -- INCONCLUSIVE

Deciding numbers: ABSENT (none supplied in the criterion result; none recomputed here).
Note: synthetic: primary counter unavailable for the run; trim log pattern pending MC6 ratification
Reason: PRIMARY_UNAVAILABLE

### post_trim_return -- NOT_EVALUATED

Deciding numbers: ABSENT (none supplied in the criterion result; none recomputed here).
Note: synthetic: not evaluated

Sweep flags: yarn_serve=unverified, UNRATIFIED_PARAMETERS.

## What would change this verdict

- Criterion nonlinear_rise_262k is INCONCLUSIVE (PRIMARY_UNAVAILABLE) -- the overall verdict cannot become PASS until this criterion is judged PASS on supplied evidence.
- Criterion nonlinear_rise_262k: deciding numbers are ABSENT in the supplied result; supplying them (with run id, file and segment sources) could change this verdict.
- Criterion post_trim_return is NOT_EVALUATED (synthetic: not evaluated) -- the overall verdict cannot become PASS until this criterion is judged PASS on supplied evidence.
- Criterion post_trim_return: deciding numbers are ABSENT in the supplied result; supplying them (with run id, file and segment sources) could change this verdict.
- One or more counters/inputs were reported 'unavailable' in the supplied results; if those counters become available and the affected criteria are re-judged, this verdict could change.
- Unratified-parameter / unratified-binding flags are present (see flags); MC8 ratification (W5 spec sect.9) could change how the criteria are judged.
- Trim / log-source material is referenced as missing or pending: the trim log pattern and related log sources are MC6-owned (W5 spec sect.9); until they are supplied/ratified, criteria depending on them cannot rise above INCONCLUSIVE.
- yarn_serve=unverified: this flag from the supplied run material (e.g. the 500k run) is carried verbatim; verifying yarn_serve could change the affected criterion verdict(s).
