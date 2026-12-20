# Overall verdict: PASS

Label: tool validation only, not ladder evidence -- synthetic fixture (W12 self-check)

Sweep: selfcheck-all-pass

Aggregation rule: overall PASS only if every judged criterion PASSes; any FAIL -> overall FAIL; INCONCLUSIVE/NOT_EVALUATED with no FAIL -> overall INCONCLUSIVE (never PASS).

## Criterion verdicts

| Criterion | Verdict | Deciding numbers |
|---|---|---|
| flat_low_end | PASS | baseline_B=2.1 work/s (source: run_id=syn-32k, file=syn-32k.csv, segment=STEADY') |
| nonlinear_rise_262k | PASS | L262=42.0 (source: run_id=syn-262k, file=syn-262k.csv, segment=STEADY') |
| shed_entry_exit | PASS | counted_shed2_exits=1 (source: run_id=syn-500k, file=syn-500k.log, segment=WAYDOWN) |
| post_trim_return | PASS | post_trim_median=2.4 (source: run_id=syn-500k, file=syn-500k.csv, segment=W_post) |

## Config snapshot

- CAP_C_bytes: 137438953472
- T_bytes: 120000000000
- S_bytes: 131000000000
- THRASH_PER_S: 50
- COVERAGE_MIN: 0.95
- note: synthetic values, supplied not recomputed

## Evidence

### flat_low_end -- PASS

Deciding numbers: baseline_B=2.1 work/s (source: run_id=syn-32k, file=syn-32k.csv, segment=STEADY').
Note: synthetic

### nonlinear_rise_262k -- PASS

Deciding numbers: L262=42.0 (source: run_id=syn-262k, file=syn-262k.csv, segment=STEADY').
Note: synthetic

### shed_entry_exit -- PASS

Deciding numbers: counted_shed2_exits=1 (source: run_id=syn-500k, file=syn-500k.log, segment=WAYDOWN).
Note: synthetic

### post_trim_return -- PASS

Deciding numbers: post_trim_median=2.4 (source: run_id=syn-500k, file=syn-500k.csv, segment=W_post).
Note: synthetic

## What would change this verdict

- Trim / log-source material is referenced as missing or pending: the trim log pattern and related log sources are MC6-owned (W5 spec sect.9); until they are supplied/ratified, criteria depending on them cannot rise above INCONCLUSIVE.
