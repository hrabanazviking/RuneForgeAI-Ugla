# Overall verdict: FAIL

Label: tool validation only, not ladder evidence -- synthetic fixture (W12 self-check)

Sweep: selfcheck-one-fail

Aggregation rule: overall PASS only if every judged criterion PASSes; any FAIL -> overall FAIL; INCONCLUSIVE/NOT_EVALUATED with no FAIL -> overall INCONCLUSIVE (never PASS).

## Criterion verdicts

| Criterion | Verdict | Deciding numbers |
|---|---|---|
| flat_low_end | PASS | baseline_B=2.1 (source: run_id=syn-32k, file=syn-32k.csv, segment=STEADY') |
| shed_entry_exit | FAIL | counted_shed2_exits=0 (source: run_id=syn-500k, file=syn-500k.log, segment=WAYDOWN) |

## Config snapshot

- CAP_C_bytes: 137438953472
- T_bytes: 120000000000
- S_bytes: 131000000000

## Evidence

### flat_low_end -- PASS

Deciding numbers: baseline_B=2.1 (source: run_id=syn-32k, file=syn-32k.csv, segment=STEADY').
Note: synthetic

### shed_entry_exit -- FAIL

Deciding numbers: counted_shed2_exits=0 (source: run_id=syn-500k, file=syn-500k.log, segment=WAYDOWN).
Note: synthetic: no counted exit supplied
Reason: EXIT_MISSING

## What would change this verdict

- Criterion shed_entry_exit is FAIL (EXIT_MISSING) -- the overall verdict cannot become PASS until this criterion is judged PASS on supplied evidence.
