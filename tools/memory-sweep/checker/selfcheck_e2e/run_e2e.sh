#!/bin/sh
# W13 checker E2E reproduction: rung_tracker -> checker __main__ (-> report.py) -> verify.
# SYNTHETIC tool validation only -- not ladder evidence, not an engine run.
set -e
cd "$(dirname "$0")"
MC9_CHECKER="$(cd .. && pwd)"
python3 gen_e2e.py
for c in case_pass case_mutant_exit_by_termination case_mutant_primary_unavailable; do
  for r in 32k 128k 262k 500k; do
    python3 "$MC9_CHECKER/rung_tracker.py" "$c/$r" --out-dir "timelines/$c/$r" >/dev/null
  done
  python3 "$MC9_CHECKER/__main__.py" "$c" --out-dir "output/$c" >/dev/null
  echo "$c: checker done -> output/$c/verdict.json + verdict.md"
done
python3 verify_e2e.py
