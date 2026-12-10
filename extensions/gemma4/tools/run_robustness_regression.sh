#!/bin/bash
# F16-160: robustness regression battery runner (nightly-class).
#
# Drives tools/robustness_drill.py -- battery-scale Phase 9 legs:
# corrupt-artifact injection (F16-149 + the 149-D1 type case),
# runtime insults (F16-150), graph fallback boundary (F16-151),
# speculation faults (F16-152), kill -9 restart drills (F16-155)
# -- and applies tools/robustness_regression.py's gates: every
# injection rejected loudly with zero served, health proof byte-
# identical after every insult group, graph/spec degradation
# invisible in outputs, every restart drill clean. Flood-excess
# connection drops are recorded as the named F16-158-D1 defect,
# never silently and never as a gate failure.
#
# Env: GUFO_BIN, ROBUST_OUT, ROBUST_PORT, GUFO_GEMMA4_MODEL,
# GUFO_GEMMA4_MTP_MODEL. One heavy GPU job at a time under the
# campaign flock. Exit: checker verdict (0 pass, 1 fail, 77 skip).
set -u
export PATH=$HOME/.nix-profile/bin:/nix/var/nix/profiles/default/bin:$PATH
GUFO_BIN=${GUFO_BIN:?set GUFO_BIN to the gufo binary under test}
MODEL=${GUFO_GEMMA4_MODEL:-}
MTP=${GUFO_GEMMA4_MTP_MODEL:-}
[ -f "$MODEL" ] || { echo "SKIP: GUFO_GEMMA4_MODEL missing"; exit 77; }
[ -f "$MTP" ] || { echo "SKIP: GUFO_GEMMA4_MTP_MODEL missing"; exit 77; }
OUT=${ROBUST_OUT:-$HOME/src/gufo-f16-bench/batt160}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
# Nested-flock guard (F16-082 lesson): an outer runner may already
# hold the campaign flock and exports GUFO_GPU_FLOCK_HELD=1; a fresh
# open+flock on a new fd would deadlock against it.
if [ "${GUFO_GPU_FLOCK_HELD:-0}" != "1" ]; then
  exec 9>$HOME/src/.gufo-sr-gpu.lock; flock 9
  export GUFO_GPU_FLOCK_HELD=1
fi
echo "FLOCK_ACQUIRED $(date -Is)" > "$OUT/reg_state.txt"
ps -p 3453405 -o pid,etime,cmd >> "$OUT/reg_state.txt" 2>&1 || true
grep MemAvailable /proc/meminfo >> "$OUT/reg_state.txt"
sha256sum "$GUFO_BIN" "$MODEL" >> "$OUT/reg_state.txt"
GUFO_BIN="$GUFO_BIN" ROBUST_OUT="$OUT" GUFO_GEMMA4_MODEL="$MODEL" GUFO_GEMMA4_MTP_MODEL="$MTP" python3 "$HERE/robustness_drill.py" > "$OUT/drill_stdout.log" 2>&1
DRV=$?
if [ $DRV -eq 77 ]; then echo "ROBUSTNESS_REGRESSION_RUN_DONE rc=77"; exit 77; fi
if [ $DRV -ne 0 ] || [ ! -f "$OUT/results.json" ]; then
  echo "FAIL: drill driver exit=$DRV"; echo "ROBUSTNESS_REGRESSION_RUN_DONE rc=1"; exit 1
fi
python3 "$HERE/robustness_regression.py" check --results "$OUT/results.json" | tee "$OUT/verdict.txt"
RC=${PIPESTATUS[0]}
grep MemAvailable /proc/meminfo >> "$OUT/reg_state.txt"
ps -p 3453405 -o pid,etime,cmd >> "$OUT/reg_state.txt" 2>&1 || true
echo "ROBUSTNESS_REGRESSION_RUN_DONE rc=$RC"
exit $RC
