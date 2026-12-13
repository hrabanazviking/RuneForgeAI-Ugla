#!/bin/bash
# F16-127: memory regression battery runner.
#
# Drives tools/memory_churn.py (admission legs from F16-117 +
# battery-scale churn legs from F16-125: 10 fresh-process load/unload
# cycles over the five supported E4B rungs + a 12-request mixed
# greedy serve churn) and applies tools/memory_regression.py's gates:
# footprint return within the F16-125 +/-2% gate with no per-cycle
# upward drift, over-budget admission refused loudly by name,
# in-budget admitted, churn deterministic with zero errors.
#
# Env: GUFO_BIN, MEM_OUT, MEM_CYCLES, MEM_REQUESTS, MEM_PORT.
# One heavy GPU job at a time under the campaign flock.
# Exit: checker verdict (0 pass, 1 fail, 77 skip).
set -u
export PATH=$HOME/.nix-profile/bin:/nix/var/nix/profiles/default/bin:$PATH
GUFO_BIN=${GUFO_BIN:?set GUFO_BIN to the gufo binary under test}
LAD=${GUFO_GEMMA4_LADDER:-/mnt/vault/finetune-master/gguf-ladder}
OUT=${MEM_OUT:-$HOME/src/gufo-f16-bench/membatt127}
HERE=$(cd "$(dirname "$0")" && pwd)
for r in F16 Q8_0 Q6_K Q5_K_M Q4_K_M; do
  [ -f "$LAD/gemma4-e4b-heretic-housetuned.$r.gguf" ] || { echo "SKIP: fixture $r missing"; exit 77; }
done
mkdir -p "$OUT"
# Nested-flock guard (F16-082 lesson): an outer runner may already
# hold the campaign flock and exports GUFO_GPU_FLOCK_HELD=1; a fresh
# open+flock on a new fd would deadlock against it.
if [ "${GUFO_GPU_FLOCK_HELD:-0}" != "1" ]; then
  exec 9>$HOME/src/.gufo-sr-gpu.lock; flock 9
  export GUFO_GPU_FLOCK_HELD=1
fi
echo "FLOCK_ACQUIRED $(date -Is)" > "$OUT/reg_state.txt"
ps -p "$(systemctl show gufo-resident.service -p MainPID --value 2>/dev/null)" -o pid,etime,cmd >> "$OUT/reg_state.txt" 2>&1 || true
grep MemAvailable /proc/meminfo >> "$OUT/reg_state.txt"
sha256sum "$GUFO_BIN" >> "$OUT/reg_state.txt"
GUFO_BIN="$GUFO_BIN" MEM_OUT="$OUT" python3 "$HERE/memory_churn.py" > "$OUT/churn.log" 2>&1
DRV=$?
if [ $DRV -ne 0 ] || [ ! -f "$OUT/results.json" ]; then
  echo "FAIL: churn driver exit=$DRV"; echo "MEMORY_REGRESSION_RUN_DONE rc=1"; exit 1
fi
python3 "$HERE/memory_regression.py" check --results "$OUT/results.json" | tee "$OUT/verdict.txt"
RC=${PIPESTATUS[0]}
grep MemAvailable /proc/meminfo >> "$OUT/reg_state.txt"
ps -p "$(systemctl show gufo-resident.service -p MainPID --value 2>/dev/null)" -o pid,etime,cmd >> "$OUT/reg_state.txt" 2>&1 || true
echo "MEMORY_REGRESSION_RUN_DONE rc=$RC"
exit $RC
