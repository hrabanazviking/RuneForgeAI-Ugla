#!/bin/bash
# F16-064: decode regression battery runner.
#
# Runs the pinned fixture (gufo bench -p 128 -n 256, E4B F16 rung) at
# the F16-004 protocol depths 0/512/2048/8192/24576 plain, repeats the
# d0 leg as the F16-010 contention control, profiles d0 + d2048 under
# nix rocprofv3 for the F16-063 dashboard, then applies
# tools/decode_regression.py against the locked baseline
# (tools/decode_regression_baseline.json).
#
# Env: GUFO_BIN (gufo binary under test), GUFO_GEMMA4_MODEL,
# REG_OUT (evidence dir), BASELINE (override baseline json),
# MEASURE=1 (write measured.json instead of checking).
# GUFO_ROCPROF_FLAKE overrides the flake providing rocprofv3 (default: this repo root).
# One heavy GPU job at a time under the campaign flock.
# Exit: checker verdict (0 pass, 1 fail, 2 contention-suspect, 77 skip).
set -u
export PATH=$HOME/.nix-profile/bin:/nix/var/nix/profiles/default/bin:$PATH
GUFO_BIN=${GUFO_BIN:?set GUFO_BIN to the gufo binary under test}
MODEL=${GUFO_GEMMA4_MODEL:-/mnt/vault/finetune-master/gguf-ladder/gemma4-e4b-heretic-housetuned.F16.gguf}
OUT=${REG_OUT:-$HOME/src/gufo-f16-bench/battery64}
HERE=$(cd "$(dirname "$0")" && pwd)
BASELINE=${BASELINE:-$HERE/decode_regression_baseline.json}
mkdir -p "$OUT"
cd "$OUT" || exit 77
# Nested-flock guard (F16-064 deadlock fix): an outer battery runner
# may already hold the campaign flock for the whole run and exports
# GUFO_GPU_FLOCK_HELD=1; a fresh open+flock then conflicts with the
# outer open and deadlocks. Standalone runs still take the flock.
if [ "${GUFO_GPU_FLOCK_HELD:-0}" != "1" ]; then
  exec 9>$HOME/src/.gufo-sr-gpu.lock; flock 9
fi
echo "FLOCK_ACQUIRED $(date -Is)" > reg_state.txt
ps -p 3453405 -o pid,etime,cmd >> reg_state.txt 2>&1 || true
ps aux --sort=-%cpu | head -5 >> reg_state.txt 2>&1 || true
grep MemAvailable /proc/meminfo >> reg_state.txt
sha256sum "$GUFO_BIN" "$MODEL" >> reg_state.txt
for d in 0 512 2048 8192 24576; do
  "$GUFO_BIN" bench -m "$MODEL" -p 128 -n 256 -d $d -r 1 > "bench_d${d}.log" 2>&1
  echo "bench_d${d} exit=$?" >> reg_state.txt
done
"$GUFO_BIN" bench -m "$MODEL" -p 128 -n 256 -d 0 -r 1 > bench_d0b.log 2>&1
echo "bench_d0b(control) exit=$?" >> reg_state.txt
for d in 0 2048; do
  nix --extra-experimental-features 'nix-command flakes' develop "${GUFO_ROCPROF_FLAKE:-$HERE/../../..}" -c rocprofv3 --kernel-trace --output-format csv -d "prof_dec_d${d}" -o prof -- "$GUFO_BIN" bench -m "$MODEL" -p 128 -n 256 -d $d -r 1 > "bench_d${d}_prof.log" 2>&1
  echo "prof_d${d} exit=$?" >> reg_state.txt
done
python3 "$HERE/bandwidth_dashboard.py" d0=prof_dec_d0/prof_kernel_trace.csv d2048=prof_dec_d2048/prof_kernel_trace.csv --json dashboard.json > dashboard.txt 2>&1
echo "dashboard exit=$?" >> reg_state.txt
LOGS="--bench-log d0=bench_d0.log --bench-log d0b=bench_d0b.log --bench-log d512=bench_d512.log --bench-log d2048=bench_d2048.log --bench-log d8192=bench_d8192.log --bench-log d24576=bench_d24576.log"
if [ "${MEASURE:-0}" = "1" ]; then
  python3 "$HERE/decode_regression.py" measure $LOGS --dashboard dashboard.json --out measured.json | tee verdict.txt
  RC=${PIPESTATUS[0]}
else
  python3 "$HERE/decode_regression.py" check --baseline "$BASELINE" $LOGS --dashboard dashboard.json | tee verdict.txt
  RC=${PIPESTATUS[0]}
fi
grep MemAvailable /proc/meminfo >> reg_state.txt
ps -p 3453405 -o pid,etime,cmd >> reg_state.txt 2>&1 || true
echo "REGRESSION_RUN_DONE rc=$RC"
exit $RC
