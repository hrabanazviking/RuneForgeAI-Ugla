#!/bin/bash
# F16-010 contention-control rig -- flock-guarded runner.
#
# usage: run_contention_rig.sh BIN_A BIN_B MODEL OUTDIR [extra rig args...]
#
# Example (the F16-010 null gate: unchanged binary vs itself):
#   run_contention_rig.sh ~/src/gufo-f16-verify/build/gpu-test/gufo \
#       ~/src/gufo-f16-verify/build/gpu-test/gufo \
#       ~/src/gufo-fixtures-models/SmolLM2-1.7B-Instruct-heretic.i1-IQ1_S.gguf \
#       ~/src/gufo-f16-bench/rig/null-run1 \
#       --label-a base --label-b base-self
#
# Rails: holds the shared GPU flock for the whole run; verifies the
# resident Gufo supervisor pid (default 3666125, override with
# RESIDENT_PID) is alive before and after; prints MemAvailable before
# the run. The resident is never touched, signalled, or reconfigured.
set -u
BIN_A=${1:?binary A}; BIN_B=${2:?binary B}; MODEL=${3:?model path}; OUTDIR=${4:?output dir}
shift 4
RESIDENT_PID=${RESIDENT_PID:-3666125}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUTDIR"
exec 9>~/src/.gufo-sr-gpu.lock
echo "[rig] waiting for GPU flock..."
flock 9
echo "[rig] flock held"
ps -p "$RESIDENT_PID" -o pid,cmd= || { echo "RESIDENT PID $RESIDENT_PID NOT ALIVE -- aborting"; exit 1; }
grep MemAvailable /proc/meminfo
python3 "$HERE/contention_rig.py" --bin-a "$BIN_A" --bin-b "$BIN_B" \
    --model "$MODEL" --out "$OUTDIR" "$@" 2>&1 | tee "$OUTDIR/rig.log"
RC=${PIPESTATUS[0]}
ps -p "$RESIDENT_PID" -o pid,cmd= || echo "WARNING: resident pid check FAILED after run"
echo "[rig] rig exit=$RC"
exit $RC
