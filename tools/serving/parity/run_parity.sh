#!/bin/bash
# F16-008 serve-vs-bench parity harness -- flock-guarded runner.
#
# usage: run_parity.sh BIN MODEL OUTDIR [EXT_DIRS] [PORT]
#
# Rails: holds the shared GPU flock for the whole run; verifies the
# resident Gufo supervisor pid (default 3666125, override with
# RESIDENT_PID) is alive before and after; prints MemAvailable before
# the run. The serve instance is a SIDE instance on a spare port --
# the resident is never touched, signalled, or reconfigured.
set -u
BIN=${1:?gufo binary}; MODEL=${2:?model path}; OUTDIR=${3:?output dir}
EXT_DIRS=${4:-}; PORT=${5:-18711}
RESIDENT_PID=${RESIDENT_PID:-3666125}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUTDIR"
exec 9>~/src/.gufo-sr-gpu.lock
echo "[parity] waiting for GPU flock..."
flock 9
echo "[parity] flock held"
ps -p "$RESIDENT_PID" -o pid,cmd= || { echo "RESIDENT PID $RESIDENT_PID NOT ALIVE -- aborting"; exit 1; }
grep MemAvailable /proc/meminfo
ARGS=(--bin "$BIN" --model "$MODEL" --port "$PORT"
      --out "$OUTDIR/parity.json" --server-log "$OUTDIR/server.log")
[ -n "$EXT_DIRS" ] && ARGS+=(--ext-dirs "$EXT_DIRS")
python3 "$HERE/serve_parity.py" "${ARGS[@]}" 2>&1 | tee "$OUTDIR/parity.log"
RC=${PIPESTATUS[0]}
ps -p "$RESIDENT_PID" -o pid,cmd= || echo "WARNING: resident pid check FAILED after run"
echo "[parity] harness exit=$RC"
exit $RC
