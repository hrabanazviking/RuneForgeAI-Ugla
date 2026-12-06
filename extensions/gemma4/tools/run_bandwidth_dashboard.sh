#!/bin/bash
# F16-063: standard bench run + achieved-bandwidth dashboard.
#
# Runs the standard Gemma4 bench fixtures (E4B F16 rung, p128 n256,
# depths 0 and 2048) plain and under rocprofv3 (nix build -- the
# venv rocprofv3 silently emits empty traces), then prints the
# achieved-bandwidth dashboard (per-kernel GB/s + % of the 242.2
# GB/s F16-001 roofline) as part of the bench output.
#
# Env: GUFO_BIN (gufo binary), GUFO_GEMMA4_MODEL, DASH_OUT (dir).
# One heavy GPU job at a time under the campaign flock.
set -u
export PATH=$HOME/.nix-profile/bin:/nix/var/nix/profiles/default/bin:$PATH
GUFO_BIN=${GUFO_BIN:?set GUFO_BIN to the gufo binary under test}
MODEL=${GUFO_GEMMA4_MODEL:-/mnt/vault/finetune-master/gguf-ladder/gemma4-e4b-heretic-housetuned.F16.gguf}
OUT=${DASH_OUT:-$HOME/src/gufo-f16-bench/dash63}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
cd "$OUT" || exit 1
exec 9>$HOME/src/.gufo-sr-gpu.lock; flock 9
echo "FLOCK_ACQUIRED $(date -Is)" > state.txt
ps -p 3453405 -o pid,etime,cmd >> state.txt 2>&1 || true
grep MemAvailable /proc/meminfo >> state.txt
sha256sum "$GUFO_BIN" "$MODEL" >> state.txt
for d in 0 2048; do
  "$GUFO_BIN" bench -m "$MODEL" -p 128 -n 256 -d $d -r 1 > "bench_d${d}_plain.log" 2>&1
  echo "plain_d${d} exit=$?" >> state.txt
  nix --extra-experimental-features 'nix-command flakes' develop ~/src/gufo-f16-verify -c rocprofv3 --kernel-trace --output-format csv -d "prof_dec_d${d}" -o prof -- "$GUFO_BIN" bench -m "$MODEL" -p 128 -n 256 -d $d -r 1 > "bench_d${d}_prof.log" 2>&1
  echo "prof_d${d} exit=$?" >> state.txt
done
python3 "$HERE/bandwidth_dashboard.py" d0=prof_dec_d0/prof_kernel_trace.csv d2048=prof_dec_d2048/prof_kernel_trace.csv --json dashboard.json ${SERVE_LOG:+--serve-log "$SERVE_LOG"} | tee dashboard.txt
grep MemAvailable /proc/meminfo >> state.txt
ps -p 3453405 -o pid,etime,cmd >> state.txt 2>&1 || true
echo DASHBOARD_RUNS_DONE
