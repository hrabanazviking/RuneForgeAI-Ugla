#!/bin/bash
# F16-098: prefill regression battery runner.
#
# Per-shape pp checks on two pinned fixtures plus the driver bench's
# --validate-prefill correctness gates:
#   llama  SmolLM2 IQ2_M: pp 128/512/2048/4096; qwen zen-4b IQ2_M:
#          --validate-prefill 512 + 2048 (the llama driver has no
#          validate-prefill leg; the qwen driver owns that gate),
#          pp512 repeated immediately after its first run as the
#          contention control (adjacent pair, same power state --
#          F16-120-124 diagnosis: this APU drops from boost to a
#          sustained power cap (~77 W -> ~65 W package, pp512
#          267 -> ~251 t/s) after ~4 bench invocations, so a
#          start-vs-end pair straddles that transition and reads a
#          deterministic ~0.93 'drift' on an idle machine; every
#          later leg is still checked absolutely against baseline).
#   gemma4 E4B F16 rung:  pp 128/512/2048 (runner bench dialect; the
#          runner bench has no validate-prefill leg).
# Then tools/prefill_regression.py applies the locked baseline
# (tools/prefill_regression_baseline.json).
#
# Env: GUFO_BIN, GUFO_LLAMA_MODEL, GUFO_GEMMA4_MODEL, REG_OUT,
# BASELINE, MEASURE=1 (write measured.json instead of checking).
# One heavy GPU job at a time under the campaign flock.
# Exit: checker verdict (0 pass, 1 fail, 2 contention-suspect, 77 skip).
set -u
export PATH=$HOME/.nix-profile/bin:/nix/var/nix/profiles/default/bin:$PATH
GUFO_BIN=${GUFO_BIN:?set GUFO_BIN to the gufo binary under test}
LLAMA_MODEL=${GUFO_LLAMA_MODEL:-$HOME/src/gufo-fixtures-models/SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf}
QWEN_MODEL=${GUFO_QWEN_MODEL:-$HOME/src/gufo-fixtures-models/zen/zen-4b.i1-IQ2_M.gguf}
GEMMA_MODEL=${GUFO_GEMMA4_MODEL:-/mnt/vault/finetune-master/gguf-ladder/gemma4-e4b-heretic-housetuned.F16.gguf}
OUT=${REG_OUT:-$HOME/src/gufo-f16-bench/battery98}
HERE=$(cd "$(dirname "$0")" && pwd)
BASELINE=${BASELINE:-$HERE/prefill_regression_baseline.json}
[ -f "$LLAMA_MODEL" ] && [ -f "$GEMMA_MODEL" ] && [ -f "$QWEN_MODEL" ] || { echo "SKIP: fixture missing"; exit 77; }
mkdir -p "$OUT"
cd "$OUT" || exit 77
# Nested-flock guard (F16-064 deadlock lesson): an outer runner may
# already hold the campaign flock and exports GUFO_GPU_FLOCK_HELD=1;
# a fresh open+flock on a new fd would deadlock against it.
if [ "${GUFO_GPU_FLOCK_HELD:-0}" != "1" ]; then
  exec 9>$HOME/src/.gufo-sr-gpu.lock; flock 9
fi
echo "FLOCK_ACQUIRED $(date -Is)" > reg_state.txt
ps -p 3453405 -o pid,etime,cmd >> reg_state.txt 2>&1 || true
grep MemAvailable /proc/meminfo >> reg_state.txt
sha256sum "$GUFO_BIN" "$LLAMA_MODEL" "$GEMMA_MODEL" "$QWEN_MODEL" >> reg_state.txt
for s in 128 512; do
  "$GUFO_BIN" bench -m "$LLAMA_MODEL" -p $s -n 1 -d 0 -r 1 > "llama_pp${s}.log" 2>&1
  echo "llama_pp${s} exit=$?" >> reg_state.txt
done
"$GUFO_BIN" bench -m "$LLAMA_MODEL" -p 512 -n 1 -d 0 -r 1 > llama_pp512b.log 2>&1
echo "llama_pp512b(control) exit=$?" >> reg_state.txt
for s in 2048 4096; do
  "$GUFO_BIN" bench -m "$LLAMA_MODEL" -p $s -n 1 -d 0 -r 1 > "llama_pp${s}.log" 2>&1
  echo "llama_pp${s} exit=$?" >> reg_state.txt
done
for n in 512 2048; do
  "$GUFO_BIN" bench -m "$QWEN_MODEL" --validate-prefill $n > "validate_${n}.log" 2>&1
  echo "validate_${n} exit=$?" >> reg_state.txt
done
for s in 128 512 2048; do
  "$GUFO_BIN" bench -m "$GEMMA_MODEL" -p $s -n 1 -r 1 > "gemma_pp${s}.log" 2>&1
  echo "gemma_pp${s} exit=$?" >> reg_state.txt
done
LOGS="--bench-log llama_pp128=llama_pp128.log --bench-log llama_pp512=llama_pp512.log --bench-log llama_pp2048=llama_pp2048.log --bench-log llama_pp4096=llama_pp4096.log --bench-log llama_pp512b=llama_pp512b.log --bench-log gemma_pp128=gemma_pp128.log --bench-log gemma_pp512=gemma_pp512.log --bench-log gemma_pp2048=gemma_pp2048.log --validate-log v512=validate_512.log --validate-log v2048=validate_2048.log"
if [ "${MEASURE:-0}" = "1" ]; then
  python3 "$HERE/prefill_regression.py" measure $LOGS --out measured.json | tee verdict.txt
  RC=${PIPESTATUS[0]}
else
  python3 "$HERE/prefill_regression.py" check --baseline "$BASELINE" $LOGS | tee verdict.txt
  RC=${PIPESTATUS[0]}
fi
grep MemAvailable /proc/meminfo >> reg_state.txt
ps -p 3453405 -o pid,etime,cmd >> reg_state.txt 2>&1 || true
echo "PREFILL_REGRESSION_RUN_DONE rc=$RC"
exit $RC
