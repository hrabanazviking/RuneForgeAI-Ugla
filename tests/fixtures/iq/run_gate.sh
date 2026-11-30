#!/bin/bash
# T2 IQ fixture PROOF GATE runner (see FIXTURES.md and the gate record in
# docs/internal/models/qwen3.8-27b/T2_IQ_FIXTURE_GATE.md).
#
# For every fixture file: build the ggml reference by converting the file to
# F32 with llama-quantize (ggml's own dequantize_row_* applied by the tool),
# then grade Gufo's CPU dequant (iq_fixture_gate_test --parity) against it.
# Real-file fixtures come from GUFO_FIXTURE_MODELS (default
# ~/src/gufo-fixtures-models). References land in $GATE_TMP (default /tmp).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS="${GUFO_FIXTURE_MODELS:-$HOME/src/gufo-fixtures-models}"
TMP="${GATE_TMP:-/tmp/iq-gate-refs}"
BIN="${IQ_GATE_BIN:?set IQ_GATE_BIN to the built iq_fixture_gate_test}"
Q="${LLAMA_QUANTIZE:-$HOME/llama.cpp-build/build/bin/llama-quantize}"
mkdir -p "$TMP"
FAIL=0
run_pair() {
  local f="$1" base ref
  base="$(basename "$f" .gguf)"
  ref="$TMP/$base.F32ref.gguf"
  if [ ! -f "$ref" ]; then
    "$Q" --allow-requantize "$f" "$ref" F32 4 >/dev/null 2>&1 || { echo "REF_FAIL $f"; FAIL=1; return; }
  fi
  "$BIN" --parity "$f" "$ref" || FAIL=1
}
for f in "$HERE"/*.gguf; do
  case "$f" in
    *.imatrix.gguf|*stories260K.F16.gguf) continue ;;  # build inputs, not rungs
  esac
  run_pair "$f"
done
run_pair "$MODELS/SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf"
run_pair "$MODELS/SmolLM2-1.7B-Instruct-heretic.i1-IQ1_S.gguf"
echo "GATE_FAIL=$FAIL"
exit $FAIL
