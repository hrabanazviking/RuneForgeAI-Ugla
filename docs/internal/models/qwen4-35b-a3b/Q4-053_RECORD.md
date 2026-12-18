# Q4-053 — Q4 artifact derivation (conditional) — RECORD (P6-C8, 2026-12-18)

VERDICT SLICE. Based on main 3e0c6c80cd18e8fc3ee46cc19c12e637990884af
(52/72). Slice: tests/families/qwen/qwen4exp/q4_artifact_test.cpp
(new) + CMakeLists.txt gate registration (qwen4exp.q4_artifact).
Adopted and banked by P6-C8 from P6-C7's stopped run; all numbers
below read from disk on purpleraider by P6-C8.

## Derivation (real, verified)
- Tool: llama.cpp llama-quantize 0.9.0-dev (build 1, commit
  dd6b945), --allow-requantize from the Q8_0 master (the fork has
  no quantizer/GGUF writer). Run 1 was killed at ~14:14 EST after
  a tensor-5 stall (same-disk USB-HDD vault seek thrash, ~4.4 MB/s
  read, per the STAGE_NOTE in quantize.log); the source was staged
  on NVMe home and re-run with identical output path and args.
- quantize.log: 882/882 tensors converted, quantize time
  1403523.75 ms; model size 56640.34 MiB (8.56 BPW) -> quant size
  33865.07 MiB (5.12 BPW); 2 of 882 tensors required fallback
  quantization (per_layer_token_embd.weight fell back to q5_0:
  ncols 128 not divisible by 256 for q4_K).
- Artifact: /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q4_K_M.gguf
  35,521,102,560 B, sha256
  6eb861077293966f918607cfb4cc551c01736aa687d4cba4eb2bdff8ebb1aaf3
  (q4-053/q4km.sha256, 15:06 EST).

## Gate result — load admission REJECTS the derived artifact
Battery at slice: qwen4exp 27/28 passed, CTEST_EXIT=8 at
2026-12-18T15:30:02-05:00 (q4-053/battery.log; BUILD_EXIT=0).
The single failure is this slice's own gate test, failing at
leg (a) LOAD_ADMISSION in 0.31 s, verbatim:

  q4_artifact FAILURE: FAIL: LOAD_ADMISSION
  CreateQwen4expTextRunner on derived Q4_K_M: Failed to load
  Qwen4-35B-A3B model: tensor token_embd.weight has unsupported
  format Q4_K

The test was authored for exactly this outcome: a load failure is
a legitimate verdict-slice finding, reported verbatim, and the
test fails naming it. The other 27 battery tests all passed — no
neighbour regression from the gate registration.

CAUTION on the sequence log: p6c7-sequence.log records
"053_BATTERY_RC=0" — that is battery.sh's own exit code (the
script echoes after ctest and carries no set -e), NOT the ctest
result. The authoritative result is CTEST_EXIT=8 above. The RC=0
must never be read as a pass.

## Verdict
The derived Q4_K_M artifact is real and verified (size/sha
above), but the fork's qwen4exp load admission does not admit
Q4_K — first named blocker: token_embd.weight in Q4_K. Legs
(b) generation, (c) fidelity band vs the Q8_0 parent, and
(d) coherence therefore never ran; NO fidelity band is claimed
and the Q4 bar reading (upstream Q4 124.6 / 134.6 t/s) is NOT
taken on house silicon. Per the Q4-053 roadmap gate, this banks
as the verdict slice recording why the Q4 reading is not taken.
Re-open criteria: an engine slice admitting the Q4_K/Q5_K/Q6_K
mixture (token_embd at minimum, with a full mixture audit), or
a re-derivation holding token_embd in an admitted format —
either reopens this slice's fidelity legs and Q4-054's Q4
column. Q4-054's own Q4 leg (run-q4) reads against this verdict.
