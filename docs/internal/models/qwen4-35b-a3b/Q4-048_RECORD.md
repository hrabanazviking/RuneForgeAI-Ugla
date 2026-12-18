# Q4-048 Continuation / checkpointing

Gate: resumed sessions bit-identical to uninterrupted runs on the
fixed set. Proven by the new qwen4exp.continuation gate
(tests/families/qwen/qwen4exp/continuation_test.cpp, fork-authored)
on the real Heretic GGUF, with prompt-lookup serving (the Q4-044
default) and the Q4-032 loop (Sync, argmax over the full logit row,
Evaluate) on the Q4-032 fixed prompt:

- Uninterrupted leg: 64 greedy tokens, all matching the Q4-032
  baseline IDs (q4-032/run/generated.csv).
- Checkpoint leg: 32 greedy tokens, then a materialized session
  snapshot (Session::SaveSnapshot, kMaterialized; payload 68,099,460
  bytes). The session and snapshot objects are destroyed; only the
  payload bytes survive. A fresh session restores the payload
  (Session::RestoreSnapshot), reports Position == prompt + 32, and
  generates the remaining 32 tokens.
- The resumed 64-token stream is bit-identical to the uninterrupted
  run and to the Q4-032 baseline, token by token. 397 checks passed,
  TEST_EXIT=0 (~/src/gufo-f16-bench/qwen4/q4-048/run.log).
- Neighbour battery at this slice: qwen4exp ctest 23/23 passed,
  CTEST_EXIT=0 (~/src/gufo-f16-bench/qwen4/q4-048/battery.log) -- the
  22 Q4-047 tests plus the new continuation gate.

## Limits

Fixed set only (one prompt, greedy, checkpoint at token 32 of 64,
same-process payload restore). Cross-process/disk-cache restore and
multi-session checkpointing are not claimed here; the runner-level
component-cache continuation identity was extended for prompt lookup
in Q4-047. Founder-gated, untouched: F16-183, F16-182, fine-tune.
