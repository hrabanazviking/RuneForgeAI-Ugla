# Q4-049 Multi-session batching

Phase 6 continues. One serving runner hosts cohorts of 1 / 2 / 4 / 8
independent sessions on the real Heretic GGUF, proven by the new
qwen4exp.multi_session gate (tests/families/qwen/qwen4exp/
multi_session_test.cpp, fork-authored, pattern after the Q4-047
serving runner gate). Builds on the Q4-047 fix that lets
lookup-speculative sessions bind component-cache states.

## Gate results (purpleraider, gfx1151, nix dev shell, flock-held)

- Runner created with session_count = 8 (DecodeConcurrencyForSessions
  clamps to [1, 8]; the clamp is asserted for 0/1/2/4/8/64) and the
  Q4-044 serving default: prompt-lookup speculation, no neural
  drafter.
- Each cohort member binds its own component-cache slot/state,
  prefills the Q4-032 fixed prompt ("The capital of France is"), and
  greedily generates 64 tokens. Cohorts >= 2 are driven in lockstep
  through TextModelRunner::DecodeBatch and report batched execution
  plans; cohort 1 uses DecodeStep.
- Byte-identity: every session in every cohort reproduces the Q4-032
  baseline's 64 token IDs exactly (3139 checks, TEST_EXIT=0).
- Measured decode throughput (64 tokens per session, decode loop
  only, q4-049/run.log):
  - 1 session:  1.280 s, aggregate 50.0 t/s, per-session 50.0 t/s
  - 2 sessions: 1.634 s, aggregate 78.3 t/s, per-session 39.2 t/s
  - 4 sessions: 1.892 s, aggregate 135.3 t/s, per-session 33.8 t/s
  - 8 sessions: 2.522 s, aggregate 203.0 t/s, per-session 25.4 t/s
  Aggregate throughput scales ~4.1x from 1 to 8 sessions; per-session
  throughput declines as the shared GPU saturates. No speed bar is
  gated here; Q4-052/Q4-054 judge the bars.
- Battery at slice: qwen4exp 24/24, CTEST_EXIT=0
  (q4-049/battery.log).
