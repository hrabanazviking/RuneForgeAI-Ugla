# Q4-055 — YaRN verification at 32,768 — RECORD (P7-C1, 2026-12-18)

Based on main 3e0c6c80cd18e8fc3ee46cc19c12e637990884af (52/72;
branch-banked only, no main push per mandate). Slice:
tests/families/qwen/qwen4exp/yarn_32768_test.cpp (new) +
CMakeLists.txt gate registration (qwen4exp.yarn_32768).

## Key finding: YaRN is OFF at 32,768 — by design
The model's native context is 262,144 (qwen4exp_model config
context_length). 32,768 sits INSIDE the native window, proven
in-gate from the engine's own rope_scaling API:
- RopeScalingForContext(32768, 262144) returns nullopt (YaRN off).
- ResolveRopeScaling(32768, 262144, enable_yarn=true) REJECTS the
  flag ("no effect: context within native").
- ResolveRopeScaling(32768, 262144, false) succeeds, scaling empty.
- RopeScalingForContext(409600, 262144) HAS a value (YaRN engages
  only past native).
Grading choice (from this evidence, per staging): the rope path
is unchanged at this depth, so fidelity is graded by BYTE-
IDENTITY (the Q4-031/048 standard), not teacher-forced top-1.

## Gate + battery
- Gate qwen4exp.yarn_32768: 462 checks passed, 29.02 s in the
  battery run (q4-055/LastTest.log). Battery at slice: qwen4exp
  28/28, 100%, CTEST_EXIT=0 at 2026-12-18T16:12:17-05:00
  (q4-055/battery.log). Session: engine-direct, real Heretic
  Q8_0 GGUF (GUFO_QWEN4_GGUF), max_context 40960 (32768+8192
  margin), session_count=1, prompt_lookup on, flock-held ctest.
- Fidelity legs, all byte-identical: (b1) Q4-032 fixed set (64
  greedy tokens) at short context under max_context 40960 ==
  Q4-032 baseline; (b2) split-vs-whole prefill identity at
  depth: the 64-token greedy continuation after Sync-ing the
  32,704-token depth stream whole == after split Sync
  (16,352 + extension). Depth reached by Sync-ing a repeated
  tokenized unit stream (house pattern) of exactly 32,704
  tokens; +64 generated = 32,768. Continuation first8:
  19241 13 561 6511 314 14898 369 21047.
- Depth measurements (feed Q4-057/Q4-058):
  prefill 32,704 tokens in 11.116 s = 2942.06 t/s;
  decode 64 tokens at depth 32,704 in 1.48713 s = 43.0359 t/s
  (consistent with Q4-054's flat ~43.3 t/s past depth 2048).
- Footprint (MemAvailable, /proc/meminfo, in-gate): before load
  121,531,180 kB; after load 81,889,820 kB (load delta
  39,641,360 kB); at depth (session + 32,704-token context)
  76,568,816 kB (further 5,321,004 kB). No memory pressure:
  ~76.5 GB still available at depth on the 128 GB box.

## Verdict
YaRN verification at 32,768 PASSES as a native-window depth:
the YaRN machinery provably stays off at 32,768, engages only
past the 262,144 native context, and fidelity at depth 32,768
is byte-exact under both the fixed-set and split-prefill
identity legs, with decode speed and footprint recorded.
True YaRN-engaged verification belongs to depths past 262,144
(Q4-058 slope legs 262,144+ / Q4-059), not to this waypoint.
