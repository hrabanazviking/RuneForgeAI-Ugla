# Q4-056 — 73,728 waypoint — RECORD (P7-C2, 2026-12-18)

Based on fork main bce6942a8609d2e454a25911afa9919c280b685c
(54/72; branch-banked only, no main push per mandate —
integration is a later rehearsal mandate). Slice:
tests/families/qwen/qwen4exp/yarn_73728_test.cpp (new) +
CMakeLists.txt gate registration (qwen4exp.yarn_73728),
following the Q4-055 yarn_32768 pattern exactly, per
P7C1_PHASE7_STAGING_Q4056.md (no scope invented).

## Key finding: YaRN is OFF at 73,728 — by design
Native context is 262,144, so 73,728 sits INSIDE the native
window, proven in-gate from the engine's own rope_scaling API:
- RopeScalingForContext(73728, 262144) returns nullopt (YaRN off).
- ResolveRopeScaling(73728, 262144, enable_yarn=true) REJECTS
  the flag ("no effect: context within native").
- ResolveRopeScaling(73728, 262144, false) succeeds, scaling empty.
- RopeScalingForContext(409600, 262144) HAS a value (YaRN engages
  only past native).
Grading: rope path unchanged at this depth, so fidelity is
graded by BYTE-IDENTITY (the Q4-031/048 standard).

## Gate + battery
- Gate qwen4exp.yarn_73728: 462 checks passed, 62.60 s in the
  battery run (q4-056/LastTest.log). Session: engine-direct,
  real Heretic Q8_0 GGUF (GUFO_QWEN4_GGUF), max_context 81920
  (73728+8192 margin), session_count=1, prompt_lookup on,
  flock-held ctest.
- Battery at slice: qwen4exp 29/30, CTEST_EXIT=8 at
  2026-12-18T16:44:06-05:00 (q4-056/battery.log). The SOLE
  failure is qwen4exp.q4_artifact — Q4-053's banked
  LOAD_ADMISSION verdict on Q4_K token_embd, by design on any
  tree carrying the Q4-053 gate (this slice is based on main
  bce6942a, which does). The new gate itself PASSED. (Q4-055's
  slice battery read 28/28 CTEST_EXIT=0 only because its base
  3e0c6c80 predated the q4_artifact gate.)
- Fidelity legs, all byte-identical: (b1) Q4-032 fixed set (64
  greedy tokens) at short context under max_context 81920 ==
  Q4-032 baseline; (b2) split-vs-whole prefill identity at
  depth: the 64-token greedy continuation after Sync-ing the
  73,664-token depth stream whole == after split Sync
  (36,832 + extension). Depth reached by Sync-ing a repeated
  tokenized unit stream of exactly 73,664 tokens; +64 generated
  = 73,728. Continuation first8:
  6511 314 9564 369 19241 13 561 6511.
- Depth measurements (feed Q4-057/Q4-058):
  prefill 73,664 tokens in 27.577 s = 2671.21 t/s;
  decode 64 tokens at depth 73,664 in 1.48606 s = 43.0668 t/s
  (flat ~43 t/s line holds from 2k through 73k depth).
- Footprint (MemAvailable, /proc/meminfo, in-gate): before load
  121,432,960 kB; after load 81,869,980 kB (load delta
  39,562,980 kB); at depth (session + 73,664-token context)
  75,612,636 kB (further 6,257,344 kB ~ 6.26 GB). NOTE: the
  staging estimate was ~double Q4-055's 5.32 GB at-depth delta
  (~10.6 GB); the measured delta is 6.26 GB — context cost is
  strongly sub-linear in depth (recurrent state dominates, KV
  grows slowly). ~75.6 GB still available at depth.

## Verdict
73,728 waypoint PASSES as a native-window depth: YaRN provably
off, fidelity byte-exact under both identity legs, decode
speed flat and footprint recorded for Q4-057 accounting.
