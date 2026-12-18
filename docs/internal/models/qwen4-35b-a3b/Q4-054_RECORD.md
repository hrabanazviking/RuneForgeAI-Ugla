# Q4-054 — Speed phase gate — RECORD (P6-C8, 2026-12-18)

Based on main 3e0c6c80cd18e8fc3ee46cc19c12e637990884af (52/72).
Slice: tests/families/qwen/qwen4exp/speed_phase_profile_test.cpp
(new) + CMakeLists.txt gate registration
(qwen4exp.speed_phase_profile). No engine code change ships in
this slice; the measurements, identity legs and traces are the
gate. Adopted and banked by P6-C8 from P6-C7's stopped run; all
numbers below read from disk on purpleraider by P6-C8.

## Gate + battery
- Gate qwen4exp.speed_phase_profile: 7752 checks passed,
  147.82 s, in the battery run (q4-054/LastTest.log). Battery at
  slice: qwen4exp 28/28, 100% tests passed, CTEST_EXIT=0 at
  2026-12-18T15:38:26-05:00 (q4-054/battery.log). Attempt 1
  (14:55, battery-attempt1-timeout.log) timed out on this gate;
  the rerun passed it. In the battery the Q4 leg skips by design
  (battery.sh does not set GUFO_QWEN4_Q4_GGUF); the Q4 leg was
  run separately, below.
- Fixed set: the Q4-032 prompt reproduces its 64-token baseline
  under every profiled configuration (lookup on/off,
  max_context 8192/4096); lookup on/off outputs byte-identical.
- Attribution limit (printed by the test, not hidden): the
  executor exposes no per-phase/kernel timing hooks, so no
  per-phase attribution is reported.

## The two Q4-051 open items — judged
1. Depth-2048 decode step-down. Localised by this slice
   (greedy decode t/s, 96 tokens, best of 2, prompt-lookup ON):
   46.6986 @1536, 45.3045 @1792, 45.2908 @1920, 44.5184 @1984,
   43.3059 @2048, 44.1186 @2112, 43.3724 @2176, 43.2838 @2560.
   Lookup OFF shows the same shape: 45.7132 @1024, 45.4928 @1792,
   43.3576 @2048, 43.2792 @2560. Context discriminator: at
   max_context 4096 vs 8192 the readings are within noise
   (@2048: 43.3835 vs 43.4224; @3072: 43.1790 vs 43.5952).
   VERDICT: the decline is concentrated between depths 1792 and
   2048 (~4.5% lookup-on) and is flat thereafter; it is NOT a
   cliff at exactly 2048 and NOT driven by context size. No
   single route/tile switch at the 2048 boundary is proven by
   this evidence; the step is recorded as a shallow-depth slope,
   mechanism unattributed (see the attribution limit above).
2. 4224 narrow/wide prefill seam. Trace-proven: wide_acquired=0
   at remaining 4096 and 4224; wide_acquired=1 at 4225, 5000,
   6144, 8064, 8192 — the wide pass engages exactly when
   remaining > 4224, as designed (Q4-050). Engine Sync prefill
   t/s across the seam: 2991.22 @4096, 2993.13 @4224, 2909.48
   @4225, 2993.91 @5000, 2986.59 @6144, 2939.64 @8064, 2895.35
   @8192. VERDICT: no throughput cliff at the seam (<= ~3% dip
   at 4225, within the band of the longer lengths); split-vs-
   whole prefill identity at 4224/4225 gated in the test.

## Q4 leg — confirms the Q4-053 verdict
run-q4.sh (standalone, flock-held, GUFO_QWEN4_Q4_GGUF set to the
derived Q4_K_M): the Q8 legs reproduced (e.g. ctx4096 depth 3072
43.1151 t/s), then the Q4 leg failed at load, verbatim:
"FAIL: Model::Load: tensor token_embd.weight has unsupported
format Q4_K", TEST_EXIT=1 at 2026-12-18T15:41:12-05:00
(q4-054/run-q4.log). Independent engine-direct confirmation of
Q4-053: the Q4 column of this table is NOT READ.

## Full bench table vs the bars (settings stated)
Real Heretic GGUF, gfx1151, house harness, greedy.
- Q8 single-stream serving decode (Q4-052, prompt-lookup
  default): 41.6519 t/s. Bars: upstream Q8 MTP 59.0 t/s,
  DFlash2 77.0 t/s. BELOW BOTH (70.6% / 54.1%).
- Q8 decode profile (Q4-051 + this slice): 48.5 t/s shallow
  (Q4-051 protocol), ~43.3-46.7 t/s across depths 1536-2560
  (this slice, best-of-2 96-token protocol), flat past 2048.
- Q8 end-to-end request (Q4-052; 1024 prompt + 128 decode):
  49.5564 decode t/s, total 2.97069 s.
- Q8 cohort-8 aggregate (Q4-052): 201.774 t/s (25.2218/session).
- Q8 prefill (this slice): ~2895-2994 t/s, lengths 4096-8192.
- Drafter story (Q4-044): prompt-lookup floor is the serving
  default (+9.7%, lossless, Q4-051); no stock speculative
  drafter beat the floor; MTP/DFlash2-class speculation is not
  part of the house numbers above.
- Q4 column: NOT READ — derived Q4_K_M rejected at load
  (Q4-053 verdict, confirmed above). Upstream Q4 bars
  (124.6 / 134.6 t/s) and the AMD yardstick (92 t/s, Q4_K_M
  MTP=3 hrx-loom) are Q4 readings and are likewise not read
  against this engine until Q4_K admission exists.

## Phase verdict
Phase 6 closes on exactly what the table shows: single-stream
Q8 serving stands BELOW the upstream speculative bars; the
fork's measured strength is cohort serving and a flat,
well-characterised decode slope; the 4224 seam is benign. The
speed claim of the campaign is this table and nothing beyond
it. Named remainder carried forward: Q4_K admission (reopens
Q4-053's fidelity legs and this gate's Q4 column) — registered
for the remainder registry (Q4-068) and staged in the P6-C8
continuation note.
