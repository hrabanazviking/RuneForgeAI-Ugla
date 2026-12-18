# Q4-052 — Q8 serving bench vs the bar — RECORD (P6-C5, 2026-12-18)

Gate qwen4exp.serving_bench: 5729 checks passed, TEST_EXIT=0 at
2026-12-18T13:30:35-05:00 (q4-052/run.log, BUILD_EXIT=0 13:30:13).
Battery at slice: qwen4exp 26/26, 100% tests passed, 0 failed,
CTEST_EXIT=0 at 2026-12-18T13:37:15-05:00 (q4-052/battery.log;
detached flock-held run started 13:30:56, completed under P6-C5).
Based on main 596dded21f861b72e9734f2fd392165fc3372b57 (50/72).
Slice: tests/families/qwen/qwen4exp/serving_bench_test.cpp (new,
206 lines) + CMakeLists.txt gate registration. Through the serving
runner (CreateQwen4expTextRunner, session_count=8, prompt-lookup
default per Q4-044) on the real Heretic Q8_0 GGUF.

## Bench vs the bar (as measured, run.log)
- bench A (the bar leg): single stream, 256 greedy tokens in
  6.14618 s = 41.6519 decode t/s. Bar: upstream Q8 MTP 59.0 t/s,
  DFlash2 77.0 t/s. VERDICT: BELOW BOTH BARS — 41.65 t/s is 70.6%
  of the MTP bar and 54.1% of the DFlash2 bar. No claim of meeting
  the bar is made.
- bench B: cohort of 8 sessions in lockstep, 256 tokens each,
  2048 tokens in 10.15 s = 201.774 aggregate t/s, 25.2218 t/s
  per session. (Consistent with the Q4-049 cohort input of
  203.0 t/s aggregate at 8 sessions.)
- bench C: one end-to-end request, 1024-token prompt: prefill
  0.387777 s, decode 128 tokens in 2.58292 s = 49.5564 decode t/s,
  total 2.97069 s.

## Identity legs (all gated)
- bench A first 64 tokens byte-identical to the Q4-032 baseline.
- bench B every session byte-identical on its first 64 tokens.
- The measurements and the identity legs are the gate; the verdict
  vs the bar is this record's, and Q4-054 is the phase gate that
  judges the full table (incl. the AMD 92 t/s yardstick).

## Verdict
Honest: the serving bench is built, gated, and measured. On the
single-stream bar leg the fork stands at 41.65 t/s against bars of
59.0 (MTP) and 77.0 (DFlash2) t/s — below the bar. Cohort serving
is the fork's strength as measured (201.774 t/s aggregate at 8
sessions). Closing the single-stream gap is Q4-054 phase-gate
territory, informed by Q4-051's named items (depth-2048 decode
step-down; 4224 narrow/wide prefill seam).
