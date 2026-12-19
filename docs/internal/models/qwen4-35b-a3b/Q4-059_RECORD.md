# Q4-059 — 1M feasibility verdict — RECORD (P7-C7, 2026-12-18)

Based on fork main 18b7bfa0d14aff6b73e0ff7b0306ee81ccbf7e81
(57/72, the Q4-057 integration; Q4-058 integrated separately
to main 72d562b2 by P7-C7 this same session, 58/72). Slice:
tests/families/qwen/qwen4exp/feasibility_1m_test.cpp (new) +
CMakeLists.txt gate registration (qwen4exp.feasibility_1m),
per P7C5_PHASE7_STAGING_Q4059.md: verdict from measurements
only, on the real Heretic Q8_0 GGUF. Banked to branch
yrsa/q4-059-feasibility-1m only — NOT pushed to main.

## Gate + battery
- Gate qwen4exp.feasibility_1m: 282 checks passed, 337.46 s
  in the full battery run (q4-059/LastTest.log, battery run of
  2026-12-18T18:39-18:59 EST by P7-C7). Session: engine-direct,
  real Heretic Q8_0 GGUF (GUFO_QWEN4_GGUF), model loaded at
  max_context 1,048,576 with the 1M YaRN scaling engaged,
  flock-held ctest.
- Battery at slice: qwen4exp 32/33, CTEST_EXIT=8 at
  2026-12-18T18:59:06-05:00 (q4-059/battery.log). The SOLE
  failure is qwen4exp.q4_artifact — Q4-053's banked
  LOAD_ADMISSION verdict on Q4_K token_embd, by design.
  The new gate itself PASSED. (This tree predates the
  depth_slope gate, so the suite is kv_accounting-era 32 + 
  feasibility_1m = 33.)
- Battery history (honest): battery run 1 failed at BUILD
  (BUILD_EXIT=1) — the target list named
  qwen4exp_depth_slope_test, which does not exist in this
  pre-Q4-058-integration tree. Target list corrected and the
  battery rerun clean (battery-buildfail1.log kept).

## The four staging questions, answered in-gate
(a) RopeScalingForContext past native: ENGAGES. Factor 4.0
    at 1,048,576 (1048576/262144), factor 1.5625 at 409,600;
    original_context = 262,144; ScaledContextLength covers
    1,048,576; ValidateRopeScaling passes. ResolveRopeScaling
    REJECTS a past-native context without the yarn flag and
    resolves factor 4.0 with it — the flag is required.
    The model LOADS at max_context 1,048,576 carrying the
    1M scaling: load delta 39,606,500 kB, ledger
    ResidentBytes 37,279,605,248 B — both identical to the
    Q4-058 native-context load (scaling costs no residency).
(b) Ledger read DIRECTLY at 1,048,576 (engine SessionBytes /
    DemandMappedBytes, not extrapolation):
    - SessionBytes native 262,144: 6,363,853,864 B — EXACTLY
      the Q4-057/Q4-058 print (cross-slice agreement asserted
      in-gate at the 1M load).
    - SessionBytes 1,048,576: 24,634,242,088 B (~24.6 GB).
    - DemandMappedBytes 1,048,576: 23,622,320,128 B
      (native: 5,905,580,032 B); DeferredScratchBytes
      1,355,803,648 B (same as Q4-057/Q4-058).
    - Two-point fit 262,144 -> 1,048,576: marginal 23,232
      B/token — EXACTLY Q4-058's 131k/262k slope; fixed
      273,724,000 B — EXACTLY Q4-058's fixed. The ledger's
      fixed+linear law holds unchanged across the native
      edge to 1M. Marginal is +13.4% over pure-KV theory
      20,480 B/token, as in Q4-057/Q4-058.
(c) Real Sync at intermediate past-native depth 409,600
    (409,536 synced + 64 greedy generated), session window
    524,288, MemAvailable sampled:
    - Create delta (524,288 window): 673,984 kB (~0.66 GB)
      against ~12.2 GB of ledger session bytes at that
      window — demand mapping confirmed past native.
    - Whole prefill: 409,536 tokens in 164.83 s
      (2,484.6 tok/s). At-depth delta vs loaded:
      14,020,900 kB (~14.0 GB) — the pass-width working-set
      step, NOT depth-sized (bound in-gate < 24 GiB).
    - MemAvailable at depth 409,536: 67,907,272 kB
      (~67.9 GB headroom on the 128 GB box).
    - Decode at depth: 64 tokens at 40.37 tok/s.
(d) Fidelity at past-native depth (YaRN gate pattern): the
    64-token greedy continuation after split prefill
    (204,768 + extension) is BYTE-IDENTICAL to whole
    prefill at depth 409,536, and the continuation text is
    coherent (the capitals pattern answered correctly
    through the full 64 tokens). No native-baseline fidelity
    comparison exists past native — the rope path itself
    changes — so split-vs-whole identity is the fidelity
    evidence, as in Q4-055/Q4-056.

## Verdict: FEASIBLE-WITH-CONDITIONS
1M context is feasible on this 128 GB box, from the numbers:
- Memory is NOT the binding constraint. Ledger commitment at
  1,048,576 is 24,634,242,088 B (~24.6 GB), demand-mapped;
  the resident cost is the fixed ~39.6 GB load plus ONE
  pass-width step (~14.0 GB measured at 409,600) — the
  resident slope stays flat past native, exactly as the
  Q4-058 record predicted. Headroom at depth 409,600 was
  67,907,272 kB; even a full-depth 1M working set leaves
  tens of GB free.
- Conditions: (1) the YaRN flag is REQUIRED past native —
  the engine refuses an unflagged past-native context by
  design; (2) a full-depth Sync AT 1,048,576 was not run —
  the deepest measured Sync is 409,600 (prefill 164.8 s;
  a 1M prefill at the measured rate is ~7 minutes), and
  long-depth fidelity/soak behaviour at 1M is Q4-060's
  mandate, not this gate's; (3) all measurements are
  single-session — multi-session behaviour at 1M depths is
  unmeasured.
- Binding constraint, named: NONE on memory. The operative
  limits are prefill TIME at depth (~2,485 tok/s measured
  at 409,600) and the still-unproven long-depth fidelity
  that Q4-060's soak must establish.
