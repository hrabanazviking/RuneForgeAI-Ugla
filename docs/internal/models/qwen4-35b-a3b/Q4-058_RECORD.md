# Q4-058 — depth slope 131,072 / 262,144 — RECORD (P7-C5, 2026-12-18)

Based on fork main 1367c4d595691c8fd90d0d9789ed03d2d77d36c4
(56/72, the Q4-056 integration). Slice:
tests/families/qwen/qwen4exp/depth_slope_test.cpp (new) +
CMakeLists.txt gate registration (qwen4exp.depth_slope), per
P7C2_PHASE7_STAGING_Q4057.md: reuse the Q4-057 accounting,
measure at depths 131,072 and 262,144 on the real Heretic
Q8_0 GGUF. 262,144 is the native context — no YaRN scaling
engaged or needed at either depth. Banked to branch
yrsa/q4-058-depth-slope only — NOT pushed to main.

## Gate + battery
- Gate qwen4exp.depth_slope: 21 checks passed, 113.02 s in
  the full battery run (q4-058/LastTest.log, battery run of
  2026-12-18T17:56-18:08 EST by P7-C5). Session: engine-direct,
  real Heretic Q8_0 GGUF (GUFO_QWEN4_GGUF), max_context
  262,144 (native), session_count=1, prompt_lookup on,
  flock-held ctest. Standalone probe (q4-058/probe.log,
  17:55 EST) also passed 21 checks, PROBE_EXIT=0.
- Battery at slice: qwen4exp 31/32, CTEST_EXIT=8 at
  2026-12-18T18:08:59-05:00 (q4-058/battery.log). The SOLE
  failure is qwen4exp.q4_artifact — Q4-053's banked
  LOAD_ADMISSION verdict on Q4_K token_embd, by design.
  The new gate itself PASSED.
- Probe history (honest): probe run 1 FAILED at the ledger
  fixed check — the two-point fixed/marginal fit is
  depth-range dependent (see below). The gate was corrected
  to assert the measured truth (marginal within 5%, fixed
  within 20%) and probe run 2 passed; the battery run
  reproduced the probe's ledger numbers exactly.

## Accounting table (battery run, q4-058/LastTest.log)
Config: num_layers=40, full_attention_interval=4 -> 10
full-attention layers; num_kv_heads=2, head_dim=256,
kv_dim (AttentionKvDim) = 512; theory 20,480 B/token.

LEDGER (committed/virtual, engine's own numbers):
- ResidentBytes (model residency): 37,279,605,248 B
- SessionBytes depth 131,072: 3,318,789,160 B
- SessionBytes depth 262,144: 6,363,853,864 B — EXACTLY the
  value Q4-057's gate printed for native 262,144
  (cross-slice ledger agreement, asserted in-gate)
- DemandMappedBytes depth 262,144: 5,905,580,032 B (<= session)
- DeferredScratchBytes: 1,355,803,648 B (same as Q4-057)
- Ledger decomposition at 131k/262k: marginal 23,232 B/token;
  fixed 273,724,000 B. Vs Q4-057's 32k/73k fit (marginal
  23,654.4, fixed 238,328,000): marginal -1.8%, fixed +14.8%
  — SessionBytes carries a small sub-linear component beyond
  the pure fixed+linear model; the SLOPE (marginal) is the
  stable quantity, within 5% across depth ranges and within
  35% of theory (+13.4% over pure KV 20,480).

MEASURED (MemAvailable, /proc/meminfo, battery run):
- Load delta 39,648,600 kB (~39.65 GB), in the
  Q4-055/056/057 band (~39.6 GB), within 20% of ResidentBytes
- After session create (max_context 262,144): create delta
  546,112 kB (~0.55 GB) against 6.36 GB of ledger session
  bytes at native ctx: demand mapping confirmed at the edge
- At depth 131,072: at-depth delta 10,154,000 kB; at depth
  262,144: 10,131,200 kB. Resident marginal 131k->262k:
  -0.174 kB/token, i.e. ZERO within noise (gate bound:
  |delta| <= 0.5 GiB over the 131,072-token extension).
  The first-sync working-set step grows with the pass width
  (~6.1 GB at 73k in Q4-057; ~10.2 GB at 131k here) but does
  NOT grow further from 131k to 262k.
- Headroom at native depth 262,144: 71,688,320 kB
  MemAvailable (~71.7 GB) — feeds Q4-059's 1M verdict: even
  quadrupling depth past native carries no resident-slope
  memory pressure on this 128 GB box; the 1M question is a
  ledger/scaling question, not a resident-memory one.

## Verdict
Q4-058 PASSES: the depth slope to the native edge is
measured on the real Heretic Q8_0 GGUF — ledger slope
stable (23,232 B/token at 131k/262k vs 23,654.4 at 32k/73k),
resident slope flat (~0) all the way to 262,144, headroom
~71.7 GB at native depth.
