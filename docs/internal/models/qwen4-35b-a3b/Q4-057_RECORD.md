# Q4-057 — recurrent-state + KV accounting — RECORD (P7-C4, 2026-12-18)

Based on fork commit 9f51e4b4dd7ca25af17984a4171d748dbde130e0
(pre-056-integration Phase 7 tree; slice work adopted from the
P7-C3 worktree, finished and banked by P7-C4). Slice:
tests/families/qwen/qwen4exp/kv_accounting_test.cpp (new) +
CMakeLists.txt gate registration (qwen4exp.kv_accounting), per
P7C2_PHASE7_STAGING_Q4057.md (no scope invented). Banked to
branch yrsa/q4-057-kv-accounting only — NOT pushed to main in
this step; integration is the rehearsal step that follows.

## Gate + battery
- Gate qwen4exp.kv_accounting: 18 checks passed, 28.24 s in the
  full battery run (q4-057/LastTest.log, battery run of
  2026-12-18T17:19-17:29 EST by P7-C4). Session: engine-direct,
  real Heretic Q8_0 GGUF (GUFO_QWEN4_GGUF), max_context 81920,
  session_count=1, prompt_lookup on, flock-held ctest.
  Standalone probe (P7-C3, q4-057/probe2.log 17:16 EST) also
  passed 18 checks, PROBE_EXIT=0; test source unchanged since
  (mtime 17:15:57), so P7-C4 did not re-run the probe.
- Battery at slice: qwen4exp 30/31, CTEST_EXIT=8 at
  2026-12-18T17:29:06-05:00 (q4-057/battery.log). The SOLE
  failure is qwen4exp.q4_artifact — Q4-053's banked
  LOAD_ADMISSION verdict on Q4_K token_embd, by design on any
  tree carrying the Q4-053 gate. The new gate itself PASSED.
  (The earlier 17:14 battery read 29/31 because kv_accounting
  then asserted resident growth with depth — the probe1
  failure; the corrected gate asserts the measured truth.)

## Accounting table (battery run, q4-057/LastTest.log)
Config: num_layers=40, full_attention_interval=4 -> 10
full-attention layers; num_kv_heads=2, head_dim=256,
kv_dim (AttentionKvDim) = 512.

LEDGER (committed/virtual, engine's own numbers):
- ResidentBytes (model residency): 37,279,605,248 B (~34.72 GiB)
- Theoretical KV: 10 layers x 2 (K+V) x 512 x 2 B (half)
  = 20,480 B/token (asserted exact in-gate)
- SessionBytes depth 32,704: 1,011,921,960 B
- SessionBytes depth 73,664: 1,980,806,184 B
- SessionBytes max_ctx 81,920: 2,165,355,560 B
- SessionBytes native 262,144: 6,363,853,864 B
- DemandMappedBytes depth 73,664: 1,660,944,384 B (<= session)
- DeferredScratchBytes: 1,355,803,648 B
- Ledger decomposition: marginal 23,654.4 B/token; fixed
  238,328,000 B (~238 MB). Marginal within 35% of theory
  (23,654.4 vs 20,480 = +15.5%; the excess over pure KV is the
  per-token share of session structures beyond raw K/V rows).

MEASURED (MemAvailable, /proc/meminfo, same run):
- Before load 121,514,164 kB; after load 81,771,432 kB
  -> load delta 39,742,732 kB (~39.74 GB), within 20% of
  ledger ResidentBytes and in the Q4-055/056 band (~39.6 GB).
- After session create 81,405,544 kB -> create delta
  365,888 kB (~0.36 GB) against 2.17 GB of ledger session
  bytes at max_context: demand mapping confirmed.
- At depth 32,704: 75,648,684 kB (at-depth delta vs loaded
  6,122,750 kB); at depth 73,664: 75,790,736 kB (at-depth
  delta 5,980,700 kB). Resident marginal 32k->73k:
  -3.47 kB/token, i.e. ZERO within noise (gate bound:
  |delta| <= 0.25 GiB over the 40,960-token extension).
- Headroom at depth 73,664: ~75.8 GB MemAvailable (> 40 GiB
  gate bound) — feeds Q4-058 slope and Q4-059 1M verdict.

## Finding (the honest decomposition)
The resident footprint does NOT follow the ledger's linear
marginal. Session creation costs only ~0.36 GB resident
(demand-mapped), the first Sync pays a single ~5.8-6.1 GB
working-set step (wide-pass prefill scratch + faulted state
pages, sized by the pass, not by depth), and extending
32,704 -> 73,664 in the same live session moves MemAvailable
by ~0. The Q4-055/056 cross-process "marginal" of
~22.9 kB/token was process-to-process variance of that
one-time step (5.32 GB and 6.26 GB at the two depths), not a
per-token resident cost. Two honest halves: LEDGER fixed
238 MB + 23,654 B/token (verified vs config theory in-gate);
RESIDENT fixed-dominated and depth-flat within noise.
Tolerances stated in-gate: load delta within 20% of
ResidentBytes; ledger marginal within 35% of theory;
resident depth-flatness within 0.25 GiB; create < 1 GiB.

## Verdict
Q4-057 PASSES: fixed vs marginal decomposition measured and
ledger-verified on the real Heretic Q8_0 GGUF; the table above
is the basis for Q4-058's slope extrapolation and Q4-059's
1M feasibility verdict.
