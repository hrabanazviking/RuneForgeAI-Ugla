# Q4-051 — Decode optimisation (profile-first) — RECORD (P6-C4, 2026-12-18)

Gate qwen4exp.decode_profile: 2919 checks, TEST_EXIT=0 (q4-051/run.log).
Battery at slice: qwen4exp 26/26, CTEST_EXIT=0 (q4-051/battery.log;
first battery attempt showed multi_session Not Run because the slice
battery script's build-target list omitted it — script fixed, full
re-run green). Based on main 596dded2 (50/72).

## Decode profile (greedy, 96 tokens, best of 2, prompt-lookup default)
- depth 256: 48.5 t/s (20.61 ms/token)
- depth 1024: 48.6 t/s (20.58 ms/token)
- depth 2048: 42.3 t/s (23.63 ms/token)
- depth 3072: 41.7 t/s; depth 4096: 41.8 t/s; depth 6144: 41.8 t/s
- Shape: flat to 1024, a single step down (~14%) at depth 2048, then
  flat to 6144 — a route/tile switch at the 2048 boundary, not a
  gradual KV-scan cost. Named as the Q4-054 profile follow-up.
- Prompt-lookup at depth 1024: ON 48.6 t/s vs OFF 44.3 t/s (+9.7%),
  and the lookup-off output is byte-identical to lookup-on (the
  speculation is lossless for greedy output; identity leg gated).
  Note: with lookup off the model has no drafter, so its session
  runs in plain autoregressive mode.

## Pass-width trace (Q4-050 follow-up, before any chunk proposal)
- planned_chunk=8064, planned_through=8192 (wide ring at 8192 ctx),
  prefill_capacity=4096, prefill_through_capacity=4224.
- StepCapacity/StepThrough at unbounded budget: remaining 3072 ->
  4224/4224; 4096 -> 4224/4224; 6144 -> 6144/6144 (single wide pass).
- Reading of the Q4-050 4096-boundary dip: prompts at or below the
  4224 through-capacity take narrow passes by design; the wide pass
  engages only when remaining > 4224. The dip is the narrow/wide
  seam, measured and named — no chunk change is proven by this
  trace, so none is shipped.

## Identity legs (all gated)
- Fixed set reproduces the Q4-032 baseline (64 tokens).
- Decode after split prefill at depth 4096 byte-identical to whole.
- Lookup on/off decode byte-identical at depth 1024.

## Verdict
Profile-first, honest: decode is 48.5 t/s shallow / 41.8 t/s deep
on this box; the one proven decode lever in hand (prompt-lookup,
+9.7%) is already the serving default (Q4-044). No unproven kernel
or chunk change shipped. Open items for Q4-054: the depth-2048
decode step-down and the narrow/wide prefill seam at 4224.
