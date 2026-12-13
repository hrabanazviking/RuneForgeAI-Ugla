# Divya R4 — Chunked prefill with decode protection

> Chunked-prefill scheduling in this slice follows the stall-free serving designs catalogued under the Scheduling pillar of Divya Chukkapalli's (@divya0795) *Distributed LLM Serving* taxonomy (distributed-llm-serving-companion).

Original inventor system: chunked prefill with stall-free batching is
**Sarathi-Serve**'s design, catalogued under that Scheduling pillar.
The credit above covers the Divya attribution; it does not replace
inventor credit, and it does not claim Divya wrote or endorsed Ugla
code.

## What already existed (and is not rebuilt here)

Verified by inspection at the slice's base:

- The production scheduler policy (`src/sched/policy.hpp` /
  `policy.cpp`) already implements the Sarathi pattern: incremental
  prefill in 512-token units (`kPrefillUnitTokens`), profile pass
  widths beside decoders, and layer-group splitting with a decode
  round between groups, sized to a 250 ms target decoder wait
  (`kTargetDecoderWait`). `tests/sched/policy_test.cpp` pins those
  decisions.
- F16-095 swept the chunk width on real GPU hardware for the gemma4
  line (one decoding stream + one 4096-token prefill, E4B Q4_K_M on
  gfx1151) and tuned its profile pass to 256 tokens: prefill beside
  decoders at 2478 tok/s with decode-step regression +2.6%/+3.2%
  vs decode-alone, inside its 5% gate.

## What this slice adds

The missing piece was the mixed-workload gate itself: per-class
latency evidence (P50/P99) for a long prefill arriving during
steady decode, an unchunked OFF control, oracle byte-grading of
every request, and single-request baseline regression checks.

- `src/sched/mixed_workload.hpp` / `mixed_workload.cpp` (in
  `gufo_sched`): a deterministic discrete-event fixture that drives
  the **production `Policy`** — not a re-implementation of it —
  through a steady decode stream (2 requests × 48 tokens) with an
  8192-token prefill arriving after 8 warmup tokens per decoder.
  Chunked mode is `incremental_prefill = true`; the OFF control is
  the same Policy with `incremental_prefill = false`, which runs
  every prompt whole.
- `tests/sched/chunked_prefill_test.cpp`, registered as ctest
  `sched_chunked_prefill_test` (labels `cpu;scheduler`).

## Cost model (constants sourced in the header)

- Prefill: Zen profiled prefill pp2048 = **1676.84 tok/s**
  (F16-006 prefill census; F16-012 cross-checks it within 1.6%).
- Decode: Zen tg128 at depth 0 clusters at **52–56 tok/s**
  (F16-012 baseline table); the model uses the 54 tok/s midpoint.
- One 512-token chunk therefore costs ≈305.3 ms; the whole
  8192-token prefill ≈4885.2 ms.

## Gate assertions

- Steady-decode P99 inter-token stall, chunked: bounded by one
  chunk + one decode round (≈323.8 ms, asserted < 400 ms); the OFF
  control's P99 is the whole prefill (≈4903.7 ms) — chunked P99 is
  asserted at least 8× better. Chunked P50 stays at the raw decode
  round (18.5 ms): the median token is unimpeded.
- Prefill TTFT, chunked: the raw prefill plus the decode rounds
  interleaved before completion (≈5163 ms), asserted within 25%
  of the control's uninterrupted TTFT.
- Baselines: prefill-alone TTFT is identical chunked vs unchunked;
  decode-alone P50/P99 equal the raw decode round.
- Fidelity: every token of every request is compared against an
  independently computed oracle, the prefill checksum accumulated
  chunk by chunk must equal the whole-run oracle checksum, and the
  two modes' outputs must be byte-identical to each other. Any
  difference is a defect, never a trade-off.

## Scope note

This is the CPU-pattern gate in the pattern of Divya R1–R3: it
exercises the production scheduling policy deterministically. The
GPU mixed-load evidence for chunk sizing already exists (F16-095,
above); no new GPU leg was run by this slice. Wiring decisions the
gate informs — e.g. other runners' profile pass widths — remain
follow-on slices.
