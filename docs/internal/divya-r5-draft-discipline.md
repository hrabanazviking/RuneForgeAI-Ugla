# Divya R5 — MTP draft discipline, then dynamic-tree verification

> The speculative-decoding variants evaluated in this slice were selected from the Speculative pillar of Divya Chukkapalli's (@divya0795) *Distributed LLM Serving* taxonomy (distributed-llm-serving-companion), which catalogues the draft–target, tree, and dynamic-draft designs compared here.

Original inventors: dynamic draft trees are **EAGLE-2**'s design (Li et al.), building on **EAGLE**'s feature-level drafting; **Medusa** (Cai et al.) is the multi-head alternative; tree speculation in general follows
**SpecInfer** (Miao et al.). MTP is the target model's own multi-token
prediction. The credit above covers the research synthesis the variants
were selected from; it does not replace inventor credit and never claims
Divya wrote or endorsed Ugla code.

## What already existed at base main 6ee815ad (build only the gap)

- **Draft-length tuning — done by F16-103.** Caps 1..5 swept against the
  incumbent (provider cap 15, calibrated policy) on the 26B-A4B Q8_0 +
  resident MTP fixture: creative optimal N=2 on a plateau (spread
  <=1.3% for N>=2), code still rising at N=5 with the incumbent better,
  factual optimal N=4 with the incumbent tied (+2.0%). Verdict filed in
  DRAFT_LENGTH.md: the serve default already matches or beats every
  swept cap; no default change. R5 does not re-sweep it.
- **Depth discipline — done by F16-104.** Per-position acceptance to
  depth 4 per class (DEPTH_CURVE.md); the claimed position-2 collapse
  refuted (weakest cell 62.0%).
- **MTP precision assertion — done in production by F16-102**, inside
  the gemma4 extension: filed-side check against the admitted embedding
  set in weights.cpp, resident-side equality in engine.cpp, the silent
  Q8_0 -> Q4_K repack removed, exercised by the GPU-labelled
  `gemma4.mtp_precision` test (a Q5_0-filed packed-head artifact fails
  the load loudly). It had no CPU-preset form and no form outside that
  extension.
- **Draft policies — exist.** gemma4's CalibratedChain
  (extensions/gemma4/draft_policy.hpp, CPU-tested in the extension
  battery) and the core verifier's rolling-acceptance adaptation
  (src/core/speculative, HIP-gated).
- **Dynamic trees — absent.** No EAGLE/EAGLE-2/Medusa draft head exists
  for any rung (the model trees hold only the models' own MTP GGUFs),
  and no tree verification exists in the engine; the sampled sibling
  mechanism verifies one rank-2 alternative per step, not a tree.

## What this slice adds (src/speculative, library gufo_draft)

A standalone CPU gate in the R1-R4 pattern — `draft_discipline.hpp/cpp`,
ctest `draft_discipline_test` + `draft_boundary_test` (labels
`cpu;speculative`) — carrying four standing checks:

1. **The precision assertion as a CPU gate** over the same admitted set
   (F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K): filed must be admitted and
   resident must equal filed, with the F16-102 failure shapes (packed
   Q5_0 head; silent Q8_0 -> Q4_K repack) as pinned cases.
2. **Draft-length discipline over the measured depth curves**: a chain
   evaluator priced with the production cost tables (draft_policy.cpp,
   26B-A4B experts at depth 0: 1.25 ms/draft step; verify 18.3..46.0 ms
   for 1..16 rows) reproduces F16-103's verdicts from F16-104's curves
   (creative plateau caps 2-3, code rising through cap 5, factual caps
   4-5 tied) — the cheap half of R5, as a regression gate instead of a
   one-off sweep.
3. **The dynamic-tree question in break-even form** (section below).
4. **Near-tie characterisation**: a speculative-vs-AR greedy delta is a
   characterised near-tie flip iff the AR top-2 margin at the fork token
   is within 0.05 nats — the band that contains the campaign's WS3
   precedent (0.0292 nats, F16-045-C leg C1); anything wider is an
   unexplained delta the gate refuses.

## Dynamic-tree verdict: NOT JUSTIFIED (and, for EAGLE-2 form, blocked by trained-head cost)

The evaluator prices an EAGLE-2-style tree of depth 4 with a 15-node
budget (the widest tree the 16-row graph-staging ceiling, F16-109,
admits beside the target's own row) against the incumbent chain at the
same depth, and solves for the per-sibling acceptance a tree would need:

| Class | Chain cap 4 | Perfect-sibling tree | Required sibling acceptance |
|---|---|---|---|
| creative | 77.34 t/s | 100.81 t/s | ~0.296 |
| code | 126.77 t/s | 100.81 t/s | 1.0 — never pays |
| factual | 119.63 t/s | 100.81 t/s | 1.0 — never pays |

(Modelled t/s from the section-2 evaluator; the perfect-sibling tree
emits exactly 5 tokens per cycle on every class, so its t/s is one
number.) For code and factual, chain acceptance is already so high that
the wider verify forward costs more than rescued tokens can repay at
any sibling quality. For creative, a tree pays only if the drafter's
rank-2+ candidates accept at ~30% after a rank-1 rejection — a quantity
no Ugla fixture has measured, and the one adjacent measurement
(F16-107: extra non-chain proposals via combined drafting) moved
nothing beyond +-0.6% noise. In EAGLE-2's design that sibling quality
comes from a **trained feature-level draft head**; no such head exists
for the 26B-A4B or E4B rungs, and training one is a cost that must be
stated before scheduling, not after — it is not scheduled here. The
Medusa variant has the same blocker (trained multi-heads). The cheap
half of R5 therefore banks with this verdict, and the tree half is not
built.

## GPU leg

None run: this is the CPU-pattern gate over the production cost tables
and banked acceptance curves, and the shared GPU flock was held by
other roads for the whole slice. The GPU evidence the gate rests on
already exists in the campaign record (F16-101..F16-114).
