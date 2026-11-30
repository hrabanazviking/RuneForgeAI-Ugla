# Aesir × Gufo Cross-Audit — research record (Gufo fork copy)

**Twin:** this study also lives in the Project Aesir repo
(`hrabanazviking/RuneForgeAI-Project-Aesir`) at
`docs/aesir-gufo-cross-audit/`, branch `yrsa/aesir-gufo-audit`. The four
study documents are identical in both copies; only this README's header
differs.

Commissioned by Volmarr Wyrd, 2026-11-29. A read-only study: no code in
either engine was changed. It inventories Project Aesir's proven assets,
maps Gufo's actual surface, and ends in an ordered transfer roadmap.

**Headline answer:** Aesir code cannot merge into Gufo literally (Mojo
does not compile into C++20/HIP, and Gufo's extension law forbids it) —
but Aesir's *designs, corpora, and methodology* can, and three transfers
are worth a future crew's time: GPU routes for the low-bit IQ formats
Gufo currently rejects (T1), Aesir's quant-fidelity corpus as grading
fixtures (T2), and its divergence-court discipline (T4). Piece 04 is the
actionable document.

## Contents

- `01-aesir-asset-inventory.md` — Aesir's proven assets with evidence
  (quant surface, GEMM paths, grading methodology, corpora), read at
  Aesir `origin/main` `3822d595` in the canonical clone.
- `02-gufo-surface-map.md` — Gufo's surface at file level (roster,
  per-layer quant coverage with the per-format IQ verdict table,
  dequant strategy, grading machinery, thin places), from upstream
  v0.34.0 + the house deep-study dossiers + fork refs.
- `03-gap-analysis.md` — one row per capability: who is ahead, with
  both sides' evidence, plus named unknowns and the measurements that
  settle them.
- `04-transfer-roadmap.md` — candidate transplants in priority order,
  each with its Gufo-law shape and quality-contract proof gate, and an
  explicit do-not-transplant list.
