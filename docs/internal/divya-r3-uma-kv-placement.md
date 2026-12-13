# Divya R3 — UMA KV placement and admission [single-node]

> The tiered KV placement and admission design in this slice draws on the placement-tier taxonomy in Divya Chukkapalli's (@divya0795) *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion), adapted from its multi-tier systems to Ugla's unified-memory hardware.

Original inventor systems credited as well: tiered KV placement follows
InfiniGen, CachedAttention and Pensieve (HBM+DRAM tier hierarchies) and
KVDrive's tier-orchestrated placement, all catalogued in the companion
above; the GTT-style admission budget follows the house's own F16-117
GTT budget slice. Divya credit does not replace inventor credit, and
claims neither that Divya wrote nor endorsed Ugla code.

## What this is

A standalone session-KV placement layer (`src/cache/uma_kv_placement.*`,
in `gufo_cache`), in the R1/R2 pattern: it does not modify production
paths. F16-117 already wired a driver-published GTT budget into engine
admission (`gtt_budget.hpp` / `Model::Load`), and F16-118 already
decided physical KV placement (device-local won the scan A/B). What
neither covers is session-level policy within unified memory: which
sessions' KV occupies the hot working-set tier, which cold sessions
demote out of it, promotion on re-access, and admission that refuses
an oversized long-context arrival instead of starving the resident
working set. That policy is this slice.

## Measured occupancy census (every number sourced)

- Per-token KV: Zen/qwen3 147,456 B/token; SmolLM2/llama 393,216
  B/token (F32 KV); gemma4 E4B 57,344 B/token — MEMORY_BASELINE.md
  (F16-009 header arithmetic, trace-evidenced dtypes) and the F16-118
  doc (E4B, from the F16-115 census).
- Measured occupancy: F16-009 amendment proven-load runs measured a
  Zen load dropping MemAvailable by 10.92 / 10.79 GiB at depth 4096
  and 13.67 GiB (median) at depth 32000, vs 2.12 / 6.06 GiB of
  weights+KV arithmetic — ~5.15x at 4096, ~2.26x at 32000. Admission
  charges the conservative 5.15 anchor at every depth.
- Budget: GTT total 107,374,182,400 B (100 GiB) on purpleraider
  (F16-117, driver-published) — the ceiling is GTT, not RAM.
- Promotion cost: demoted KV lives in the same unified memory;
  promotion is priced as a copy at the measured UMA ceiling of
  83.97 GB/s (F16-115 census, 256 MiB H2D). A miss is priced with the
  landed cache's prefill model (R1: tokens x 3005.66/8088 ms); a hot
  hit at its measured 5.92 ms.

## Policy

Hot tier bounded by a hot budget; hot+cold by a total (GTT-style)
budget, both charged in measured-occupancy bytes. Demotion is LRU
except pending-step sessions (agent loops paused on tool calls)
demote only after every non-pending session — R1's workflow-aware
lesson applied to placement. Cold eviction (LRU) happens only when an
admission cannot fit otherwise; a session whose charge alone exceeds
the total budget is refused outright and starves nobody.

## Gate

`tests/cache/uma_kv_placement_test.cpp` (ctest
`cache_uma_kv_placement_test`, labels `cpu;cache`): placement ON vs
OFF A/B on an identical fixture — ON promotes a demoted session back
at ~1.76 ms where OFF (flat LRU, hot-sized budget) evicted it and
pays ~371.57 ms full prefill for a 1,000-token Zen-shaped session;
budgets never exceeded; every served payload byte-identical in both
modes. This is a CPU placement-policy gate in the R1/R2 pattern; no
GPU A/B leg was run (see the slice record for the flock state).
