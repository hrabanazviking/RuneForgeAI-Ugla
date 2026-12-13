# Divya R6 -- Attention-Aware KV Retention Pilot (SnapKV/H2O class)

> This slice's attention-aware KV retention pilot tests the compression-fidelity axis of Divya Chukkapalli's (@divya0795) *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion), whose evidence matrix classifies the selection-based compression systems evaluated here.

Original inventors, credited alongside (the Divya credit does not
replace inventor credit): **SnapKV** (Li et al. 2024) -- prefill-time
observation-window scoring with pooled cluster selection; **H2O**
(Zhang et al. 2023) -- cumulative heavy-hitter retention;
**PyramidKV** (Cai et al. 2024) -- layer-wise budgets, named but not
piloted here (this pilot grades one aggregated score stream);
**StreamingLLM** (Xiao et al. 2023) -- the attention-sink + rolling
window mandatory set every strategy here carries.

## What already existed, and what this slice adds

Verified at base main 6ee815ad: the campaign already holds a verdict
on KV *quantisation* -- KV q8_0 was rejected on every tested cell
(-12% to -17% speed, output bytes changed). That verdict covers
uniform scalar quantisation of stored KV bytes. It does not cover
attention-aware *selection* (keeping fewer positions at full
fidelity), which no code in the tree implemented: `src/cache/` held
the R1 eviction policy (whole-prefix entries), the R2 radix store,
the R3 UMA placement layer, and checkpoint retention
(`retention.hpp`, capture boundaries) -- none of them selects KV
positions inside a sequence by attention score. This slice builds
only that uncovered part, as a standalone pilot layer in
`src/cache/` (`kv_retention_selection.hpp/.cpp`, in `gufo_cache` --
the R1-R3 home, and the module whose production cache would consume
a retained-position set). No production path calls it yet.

## Mechanism

At prefill time each KV position carries an attention score: the
mass it received from an observation window of late prompt queries,
summed over heads (SnapKV), or accumulated over decode steps (H2O).
A retention budget keeps that many positions at full fidelity and
evicts the rest. Sinks (first 4) and the recent window (last 64) are
mandatory in every strategy. SnapKV ranking uses max-pooled scores
(kernel 5) so clustered importance is selected as clusters; H2O
ranking uses the raw cumulative scores. Two position-blind controls
(uniform stride, recent-only) are graded on the same fixture so the
mechanism's contribution is isolated.

## Gate and grading

`cache_kv_retention_selection_test` (ctest, labels `cpu;cache`) runs
a deterministic synthetic fixture (N = 4096, value_dim = 32;
construction and noise model stated in the test header) and grades
every selection against the full-KV oracle: retained true-weight
mass and relative output error of the renormalised retained
attention output. Adopt criterion, registered in the test header
before the run: a budget is an adopt-candidate only if
retained_mass >= 0.95 AND relative_output_error <= 0.05 under both
attention-aware strategies. Capacity uses MEMORY_BASELINE.md
per-token KV costs (Zen 147,456 B/token; SmolLM2 393,216 B/token);
the decode-speed figures are an Amdahl model over the
CENSUS_F16_DECODE.md depth-2048 attention shares (llama 50.9%,
qwen3 58.2%), not GPU measurements. The measured ladder and the
per-budget verdicts live in the slice record
(DIVYA-R6_RECORD.md in the campaign folder).
