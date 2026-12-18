# Q4-038 PLE phase gate

On December 18, 2026, the Phase 4 (PLE workstream) evidence was assembled into
the tables below and PLE's contribution to decode step time was measured on the
real Heretic GGUF through the engine. **Headline: PLE costs 5.6% of decode step
time** (median-based; mean-based 8.2%; see the measurement section for method,
raw numbers, and the honest uncertainty). The phase gate itself is **PARTIAL**:
Q4-033 is proven and banked, Q4-036 and Q4-037 records have landed in their
bench dirs, and Q4-034 / Q4-035 are still PENDING — this record does not declare
Phase 4 complete.

Model: `/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf`, sha256
prefix `ea8d843601004875` (this slice's `pleoff.log`). Base: campaign main
`34c8b153`. Machine: purpleraider (gfx1151), which rebooted at ~04:34 EST and
then ran nine crews against one GPU lock and one slow vault disk all morning —
absolute times below are contention times, not calm-machine times (see the
battery baseline row).

## Phase 4 gate table

| Slice | Gate | State | Evidence |
| --- | --- | --- | --- |
| Q4-033 | PLE n-gram reader serves the real 20.48 B-element table; row-content spot oracles pass | **PROVEN, banked to main at `34c8b153`** | 178 rows from 86 distinct IDs; 22,784 FP32 values compared, **0 mismatched rows, 0 mismatched floats** (independent Python Q8_0 oracle, bitwise); battery 19/19 in 120.88 s (calm). `Q4-033_RECORD.md`; bench `q4-033/` (`rows.log`, `oracle.py`, `neighbours.log`) |
| Q4-034 | Engine handling of the blk.1-only `ple_*` + one-entry `ple.layers` arrangement proven by test, or gap named | **PENDING** — at banking time only `record-draft.md` exists in bench `q4-034/`; its verdict section is an unfilled placeholder and its proof runs (a `q4_034_ple_ab` harness) were still queued/running. No `Q4-034_RECORD.md` in the bench dir, in `docs/internal/models/qwen4-35b-a3b/`, or on fork branch `yrsa/q4-034-ple-arrangement` (absent from `git ls-remote`). File-side facts are established by its Wave-1 findings: `ple.layers = [1]`, exactly 6 `blk.1.ple_*` tensors + the shared table, engine gates `Ple()` on `Config::IsPleLayer(il)` | `q4-034/findings-w1-gguf.md`, `findings-w2-loadpath.md`, `findings-w3-forwardpath.md`, `record-draft.md` |
| Q4-035 | PLE projections live in-engine (PLE-on vs PLE-off graded difference; not a silent no-op) | **PENDING** — no record at banking time. In flight: bench `q4-035/` holds a built A/B harness (`ple_ab.cpp`) with an env toggle `GUFO_QWEN4_PLE_OFF` in that crew's tree and run outputs (`run/`, `run2/`, `run_ab.log`); no `Q4-035_RECORD.md` in bench dir or docs, no fork branch | `q4-035/` bench dir listing, 2026-12-18 |
| Q4-036 | PLE residency strategy for the ~21.7 GB table beside the ~37.6 GB resident model | **RECORD LANDED (bench dir), verdict taken** — keep the current strategy (S0: on-demand `pread` gather through the OS page cache, 128-thread reader pool, ~0 resident bytes for the table). Cold mmap-direct gather collapses (153.27 ms/token, 49,116 major faults); preload is fastest per gather (2.68 µs/token repeat) but costs 21,439,140 kB permanent anonymous RSS + a 490 s load. All strategies' gathered outputs byte-identical. Their record's engine-level section and neighbour battery were still marked pending inside the record at read time, and the record was not yet in their worktree's `docs/` | `q4-036/Q4-036_RECORD.md` |
| Q4-037 | PLE gather optimisation (byte-identical) | **RECORD LANDED (bench dir)** — host gather optimised (AVX2 whole-row Q8_0 decode + one inline cache pass): decode-size gathers ~2.7x faster (median 2.88 -> 1.06 µs/gather), warm 8,192-row gathers ~10% faster (file reads per warm pass ~131 -> 68), cold unchanged within noise; outputs byte-identical (`cmp`), and the Q4-033 oracle re-check on the after build again reads **178 rows / 22,784 floats, 0 mismatches**. Not yet in their worktree's `docs/` at banking time | `q4-037/Q4-037_RECORD.md` |
| Q4-038 | This gate: fidelity + bench tables banked; PLE % of decode step time stated | **MEASURED (this record)** — 5.6% median-based, below | `q4-038/timing.log`, `runs/{on,off}_rep0.csv` |

## Fidelity table (carried forward, all on the real Heretic)

| Check | Result | Source |
| --- | --- | --- |
| PLE table row fidelity (Q4-033) | 178 rows, 22,784 FP32 values, 0 mismatches vs independent decoder; ID 160,003,584 correctly rejected | `q4-033/Q4-033_RECORD.md`, `rows.log` |
| Same oracle re-check after Q4-037's gather optimisation | 178 rows / 22,784 floats, 0 mismatches; all workloads byte-identical | `q4-037/Q4-037_RECORD.md` |
| Phase 3 generation fidelity (Q4-032, the baseline Phase 4 builds on) | Greedy 64 tokens coherent; teacher-forced FP32 top-1 agreement 63/64 (98.4375%); 15,892,480 logit pairs finite; RMSE 0.251832504736; full-KL max 0.04604 | `Q4-032_RECORD.md` |
| Residency-strategy fidelity (Q4-036) | pread / mmap / preload gathered FP32 outputs byte-identical (sha256 `24e93ce1…` round 1; `CMP_B_IDENTICAL`, `CMP_C_IDENTICAL` round 2) | `q4-036/Q4-036_RECORD.md` |

## PLE contribution to decode step time — the measurement

**Method (black-box differencing; no per-stage PLE timer exists in the
engine — `TIMING_PLAN.md` in this bench dir inventories the timing surfaces).**
Bench harness `ple_timing.cpp` (Q4-032 `generate.cpp` lineage, bench-only):
load the model, one autoregressive session, prefill the fixed prompt
"The capital of France is" (tokens 760 6511 314 9338 369), 16 untimed warm-up
steps, then 64 timed decode steps, each exactly one `Session::Evaluate`
timed with `std::chrono::steady_clock`, **teacher-forced on the identical
Q4-032 generated token sequence in both arms** (PLE-on/off logits differ, so
free-running arms would decode different tokens and mix trajectory cost into
the difference). No I/O or argmax inside the timed region.

- **PLE-on arm:** the real Heretic as shipped (`ple.layers = [1]`).
- **PLE-off arm:** a reflink copy of the same file
  (`/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0-PLEOFF-q4038.gguf`)
  whose only change is `qwen4exp.ple.layers` emptied (count 1 -> 0, the single
  i32 element removed; the 32-byte header alignment absorbs the 4 bytes, so
  the tensor data start is unchanged — verified by re-inspection:
  `ple.layers = []`, `pleoff_inspect.log`; patcher `make_pleoff.py`). Config
  then leaves `ple_layer = -1`: the engine binds neither the PLE table nor the
  `blk.1.ple_*` tensors and never calls `Ple()`. This is the engine's own
  no-PLE configuration, not an engine code change.
- **Manipulation checks (from `timing.log` counters):** on-arm
  `NgramRowTotals` advanced exactly 16 rows per timed step (after prefill
  rows=80 = 5 tokens x 16 heads; timed window +1,024 rows = 64 x 16;
  8 disk reads/step, the rest cache hits). Off-arm counters stayed **0**
  across prefill, warm-up, and all 64 timed steps. The off state is a real
  off, and the on state really gathers.
- **Execution:** the pair ran inside one `flock ~/src/.gufo-sr-gpu.lock`
  acquisition (`timing.sh`), on-arm first. Model loads took 566 s (on) and
  897 s (off) — the contended vault disk, not the engine, dominates wall
  time today. The sequence was planned for 6 kept rep pairs in ABBA order;
  at ~11-15 min per rep pair under this contention the lead stopped it after
  the first complete pair, so **n = 1 rep pair, 64 steps per arm**. The
  process-level warm-up-rep discard in the plan was therefore dropped; the
  in-process 16-step warm-up was retained in both arms.

**Raw numbers (`timing.log`, `runs/on_rep0.csv`, `runs/off_rep0.csv`):**

| Arm | Mean ms/step | Median ms/step | SD | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| PLE-on | 21.7283 | 20.7773 | 1.9559 | 19.5683 | 24.9141 |
| PLE-off | 19.9506 | 19.6075* | 1.0671 | 19.1050 | 24.8984 |

*Medians as computed by the analysis script (`statistics.median`, mean of the
two middle values; the harness's own sorted-middle print reads 20.9365 /
19.6075). Per-step CSVs are the primary data.

**Result:**

- Median-based: ple_ms = 20.7773 - 19.6075 = **1.17 ms/step**;
  **ple_pct = 5.6%** of the PLE-on step time.
- Mean-based: 1.7777 ms/step; **8.2%**.
- Per-step-index paired differences: median 0.7377 ms/step (**3.6%**),
  mean 1.7777 ms/step.
- Step-level bootstrap (10,000 draws, seed 4038; steps within a rep are
  autocorrelated, so read this as a step-distribution interval, not a
  rep-level one): median-based ple_pct 5.68%, 95% CI **[2.3%, 12.7%]** —
  the interval excludes zero, so PLE's decode cost is distinguishable from
  zero in this data; the point estimate to quote is **~5.6% (median) /
  ~8.2% (mean)**, with the spread above as the honest uncertainty.
- The on-arm's tail is PLE-shaped: 23 of 64 on-steps exceeded 23 ms vs
  3 of 64 off-steps — exposed table-read latency (8 of 16 rows/step still
  came from disk in the timed window) lands on the on-arm's critical path
  on a contended disk. On a calm machine with a warm page cache that tail
  shrinks toward Q4-036's warm gather numbers (repeat gather 7.84 µs/token
  for S0), so 5.6% is a contended-day figure, stated as such.

**Known contamination, stated plainly:** the off-arm is the engine's
`ple_layer = -1` configuration, so the difference also includes everything
else that configuration changes — notably `EnsureRes32` at
`executor_passes.cpp:657` is keyed on `IsPleLayer(il)`, so the PLE layer's
residual-precision forcing disappears with PLE, and the PLE scratch carve
shrinks. The measured difference is therefore "the cost of PLE as this
engine configures it", which is the gate's quantity; Q4-035's dedicated
runtime toggle (`GUFO_QWEN4_PLE_OFF`, in that crew's tree) can refine the
split when it lands, and this row should be revisited then.

**Scope:** single session, batch 1, autoregressive decode, 5-token prompt
growing to 69 tokens, gfx1151, Heretic Q8_0, PLE at exactly one layer
(blk.1). Not batched serving, not speculative decode, not long contexts,
not prefill (PLE-in-prefill is a different quantity; prefill measured
77.6 ms on / 68.1 ms off for the 5-token prompt, single samples, not a
gate number).

## Bench table

| Measurement | Result | Source |
| --- | --- | --- |
| Decode step, PLE-on (this slice) | median 20.78 ms/step (~48 tok/s at these positions, contended) | `q4-038/timing.log` |
| Decode step, PLE-off (this slice) | median 19.61 ms/step | `q4-038/timing.log` |
| PLE gather, warm repeat (Q4-036, S0 shipped strategy) | 7.84 µs/token (31.4 ms per 4,000-token pass) | `q4-036/Q4-036_RECORD.md` |
| PLE gather, cold first-touch (Q4-036, S0) | 18.82 ms/token at 0.00% table residency; 2.65 ms/token at 98.4% | `q4-036/Q4-036_RECORD.md` |
| Gather optimisation (Q4-037) | decode-size gathers 2.88 -> 1.06 µs/gather (~2.7x); warm 8,192-row ~10% faster; cold unchanged | `q4-037/Q4-037_RECORD.md` |
| Neighbour battery baseline at this base (coordinator, today) | **18/19 in 1732.00 s ctest time** under contention; the one failure is `qwen4exp_load_test`'s mincore coverage check (7,215,671/9,187,309 pages ≈ 78.5% resident vs 99.9% required) — page-cache-pressure-sensitive. At this same commit Q4-033 passed **19/19 in 120.88 s** on a calm machine. Slice batteries today must be read against this baseline; absolute times are not calm-machine times | `q4-038/BASELINE.md` |
| Neighbour battery, this slice | **Launched, still queued at banking time** — `neighbours.sh` (exact campaign shape, flock-held ctest) started 06:18 EST and had not acquired the GPU lock when this record was banked (five other crews' flock acquisitions were ahead of it, with waits already at 58-79 min). The battery evidence for this base is therefore the coordinator baseline row above: 18/19 contended today, 19/19 calm at Q4-033, same commit `34c8b153`. When the queued run lands, `neighbours.log` / `LastTest.log` in this bench dir hold its result | `q4-038/neighbours.log`, `q4-038/BASELINE.md` |

## Verdict

Phase 4 is **not closed** by this record. Proven and banked: Q4-033.
Measured and recorded here: the PLE decode-cost percentage the phase gate
asks for (**5.6% median / 8.2% mean of step time**, method and raw numbers
above). Landed in bench dirs but not yet banked to their branches at
banking time: Q4-036 (residency verdict: keep S0) and Q4-037 (gather
optimisation, byte-identical). Still pending, with their proof work in
flight: Q4-034 (arrangement verdict) and Q4-035 (PLE live in-engine) —
when their records land, their rows above should be updated from PENDING
and the phase gate re-stated; nothing in this record invents their
results.

Evidence lives in `~/src/gufo-f16-bench/qwen4/q4-038/`: `CODEX_TASK.md`,
`INVESTIGATION.md`, `TIMING_PLAN.md`, `BASELINE.md`, `ple_timing.cpp` /
`ple_timing.cmake`, `make_pleoff.py`, `pleoff.log`, `pleoff_inspect.log`,
`build.log`, `restore.log`, `timing.sh`, `timing.log`, `runs/`,
`neighbours.log`, `LastTest.log`.
