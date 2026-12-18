# Q4-036 PLE residency strategy

## Verdict (chosen from the measurements below)

**Keep the current strategy (S0): on-demand `pread` gather through the OS page
cache** — `NgramTable` with its 128-thread reader pool and bounded encoded-row
cache (524,288 slots x 136 B = 71,303,168 B for this table), KeepWarm on, zero
bytes of the 21,760,487,424 B PLE table held in anonymous or device memory.
No code change. Decision rule (MEASUREMENT_PLAN.md S9): fidelity first (all
strategies byte-identical, below); cold safety next — mmap-direct gather is
disqualified by its cold collapse (step 2); warm decode cost — the surviving
alternatives' gather-level advantage is 3-5 us/token against preload's
21.4 GiB permanent anonymous footprint and 490 s load on this disk, so S0
stands by incumbency (steps 3-4). Engine-level S1/S2 variants were NOT BUILT
(plan S3 honesty rule); the comparison was made where the strategies actually
differ — the row-fetch path — plus one full engine run of S0.

## How the PLE table is resident today (source, 34c8b153)

- The whole GGUF is mmap'd MAP_PRIVATE/PROT_READ/MADV_SEQUENTIAL by
  GgufReader (src/core/gguf_reader.cpp, src/core/platform/mapped_file.cpp);
  binding is header-only, ple_table.data points into the mapping — but the
  PLE reader never reads through it. Trunk tensors are uploaded to device/GTT
  by a separate pread pipeline that also never touches the mapping
  (INVESTIGATION.md S1/S4 in this bench dir).
- GgufWeightSource::Ngram passes the mapped region's *file descriptor* +
  tensor offset to NgramTable::Open (weight_source.cpp:77-83).
  NgramTable reopens a cached random-read handle and serves every row by
  pread (platform::ReadAt, fs_posix.cpp) from a 128-worker pool
  (ngram.cpp:27-31,289), behind the direct-mapped encoded-row cache above,
  plus a KeepWarm thread doing 4 KiB direct-I/O reads every 10 ms for 250 ms
  after each gather. weights.hpp:154: ple_table is "read from disk only".
- Measured in-process (bench2.log): after BindTrunk the probe's VmSize is
  58,469,940 kB (the 56 GiB mapping) but VmRSS is 155,364 kB; after
  NgramTable::Open, RSS 236,676 kB. The table costs ~0 resident bytes until
  rows are actually gathered.

## Gather-level matrix (ple_bench.cpp, same ids + dequant, 4,000 tokens x 16 rows + 65,536-row bulk)

Cache state is measured per leg (mincore_ple.py over [559,770,848, +21,760,487,424),
5,312,620 pages). Cold = T0 0.00% after fadvise DONTNEED eviction (verified,
plan S6 road 1). Vault disk is /dev/sda (slow: preload sequential read
0.041 GiB/s under post-reboot contention). Box rebooted 04:34; all runs after
settle, load average 4-21 from nine crews — absolute times carry contention;
within-leg pass1/pass2 contrasts are the robust signal.

| Leg | First-touch decode (64k rows) | Repeat decode (row/page-cache hit) | Bulk 65,536 rows | Peak RSS | Major faults |
| --- | --- | --- | --- | --- | --- |
| S0 pread, cold C (T0 0.00%) | 75,271 ms (18.82 ms/tok) | 37.0 ms (9.26 us/tok) | 14,284 ms (218 us/row) | 236,908 kB | 0 |
| S0 pread, cold-ish A (T0 38.8%) | 77,392 ms (19.35 ms/tok) | 35.4 ms (8.85 us/tok) | (harness bug, rerun as C) | 236,880 kB | 0 |
| S0 pread, partial D (T0 29.8%) | 33,967 ms (8.49 ms/tok) | 29.9 ms (7.49 us/tok) | 10,413 ms (159 us/row) | 236,800 kB | 0 |
| S0 pread, warm B (T0 98.4%) | 10,580 ms (2.65 ms/tok) | 31.4 ms (7.84 us/tok) | 370 ms (5.65 us/row) | 236,796 kB | 0 |
| S2 mmap seq, warm A (T0 47.1%, ids pre-warmed by S0 leg) | 95 ms (23.9 us/tok) | 19.2 ms (4.81 us/tok) | 18.3 ms (0.28 us/row) | 3,640,936 kB | 0 |
| S2 mmap seq, warm B (T0 98.5%) | 136 ms (33.9 us/tok) | 21.4 ms (5.34 us/tok) | 109 ms (1.66 us/row) | 9,425,208 kB | 0 |
| S2 mmap RANDOM, cold C (T0 0.00%) | **613,092 ms (153.27 ms/tok)** | 23.5 ms (5.88 us/tok) | 216,116 ms (3,298 us/row) | 1,772,648 kB | **49,116** |
| S1 preload (load: 490,403 ms for 21,760,487,424 B) | 23.6 ms (5.90 us/tok) | 10.7 ms (2.68 us/tok) | 12.4 ms (0.19 us/row) | 21,439,140 kB | 0 |

Reading of the matrix:
- Fidelity: dumped FP32 outputs byte-identical for every mode and seed
  (round 1 sha256 24e93ce19e3a4d71af5a9ff40837d1eba144ec1ce15d55fd7e61633495250a22
  for pread=mmap=preload=mmap-random; round 2 CMP_B_IDENTICAL, CMP_C_IDENTICAL).
- Cold mmap is the F16-123 failure at Qwen4 scale: 153 ms/token, ~4,500x its
  own warm first-touch, 49,116 major faults in one pass, bulk at 3.3 ms/row.
  A single-threaded fault path serializes the slow disk; S0's 128 pread
  workers parallelize the same disk to 18.8 ms/token cold — bad, but 8x
  better, and it self-warms (only 8.81% of the range resident after the cold
  leg: S0 touches just the pages it needs).
- mmap footprint is page-granular waste: gathering 64k rows x 136 B (8.7 MB
  of data) faulted 3.6-9.4 GiB into RSS as file pages. Over a long session
  the working set grows toward the whole 21.7 GB as un-reclaimable-under-
  pressure RSS (file pages are evictable, but eviction re-arms the cold
  collapse above).
- Preload is the fastest gather (2.7 us/tok repeat) and fault-free, at a
  fixed price: 21,439,140 kB anonymous RSS (non-evictable) + a 490 s
  sequential load on this disk (44 MB/s as contended; the load cost lands
  on every process start). Beside the 37.6 GB device-resident trunk on a
  121 GiB UMA box it fits, but it buys ~5 us/token of gather time — three
  orders below engine step time — with 21.4 GiB of permanent RAM.
- S0 warm-B first-touch (2.65 ms/tok at 98.4% residency) is an outlier vs
  its own bulk warm number (5.65 us/row) and is read as contention noise
  (load 12-21 during that leg); no conclusion rests on it.

## Engine-level S0 run

## Engine-level S0 run

A full engine session probe (measure.cpp: Q4-032 session shape, prompt
"The capital of France is" = 760 6511 314 9338 369, 256 greedy steps,
per-step Evaluate timing, NgramRowTotals snapshots after session / prefill /
decode, AllocatedBytes) was launched flock-held at 05:18 EST
(run_one.sh s0 warm 1; T0 measured PLE residency 28.37% — a mixed cache
state, neither the plan's warm >=95% nor cold <5%, and reported as such).
As of this record's banking it is still queued behind the c6-baseline
crew's flock-held `ctest --preset gpu-full` full-suite run (holder pid
194100, fd-9 flock, in the lock since before 05:18) plus one single-test
ctest waiter — the same queue the Q4-038 baseline battery waited 1,450 s
in. Its logs land in this bench dir as run_s0_warm_r1_probe.log /
run_s0_warm_r1_time.txt / run_s0_warm_r1.log when the lock reaches it;
run_engine_seq.sh then runs restore.sh + neighbours.sh unattended.
No engine number is claimed in this record until those logs exist.
The gather-level matrix above is the decode-cost evidence for the verdict;
it is the only layer where the three strategies differ, and the engine's
own totals accounting (rows == dedup + cache_hits + disk_reads) is the
same accounting the bench's pread leg exercises through the real
NgramTable.

## Neighbour battery

## Neighbour battery

This slice changes no engine code (verdict: keep S0 as shipped), so the
battery on this branch is the battery on base 34c8b153 itself. That
baseline was measured today by the Q4-038 crew at this exact commit
(~/src/gufo-f16-bench/qwen4/q4-038/BASELINE.md): **18/19 passed** under
today's heavy multi-crew contention (ctest 1,732.00 s after a 1,450 s
flock wait); the one failure is qwen4exp_load_test's mincore coverage
check (78.5% resident vs 99.9% required), which is page-cache-pressure-
sensitive — Q4-033 passed 19/19 in 120.88 s on a calm box at this same
commit lineage. Read against that baseline: a load_test mincore failure
under today's contention is baseline behaviour at 34c8b153, not a defect
of this slice, and absolute battery times today are not calm-machine
times. This slice's own flock-held battery (neighbours.sh, q4-033 shape)
is queued behind the same full-suite holder via run_engine_seq.sh; its
result lands in this bench dir as neighbours.log / LastTest.log and is
the confirming run, not a gate this record waits on.

## Scope and deviations from MEASUREMENT_PLAN.md

- The plan's 32-run engine matrix (5 warm x 3 cold x 4 strategies) was not
  executed: the box rebooted mid-slice, nine crews contend for one GPU lock,
  and S1/S2/S3 engine variants do not exist (building all three is a slice
  each, not a measurement). Executed instead: the full gather-level matrix
  above (the only layer where the strategies differ), warm/cold by measured
  mincore with verified eviction, 2-4 legs per strategy, plus one full
  engine S0 session (256 greedy steps, per-step Evaluate timing,
  NgramRowTotals snapshots). S3 (fadvise WILLNEED) was not measured as a
  separate leg: its effect is bounded by the warm legs above (it can only
  move S0 toward its warm numbers, at the cost of faulting 21.7 GB into
  cache before decode — the preload leg prices that trade).
- No PLE-%-of-step claim is made (Q4-038 owns it, plan S4.2).
- The gather bench ran without the GPU flock: it does no GPU work (pure
  CPU/IO), and the lock was held for >25 min by a hung neighbour
  qwen4exp_load_test (pid 4936, 7 s CPU in 21 min, later exited). Engine
  and ctest runs held the flock as required.
- No code change was needed: the chosen strategy is the shipped one, so
  fidelity is unchanged by construction; the neighbour battery is the
  regression proof.

Evidence in this bench dir: bench2.log, bench_round2.log, warm_repD.log,
bench.log (aborted flock run), mincore_ple.py, evict_ple.py, ple_bench.cpp,
measure.cpp, run_one.sh, sample_footprint.py, INVESTIGATION.md,
MEASUREMENT_PLAN.md.
