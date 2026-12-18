# Q4-037 PLE gather optimisation

On December 18, 2026, the shipping host PLE gather (`NgramTable`,
`src/families/qwen/qwen4exp_model/ngram.cpp`, banked by Q4-033) was optimised with the two
lessons of the fork's Gemma PLE kernel work that transfer to a host reader, and measured
before/after on one harness against the real Heretic table. Fidelity is byte-identical:
every gathered float of every workload compares equal (`cmp`), and the Q4-033 oracle
re-checks the after build at **178 rows / 22,784 floats, 0 mismatches**. Decode-size
gathers (64 rows, cache-resident) run **~2.7x faster** (median 2.88 -> 1.06 us/gather);
warm 8,192-row gathers run ~10% faster with file reads per warm pass down from ~131 to 68;
cold 8,192-row gathers are unchanged within noise (median 0.96 -> 0.98 ms). The full
device-kernel port is scoped out on evidence, below — it is gated on Q4-036's residency
verdict, which has not been taken.

## What was ported, and why

The Gemma PLE work (F16 series, in-tree at `extensions/gemma4/`; deep-dive in this bench
dir's `INVESTIGATION.md` and `KERNEL_NOTES.md`) is a device-resident HIP gather:
`PleGatherPerLayerEmbeddings` in `hip/ple_gather.hip.cpp`, one workgroup per token,
whole-row dequant in registers, formats F16/Q8_0/Q6_K. It is not a drop-in for Qwen4:

- Index space: Gemma gathers 1 row per token id; Qwen4 gathers 16 hashed rows per token
  (`HashNgramRows`, rows up to 160,003,584), produced host-side.
- Residency: Gemma's table (5.64 GB F16) is device-resident from load. Qwen4's table is
  21.76 GB Q8_0, deliberately host-file + OS page cache + a 128 MiB encoded-row cache;
  whether it should become device-resident is Q4-036's question. F16-123 already measured
  an mmap/device-host-pointer gather for Gemma and rejected it (159x slower gathers,
  651,512 major faults / 200k gathers).
- Formats: Qwen4 admits IQ4_NL, Q8_0, BF16; the Gemma kernels cover F16, Q8_0, Q6_K.
  Q8_0 needs no adapter — both sides are `{fp16 d; int8 qs[32]}`, 34 B blocks, and the
  dequant is the same single multiply `d * qs[i]` (KERNEL_NOTES.md sec.0).
- The host road's dedup/cache/counters and the executor's async prefetch machinery
  (PleFetch/PrefetchPle/WaitPle) have no device-side counterpart yet.

So this slice applies the two transferable lessons to the host gather itself:

1. **Whole-row vectorised Q8_0 decode** (F16-020's single-call whole-row dequant shape).
   `DecodeRow` called the scalar `gufo::quant::DequantizeQ8_0` (32 scalar multiplies per
   block); BF16 rows already had an AVX-512 widening path in the same file and Q8_0 had
   none. `DecodeQ8_0Avx2` now decodes a 32-value block as exact int8->int32->float
   converts times one broadcast scale, via `_mm256_mul_ps` — no FMA, no adds — so every
   result is the identical IEEE fp32 product the scalar path computes. Runtime-gated on
   AVX2 with the canonical scalar call as fallback; IQ4_NL and BF16 paths untouched.
2. **One inline cache pass for every gather size** (F16-024's batching lesson: one pass
   over the whole chunk instead of repeated per-chunk work). `StartRead` previously served
   cache hits inline only below `kBatchJobs` (1024 jobs); larger gathers woke the
   128-thread reader pool for every row, resident or not. The pass now runs at any size,
   gated by a residency sample (first 64 jobs; the pass runs when >= 1/4 are resident) so
   an all-miss cold gather does not pay for probing — the sample is a heuristic only, the
   pass re-checks every row through `ReadCached`. An earlier unconditional version cost
   ~12% on cold gathers (1.09 vs 0.96 ms median); the sampled version measures 0.98 ms.

## Harness and timings

`gather.cpp` (this bench dir) opens the Heretic GGUF through `CreateGgufWeightSource` /
`BindTrunk` / `Ngram` and runs three workloads per repetition, 3 repetitions per build,
identical inputs and code path for before (base `34c8b153`) and after:

- sample: the Q4-033 row set (89 requested rows, 86 unique, 3 duplicates, two passes);
- big: 8,192 unique LCG rows over the full table, 5 passes (pass 0 row-cache-cold,
  passes 1-4 warm);
- small: 64 rows x 200 sequential `Read` calls (decode-size).

Every workload dumps all gathered floats. Medians across all passes/repetitions in
`before3.log` / `after4.log`:

| Workload | Before | After | Verdict |
| --- | ---: | ---: | --- |
| small, per gather | 2.88 us | 1.06 us | **2.7x faster** |
| big warm, per pass | 0.72 ms | 0.65 ms | ~10% faster; file reads/pass ~131 -> 68, cache hits 8060 -> 8124 |
| big cold, per pass | 0.96 ms | 0.98 ms | unchanged within noise |

Notes: the first-ever cold pass (cold OS page cache too) took 1,840 ms before; later
"cold" passes are row-cache-cold but page-cache-warm, which is why they sit near 1 ms —
the reader's reads go through the OS cache by design. The box was contended throughout
(nine crews, load 6-21, one reboot at 04:35 EST before any run); repetitions and medians
are the defence, and the small-gather gain is far outside that noise. The harness does
no GPU work and loads no model; its runs were made unflocked after the box flock queue
jammed behind another campaign's 30-minute ctest (see `rep.sh` header) — the neighbour
battery below remained flock-held as required.

## Fidelity

- `cmp` on all three dumps, before vs after: **identical** (`cmp2.log`) — sample
  91,848 B, big 4,227,072 B (8,192 rows), small 33,024 B.
- Independent Python oracle (`oracle.py`, Q4-033's) against the after build's sample
  dump: 178 served rows, 22,784 compared floats, **0 bad rows, 0 bad floats**, PASS
  bitwise FP32 (`cmp2.log`).

## Neighbour battery

The test that covers this slice's file directly, `qwen4exp.ngram` (the Q4-033 reader
gate: decoded values, duplicate requests, cache reuse, counters, invalid arguments,
out-of-range ids, recovery after a failed read), **passes** with the patch applied:
0.52 s, exit 0 (`ngram_test.log`). It was run unflocked inside the nix shell, the same
way Q4-033's `build.sh` runs it.

The full flock-held battery (`neighbours.sh`: `ctest --test-dir build/gpu-test
-R qwen4exp` with `GUFO_QWEN4_GGUF` = Heretic and `GUFO_QWEN4_CORRUPT_DIR` = the Q4-013
fixtures, all 19 test targets built clean, `build_neighbours.log` BUILD_EXIT=0) was
launched at 05:28 EST and is **still queued** behind the box-wide flock jam at the time
of banking: single flock holders ran 30-75 minutes each (a C3 ctest, Q4-038's timing
wrapper, then a C6 `ctest --preset gpu-full` baseline battery), with six or more crews
waiting. Its result lands in this bench dir's `neighbours.log` / `LastTest.log` when
the queue reaches it; the detached script is independent of this banking.

Baseline context for reading that result, per the coordinator's established baseline
(`~/src/gufo-f16-bench/qwen4/q4-038/BASELINE.md`): at this same base commit `34c8b153`
the battery runs **18/19** under today's contention — the one failure is
`qwen4exp_load_test`'s mincore coverage check (78.5% vs 99.9% required), which is
page-cache-pressure-sensitive; Q4-033 passed 19/19 in 120.88 s on a calm box at this
commit. A load_test mincore failure in today's run is therefore the baseline behaviour
under contention, not a defect of this slice, and absolute battery times today are not
calm-machine times.

## Scope held

Changed file: `src/families/qwen/qwen4exp_model/ngram.cpp` only (+65/-3 vs `34c8b153`).
No format admitted before is dropped, no counter semantics change (warm passes report
MORE cache hits because resident rows the pool path lost to busy slots are now served),
no executor or kernel changes. The device-resident gather port remains a named follow-on,
gated on Q4-036's residency verdict; the gather+quantize fusion analogue of F16-096
(Qwen4's next op after the gather is `Quantize`, not Gemma's norm+combine) is a further
follow-on, not part of this slice.

Evidence lives in `~/src/gufo-f16-bench/qwen4/q4-037/`: `CODEX_TASK.md`,
`INVESTIGATION.md`, `KERNEL_NOTES.md`, `gather.cpp`, `before3.log`, `after4.log`,
`cmp2.log`, `build_after.log`, `neighbours.log`, `LastTest.log`.
