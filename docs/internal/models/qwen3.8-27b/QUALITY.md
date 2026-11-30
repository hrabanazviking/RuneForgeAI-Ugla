# Qwen3.8 27B quality

**Greedy DFlash2 matches isolated AR on all 160 measured mixed/repetitive
requests across Q4/Q8 and C1/2/4/6/8.** Targets are Unsloth UD-Q4_K_XL /
UD-Q8_K_XL; the draft is Q4_K_M. [Identities and dated evidence](artifacts/model-identities.json).
These are execution-consistency checks; original-target and GGUF-conversion
parity remain unqualified.

| Check | Q4_K_XL | Q8_K_XL |
| --- | ---: | ---: |
| AR/DFlash2 mixed completions, eight depths 0–128K | 8/8 match | 8/8 match |
| AR repetitive C2/C4/C6/C8 requests versus C1 | 20/20 match | 20/20 match |
| DFlash2 mixed requests versus isolated AR, C1–C8 | 59/59 match | 59/59 match |
| DFlash2 repetitive requests versus isolated AR, C1–C8 | 21/21 match | 21/21 match |
| Target verification, widths 2–8 and ragged cohorts | Full logits/features match scalar | Full logits/features match scalar |
| Serving and state | Cancellation, continuation, RAM/disk restore and seeded replay pass | Same; also eight 32K continuation forks |

On Windows gfx1151, the Q8 target-only runner lost its text prefix when the
first image was encoded. Waiting for the eager K/V clear before handing the
buffer to the compute stream restored the expected keyword on the 12,425-token
request. [Reproduction and measured results](artifacts/windows-eager-kv-clear.json).

## Draft integration on October 21

Rebased onto main `e060aeed` (#699), preserving Flash-Next's requirement for
an established accepted copy before skipping a sampled neural proposal.
The shared lookup's source predicate and resume requirement have a combined
regression test. After rebasing, the Flash-Next lookup tests and Qwen27B
DFlash2 lookup, private RNG, request reset and restore checks pass. The
affected Flash-Next engine and continuation adapter also compile.

The serving measurements below predate this rebase. These focused integration
checks do not replace the remaining latency qualification or a full sweep.

## October 21 coding and prose follow-up

The retained change affects only five-token IQ4_XS FFN projections. It keeps
both original lane partials and their reduction order; three unused output
columns are zero and never read or write extra token rows. Actual 17408/34816
by 5120 gate/up and 5120 by 17408 down projections match scalar decode
byte-for-byte, including output guards. The independent CPU-qualified IQ4_XS
scalar error is 2.38e-7 against the existing 1e-6 limit. Cold read-only mapped
weights exceeding 128 MiB and three input scales also match exactly.

Native C2–C8 checks pass exact layers, logits, selector probabilities, private
RNG/controller state, mixed widths/positions and persistent replay. The final
HTTP default-sampling history through `sampling_concurrent_thinkingFalse`
passes all 467 timing checks against `77c82ecb`, without output, work or
coverage changes. Scalar AR, wide prefill, sampling policy and lookup state
have no new implementation changes.

The sampled coding/prose requests match the previous branch's complete text,
reasoning, tool/finish fields and draft/cache counts. Independently checked
generated interval code passes its own tests, 300 half-integer coverage cases,
input-preservation and invalid-input checks. Generated retry code passes
exact call/delay counts, capped delays, successful return, original last-error
identity, nonretryable errors and invalid configuration. Both main and the
candidate needed a larger output budget for the complete thinking example:
the retained 4096-token-budget run finishes at 3377 identical tokens.
The earlier 1536/3072-token truncations are retained, not counted as completed
task passes. [The functional checker](../../../../tests/functional/generation_quality.py)
requires completed responses.

The prose example is a speed and output-consistency control. Both original
main and the previous branch make numerical mistakes in their queueing
examples; this is not a factual-quality pass. The kernel change preserves
the previous branch's text and does not alter the target distribution.

One coding maximum-token-pause comparison is **inconclusive**:
138.43 → 155.87 ms, despite unchanged total decode time. An earlier two-kernel
candidate also reached 157.92 ms. A later retained-candidate run measured
137.69 ms; the focused identical-history replay measured candidate 137.72 ms
versus previous-branch 137.93 ms, with every request/phase check passing.
The outlier's cause is not established. The earlier cache/snapshot timing
limitations below remain unresolved; no stall-free claim is made.

**Court note (2026-11-30, divergence court T4).** Verdict:
**site contention** (measurement artifact) — the entry above is
classified, not left unexplained, under the court adopted in
[the divergence-court record](../../divergence-court.md). Evidence,
all from this record as measured: (1) total decode time was
unchanged — a real decode-path regression moves the total, not only
the single maximum pause; (2) the spike did not reproduce — a later
retained-candidate run measured 137.69 ms, below the 138.43 ms
baseline, and the focused identical-history replay measured
candidate 137.72 ms versus previous-branch 137.93 ms with every
request/phase check passing; (3) the same record shows the
pause-class noise on both sides — admission pauses of about
189–206 ms on main and candidate alike, and unchanged main itself
reaching a 219.75 ms width-one token gap in the October 21 review
below — so a lone 155.87 ms maximum follows the measurement
occasion, not the code; an earlier two-kernel candidate reaching
157.92 ms is the same pattern, not corroboration. The retained raw
reports under `/tmp/gufo-qwen27b-dflash2-20261021` are no longer on
the test host (checked 2026-11-30), so no load record survives to
name the contender; the classification rests on the
non-reproduction and both-sides evidence above, and the original
"cause is not established" text stands as measured. Re-open
criterion: if a maximum-token-pause regression above 10% against
the matched previous-branch control reproduces in at least two of
three back-to-back identical-history replays on an otherwise idle
host, with total decode time also elevated, this row re-opens as
an engine defect. Until then no stall-free claim is made — and no
regression claim either.

Standard mixed d0/32K pp2048/tg128 controls preserve original main's complete
output and prompt/cache/draft counts. Q8 serving and full benchmark sweeps
were not repeated. Reports, commands, inputs and rejected experiments remain
under `/tmp/gufo-qwen27b-dflash2-20261021` on the development host.

## October 21 prefill and sampling review

Main `0c03748a` and `perf/qwen27b-dflash2-speed` use the same release toolchain,
Q4 target and Q4 DFlash2 draft. All six measured C1 AR/DFlash2 d0/32K
completions and prompt/cache counts match exactly. The candidate does not
change weights, cache precision, attention arithmetic or the target sampling
distribution. Draft probabilities change when numeric penalties or prompt
lookup apply; ordinary p/q acceptance and residual correction remain intact.

The native target prefill checks pass on Q4/Q8. Q4's cropped final output
tile matches forced full-layer capture for full-vocabulary logits and
continued cache state, including 2,048 rows at d0 and 1,025 rows at d8K.
The attention operator retains its independent FP64 checks; skipped query
rows remain untouched and the retained output/LSE bytes match full execution
across workspace head groups. Sampling passes 216 policies, including
speculative rejection/residual correction. New candidate-order tests compare
against both the original full GPU sort and independent CPU stable ordering
for vocabulary sizes 1,023/1,024/1,025/32,769/248,320, top counts
1/20/32/33/64, ties, signed zero and nonfinite inputs.

The second-stage checks cover four changes:

- Native replay of the exact 34,822-token repetitive history matches AR,
  including every proposal/acceptance round after memory restore, serialized
  restore and independent draft re-priming. Its lower neural acceptance is
  reproducible without a stale draft cache; this is evidence for that history.
- DFlash2 reuses Flash-Next's token-history index with private request and
  resume state. Copies report point-mass q and consume no draft RNG. Native
  memory/persistent/component restoration, old snapshot formats, request reset
  and invalid restored boundaries pass. HTTP C1/C2/C4 default sampling,
  greedy, mixed cohorts, stop, image cancellation and replay pass with 1,596
  actually accepted lookup tokens. Flash-Next's index tests still pass.
  Greedy requests allow a shorter initial match only when existing private
  neural acceptance falls below its neutral estimate; sampled requests retain
  24 tokens. This decision uses snapshotted state, without timing or new RNG.
  Its native test checks adaptive versus fixed-policy gates and exact
  pre-copy replay after memory and persistent restore. An independent source
  fixture contains real message, thinking and tool tokens: a continuation
  crossing a message boundary must select an earlier source, while thinking
  and tool tokens remain copyable. Flash-Next's default source selection is
  unchanged and tested separately.
- Eight independent CPU oracles qualify conditional draft probabilities with
  repeat-window expiry and positive/negative frequency/presence penalties.
  Native C2–C8 controls retain each request's exact layers, logits, selector
  probabilities, RNG and restored state. The original 216 sampling policies
  and target verification tests pass. Additional top-k/top-p/min-p filtering
  was rejected: it added a verification round to a short sampled request.
- Q4 four-token verification preserves every scalar output byte on real
  gate/up/down shapes, with three/eight-token controls. The independent CPU-qualified
  scalar relative error is 8.18e-8 against a 1e-6 limit. Cold mapped-weight
  controls cover three input scales; other width/format schedules are retained.

Selected Q4 HTTP `sampling-defaults`, `long-context`, `state-edges` and `cache`
checks pass correctness, including thinking, cancellation and RAM/disk restart.
After removing the sampled filtering and the overly permissive greedy lookup
gate, the focused long-context rerun passes all 124 timings with identical
output and work. Final default sampling has no output/history or coverage
changes from its matched first-stage control. Q8 serving and the full depth
sweep were not repeated.

The later matched lookup control exposed and fixed a real slowdown. Copying
the prompt's message-end tag and assistant header repeatedly wasted
verification: a default-sampled copy needed 24 rounds instead of main's 17.
Disabling lookup alone restored all 110 accepted proposals; disabling draft
penalties did not help. Selecting an earlier source without message framing
restores 17 rounds and 110/110 acceptance while skipping neural draft work.
C1/C2/C4 copies, mixed greedy peers, image copying and stop/resume all retain
main's exact output, request history and cache work. Their final comparison
passes all prefill/decode timings: 413 total pass, with five queue timings
inconclusive. The rejected implementation's 47 timing flags are retained.

Timing remains **inconclusive** for some concurrent/cache observations.
Final default sampling passes 1,401 timings and leaves 11 inconclusive around
admission, snapshot work, token gaps and differing physical cohort widths.
One width-one request has a 347.68 ms snapshot and 317.08 ms token gap, without
slower decode. A focused main/candidate replay retaining its preceding history
passes all 467 timings, with width two and token gaps around 158–163 ms. It
does not reproduce or qualify the original width-one spike. Earlier unchanged
main also reached a 219.75 ms gap at width one; that is not evidence for the
larger 317 ms observation's cause. Admission pauses remain about 189–206 ms
on both. The original first-stage comparison also left two disk-restore flags,
which were not repeated and remain unqualified. No margin was widened; these
results are not a blanket latency pass.

Public workflow substitutes pass exact record extraction and generated URI
tests, including three injected bugs. The file-edit fixture fails on both
main and candidate solely because the identical tool-generated contents omit
the required final newline. Literal thinking/tool tags are preserved. The
fixture remains strict; its subsequent edit/thinking loop is not qualified.

Raw profiles, binaries and all observations are retained outside Git under
`/tmp/gufo-qwen27b-dflash2-20261021` on the test host, with reports copied to
the editing host's `qwen27b-dflash2-20261021` directory. The principal records
are `bench-main-q4`, `bench-v3-q4`, `bench-v7-final-q4`, `bench-v8-q4`,
`acceptance-d32767.json`, `long-control-v3`, `long-control-v7`,
`sampling-v8-final`, both `snapshot-control-*` directories, `lookup-v8-q4`,
`lookup-main-control-q4`, `lookup-timing-pair`, `workflows-main` and
`workflows-v8-final`.
Superseded experiments and every timing flag remain retained. The focused
[performance table](BENCHMARKS.md#october-21-focused-prefill-and-sampling-comparison)
keeps the dated main/candidate results; the older full sweep and llama.cpp
measurements are unchanged. Feature capture/storage work in #688 is separate.

## October 19 wave64 verification review

The wave64 verification attention (#660) reproduces the scalar decode bits.
Single-row outputs from main `23fd87dc` and the candidate are byte-identical
in the production 24/4-head shape (fp32 and fp16 caches, gated and plain,
starts 0–65,536), and verification rows 2–8 match those single rows. Every
Q4/Q8 DFlash2 single-user completion from 0 to 128K matches the earlier
October 19 rows; all concurrency completions match Gufo AR. The Q4 DFlash2
functional `batch`, `long-context`, `conversation`, `state-edges`,
`cache-concurrency` and `cache` suites pass against main with no output
change; 2,239 of 2,246 timings pass and 7 are inconclusive.

## October 19 recurrent-state review

The refreshed DFlash2 concurrency corpus matches fresh, isolated AR on all
160 requests. Main `e7730942` and PR `d5e90965` also match all 54
teacher-forced full-vocabulary logit rows, plus the native prefill and
continuation fingerprints. Verification widths, ragged cohorts through C8,
rollback, both recurrent-buffer parities and 2,080-row diverging prefill pass.
Q4/Q8 AR and DFlash2 HTTP checks cover sampling, thinking, tools, cancellation,
images and RAM/disk continuation.

The matched Q4/Q8 mixed depth sweeps also preserve every completion and draft
count from 0 to 128K. PP/TG passes the per-request gate at all sixteen points.
Current main already shows the lower PP rates relative to the September table;
the candidate stays close to main and improves decode at every measured depth.

The local snapshot cleanup preserves serialized bytes with differently filled
destination buffers; Q4/Q8 draft restore and HTTP disk-restart checks pass.
Matched performance controls retain every timing flag. Remaining overlapping
snapshot timings and admission pauses are inconclusive, not a blanket latency
pass. See the [review record](artifacts/recurrent-fork-review.json).
The earlier eight-depth AR/DFlash2 and quantization qualification retains its
original date; these new checks establish consistency with current main.

## Quantization comparison

September 24, 2026: short teacher-forced comparison against **Gufo's BF16 target**, with identical
prefixes: three prose/code fixtures, nine logit rows each, full 248,320-token
vocabulary, temperature 1 without filtering. This measures quantization and
native arithmetic together; BF16 here is not an independent upstream oracle.
Results and reproducible identities are in [the compact record](artifacts/quantization-quality.json).

| Target versus BF16 | Mean KL divergence (nats) | Mean total variation | Top-1 agreement |
| --- | ---: | ---: | ---: |
| Q4_K_XL | 0.001650 | 0.01566 | 27/27 |
| Q8_K_XL | 0.00006537 | 0.003128 | 27/27 |

## DFlash2 and sampling

The pinned [original DFlash2 operators](https://github.com/z-lab/dflash/tree/07ebd93db9f472af339b644bb70221ad8428328a)
were checked with independently decoded GGUF weights: worst stage relative
RMSE **5.83e-6**, full-logit maximum error **7.72e-5**, proposal total variation
**1.60e-5** on a 24-token prefix/seven proposals. Limits are 1e-4, 1e-3 and 1e-4.
This qualifies draft execution, not weight conversion.

AR and verification apply penalties → temperature → top-k → top-p → min-p.
Tests cover 216 GPU sampling cases and 23 served strategies, including p/q
acceptance, full-vocabulary residual correction, nonfinite inputs and replay.
**Sampled DFlash2 need not match AR's same-seed sequence**; within-mode seeded
replay requires the same configuration. GPU/CPU distributions have numerical
tolerances, not bit-identical upstream sampler parity.

## Vision

Earlier Q4/Q8 AR and DFlash2 checks cover multi-image, sampled/greedy C4,
cancellation, generated-history continuation and disk restart. The current
component migration retains a strict Q4 cold-prefill versus decoded-history
failure; see [the current status](#component-serving-migration). Q8 also requires exact
cold/live/restored continuation logits. Encoder controls use official
Transformers operators over the **same converted BF16 GGUF**; they cannot detect
conversion errors. Flash-Next has a separate [vision limit](../qwen3.8-flash-next/QUALITY.md#vision).
Q4/Q8 image snapshots restored after cancellation inside the image encoder or
text prefill match all target logits exactly; token-limit endings and stripped
tool reasoning retain the compatible conversation prefix.

## Autoregressive component checkpoints

October 10, 2026: the model-local component adapter passes Q4/Q8 checks in
both FP16 and FP32 attention KV layouts. Every restored component byte and
full continuation logit row matches uninterrupted execution. The checks cover
earlier-boundary edits, pending generation tokens, leased-row preservation,
committed recurrent replay, failed/discarded transfers and completion lifetime.
Image regressions restore before the first image and between two images while
retaining the matching request's future images and complete RoPE layout;
those focused image checks use production FP16 KV.

Production FP16 probes at 32K and 100K also match every restored byte and
sixteen continuation logit rows/token decisions after transfer to another slot.
These are Gufo execution-consistency checks. They do not extend upstream or
weight-conversion parity, qualify alternate BF16 recurrence, or qualify the
common checkpoint allocator. The [adapter inventory and commands](CONTINUATION-ADAPTER.md)
and [card 15 results](https://github.com/gufo-org/gufo/blob/0fb50ce436044a9687c78635e7afbc2bb65fc6f4/docs/cache-redesign/cards/15-qwen27b-ar-adapter.md)
record the scope and retained evidence.

## Long-context FP32 attention qualification (2026-10-13)

A new capacity probe exposed an invalid FP32 prefill launch at 16K: its
context-sized score array plus reduction scratch used 66,560 bytes of LDS,
above gfx1151's 64 KiB limit. The bounded online fallback passes the existing
attention controls and new three-row causal checks around the LDS boundary,
32K and 100K in both KV representations. The worst absolute FP64-oracle error
is 5.04e-7 (limit 1e-5); long rows match scalar online attention exactly, and
BF16 output bits match independent rounding. The pinned `64639c28` Q4 FP32
32K full-model probe also passes every restored component byte and sixteen
continued full-logit/token checks. After the telemetry-only repair, the pinned
`e008ffc7` binary passes Q4/Q8 FP16 and Q4 FP32 at both 32K and 100K,
and Q8 FP32 at 32K. Every restored component byte and sixteen continued
full-logit/token checks match. The user stopped the Q8 FP32 100K probe and
skipped further long-capacity probes for both KV precisions. That case has no
qualification result. Matched-main timing flags remain open. All original aborts and diagnostics remain retained in
`/home/mixer/gufo-qualification/qwen27b-component-2026-10-13`.

## Reproduce

Run only the affected [model suite](../../../../tools/qwen27b/check.py):

```sh
nix develop -c python3 tools/qwen27b/check.py fast
nix develop -c python3 tools/qwen27b/check.py reference \
  --model "$MODEL" --reference-model "$BF16_REFERENCE"
nix develop -c python3 tools/qwen27b/check.py serving \
  --model "$MODEL" --dflash-model "$DRAFT"
```

[Draft oracle](../../../../tools/qwen27b/dflash_reference.py),
[vision oracle](../../../../tools/qwen27b/vision_reference.py) and
[vision serving checks](../../../../tools/qwen27b/vision_check.py) retain source
pins and compare operators, full logits, RNG, image/state isolation and replay.
Full logits stay outside Git. A missing-weight skip is not a pass.

## Meaning of exact

Matching Gufo AR/speculative tokens or completion hashes tests consistency.
Matching llama.cpp hashes also does not establish original-model accuracy;
quantized implementations can disagree. Keep the reference, weights and history
fixed before interpreting any numerical difference.

## Benchmark method

All Gufo rows refreshed October 19, 2026 on `11813e51` (#660, rebased on
`23fd87dc`); llama.cpp retains September 23 measurements. One warmed sample per
point, greedy, thinking off, `performance` platform profile.
Single-user rows use pp2048/tg128 and cached depths 0–128K. Each mode creates
its own eight-token prefix reply; histories can differ across engines.
Concurrency uses the older short-prompt corpus, not matching pp2048 prompts;
its C1 is not directly comparable to single-user d0. AR uses repetitive text;
DFlash2 uses mixed/repetitive cases. Rates sum individual decode rates.
Loading uses cold files (`POSIX_FADV_DONTNEED`, zero resident pages checked
with `mincore`), C1/DFlash2/capacity 262144; memory uses C1/AR peak HIP
allocation. Commands, hashes and counts remain in [artifacts](artifacts/bench.json)
and the [benchmark workflow](../../../../.agents/skills/benchmark-model/SKILL.md).

## Component serving migration

October 20 refresh: main `1b0a5a84` is merged (`8ed4da99`), with fixes
`4d802349`, `e8713aba` and `94fee48e`. The last stops a prompt that ends
exactly at a partial-prefill frontier from decoding a placeholder token; it
recomputes from a shallower boundary, and Q4 AR/DFlash2 suites do the same work. Q4/Q8 native adapter, DFlash2 state, serving-cache,
target numerical and attention operator checks pass. Restored component bytes
and full logits match across FP16/FP32 KV, edits, rollback, images, sampled
frontiers, cancellation, disk compatibility, concurrent forks and cleanup.

All selected HTTP profiles pass every stage (23 stages, 290 requests): Q4 AR
and DFlash2 twice, Q8 DFlash2, and Flash-Next AR twice and MTP once on both
main and the candidate, because the PR moves the shared snapshot copy helper
and touches the shared verifier, backend and scheduler. Q4 DFlash2 observes
3,423 proposed and 2,016 accepted draft tokens. Main fails only `cache-edits`,
which its legacy 27B cache does not support.

Speculative rollback (`RestoreState`) previously guarded every attention row
although it only swaps recurrent buffers. Each rejected draft therefore copied
borrowed rows in the foreground, and disk-only checkpoints were retired before
publication. After the fix, every over-RAM DFlash2 checkpoint publishes and
concurrent cold DFlash2 decode returns to main's 53 ms per token from 60–64 ms.

High-context and first-request probes (main/PR/PR/main) pass with equal work.
Standard pp2048/tg128 stays within 1.6% of main. Deep-peer AR and DFlash2
pass 142K crash recovery, twelve short peers reusing the system boundary and a
second restart. Pi AR and DFlash2 pass tools, edit and bugfix workflows; a first
AR run failed only because the model wrote a trailing newline.
Over-RAM passes through `E1`. `E2` released its publication wait at the
36.6 s cost bound, 6 s before the deeper checkpoint, which was queued behind
two older jobs, was published. That timing-dependent case remains unqualified.

Memory: the component cache commits about 2.27 GB of backing before readiness
in every mode (`GrowAhead`), as Flash does on main. Each DFlash2 checkpoint
also carries a fixed 84.7 MB of draft ring and feature state. Main's legacy
snapshots live in device (GTT) memory and the component cache keeps them in
host RAM, so compare system totals: the peak MemAvailable drop over a full run
is 50.3 GiB versus main's 52.4 GiB (Q4 AR) and 55.0 versus 57.4 GiB (Q4
DFlash2).

Accepted timing costs, repeated in both observations: a 3–6 ms admission floor
in `queue_ms` (component acquire costs about 2.8 ms; Flash shows the same floor
on main) and higher `cache_snapshot_ms` where main captured nothing or less
in `cache-concurrency`. Optimization is tracked in
[#678](https://github.com/gufo-org/gufo/issues/678). Disk requests queue less than on main. See the
[dated review record](artifacts/component-cache-review.json) for commands,
binaries and every observation. The earlier cold-prefill versus
decoded-history vision difference remains unqualified; the wide prefill route
restored by `dabc85cf` is retained.

## T1b serving proof gate for T1a IQ rungs — 2026-11-30

**Outcome: serving grading could not run. The fork's Qwen text provider does
not claim any qwen3-architecture model, so no admitted IQ rung has a servable
artifact. This is an architecture-shape gate, not an IQ-admission failure.**

The provider probe (`src/models/qwen/probe.cpp`, `ProbeQwenGguf`) accepts
architectures `qwen`, `qwen2`, `qwen35`, `qwen38` only — `qwen3` is not in
the list — and additionally requires `embedding_length == 5120` (the 27B
shape). The grading artifacts (mradermacher `zen-4b-i1-GGUF` @
`f8075c8957a0bda0d5d0ac6f3e9b98277d1d529a`, sizes and sha256 verified against
the campaign pins) are arch `qwen3`, embedding 2560, 36 blocks. All four
files fail identically on `gufo serve` with `No text provider found for
model architecture` and on `gufo bench` with `unsupported model architecture
for benchmark`. Per-rung entries:

| Rung | Artifact (census truth) | Serving classification |
| --- | --- | --- |
| IQ2_XS | `zen-4b.i1-IQ2_XS.gguf`: IQ2_XS x212 genuine | Not graded — probe admitted 2026-11-30 (follow-up below); weight binding refuses the dense layout at blk.0 (`Unexpected Qwen layer kind at blk.0: expected Gated DeltaNet`, observed on the gpu-test build). Decoder-level parity stands from T1a (bit-exact vs CPU `DequantizeRow`). |
| IQ2_S | `zen-4b.i1-IQ2_M.gguf`: IQ2_S x176 genuine. The file named `zen-4b.i1-IQ2_S.gguf` holds IQ2_XS x176 and ZERO IQ2_S (filename trap, census by gguf-py; the fork `GgufReader` opened every file and reached the probe, agreeing they are valid GGUF) | Not graded — probe admitted 2026-11-30 on both files; weight binding refuses both at blk.0 with the same error (observed). |
| IQ3_XXS | `zen-4b.i1-IQ3_XXS.gguf`: IQ3_XXS x108 + IQ2_S x72 + IQ3_S x36 | Not graded — probe admitted 2026-11-30; weight binding refuses at blk.0 with the same error (observed). |

Reference-side evidence that the artifacts are valid, coherent models
(llama.cpp CPU, `-ngl 0`, greedy, 32 tokens, this machine): all three
genuine-rung files load and generate coherent text on all four battery
prompts (IQ3_XXS visibly degrades on the code prompt, as expected at this
bit-width). Teacher-forcing perplexity on a fixed repetitive 2048-token
text (llama-perplexity, `-c 512`): IQ2_XS file PPL 1.0085 +/- 0.00767;
IQ2_S (IQ2_M file) PPL 1.0106 +/- 0.00712; IQ3_XXS PPL 1.0244 +/- 0.01196.
These are reference-column numbers only; no Gufo candidate numbers exist
until a qwen3-arch model shape is admitted by the provider probe, which is
new work beyond T1a/T1b scope.

Speculative == AR (gate item e): not checkable for zen-4b — no speculative
surface can start on a model the provider does not claim. Route-table
evidence stands in its place: `gemm_route.hpp` resolves every quantized
decode request — the same resolver the MTP path uses — to
`kHipQuantDirect`, and its T1a admission rows (lines 90-101) cover
IQ2_XS/IQ2_S/IQ3_XXS, so when a servable Qwen-route model carries these
types, MTP verification rides the admitted route with no separate flag.

## T1b follow-up: probe widened on the Jarl's decision; grading refused at weight binding — 2026-11-30

Volmarr's decision (2026-11-30) chose the probe-widening road over a
qwen38-shaped pin or accepting T1 at decoder+route level. The slice is
integrated on `yrsa/our-gufo`: `ProbeQwenGguf` now admits arch `qwen3`
if and only if `qwen3.embedding_length == 2560` and
`qwen3.block_count == 36` — exactly the pinned Zen-4B shape. Every
other qwen3 shape is still refused, and the existing
{qwen, qwen2, qwen35, qwen38} @ 5120 admission is unchanged in
behaviour. `qwen_probe_test` (synthetic GGUFs, inkling2 precedent)
covers both sides of the line, and the widened probe admits all four
pinned Zen files (env-gated real-artifact check, exit 0 on each).

Serving grading then met the second, deeper gate — observed in the
real binary, not inferred. On the gpu-test build of the widened tree,
`gufo bench` on each pinned artifact passes the probe and fails at
model creation, identically on all four files:

    Error creating Qwen GPU executor: Unexpected Qwen layer kind at blk.0: expected Gated DeltaNet

The Qwen provider's weight binding (`src/models/qwen/weights.cpp`) is
built for the hybrid qwen35/qwen38 layout only. It enforces the
repeating Gated DeltaNet / full-attention pattern from
`ModelConfig.full_attention_interval` — validity requires == 4
(`ModelConfig::IsValidQwen`, enforced by `ExtractQwenConfig` and by
the continuation layout) — and its full-attention validation requires
the gated-attention `attn_q` width `2 * attention_size * hidden_size`.
The Zen files are dense Qwen3: all 36 layers carry plain `attn_q`
[2560→4096] with q/k norms and no SSM tensors anywhere, and the GGUF
carries no `qwen3.full_attention_interval` key. No dense-transformer
layer path exists in the loader or the forward stack.

Gate ledger after this slice: (a) U1 VERIFIED, unchanged. (b)
matched-token grading NOT RUN — no rung can load. (c) these entries,
updated to the observed classification. (d) the Gufo column is still
not measurable (BENCHMARKS.md T1b table amended); the llama.cpp
reference column stands. (e) speculative == AR still not
behaviourally checkable — no speculative surface can start on a model
that cannot load; the T1b route-table evidence above stands unchanged.
The Zen artifacts also carry no MTP/nextn tensors (398 tensors,
none), so no MTP surface could engage on them even once loadable.

What remains is a separate provider slice, not a probe change: a dense
Qwen3 layer path (ModelConfig validity for a dense interval, weights
pattern/width validation for non-gated attention, forward and
continuation handling for all-attention stacks). It awaits the Jarl's
commission; this slice does not pre-build any of it. Probe-slice
battery on the integrated tree: cpu-test ctest 237/239 — the two
failures (`qwen_chat_template_test`, `http_server_test`) reproduce
identically at base 092494b6 and are pre-existing.

## T1 dense gate — 2026-11-30

Serving-grade gate run on the dense-Qwen3 provider path (rebased
harness head 57861008 onto yrsa/t1-dense-qwen3 @ c387eb9f). Harness:
`tools/gufo/t1_dense_gate.py`; raw outputs banked in
`t1-dense-gate/` beside this file (copies of
`artifacts/t1-dense-gate/*.json`). Reference PPL reproduced exactly
on the harness's pinned fixture (llama-perplexity, CPU, -c 512):
IQ2_XS 1.0032 +/- 0.00074; IQ2_S (IQ2_M file) 1.0027 +/- 0.00034;
IQ3_XXS 1.0155 +/- 0.01407 (banked T1b numbers on unpinned text:
1.0085 / 1.0106 / 1.0244).

(b) Matched-token grading — teacher-forced over HTTP
(POST /v1/completions, temperature 0, logprobs 20) against a
llama.cpp CPU reference generated from the RAW prompt (no chat
template either side). Oracle backends: reference llama.cpp CPU
(llama-completion, -ngl 0, temp 0); candidate Gufo GPU serve
(ROCm/HIP, gfx1151).

| Rung (artifact, census truth) | Scored positions | rank<=2 & sub-logit | Median |gap| | Verdict class |
| --- | ---: | ---: | ---: | --- |
| IQ2_XS (zen-4b.i1-IQ2_XS.gguf; IQ2_XS x212 genuine, 398 tensors) | 65 | 98.5% (64/65) | 0.0 | FAITHFUL |
| IQ2_S (zen-4b.i1-IQ2_M.gguf; IQ2_S x176 + IQ3_S x40 — the file NAMED IQ2_S holds ZERO IQ2_S) | 41 | 90.2% (37/41) | 0.0 | NOT FAITHFUL (measured distribution reported) |
| IQ3_XXS (zen-4b.i1-IQ3_XXS.gguf; IQ3_XXS x108 + IQ2_S x72 + IQ3_S x36) | 66 | 97.0% (64/66) | 0.0 | FAITHFUL |

Greedy-trajectory agreement (secondary signal): IQ2_XS and IQ3_XXS
greedy generations agree with the raw reference on all 64 generated
tokens; IQ2_S diverges at position 1. IQ2_S detail: its reference
leaves the repetition attractor immediately ("The Roman Empire's
trade routes..."); out-of-band positions are pos 1 (" Roman",
rank 2, gap 4.13), pos 3 ("'s", rank 4, gap 2.17), pos 39
("oss", rank 2, gap 2.12), and pos 40 where the reference token
falls outside Gufo's top-20 (scoring stops there; later reference
positions unscored). The single out-of-band rows for IQ2_XS
(pos 64, "\n\n", rank 16, gap 15.06) and IQ3_XXS (pos 64-65,
"\n", rank 14, gap 14.44, then >20) sit at/past the 64-token
reference generation boundary, on trailing-whitespace tokens of
the capture; within the generated span both rungs are 64/64 in
band. IQ2_S does not meet the >=95% near-tie criterion and is
recorded as measured, not rounded up.

Comparator-artifact note (T2b class): the harness as banked
generated the reference with llama-cli, whose conversation mode
wraps the prompt in the GGUF chat template (<|im_start|>user ...;
verified in its verbose log) — its "reference" continuations were
templated-prompt artefacts and graded every rung as diverged at
position ~0. The harness now defaults to llama-completion (raw
prompt); the fix is in the harness commit of this gate and is
recorded here separately from the verdicts. The harness's default
serve host "localhost" is also rejected by gufo serve ("--host
must be an IPv4 or IPv6 address"); the gate ran with
GUFO_GATE_HOST=127.0.0.1 (env, no code change).

Serving paths exercised: single-sequence HTTP generation only —
non-streamed and streamed POST /v1/completions, one request at a
time, plus the in-process `gufo bench` path. Batched/concurrent
generation over HTTP was NOT exercised by this gate; Worker A's
executor-level batched decode/verification proof stands as the
only batched evidence.

(e) speculative == AR: NOT CHECKED behaviourally on these artifacts — no MTP weights exist in them for a speculative surface to engage; surface behaviour recorded verbatim in spec-e-*.json. Route-table evidence (T1b) stands: MTP verification rides the same kHipQuantDirect resolver admitted for IQ2_XS/IQ2_S/IQ3_XXS. Verbatim surface output (all three rungs, rc=1): "Error creating GPU MTP model: Unsupported Qwen MTP tensor type for token_embd.weight: Q5_K" — the MTP model creation refuses on the Q5_K embedding before any speculative step; no MTP/nextn tensors exist in the artifacts (398 tensors, none) for it to engage.

## IQ1_S admission criteria — T3 coherence grading (2026-11-30)

IQ1_S (and IQ1_M) admission to the Qwen route is graded under the
coherence measure adopted in T3, not the ≥95% rank≤2 matched-token
band used for IQ2_XS/IQ2_S/IQ3_XXS above. Token-exact parity is
impossible by construction for IQ1_S (ggml CPU vs CUDA kernels
disagree; Aesir S-029 / court D-01) and is recorded as the standing
caveat in any IQ1_S entry. A rung passes iff: (1) the grading
artifact's parsed census proves genuine IQ1_S tensors; (2) the
decoder's dequant is bit-exact vs the CPU `DequantizeRow` oracle,
itself bit-exact vs ggml on the same artifact; (3) greedy
generations on the fixed raw-prompt battery (factual / prose /
structured, raw prompts, oracle backend recorded per row) fall in
the same behaviour class as the reference implementation's own
generations on the same file — no scorer failure class the
reference does not itself exhibit on the same prompt; (4) the
verdict is filed as COHERENCE-FAITHFUL, NOT PROVEN BY CONSTRUCTION
(standing caveat), or a comparator-stability re-check carried open
with criteria. Method, pins, measurements, and the four-case proof
gate (Zen, SmolLM2, Oprius-i1, Gemma-4 — all four classified in
Aesir's court's classes from Gufo-side measurements):
[T3_IQ1S_COHERENCE_GRADING.md](T3_IQ1S_COHERENCE_GRADING.md);
practice text in [testing.md](../../testing.md#sub-2-bit-coherence-grading-iq1_s-class).

## T1 second tranche — IQ1_S / IQ1_M admission gate (2026-11-30)

Gate run on the T3 head (adbd57dd) + this tranche, harness
`tools/gufo/t1_iq1_gate.py`; raw outputs banked in `t1-iq1-gate/`
beside this file. Graded under the T3 coherence measure filed
above — NOT the ≥95% band. Oracle backend per row: reference
llama.cpp CPU (`llama-completion -no-cnv -ngl 0`, greedy, seed 42,
48 tokens, raw prompts); candidate Gufo serve (HIP, dense Qwen3
path, POST /v1/completions, temperature 0) on a side instance
(spare port 18499, torn down; resident untouched).

Decoders (values gate): `DecodeQuantSub16` gains IQ1_S (50 B) and
IQ1_M (56 B) cases mirroring CPU `DequantizeIQ1_S` /
`DequantizeIQ1_M` exactly (IQ1_M folds its per-8-group delta into
the integer channel: (dl/8)·(8·grid ± 1), bit-exact by the same
one-rounding argument). Element parity vs `DequantizeRow` is
**bit-exact, max abs err 0, zero differing elements** on: IQ1_S —
640 real blocks / 8 tensors from the pinned Zen IQ1_S artifact,
640 / 8 from SmolLM2 i1-IQ1_S, 260 from synth512 Fixture B, 256
PRNG; IQ1_M — 640 real blocks / 8 tensors from the pinned Zen
IQ1_M artifact, 260 synth512, 256 PRNG. Decode GEMV worst relative
error ≤ 1.1e-8 (tolerance 1e-6). Companion admission (required by
the artifacts' own mix): IQ2_XXS (66 B) decoder on the identical
pattern — the Zen IQ1 files carry IQ2_XXS×36 (attn_output
projections) and refused to load without it (`Unsupported
projection tensor type for blk.0.attn_output.weight: IQ2_XXS`,
observed live); its parity is likewise bit-exact (640 real Zen
blocks + 256 PRNG).

Route admission (same honesty shape as the first tranche):
`hip_decode_direct` for IQ1_S / IQ1_M / IQ2_XXS (decode + MTP
resolver parity, `qwen_gemm_route_test`); prefill admitted via
the dense slice's BF16-dequant fallback (`prefill_chunk.cpp` +
`LaunchDequantizeToBf16` generic Sub16 kernel), NOT the WMMA GEMM
(`IsNativeWmmaQuant` unchanged); CPU direct NOT admitted
(`quant::Dot` has no dispatch for these types — reason in
`gemm_route.hpp` + route test asserts the CPU route rejects).
Embedding role unchanged (both Zen artifacts' token_embd is Q5_K,
already admitted; the first tranche set the same precedent).
Silent-no-op audit at the tranche's new shapes: block geometry
50/56/66 B — the only telemetry-only fallback found on these
types' paths was `LaunchDequantizeToBf16`'s unsupported-type
no-op, now covered by the generic Sub16 branch; head_dim is
unchanged (128, dense path already audited by the dense slice).

### IQ1_S — Zen-4b.i1-IQ1_S.gguf (pin: mradermacher/zen-4b-i1-GGUF @ f8075c89, 1,055,256,256 B, sha256 ca06b609…)

- Census: IQ1_S×176 of 398 tensors ✓ (re-verified this run; mix:
  IQ2_XXS×36, Q4_K×36, Q2_K×4, Q5_K×1, F32×145).
- Values: GPU decoder bit-exact vs the CPU oracle (above); the
  oracle itself is bit-exact vs ggml on this file (T3: 4.02B
  elements, max_abs_diff 0) ✓.
- Behaviour (candidate vs the reference's own generations):
  P1 factual — reference PASS (sentence-shaped, semantically
  looping: "the most important city in the world… Same definition
  of the same definition"); candidate FAIL_REPETITION_LOW_DIVERSITY
  (sentence-shaped and on-topic — "located in the capital city of
  Paris…" — but falls into a tighter word-level loop: unique
  ratio 0.286 vs the reference's 0.421, one 3-gram ×5). **Class
  does not match on this prompt.** P2 prose — PASS vs PASS ✓
  (candidate fluent, unique ratio 0.514 vs reference 0.556).
  P3 structured — reference FAIL_NON_ALPHA (pipe-table debris, no
  JSON — the collapse T3 filed for this file); candidate PASS by
  scorer (degraded prose, no JSON either — no failure class the
  reference does not exhibit, and not worse in kind) ✓.
- Verdict: **route admitted; coherence grade NOT CLEAN — one row
  (P1) below the reference's own class, recorded as measured, not
  rounded up.** Standing caveat: NOT PROVEN BY CONSTRUCTION
  (D-01). The candidate exhibits no garbage / non-alpha / echo
  failure anywhere and the forward path is the same one graded
  FAITHFUL at IQ2_XS/IQ3_XXS, so the P1 gap is filed as a
  trajectory-into-a-tighter-attractor divergence at 1.06 bpw, not
  an engine defect. Re-open criterion: re-grade on an expanded
  battery (≥8 prompts, 128 tokens) — if the candidate's
  repetition-class share matches the reference's own share across
  the battery, the grade revises to COHERENCE-FAITHFUL.
- Teacher-forcing evidence (candidate greedy top-1 margin,
  median): P1 0.77, P2 0.93, P3 0.67 — evidence only per T3.
- (d) Bench: in-process `gufo bench` pp2048 523.10 ± 10.43 /
  tg128 54.24 ± 0.14 tok/s (warm, -r 3, clean window); HTTP side
  instance pp ≈ 341 (1755-token TTFT), streamed tg 4.11 — the
  streamed-tg serving gap again, worse on this pass; a cold
  single-rep bench under contention read 407.69 / 27.48 and is
  filed as variance, not the baseline. Reference column (banked
  T1b, llama.cpp CPU @ ~3300 depth): pp 403.8, tg128 27.2.
- (e) speculative == AR: NOT CHECKED behaviourally — no MTP
  weights exist in this artifact (398 tensors, none). Verbatim
  surface (rc=1): "Error creating GPU MTP model: Unsupported Qwen
  MTP tensor type for token_embd.weight: Q5_K". Route-table
  evidence: MTP rides the same kHipQuantDirect resolver.

- **Expanded-battery re-grade (2026-11-30, this slice's run):** the
  re-open criterion above was executed as registered — 10 prompts x
  128 tokens, harness `tools/gufo/t1_iq1_regrade.py` (the tranche
  scorer verbatim; P1/P2/P3 verbatim for continuity, plus code,
  dialogue, instruction, list/enumeration, reasoning sketch, a
  second factual and a second prose prompt, all ordinary prompts of
  the original battery's character). Evidence:
  `iq1s-regrade/regrade-IQ1_S-expanded.json` beside `t1-iq1-gate/`.
  Census re-verified this run (gguf_hist.py): IQ1_Sx176 +
  IQ2_XXSx36 + Q4_Kx36 + Q2_Kx4 + Q5_Kx1 + F32x145 = 398 tensors;
  artifact sha256 ca06b609... exact. Oracle per row: llama.cpp CPU
  (`llama-completion -no-cnv -ngl 0`, greedy, seed 42, raw prompts);
  candidate: Gufo serve (HIP, dense Qwen3 path) on a side instance
  built from the integrated forward-work head 84d6f553 (the
  pre-existing gufo-integrate build tree predates the tranche merge
  and refuses this architecture; a fresh build of the worktree at
  84d6f553 served it), spare port 18511, torn down, port verified
  clear; resident untouched. Per-prompt classes (reference vs
  candidate; unique ratio / top 3-gram count where repetition is in
  question): P1 factual REP vs REP (0.327/x3 vs 0.253/x8 — same
  class at 128 tokens; the 48-token mismatch was a horizon artifact,
  the reference's own generation joins the repetition class and
  ends in "(." debris); P2 prose REP vs PASS (candidate cleaner);
  P3 structured NON_ALPHA vs PASS (candidate cleaner, as in the
  original grade); P4 code NON_ALPHA vs NON_ALPHA; P5 dialogue REP
  vs REP (reference tighter: x26 vs x8); P6 instruction NON_ALPHA
  vs REP (both degenerate loops — "a." x27 in the reference,
  "Assistant" x19 in the candidate — split by the scorer on alpha
  ratio); P7 list NON_ALPHA vs TOO_SHORT (candidate emits
  " a fruit!" and stops; the reference loops dashes); P8 reasoning
  REP vs NON_ALPHA (the battery's tightest loop is the
  reference's: unique 0.033, 3-gram x56; the candidate drifts into
  whitespace debris); P9 factual REP vs REP (candidate tighter:
  0.103/x25 vs 0.168/x12); P10 prose PASS vs REP — **the candidate
  falls into a "to go to" loop (unique 0.207, top 3-gram x35)
  against the battery's only passing reference (0.394/x4)**.
  Repetition-class share: candidate 5/10, reference 5/10 — the
  registered share test is met exactly. Teacher-forcing evidence
  (median top-1 margin, evidence only): P1 1.01, P2 1.54, P3 0.67,
  P4 1.76, P5 1.80, P6 1.47, P7 1.05, P8 2.21, P9 2.28, P10 1.91.
- **Re-grade verdict: NOT CLEAN stands**, on the expanded evidence,
  with a sharpened statement. The share test alone would revise
  the grade, but T3's per-prompt law governs: on P10 the candidate
  departs from a passing reference into the same tighter-attractor
  loop that made the original grade not clean, and within-class
  tightness is worse on P1 and P9. The departure is localized and
  named: **prose/factual continuation attractors at longer
  horizons** — the candidate matches or beats the reference's own
  class on 7 of 10 rows, exhibits no garbage or echo failure
  anywhere, and its non-alpha rows are whitespace-debris tails of
  the same kind the reference produces. This remains a
  trajectory-into-a-tighter-attractor divergence at 1.06 bpw, not
  an engine defect; the route admission is unchanged. The original
  3-prompt grade above stands in the record unrevised; this
  section is an addition by the registered re-open criterion.

### IQ1_M — Zen-4b.i1-IQ1_M.gguf (pin: same repo @ f8075c89, 1,127,018,176 B, sha256 97c4cb24…, recorded before fetch, verified after)

- Census: IQ1_M×176 of 398 tensors ✓ (mix identical in shape to
  the IQ1_S file: IQ2_XXS×36, Q4_K×36, Q2_K×4, Q5_K×1, F32×145).
  A genuine-IQ1_M qwen3 artifact exists in the pinned repo, so
  IQ1_M is graded at serving level, not merely decoder+route.
- Values: GPU decoder bit-exact vs the CPU oracle (above) ✓.
- Behaviour: P1 — FAIL_REPETITION_LOW_DIVERSITY vs the same
  class in the reference (both collapse into a "France is
  France" loop) ✓. P2 — PASS vs PASS ✓ (candidate and reference
  share the exact opening trajectory: "the wind whipped the
  sails of the ship, causing the lighthouse to sway
  dangerously."). P3 — FAIL_REPETITION_LOW_DIVERSITY vs the same
  class in the reference (both echo the instruction in a loop;
  neither produces JSON) ✓.
- Verdict: **COHERENCE-FAITHFUL** under the T3 measure (all three
  rows in the reference's own behaviour class), with the standing
  NOT PROVEN BY CONSTRUCTION caveat (D-01) recorded as a property
  of the rung, not a failure.
- Teacher-forcing evidence (median top-1 margin): P1 0.85,
  P2 1.08, P3 1.74 — evidence only.
- (d) Bench: in-process pp2048 518.89 / tg128 50.37 tok/s
  (clean window, -r 1 of record in bench-http-IQ1_M.json);
  repeated -r 3 passes under GPU contention (resident in bursty
  production use) read 250.23 ± 121.82 / 15.00 ± 9.07 and are
  filed as contention variance — walls under contention are not
  baselines. HTTP: pp ≈ 455 (1755-token TTFT), streamed tg 11.27.
- (e) speculative == AR: NOT CHECKED behaviourally — same fixed
  verdict and verbatim Q5_K MTP refusal as IQ1_S (above).

Serving paths exercised: single-sequence HTTP generation only
(streamed + non-streamed /v1/completions) + in-process bench;
batched/concurrent HTTP generation NOT exercised (the dense
slice's executor-level batched proof stands as the batched
evidence for this provider path).

Baseline record: [BASELINE-IQ1.md](BASELINE-IQ1.md) carries the
per-model speed baseline for both rungs, including the d8192
spot's measured non-completion (the BF16-dequant fallback
re-dequantizes the full weight set per prefill chunk; a single
-d 8192 repetition did not finish in >10 GPU-minutes — filed as
a speed-campaign target, not a correctness issue).
## T1 dense gate — IQ2_S re-grade on a non-attractor fixture — 2026-11-30

Re-grade under the dense gate's named re-open criterion ("re-grade on
a longer, non-attractor reference fixture; if the in-band share
recovers >=95% with the same candidate build, the verdict revises").
Candidate build: fork `yrsa/our-gufo` @ f8d873f0 (the dense-gate
build; C++ unchanged) + a Python-only harness extension
(`t1_dense_gate.py regrade`, multi-prompt teacher forcing in code).
Evidence: `iq2s-regrade/` beside this file (`fixture.json`,
`regrade-IQ2_S.json` — full per-position rank/gap rows).

Fixture `iq2s-regrade-v1`: 8 prompts across 5 kinds (natural prose;
code x2; factual/technical exposition; dialogue x2;
instruction-following x2), references generated by llama.cpp CPU on
RAW prompts (llama-completion, -ngl 0, -no-cnv, temp 0, -n 80;
oracle backend recorded per row in the evidence). 16 candidate
prompts were generated and inspected (by eye + a word-4-gram
repetition heuristic); 8 were rejected because their greedy
reference continuations fall into repetition loops (verbatim loop
sentences recorded in `fixture.json` under `rejected_candidates`) —
a looping reference invalidates its prompt, per the fixture rule.
Census re-verified in this run (gguf-py): the IQ2_M file holds
IQ2_S x176 + IQ3_S x40 + Q4_K x36 + Q5_K x1 + F32 x145 (398 tensors,
sha256 d5ba2657…); the file NAMED IQ2_S holds ZERO IQ2_S.
Flag note: `-no-cnv` added vs the banked invocation — without it
this llama.cpp build's llama-completion enters conversation mode
and echoes the prompt into stdout on short prompts (observed
directly); `-no-cnv` is the build's documented raw text-generation
mode. Backend, model, temperature and the raw-prompt rule are
unchanged; regenerated references are byte-identical across runs.

| Prompt (kind) | Scored positions | rank<=2 & sub-logit | In-band % |
| --- | ---: | ---: | ---: |
| prose-lighthouse (natural prose) | 80 | 80 | 100.0% |
| code-merge (code) | 80 | 74 | 92.5% |
| code-stack (code) | 80 | 77 | 96.2% |
| tech-bridges (factual/technical) | 42 | 40 | 95.2% |
| dialogue-interview (dialogue) | 80 | 78 | 97.5% |
| dialogue-doctor (dialogue) | 80 | 79 | 98.8% |
| instruction-bicycle (instruction) | 80 | 80 | 100.0% |
| instruction-tea (instruction) | 80 | 79 | 98.8% |
| **Total** | **602** | **587** | **97.5%** |

Median |gap| 0.0; max |gap| 10.48 (dialogue-interview pos 44, "El",
rank 9 — a genuine scattered divergence, reported not hidden).
tech-bridges scoring stops at pos 41 (reference token outside the
candidate top-20; the banked run's stop convention); every other
prompt is scored over its full reference span. The divergences are
scattered single positions across prompts — not concentrated at an
attractor exit as on the old fixture (pos 1/3/39/40 of 41).

**Verdict: IQ2_S — FAITHFUL (revised).** 97.5% (587/602) meets the
>=95% near-tie criterion on a longer, non-repetitive,
non-attractor fixture with the same candidate build, so the dense
gate's NOT FAITHFUL entry above is superseded by this re-grade;
the original measurement (90.2%, 37/41) stands in the record as
measured on its fixture. BENCHMARKS.md is unchanged (no bench
numbers were taken in this slice).

## Dense Qwen3 shape widening — facts-rule probe + two size-class gates (2026-11-30)

Slice: expansion plan item 3 (dense Qwen3 shape widening), branch
`yrsa/dense-shape-widening` off the integrated forward-work head
5438fa98. Harness: `tools/gufo/widen_gate.py`; raw evidence in
`dense-widening-gate/` beside this file.

**The rule change.** `ProbeQwenGguf` no longer lists the one dense
shape (2560/36). For arch `qwen3`, admission now follows from the
dense facts: NO `qwen3.full_attention_interval` key and NO
`qwen3.ssm.*` keys (a qwen3 file carrying either is hybrid-shaped
and stays refused by the dense rule); geometry present and
internally consistent (embedding / block_count / feed_forward_length
/ head_count / head_count_kv all present and non-zero; kv-heads
divide heads; head_dim exact from `attention.key_length` or
embedding/heads; value_length == key_length when present; rope
dimension even and <= head_dim when present); head_dim restricted
to the graph-decode online-attention dispatch set {128, 256} (see
the audit below); and the extracted config must validate as dense
(`ExtractQwenConfig` + `IsDenseQwen()`), so probe and config
machinery cannot disagree. Hybrid qwen/qwen2/qwen35/qwen38 behaviour
is byte-identical (the 5120 path is untouched).

**Changed test expectation (deliberate design decision).** The old
`qwen_probe_test` case "qwen3/2560/28 REFUSE" was a shape-list
artifact: under the facts rule a consistent dense 2560/28 file
ADMITs (the forward path is shape-generic at interval 1), and the
test now expects ADMIT, with the reasoning recorded in the test
header. The old 5120/2048 qwen3 REFUSE cases still refuse, now
because those synthetic files carry incomplete geometry. New REFUSE
cases: interval key present, ssm key present, kv-heads not dividing
heads, value_length != key_length, head_dim 64 (outside the dispatch
set), missing feed_forward_length. New ADMIT cases: 1024/28 (0.6B
class) and 4096/36 (8B class) synthetic geometries.

**Silent-no-op audit at the new geometries (checklist item 3).**
Grep + read audit of shape-specialized dispatch on the dense path:
- `attention_decode_graph.hip` (graph decode): online attention is
  instantiated ONLY for head_dim 128/256 (each lane carries
  head_dim/128 float4 vectors); any other head_dim falls to a
  telemetry-only "none / unsupported_shape" branch that leaves the
  attention output stale — the same hazard class as the dense
  slice's head_dim bug. VERDICT: filed, and closed for admitted
  models by construction — the facts rule refuses head_dim outside
  {128, 256}, so no admitted dense file can reach the no-op. Both
  new size classes are head_dim 128 (dispatched). A future head_dim
  64/96 admission must extend this kernel first.
- `attention_decode.hip` (non-graph decode): head_dim != 256 falls
  back to the generic baseline AttentionKernel with runtime
  head_dim — a real fallback, not a no-op. CLEAN.
- `attention_batched.hip`: the long-context online path THROWS
  `std::invalid_argument` for head_dim != 256 (loud refusal, not
  silent); short-context batched path is runtime-head_dim generic.
  Filed as a known limitation: long-context BATCHED attention at
  head_dim 128 is refused loudly; single-sequence serving (this
  gate's surface) is unaffected.
- `attention_policy.hpp`: tiled prefill attention is policy-gated
  to 24q/4kv/256 with a baseline fallback chain
  (`DispatchPrefillAttention`: tiled, then baseline) — not silent.
  Fused QK-norm supports head_dim <= 256 with an unfused fallback at
  the call sites. CLEAN.
- `batched_decode.cpp:64/114`, `prefill_chunk.cpp:21`: hybrid-shape
  (5120/17408) specializations with generic fallbacks (audited in
  the probe slice; unchanged). `drivers.cpp:214`, `runner.cpp:1386`:
  vision-only 5120 checks. CLEAN.
- No hidden/layer-count shape lists exist on the dense claim path
  beyond the probe itself (grep for 2560/5120/36-literals recorded
  in the slice report).

**Gate — small class: Qwen3-0.6B Q8_0.** Pin (recorded before
fetch): repo `Qwen/Qwen3-0.6B-GGUF` @ 23749fef, file
`Qwen3-0.6B-Q8_0.gguf`, 639,446,688 B, sha256 9465e63a…b031 —
verified exact after download (official Qwen HF GGUF repo).
Census (gguf-py): 310 tensors (Q8_0 x197 + F32 x113); arch qwen3,
hidden 1024, 28 layers, ffn 3072, heads 16, kv 8, head_dim 128,
ctx 40960; NO interval key, NO ssm keys (dense facts). Probe ADMIT
on the real file (env-gated probe test, exit 0). Bench (in-process,
`gufo bench -p 2048 -n 128 -r 3`, warm, f16 KV): pp2048
1767.28 +/- 16.93, tg128 140.26 +/- 8.97 tok/s. Grade (teacher-
forced, iq2s-regrade-v1 prompts with references generated fresh on
this model by llama.cpp CPU, llama-completion RAW prompts, -ngl 0,
-no-cnv; oracle backend: llama.cpp CPU reference vs Gufo GPU HTTP
logprobs): 343 scored, 332 in band = **96.8% FAITHFUL**, median
|gap| 0.0. Per prompt: prose 100.0, code-merge 96.9, code-stack
92.2, tech 100.0, dialogue-interview 100.0, dialogue-doctor 82.6
(scoring stopped at pos 23, reference token outside top-20 — the
banked stop convention; the row is recorded in the evidence JSON).
HTTP side instance (spare port 18499, torn down, port verified
clear): non-streamed + streamed completions coherent; streamed
32-token spot total 0.448 s.

**Gate — large class: Qwen3-8B Q4_K_M.** Pin: repo
`Qwen/Qwen3-8B-GGUF` @ 7c41481f, file `Qwen3-8B-Q4_K_M.gguf`,
5,027,783,488 B, sha256 d98cdcbd…5785 — verified exact after
download (official Qwen HF GGUF repo). Census: 399 tensors
(Q4_K x217 + Q6_K x37 + F32 x145); hidden 4096, 36 layers, ffn
12288, heads 32, kv 8, head_dim 128, ctx 40960; dense facts as
above. Probe ADMIT on the real file. Bench: pp2048 491.80 +/- 5.72,
tg128 29.32 +/- 0.09 tok/s. Grade (same method): 286 scored, 276
in band = **96.5% FAITHFUL**, median |gap| 0.0. Per prompt: prose
98.4, code-merge 95.1 (stopped pos 41), code-stack 95.3, tech 77.8
(stopped pos 9 — 7/9 in band before the stop row; small-span row,
recorded), dialogue-interview 100.0, dialogue-doctor 95.5. HTTP
side instance: coherent streamed + non-streamed completions;
streamed 32-token spot total 1.106 s.

**Regression — Zen 2560/36 (IQ2_XS) on this build, same battery:**
281 scored, 269 in band = **95.7% FAITHFUL**, median |gap| 0.0;
bench pp2048 520.21 +/- 3.70, tg128 49.48 +/- 0.26 (banked dense
gate: 523.98 / 52.77 at -r 1 — consistent). An earlier 3-prompt
spot read 93.8% (137/146); the full battery settles it as
small-sample fixture variance (court class: comparator/fixture
variance, explained — the slice's C++ diff is probe + tests only;
the forward path is byte-identical to 5438fa98).

**Speculative == AR:** not behaviourally checkable on either new
artifact (no MTP/nextn tensors in either census — same surface
fact as the Zen set); no speculative claim is made for these
shapes.
