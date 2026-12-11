# LESSONS.md — Gufo F16 speed + robustness campaign (Ugla)

**Slice:** F16-180 (Phase 11 — lessons capture, the Mythic
Engineering self-improvement plug). **Date:** 2026-12-11 (EST).
**Rule of this document:** every lesson names its evidence
slice(s) and the campaign record file that carries the
evidence. No folklore, no invented numbers — every figure
below was re-read from its record on disk by this crew.
Companion record: `F16-180_RECORD.md` (this folder).

---

## A. gfx1151 / UMA behaviour (5 lessons)

**A1. The honest denominator is a measured pure-read
ceiling, not the spec sheet.** Pure READ on the Z13's UMA
measures **242.2 GB/s — 94.6% of the 256 GB/s theoretical**
figure — and every campaign efficiency claim is stated
against that measured ceiling, not against theory.
*Evidence: F16-001 (roofline), re-issued in
`BASELINE_ROOFLINE.md` (F16-063); figures in `BASELINES.md`.*

**A2. HIP allocations DO register in MemAvailable on
gfx1151 — the opposite was once "proven" by a run that never
loaded a model.** The original F16-009 conclusion ("HIP
allocations come from a pool that does not register in
MemAvailable, delta ≈ 0") was **reversed**: its bench script
built model paths by word-splitting a spec string, tilde
expansion never happened, both benches failed to open their
model files, and the "memory trace" was two instantly-failing
processes. The corrected runs show real deltas (Zen control:
MemAvailable fell **11,445,704 kB ≈ 10.92 GiB** during load).
*Evidence: F16-009 amendment, `F16-009_AMENDMENT_RECORD.md`;
amendment appended to `MEMORY_BASELINE.md`.*

**A3. A memory (or speed) measurement without load proof is
not a measurement.** The durable form of A2: every bench leg
must carry its own proof the model actually loaded (load
line + non-trivial throughput in the same log) before any
number from that leg is used. The F16-009 rerun/amendment
scripts check load proof per leg; one leg that failed to
create its executor was filed INVALID, not averaged in.
*Evidence: F16-009 amendment, `F16-009_AMENDMENT_RECORD.md`
§§1–3.*

**A4. On this UMA part, decode is a weight-streaming
problem: one kernel family is ~90% of the time.** All F16
GEMVs (`HalfGemvKernel<1>`) are **90.06% of decode kernel
time** at d0 on the E4B F16 rung. Optimisation effort spent
anywhere else is spent on the remaining tenth until the
GEMV stream itself moves.
*Evidence: F16-033, `PLE_COST.md` (context line) and
`F16-033_RECORD.md`.*

**A5. Short-K GEMV shapes are latency/occupancy-bound, not
bandwidth-bound — same weights, 4–7× less achieved
bandwidth.** Two per-layer PLE GEMVs read the same 1.31 MB
weight: `ple_proj` (N=2560 × K=256) runs at ≈**31 GB/s**
(42.06 µs) while `inp_gate` (N=256 × K=2560) runs at
≈**139 GB/s** (9.45 µs), and the once-per-token
`model_proj` (55.0 MB) at ≈**207 GB/s**. Shape, not bytes,
decides the rate; a short-K specialisation is where the
win lives.
*Evidence: F16-033, `PLE_COST.md` (shape note).*

## B. PLE (Per-Layer Embeddings) (5 lessons)

**B1. PLE has exactly one injection point, and it is after
the FFN residual add.** Per block: gather → gate/project →
inject **exactly once, after the FFN residual add**, and the
block's last operation is multiplying the whole block output
by `layer_output_scale`. Any diagram or implementation with
the injection anywhere else is wrong, however plausible it
looks.
*Evidence: Phase 1 PLE spec, `PLE_SPEC.md` §§5–6; census in
`PLE_CENSUS.md`.*

**B2. `layer_output_scale` is a per-block scalar applied to
the whole block output — and it is identical across
rungs.** The 42 scalars (`blk.{i}.layer_output_scale.weight`,
F32, 4 B each) are present as tensors in all three censused
rungs with identical values; the fused finish kernel must
land the PLE branch **between the residual add and the
scale**, which constrains every finish-kernel fusion.
*Evidence: `PLE_CENSUS.md` §4; constraint carried into
F16-023, `F16-023_RECORD.md` §0.*

**B3. PLE's gather traffic is negligible; its cost is
residency plus the projection GEMVs.** Per decode token the
gather touches exactly one table row: **21,504 B/token**
(0.02% of the ~15.9 GB/token F16 weight stream). The table
itself is **5,637,144,576 B ≈ 5.25 GiB** device-resident —
placement cost is residency, not bandwidth.
*Evidence: F16-023, `F16-023_RECORD.md` §1.*

**B4. Total PLE decode cost is ≈5.3% named, ≈6.1% including
the fused-finish increment — and almost all of it is one
short-K GEMV.** Named total **5.26%** of decode kernel time
(ple_proj 3.53%, inp_gate 0.84%, model_proj 0.54%,
gate-activate 0.31%, gather 0.035%, norm+combine 0.009%);
≈**6.1%** with the fused injection/post-norm increment
(≈0.88%). Everything except `ple_proj` is ≤0.84% per item.
*Evidence: F16-033, `PLE_COST.md`, `F16-033_RECORD.md`.*

**B5. Gather format discipline: F16→FP32 conversion is
exact; anything else must fail loudly, never approximate.**
The device gather converts binary16→FP32 (exact for F16, so
device rows are bit-identical to the CPU gather's F16 path).
Non-F16 tables return false without launching and the
executor **fails loudly** — quantized rungs wait for their
own slice rather than riding an unproven gather.
*Evidence: F16-023, `F16-023_RECORD.md` §2.*

## C. Engine kernels, fusion, and capture (6 lessons)

**C1. LDS staging pays only where the batch re-reads the
activation — narrow the admission to where the win was
measured.** The LDS-staged GEMV (`HalfGemvLdsKernel`) is
admitted only for rows ≥ 2, k % 256 == 0 and the measured
shape family; on the E4B gate_up shape (20480×2560) it cut
494.09 → 452.03 µs in the filed rig run. Single-stream
shapes measured worse under staging and stay on the plain
kernel.
*Evidence: F16-049, `F16-049_RECORD.md`.*

**C2. Fusion can be a genuine wash: removing launches is
not the same as removing time.** Fused QKV + RoPE + QK-norm
removed **24.00 dispatches/token** (600.99 → 576.99) and
moved total kernel time the wrong way (48.033 → 48.190
ms/token); end-to-end tg was **+0.02% at d0, +0.03% at
d2048 — an honest filed wash**, banked as a wash under the
gate's own wash clause. Kernel-count reduction alone never
justifies a fusion claim.
*Evidence: F16-050, `F16-050_RECORD.md`.*

**C3. Fusion pays when it kills a materialised intermediate
and its re-reads, not when it kills launches.** The fused
SwiGLU GEMV chain — both gate and up rows from the same
hidden row, GeGLU epilogue from registers, the 20480-float
FP32 intermediate never materialised — banked **with a
measured tg gain**, in deliberate contrast to C2; its design
reference was the quant path's already-fused SwiGLU GEMV.
The target was chosen from the GEMV map (the gate_up chain's
hidden-state/intermediate re-reads), and ffn_down was left
alone because it already ran at 98.3% of roofline.
*Evidence: F16-051, `F16-051_RECORD.md`; map in
`GEMV_MAP.md` (F16-047).*

**C4. Launch count is depth-invariant; depth moves
durations and one grid dimension.** The decode census counts
**534.99 dispatches per token at both d0 and d2048**, kernel
time 45.836 ms/token @d0 vs 46.945 @d2048, 22 distinct
kernel names — reproducing F16-051's count exactly. Any
model of decode cost that scales launch count with depth is
wrong on this engine.
*Evidence: F16-053, `F16-053_RECORD.md`, `LAUNCH_CENSUS.md`.*

**C5. A variable grid is a hard break for graph capture —
capture must be keyed, not hopeful.** Split-K attention's
grid Z (`chunk_blocks`) is computed host-side from depth and
steps 1→2→3 as depth grows; a captured graph freezes grids,
so plain replay goes stale at every split-count threshold.
The working answer is a position-keyed capture cache (exact
position + depth buckets of 256): a graph replays only on an
exact key hit, so the frozen grid is always the grid that
position computes eagerly.
*Evidence: F16-053 (break B1), `LAUNCH_CENSUS.md`; F16-054,
`F16-054_RECORD.md`.*

**C6. Graph capture of the whole decode step is a LOSS in
the autoregressive pattern — capture+instantiate costs more
than the launch overhead it removes.** Measured **−5.2%
(d0) / −6.3%** vs eager, filed honestly as a loss; the graph
path ships opt-in (`GUFO_GRAPH_DECODE=1`, default OFF),
byte-identical when used. The real unlock is device-resident
position (position enters ~150 kernel arguments per step) —
named as a remainder with its evidence, not silently cut.
Per-token host synchronisation (ReadArgmax) also cannot be
captured across; it stays the step boundary.
*Evidence: F16-054, `F16-054_RECORD.md`; breaks B2/B3 from
F16-053, `LAUNCH_CENSUS.md`.*

## D. Silent defects and numerics (5 lessons)

**D1. The worst defect class on this engine is a kernel
silently doing nothing for an unlisted shape.**
`BatchedEmbeddingLookupKernel` had no F16 case: F16 token
embeddings silently decoded as **exact zeros at every layer
and in the logits**, deterministically, while a Q8_0 control
on the same build produced real logits — found only because
the first full device run was compared against a control.
Fix: an explicit `kF16` case; the general law is that every
kernel's shape/format switch needs a loud default, never a
silent fall-through.
*Evidence: F16-023, `F16-023_RECORD.md` §4.*

**D2. Hardcoded shape assumptions hide in "working" code
until a second shape arrives.** Split-attention head
grouping was hardcoded to the 31B shape and refused the E4B
grouping (`split attention head grouping unsupported`). It
was found by reading the executor while wiring an unrelated
feature, and fixed in-slice under Law 5: legacy groupings
keep their exact roads, other groupings are admitted only
where proven, the rest stay loud refusals.
*Evidence: F16-023, `F16-023_RECORD.md` §3.*

**D3. The q8_0 KV decode attention path is broken, and the
honest state is opt-in + a named defect, not a quiet
default.** The F16-139 recheck **diverges on all 4 graded
classes from the first graded token**; rows 0–3 are entirely
non-finite (**262144/262144**). Filed as defect
**F16-139-D1** with its own healing slice (F16-187); q8_0 KV
stays opt-in, F16 KV the default, until that gate passes.
*Evidence: F16-139, `F16-139_RECORD.md`.*

**D4. Gemma's QK safety rests entirely on QK-norm — there
is no attention scale anywhere to catch a mistake.** No
attention scale exists in the extension: the reference states
`attention scale is 1`, no GPU path applies 1/sqrt(D), and
QK-norm is the **only** control on score magnitude (measured
score ranges: D=256 in [−22.73, +21.36], D=512 in
[−34.20, +28.40]). The hardening audit proved QK
accumulation + softmax inputs FP32 end-to-end and owed no
fix — but any future change to Q production or K storage
rounding re-opens the landmine.
*Evidence: F16-133, `F16-133_RECORD.md`; gate artifact
`docs/internal/QK_HARDENING.md` in-tree.*

**D5. A single-word loop at long horizon is a grading
signal, not an anecdote.** The Gemma 26B-A4B Q8_0 fixture
collapses into a single-word "is" loop from word 1
(loop 0.9995, period 1, F16-141) — filed as a root question
with its own healing slice (F16-188) rather than tuned
around. Long-horizon coherence batteries exist precisely so
this class of failure is measured, not vibes.
*Evidence: F16-141, `F16-141_RECORD.md` (loop 0.9995,
period 1, from word 1); healing slice F16-188 in
`GUFO_F16_SPEED_ROBUSTNESS_ROADMAP.md` Phase 12.*

## E. Process and measurement discipline (5 lessons)

**E1. The venv rocprofv3 silently emits empty traces — a
profiler that reports nothing looks exactly like a fast
kernel.** The chatterbox venv rocprofv3 1.3.0 silently
produced empty traces on this box (and breaks the gufo
launch on libatomic); the campaign standard is **nix
rocprofv3 (1.4.1) only**, with trace non-emptiness proven
before any number from the trace is trusted.
*Evidence: F16-005, `CENSUS_F16_DECODE.md` provenance note;
restated in F16-033, `PLE_COST.md` / `GEMV_MAP.md`.*

**E2. State the depth, or the number means nothing; police
contention with a control, not with hope.** Every bench run
states its depth (the F16-004 depth protocol); the
contention rig (F16-010) brackets A/B runs with a control
binary and calls any run with control drift beyond **±3%**
contention-suspect rather than evidence. That ±3% band later
became the campaign's reproduction tolerance (F16-177
reproduced 30/30 Zen + 11/11 Llama headline cells inside
it).
*Evidence: F16-010, `F16-010_RECORD.md`; F16-004 protocol as
cited there; F16-177, `VERIFICATION.md`.*

**E3. Evidence retention is part of the work: a record
whose raw logs are gone can never be re-audited deeper.**
The claim audit traced all 206 FINAL_TABLE numbers — but
**40 stand TRACED-WITH-NOTE** because the early bench trees
(`baseline/`, `raw/`, `census-f16-009/`, `rig/`, `spec101/`,
`parity/`) no longer exist on purpleraider. The values match
their campaign records exactly, so nothing was struck — but
any future re-audit of those sections can go no deeper than
the records, and the only road back is **re-measurement, not
recovery**. Bank the logs with the record, every time.
*Evidence: F16-178, `CLAIM_AUDIT.md`, `F16-178_RECORD.md`
finding 1; carried into F16-179's harvest index.*

**E4. An independent crew reproduces the headline or the
discrepancy IS the headline.** The verification crew rebuilt
from the record in fresh worktrees and re-ran the final
table's headline cells: **30/30 + 11/11 within ±3%, PLE
probes 3/3 exact**, worst cell −2.13%. Claims that survive a
crew that didn't build them are the only claims the close-out
may use.
*Evidence: F16-177, `VERIFICATION.md`, `F16-177_RECORD.md`.*

**E5. Bank in roadmap order, integrate at phase close, and
never let banked work sit disconnected.** Slice branches
that sat unintegrated were a recurring hazard early in the
campaign; the standing main-integration duty (integrate at
phase close, or when main falls ≥5 banked slices behind)
plus fetch + remote-diff before every push and ls-remote
verification after it are what made the Phase 8–10
consolidations audits instead of merge events.
*Evidence: campaign record — `CAMPAIGN_STATE.md`
main-integration duty (2026-12-03) and the
`INTEGRATION_2026-12-*` consolidation records in this
folder.*

---

## Candidates for AGENTS.md (CANDIDATES ONLY — not promoted)

Promotion is the keeper/main agent's decision; this slice
does not edit AGENTS.md. Candidates, each a generalisation
of a lesson above:

1. **Load proof or it didn't happen** (A2/A3): any bench or
   memory figure must cite the same log's proof the workload
   actually ran; a failed-load run's numbers are void, and a
   conclusion drawn from them must be re-derived, not
   patched.
2. **Profiler provenance** (E1): name the profiler build and
   prove trace non-emptiness before trusting any profile
   number; a silently-empty trace is a known failure mode on
   this fleet.
3. **Silent fall-through is the worst defect class** (D1):
   kernel/format switches get loud defaults; "no case for
   this shape" must refuse, never no-op.
4. **Bank the raw logs with the record** (E3): a number
   whose log tree is deleted drops a grade (traced →
   traced-with-note) permanently; retention is part of
   banking, not housekeeping.
5. **Depth-stated, control-bracketed benches** (E2): no
   performance number ships without its depth and a
   contention control inside a stated band.

*End of LESSONS.md — 26 lessons (A:5, B:5, C:6, D:5, E:5),
each with its evidence slice named.*
