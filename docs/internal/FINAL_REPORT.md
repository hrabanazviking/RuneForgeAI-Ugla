# FINAL_REPORT.md — F16-186: the closing account of the F16 build campaign (Phases 0–11)

**Slice:** F16-186 — Final report to Volmarr (Phase 11 close).
**Date:** 2026-12-11 (EST). **Machine of record:** purpleraider
(ROG Flow Z13, gfx1151, 128 GB unified).
**Source discipline (roadmap gate):** every performance figure
below comes from the audited final table — `FINAL_TABLE.md`
(F16-174, audited claim-by-claim at F16-178 in
`CLAIM_AUDIT.md`) — or is a plainly labelled baseline or
registry fact from `BASELINE_TABLE.md`, `BASELINES.md`,
`REGISTRY.md`, `F16-183_RECORD.md` /
`DEFAULT_RUNG_REVISIT.md`, or the F16-185 closing entry in
`CAMPAIGN_STATE.md`. No figure is estimated. Where a number
does not exist, this report says so.

**This is the Phase 11 closing report — the closing account
of Phases 0–11. It is NOT the end of the campaign.** Phase 12
(F16-187 / F16-188, healing the two Phase 8 wounds) still
follows by Volmarr's order, and two decisions remain his
alone. See "What remains" (§4).

---

## 1. The two-minute account (plain language first)

**What F16 speed was.** At Phase 0 (the F16-012 baseline
table, tree `yrsa/our-gufo` @ 1266de51), the engine was fast
only at the surface. On the Zen 4B fixtures, decode at zero
depth ran 52–56 tokens/second (IQ1_S 69.23), but as the
context deepened the speed fell off a cliff: at depth 8192
every quant rung sat at 9.7–10.0 t/s, and at depth 24,576
every rung — the F32 oracle included — converged to
3.3–3.7 t/s. Deep decode was attention-bound and did not
care which quant you picked. The Ministral fixture could
not finish a depth-24,576 run at all within the 900-second
harness cap (TIMEOUT). And no true F16 fixture loaded at
all: the housetuned E4B ladder (F16 / Q8_0 / Q4_K_M) was
blocked by the PLE gate — `gemma4 per-layer embeddings are
not supported`. The measured hardware ceiling the whole
campaign is judged against: pure read **242.2 GB/s**
(94.6% of the 256 GB/s theory figure), sustained mixed
roofline ≈213 GB/s (BASELINES.md / FINAL_TABLE §1).

**What F16 speed is now.** On the final tree (Ugla main @
ac806793 for the F16-174 measurements; FINAL_TABLE §§2–3):

- Shallow decode is essentially unchanged — honestly flat:
  Zen quant rungs 51–54 t/s at depth 0, IQ1_S 71.04 t/s
  (+2.6% over its 69.23 baseline).
- **Deep decode is transformed.** At depth 8192 the Zen
  quant rungs run 37.7–44.6 t/s — about **3.8–4.5×** the
  baseline. At depth 24,576 they run 25.0–27.6 t/s —
  about **6.8–7.4×** the baseline. The F32 oracle at
  depth 24,576 went 3.34 → 15.39 t/s (4.6×). The cliff is
  gone; the Phase 3/4 attention work is what the new slope
  shows.
- The Ministral depth-24,576 cell that timed out at
  baseline now completes: **10.50 t/s**, median of 3.
- Llama-family prefill at long lengths improved
  materially: SmolLM2 IQ2_M at pp8192 went 63.23 →
  111.28 t/s (**+76%**); Ministral pp8192 went 50.89 →
  84.38 t/s (**+66%**). Zen prefill is flat within ±2% at
  every cell — no gain claimed there, and none hidden.
- **The E4B ladder loads and generates.** All three PLE
  rungs (F16, Q8_0, Q4_K_M) that were load-blocked at
  baseline now load through the gemma4 extension path and
  answer the probe prompt (FINAL_TABLE §6). Serve matches
  bench: 18/18 parity rows byte-identical (FINAL_TABLE §4).
  Time-to-first-token on the E4B F16 fixture runs from
  211.83 ms at 512 tokens to 16,416.54 ms at 32,768, and a
  repeated prompt is served from the prefix cache at
  **2.3 ms warm vs 936.0 ms cold** (FINAL_TABLE §7).
  Speculative decoding (MTP, 26B fixture) adds +38.8% on
  prose and +140.0% / +145.7% on code / long prompts
  (FINAL_TABLE §8).

**The ladder verdict.** Re-run on the final tree at
F16-183 (labelled source: `DEFAULT_RUNG_REVISIT.md`, not
FINAL_TABLE): Q4_K_M is fastest at every depth —
44.99 t/s at depth 0, 39.49 t/s at depth 24,576 — with the
smallest footprint (≈7.29 GiB, vs ≈9.64 GiB for Q8_0 and
≈16.40 GiB for F16), and all three rungs grade FAITHFUL /
CLEAN on the A-111 fidelity probe. The filed recommendation
is **Q4_K_M**, confirming F16-029. **The decision itself is
Volmarr's alone** — no default was changed anywhere.

**What it cost.** 186 roadmap slices across Phases 0–11
(F16-001…F16-186), run 2026-12-01 → 2026-12-11, building
the fork into its own project — **Ugla**
(`hrabanazviking/RuneForgeAI-Ugla`, C/C++, all Strix-class
machines; the Z13 is the proof machine). Upstream Gufo's
0.39 line was NOT merged (full Rust re-platforming; both
merges blocked — REGISTRY REG-017). The audit of this
report's own numbers cost its own slice and found its own
limit, stated plainly in §3: 206 claims audited, 166 traced
to a surviving run log with exact match, 40 traced to
their named campaign record — their early raw log trees no
longer survive on the device — **0 untraced, 0 struck**
(CLAIM_AUDIT.md).

**What remains.** Phase 12 heals the two wounds Phase 8
found (the q8_0 KV decode defect, F16-187; the 26B Q8_0
single-word collapse, F16-188). The remainder registry
holds **34 open entries** (REGISTRY.md). Two decisions are
Volmarr's alone: the F16-045 resident redeploy line, and
the default-rung decision. Full list in §4. Nothing in
this report claims the campaign is finished.


## 2. The detailed account, per phase

Per-phase verdicts are the F16-185 closing entry's
(CAMPAIGN_STATE.md tail, 2026-12-11); performance figures
cite FINAL_TABLE.md (FT) rows against BASELINE_TABLE.md
(BT) denominators.

### Phase 0 (F16-001…014) — GATE PASSED, 14/14
The measurement foundation: roofline, fixtures, the
depth-stated protocol, censuses, parity, memory baseline,
the contention rig, and the baseline table itself.
Denominators: pure read 242.2 GB/s; mixed roofline
≈213 GB/s (FT §1 / BT §1). Headline baseline shape:
Zen decode 52–56 t/s @ d0 collapsing to 3.3–3.7 t/s
@ d24576 for every rung (BT §2a); Ministral d24576
TIMEOUT (BT §2b); PLE ladder load-blocked (BT §6).

### Phase 1 (F16-015…034) — GATE PASSED, 19/19
PLE support landed in the gemma4 extension. The gate whose
removal was this phase's target is gone on the final tree:
all three E4B rungs load and generate (FT §6 — F16 rc=0,
load 4.07171 s; Q8_0 rc=0, 2.89728 s; Q4_K_M rc=0,
1.98012 s). The ladder was first graded here (F16-028/029);
F16-183 re-graded it on the final tree (§3 below).

### Phase 2 (F16-035…046) — COMPLETE after addendum
The API-gap crossing banked; F16-045 itself was NOT crossed
by this phase (it remains Volmarr's gate — §4). The first
filing was GATE PARTIAL (Aesir banking halted by a runtime
execution-risk notice); the finisher addendum completed the
Aesir bank, 15/15 sha256 verified (F16-185 entry).

### Phase 3 (F16-047…066) — CLOSED, 19/19 before close-out
Decode bandwidth work: GEMV, fusion, KV read. This is the
work the final depth slope shows: Zen quant decode at
d8192, 9.7–10.0 → 37.7–44.6 t/s (FT §2a vs BT §2a).
Named honestly in LESSONS.md: the fused QKV+RoPE+QK-norm
fusion was a wash (+0.02% @ d0), and whole-step graph
capture measured a LOSS (−5.2% @ d0 / −6.3%) and ships
opt-in, default OFF (REGISTRY REG-013).

### Phase 4 (F16-067…084) — COMPLETE, GATE PASS
Attention / depth-slope work (sourced from CAMPAIGN_STATE's
banking entry + in-repo `docs/internal/F16_PHASE4_CLOSEOUT.md`
@ 7e49ea36 — no standalone F16-084_RECORD.md exists, stated
plainly per F16-185). Its effect is the same FT §2a slope:
at d24576, Zen quant rungs 3.69 → 25.02–27.56 t/s and
IQ1_S 3.72 → 27.56 t/s.

### Phase 5 (F16-085…100) — GATE PASS, COMPLETE
Prefill shape work; PREFILL_SHAPES_FINAL.md re-issued with
every remaining scalar fallback listed loudly (the open
ones stand in REGISTRY REG-020/021/022). Final prefill
picture (FT §3): Zen flat within ±2% at every cell;
llama-family long-length gains — SmolLM2 IQ2_M pp2048
175.53 → 242.44 (+38%), pp4096 104.11 → 182.19 (+75%),
pp8192 63.23 → 111.28 (+76%); Ministral pp8192 50.89 →
84.38 (+66%). The llama rows remain ~6–9× slower than the
qwen3 rows at pp8192 — stated, not smoothed over.

### Phase 6 (F16-101…114) — CLOSED, 13/13 before close-out
Speculative decoding. Final filed numbers (FT §8, carried
from SPEC_BASELINE.md): on the 26B MTP fixture, AR →
MTP decode: prose 41.00 → 56.89 t/s (+38.8%, acceptance
52.3%), code 40.96 → 98.29 (+140.0%, 75.3%), long 39.87 →
97.96 (+145.7%, 65.5%); pooled acceptance 463/590 =
78.5%. Named gap: prompt-lookup has NO tok/s or acceptance
number anywhere in the campaign records (FT §8; REGISTRY
REG-004) — this report does not invent one. Named
remainder: the PLE (E4B) drafter accepts 0 drafts in its
spec-on cells (FT §8, from F16-167).

### Phase 7 (F16-115…128) — COMPLETE, 13/13, all integrated
Memory / unified-memory placement. Final memory picture
(FT §5): Zen KV 147,456 B/token (F16 KV); weights+KV for
Zen IQ3_XXS 2.12 GiB @ ctx 4096 and 6.06 GiB @ ctx 32768;
SmolLM2 KV 393,216 B/token (F32 KV — a finding in itself).
PLE ladder weights (exact, from the final174 GTT admission
lines): F16 14,927,147,008 B; Q8_0 7,956,901,888 B;
Q4_K_M 5,286,449,152 B. Named open item: the F16-009
excess-delta attribution was never closed by a Phase 7
record and stands OPEN (REGISTRY REG-015).

### Phase 8 (F16-129…144) — COMPLETE, 15/15, all integrated
FP16 numerics & fidelity hardening. The phase closed —
and named the two wounds that Phase 12 exists to heal:
**F16-139-D1**, the q8_0 KV decode attention defect
(diverges from the first graded token, rows 0–3 entirely
non-finite; q8_0 KV stays opt-in, F16 KV default), and the
**Gemma 26B-A4B Q8_0 word-1 collapse** (single-word "is"
loop, loop score 0.9995, period 1). Neither carries a
number in FINAL_TABLE.md; both stand exactly as filed
(CLAIM_AUDIT §5; REGISTRY REG-002 / REG-003).

### Phase 9 (F16-145…164) — COMPLETE, all integrated
Robustness: soaks, error paths, failure injection, and the
24-hour F16-147 endurance run (24/24 cycles, errors 0 —
F16-185 entry / CAMPAIGN_STATE banking entry for F16-147).

### Phase 10 (F16-165…176) — GATE PASSED, with one named exception
The final table itself (F16-174), serve parity re-proven
(FT §4: 18/18 rows byte-identical; E4B F16 bench/serve
21.55/21.43, 21.50/21.44, 21.26/21.32 t/s), TTFT and
prefix cache (FT §7), and the multi-tenant caveat filed
honestly: under a concurrent 32k-deep stream, short-stream
TTFT inflates 4.67× at admission while per-token ITL
inflation is 1.0005× — the serve serializes sessions
(FT §7, from F16-171; the scheduling-slice recommendation
stands unimplemented, REGISTRY REG-018).
**Named exception: F16-172 stands GATE FAIL, unbanked** —
the vision door's red case answers `Red` where the
F16-097 baseline answers `OK: Red`; no re-baseline without
a bisect (REGISTRY REG-001).
Fidelity honesty (FT §9): all 9 final greedy-output sha256s
DIFFER from the F16-012 published values, and the
prescribed file-level diff could not be run because the
F16-012 archive directory no longer exists on purpleraider
— the sha comparison is the diff the surviving evidence
supports. Named gap, not papered over.

### Phase 11 (F16-177…186) — closes with this report
Independent verification (F16-177: headline cells
reproduced — CLAIM_AUDIT §2 records 41/41 decode cells
within ±3%), the claim audit (F16-178, §3 below), the
Aesir harvest (F16-179), lessons (F16-180: LESSONS.md,
26 lessons), the remainder registry (F16-181: REGISTRY.md,
34 open + 8 closed), the resident proposal prepared-not-
executed (F16-182), the default-rung revisit (F16-183, §3
below), documentation completeness (F16-184: check-docs
green), the state close (F16-185), and this report.

## 3. The ladder, the audit, and the heads

**Ladder (labelled source: DEFAULT_RUNG_REVISIT.md /
F16-183_RECORD.md — measured at F16-183 on Ugla main @
5e71d4aa, NOT a FINAL_TABLE section):**

| Rung | tg128 d0 | tg128 d24576 | serve footprint | A-111 |
|---|---:|---:|---:|---|
| F16 | 21.80 ± 0.01 | 20.49 ± 0.02 | ≈16.40 GiB | FAITHFUL, CLEAN |
| Q8_0 | 33.30 ± 0.05 | 30.36 ± 0.02 | ≈9.64 GiB | FAITHFUL, CLEAN |
| Q4_K_M | 44.99 ± 0.08 | 39.49 ± 0.09 | ≈7.29 GiB | FAITHFUL, CLEAN |

Recommendation: **Q4_K_M**. Decision: **Volmarr's alone.**

**Audit (CLAIM_AUDIT.md, F16-178):** 206 numeric claims —
166 TRACED to a surviving run log with exact match;
40 TRACED-WITH-NOTE to their named campaign record (the
Phase 0 / Phase 6 era bench trees — `baseline/`, `raw/`,
`census-f16-009/`, `rig/`, `spec101/`, `parity/` — no
longer survive on purpleraider; REGISTRY REG-005);
**0 untraced, 0 struck, 0 re-measured.** One narrative
correction filed by the audit: FINAL_TABLE §5's
MemAvailable sentence is superseded by MEMORY_BASELINE's
2026-12-02 amendment — no §5 number changes.

**Heads (ls-remote re-verified live by this slice,
2026-12-11, from purpleraider `~/src/gufo-dev`, remote
`fork` = hrabanazviking/RuneForgeAI-Ugla):**

- `5e71d4aa61345ceb8444e5f8f4441b2580d85472  refs/heads/main`
- `b19c67cda171f58f76034424cb15b679f58f4b54  refs/heads/yrsa/f16-183-default-rung-revisit`
- `c008cb0e27540888f2a2fef92da0f40580749024  refs/heads/yrsa/f16-184-docs-completeness`

Ugla main @ 5e71d4aa holds through F16-182; F16-183 and
F16-184 are banked and await the keeper's Phase-11-close
integration (with this slice). Resident Gufo supervisor
pid **3207193** verified alive by this slice (etime
16:33:56 at check), never touched; transient Ollama
untouched; GPU flock free; MemAvailable 120,579,248 kB
at check.

## 4. What remains — stated plainly

**The campaign is NOT finished.** What remains:

1. **Phase 12 — F16-187: heal F16-139-D1** (the q8_0 KV
   decode attention defect). Gate: the standing witness
   `gemma4.kv_q8_recheck` grades CLEAN unmodified on the
   healed path, with the F16-142 numerics and F16-138
   determinism batteries holding; q8_0 KV stays opt-in
   until that gate passes (REGISTRY REG-002).
2. **Phase 12 — F16-188: heal the 26B-A4B Q8_0 word-1
   collapse.** Gate: the F16-141 long-horizon battery
   re-grades CLEAN at 2048 tokens on this fixture, OR the
   intrinsic-to-artifact verdict is proven to the same
   evidence standard and the best honest workaround filed
   (REGISTRY REG-003).
3. **REG-001 — the F16-172 vision bisect** (red case
   `Red` vs baseline `OK: Red`): a bisect of the flip
   window `fe71fccb..ac806793` is owed before any
   re-baseline (REGISTRY REG-001).
4. **The registry as a whole:** REGISTRY.md holds
   **34 open entries** (REG-001…REG-034) and 8 closed
   entries, every open entry with an owner-agnostic
   re-open trigger. Named here so none is silent:
   prompt-lookup restoration (REG-004), the lost bench
   log trees (REG-005 — re-measurement is the only road
   back), the E2B R1–R3 gaps (REG-008/009/010),
   device-resident position (REG-012), graph decode
   default OFF (REG-013), the admission scheduling slice
   (REG-018), upstream 0.39 unmerged (REG-017), and the
   F16-045R rollback window, open until
   **2026-12-13 22:03 EST** (REG-016, time-bound).
5. **Two decisions reserved to Volmarr alone:**
   (a) **F16-045 — the resident redeploy line.** The
   recorded F16-045R execution (2026-12-10, his word)
   flipped the resident to the ac806793 build; F16-182's
   PROPOSAL.md is prepared only — any further execution
   awaits his word.
   (b) **The default-rung decision.** F16-183's filed
   recommendation is Q4_K_M; no default was changed
   anywhere, and none changes without his word.
6. **Two fixtures still load-blocked, exactly as at
   baseline** (FT §6): stories260K F16 (`Error:
   unsupported model architecture for prompt`) and
   synth512 F32 (tokenizer refusal) — reproduced verbatim
   on the final tree; no regression, and no fix claimed.

## 5. Gate verdict

Roadmap gate for F16-186: "delivered; every figure
traceable. Fidelity: the audit is the gate." This report
is assembled from the F16-178-audited FINAL_TABLE.md only
(plus the plainly labelled baseline, registry, ladder, and
state-close facts cited in place). The figure-trace spot
checks performed by this slice are recorded in
F16-186_RECORD.md in this folder. **F16-186: delivered.**

*Banked in-repo as `docs/internal/FINAL_REPORT.md` on
branch `yrsa/f16-186-final-report` (commit + ls-remote line
in F16-186_RECORD.md).*
