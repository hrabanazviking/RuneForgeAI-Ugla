# Q4-044 RECORD — Drafter decision gate (DECISION EXECUTED)

- Coordinator: C4-R6 (Phase 5 decision gate + continuation; keeper tick 2026-12-18 ~11:32 EST mustered C4-R6 because no Ugla coordinator was running and the Qwen4 road stood at 43/72 with Q4-044 staged-only).
- Host: purpleraider only. Worktree: ~/src/gufo-q4-044, branch yrsa/q4-044-drafter-decision, based on fork main 7f60dc1a720e75f991bc4b22b452385316f9ea4a (Qwen4 main-line 43/72; Phase 5 slices Q4-039..Q4-043 integrated by C4-R5b, battery 21/21, CTEST_EXIT=0).
- Bench dir: ~/src/gufo-f16-bench/qwen4/q4-044/ (SCOPE.md staged by C4-R4; this RECORD beside it).
- State re-verified from disk by C4-R6, 2026-12-18 ~11:34 EST: git ls-remote fork refs/heads/main = 7f60dc1a720e75f991bc4b22b452385316f9ea4a; MemAvailable 121,364,364 kB; GPU flock FREE; load 0.14. No code changes, no GPU runs, no downloads were made for this gate — it is decided on the banked Q4-039..043 grading evidence alone.
- Authority for executing (not merely staging) the decision: the keeper's C4-R6 mandate (Volmarr's order 2026-12-18, 200-agent swarm) directs this gate be executed; the roadmap gate itself supplies the decision rule (below), so no discretion beyond applying the rule was exercised. Founder-gated items untouched: F16-183, F16-182, Qwen4 fine-tune.

## Evidence table (verbatim from q4-044/SCOPE.md; all numbers from the banked grade.log / RECORD files named; greedy, Heretic Q8_0 trunk, house harness, purpleraider)

| Candidate | Fixed prompt (64 tok) | Repetition prompt (96 tok) | Acceptance (rep) | Byte-identical | Source |
|---|---|---|---|---|---|
| Q4-039 prompt-lookup FLOOR (no drafter) | lookup cannot fire (0 proposals by construction) | 134.3 t/s; lookup 89 proposals / 76 accepted; controls 49.7 / 49.9 t/s | 85% (lookup) | yes (by construction of the floor run) | q4-039 grade / Q4-039_RECORD.md; floor line quoted verbatim in q4-041 and q4-043 grade.log |
| Q4-041 MTP sidecar (mtp-Qwen4-35B-A3B-Q8_0.gguf, sha256 09ee7bbe...) | 72.36 t/s, acceptance 66.7% (drafted 66 / accepted 44) | 90.38 t/s; drafted 98 / accepted 85; lookup sub-counts 89 / 76 | 86.7% | yes | q4-041/grade.log, Q4-041_RECORD.md |
| Q4-042 in-file NextN | — no artifact exists to grade — | — | — | — | Q4-042_RECORD.md (verdict CLOSED) |
| Q4-043 DFlash2 (Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf, sha256 a03cca1d...) | 86.07 t/s, acceptance 88.46% (drafted 52 / accepted 46) | 126.23 t/s; drafted 96 / accepted 86; lookup sub-counts 82 / 72 | 89.58% | yes | q4-043/grade.log, Q4-043_RECORD.md |

## What the evidence says, plainly (from SCOPE.md, adopted)
- Both neural drafters WORK on Heretic weights in the acceptance sense: real drafts, real accepts, greedy output byte-identical to the plain baseline, and both are much faster than plain greedy on the same build (sidecar 1.88x its repetition control; DFlash2 2.55x its repetition control).
- Both drafters BEAT plain greedy and both are BELOW the Q4-039 lookup floor on the decisive repetition throughput: sidecar 90.38 t/s and DFlash2 126.23 t/s vs the floor's 134.3 t/s. DFlash2 is the closest candidate and has the highest acceptance of any candidate (89.58% repetition, 88.46% fixed).
- On the fixed prompt the lookup floor cannot fire at all, so both drafters are above the floor there on every measure; the floor comparison is decisive only on the repetition prompt, which is the comparison both grading records used.
- No stock drafter has beaten the floor.

## DECISION (executed by C4-R6 under the roadmap gate rule)
Roadmap Q4-044 gate: "decision + evidence table banked; no drafter is default without beating the floor."

1. **Serving default: NO neural drafter.** No stock drafter beat the Q4-039 floor (134.3 t/s, repetition), so none qualifies as the serving default. Prompt-lookup (the Q4-039 floor itself) remains the default speculation story for serving work in Phase 6 (notably Q4-052), because it is the fastest measured speculation on the decisive prompt and costs no drafter artifact.
2. **DFlash2 is the leading neural candidate** — highest acceptance (89.58% rep / 88.46% fixed), closest to the floor (126.23 vs 134.3 t/s) — the first candidate to re-grade if the floor, the prompt set, or the DFlash2 width policy changes. This is a ranking, NOT a default.
3. The MTP sidecar (Q4-041, 90.38 t/s) ranks second; the in-file NextN road (Q4-042) remains CLOSED (no artifact exists).

## Q4-045 precondition — settled reading (explicit, part of this decision)
Roadmap Q4-045: "Runs only if Q4-044 finds no stock drafter working." Two readings were staged by C4-R4: (a) working = accepts + byte-identical + beats plain greedy; (b) working = beats the floor (the Q4-044 default test).

**This record settles reading (b): "working" for the Q4-045 trigger means beats-the-floor.** Grounds, from the roadmap itself: the Q4-041 gate already defines the term — "a drafter below the floor is recorded as not working (Law 8)" — and Q4-044's gate ties default status to the same floor test. The campaign has consistently recorded both stock drafters as below-floor/not-working for default purposes (Q4-041_RECORD, Q4-043_RECORD).

**Consequence: Q4-045 TRIGGERS.** Under reading (b), no stock drafter is working (sidecar 90.38 and DFlash2 126.23 are both below the 134.3 t/s floor; NextN has no artifact). Q4-045 (drafter-head fitting: preparation) therefore proceeds. Drafter-head fitting ONLY — the full fine-tune remains founder-gated and out of scope.

## Banking (C4-R6)
- This record banked on per-slice branch yrsa/q4-044-drafter-decision (record-branch pattern): this file at docs/internal/models/qwen4-35b-a3b/Q4-044_RECORD.md in the fork, plus the bench copy at ~/src/gufo-f16-bench/qwen4/q4-044/Q4-044_RECORD.md. NO push to main — integration is a later rehearsal step.
- Commit hash, explicit-refspec push result, and git ls-remote verification are recorded in the C4-R6 living record at ~/src/gufo-f16-bench/qwen4/C4R6_PHASE5_DECISION_AND_CONTINUATION_RECORD.md.
- Qwen4 count note: Q4-044 is a decision/record slice banked on its own branch; the main-line count stays 43/72 until a later integration rehearsal merges the Phase 5 remainder, per the established pattern.

## Founder-gated items untouched
F16-183 default rung, F16-182 resident execution, Qwen4 fine-tune — none touched. Nothing resident-related touched.
