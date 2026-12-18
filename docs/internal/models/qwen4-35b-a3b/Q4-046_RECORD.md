# Q4-046 RECORD — Drafter-head fitting: run + grade (verdict: NOT WORKING vs the floor)

- Coordinator: C4-R6 (Phase 5 continuation, keeper tick 2026-12-18 ~11:32 EST). Host: purpleraider only. Bench dir: ~/src/gufo-f16-bench/qwen4/q4-046/ (SCOPE.md, fit_run.py, grade.log, head.json).
- Precondition: MET — Q4-045 prep ran and its gate PASSED (Q4-045_RECORD.md, banked yrsa/q4-045-fitting-prep @ 75fb26dabfa42c7598c71ead6807596f86e42062). Worktree: ~/src/gufo-q4-046, branch yrsa/q4-046-head-fitting, based on fork main 7f60dc1a (43/72). Drafter-head fitting ONLY; the full Qwen4 fine-tune is founder-gated and was not touched.

## Fit (fit_run.py, grade.log, EXIT=0)
- Head: backoff n-gram drafter head (format q4-046-backoff-ngram-head/v1): context tables at lengths 16/8/4/1, count-argmax with longest-match backoff, unigram fallback. Fitted on the Q4-045 train split ONLY (13 sequences: fixed + repetition + 11 broad; 4,094 pairs at ctx 4/8/16 accounting; head tables: ctx16 1,194 / ctx8 1,275 / ctx4 1,258 / ctx1 587 contexts). Artifact: q4-046/head.json (193,797 bytes, sha256 in the C4-R6 living record).
- The head proposes ONE next token per context; under a greedy verifier, top-1 prediction accuracy is exactly the 1-token-draft acceptance rate.

## Grade (offline acceptance grade, proposals/accepted accounting as Q4-039..043)
- VAL (held-out broad-verse/email/history, never fitted): proposals=328, accepted=26, **acceptance 7.93%** (verse 5.66%, email 9.82%, history 8.18%).
- TRAIN (fitted sequences): proposals=1,473, accepted=1,463, acceptance 99.32% — memorisation of the fitted corpus, not generalisation.
- House repetition alone: 124/126 = 98.41% (in-train; the lookup floor's own repetition acceptance is 85% at 134.3 t/s). House fixed alone: 66/68 = 97.06% (in-train).
- Engine t/s: NOT MEASURED and NOT CLAIMED. No executor/bind path exists in the fork engine for this head format (the engine's speculative paths are prompt-lookup, the MTP sidecar GGUF, and the DFlash2 GGUF), so the fitted head cannot run as a serving drafter and no Q4-041-style engine grade is possible for it in this state.

## Verdict (roadmap Q4-046 gate: fitted drafter beats the floor or is recorded as not working)
**Recorded as NOT WORKING.** Two independent grounds, either sufficient:
1. Generalisation fails: 7.93% acceptance on held-out prompts — at that acceptance a 1-token drafter adds verifier overhead for almost no accepted drafts, far below every banked candidate (floor lookup 85%, DFlash2 89.58%, sidecar 86.7% repetition acceptance).
2. No serving path: without an engine executor the head has no t/s at all, so it cannot beat the Q4-039 floor (134.3 t/s) in the only sense the gate measures.
Root cause, plainly: the Q4-045 preparation corpus (1,504 generated tokens) is orders of magnitude too small to fit a generalising drafter head; the head memorised it (99.32% train) and learned almost nothing transferable (7.93% val). A future attempt needs a corpus at real scale and an executor slice first — both are Phase-6-or-later campaign decisions, staged in the Phase 5 close record. Nothing in this verdict touches the Q4-044 decision: prompt-lookup remains the serving default speculation story.

## Banking (C4-R6)
- This record banked on per-slice branch yrsa/q4-046-head-fitting (record-branch pattern; bench copy at ~/src/gufo-f16-bench/qwen4/q4-046/Q4-046_RECORD.md). NO push to main. Commit hash + ls-remote proof in ~/src/gufo-f16-bench/qwen4/C4R6_PHASE5_DECISION_AND_CONTINUATION_RECORD.md.

## Founder-gated items untouched
F16-183, F16-182, Qwen4 fine-tune — none touched. Nothing resident-related touched. No GPU runs were needed for the fit/grade (offline, CPU-only, seconds).
