# Q4-045 RECORD — Drafter-head fitting: preparation (gate PASS)

- Coordinator: C4-R6 (Phase 5 continuation, keeper tick 2026-12-18 ~11:32 EST). Host: purpleraider only. Bench dir: ~/src/gufo-f16-bench/qwen4/q4-045/ (SCOPE.md, prompts.txt, corpus.cpp, corpus.cmake, build.sh, build.log, run-corpus.sh, corpus.log, fit_head.py, harness.log, corpus-a/, corpus-b/, dataset/).
- Precondition: TRIGGERED by Q4-044 (banked yrsa/q4-044-drafter-decision @ 1ca8afd9779d35fb46cdae1fa5e7734033ceea02): reading (b) settled — "working" = beats the Q4-039 floor; no stock drafter does, so this preparation ran. Drafter-head fitting ONLY; the full Qwen4 fine-tune is founder-gated and was not touched.
- Worktree: ~/src/gufo-q4-045, branch yrsa/q4-045-fitting-prep, based on fork main 7f60dc1a720e75f991bc4b22b452385316f9ea4a (43/72).

## Corpus (corpus.log, 2026-12-18T11:40:06-05:00 run)
- Driver q4_045_corpus (built in the nix dev shell, build.log EXIT=0): loads the Heretic trunk ONCE (sha256 ea8d8436010048759950f20954f78be20a5fea315982053ec70a0609f214a0ab — matches the C8/Q4-039 pin), asserts drafterless, then greedy (temp 0) plain autoregressive decode per prompt, fresh session per prompt. GPU run flock-held (~/src/.gufo-sr-gpu.lock), MemAvailable 121,218,056 kB at start.
- Prompt sets: fixed ("The capital of France is", 64 tok) + repetition (house sentence x3, 96 tok) + 14 broad prompts (factual, code, math, story, instruct, dialogue, technical, summary, translate, reason, verse, email, science, history; 96 tok each) — prompts.txt, 16 sequences, 1,504 generated tokens total, ~49.7-50.6 t/s plain decode per prompt.
- Two independent generation passes (corpus-a, corpus-b): RUN_A_EXIT=0, RUN_B_EXIT=0.

## Verification (harness.log, fit_head.py --verify --prepare, HARNESS_EXIT=0)
- Determinism: all 16 prompts byte-identical between pass A and pass B (prompt + output CSVs, sha256-compared per file).
- Fixed arm byte-identical to the pinned Q4-032 baseline (~/src/gufo-f16-bench/qwen4/q4-032/run/generated.csv): FIXED_VS_Q4-032_BASELINE=IDENTICAL.
- Budgets exact for every prompt. **HARNESS_VERIFY=PASS.**
- Corpus output sha256 (pass A): fixed 1c0a5e4d081ab804..., repetition d552b89dfcbf1d96..., broad-factual a314cb5d4e670031..., broad-code 424e87c65f5e29c6..., broad-math fcfce04e6bf80387..., broad-story ebff7791f9b1c61b..., broad-instruct 318e2298a80a10d9..., broad-dialogue 9cedb4a98036ca0f..., broad-technical 9eb1afabe14b0cd4..., broad-summary 0be97346c7971bc4..., broad-translate 8c85587ab02a4c40..., broad-reason 00620d03e8bca2c3..., broad-verse e31f709e378f5c19..., broad-email 4574f5e3557bccbc..., broad-science ff612949df4f3faa..., broad-history ea7bf1d39e119cd8... (full hashes via sha256sum in harness.log session output; files on disk in corpus-a/).

## Fitting harness + dataset (prepared, verified)
- fit_head.py (stdlib-only Python): --verify mode above; --prepare builds context->next-token fitting pairs from prompt++output token sequences at context lengths 4/8/16, prompt-level split (val = broad-verse, broad-email, broad-history; fixed + repetition always train).
- dataset/pairs.jsonl: 5,003 pairs (contexts: 4->1,753, 8->1,689, 16->1,561); train 4,094 / val 909; 727 unique target tokens; dataset/dataset_stats.json written.
- NO fitting was performed in this slice (fitting + grading is Q4-046). No code changes to the fork engine; no downloads.

## Gate verdict
Roadmap Q4-045 gate: harness + corpus verified — **PASS**. Q4-046's precondition (prep ran + gate passes) is met.

## Banking (C4-R6)
- This record banked on per-slice branch yrsa/q4-045-fitting-prep (record-branch pattern; bench copy at ~/src/gufo-f16-bench/qwen4/q4-045/Q4-045_RECORD.md). NO push to main. Commit hash + ls-remote proof in ~/src/gufo-f16-bench/qwen4/C4R6_PHASE5_DECISION_AND_CONTINUATION_RECORD.md.

## Founder-gated items untouched
F16-183, F16-182, Qwen4 fine-tune — none touched. Nothing resident-related touched.
