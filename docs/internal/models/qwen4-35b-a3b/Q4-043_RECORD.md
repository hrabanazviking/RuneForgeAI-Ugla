# Q4-043 RECORD — DFlash2 drafter port + grading vs the Q4-039 floor

- Coordinator: C4-R4 (Phase 5 continuation; keeper tick 2026-12-18 ~10:58 EST mustered C4-R4 because C4-R3 stopped at execution timeout with this slice graded and green but uncommitted/unbanked).
- Host: purpleraider only. Worktree: ~/src/gufo-q4-043, branch yrsa/q4-043-dflash2, based on integrated main 07b6058823f62f8902147c364b85ce779a6d500c (Qwen4 main-line 40/72; Q4-042 banked at ed2bb042, verdict CLOSED).
- Bench dir: ~/src/gufo-f16-bench/qwen4/q4-043/ (SCOPE.md, grade.cpp, grade.cmake, build.sh, build.log, run-grade.sh, grade.log, battery.sh, battery.log, run-fixed/, run-repetition/).
- Scope correction (from SCOPE.md / c4-evidence): this was NOT a from-scratch port. The qwen4exp DFlash2 executor is already in fork main via Q4-023, cmp-identical to upstream pin 3a21d3c3. The slice's real work: port the missing tests, acquire the drafter GGUF, grade it for the first time.
- Test port (verbatim, upstream pin 3a21d3c3): tests/families/qwen/qwen4exp/dflash2_ops_test.cpp (840 LOC), dflash2_policy_test.cpp (394 LOC), dflash2_gemv_bench.cpp (120 LOC, EXCLUDE_FROM_ALL); registered in tests/families/qwen/qwen4exp/CMakeLists.txt (qwen4exp.dflash2_policy host/CPU test; qwen4exp.dflash2_ops HIP/GPU test, fork-spelled link set following Q4-024).
- Drafter: /mnt/vault/models/gguf/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf, sha256 a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac (verified in grade.log at run start).
- Trunk: /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf. Greedy (temp 0). Grade run flock-held (~/src/.gufo-sr-gpu.lock), MemAvailable 79,405,540 kB at grade start (grade.log); C4-R4 re-check 2026-12-18 10:59 EST: MemAvailable 121,384,172 kB, flock FREE.

## Fixed prompt (64 tok) — grade.log, 2026-12-18T10:05:58-05:00 run, END 10:52:12
- control_a: 1.74945 s, 36.583 t/s, drafted 0 / accepted 0.
- dflash: 0.743576 s, **86.0705 t/s**, cycles=18, drafted=52, accepted=46, **acceptance 88.4615%** (lookup 0 / 0).
- control_b: 1.73294 s, 36.9315 t/s.
- Byte-identity: fixed_identical=1, fixed_vs_baseline=1, fixed_fired=1. **FIXED_GATE=PASS** (FIXED_EXIT=0).

## Repetition prompt (96 tok) — grade.log
- control_a: 1.94261 s, 49.4181 t/s.
- dflash: 0.760499 s, **126.233 t/s**, cycles=10, drafted=96, accepted=86, **acceptance 89.5833%**. Lookup sub-counts inside the same speculative session: 82 proposals / 72 accepted.
- control_b: 1.89568 s, 50.6414 t/s.
- Byte-identity: rep_identical=1, rep_fired=1. **REPETITION_GATE=PASS** (REPETITION_EXIT=0).

## Verdict vs the Q4-039 floor (decisive comparison: repetition)
- Floor (Q4-039, recorded in grade.log): lookup 89 proposals / 76 accepted, acceptance 85%, **134.3 t/s**, controls 49.7 / 49.9 t/s.
- Acceptance: **ABOVE floor** — 89.58% vs 85%; accepted 86 vs 76 (on 96 drafted vs the floor arm's 89 lookup proposals).
- Speculated t/s: **BELOW floor** — 126.23 t/s vs the floor's 134.3 t/s. The DFlash2 arm is 2.55x its own same-build plain control (49.42 t/s) and its output is byte-identical, but on throughput it does NOT beat the lookup floor on this run, and that is recorded plainly, without softening (Law 8 / Roadmap Law 8), exactly as Q4-041 recorded the same shape of result for the MTP sidecar (90.38 t/s).
- Plain statement: DFlash2 works as a drafter on Heretic weights (real drafts, real accepts at the highest acceptance of any candidate graded so far, output unchanged, ~2.4–2.6x plain greedy on both prompts) and is BELOW the Q4-039 lookup floor on speculated t/s. It is the closest candidate to the floor. This verdict feeds Q4-044; no drafter is default without beating the floor.

## Neighbour battery (battery.log)
- ctest -R qwen4exp: **21/21 passed, CTEST_EXIT=0**, 2026-12-18T10:57:37-05:00 (battery now enumerates 21 qwen4exp tests, was 19 — the 2 new dflash2 tests, qwen4exp.dflash2_policy and qwen4exp.dflash2_ops, are in and passed). Build: build.log, BUILD in the nix dev shell.

## Banking (C4-R4)
- C4-R4 re-verified from disk before banking (2026-12-18 ~11:00 EST): worktree clean apart from exactly the dflash2 test port above (CMakeLists.txt +23, 3 new files); grade.log gates PASS; battery.log 21/21 CTEST_EXIT=0; git ls-remote fork: main = 07b60588, yrsa/q4-042-nextn-verdict = ed2bb042, no yrsa/q4-043-dflash2 remote branch existed before this push.
- Commit + push with explicit refspec and ls-remote verification are recorded in the C4-R4 completion record at ~/src/gufo-f16-bench/qwen4/C4R4_PHASE5_CONTINUATION_RECORD.md. No push to main by C4-R4.

## Founder-gated items untouched
F16-183, F16-182, Qwen4 fine-tune — none touched. Resident note, recorded honestly: the predecessor records name resident gufo-main PID 1259867 on port 18100; at C4-R4's checks (10:59–11:0x EST) that PID did not exist (/proc/1259867 absent) and nothing listened on port 18100; the gufo-resident supervisor (python3 gufo_supervisor.py, PID 1842) was present. C4-R4 touched nothing resident-related and made no attempt to start, stop, or alter any resident process — the discrepancy is flagged here and in the C4-R4 completion record for the keeper/founder, not acted on.
