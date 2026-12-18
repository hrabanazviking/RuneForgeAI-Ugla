# Q4-041 RECORD — Sidecar acceptance grading vs the Q4-039 floor

- Coordinator: C4-R2 (Phase 5 integration retry; keeper tick 2026-12-18 ~09:12 EST)
- Host: purpleraider only. Worktree: ~/src/gufo-q4-041, branch
  yrsa/q4-041-sidecar-grading, based on integrated main 07b60588
  (Q4-039 + Q4-040 on main; Qwen4 40/72).
- Bench dir: ~/src/gufo-f16-bench/qwen4/q4-041/ (SCOPE.md, grade.cpp,
  grade.cmake, build.sh, build.log, run-grade.sh, grade.log, battery.sh,
  battery.log, run-fixed/, run-repetition/).
- Harness: grade.cpp extends the Q4-040 bind harness (DEFER-include
  pattern) with timing, the Q4-039 repetition arm, and plain-greedy
  control arms (A/B/A). Engine path only; no CLI grading (Q4-040
  probe-misrouting base defect). Builds in the nix dev shell;
  grade run flock-held, MemAvailable 79,098,116 kB at start.
- Sidecar: /mnt/vault/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf,
  sha256 09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6
  (re-verified at run start; matches Q4-040 record).
- Trunk: /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf.
  Sidecar arm: mtp_model_path bound, kSpeculative, max_draft_tokens=7.
  Control arms: drafterless load, kAutoregressive. Greedy (temp 0).
  Timing covers the decode loop only (post-Sync), Q4-039 convention.

## Fixed prompt ("The capital of France is", 64 tok) — grade.log
- control_a: 1.744 s, 36.71 t/s.
- sidecar: 0.885 s, **72.36 t/s**, cycles=20, drafted=66, accepted=44,
  **acceptance 66.7%** (lookup 0 / 0 — no lookup proposals, as expected
  on this prompt).
- control_b: 1.279 s, 50.04 t/s.
- Byte-identity: sidecar == control_a == control_b == Q4-032 pinned
  baseline csv. **FIXED_GATE=PASS** (FIXED_EXIT=0).
- Vs the Q4-039 fixed floor (0 proposals / 0 accepted by construction):
  the sidecar drafts and accepts real tokens where lookup cannot fire
  at all — above the floor on every fixed-prompt measure.

## Repetition prompt (sentence x3, 96 tok) — grade.log
- control_a: 1.996 s, 48.09 t/s.
- sidecar: 1.062 s, **90.38 t/s**, cycles=11, drafted=98, accepted=85,
  **acceptance 86.7%**. Lookup sub-counts inside the same speculative
  session: 89 proposals / 76 accepted — exactly the Q4-039 floor counts.
- control_b: 3.801 s, 25.26 t/s (slow arm; the box was contended by the
  founder-gated resident throughout — control spread 25-50 t/s across
  the run is recorded as measured, not smoothed).
- Byte-identity: sidecar == control_a == control_b.
  **REPETITION_GATE=PASS** (REPETITION_EXIT=0).

## Verdict vs the Q4-039 floor (decisive comparison: repetition)
- Acceptance: **ABOVE floor** — 86.7% vs 85%; accepted 85 vs 76;
  drafted 98 vs 89.
- Speculated t/s: **BELOW floor** — 90.38 t/s vs the floor's 134.3 t/s
  (lookup-only arm, Q4-039 run). The sidecar arm is 1.88x its own
  same-build plain control (48.09 t/s) and its output is byte-identical,
  but on throughput it does NOT beat the lookup floor on this run, and
  that is recorded plainly, without softening (Law 8 / scope gate):
  the MTP sidecar works as a drafter (real drafts, real accepts,
  output unchanged, faster than plain greedy on both prompts) and is
  BELOW the Q4-039 lookup floor on speculated t/s.

## Neighbour battery (grading build tree, battery.log)
- Build of the 19 qwen4exp test targets: BUILD_EXIT=0.
- ctest -R qwen4exp, flock-held: **19/19 passed, CTEST_EXIT=0**
  (2026-12-18T09:55:02-05:00).

## Founder-gated items untouched
F16-183, F16-182 (resident PID 1259867 ran throughout; never touched),
Qwen4 fine-tune.
