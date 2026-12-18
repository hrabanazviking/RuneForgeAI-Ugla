# Q4-050 Prefill optimisation (profile-first)

Phase 6 continues. Profile-first slice: prefill throughput on the
real Heretic GGUF is measured before any optimisation is attempted,
and every prefill path is gated byte-identical, by the new
qwen4exp.prefill_profile gate (tests/families/qwen/qwen4exp/
prefill_profile_test.cpp, fork-authored, pattern after the Q4-048
continuation gate).

## Profile (purpleraider, gfx1151, nix dev shell, flock-held)

Fixed token stream (the Q4-032 sentence tiled), engine Session::Sync,
best of 2 runs (q4-050/run.log):
- 256 tokens:  0.145 s, 1767 t/s
- 1024 tokens: 0.355 s, 2883 t/s
- 2048 tokens: 0.638 s, 3210 t/s
- 4096 tokens: 1.381 s, 2965 t/s
Serving-runner Prefill at 4096 (scheduler budget = the whole prompt):
1.354 s, 3024 t/s -- +2.0% over engine Sync at the same length.

## Findings and verdict

- Per-token prefill throughput rises to a peak at 2048 tokens and
  dips ~8% at 4096, where the prompt reaches the narrow-pass chunk
  capacity (PrefillCapacity 4096, through 4224 with the tail rows).
  The upstream chunk geometry (4096 narrow / 14208 wide, next-chunk
  prefetch) is already measurement-tuned (engine.cpp header notes);
  the profile gives no evidence for a fork-side chunk change, and an
  unproven kernel or geometry tweak is not shipped on this evidence.
- The optimisation the profile does support is already the serving
  road: the runner's Prefill, given a whole-prompt budget, takes the
  wider passes available to a lone prompt and beats raw engine Sync
  by +2.0% at 4096 tokens. Serving callers should prefill through
  the runner (Q4-047 road), not bare Sync.
- Follow-up named for Q4-051/Q4-054: profile the 4096 boundary
  directly (pass-width trace at 3072/4096/6144) before any chunk
  geometry change is proposed.

## Byte-identity gate (490 checks, TEST_EXIT=0)

- At every profiled length, whole-prompt Sync and split Sync (first
  half, then the full prompt -- the extension path feeds only the
  tail) produce identical next-16 greedy tokens.
- The fixed 5-token Q4-032 prompt reproduces the baseline's 64
  tokens exactly after prefill.
- Battery at slice: qwen4exp 24/24, CTEST_EXIT=0 (q4-050/battery.log).
