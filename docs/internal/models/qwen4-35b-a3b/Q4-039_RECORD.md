# Q4-039 RECORD — N-gram / prompt-lookup floor (Phase 5 opener)

Tree: branch `yrsa/q4-039-ngram-floor` off 34c8b153 (fork main at slice start).
Worktree ~/src/gufo-q4-039 on purpleraider. Bench dir
~/src/gufo-f16-bench/qwen4/q4-039/. Executed by the release coordinator
2026-12-18 under Volmarr's release order (~05:02 EST).

## The gap (three layers, all evidenced from source at 34c8b153)

C4's staging named the surface gap: the fork carries the full speculative
stack (src/core/speculative/prompt_lookup.hpp, verifier, draft backend;
Session::SpeculativeStats tracks lookup/lookup_accepted), but
Session::PrepareDecode only calls AppendLookup inside the neural-drafter
branch, so a lookup-only cycle can never fire on the drafterless Heretic
trunk, and ModelOptions has no lookup-only flag. Source recon found the
gap is three layers deep:

1. **Session layer** — PrepareDecode's drafterless early return
   (engine.cpp): chain = {anchor}, AppendForcedSpan, return. AppendLookup
   is never reached without MTP/DFlash2.
2. **Executor session gate** — rocm Executor::CreateSession hard-errors
   for SessionMode::kSpeculative when `speculative()` is false, and
   `speculative()` was `has_mtp() || dflash2()` only. Model::Load also
   sized max_logit_rows/max_speculative = 1 for a drafterless model, so
   PrepareDecode's cap was 1 and no verification width existed.
3. **Executor scratch** — the verification scratch (mtp_ids, mtp_argmax,
   mtp_token, draft_head_ids) was allocated only
   `if (model.has_mtp() || e->dflash2())`; GreedyMtpPredictions fails with
   "invalid greedy MTP verification request" when mtp_ids is null.

Everything downstream was already generic: FinishDecode's audit counts
lookup proposals for any speculative pending (the copy-width adaptation
block already anticipates copy-only cycles), Rollback is
session.spec_tokens_-driven, Forward(kVerify) gates only on max_verify,
and DecodeStep already dispatches ForwardWide for chains wider than
max_verify.

## The fix (6 files, +107/−15, default-OFF everywhere)

- `ModelOptions.prompt_lookup` (engine.hpp) and
  `rocm::Executor::Options.prompt_lookup` (executor.hpp), documented as
  Q4-039. Off by default; with a neural drafter present, lookup only
  trails the neural drafts as before and the flag changes nothing.
- `Executor::speculative()` now includes prompt_lookup, so a lookup-armed
  load may create kSpeculative sessions; the verification-scratch
  allocation condition is extended identically.
- Model::Load sizes speculative rows (max_logit_rows =
  min(max_batch, max_draft_tokens+1)) when lookup is armed, and passes
  the flag to the executor.
- PrepareDecode: a lookup-only cycle ahead of the drafterless branch —
  a trial PendingDecode seeded with the anchor, configured exactly as
  the speculative branch configures a drafted cycle (sampled/greedy
  verification modes, grammar cap, wide-copy widening), extended by
  AppendLookup; committed only when a copy actually extends the chain,
  otherwise the ordinary step runs untouched. Jointly planned
  (batch_drafts) and head-deferred cycles are excluded and keep the
  established behaviour.
- Wiring: runner.cpp accepts TextSpeculativeBackend::kLookup in
  CreateRunner and the typed-API overload (previously rejected with
  "HTTP models support MTP and DFlash2 speculative decoding") and arms
  speculative sessions for it; drivers.cpp accepts `--speculative lookup`
  in the prompt/chat and bench drivers and fills .prompt_lookup (the CLI
  parser and speculative_settings already mapped the spelling).

## Gate evidence (real model, real end-to-end runs, flock-held)

Harness q4_039_generate (bench dir; Q4-032 DEFER-include pattern) drives
Session::DecodeStep greedily. Model: Qwen4-35B-A3B-Heretic-Q8_0.gguf
(sha256 ea8d8436…, C8-pinned).

**Fixed-prompt gate (the slice gate)** — prompt "The capital of France is",
64 tokens, vs q4-032/run/generated.csv (gate.log 07:48 EST, gate2.log
08:11 EST, two independent runs, identical outcome):
- control_a / lookup / control_b all byte-identical to the pinned CSV:
  **GATE=PASS**.
- Speculative counters are 0 in every arm, and that is the honest floor
  for this text, not a defect: PromptLookup requires a >=12-token exact
  context match, and the fixed prompt's continuation changes the country
  name every line, so no 12-token context ever repeats — no copy exists
  to propose. t/s ~50 in all arms, as expected when nothing fires.

**Mechanism proof (repetition mode)** — prompt = "The quick brown fox
jumps over the lazy dog. " ×3, 96 tokens (gate2.log):
- rep_lookup: **cycles=9, lookup=89, lookup_accepted=76 (85%)**,
  0.715 s = **134.3 t/s**; controls 49.7 / 49.9 t/s (1.93 s each).
- Output byte-identical across lookup and both control arms:
  **REPETITION_GATE=PASS**. Lookup-only speculative decoding works
  end-to-end on the drafterless trunk at ~2.7× the plain greedy rate on
  copy-friendly text, with output unchanged.

**Neighbour battery** — c4-battery.sh against the patched tree:
**19/19 qwen4exp tests passed, EXIT=0**
(c4-recon/runs/gufo-q4-039-20261218-054423.log).
**Build** — full gpu-test preset build of the patched tree: the only
failures are the two known base defects in other families
(qwen_image_21_weight_upload_test HIP #error, inference_backend_gpu_test),
identical to the pristine-base C6 baseline build (build-tests.log).

## Verdict

Q4-039 COMPLETE. The prompt-lookup floor exists: a drafterless model can
now run lookup-only speculative decode behind a default-off option,
byte-identical to plain greedy, with acceptance and t/s recorded above.
Q4-041 grades the MTP sidecar's acceptance against this floor (the
fixed-prompt floor is 0 proposals by construction; the repetition floor
is 89 proposals / 76 accepted at 134.3 t/s).
