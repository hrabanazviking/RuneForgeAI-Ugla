# Q4-047 Serving runner ported

Phase 6 opens. The serving runner (ext::TextModelRunner) for qwen4exp is
proven end-to-end on the real Heretic GGUF by the new
qwen4exp.serving_runner gate (tests/families/qwen/qwen4exp/
serving_runner_test.cpp, fork-authored, pattern after the llama runner
test): a single session is created through CreateQwen4expTextRunner,
bound through the component cache, and serves greedy output.

## Gate results (purpleraider, gfx1151, nix dev shell, flock-held)

- Runner created with the Q4-044 decision as the serving speculation
  default: prompt-lookup (kLookup, max 7 / min 1 draft tokens); no
  neural drafter is default. Descriptor max_context 4096, vocab 248320.
- Chat path (Q4-005 template verdict): RenderPrompt renders the Qwen4
  chat template (im_start framing, user content carried);
  RenderAndTokenize returns 17 tokens for the fixed chat request and
  CountPromptTokens agrees exactly.
- Served greedy output for the Q4-032 fixed prompt ("The capital of
  France is", runner-tokenized to the Q4-032 IDs 760 6511 314 9338 369)
  is byte-identical to the Q4-032 engine baseline: all 64 generated
  token IDs match q4-032/run/generated.csv and the decoded text matches
  byte for byte. 149 checks passed, TEST_EXIT=0
  (~/src/gufo-f16-bench/qwen4/q4-047/run.log).
- Neighbour battery at this slice: qwen4exp ctest 22/22 passed,
  CTEST_EXIT=0 (~/src/gufo-f16-bench/qwen4/q4-047/battery.log) -- the
  21 Phase 5 tests plus the new serving_runner gate.

## Bug found and fixed in this slice (Household Law 5)

The lookup-default runner could not bind a serving session at all:
ContinuationAdapter's constructor rejected SessionMode::kSpeculative
whenever the model had neither an MTP sidecar nor a DFlash2 drafter,
so a prompt-lookup runner (speculative_ = true via use_lookup) threw
"invalid qwen4exp adapter configuration" from
CreateComponentCacheResources. The executor's own predicate already
defines speculative sessions as MTP, DFlash2, or prompt lookup
(Executor::speculative()). The adapter guard now uses that predicate,
and the continuation identity's speculative-kind field now labels
prompt lookup distinctly (3) instead of falling through to the
DFlash2 label (2); MTP (1) and DFlash2 (2) labels are unchanged.
Files: src/families/qwen/qwen4exp_engine/continuation_adapter.cpp.

## Limits

One session, one fixed prompt, greedy only -- the Q4-032 gate's own
limits carry over. Multi-session serving is Q4-049; speed is Q4-052.
Founder-gated, untouched: F16-183, F16-182, Qwen4 fine-tune.
