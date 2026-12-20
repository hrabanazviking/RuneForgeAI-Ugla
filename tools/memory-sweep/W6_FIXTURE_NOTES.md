# W6 — Fixture Generator + Tokenizer Counter (MC9, M5 staging)

- Worker: W6, MC9 crew. Host: purpleraider. Date: 2026-12-19.
- Scope honoured: NO engine runs, NO GPU work, no inference. The quarantined
  heretic-ple-off.MALFORMED.gguf was never touched. The resident supervisor
  was never touched. sequence.json was NOT modified (sha256 verified before
  and after: aa98d6360714a6c8f467004344b0bcbd732cae60f48f2b48759ba1a3960d70cb).

## Crash gates (checked before build)
- Uptime 41 min (>= 30 required), load 1.69/3.37/2.25 and falling,
  MemAvailable 118,101,988 kB (~112.6 GiB, > 100 GiB required). PASS.
- Build ran only inside the nix dev shell, holding
  flock ~/src/.gufo-sr-gpu.lock. Preset restored afterwards
  (cmake --preset gpu-test -UCMAKE_PROJECT_TOP_LEVEL_INCLUDES;
  gufo-q4-060 git status clean, cache contains no TOP_LEVEL_INCLUDES).

## What was built
1. In-tree probe (the bounded build task, W4 S1.5/S4.1):
   target qwen4_35b_a3b_reference_probe from
   ~/src/gufo-q4-060/tests/families/qwen/qwen4exp/reference_probe.cpp
   -> ~/src/gufo-q4-060/build/gpu-test/tests/families/qwen/qwen4exp/qwen4_35b_a3b_reference_probe
2. File-input variant (W4 S1.5 staging tweak + S4.4 split):
   mc9/tok_tool.cpp + mc9/tok_tool.cmake (injected via
   CMAKE_PROJECT_TOP_LEVEL_INCLUDES, q4-032 pattern; links gufo_qwen_text +
   gufo_core). It uses ONLY GgufReader::OpenFile +
   QwenTokenizer::CreateFromGguf — no ModelWeights::Bind, no NgramTable,
   no tensor load. Modes: count (file -> exact count) and make
   (overshoot body + oracle tail -> truncate token vector -> decode ->
   re-encode -> assert == target; small splice-offset search, unused in
   practice: every fixture hit exact at offset 0).
   Binary: ~/src/gufo-q4-060/build/gpu-test/w6_tok_tool
3. fixtures/gen_fixtures.py — survey-record generator (house pattern from
   ~/src/gufo-sr8-soak/gen_prompt.py, license-clean, deterministic, no RNG),
   oracle Record 7 -> HARROW-1007, tail = 38 tokens, included INSIDE every
   target budget (oracle_tail_included: true). BOS/EOS policy: add_bos=false,
   add_eos=false (QwenTokenizer defaults, per W4 S3.2).

## How counting was proven
- Cross-check: tok_tool count of 'The capital of France is Paris.' = 7;
  reference_probe --tokenize-only on the same string = 'prompt tokens (7):
  760 6511 314 9338 369 11751 13'. Both report vocab=248320.
- Per-fixture make output (body truncated, tail appended, decode, re-encode):
  [32k]   offset 0 body_take 32730  final_count 32768  bytes 129928
  [128k]  offset 0 body_take 131034 final_count 131072 bytes 509502
  [262k]  offset 0 body_take 262106 final_count 262144 bytes 1012701
  [500k]  offset 0 body_take 499962 final_count 500000 bytes 1925771
  [short] offset 0 body_take 90     final_count 128    bytes 558
- Independent verification: a separate tok_tool count invocation re-encoded
  each written file from disk; every count == target exactly (asserted in
  gen_fixtures.py). sha256sum + wc -c re-run from disk after generation.
- Determinism (W4 S3.2 step 5): regenerated into a scratch dir; all five
  sha256 identical to the banked fixtures.
- W4 S4.3 first measurement: soak146/prompt64k.txt under the Qwen4 tokenizer
  = 65,022 tokens (vs 64k Ministral nominal / 64,721 Gemma served).
  Measured ratio for this text under Qwen4: ~3.93 B/token at 500k
  (1,925,771 B / 500,000 tok); 32k file: 3.96 B/token.

## Fixtures (fixtures/, verified from disk)
| name | tokens | bytes | sha256 |
|---|---|---|---|
| 32k | 32768 | 129928 | 7ea88ff27f163a573bfaac226f05ee1ac8092bedf6ce9b3a9dd4d45f52305c1b |
| 128k | 131072 | 509502 | 43964157024ccf6900e9d1429250e507f7e37401a166f4742dd1331f5bb7ced4 |
| 262k | 262144 | 1012701 | 901098ba3df1b41e99675b4fff243df7e2ca48419e79acc1a9832486a3394cae |
| 500k | 500000 | 1925771 | 9280afe5173ce9f7d26d9fd9711d691ece0ace3caf462cb48a98eeda8ce61e6d |
| short | 128 | 558 | 3094bc03ed1bd700720080698ce3ff2eeca81ab5a23873268c9af7500d3bf938 |

manifest.tsv (name,tokens,path,sha256 + header) and manifest.json delivered;
server_verified_tokens = PENDING for every fixture (server verification is
sweep pre-flight work, NOT done here — no engine run).

## Deviations from W4 (and why)
1. Counter split (W4 S4.4, anticipated): the stock reference_probe calls
   ModelWeights::Bind and opens the PLE NgramTable before tokenizing. The
   file-input harness therefore splits to GgufReader + CreateFromGguf only,
   exactly the fallback W4 names. The stock probe was still built and used
   for the cross-check above.
2. manifest.json server_verified_tokens is the string PENDING (per tasking)
   where W4 S3.4 sketches null; same meaning, harness-facing.
3. SHORT FIXTURE ORACLE LIMIT (flagged for coordinator): at 128 tokens the
   house head (~52 tok) + oracle tail (38 tok) leave 90 body tokens —
   Record 0 complete + Record 1 partial. The Record 7 line (HARROW-1007)
   arithmetically cannot fit alongside head+tail at this size, so the short
   fixture carries the oracle QUESTION verbatim but its answer line is not
   in the body. The four large fixtures each contain HARROW-1007 exactly
   once (grep-verified). If the sweep needs the short leg's answer in-body,
   the head or tail must shrink for that one file — a design call, not made
   unilaterally here.
4. W4 S3.4 also sketches a manifest.sha256 file; the tasking deliverables
   list manifest.tsv + manifest.json only, and manifest.tsv already carries
   every fixture sha256 (the harness verifies against it). Not produced.
