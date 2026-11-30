# SmolLM2-1.7B quality

No grading run exists yet (no forward; F3 owns the first
matched-token grading vs the CPU oracle).

Prior evidence from Aesir's record (dossier 01 section 1.2), CPU
backends: SmolLM2-1.7B-Instruct-heretic-i1 ladder Q4_K_M, Q6_K,
Q5_K_M, Q3_K_M, IQ2_M, IQ1_S -- all CORRECT; IQ2_M PROVEN faithful
(teacher-forcing rank band); IQ1_S CORRECT-as-faithful in the
coherence class (token-exact parity is not proven by construction,
D-01 -- grade under the T3 coherence criteria).

## F3 grading (2026-11-30, this branch; full record: F3_RECORD.md)

Oracle: llama.cpp on this machine (`llama-server` dd6b945, -ngl 0),
RAW prompts, teacher-forcing on the oracle's greedy history.

- **IQ2_M -- PASS (Aesir band).** P1 "The capital of France is",
  20 steps: rank-0 18/20, rank<=2/sub-logit 20/20, mean gap 0.022,
  max gap 0.408. P3 structured, 13 steps: rank-0 13/13
  (token-exact incl. EOS; the oracle's own output is exactly
  `{"city": "Paris", "country": "France"}`). Combined band
  33/33 = 100% >= the 95% faithful band. Free-running greedy P1:
  coherent factual loop (" Paris. The capital of France is
  Paris." repeated) -- the file's raw greedy class.
- **IQ1_S -- COHERENCE-FAITHFUL (T3 class; token-exact not
  demanded, D-01).** Reference generation on the same file opens
  " often described as the while; ..." (T3's filed sample opens
  identically) and stops at EOS; Gufo generates " theateau, but
  the same as above." + EOS: sentence-shaped, one degraded token
  blend, clean stop -- the reference's own 1-bit behaviour class.
  Dequant bit-exactness for this file: T2/T3 banked (1.71B
  elements, max diff 0).
- **Failure kept visible:** F3's first gate run (split-half NeoX
  RoPE) FAILED both prompts (band 75% / 53.8%). Bisect proved the
  family's GGUF Q/K layout takes interleaved pairing; fixed and
  re-graded to the PASS above. Full bisect table in F3_RECORD.md.
- Speculative: NOT APPLICABLE for both files (no MTP/draft tensors
  in the 218-tensor census; see F3_RECORD.md gate part (e)).
- HTTP gate (part d): TODO -- no llama serve path exists yet
  (driver refuses by name pending the smollm tokenizer parity
  corpus). No HTTP number is claimed.

## F4 serving rows (2026-11-30, this branch; full record: F4_RECORD.md)

- **Tokenizer parity -- PASS.** smollm BPE vs llama.cpp /tokenize
  (dd6b945, same file): 21/21 corpus rows byte-exact id parity
  (chat-template text, code, punctuation runs, unicode, byte
  fallback, long words, digit-split numbers, contractions,
  whitespace classes) + decode roundtrip byte-exact on every row.
  Two early divergences were filed and closed as FIXTURE class
  (C++ hex-escape merging in the generated corpus, not tokenizer
  divergences); the regenerated fixture is fully byte-escaped.
- **GPU grading cross-check -- PASS.** GPU forward vs the proven
  CPU forward on IQ2_M: hidden cosine 1.000000, next-token 7042
  on both (the F3 oracle's top-1), greedy continuation agreement
  12/12. Per-layer prefill-vs-decode bisect cosine 1.000000 at
  all 24 layers (head_dim 64 is a real kernel instantiation;
  prefix-sensitivity audit max_diff 19.85 -- no no-op).
- **Serve-path spot-proof -- PASS (driver surface).** Through
  `gufo prompt` (GPU): P1 reproduces F3's filed free-running
  greedy exactly (" Paris.\nThe capital of France is Paris." loop);
  P3 structured-JSON reproduces the F3 token-exact row
  ` {"city": "Paris", "country": "France"}` + EOS (12 generated +
  EOS = the filed 13/13). Chat driver renders the file's own
  ChatML template and answers coherently. A raw (untemplated)
  "Hello, who are you?" emits EOS immediately on BOTH Gufo and
  llama-cli -- the file's own raw behaviour, not a defect.
- **Gate part (d), HTTP leg -- NOT LANDED, named.** The HTTP
  server refuses this provider by name ("No text provider found
  for model architecture"): `InferenceBackend::load` requires a
  `create` runner factory, and llama registers none. The missing
  piece is a full TextModelRunner (family precedent:
  qwen/runner.cpp 1542 lines, loom_runner.cpp 1678,
  inkling2/runner.cpp 2402) with its component-cache state. The
  in-process bench numbers (BASELINE.md F4 section) are the
  gate's measured column until the runner lands; no HTTP number
  is claimed.

## F5 gate part (d) -- HTTP serve path (2026-11-30; F5_RECORD.md)

The TextModelRunner landed (src/models/llama/runner.cpp), so the
HTTP column F3/F4 left named is now measured. Side instance of
`gufo serve llm` on spare port 18097 (resident never touched),
-j 2, torn down after each rung, port verified clear. Method (the
dense gate's): pp from time-to-first-token on a 2040-token prompt,
tg from the following 127 streamed tokens; exact counts from the
responses' usage. Greedy (temperature 0) throughout.

- **IQ2_M -- HTTP pp2048 148.29 / tg128 58.85 t/s.** Against the
  in-process GPU bench (149.24 / 58.84): the serve path costs
  nothing measurable. Reference columns (same machine/file,
  llama-bench dd6b945): Vulkan ngl 0 pp128 2530.30 / tg32 105.65
  (F3, filed); CPU (16 threads, Vulkan hidden) pp128 1156.32 /
  tg32 107.21 (F5). Backends named per column, never blended:
  Gufo's pp trails both reference pp columns (dequant-fallback
  prefill, BASELINE.md pocket 1) and its tg-at-depth sits between
  the reference tg32 figures' class.
- **IQ1_S -- HTTP pp2048 146.79 / tg128 62.91 t/s** (in-process:
  144.83 / 61.30). Reference columns (llama-bench dd6b945):
  Vulkan ngl 0 pp128 2547.69 / tg32 131.76; CPU 16 threads
  pp128 1151.84 / tg32 127.60 (both F5).
- **Serve-path fidelity spot-proofs -- PASS (IQ2_M).** P3 through
  /v1/completions reproduces F3's token-exact row
  ` {"city": "Paris", "country": "France"}` with finish_reason
  stop (12 completion tokens + EOS, the filed 13/13 shape).
  Determinism: P1 greedy twice through HTTP is byte-identical,
  and the text is F4's filed free-running loop. Chat through
  /v1/chat/completions (the file's ChatML template): "The capital
  of France is Paris.", finish stop. Usage counters report
  draft_tokens 0 / draft_tokens_accepted 0 -- no speculation ran
  and none is implied.
- **IQ1_S spot-proofs -- coherence class, as graded in F3.** P1
  through HTTP opens with F3's filed reference sample verbatim
  (" theâteau, but the same as above." + EOS) and is
  byte-identical across repeats. P3 and chat on this 1-bit file
  are degenerate ("Big Big..." to the token limit; "smile|smile|
  smile") -- the file's own behaviour class at this rung,
  recorded as measured, not dressed as a pass: token-exactness
  was never this rung's claim (D-01).
- **Gate part (e) -- CLOSED with the fixed verdict, now enforced
  at load.** `gufo serve llm --speculative mtp` on IQ2_M refuses
  verbatim: "llama speculative backend 'mtp' is unavailable for
  this model: the artifact carries no MTP/nextn or draft tensors
  (llama family gate part (e) verdict) and no draft model exists
  for it". Prompt lookup is not wired in this runner either:
  DecodeStep is the shared SelectNext/Advance path and reports
  zero draft/lookup counters by construction.
- **The family's five-part gate is now CLOSED: (a) census (F3),
  (b) grading (F3), (c) this file (F3+F4+F5), (d) HTTP (F5),
  (e) speculative fixed verdict (F3, load-enforced F5).**
