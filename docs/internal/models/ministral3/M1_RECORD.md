# Slice M1 — the Mistral delta: stage records

## Stage 1 — census + admission shape (2026-11-30)

- Artifact pinned + verified (CENSUS.md): official Mistral repo,
  Q4_K_M, sha256 9ed150d4…f5f8, size exact.
- Census parsed in full from the real file (CENSUS.md): arch
  mistral3; YaRN factor 16 / orig ctx 16384 / betas 32,1 / log-mul
  1.0; attention temperature scale 0.1; NO sliding window; tekken
  tokenizer; Q6_K embedding (L-5); tied head; 236 tensors.
- Admission shape: **variant within the llama family** (reasons in
  CENSUS.md). Config extraction generalised to arch-prefixed
  metadata for {llama, mistral3} + the scaling/temperature facts;
  IsValid refuses non-yarn scaling by name, yarn without
  factor/orig-ctx, and attn-temp without orig-ctx.
- Probe + weights tests extended: synthetic mistral3 admissions /
  refusals (probe cases o–s) + real-file census checks; binder
  reconciles the real file 236/236 with GPU route gap exactly
  {Q4_K, Q6_K}. Llama rows unchanged and green.
- Battery (cpu-test): llama_probe_test OK (real SmolLM2 + real
  Ministral env checks run), llama_weights_test OK (same).

## Stage 2 — the delta build (2026-11-30)

- **YaRN RoPE** (`llama_config/rope_math.hpp`, shared by both
  forwards): LlamaRopeMath derives freq_scale 1/16, ext_factor 1,
  attn_factor (llama.cpp context wiring incl. the log-mul quotient
  and the 1/(1+0.1 ln 16) cancellation), and the truncated yarn
  correction dims [20, 37] for this file from config facts; the
  per-pair curve is ggml's rope_yarn. CPU forward applies it in
  ApplyRope; GPU gets RopeYarnKernel +
  LaunchLlamaRopeInterleavedScaled (plain files reduce exactly to
  the F3 kernel: freq_scale 1 / ext 0 / attn 1).
- **Attention temperature**: Q scaled after RoPE by
  log(floor(pos/16384)+1)*0.1+1 on both paths (GPU: post_scale in
  the rope launch, Q only). Exactly 1.0 below 16384.
- **GPU routes Q4_K + Q6_K admitted** (weights.cpp +
  HostHasGpuRoute): decoders already existed in the shared
  quant_ops.hpp (Sub16 route); admission followed the T1a proof --
  llama_hip_quant_ops_test grades real Ministral rows (attn_k Q4_K,
  token_embd Q6_K) + PRNG rows BIT-EXACT (max abs err 0) vs the CPU
  dequant oracle, GEMV max rel err 1.6e-7.
- **Tekken tokenizer**: pre-tokenizer implemented from Mistral's
  pattern as llama.cpp spells it (case-class word alternatives,
  single-digit numbers, punctuation + [\r\n/]* tails, \s*[\r\n]+
  and \s+(?!\S) whitespace forms), BPE over the file's merges +
  the ignore_merges whole-fragment shortcut. Parity corpus vs
  llama-tokenize (dd6b945, --no-bos, parse_special): **28/28 rows
  byte-exact id parity + decode roundtrips**. Chat renderer:
  mistral3 shape ([SYSTEM_PROMPT]/[INST], file's own default
  system text extracted from its template, {today} literal as
  minja renders it); unsupported roles refuse by name.
- **Runner**: --enable-yarn is now a file-fact check -- refused by
  name on files without yarn facts; yarn files serve with scaling
  from metadata regardless of the flag.
- **Forward unit proofs** (llama_forward_test): yarn sensitivity
  cos(plain, yarn@40) = 0.9817 with orig_ctx 32; yarn == plain at
  position 0 exactly; attn-temp == plain below the floor exactly,
  cos 0.999715 past it. No-op audit pattern, all named.
- Battery: cpu-test llama_probe/weights/routes/forward/tokenizer
  all PASS (real-file env checks on); gpu-test
  llama_hip_quant_ops/llama_gpu_forward/llama_runner all PASS
  (SmolLM2 regression rows unchanged).
- Note: tools/ci/check-format.py reports violations in pre-existing
  files at base (quant_ops.hpp, ggml_dequant.cpp, iq fixture gate);
  a clang-format --fix pass was tried and reverted -- it rewrites
  large pre-existing regions under this clang version. Stage-2
  files keep the family's existing hand style.

## Stage 3 -- the gate + the S-104 length leg (2026-11-30)

Gate driver: tests/models/llama/m1_gate_tool.cpp (target
llama_m1_gate, no add_test) -- line protocol over the CPU/GPU
forwards; grading by teacher-forcing on the llama.cpp CPU
oracle's greedy tokens (build dd6b945, raw prompt, n_probs 10),
rank/logprob-gap from Gufo's top-10 + logsumexp.

- **(a) Census**: stage 1, banked e62894ea.
- **(b) Matched-token grading**: P1 prose CPU rank-0 19/20 band
  20/20 mean gap 0.0145 max 0.289; GPU 19/20, 20/20, 0.0143,
  0.286. P3 JSON CPU and GPU both rank-0 20/20, gap exactly 0.0.
  Combined band 80/80 = 100% (mainstream rung needs >= 95%).
- **Length leg (S-104, the reason for the slice)**: 48 graded
  steps per depth vs the oracle at the same depth, GPU forward:
  4096 -> rank-0 48/48, gap 0.0, free-run 48/48 identical text;
  8192 -> 48/48, 0.0, 48/48 identical; 16336+48 (positions to
  16383, the YaRN boundary) -> 48/48, 0.0, 48/48 identical.
  **S-104 answered: YaRN-at-length is CORRECT.** CPU cross-check
  at 192: frontier top-6 order and argmax match the oracle
  (logprob -0.167 vs -0.159). A full CPU length prefill was not
  run: CPU decode ~3-4 s/token makes 16384 tokens ~15 h; the
  arithmetic is stated in QUALITY.md, not hidden.
- **The find inside the leg**: the first 4096 run failed band
  0/48 with a degenerate free-run. Bisection (GPU exact to pos
  ~63, error growing with position on decode AND prefill paths;
  CPU forward exact at 192; GPU rope kernel unit-exact against
  LlamaRopeMath to pos 16000, worst 8e-4 float noise) isolated
  the family attention kernel: its softmax pass rewrote the
  shared score row in place from every thread while other
  threads still read raw scores for the max/denominator -- a
  race that near-lockstep warps hide at short positions
  (SmolLM2's F3 gate passed under it by timing luck). Unit
  evidence: exact <= pos 63, worst err 4.1e-2 at pos 127
  pre-fix; <= 7e-8 at all swept positions post-fix. Fix in
  llama_ops.hip: single-writer serial softmax + barrier,
  denominator re-summed read-only (no extra shared memory --
  an earlier __shared__ denominator pushed ctx 16384 over the
  LDS limit and was removed for exactly that reason).
  Regression test: llama_attention_kernel_test (registered,
  HIP-guarded). SmolLM2 battery unchanged-green with the fix.
- **Admission boundary found by the leg**: GPU context caps at
  16384 positions -- the score row is max_context x 4 B of
  dynamic shared memory; 16384 = 65,536 B = the gfx1151 64 KiB
  LDS workgroup limit; ctx 16448 fails the launch with
  HSA_STATUS_ERROR_INVALID_ALLOCATION (measured; the failed
  launch also crashed that process's GPU queue -- the resident
  production instance was verified unharmed). Beyond-16384
  positions (YaRN extrapolation region, attention-temperature
  active region) are NOT admitted on GPU until an
  online-softmax kernel lands; named as pockets in BASELINE.md.
- **(d) HTTP**: side instance `gufo serve llm -c 8192` on a
  spare port, torn down after, port verified clear; resident
  never touched (supervisor pid 3666125 verified alive before
  and after; :11435 model list answering). Gufo pp2048 103.35
  t/s, tg128 34.20 t/s; llama.cpp CPU reference same machine
  986.44 / 28.43 (ids-prompt cross-check 1168.45 / 30.21).
  First serve attempt without -c fell back to the CPU forward
  (native-262144 KV cache = 55.9 GB, allocation fails) --
  recorded as BASELINE pocket 3.
- **(e) Speculative**: not applicable -- no draft/MTP tensors
  in the file; the llama runner refuses speculative backends
  by name (family gate (e)); serve timings show draft_n 0.
- **Battery**: llama suite all green (probe/weights/routes/
  forward/tokenizer CPU; hip_quant/gpu_forward/runner/
  attention_kernel GPU; weights binder 236/236, GPU route gap
  empty). Full gpu-test ctest: 364/376 passed. Failures:
  http_server_test + qwen_chat_template_test (the campaign's
  known pair); check_extension_isolation_test +
  extension_target_ownership_gate + kernel_resources_test
  (pre-existing repository-gate class); Not Run:
  qwen_image_21_weight_upload_test + inference_backend_gpu_test
  (targets that do not compile in this shell -- missing
  __HIP_PLATFORM_AMD__ for plain-g++ units, in files this branch
  does not touch) and qwen38_flash_next x3 (empty test command
  in this build configuration); aborted:
  persistent_deltanet_test + qwen_ssm_ops_test (reproduce
  standalone with the GPU free, inside their own setup code, in
  kernel trees disjoint from this diff -- pre-existing
  environmental failures, not regressions). No qwen behaviour
  changed (no qwen file edited).
- Docs: QUALITY.md (gate rows + S-104 answer + admission
  boundary), BENCHMARKS.md (HTTP + prefill pace), BASELINE.md
  (warm d0 + four named pockets).
