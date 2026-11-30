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
