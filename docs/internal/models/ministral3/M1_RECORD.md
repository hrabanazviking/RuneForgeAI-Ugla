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
