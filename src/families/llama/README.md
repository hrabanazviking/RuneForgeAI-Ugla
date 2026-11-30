# Llama family libraries

Family libraries for llama-architecture models, mirroring
`src/families/qwen/`'s shape: small, acyclic, purpose-named layers,
each with a `library.json` manifest.

F1 (2026-11-30) lands only:

- `llama_config/` -- `gufo_llama_config`: CPU-only GGUF configuration
  extraction (`ExtractLlamaConfig`) and the dense all-attention
  validity rules (`LlamaConfig::IsValid`).

Later slices add `hip_common/` and `kernels/` as the weights binding
(F2) and forward (F3) land.
