# Llama model extension

The llama-architecture model extension: the first genuinely new model
family in this fork (until F1, `src/families/` held only qwen).

**F2 state (2026-11-30):** probe + config + weights binding.

- `probe.cpp` / `probe.hpp` -- metadata-only claim: arch `llama` with
  present, internally consistent dense facts (facts-derived, never a
  shape list).
- `weights.cpp` / `weights.hpp` -- `LlamaModelWeights` binding (F2):
  per-layer dense binding with pattern/width validation, rule L-5
  fail-closed embedding dispatch on `token_embd.weight`'s own type
  (Q5_K in both pinned files), the tied head bound to the embedding,
  and full census reconciliation (218/218 per pinned file). Binding
  is not route admission: no llama decode route exists yet (F3).
- `extension.cpp` -- `llama_register`: the claim path. Past the
  probe, the prompt driver now binds for real and stops at the F3
  boundary (forward not implemented) with the named refusal;
  nothing here generates text and no driver silently no-ops.
- `provider.cpp` -- `llama_provider_register`: provider metadata.
- Config extraction lives in the family library:
  `src/families/llama/llama_config/` (`ExtractLlamaConfig`).

First artifact: SmolLM2-1.7B-Instruct-heretic (i1 IQ2_M + IQ1_S),
pinned in `models.lock.json`; census and the F1 record live in
`docs/internal/models/smollm2/`.
