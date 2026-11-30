# Llama model extension

The llama-architecture model extension: the first genuinely new model
family in this fork (until F1, `src/families/` held only qwen).

**F1 skeleton state (2026-11-30):** probe + config only.

- `probe.cpp` / `probe.hpp` -- metadata-only claim: arch `llama` with
  present, internally consistent dense facts (facts-derived, never a
  shape list).
- `extension.cpp` -- `llama_register`: the claim path, plus the named
  not-yet-implemented boundary every driver stops at. Weights binding
  is slice F2; the forward is slice F3. Nothing here generates text,
  and no driver silently no-ops: past the probe, the run refuses by
  name.
- `provider.cpp` -- `llama_provider_register`: provider metadata.
- Config extraction lives in the family library:
  `src/families/llama/llama_config/` (`ExtractLlamaConfig`).

First artifact: SmolLM2-1.7B-Instruct-heretic (i1 IQ2_M + IQ1_S),
pinned in `models.lock.json`; census and the F1 record live in
`docs/internal/models/smollm2/`.
