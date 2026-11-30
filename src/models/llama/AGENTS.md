# Llama extension -- agent notes

- Public boundary only: include from `include/gufo/ext/`; family code
  lives under `src/families/llama/`, never reach into another model.
- Admission is facts-derived (see probe.cpp). Never add a shape list.
- Rule L-5 (dossier 01): the embedding lookup must dispatch on
  `token_embd.weight`'s own type and fail closed. Both pinned SmolLM2
  files carry a Q5_K embedding under IQ block mixes.
- The not-yet-implemented boundary in extension.cpp is load-bearing:
  F2/F3 replace the drivers, they do not soften the refusal into a
  silent no-op.
