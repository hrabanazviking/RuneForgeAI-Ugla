# F1 record -- llama family skeleton (2026-11-30)

Slice F1 of the Gufo forward-work campaign (T6 dossier build plan,
steps S + the skeleton half of M). Branch `yrsa/llama-family-f1` off
the integrated forward-work head `84d6f553`.

## What F1 built

- **Census** of both pinned SmolLM2 i1 artifacts from the real files:
  [CENSUS.md](CENSUS.md).
- **Family skeleton**, mirroring the qwen shape (no new shape invented):
  - `src/families/llama/llama_config/` -- `gufo_llama_config`:
    `ExtractLlamaConfig` + `LlamaConfig::IsValid`, CPU-only, reading
    every fact from the file's own `llama.*` metadata (rule L-4).
  - `src/models/llama/` -- the model extension: `probe.cpp`
    (`ProbeLlama` / `ProbeLlamaGguf`), `extension.cpp`
    (`llama_register`), `provider.cpp` (`llama_provider_register`),
    `extension.json`, `extension.cmake`, `models.lock.json`,
    `library.json`. Registered through the same generated-registry
    claim path as qwen; public boundary only (`include/gufo/ext/`).
  - Admission is facts-derived: arch `llama` + embedding / layers /
    heads / kv-heads / ffn / rope present and consistent, kv-heads
    divide heads, head_dim exact. No shape list.
  - **Honest boundary:** weights binding and forward are NOT in F1.
    Past the probe, every driver stops at the named
    not-yet-implemented refusal in `extension.cpp`
    (`RunLlamaNotYetImplemented`) -- visible, never a silent no-op.
    Nothing in F1 is servable and no instance was staged.
- **Tests:** `llama_probe_test` (synthetic admit/refuse on the
  qwen_probe_test pattern + env-gated real-artifact admits for both
  on-disk files, asserting the census facts through the fork's own
  reader, the Q5_K embedding and the tied head included).
- **Battery (cpu-test preset, 2026-11-30):** 239/241 ctest passing;
  the only failures are `http_server_test` and
  `qwen_chat_template_test`, the two proven base failures of the
  integrated head -- the campaign battery is at the integrated
  profile, with no qwen behaviour changed (qwen_probe_test and
  qwen_config_test green). Claim path proven end-to-end through the
  built CLI: `gufo prompt --model <SmolLM2 IQ1_S file>` is claimed
  by the llama provider and stops at the named not-yet-implemented
  refusal.
- **Gate adaptations made while landing (all forced by the tree's own
  repository gates, recorded so F2 does not rediscover them):**
  (1) the family config library lives in
  `src/families/llama/llama_config/` (not `config/`): the family-graph
  gate requires a family library's manifest name to equal its
  directory name, and the ownership gate requires library names to
  be repository-wide unique -- qwen already owns `config`.
  (2) `tools/ci/generate-infrastructure.py --write` regenerated
  `cmake/Checks.cmake`, `tools/ci/check-docs.py` and
  `docs/models/README.md` for the new extension, and the generator's
  test gained `llama` in its expected extension list.
  (3) Checker bug fixed in passing (Household Law 5):
  `tools/ci/check-extension-isolation.py` crashed with a NameError
  (`count` undefined) on the duplicate-library-name report path
  instead of reporting the violation; the f-string now uses the
  counted name.

## What F2 (weights binding) inherits

1. **Rule L-5 first:** the embedding dispatch trap is live in both
   pinned files -- `token_embd.weight` is Q5_K under IQ2_S/IQ3_S and
   IQ1_S/IQ2_XXS/Q2_K block mixes (CENSUS.md). Dispatch per tensor,
   on the embedding tensor's own type; fail closed; prove each
   admitted embedding type end-to-end.
2. The full per-tensor type sets to bind: IQ2_M file = IQ2_S x117 +
   IQ3_S x51 + Q5_K x1 + F32 x49; IQ1_S file = IQ1_S x117 +
   IQ2_XXS x24 + Q2_K x27 + Q5_K x1 + F32 x49 (218 tensors each).
   The IQ decoder set (IQ1_S/IQ2_S/IQ2_XXS/IQ3_S/Q2_K/Q5_K routes)
   exists today only in the qwen family's route (T1 tranches);
   re-implement in the llama family's own hip_common or factor into a
   shared home only if the boundary gates allow it (dossier 04 
   section 4.3).
3. Tied head: no `output.weight`; the unembed binds to the embedding.
4. Tensor naming is the standard llama set (dossier 01 section 1.4):
   `token_embd.weight`, `output_norm.weight`, per-layer
   `blk.{i}.attn_*` / `ffn_*`; no biases, no QK-norm in these files
   (`LlamaConfig.has_qk_norm` flags any file that grows them).
5. `LlamaConfig` already carries every fact the binder needs,
   including `embedding_type` per file.

## What F3 (forward) inherits

1. Geometry: 2048 hidden / 24 layers / 32 heads / 32 KV heads (MHA,
   ratio 1) / head_dim 64 / ffn 8192 / ctx 8192. **head_dim 64 is the
   open kernel question:** qwen's graph-decode attention dispatches
   only {128, 256} and silently no-ops outside it -- that is why the
   qwen probe refuses other head_dims and why the llama probe
   deliberately does NOT copy that restriction (F1 has no kernel to
   protect). F3 must build/prove a head_dim-64 attention path and
   must not ship one that no-ops.
2. RoPE: NeoX (split-half) pairing, theta 130000, rotary_dim 64 =
   head_dim (full rotary), all from file metadata (rules L-4, Q-1).
3. Tokenizer: GPT-2 BPE, `pre = smollm`, BOS 1 / EOS 2, add_bos
   false; prompts rendered from the file's own chat template,
   byte-exact (rule L-7's raw-oracle discipline for grading).
4. Grading: IQ2_M is PROVEN faithful in Aesir's record -- grade by
   teacher-forcing rank + logit gap vs the raw CPU oracle (rule L-1,
   band rank <= 2 / sub-logit gap). IQ1_S grades under the T3
   coherence criteria only -- token-exact parity is NOT proven by
   construction (D-01).
5. Decode is the lever (rule L-8); RSS is measured, never assumed
   from file size (rule L-3); any residency/offload path needs a
   token-identity proof (rule L-2).

## Open risks carried from the dossier

- **L-5 embedding dispatch** -- live in both artifacts (above).
- **IQ1_S coherence grading depends on T3** -- landed in this
  campaign's integrated head for qwen; the llama admission of the
  IQ1_S file must apply the same criteria, not token-exactness.
- **D-03 (Oprius-i1 IQ1_S step-1 anomaly) -- OPEN,** comparator-
  stability re-check is its re-open path; a llama crew re-checks it
  rather than rediscovering it.
- **Vendored-MMQ unknown (dossier 02 section 8 #4)** -- do not
  quietly inherit any unaudited IQ vecdot surface as the llama base.
- **Tokenizer edges** -- llama-side parity has proven conventions
  (trailing-newline class); no edge corpus exists yet for the
  `smollm` pre-tokenizer in Gufo's tokenizer layer. F3 budgets it.
