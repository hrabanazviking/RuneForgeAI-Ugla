# Ministral-3-3B-Instruct-2512 (mistral3) — census (slice M1, stage 1)

Artifact (pin discipline: recorded before first use, verified after
download by size + sha256):

- HF repo: `mistralai/Ministral-3-3B-Instruct-2512-GGUF` (Mistral's
  official GGUF repo — chosen over third-party requants because the
  gate tests the architecture + YaRN, and the official file removes
  requant provenance from the evidence chain)
- Revision: `eb599d408350ea2bb60452cb86be7c7b2fc28227`
- File: `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf`
- Size: 2,147,023,008 B (matches the repo blob record exactly)
- sha256: `9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8`
- Local store: `~/src/gufo-fixtures-models/ministral3/`
- License: apache-2.0 (file metadata)

## File facts (parsed in full from the real file)

- `general.architecture` = **mistral3** (not `mistral`); name
  `ministral-3B-Instruct-2512`; GGUF v3; 53 metadata KV pairs.
- Geometry: 26 layers, hidden 3072, ffn 9216, 32 attention heads,
  8 KV heads (GQA 4:1), head_dim 128 (key_length = value_length =
  128), rotary_dim 128, vocab 131072, context_length 262144,
  rms eps 1e-5.
- RoPE: freq_base 1,000,000. **YaRN scaling present**:
  `rope.scaling.type=yarn`, factor 16.0,
  `original_context_length=16384`, `yarn_beta_fast=32.0`,
  `yarn_beta_slow=1.0`, `yarn_log_multiplier=1.0` — the same fact
  set Aesir's distilled file carried (dossier 02 §2.2), here on a
  mainstream file.
- **Attention temperature scale**: `attention.temperature_scale =
  0.1` — a genuine mistral3 delta llama lacks (llama.cpp applies
  the llama-4-style log-form Q scaling with floor scale =
  original_context_length; scale is exactly 1.0 below 16384).
- **No sliding-window keys anywhere** in the metadata: every layer
  is full attention. No window story is needed and none is invented.
- Tokenizer: `tokenizer.ggml.model=gpt2`, **`pre=tekken`** (the file
  decides: tekken, not the smollm pre-tokenizer of the family's
  first files), merges present, BOS 1 (`<s>`), EOS 2 (`</s>`),
  unk 0, pad 11, `add_bos_token=true`, 131,072 tokens incl. the
  Mistral control tokens (`[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`,
  tool/img tokens) as type-3 specials. Chat template is the file's
  own Jinja (default system message + `[INST]` form).
- Tensors: **236 total, 236/236 bound** by the llama binder
  unchanged. Per role: token_embd Q6_K (rule L-5: the embedding's
  own type is Q6_K — the `embedding/q6_k-dequant` path); norms F32
  ×53; per layer attn_q/k/output + ffn_gate/up Q4_K; attn_v and
  ffn_down split Q4_K ×13 / Q6_K ×13 (the Q4_K_M recipe's per-layer
  alternation). Totals: F32 53, Q4_K 156, Q6_K 27.
- **Tied head**: no `output.weight` tensor — the LM head is the
  embedding. **No QK-norm tensors, no biases, no rope-factor
  tensors, no vision tensors** in this file (the mmproj is a
  separate file and is NOT part of this admission).
- CPU decode routes: complete for every bound type. GPU decode
  route gap at stage 1: exactly **{Q4_K, Q6_K}** (the F4 route set
  covers the i1 files' types only) — stage 2 closes it with
  bit-exact parity proof (T1a pattern) or the file stays CPU-only
  by name.

## Admission shape decision (stage 1)

**mistral3 lands as a variant within the llama family (config
delta), not a sibling provider.** Deciding facts, all from the file
and the tree:

1. Tensor anatomy is identical to llama's: same names, same 9
   tensors per layer, tied head, no extra tensor classes — the F2
   binder reconciles 236/236 with zero structural change.
2. Every CPU quant route the file needs already exists; the GPU
   gap is two K-quant types whose decoders already exist in the
   family's shared `quant_ops.hpp` (proven in the qwen line).
3. All remaining differences are metadata-shaped: arch prefix,
   YaRN rope parameters, attention temperature scale, tekken
   pre-tokenizer — config/tokenizer deltas, not new modules.
4. Dossier 04 §4.5 recommends the variant branch on exactly this
   evidence shape; rule M-3 is honoured by treating this mainstream
   file as a NEW admission with its own gate (this folder), not as
   covered by the distilled file's Aesir record.

Implementation consequence: `LlamaConfig` extraction is now
arch-generic over {llama, mistral3} (prefix follows the file's
arch), the probe admits both under the same facts-derived rules,
and the provider gains the `gguf:mistral3` key. Llama admission is
unchanged (its probe/weights tests are the regression cover).
