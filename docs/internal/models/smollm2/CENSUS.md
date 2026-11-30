# SmolLM2-1.7B-Instruct-heretic -- census record (F1, 2026-11-30)

Source: the real files on disk in the fixture store
(`~/src/gufo-fixtures-models/`), parsed in full (GGUF v3 header:
all metadata + all tensor headers) by the F1 worker's census pass and
cross-checked against the fork's own `GgufReader` in
`llama_probe_test`'s real-artifact cases. Every number below is from
those two files; nothing is taken from the model's HF page.

## Pins

| File | Size (bytes) | sha256 |
|---|---|---|
| `SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf` | 614,815,872 | `71b43b8bdfa92496df78834484393ade3199d8ec0c74a38849a593a27cddad9d` |
| `SmolLM2-1.7B-Instruct-heretic.i1-IQ1_S.gguf` | 412,309,632 | `ba83f02cffb22ff1d7f93d57b4276d187e8159f3e54e2154fc03ca2864e16559` |

Both match `~/src/gufo-fixtures-models/SHA256SUMS.txt`. HF revision
`a8f47ee57219692c133d28e1dfccc9d9168c8494` (repo HEAD, last modified
2026-10-27) was verified against the HF tree API during F1: at that
revision both files' sizes and LFS object ids equal the on-disk
sha256 values above exactly, so the pin in
`src/models/llama/models.lock.json` is the full HF pin
(repo + revision + size + sha256), not a local-only one.
Source repo (from the files' own metadata):
`mradermacher/SmolLM2-1.7B-Instruct-heretic-i1-GGUF`; base model
HuggingFaceTB/SmolLM2-1.7B-Instruct; licence apache-2.0.

## Architecture facts (identical in both files)

| Fact | Metadata key | Value |
|---|---|---|
| Architecture | `general.architecture` | `llama` |
| Name | `general.name` | SmolLM2 1.7B Instruct Heretic |
| Embedding length | `llama.embedding_length` | 2048 |
| Block count | `llama.block_count` | 24 |
| Attention heads | `llama.attention.head_count` | 32 |
| KV heads | `llama.attention.head_count_kv` | 32 (MHA; GQA ratio 1) |
| Key length (head_dim) | `llama.attention.key_length` | 64 |
| Value length | `llama.attention.value_length` | 64 |
| Feed-forward length | `llama.feed_forward_length` | 8192 |
| Context length | `llama.context_length` | 8192 |
| RoPE dimension count | `llama.rope.dimension_count` | 64 (= head_dim, full rotary) |
| RoPE freq base | `llama.rope.freq_base` | 130000.0 |
| RMS norm epsilon | `llama.attention.layer_norm_rms_epsilon` | 1e-5 |
| Vocab size | `llama.vocab_size` | 49152 (agrees with `token_embd.weight` 2048x49152) |
| Metadata KV pairs | -- | 52 |
| Tensors | -- | 218 |
| Chat template | `tokenizer.chat_template` | present, 368 chars, from the file (rule L-4) |

## Tokenizer facts (identical in both files)

| Fact | Key | Value |
|---|---|---|
| Model | `tokenizer.ggml.model` | `gpt2` (BPE) |
| Pre-tokenizer | `tokenizer.ggml.pre` | `smollm` |
| BOS id | `tokenizer.ggml.bos_token_id` | 1 |
| EOS id | `tokenizer.ggml.eos_token_id` | 2 |
| Unknown id | `tokenizer.ggml.unknown_token_id` | 0 |
| Padding id | `tokenizer.ggml.padding_token_id` | 2 |
| add_bos | `tokenizer.ggml.add_bos_token` | false |
| Merges | `tokenizer.ggml.merges` | 48,900 entries |

## Tensor-type census (per file)

| Type | IQ2_M file | IQ1_S file |
|---|---|---|
| IQ2_S | 117 | -- |
| IQ3_S | 51 | -- |
| IQ1_S | -- | 117 |
| IQ2_XXS | -- | 24 |
| Q2_K | -- | 27 |
| Q5_K | 1 | 1 |
| F32 | 49 | 49 |
| **Total** | **218** | **218** |

Per-tensor dispatch is the norm (dossier 01 section 1.5): the file
labels IQ2_M / IQ1_S are recipes over tensor types, not types.

## The embedding fact (dossier rule L-5) -- read this, F2

`token_embd.weight` is **Q5_K in BOTH files** (dims 2048 x 49152) --
it is the single Q5_K tensor in each census. It is NOT the headline
IQ type of either file. Any embedding path that dispatches on the
file's label, or that only handles the block types, will mis-decode
every prompt exactly as Aesir's phase-4 defect did. F2's embedding
binding must dispatch on this tensor's own type (Q5_K here) and fail
closed on types it does not cover; each admitted embedding type needs
its own end-to-end proof.

## Output head

**Tied in both files:** neither file carries an `output.weight`
tensor; the LM head is the transposed embedding. No
`attn_q_norm` / `attn_k_norm` tensors (no QK-norm in this family).
