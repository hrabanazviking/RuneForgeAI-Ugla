# F2 record -- llama family weights binding (2026-11-30)

Slice F2 of the Gufo forward-work campaign, on F1's skeleton
(branch `yrsa/llama-family-f1` @ 8787dfae). Branch
`yrsa/llama-family-f2`. Forward is F3; nothing in F2 is servable
and no instance was staged.

## What F2 built

- **`src/models/llama/weights.{hpp,cpp}`** -- `LlamaModelWeights::
  LoadFromGguf`, mirroring the qwen weights shape (ExtractTensorRef +
  per-role ValidateTensor, nullopt + named cause, never partial):
  - `token_embd`, per-layer (dense all-attention, 9 tensors/layer)
    `attn_norm`/`ffn_norm` (RMS, F32-only), `attn_q` at PLAIN width
    (heads*head_dim x hidden -- a gated 2x width fails by name),
    `attn_k`/`attn_v` at kv width, `attn_output`,
    `ffn_gate`/`ffn_up`/`ffn_down`; `output_norm`; and the head.
  - **Tied head stated in code + tests:** no `output.weight` in
    either pinned file, so `output` IS the `token_embd` ref and
    `output_is_tied` is set; an untied file binds its own
    `output.weight` as a projection (synthetic proof).
  - **QK-norm:** a file carrying `attn_q_norm`/`attn_k_norm`
    (config `has_qk_norm`) is REFUSED by name -- no QK-norm binding
    path exists in F2 and the file is never silently misbound as
    plain llama.
  - **Reconciliation:** every tensor in the file must be accounted
    for by the binding; an unrecognised tensor refuses the load
    naming it. `LlamaBindingReport` carries total/bound counts and
    per-type tallies.
- **Rule L-5 as binding law (F2's first named risk -- closed):**
  `LlamaEmbeddingBindingPath(type)` dispatches on
  `token_embd.weight`'s OWN type and names a path per admitted type
  (Q5_K -> `embedding/q5_k-dequant`, the type in BOTH pinned files);
  any other type returns empty and ValidateTensor refuses the load
  naming the type -- fail closed, no default, no fallback, no
  <unk> collapse path. The binder consumes `LlamaConfig::
  embedding_type` (recorded per file by F1) and cross-checks it
  against the tensor's actual type. Proof: synthetic Q4_0 embedding
  refused naming Q4_0; Q5_K admitted in both file shapes + both
  real files.
- **Type-route honesty:** binding is not route admission.
  `LlamaHasDecodeRoute` returns false for every type in F2 -- the
  IQ/K decode routes live only in qwen's hip_common today -- and
  the binding report lists every bound type under
  `types_without_llama_decode_route` as F3's inheritance. The
  boundary gates do not allow the llama extension to reuse qwen's
  hip_common at the binding layer (extension isolation: public
  boundary + own family libraries only), so F2 names the gap
  instead of reaching across it. No silent no-ops.
- **Claim path advanced exactly one step:** `gufo prompt` on a real
  file now binds (218/218) and stops at the F3 boundary with the
  updated named refusal; a binding failure is reported by name.
  Verified live on the IQ1_S file through the built CLI.
- **Tests:** `llama_weights_test` (qwen_dense_weights_test pattern,
  shared GgufBuilder): synthetic 24-layer files reproducing BOTH
  censuses exactly (IQ2_M shape: IQ2_S x117 + IQ3_S x51 + Q5_K x1 +
  F32 x49; IQ1_S shape: IQ1_S x117 + IQ2_XXS x24 + Q2_K x27 +
  Q5_K x1 + F32 x49), refusals (missing tensor, gated width,
  QK-norm surprise, Q4_0 embedding), untied handling, and env-gated
  real-artifact binds.

## Reconciliation results (verified from disk)

| File | Total | Bound | By type |
|---|---|---|---|
| IQ2_M (synthetic shape + real file) | 218 | 218/218 | IQ2_S 117, IQ3_S 51, Q5_K 1, F32 49 |
| IQ1_S (synthetic shape + real file) | 218 | 218/218 | IQ1_S 117, IQ2_XXS 24, Q2_K 27, Q5_K 1, F32 49 |

## Battery

cpu-test preset (2026-11-30, final run): **240/242 passing** --
F1's 239/241 profile plus the new llama_weights_test, with only
the two proven base failures (http_server_test,
qwen_chat_template_test). No qwen behaviour changed
(weights.cpp/hpp are llama-only; the extension driver change is
llama-only). One gate found and fixed in passing: weights.hpp
first included src/core headers directly, tripping
check_extension_isolation_test + extension_model_core_includes_gate;
it now uses the public boundary (<gufo/ext/gguf_reader.hpp>,
<gufo/ext/experimental/ggml_dequant.hpp>) like qwen's state.hpp.

## What F3 (forward) inherits -- updated

1. Everything from F1's F3 list (head_dim-64 attention path that
   must not no-op; NeoX RoPE theta 130000 rotary 64; smollm BPE
   tokenizer + file chat template; IQ2_M teacher-forcing grading
   band, IQ1_S coherence-only; decode-is-the-lever; RSS measured).
2. **Decode routes:** every bound type (F32, Q5_K, IQ2_S, IQ3_S,
   IQ1_S, IQ2_XXS, Q2_K in the pinned files) needs a llama-family
   decode route -- build the family's own hip_common or factor a
   shared home under the boundary gates; do NOT quietly inherit
   qwen's unaudited surfaces (vendored-MMQ unknown stands).
3. **Embedding decode:** the Q5_K embedding path named at binding
   (`embedding/q5_k-dequant`) needs its end-to-end decode proof in
   F3 (rule L-5: each admitted embedding type proven end-to-end).
4. The binding report's `types_without_llama_decode_route` is the
   checklist F3 closes, type by type.
