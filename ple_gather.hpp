#ifndef GUFO_MODELS_GEMMA4_PLE_GATHER_HPP_
#define GUFO_MODELS_GEMMA4_PLE_GATHER_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <span>

#include "weights.hpp"

namespace gufo::models::gemma4 {

/// The PLE embedding gather (F16-020): step 0 of the PLE data flow
/// (PLE_SPEC.md section 3.2). For the CURRENT token id of a forward call,
/// it produces the token's raw per-layer embedding row
/// `ple_raw = per_layer_token_embd[token]`, one row of width
/// ple_total = num_layers * ple_dim (10752 = 42 * 256 on the E4B ladder),
/// conceptually split into num_layers chunks of ple_dim:
/// layer i's slice is elements [i * ple_dim, (i + 1) * ple_dim) of the
/// row, i.e. table elements [token * ple_total + i * ple_dim, +ple_dim)
/// (PLE_CENSUS.md section 3: the table is token-major,
/// ne [ple_total, vocab]). HF: embed_tokens_per_layer(input_ids) then
/// reshape (..., num_hidden_layers, hidden_size_per_layer_input),
/// modeling_gemma4.py:1668-1672; LC: ggml_get_rows(per_layer_tok_embd,
/// ubatch tokens), gemma4.cpp:514.
///
/// NO scaling is applied at gather time. The sqrt(ple_dim) factor on the
/// token branch belongs to the per-layer input construction
/// (PLE_SPEC.md section 4: HF applies it inside the scaled embedding,
/// modeling_gemma4.py:1526-1531; llama.cpp folds sqrt(P)/sqrt(2) into the
/// section-4 sum, gemma4.cpp:191-193). F16-021 applies it when it builds
/// ple_in from this raw row; a gather that pre-scales would double-apply
/// it there.
///
/// Indexing is pure integer arithmetic: the encoded row byte offset is
/// token * TensorRef::RowBytes(). The row is then dequantized with the
/// host's canonical DequantizeRow (ggml-quants.c semantics), which covers
/// every format the binder admits for this tensor: F16 (F16 rung), Q8_0
/// (Q8_0 rung) and Q6_K (Q4_K_M rung) (PLE_CENSUS.md section 3). For an
/// F16 table the gathered values are the exact stored values.
///
/// Returns false (writing nothing past `out`) when the table is unbound,
/// the token is out of vocab range, the output span is not exactly one
/// row wide, or the format has no dequant path.
[[nodiscard]] inline bool GatherPerLayerTokenEmbeddings(
    const TensorRef& per_layer_token_embd, std::uint32_t token,
    std::span<float> out) noexcept {
  if (per_layer_token_embd.empty() ||
      token >= per_layer_token_embd.rows ||
      out.size() != per_layer_token_embd.cols) {
    return false;
  }
  const std::size_t row_bytes = per_layer_token_embd.RowBytes();
  if (row_bytes == 0) {
    return false;
  }
  const auto* src = static_cast<const std::uint8_t*>(
                        per_layer_token_embd.data) +
                    static_cast<std::size_t>(token) * row_bytes;
  return quant::DequantizeRow(per_layer_token_embd.type, src, out.data(),
                              static_cast<std::size_t>(per_layer_token_embd.cols));
}

/// Layer `layer`'s slice of one gathered row: elements
/// [layer * ple_dim, (layer + 1) * ple_dim). Pure span arithmetic, no copy.
[[nodiscard]] inline std::span<const float> PerLayerTokenSlice(
    std::span<const float> gathered_row, std::uint32_t layer,
    std::uint32_t ple_dim) noexcept {
  return gathered_row.subspan(static_cast<std::size_t>(layer) * ple_dim,
                              ple_dim);
}

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_PLE_GATHER_HPP_
