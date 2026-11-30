#include "src/models/llama/routes.hpp"

#include <cstring>

namespace gufo::models::llama {

bool LlamaHasCpuDecodeRoute(core::GgmlType type) noexcept {
  // The admitted set is exactly the set core's DequantizeRow covers AND
  // the F2 binder admits for projections. Every entry is parity-proven
  // in llama_routes_test (route decode vs the per-type core decoder,
  // element-exact) -- admission follows the proof, never precedes it.
  switch (type) {
    case core::GgmlType::kF32:
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kQ8_K:
    case core::GgmlType::kQ2_K:
    case core::GgmlType::kQ3_K:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kIQ1_S:
    case core::GgmlType::kIQ1_M:
    case core::GgmlType::kIQ2_XXS:
    case core::GgmlType::kIQ2_XS:
    case core::GgmlType::kIQ2_S:
    case core::GgmlType::kIQ3_XXS:
    case core::GgmlType::kIQ3_S:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
      return true;
    default:
      return false;
  }
}

std::string_view LlamaCpuDecodeRouteName(core::GgmlType type) noexcept {
  if (!LlamaHasCpuDecodeRoute(type))
    return {};
  switch (type) {
    case core::GgmlType::kF32:
      return "cpu-dequant/f32";
    case core::GgmlType::kF16:
      return "cpu-dequant/f16";
    case core::GgmlType::kBF16:
      return "cpu-dequant/bf16";
    case core::GgmlType::kQ8_0:
      return "cpu-dequant/q8_0";
    case core::GgmlType::kQ8_K:
      return "cpu-dequant/q8_k";
    case core::GgmlType::kQ2_K:
      return "cpu-dequant/q2_k";
    case core::GgmlType::kQ3_K:
      return "cpu-dequant/q3_k";
    case core::GgmlType::kQ4_K:
      return "cpu-dequant/q4_k";
    case core::GgmlType::kQ5_K:
      return "cpu-dequant/q5_k";
    case core::GgmlType::kQ6_K:
      return "cpu-dequant/q6_k";
    case core::GgmlType::kIQ1_S:
      return "cpu-dequant/iq1_s";
    case core::GgmlType::kIQ1_M:
      return "cpu-dequant/iq1_m";
    case core::GgmlType::kIQ2_XXS:
      return "cpu-dequant/iq2_xxs";
    case core::GgmlType::kIQ2_XS:
      return "cpu-dequant/iq2_xs";
    case core::GgmlType::kIQ2_S:
      return "cpu-dequant/iq2_s";
    case core::GgmlType::kIQ3_XXS:
      return "cpu-dequant/iq3_xxs";
    case core::GgmlType::kIQ3_S:
      return "cpu-dequant/iq3_s";
    case core::GgmlType::kIQ4_NL:
      return "cpu-dequant/iq4_nl";
    case core::GgmlType::kIQ4_XS:
      return "cpu-dequant/iq4_xs";
    default:
      return {};
  }
}

namespace {
// Row byte size for every admitted type. Core's QuantizedRowBytes
// sizes only the quantized block layouts (it returns 0 for the
// unquantized types, whose rows are plain element arrays) -- the
// route table must size those itself or F32/F16/BF16 rows would be
// refused as zero-byte (found by llama_forward_test, first run).
std::size_t RowBytes(core::GgmlType type, std::size_t columns) noexcept {
  switch (type) {
    case core::GgmlType::kF32:
      return columns * sizeof(float);
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
      return columns * 2;
    default:
      return quant::QuantizedRowBytes(type, columns);
  }
}
}  // namespace

bool LlamaDequantizeRow(const LlamaTensorRef& tensor, std::size_t row,
                        std::size_t columns, std::span<float> out) noexcept {
  if (tensor.empty() || out.size() < columns)
    return false;
  if (!LlamaHasCpuDecodeRoute(tensor.type))
    return false;
  const std::size_t row_bytes = RowBytes(tensor.type, columns);
  if (row_bytes == 0)
    return false;
  const std::size_t offset = row * row_bytes;
  if (offset + row_bytes > tensor.EncodedSizeBytes())
    return false;
  const auto* src = static_cast<const std::uint8_t*>(tensor.data) + offset;
  return quant::DequantizeRow(tensor.type, src, out.data(), columns);
}

bool LlamaEmbedToken(const LlamaModelWeights& weights, std::uint32_t token,
                     std::span<float> out) noexcept {
  const std::size_t hidden = weights.config.hidden_size;
  if (token >= weights.config.vocab_size || out.size() < hidden)
    return false;
  // Rule L-5: dispatch on the embedding tensor's OWN type through the
  // route table; an unrouted embedding type fails closed here.
  return LlamaDequantizeRow(weights.token_embd, token, hidden, out);
}

bool LlamaMatVec(const LlamaTensorRef& tensor, std::span<const float> x,
                 std::size_t rows, std::size_t columns, std::span<float> y) {
  if (tensor.empty() || x.size() < columns || y.size() < rows)
    return false;
  if (!LlamaHasCpuDecodeRoute(tensor.type))
    return false;
  std::vector<float> rowbuf(columns);
  for (std::size_t r = 0; r < rows; ++r) {
    if (!LlamaDequantizeRow(tensor, r, columns, rowbuf))
      return false;
    double dot = 0.0;
    for (std::size_t c = 0; c < columns; ++c) {
      dot += static_cast<double>(rowbuf[c]) * static_cast<double>(x[c]);
    }
    y[r] = static_cast<float>(dot);
  }
  return true;
}

}  // namespace gufo::models::llama
