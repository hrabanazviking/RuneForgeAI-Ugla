#ifndef GUFO_MODELS_LLAMA_WEIGHTS_HPP_
#define GUFO_MODELS_LLAMA_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include "src/families/llama/llama_config/llama_config.hpp"

namespace gufo::models::llama {

/// Non-owning reference to a mapped tensor (mirrors QwenTensorRef).
struct LlamaTensorRef {
  const void* data = nullptr;
  core::GgmlType type = core::GgmlType::kF32;
  std::size_t num_elements = 0;
  std::size_t available_bytes = std::numeric_limits<std::size_t>::max();

  [[nodiscard]] bool empty() const noexcept {
    return data == nullptr || num_elements == 0;
  }
  [[nodiscard]] std::size_t EncodedSizeBytes() const noexcept {
    return gufo::quant::EncodedSizeBytes(type, num_elements);
  }
  [[nodiscard]] bool FitsAvailableStorage() const noexcept {
    const std::size_t encoded = EncodedSizeBytes();
    return encoded != 0 && encoded <= available_bytes;
  }
};

/// Per-layer bound weights: the dense all-attention llama stack. Every
/// layer is full attention (no SSM, no gated query width).
struct LlamaLayerWeights {
  LlamaTensorRef attn_norm;   ///< RMS norm, F32
  LlamaTensorRef ffn_norm;    ///< RMS norm, F32
  LlamaTensorRef attn_q;      ///< plain width: heads*head_dim x hidden
  LlamaTensorRef attn_k;      ///< kv_heads*head_dim x hidden
  LlamaTensorRef attn_v;      ///< kv_heads*head_dim x hidden
  LlamaTensorRef attn_output;  ///< hidden x heads*head_dim
  LlamaTensorRef ffn_gate;    ///< intermediate x hidden
  LlamaTensorRef ffn_up;      ///< intermediate x hidden
  LlamaTensorRef ffn_down;    ///< hidden x intermediate
};

/// Census-vs-binding reconciliation produced by a successful bind.
/// Every tensor in the file is accounted for: bound through a named
/// path, or the load refused naming it (no silent skips).
struct LlamaBindingReport {
  std::size_t total_tensors = 0;
  std::size_t bound_tensors = 0;
  /// Bound-tensor counts keyed by core::ToString(GgmlType).
  std::map<std::string, std::size_t> bound_by_type;
  /// Bound types with NO llama-family GPU decode route yet. Binding
  /// validates and holds these tensors; it does not pretend a decode
  /// path exists. This list is F3's inheritance, stated in the open.
  std::vector<std::string> types_without_llama_decode_route;
  /// Bound types with no llama-family GPU (HIP) decode route. In F3
  /// this still lists every bound type: the CPU route table landed,
  /// the HIP route table did not (see routes.hpp boundary finding).
  std::vector<std::string> types_without_llama_gpu_route;
};

/// Full llama model weights bound from GGUF storage (slice F2).
/// Binding only: no forward, no decode route is claimed here (F3).
struct LlamaModelWeights {
  LlamaConfig config;
  LlamaTensorRef token_embd;
  std::vector<LlamaLayerWeights> layers;
  LlamaTensorRef output_norm;
  /// LM head. When the file ties embeddings (no output.weight tensor,
  /// both pinned SmolLM2 files), this IS token_embd (same ref) and
  /// `output_is_tied` is true -- stated here, never implied silently.
  LlamaTensorRef output;
  bool output_is_tied = false;
  LlamaBindingReport report;

  /// Binds and validates every tensor against the config + census
  /// expectations. Any mismatch returns nullopt with the reason in
  /// *error_msg (the qwen weights pattern: named cause, never a
  /// partial binding).
  [[nodiscard]] static std::optional<LlamaModelWeights> LoadFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

/// Rule L-5 binding dispatch for the embedding: returns the named
/// binding path for an embedding storage type, or an empty view when
/// the type has NO binding path (the caller must then refuse the load
/// naming the type -- never fall back to a default type).
[[nodiscard]] std::string_view LlamaEmbeddingBindingPath(
    core::GgmlType type) noexcept;

/// True when the llama family has an admitted decode route for this
/// type today. F3 admits the CPU dequant route table (routes.hpp);
/// see LlamaHasGpuDecodeRoute for the GPU half, still unadmitted.
[[nodiscard]] bool LlamaHasDecodeRoute(core::GgmlType type) noexcept;

/// True when the llama family has a GPU (HIP) decode route for this
/// type today. False for every type in F3 -- stated, never implied.
[[nodiscard]] bool LlamaHasGpuDecodeRoute(core::GgmlType type) noexcept;

}  // namespace gufo::models::llama

#endif  // GUFO_MODELS_LLAMA_WEIGHTS_HPP_
