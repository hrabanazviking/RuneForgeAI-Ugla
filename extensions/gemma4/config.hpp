#ifndef GUFO_MODELS_GEMMA4_CONFIG_HPP_
#define GUFO_MODELS_GEMMA4_CONFIG_HPP_

#include <algorithm>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <string>
#include <vector>

namespace gufo::models::gemma4 {

/// Architecture parameters of a `gemma4` target or its `gemma4-assistant`
/// MTP drafter. Every value is read from the file; the checks only bound what
/// this runtime implements: text layers with interleaved sliding-window and
/// global attention, either dense or with routed experts beside the dense
/// MLP in every layer (26B-A4B), optional per-layer embeddings (PLE, E4B)
/// and target layers that share KV with an earlier layer (E4B).
/// Routed experts per token and experts per layer the kernels support.
inline constexpr std::uint32_t kMaxExpertsUsed = 8;
inline constexpr std::uint32_t kMaxExperts = 256;

struct Config {
  std::uint32_t num_layers{0};      ///< 60 for the 31B target, 4 for its draft.
  std::uint32_t hidden_size{0};     ///< 5376 (target) or 1024 (draft).
  std::uint32_t ffn_size{0};        ///< Dense MLP width of layer 0.
  /// Per-layer dense MLP widths (GEM-02 / REG-008): the E2B target
  /// declares 6144 on layers 0-14 and 12288 on layers 15-34, so the
  /// widths are a per-layer array like kv_heads; ffn_size keeps the
  /// layer-0 width for the uniform-width consumers.
  std::vector<std::uint32_t> ffn_sizes;
  std::uint32_t context_length{0};  ///< 262144.
  float rms_eps{1e-6F};

  std::uint32_t num_heads{0};           ///< Query heads, identical per layer.
  std::vector<std::uint32_t> kv_heads;  ///< Per layer: 16 sliding, 4 global.
  std::vector<std::uint8_t> sliding;    ///< Per layer: 1 sliding, 0 global.

  std::uint32_t head_dim_global{0};   ///< 512
  std::uint32_t head_dim_sliding{0};  ///< 256
  std::uint32_t rope_dim_global{0};   ///< 512; rope_freqs selects the pairs.
  std::uint32_t rope_dim_sliding{0};  ///< 256
  float rope_theta_global{0.0F};      ///< 1e6
  float rope_theta_sliding{0.0F};     ///< 1e4
  std::uint32_t sliding_window{0};    ///< 1024 keys, including the query.
  float final_logit_softcap{0.0F};    ///< 30; zero disables the cap.

  // Mixture of experts (26B-A4B); zero experts means a dense target.
  std::uint32_t num_experts{0};      ///< 128
  std::uint32_t experts_used{0};     ///< 8 routed experts per token.
  std::uint32_t expert_ffn_size{0};  ///< 704 per expert projection.

  // Per-layer embeddings (PLE, E4B targets); zero on plain targets and
  // drafts. The stacked per-layer width is num_layers * per_layer_input_dim
  // (42 * 256 = 10752 on the E4B ladder).
  std::uint32_t per_layer_input_dim{0};  ///< embedding_length_per_layer_input.

  // Draft (`gemma4-assistant`) only.
  std::uint32_t target_hidden_size{0};  ///< embedding_length_out, 5376.
  /// Layers reading another layer's KV: every layer on a draft; the
  /// trailing shared_kv_layers layers on an E4B target.
  std::uint32_t shared_kv_layers{0};
  /// GEM-02 / REG-009: the E2B target declares shared_kv_layers=20 yet
  /// carries attn_k/attn_v on all 35 layers. When every layer carries
  /// its KV projections the tensors govern: every layer binds and uses
  /// its own KV, whatever the declared count says.
  bool kv_tensors_on_all_layers{false};

  [[nodiscard]] bool HasExperts() const noexcept { return num_experts != 0; }
  [[nodiscard]] bool HasPerLayerEmbeddings() const noexcept {
    return per_layer_input_dim != 0;
  }
  /// Width of the stacked per-layer input (blocks x PLE dim); 0 without PLE.
  [[nodiscard]] std::uint32_t PerLayerInputTotal() const noexcept {
    return num_layers * per_layer_input_dim;
  }
  [[nodiscard]] bool IsSliding(std::uint32_t layer) const noexcept {
    return sliding[layer] != 0;
  }
  [[nodiscard]] std::uint32_t FfnSize(std::uint32_t layer) const noexcept {
    return ffn_sizes.empty() ? ffn_size : ffn_sizes[layer];
  }
  [[nodiscard]] std::uint32_t MaxFfnSize() const noexcept {
    std::uint32_t widest = ffn_size;
    for (auto w : ffn_sizes) {
      widest = std::max(widest, w);
    }
    return widest;
  }
  [[nodiscard]] std::uint32_t HeadDim(std::uint32_t layer) const noexcept {
    return IsSliding(layer) ? head_dim_sliding : head_dim_global;
  }
  [[nodiscard]] std::uint32_t RopeDim(std::uint32_t layer) const noexcept {
    return IsSliding(layer) ? rope_dim_sliding : rope_dim_global;
  }
  [[nodiscard]] float RopeTheta(std::uint32_t layer) const noexcept {
    return IsSliding(layer) ? rope_theta_sliding : rope_theta_global;
  }
  [[nodiscard]] std::uint32_t QDim(std::uint32_t layer) const noexcept {
    return num_heads * HeadDim(layer);
  }
  [[nodiscard]] std::uint32_t KvDim(std::uint32_t layer) const noexcept {
    return kv_heads[layer] * HeadDim(layer);
  }
  [[nodiscard]] std::uint32_t GlobalLayerCount() const noexcept;
  /// Target layer whose KV cache a shared-KV draft layer attends: the last
  /// target layer of the same attention kind.
  [[nodiscard]] std::uint32_t SharedKvSource(
      std::uint32_t draft_layer, const Config& target) const noexcept;

  /// Reads a `gemma4` target. Rejects variants this runtime does not
  /// implement (more than kMaxExpertsUsed routed experts per token, a
  /// per-layer embedding width inconsistent with the PLE tensor shapes,
  /// or a shared-KV count that leaves no layer owning KV).
  [[nodiscard]] static std::optional<Config> FromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Reads a `gemma4-assistant` MTP drafter and checks that every draft
  /// layer can attend its target KV source with identical geometry.
  [[nodiscard]] static std::optional<Config> DraftFromGguf(
      const core::GgufReader& reader, const Config& target,
      std::string* error_msg = nullptr);
};

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_CONFIG_HPP_
