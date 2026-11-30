#ifndef GUFO_FAMILIES_LLAMA_LLAMA_CONFIG_LLAMA_CONFIG_HPP_
#define GUFO_FAMILIES_LLAMA_LLAMA_CONFIG_LLAMA_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>

namespace gufo::core {
class GgufReader;
}  // namespace gufo::core

namespace gufo::models::llama {

/// Architectural configuration of a dense llama-architecture GGUF, read
/// entirely from the file's own metadata (dossier rule L-4: no llama
/// constant -- rope base, BOS/EOS behaviour, template facts -- may be
/// hard-coded from "how llama usually is").
///
/// The stack this describes is the plain dense transformer: every layer
/// is full attention (GQA), there is no recurrent/SSM state, no QK-norm
/// in the llama line, and RoPE uses the NeoX (split-half) pairing.
struct LlamaConfig {
  std::string architecture;
  std::string model_name;
  std::uint32_t num_layers{0};
  std::uint32_t hidden_size{0};       ///< llama.embedding_length
  std::uint32_t intermediate_size{0};  ///< llama.feed_forward_length
  std::uint32_t num_attention_heads{0};
  std::uint32_t num_key_value_heads{0};
  std::uint32_t head_dim{0};   ///< llama.attention.key_length
  std::uint32_t value_dim{0};  ///< llama.attention.value_length
  std::uint32_t vocab_size{0};
  std::uint32_t context_length{0};
  std::uint32_t rotary_dim{0};  ///< llama.rope.dimension_count
  float rope_theta{0.0F};       ///< <arch>.rope.freq_base
  /// RoPE scaling facts, read from the file when present (Mistral
  /// delta, slice M1): `<arch>.rope.scaling.*`. Empty type = the file
  /// carries no scaling (every llama file so far). A non-empty type
  /// other than "yarn" is refused by name in IsValid -- an unproven
  /// scaling curve must never be silently read as plain RoPE (rule
  /// M-1: scaling parameters come from the file or the arch has not
  /// landed).
  std::string rope_scaling_type;  ///< <arch>.rope.scaling.type
  float rope_scaling_factor{0.0F};  ///< <arch>.rope.scaling.factor
  std::uint32_t rope_original_context{0};  ///< ...original_context_length
  float yarn_beta_fast{32.0F};   ///< <arch>.rope.scaling.yarn_beta_fast
  float yarn_beta_slow{1.0F};    ///< <arch>.rope.scaling.yarn_beta_slow
  float yarn_log_multiplier{0.0F};  ///< <arch>.rope.scaling.yarn_log_multiplier
  /// `<arch>.attention.temperature_scale` (0 when absent): the
  /// llama-4-style attention temperature tuning mistral3 carries --
  /// Q is scaled per query position by
  /// log(floor(pos / rope_original_context) + 1) * scale + 1
  /// (llama.cpp llm_graph_input_attn_temp, log form). Non-zero with
  /// no original context is invalid (llama.cpp throws the same way).
  float attn_temperature_scale{0.0F};
  float rms_norm_epsilon{0.0F};
  std::string tokenizer_model;  ///< tokenizer.ggml.model ("gpt2" for SmolLM2)
  std::uint32_t bos_token_id{0};
  std::uint32_t eos_token_id{0};
  std::uint32_t unknown_token_id{0};
  bool add_bos_token{false};
  /// True when the file carries no separate `output.weight` tensor: the
  /// LM head is the (transposed) embedding. Tensor-derived; on a
  /// metadata-only file with no tensors at all this reads true vacuously
  /// and `embedding_type` stays empty.
  bool tied_embeddings{true};
  /// Storage type of `token_embd.weight` in THIS file (core::ToString of
  /// its GgmlType), empty when the file carries no such tensor. Recorded
  /// per file because of dossier rule L-5: mixed files put a different
  /// quant type in the embedding than in the blocks (both SmolLM2 i1
  /// artifacts carry a Q5_K embedding under IQ2_S/IQ3_S and IQ1_S block
  /// mixes), and the embedding lookup must dispatch on this type.
  std::string embedding_type;
  /// True when any layer carries attn_q_norm/attn_k_norm tensors. Llama
  /// has none; the flag exists so a file that grows them is seen, not
  /// silently read as plain llama (F2 must refuse or handle them).
  bool has_qk_norm{false};

  /// The family's structural validity rules, stated once here so the
  /// probe and every later consumer can never disagree: all geometry
  /// present and non-zero; KV heads divide the head count (GQA);
  /// head_dim exact (key_length, or embedding/heads when absent) and
  /// value_length, when present, equal to it; rotary_dim even and
  /// within head_dim; rope freq_base present and positive.
  [[nodiscard]] bool IsValid(std::string* reason = nullptr) const;
};

/// Extracts and validates the llama configuration a GGUF file records
/// under the `llama.` metadata prefix. CPU-only by construction: reads
/// GGUF metadata/tensor headers through the core reader, reaches no
/// HIP. `error_msg`, when supplied, receives the rejection reason.
/// Returns no value when the file is not an admissible llama config.
[[nodiscard]] std::optional<LlamaConfig> ExtractLlamaConfig(
    const core::GgufReader& reader, std::string* error_msg = nullptr);

}  // namespace gufo::models::llama

#endif  // GUFO_FAMILIES_LLAMA_LLAMA_CONFIG_LLAMA_CONFIG_HPP_
