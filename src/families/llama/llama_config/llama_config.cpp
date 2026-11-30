#include "src/families/llama/llama_config/llama_config.hpp"

#include "src/core/gguf_reader.hpp"

namespace gufo::models::llama {

bool LlamaConfig::IsValid(std::string* reason) const {
  const auto fail = [reason](const char* why) {
    if (reason != nullptr) *reason = why;
    return false;
  };
  if (architecture != "llama" && architecture != "mistral3")
    return fail("architecture is not llama or mistral3");
  if (!rope_scaling_type.empty()) {
    if (rope_scaling_type != "yarn")
      return fail("rope.scaling.type is not yarn (unproven scaling curve; refused by name)");
    if (!(rope_scaling_factor > 0.0F))
      return fail("rope.scaling.factor missing or non-positive for yarn scaling");
    if (rope_original_context == 0)
      return fail("rope.scaling.original_context_length missing or zero for yarn scaling");
  }
  if (attn_temperature_scale != 0.0F && rope_original_context == 0)
    return fail("attention.temperature_scale set but rope.scaling.original_context_length missing (attn-temp floor scale)");
  if (num_layers == 0) return fail("block_count missing or zero");
  if (hidden_size == 0) return fail("embedding_length missing or zero");
  if (intermediate_size == 0)
    return fail("feed_forward_length missing or zero");
  if (num_attention_heads == 0)
    return fail("attention.head_count missing or zero");
  if (num_key_value_heads == 0)
    return fail("attention.head_count_kv missing or zero");
  if (num_key_value_heads > num_attention_heads ||
      (num_attention_heads % num_key_value_heads) != 0) {
    return fail("KV heads do not divide attention heads (GQA)");
  }
  if (head_dim == 0) return fail("head_dim is zero");
  if (value_dim != 0 && value_dim != head_dim)
    return fail("attention.value_length differs from key_length");
  if (context_length == 0)
    return fail("context_length missing or zero");
  if (rotary_dim == 0 || (rotary_dim % 2) != 0 || rotary_dim > head_dim)
    return fail("rope.dimension_count not even/within head_dim");
  if (!(rope_theta > 0.0F))
    return fail("rope.freq_base missing or non-positive");
  if (vocab_size == 0) return fail("vocab size unknown");
  return true;
}

std::optional<LlamaConfig> ExtractLlamaConfig(const core::GgufReader& reader,
                                              std::string* error_msg) {
  const auto fail = [error_msg](std::string why) -> std::optional<LlamaConfig> {
    if (error_msg != nullptr) *error_msg = std::move(why);
    return std::nullopt;
  };
  LlamaConfig config;
  config.architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  if (config.architecture != "llama" && config.architecture != "mistral3") {
    return fail("general.architecture is not llama or mistral3");
  }
  const std::string prefix = config.architecture + ".";
  const auto u32 = [&reader, &prefix](const char* key) {
    return reader.GetMetadataUint32(prefix + key);
  };
  config.num_layers = u32("block_count").value_or(0);
  config.hidden_size = u32("embedding_length").value_or(0);
  config.intermediate_size = u32("feed_forward_length").value_or(0);
  config.num_attention_heads = u32("attention.head_count").value_or(0);
  config.num_key_value_heads = u32("attention.head_count_kv").value_or(0);
  config.context_length = u32("context_length").value_or(0);
  // head_dim must be exact: key_length when the file states it, else the
  // embedding must divide exactly by the head count.
  if (auto key_length = u32("attention.key_length")) {
    config.head_dim = *key_length;
  } else if (config.num_attention_heads > 0 && config.hidden_size > 0 &&
             (config.hidden_size % config.num_attention_heads) == 0) {
    config.head_dim = config.hidden_size / config.num_attention_heads;
  }
  config.value_dim = u32("attention.value_length").value_or(0);
  config.rotary_dim = u32("rope.dimension_count").value_or(config.head_dim);
  config.rope_theta = reader.GetMetadataFloat32(prefix + "rope.freq_base")
                          .value_or(0.0F);
  config.rope_scaling_type =
      reader.GetMetadataString(prefix + "rope.scaling.type").value_or("");
  config.rope_scaling_factor =
      reader.GetMetadataFloat32(prefix + "rope.scaling.factor").value_or(0.0F);
  config.rope_original_context =
      u32("rope.scaling.original_context_length").value_or(0);
  config.yarn_beta_fast = reader.GetMetadataFloat32(prefix + "rope.scaling.yarn_beta_fast").value_or(32.0F);
  config.yarn_beta_slow = reader.GetMetadataFloat32(prefix + "rope.scaling.yarn_beta_slow").value_or(1.0F);
  config.yarn_log_multiplier = reader.GetMetadataFloat32(prefix + "rope.scaling.yarn_log_multiplier").value_or(0.0F);
  config.attn_temperature_scale =
      reader.GetMetadataFloat32(prefix + "attention.temperature_scale").value_or(0.0F);
  config.rms_norm_epsilon =
      reader.GetMetadataFloat32(prefix + "attention.layer_norm_rms_epsilon")
          .value_or(0.0F);
  if (auto name = reader.GetMetadataString("general.name")) {
    config.model_name = std::string(*name);
  }
  config.tokenizer_model =
      reader.GetMetadataString("tokenizer.ggml.model").value_or("");
  config.bos_token_id =
      reader.GetMetadataUint32("tokenizer.ggml.bos_token_id").value_or(0);
  config.eos_token_id =
      reader.GetMetadataUint32("tokenizer.ggml.eos_token_id").value_or(0);
  config.unknown_token_id =
      reader.GetMetadataUint32("tokenizer.ggml.unknown_token_id").value_or(0);
  config.add_bos_token =
      reader.GetMetadataBool("tokenizer.ggml.add_bos_token").value_or(false);
  // Tensor-derived facts: vocab cross-check, tied head, and the rule L-5
  // embedding type of THIS file.
  config.vocab_size = u32("vocab_size").value_or(0);
  if (const auto* token_embd = reader.FindTensor("token_embd.weight")) {
    config.embedding_type = std::string(core::ToString(token_embd->type));
    if (config.hidden_size > 0) {
      const auto elements = token_embd->ElementCount();
      if (elements > 0 && (elements % config.hidden_size) == 0) {
        const auto tensor_vocab = elements / config.hidden_size;
        if (config.vocab_size != 0 && config.vocab_size != tensor_vocab) {
          return fail("vocab_size disagrees with token_embd.weight");
        }
        config.vocab_size = static_cast<std::uint32_t>(tensor_vocab);
      }
    }
  }
  config.tied_embeddings = !reader.HasTensor("output.weight");
  config.has_qk_norm = reader.HasTensor("blk.0.attn_q_norm.weight") ||
                       reader.HasTensor("blk.0.attn_k_norm.weight");
  std::string reason;
  if (!config.IsValid(&reason)) return fail(reason);
  return config;
}

}  // namespace gufo::models::llama
