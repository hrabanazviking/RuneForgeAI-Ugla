#include "src/models/qwen/probe.hpp"

#include <filesystem>
#include <string>

#include "src/families/qwen/config/qwen_config.hpp"

namespace gufo::models::qwen {

bool ProbeQwenGguf(const core::GgufReader& reader) {
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  if (architecture == "deepseek4" || architecture == "qwen4exp") {
    return false;
  }
  // Dense Qwen3 admission (generalized 2026-11-30, dense shape-widening
  // slice; originally the single pinned Zen-4B shape, 2560/36): admission
  // follows from the dense FACTS in the file, not from a shape list. A
  // qwen3 file is dense iff it carries NO qwen3.full_attention_interval
  // key and NO qwen3.ssm.* keys (a qwen3 file with either is hybrid-shaped
  // and stays refused here), and its geometry is present and internally
  // consistent: embedding, block count, feed-forward length, attention
  // head count and KV head count all present and non-zero; KV heads
  // divide the head count (GQA); head_dim (attention.key_length, or
  // embedding/head_count when the key is absent) is exact; value_length,
  // when present, equals key_length; rope dimension, when present, is
  // even and within head_dim. head_dim is additionally restricted to the
  // graph-decode online-attention dispatch set {128, 256}: that kernel
  // (attention_decode_graph.hip) carries head_dim/128 float4 vectors per
  // lane and silently no-ops outside the set, so admitting any other
  // head_dim would convert a missing feature into corrupt output (the
  // dense slice's standing silent-no-op lesson). Finally the extracted
  // config must validate as dense under ModelConfig::IsValidQwen, so the
  // probe and the config machinery can never disagree.
  if (architecture == "qwen3") {
    const std::string prefix = "qwen3.";
    const auto has_key = [&reader, &prefix](const char* name) {
      return reader.FindMetadata(prefix + name) != nullptr;
    };
    if (has_key("full_attention_interval")) return false;
    for (const char* ssm : {"ssm.conv_kernel", "ssm.state_size",
                            "ssm.group_count", "ssm.time_step_rank",
                            "ssm.inner_size"}) {
      if (has_key(ssm)) return false;
    }
    const auto embedding =
        reader.GetMetadataUint64(prefix + "embedding_length").value_or(0);
    const auto blocks =
        reader.GetMetadataUint64(prefix + "block_count").value_or(0);
    const auto ffn =
        reader.GetMetadataUint64(prefix + "feed_forward_length").value_or(0);
    const auto heads =
        reader.GetMetadataUint64(prefix + "attention.head_count").value_or(0);
    const auto kv_heads = reader.GetMetadataUint64(prefix + "attention.head_count_kv")
                              .value_or(0);
    if (embedding == 0 || blocks == 0 || ffn == 0 || heads == 0 ||
        kv_heads == 0) {
      return false;
    }
    if (kv_heads > heads || (heads % kv_heads) != 0) return false;
    std::uint64_t head_dim = 0;
    if (auto key_length =
            reader.GetMetadataUint64(prefix + "attention.key_length")) {
      head_dim = *key_length;
      if (auto value_length =
              reader.GetMetadataUint64(prefix + "attention.value_length")) {
        if (*value_length != head_dim) return false;
      }
    } else {
      if ((embedding % heads) != 0) return false;
      head_dim = embedding / heads;
    }
    if (head_dim != 128 && head_dim != 256) return false;
    if (auto rotary = reader.GetMetadataUint64(prefix + "rope.dimension_count")) {
      if (*rotary == 0 || (*rotary % 2) != 0 || *rotary > head_dim) return false;
    }
    const auto config = ExtractQwenConfig(reader);
    return config.has_value() && config->IsDenseQwen();
  }
  if (architecture != "qwen" && architecture != "qwen2" &&
      architecture != "qwen35" && architecture != "qwen38") {
    return false;
  }
  const std::string prefix = std::string(architecture) + ".";
  const auto embedding_length =
      reader.GetMetadataUint64("qwen35.embedding_length")
          .value_or(reader.GetMetadataUint64(prefix + "embedding_length")
                        .value_or(0));
  return embedding_length == 5120;
}

std::optional<sampling::TextSamplingDefaults> QwenSamplingDefaults(
    const core::ModelConfig& config) {
  return sampling::PresetDefaults(sampling::TextPreset(config));
}

std::optional<sampling::TextSamplingDefaults> QwenSamplingDefaults(
    const core::GgufReader& reader) {
  const auto config = ExtractQwenConfig(reader);
  if (!config.has_value()) {
    return std::nullopt;
  }
  return QwenSamplingDefaults(*config);
}

bool ProbeQwen(std::string_view model_root) {
  try {
    std::filesystem::path p(model_root);
    if (!std::filesystem::exists(p)) {
      return false;
    }
    if (std::filesystem::is_regular_file(p)) {
      std::string err;
      auto reader = core::GgufReader::OpenFile(p.string(), &err);
      if (!reader)
        return false;
      return ProbeQwenGguf(*reader);
    }
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::qwen
