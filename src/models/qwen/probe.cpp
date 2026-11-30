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
  // Admitted 2026-11-30 by Volmarr's decision to widen this probe: the
  // dense Qwen3 shape of the pinned Zen-4B artifacts (mradermacher
  // zen-4b-i1-GGUF) -- arch "qwen3" with embedding_length 2560 and
  // block_count 36, exactly. Any other qwen3 shape is still refused.
  if (architecture == "qwen3") {
    const auto embedding_length =
        reader.GetMetadataUint64("qwen3.embedding_length").value_or(0);
    const auto block_count =
        reader.GetMetadataUint64("qwen3.block_count").value_or(0);
    return embedding_length == 2560 && block_count == 36;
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
