#pragma once

#include <string_view>

#include "gufo/ext/gguf_reader.hpp"

namespace gufo::models::llama {

/// Metadata-only claim for the llama family: true iff the file's
/// architecture is `llama` and its dense facts are present and
/// internally consistent (see ExtractLlamaConfig / LlamaConfig::IsValid).
/// No GPU, no weight load.
[[nodiscard]] bool ProbeLlama(std::string_view model_root);
[[nodiscard]] bool ProbeLlamaGguf(const core::GgufReader& reader);

}  // namespace gufo::models::llama
