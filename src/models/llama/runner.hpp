#ifndef GUFO_MODELS_LLAMA_RUNNER_HPP_
#define GUFO_MODELS_LLAMA_RUNNER_HPP_

#include <memory>
#include <string>

#include "gufo/ext/text.hpp"

namespace gufo::models::llama {

/// The llama family's TextModelRunner factory (slice F5): the
/// `create` entry InferenceBackend::load requires for the HTTP
/// serve path. Wraps the F4 GPU forward (CPU forward as the named
/// fallback, the drivers' pattern) + the F4 smollm tokenizer.
std::shared_ptr<ext::TextModelRunner> CreateLlamaTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::llama

#endif  // GUFO_MODELS_LLAMA_RUNNER_HPP_
