#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include <chrono>
#include <iostream>

#include "src/models/llama/probe.hpp"
#include "src/models/llama/weights.hpp"

namespace gufo::models::llama {

/// F1 BOUNDARY -- named, visible, never a silent no-op.
///
/// The llama family skeleton (slice F1) implements the probe and the
/// config extraction only. Weights binding is slice F2 and the forward
/// is slice F3; until they land, every driver the claim path can reach
/// past the probe stops here with this refusal, in the same shape the
/// qwen provider used before its dense path existed (claim succeeds,
/// run refuses by name).
int RunLlamaNotYetImplemented(const ext::TextPromptOptions&,
                              const core::GgufReader& reader,
                              std::chrono::steady_clock::time_point) {
  // F2 boundary: binding now runs for real. A binding failure is
  // reported by name; a successful bind stops at the F3 boundary
  // (forward not implemented) -- the same named, visible refusal
  // shape, advanced exactly one step. Nothing is generated.
  std::string bind_error;
  const auto weights = LlamaModelWeights::LoadFromGguf(reader, &bind_error);
  if (!weights.has_value()) {
    std::cerr << "llama: weights binding refused this file: " << bind_error
              << ". Nothing was generated.\n";
    return 1;
  }
  std::cerr << "llama: weights binding landed (F2: "
            << weights->report.bound_tensors << "/"
            << weights->report.total_tensors
            << " tensors bound and reconciled); the forward is not "
               "yet implemented (F3) -- no llama decode route exists "
               "yet, so nothing was generated.\n";
  return 1;
}

int RunLlamaBenchNotYetImplemented(
    const ext::TextBenchOptions&, const std::shared_ptr<const core::GgufReader>&,
    std::chrono::steady_clock::time_point) {
  std::cerr << "llama: not yet implemented -- the llama family skeleton "
               "(F1/F2) has no bench path; weights binding landed in F2 and "
               "the forward in F3. Nothing was benchmarked.\n";
  return 1;
}

}  // namespace gufo::models::llama

void llama_register(gufo::ext::Registry& registry) {
  registry.AddTextProvider({
      .id = "llama",
      .probe = &gufo::models::llama::ProbeLlama,
      .probe_gguf = &gufo::models::llama::ProbeLlamaGguf,
      .create = nullptr,
      .bench_driver = &gufo::models::llama::RunLlamaBenchNotYetImplemented,
      .prompt_driver = &gufo::models::llama::RunLlamaNotYetImplemented,
      .chat_driver = &gufo::models::llama::RunLlamaNotYetImplemented,
      .sampling_defaults = nullptr,
  });
}
