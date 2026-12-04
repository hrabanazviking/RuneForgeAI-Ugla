// F16-031: PLE rung load/serve regression. Loads the real GGUF named by
// GUFO_GEMMA4_MODEL (any ladder rung -- F16, Q8_0 or Q4_K_M), runs a
// fixed-id prefill plus greedy decode steps through the engine Session
// (the stack `gufo serve` drives), and asserts the F16-030 PLE telemetry
// is balanced: exactly one gather per forwarded token row and exactly
// L injections per token row, L = the model's own layer count. This is
// the battery's permanent end-to-end PLE citizen: the op-level tests
// prove the kernels, ple_continuation proves snapshot restore, and this
// test proves a whole rung -- quantized PLE tables included -- loads and
// serves with injection active on every layer.
//
// Exits 77 (ctest skip) without GUFO_GEMMA4_MODEL, or when the model
// carries no per-layer embeddings.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "engine.hpp"

namespace g4 = gufo::models::gemma4;

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  if (!path || !*path) return 77;
  std::string error;
  g4::ModelOptions options;
  options.max_context = 4096;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  auto model = g4::Model::Load(path, options, &error);
  if (!model) {
    std::fprintf(stderr, "FAIL: rung load failed: %s\n", error.c_str());
    return 1;
  }
  if (!model->config().HasPerLayerEmbeddings()) {
    std::fprintf(stderr, "model carries no PLE; skipping\n");
    return 77;
  }
  const unsigned layers = model->config().num_layers;
  auto session = model->CreateSession(0, &error);
  if (!session) {
    std::fprintf(stderr, "FAIL: session failed: %s\n", error.c_str());
    return 1;
  }
  const std::vector<g4::TokenId> prompt = {2, 651, 6037, 235248,
                                           108, 10747, 5646, 2134};
  if (!session->Sync(prompt, &error)) {
    std::fprintf(stderr, "FAIL: prefill failed: %s\n", error.c_str());
    return 1;
  }
  std::vector<gufo::sampling::TokenId> history(prompt.begin(), prompt.end());
  gufo::sampling::SamplingConfig config;  // temperature 0 = greedy
  gufo::sampling::SamplerState sampler(config, history);
  for (int i = 0; i < 8; ++i) {
    g4::Session::DecodeResult step;
    if (!session->DecodeStep(1, sampler, &step, &error, false) ||
        step.tokens.empty()) {
      std::fprintf(stderr, "FAIL: decode step %d: %s\n", i, error.c_str());
      return 1;
    }
  }
  const auto& stats = session->Statistics();
  std::printf("PLE_RUNG_LOAD layers=%u token_rows=%llu gathers=%llu "
              "injections=%llu\n",
              layers, (unsigned long long)stats.ple_token_rows,
              (unsigned long long)stats.ple_gathers,
              (unsigned long long)stats.ple_injections);
  if (stats.ple_layers != layers || stats.ple_token_rows == 0 ||
      stats.ple_gathers != stats.ple_token_rows ||
      stats.ple_injections != stats.ple_layers * stats.ple_token_rows) {
    std::fprintf(stderr, "FAIL: PLE telemetry unbalanced on loaded rung\n");
    return 1;
  }
  return 0;
}
