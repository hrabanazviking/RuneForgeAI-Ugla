// Dense Qwen3 layer bisect (regression): compare per-layer hidden states of
// the batched prefill path against the sequential decode path for a single
// token at position 0 on the pinned Zen IQ2_M artifact. The two paths must
// agree per layer; the first divergent layer localizes a forward-path fault.
// Target-layer capture is capped at 5 taps, so layers are swept in groups.
// Env: GUFO_T1_DENSE_ZEN_DIR (default the pinned fixtures dir).
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {
void Expect(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}
}  // namespace

int main() {
  const char* env = std::getenv("GUFO_T1_DENSE_ZEN_DIR");
  const std::string dir =
      env != nullptr ? env : "/home/volmarr/src/gufo-fixtures-models/zen";
  const std::string path = dir + "/zen-4b.i1-IQ2_M.gguf";
  if (!std::filesystem::exists(path)) return 77;
  std::string error;
  auto owner = gufo::core::GgufReader::OpenFile(path, &error);
  Expect(owner != nullptr, error);
  auto executor = gufo::hip::QwenGpuExecutor::CreateFromGguf(
      std::shared_ptr<const gufo::core::GgufReader>(std::move(owner)), &error,
      256);
  Expect(executor != nullptr, error);
  const auto& config = executor->GetConfig();
  const std::size_t hidden = config.hidden_size;
  const std::uint32_t layers = config.num_layers;
  std::cout << "arch=" << config.architecture << " layers=" << layers
            << " hidden=" << hidden
            << " interval=" << config.full_attention_interval << std::endl;
  auto tokens = executor->GetTokenizer().Encode("Water");
  Expect(!tokens.empty(), "tokenizer produced no tokens");
  const auto tok = tokens[0];
  std::cout << "token=" << tok << std::endl;
  executor->ReservePromptHiddenCapture(5, nullptr);

  constexpr std::uint32_t kGroup = 5;
  bool first = true;
  double min_cos = 1.0;
  for (std::uint32_t base = 0; base < layers; base += kGroup) {
    std::vector<std::uint32_t> ids;
    for (std::uint32_t i = base; i < std::min(base + kGroup, layers); ++i)
      ids.push_back(i);
    executor->Reset();
    executor->SetPromptHiddenCapture(true, ids);
    const auto next_a = executor->ForwardPromptBatch(
        std::span<const gufo::tokenization::TokenId>(&tok, 1), 0, true);
    auto ha = executor->GetPromptHiddenStates();
    std::vector<float> hidden_a(ha.begin(), ha.end());
    executor->Reset();
    executor->SetPromptHiddenCapture(true, ids);
    const auto next_b = executor->ForwardToken(tok, 0, true);
    auto hb = executor->CopyLastHidden();
    std::vector<float> hidden_b(hb.begin(), hb.end());
    if (first) {
      std::cout << "next_a=" << next_a << " next_b=" << next_b << std::endl;
      Expect(next_a == next_b,
             "prefill and decode disagree on the next token");
      first = false;
    }
    const std::size_t rows =
        std::min(hidden_a.size(), hidden_b.size()) / hidden;
    Expect(rows == ids.size(), "tap row count mismatch");
    for (std::size_t r = 0; r < rows; ++r) {
      double dot = 0.0, na = 0.0, nb = 0.0, maxd = 0.0;
      for (std::size_t i = 0; i < hidden; ++i) {
        const double a = hidden_a[r * hidden + i];
        const double b = hidden_b[r * hidden + i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        maxd = std::max(maxd, std::abs(a - b));
      }
      const double layer_cos = dot / (std::sqrt(na * nb) + 1e-30);
      min_cos = std::min(min_cos, layer_cos);
      std::cout << "layer " << ids[r]
                << " cos=" << layer_cos
                << " maxabs=" << maxd << " rms_a=" << std::sqrt(na / hidden)
                << " rms_b=" << std::sqrt(nb / hidden) << std::endl;
    }
  }
  std::cout << "min per-layer cos=" << min_cos << std::endl;
  Expect(min_cos > 0.995,
         "prefill and decode hidden states diverge on a dense layer");
  std::cout << "BISECT_DONE" << std::endl;
  return 0;
}
