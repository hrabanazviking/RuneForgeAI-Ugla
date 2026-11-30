// F4 stage 2: GPU forward proofs on the pinned files.
//  * Per-layer bisect: GPU PREFILL (dequant-fallback GEMM path) vs
//    GPU DECODE (packed GEMV path), hidden-state cosine per layer
//    for the final prompt token -- 1.00 required at all 24 layers.
//  * Cross-check vs the proven CPU forward: LastHidden cosine and
//    greedy next-token agreement over a continuation.
//  * head_dim-64 no-op audit: different prefix -> different hidden.
// Skips (77) without HIP build, GPU, or fixtures.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/llama/forward.hpp"
#include "src/models/llama/gpu_forward.hpp"
#include "src/models/llama/weights.hpp"

namespace {
bool g_failed = false;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    g_failed = true;
  }
}
double Cosine(const std::vector<float>& a, std::span<const float> b) {
  double da = 0, db = 0, dd = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    da += static_cast<double>(a[i]) * a[i];
    db += static_cast<double>(b[i]) * b[i];
    dd += static_cast<double>(a[i]) * b[i];
  }
  return dd / std::sqrt(da * db);
}
std::uint32_t Argmax(std::span<const float> v) {
  return static_cast<std::uint32_t>(
      std::max_element(v.begin(), v.end()) - v.begin());
}
}  // namespace

int main() {
  using namespace gufo::models::llama;
  const char* dir = std::getenv("GUFO_LLAMA_FIXTURE_DIR");
  const std::string base = dir ? dir : "/home/volmarr/src/gufo-fixtures-models";
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(
      base + "/SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf", &err);
  if (!reader) {
    std::printf("skip: %s\n", err.c_str());
    return 77;
  }
  auto w = LlamaModelWeights::LoadFromGguf(*reader, &err);
  Expect(w.has_value(), "bind: " + err);
  if (!w) return 1;
  LlamaGpuForward gpu(*w, 0, &err);
  if (!gpu.Valid()) {
    std::printf("skip: gpu forward unavailable: %s\n", err.c_str());
    return 77;
  }
  // Prompt = corpus P1 token ids (llama.cpp oracle ids for
  // "The capital of France is").
  const std::vector<std::uint32_t> prompt = {504, 3575, 282, 4649, 314};  // oracle ids, corpus row 0
  const std::size_t vocab = w->config.vocab_size;
  std::vector<float> logits(vocab);
  // Path 1: prefill with layer capture.
  gpu.SetCaptureLayers(true);
  Expect(gpu.Prefill(prompt, logits, &err), "gpu prefill: " + err);
  const std::vector<std::vector<float>> pre_layers = gpu.LayerHiddens();
  const std::vector<float> pre_hidden(gpu.LastHidden().begin(),
                                      gpu.LastHidden().end());
  const std::uint32_t pre_next = Argmax(logits);
  // Path 2: decode token by token with layer capture.
  gpu.Reset();
  std::vector<float> dlogits(vocab);
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    Expect(gpu.DecodeStep(prompt[i], dlogits, &err), "gpu decode: " + err);
  }
  const auto& dec_layers = gpu.LayerHiddens();
  double worst_cos = 1.0;
  for (std::size_t li = 0; li < pre_layers.size(); ++li) {
    const double c = Cosine(pre_layers[li], dec_layers[li]);
    worst_cos = std::min(worst_cos, c);
    std::printf("[bisect] layer %zu cosine %.6f\n", li, c);
  }
  Expect(worst_cos > 0.9999, "per-layer bisect cosine 1.00 at all layers");
  Expect(Argmax(dlogits) == pre_next, "prefill/decode next-token agreement");
  // Cross-check vs CPU forward.
  LlamaForward cpu(*w);
  std::vector<float> clogits(vocab);
  Expect(cpu.Prefill(prompt, clogits, &err), "cpu prefill: " + err);
  const double xc = Cosine(pre_hidden, cpu.LastHidden());
  std::printf("[xcheck] gpu-vs-cpu hidden cosine %.6f, cpu next %u gpu next %u\n",
              xc, Argmax(clogits), pre_next);
  Expect(xc > 0.999, "gpu vs cpu hidden cosine");
  Expect(Argmax(clogits) == pre_next, "gpu vs cpu next-token agreement");
  // Continuation agreement: greedy 12 steps on both surfaces.
  std::uint32_t ct = Argmax(clogits);
  std::uint32_t gt = pre_next;
  int agree = 0;
  for (int step = 0; step < 12; ++step) {
    if (ct == gt) ++agree;
    Expect(cpu.DecodeStep(ct, clogits, &err), "cpu cont: " + err);
    Expect(gpu.DecodeStep(gt, dlogits, &err), "gpu cont: " + err);
    ct = Argmax(clogits);
    gt = Argmax(dlogits);
  }
  std::printf("[xcheck] greedy continuation agreement %d/12\n", agree);
  Expect(agree >= 11, "greedy continuation agreement >= 11/12");
  // No-op audit: a different prefix must change the hidden state.
  gpu.Reset();
  const std::vector<std::uint32_t> other = {504, 2365, 6354, 16438, 27003};  // "The quick brown fox jumps"
  Expect(gpu.Prefill(other, logits, &err), "gpu prefill other: " + err);
  double max_diff = 0;
  const auto lh = gpu.LastHidden();
  for (std::size_t i = 0; i < lh.size(); ++i) {
    max_diff = std::max(max_diff,
                        static_cast<double>(std::abs(lh[i] - pre_hidden[i])));
  }
  std::printf("[audit] head_dim-64 prefix sensitivity max_diff %.4f\n", max_diff);
  Expect(max_diff > 1e-3, "head_dim-64 attention is not a no-op");
  std::printf(g_failed ? "LLAMA GPU FORWARD: FAIL\n"
                       : "LLAMA GPU FORWARD: PASS\n");
  return g_failed ? 1 : 0;
}
