// Dense Qwen3 decode policy A/B (regression): run greedy continuation of a
// fixed prompt on the pinned Zen IQ2_M artifact under three execution
// policies (production fused+FP16 KV, unfused QK-norm/RoPE/KV, fused+FP32
// KV). Whichever policy first produces coherent text localizes the fault.
// Env: GUFO_T1_DENSE_ZEN_DIR (default the pinned fixtures dir).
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
using gufo::hip::QwenExecutionPolicy;
using gufo::hip::QwenGpuExecutor;
using gufo::hip::QwenGpuModel;
using gufo::hip::QwenKvCacheStorage;

std::vector<gufo::tokenization::TokenId> RunCase(
    const std::shared_ptr<const QwenGpuModel>& model, const char* name,
    QwenExecutionPolicy policy,
    const std::vector<gufo::tokenization::TokenId>& prompt) {
  std::string error;
  auto executor = QwenGpuExecutor::Create(model, &error, 512, policy);
  Expect(executor != nullptr, error);
  executor->Reset();
  auto next = executor->ForwardPromptBatch(prompt, 0, true);
  std::vector<gufo::tokenization::TokenId> out;
  std::uint32_t pos = static_cast<std::uint32_t>(prompt.size());
  for (int i = 0; i < 14; ++i) {
    out.push_back(next);
    next = executor->ForwardToken(next, pos, true);
    ++pos;
  }
  std::cout << name << " ids:";
  for (auto t : out) std::cout << " " << t;
  std::cout << std::endl;
  std::cout << name << " text: [";
  for (auto t : out)
    std::cout << executor->GetTokenizer().DecodeTokenCopy(t);
  std::cout << "]" << std::endl;
  return out;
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
  auto model = QwenGpuModel::CreateFromGguf(
      std::shared_ptr<const gufo::core::GgufReader>(std::move(owner)), &error);
  Expect(model != nullptr, error);
  auto prompt = model->GetTokenizer().Encode("Water is made of hydrogen and");
  std::cout << "prompt tokens=" << prompt.size() << std::endl;
  {
    std::string error2;
    auto seq = QwenGpuExecutor::Create(model, &error2, 512,
                                       QwenExecutionPolicy::Production());
    Expect(seq != nullptr, error2);
    seq->Reset();
    gufo::tokenization::TokenId next = 0;
    for (std::size_t p = 0; p < prompt.size(); ++p)
      next = seq->ForwardToken(prompt[p], static_cast<std::uint32_t>(p), true);
    std::vector<gufo::tokenization::TokenId> out;
    std::uint32_t pos = static_cast<std::uint32_t>(prompt.size());
    for (int i = 0; i < 14; ++i) {
      out.push_back(next);
      next = seq->ForwardToken(next, pos, true);
      ++pos;
    }
    std::cout << "sequential text: [";
    for (auto t : out)
      std::cout << seq->GetTokenizer().DecodeTokenCopy(t);
    std::cout << "]" << std::endl;
    Expect(!out.empty() && out[0] == 23552,
           "sequential decode first token is not the prefill argmax");
  }
  const auto production =
      RunCase(model, "production", QwenExecutionPolicy::Production(), prompt);
  // Greedy continuation of the pinned artifact is deterministic: the first
  // tokens are the known-coherent sequence (" oxygen. Is it true..."). A
  // decode path that drops or corrupts attention collapses to repeated
  // tokens instead, which is the regression this test guards.
  Expect(production.size() >= 4 && production[0] == 23552 &&
             production[1] == 13 && production[2] == 2160 &&
             production[3] == 432,
         "dense decode does not reproduce the coherent greedy sequence");
  auto unfused_policy = QwenExecutionPolicy::Production();
  unfused_policy.fuse_qk_norm_rope_kv = false;
  const auto unfused = RunCase(model, "unfused", unfused_policy, prompt);
  Expect(unfused == production,
         "fused and unfused QK-norm paths disagree on dense decode");
  auto fp32kv = QwenExecutionPolicy::Production();
  fp32kv.kv_cache_storage = QwenKvCacheStorage::kFp32;
  RunCase(model, "fp32kv", fp32kv, prompt);
  std::cout << "AB_DONE" << std::endl;
  return 0;
}
