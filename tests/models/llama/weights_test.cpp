// F2: llama weights-binding coverage on the qwen_dense_weights_test
// pattern. Synthetic GGUFs at a small geometry (hidden 256, 4 heads x
// head_dim 64, MHA, ffn 512, vocab 512) reproduce BOTH pinned files'
// type censuses exactly at 24 layers (218 tensors: Q5_K embedding x1,
// F32 norms x49, 168 projections in each file's IQ mix), so the
// census-vs-binding reconciliation is proven per file shape. Refusal
// cases: missing tensor, wrong (gated) width, QK-norm surprise,
// unbindable embedding type (rule L-5 fail-closed), plus the untied
// file handled per its facts. Env-gated real-artifact binds assert
// 218/218 on the on-disk files.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/llama/weights.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {
using gufo::core::GgmlType;
using gufo::test_fixture::GgufBuilder;
using namespace gufo::models::llama;

void Expect(bool c, const std::string& m) {
  if (!c) { std::cerr << "FAIL: " << m << "\n"; std::exit(1); }
}
constexpr std::uint64_t kHidden = 256, kHeads = 4, kHeadDim = 64;
constexpr std::uint64_t kAttn = kHeads * kHeadDim;  // 256
constexpr std::uint64_t kInter = 512, kVocab = 512;
constexpr std::uint32_t kLayers = 24;

struct Opts {
  std::vector<GgmlType> proj_types;  // 168 entries for 24 layers
  GgmlType embd = GgmlType::kQ5_K;
  bool omit_ffn_up_layer3 = false;
  bool gated_q = false;
  bool add_qk_norm = false;
  bool add_output = false;
  std::uint32_t layers = kLayers;
};

std::vector<std::uint8_t> Build(const Opts& o) {
  GgufBuilder b;
  b.AddMetadataString("general.architecture", "llama");
  b.AddMetadataString("general.name", "llama-synthetic");
  b.AddMetadataUint32("llama.block_count", o.layers);
  b.AddMetadataUint32("llama.embedding_length", kHidden);
  b.AddMetadataUint32("llama.feed_forward_length", kInter);
  b.AddMetadataUint32("llama.attention.head_count", kHeads);
  b.AddMetadataUint32("llama.attention.head_count_kv", kHeads);
  b.AddMetadataUint32("llama.attention.key_length", kHeadDim);
  b.AddMetadataUint32("llama.attention.value_length", kHeadDim);
  b.AddMetadataUint32("llama.context_length", 8192);
  b.AddMetadataUint32("llama.vocab_size", kVocab);
  b.AddMetadataUint32("llama.rope.dimension_count", kHeadDim);
  b.AddMetadataFloat32("llama.rope.freq_base", 130000.0F);
  b.AddMetadataFloat32("llama.attention.layer_norm_rms_epsilon", 1e-5F);
  std::uint64_t off = 0; std::size_t pi = 0;
  const auto add = [&](const std::string& n, std::vector<std::uint64_t> d, GgmlType t) {
    b.AddTensor(n, d, t, off);
    std::uint64_t el = 1; for (auto x : d) el *= x;
    off += gufo::quant::EncodedSizeBytes(t, static_cast<std::size_t>(el));
  };
  const auto proj = [&]() { return o.proj_types.at(pi++ % o.proj_types.size()); };
  add("token_embd.weight", {kHidden, kVocab}, o.embd);
  add("output_norm.weight", {kHidden}, GgmlType::kF32);
  if (o.add_output) add("output.weight", {kHidden, kVocab}, GgmlType::kQ5_K);
  for (std::uint32_t i = 0; i < o.layers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    add(p + "attn_norm.weight", {kHidden}, GgmlType::kF32);
    add(p + "ffn_norm.weight", {kHidden}, GgmlType::kF32);
    add(p + "attn_q.weight", {kHidden, o.gated_q ? 2 * kAttn : kAttn}, proj());
    add(p + "attn_k.weight", {kHidden, kAttn}, proj());
    add(p + "attn_v.weight", {kHidden, kAttn}, proj());
    add(p + "attn_output.weight", {kAttn, kHidden}, proj());
    add(p + "ffn_gate.weight", {kHidden, kInter}, proj());
    if (!(o.omit_ffn_up_layer3 && i == 1)) add(p + "ffn_up.weight", {kHidden, kInter}, proj()); else pi++;
    add(p + "ffn_down.weight", {kInter, kHidden}, proj());
    if (o.add_qk_norm && i == 0) { add(p + "attn_q_norm.weight", {kHeadDim}, GgmlType::kF32); add(p + "attn_k_norm.weight", {kHeadDim}, GgmlType::kF32); }
  }
  return b.Build();
}

std::optional<LlamaModelWeights> Bind(const std::vector<std::uint8_t>& bin, std::string* err) {
  auto r = gufo::core::GgufReader::OpenMemory(bin.data(), bin.size(), err);
  Expect(r != nullptr, "reader open: " + *err);
  return LlamaModelWeights::LoadFromGguf(*r, err);
}

std::vector<GgmlType> Mix(std::vector<std::pair<GgmlType, int>> parts) {
  std::vector<GgmlType> v; for (auto& [t, n] : parts) for (int i = 0; i < n; ++i) v.push_back(t); return v;
}

void CheckCensus(const char* label, const Opts& o, const std::map<std::string, std::size_t>& want) {
  std::string err; auto w = Bind(Build(o), &err);
  Expect(w.has_value(), std::string(label) + " binds: " + err);
  Expect(w->report.total_tensors == 218, std::string(label) + " total 218");
  Expect(w->report.bound_tensors == 218, std::string(label) + " bound 218/218");
  Expect(w->report.bound_by_type == want, std::string(label) + " census reconciliation");
  Expect(w->output_is_tied && w->output.data == w->token_embd.data, std::string(label) + " tied head = embedding");
  Expect(w->config.embedding_type == "Q5_K", std::string(label) + " embedding_type Q5_K (L-5)");
  Expect(!LlamaEmbeddingBindingPath(GgmlType::kQ5_K).empty(), "Q5_K embedding path named");
  Expect(w->report.types_without_llama_decode_route.empty(), std::string(label) + " F3: CPU route gap closed");
  Expect(w->report.types_without_llama_gpu_route.empty(), std::string(label) + " F4: GPU route gap closed for every bound type");
  std::cout << label << ": 218/218 reconciled\n";
}

void TestReal(const char* env, const std::map<std::string, std::size_t>& want) {
  const char* path = std::getenv(env);
  if (!path) { std::cout << env << " unset; real-artifact bind skipped\n"; return; }
  std::string err; auto r = gufo::core::GgufReader::OpenFile(path, &err);
  Expect(r != nullptr, std::string("real reader: ") + err);
  auto w = LlamaModelWeights::LoadFromGguf(*r, &err);
  Expect(w.has_value(), std::string("real bind: ") + err);
  Expect(w->report.bound_tensors == 218 && w->report.total_tensors == 218, "real 218/218");
  Expect(w->report.bound_by_type == want, "real census reconciliation");
  Expect(w->output_is_tied, "real tied head");
  std::cout << env << ": real file 218/218 reconciled\n";
}
void TestRealMinistral() {
  // M1 stage 1: the pinned Ministral-3-3B Q4_K_M file binds through
  // the llama binder unchanged in structure (236/236 reconciled;
  // census F32 53 / Q4_K 156 / Q6_K 27; Q6_K embedding per L-5; tied
  // head). The GPU route gap at stage 1 is exactly {Q4_K, Q6_K} --
  // stage 2 owns closing it with bit-exact parity proof.
  const char* env = "GUFO_LLAMA_WEIGHTS_MINISTRAL3_Q4KM_GGUF";
  const char* path = std::getenv(env);
  if (!path) { std::cout << env << " unset; ministral bind skipped\n"; return; }
  std::string err; auto r = gufo::core::GgufReader::OpenFile(path, &err);
  Expect(r != nullptr, std::string("ministral reader: ") + err);
  auto w = LlamaModelWeights::LoadFromGguf(*r, &err);
  Expect(w.has_value(), std::string("ministral bind: ") + err);
  if (!w) return;
  Expect(w->report.bound_tensors == 236 && w->report.total_tensors == 236, "ministral 236/236");
  Expect(w->report.bound_by_type == std::map<std::string, std::size_t>{{"F32", 53}, {"Q4_K", 156}, {"Q6_K", 27}}, "ministral census reconciliation");
  Expect(w->output_is_tied, "ministral tied head");
  Expect(w->config.embedding_type == "Q6_K", "ministral embedding_type Q6_K (L-5)");
  Expect(w->report.types_without_llama_decode_route.empty(), "ministral CPU route complete");
  std::cout << env << ": real file 236/236 reconciled; GPU route gap: ";
  for (const auto& t : w->report.types_without_llama_gpu_route) std::cout << t << ' ';
  std::cout << "\n";
}
}  // namespace

int main() {
  CheckCensus("IQ2_M-shape", {.proj_types = Mix({{GgmlType::kIQ2_S, 117}, {GgmlType::kIQ3_S, 51}})},
              {{"F32", 49}, {"IQ2_S", 117}, {"IQ3_S", 51}, {"Q5_K", 1}});
  CheckCensus("IQ1_S-shape", {.proj_types = Mix({{GgmlType::kIQ1_S, 117}, {GgmlType::kIQ2_XXS, 24}, {GgmlType::kQ2_K, 27}})},
              {{"F32", 49}, {"IQ1_S", 117}, {"IQ2_XXS", 24}, {"Q2_K", 27}, {"Q5_K", 1}});
  { std::string e; auto w = Bind(Build({.proj_types = Mix({{GgmlType::kIQ2_S, 14}}), .omit_ffn_up_layer3 = true, .layers = 2}), &e);
    Expect(!w.has_value() && e.find("ffn_up") != std::string::npos, "missing tensor refused by name: " + e); }
  { std::string e; auto w = Bind(Build({.proj_types = Mix({{GgmlType::kIQ2_S, 14}}), .gated_q = true, .layers = 2}), &e);
    Expect(!w.has_value() && e.find("attn_q") != std::string::npos, "gated width refused: " + e); }
  { std::string e; auto w = Bind(Build({.proj_types = Mix({{GgmlType::kIQ2_S, 14}}), .add_qk_norm = true, .layers = 2}), &e);
    Expect(!w.has_value() && e.find("QK-norm") != std::string::npos, "qk-norm surprise refused: " + e); }
  { std::string e; auto w = Bind(Build({.proj_types = Mix({{GgmlType::kIQ2_S, 14}}), .embd = GgmlType::kQ4_0, .layers = 2}), &e);
    Expect(!w.has_value() && e.find("Q4_0") != std::string::npos, "L-5 fail-closed on Q4_0 embedding: " + e);
    Expect(LlamaEmbeddingBindingPath(GgmlType::kQ4_0).empty(), "Q4_0 has no embedding path"); }
  { std::string e; auto w = Bind(Build({.proj_types = Mix({{GgmlType::kIQ2_S, 14}}), .add_output = true, .layers = 2}), &e);
    Expect(w.has_value(), "untied file binds: " + e);
    Expect(!w->output_is_tied && w->output.data != w->token_embd.data, "untied head separate");
    Expect(w->report.bound_tensors == w->report.total_tensors, "untied reconciliation complete"); }
  TestReal("GUFO_LLAMA_WEIGHTS_SMOLLM2_IQ2M_GGUF", {{"F32", 49}, {"IQ2_S", 117}, {"IQ3_S", 51}, {"Q5_K", 1}});
  TestReal("GUFO_LLAMA_WEIGHTS_SMOLLM2_IQ1S_GGUF", {{"F32", 49}, {"IQ1_S", 117}, {"IQ2_XXS", 24}, {"Q2_K", 27}, {"Q5_K", 1}});
  TestRealMinistral();
  std::cout << "llama weights test: OK\n";
  return 0;
}
