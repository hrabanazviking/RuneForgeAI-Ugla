// F16-030 gate (a) (CPU): the PLE silent-skip audit's asserting test.
//
// A PLE miniature (2 blocks, ple_dim 16) runs a prefill forward and a
// decode forward on the reference path. The telemetry counters must
// show exactly one gather per token row, one projection per forward,
// and exactly L injections per token row at EVERY layer. Run this
// binary with GUFO_PLE_DISABLE_LAYERS=<layer> (the test-only sabotage
// switch, ple_telemetry.hpp) and the assertions below FAIL -- that
// loud failure is the gate's proof that a skipped injection can never
// pass the suite in silence.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "ple_telemetry.hpp"
#include "reference.hpp"
#include "tests/check.hpp"
#include "tests/gguf_builder.hpp"
#include "weights.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;
using gemma4_test::Run;
using gemma4_test::GgufImage;
using gemma4_test::Metadata;
using gemma4_test::TensorSpec;
using gemma4_test::Tensors;
using gemma4_test::BoolArray;
using gemma4_test::I32Array;
using gufo::core::GgmlType;

namespace {

std::vector<float> Values(std::size_t n, std::uint32_t seed) {
  std::vector<float> v(n);
  std::uint32_t state = seed;
  for (std::size_t i = 0; i < n; ++i) {
    state = state * 1664525U + 1013904223U;
    v[i] = static_cast<float>((state >> 8) & 0xFFFF) / 65536.0F - 0.5F;
  }
  return v;
}

TensorSpec F16Spec(std::uint64_t cols, std::uint64_t rows, std::uint32_t seed) {
  const std::vector<float> values = Values(cols * rows, seed);
  std::vector<std::uint8_t> data(values.size() * 2);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto half = static_cast<_Float16>(values[i]);
    std::memcpy(data.data() + i * 2, &half, 2);
  }
  return {{cols, rows}, GgmlType::kF16, data};
}

TensorSpec F16Zero(std::uint64_t cols, std::uint64_t rows) {
  return {{cols, rows}, GgmlType::kF16,
          std::vector<std::uint8_t>(cols * rows * 2, 0)};
}

TensorSpec F32Vec(std::uint64_t n, float value) {
  std::vector<std::uint8_t> data(n * 4);
  for (std::uint64_t i = 0; i < n; ++i) {
    std::memcpy(data.data() + i * 4, &value, 4);
  }
  return {{n}, GgmlType::kF32, data};
}

Metadata MiniMetadata() {
  const std::string p = "gemma4.";
  Metadata m = {
      {"general.architecture", std::string("gemma4")},
      {p + "block_count", std::uint32_t{2}},
      {p + "context_length", std::uint32_t{4096}},
      {p + "embedding_length", std::uint32_t{64}},
      {p + "feed_forward_length", std::uint32_t{128}},
      {p + "attention.head_count", std::uint32_t{4}},
      {p + "attention.key_length", std::uint32_t{128}},
      {p + "attention.value_length", std::uint32_t{128}},
      {p + "attention.key_length_swa", std::uint32_t{64}},
      {p + "attention.value_length_swa", std::uint32_t{64}},
      {p + "rope.dimension_count", std::uint32_t{128}},
      {p + "rope.dimension_count_swa", std::uint32_t{64}},
      {p + "rope.freq_base", 1000000.0F},
      {p + "rope.freq_base_swa", 10000.0F},
      {p + "attention.sliding_window", std::uint32_t{16}},
      {p + "attention.layer_norm_rms_epsilon", 1e-6F},
      {p + "final_logit_softcapping", 30.0F},
      {p + "attention.shared_kv_layers", std::uint32_t{0}},
      {p + "embedding_length_per_layer_input", std::uint32_t{16}},
      {p + "attention.head_count_kv", I32Array{{2, 1}}},
      {p + "attention.sliding_window_pattern", BoolArray{{true, false}}},
  };
  return m;
}

void AddBlock(Tensors* t, int b, float scale) {
  const std::string p = "blk." + std::to_string(b) + ".";
  const std::uint32_t s = static_cast<std::uint32_t>(b);
  const bool sliding = b != 1;
  const std::uint64_t qdim = sliding ? 256 : 512;
  (*t)[p + "attn_norm.weight"] = F32Vec(64, 1.0F);
  (*t)[p + "attn_q.weight"] = F16Zero(64, qdim);
  (*t)[p + "attn_k.weight"] = F16Zero(64, 128);
  if (b == 0) (*t)[p + "attn_v.weight"] = F16Zero(64, 128);
  (*t)[p + "attn_k_norm.weight"] = F32Vec(sliding ? 64 : 128, 1.0F);
  (*t)[p + "attn_q_norm.weight"] = F32Vec(sliding ? 64 : 128, 1.0F);
  (*t)[p + "attn_output.weight"] = F16Zero(qdim, 64);
  (*t)[p + "post_attention_norm.weight"] = F32Vec(64, 1.0F);
  (*t)[p + "ffn_norm.weight"] = F32Vec(64, 1.0F);
  (*t)[p + "ffn_gate.weight"] = F16Zero(64, 128);
  (*t)[p + "ffn_up.weight"] = F16Zero(64, 128);
  (*t)[p + "ffn_down.weight"] = F16Zero(128, 64);
  (*t)[p + "post_ffw_norm.weight"] = F32Vec(64, 1.0F);
  (*t)[p + "layer_output_scale.weight"] = F32Vec(1, scale);
  (*t)[p + "inp_gate.weight"] = F16Spec(64, 16, 91 + s);
  (*t)[p + "proj.weight"] = F16Spec(16, 64, 93 + s);
  (*t)[p + "post_norm.weight"] = F32Vec(64, 1.0F);
}

void CheckCounters() {
  Tensors t;
  t["token_embd.weight"] = F16Spec(64, 8, 11);
  t["output_norm.weight"] = F32Vec(64, 1.0F);
  t["rope_freqs.weight"] = F32Vec(64, 1.0F);
  t["per_layer_token_embd.weight"] = F16Spec(32, 8, 99);
  t["per_layer_model_proj.weight"] = F16Spec(64, 32, 97);
  t["per_layer_proj_norm.weight"] = F32Vec(16, 1.0F);
  AddBlock(&t, 0, 0.5F);
  AddBlock(&t, 1, 2.0F);
  GgufImage image(MiniMetadata(), t);
  Require(image.reader() != nullptr, "audit miniature rejected: " + image.error());
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "audit weights rejected: " + error);
  g4::Reference ref(*w, g4::Reference::Storage::kFloat32);
  const std::vector<g4::TokenId> prefill = {3, 0};
  const std::vector<g4::TokenId> decode = {5};
  ref.Forward(prefill, nullptr, nullptr);
  ref.Forward(decode, nullptr, nullptr);
  const g4::PleTelemetry& ple = ref.PleTelemetryCounters();
  Require(ple.forwards == 2, "PLE forwards counter");
  Require(ple.token_rows == 3, "PLE token_rows counter");
  Require(ple.gathers == 3, "PLE gathers must equal token rows");
  Require(ple.projections_cpu == 2, "PLE projections counter");
  Require(ple.injections_per_layer.size() == 2, "PLE layer counter shape");
  for (std::size_t l = 0; l < ple.injections_per_layer.size(); ++l) {
    Require(ple.injections_per_layer[l] == 3,
            "PLE layer " + std::to_string(l) +
                " must inject exactly once per token row (silent-skip audit)");
  }
  Require(ple.Balanced(), "PLE telemetry must be balanced");
  Require(ple.TotalInjections() == 2 * 3, "PLE total injections == L * rows");
}

}  // namespace

int main() {
  return Run([] { CheckCounters(); });
}
