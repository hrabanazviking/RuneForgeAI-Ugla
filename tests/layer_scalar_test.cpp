// F16-019 gate: the per-layer output scale (layer_scalar.hpp, PLE_SPEC.md
// section 6) multiplies the WHOLE block output as the block's last
// operation. Proven at two levels:
//  1. The op itself, on synthetic rows: s in {0.5, 2.0} scales by exactly
//     s (byte-identical to the reference float computation), s = 1.0 is a
//     byte-identical identity.
//  2. End to end through the CPU reference layer loop (Reference::Forward
//     with the layer trace) on a synthetic one-block GGUF miniature whose
//     only difference between runs is the bound layer_output_scale value:
//     the traced block output with scalar s is exactly s times the traced
//     output with scalar 1.0, element for element. That is the reference
//     direction: the scale acts on the finished block output, so the
//     whole row scales uniformly.
#include "layer_scalar.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "reference.hpp"
#include "tests/check.hpp"
#include "tests/gguf_builder.hpp"
#include "weights.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::BoolArray;
using gemma4_test::GgufImage;
using gemma4_test::I32Array;
using gemma4_test::Metadata;
using gemma4_test::Require;
using gemma4_test::Tensors;
using gemma4_test::TensorSpec;
using gufo::core::GgmlType;

namespace {

bool BitEqual(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void CheckOp() {
  const std::vector<float> input = {0.0F, 1.0F, -2.5F, 3.25F, -0.125F, 100.0F};
  for (float s : {0.5F, 2.0F, 0.06103515625F, 0.88671875F}) {
    std::vector<float> got = input;
    g4::ApplyLayerOutputScale(got.data(), got.size(), s);
    std::vector<float> want(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
      want[i] = input[i] * s;
    }
    Require(BitEqual(got, want), "op must scale every element by exactly s");
  }
  std::vector<float> identity = input;
  g4::ApplyLayerOutputScale(identity.data(), identity.size(), 1.0F);
  Require(BitEqual(identity, input), "scalar 1.0 must be the exact identity");
}

/// Deterministic non-trivial values in [-0.5, 0.5).
std::vector<float> Values(std::size_t n, std::uint32_t seed) {
  std::vector<float> v(n);
  std::uint32_t state = seed;
  for (std::size_t i = 0; i < n; ++i) {
    state = state * 1664525U + 1013904223U;
    v[i] = static_cast<float>((state >> 8) & 0xFFFF) / 65536.0F - 0.5F;
  }
  return v;
}

TensorSpec F16(std::uint64_t cols, std::uint64_t rows, std::uint32_t seed) {
  const std::vector<float> values = Values(cols * rows, seed);
  std::vector<std::uint8_t> data(values.size() * 2);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto half = static_cast<_Float16>(values[i]);
    std::memcpy(data.data() + i * 2, &half, 2);
  }
  return {{cols, rows}, GgmlType::kF16, data};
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
  return {
      {"general.architecture", std::string("gemma4")},
      {p + "block_count", std::uint32_t{2}},
      {p + "context_length", std::uint32_t{4096}},
      {p + "embedding_length", std::uint32_t{64}},
      {p + "feed_forward_length", std::uint32_t{128}},
      {p + "attention.head_count", std::uint32_t{4}},
      {p + "attention.head_count_kv", I32Array{{2, 1}}},
      {p + "attention.sliding_window_pattern", BoolArray{{true, false}}},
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
      {p + "embedding_length_per_layer_input", std::uint32_t{0}},
  };
}

/// Two blocks (sliding + global), hidden 64; block 0 carries the
/// given layer_output_scale, block 1 is fixed at 1.0.
Tensors MiniTensors(float scale) {
  Tensors t;
  t["token_embd.weight"] = F16(64, 8, 11);
  t["output_norm.weight"] = F32Vec(64, 1.0F);
  t["rope_freqs.weight"] = F32Vec(64, 1.0F);
  const std::string p = "blk.0.";
  t[p + "attn_norm.weight"] = F32Vec(64, 1.0F);
  t[p + "attn_q.weight"] = F16(64, 256, 21);
  t[p + "attn_k.weight"] = F16(64, 128, 31);
  t[p + "attn_v.weight"] = F16(64, 128, 41);
  t[p + "attn_q_norm.weight"] = F32Vec(64, 1.0F);
  t[p + "attn_k_norm.weight"] = F32Vec(64, 1.0F);
  t[p + "attn_output.weight"] = F16(256, 64, 51);
  t[p + "post_attention_norm.weight"] = F32Vec(64, 1.0F);
  t[p + "ffn_norm.weight"] = F32Vec(64, 1.0F);
  t[p + "ffn_gate.weight"] = F16(64, 128, 61);
  t[p + "ffn_up.weight"] = F16(64, 128, 71);
  t[p + "ffn_down.weight"] = F16(128, 64, 81);
  t[p + "post_ffw_norm.weight"] = F32Vec(64, 1.0F);
  t[p + "layer_output_scale.weight"] = F32Vec(1, scale);
  // Second block: global attention (V is the K projection, no attn_v),
  // scalar fixed at 1.0; only block 0's trace slice is compared.
  const std::string q = "blk.1.";
  t[q + "attn_norm.weight"] = F32Vec(64, 1.0F);
  t[q + "attn_q.weight"] = F16(64, 512, 23);
  t[q + "attn_k.weight"] = F16(64, 128, 33);
  t[q + "attn_q_norm.weight"] = F32Vec(128, 1.0F);
  t[q + "attn_k_norm.weight"] = F32Vec(128, 1.0F);
  t[q + "attn_output.weight"] = F16(512, 64, 53);
  t[q + "post_attention_norm.weight"] = F32Vec(64, 1.0F);
  t[q + "ffn_norm.weight"] = F32Vec(64, 1.0F);
  t[q + "ffn_gate.weight"] = F16(64, 128, 63);
  t[q + "ffn_up.weight"] = F16(64, 128, 73);
  t[q + "ffn_down.weight"] = F16(128, 64, 83);
  t[q + "post_ffw_norm.weight"] = F32Vec(64, 1.0F);
  t[q + "layer_output_scale.weight"] = F32Vec(1, 1.0F);
  return t;
}

std::vector<float> BlockTrace(float scale) {
  GgufImage image(MiniMetadata(), MiniTensors(scale));
  Require(image.reader() != nullptr, "miniature GGUF rejected: " + image.error());
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "miniature weights rejected: " + error);
  Require(w->layers[0].has_output_scale && w->layers[0].output_scale == scale,
          "bound layer_output_scale must reach the layer state");
  g4::Reference reference(*w, g4::Reference::Storage::kFloat32);
  reference.SetTrace(true);
  const std::vector<g4::TokenId> tokens = {3, 5};
  reference.Forward(tokens, nullptr, nullptr);
  return reference.LayerTrace();
}

void CheckBlock() {
  const std::vector<float> full = BlockTrace(1.0F);
  Require(full.size() == 2 * 2 * 64, "trace shape");
  // Block 0's slice of the trace: [layer 0][row][hidden].
  const std::vector<float> unscaled(full.begin(), full.begin() + 2 * 64);
  float peak = 0.0F;
  for (float v : unscaled) {
    peak = std::max(peak, std::fabs(v));
  }
  Require(peak > 0.01F, "miniature block output must be non-trivial");
  for (float s : {0.5F, 2.0F}) {
    const std::vector<float> full_scaled = BlockTrace(s);
    const std::vector<float> scaled(full_scaled.begin(),
                                    full_scaled.begin() + 2 * 64);
    std::vector<float> want(unscaled.size());
    for (std::size_t i = 0; i < unscaled.size(); ++i) {
      want[i] = unscaled[i] * s;
    }
    Require(BitEqual(scaled, want),
            "block output with scalar s must be exactly s times the "
            "scalar-1.0 block output, element for element");
  }
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    CheckOp();
    CheckBlock();
  });
}
