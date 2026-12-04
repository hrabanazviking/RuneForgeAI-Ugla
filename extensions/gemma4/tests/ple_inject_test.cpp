// F16-022 gate (CPU): the gated PLE residual injection
// (ple_inject.hpp, PLE_SPEC.md section 5).
//
//  1. Op level: PleGateActivate against an independent double
//     computation of gelu_tanh(gate) * ple_slice.
//  2. End to end: a GGUF miniature whose attention and FFN weights are
//     all zero, so each block reduces to x -> (x + PLE branch(x))
//     * layer_output_scale with the branch fully computable in this
//     test from x0 and the exposed ple_in. The traced block outputs
//     must match that computation at every layer -- this pins the
//     injection point (after the FFN residual), the branch order
//     (gate -> gelu -> x ple_in -> proj -> post_norm -> add) and the
//     scale-last order together: any other placement changes the
//     numbers. Scales are 0.5 and 2.0 so a scale applied before the
//     add, or only to the branch, fails loudly.
//  3. Shared-KV miniature: 3 blocks, the last one shared (no K/V
//     tensors, sliding, kv_source = block 0). Forward must complete
//     for a prefill call and a decode call, with finite traces (the
//     F16-018 binding-only gap F16-022 had to close).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ple_inject.hpp"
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

float Half(float v) { return static_cast<float>(static_cast<_Float16>(v)); }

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

double GeluTanhRef(double x) {
  return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

void CheckOp() {
  const std::vector<float> gate = Values(256, 7);
  const std::vector<float> slice = Values(256, 8);
  std::vector<float> out(256);
  g4::PleGateActivate(gate.data(), slice.data(), 256, out.data());
  for (std::size_t i = 0; i < 256; ++i) {
    const double want = GeluTanhRef(gate[i]) * slice[i];
    Require(std::fabs(out[i] - want) < 1e-6, "op mismatch");
  }
}

Metadata MiniMetadata(std::uint32_t blocks, std::uint32_t shared) {
  const std::string p = "gemma4.";
  Metadata m = {
      {"general.architecture", std::string("gemma4")},
      {p + "block_count", blocks},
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
      {p + "attention.shared_kv_layers", shared},
      {p + "embedding_length_per_layer_input", std::uint32_t{16}},
  };
  if (blocks == 2) {
    m[p + "attention.head_count_kv"] = I32Array{{2, 1}};
    m[p + "attention.sliding_window_pattern"] = BoolArray{{true, false}};
  } else {
    m[p + "attention.head_count_kv"] = I32Array{{2, 1, 2}};
    m[p + "attention.sliding_window_pattern"] = BoolArray{{true, false, true}};
  }
  return m;
}

// Block tensors with zero attention/FFN (so the block is exactly the
// PLE branch + scale) and real PLE weights. `kv` false omits K/V.
void AddBlock(Tensors* t, int b, bool kv, float scale) {
  const std::string p = "blk." + std::to_string(b) + ".";
  const std::uint32_t s = static_cast<std::uint32_t>(b);
  const bool sliding = b != 1;
  const std::uint64_t qdim = sliding ? 256 : 512;
  (*t)[p + "attn_norm.weight"] = F32Vec(64, 1.0F);
  (*t)[p + "attn_q.weight"] = F16Zero(64, qdim);
  if (kv) {
    (*t)[p + "attn_k.weight"] = F16Zero(64, 128);
    if (b == 0) (*t)[p + "attn_v.weight"] = F16Zero(64, 128);
    (*t)[p + "attn_k_norm.weight"] = F32Vec(sliding ? 64 : 128, 1.0F);
  }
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

Tensors Globals(std::uint32_t blocks) {
  Tensors t;
  t["token_embd.weight"] = F16Spec(64, 8, 11);
  t["output_norm.weight"] = F32Vec(64, 1.0F);
  t["rope_freqs.weight"] = F32Vec(64, 1.0F);
  t["per_layer_token_embd.weight"] = F16Spec(16 * blocks, 8, 99);
  t["per_layer_model_proj.weight"] = F16Spec(64, 16 * blocks, 97);
  t["per_layer_proj_norm.weight"] = F32Vec(16, 1.0F);
  return t;
}

void CheckEndToEnd() {
  Tensors t = Globals(2);
  AddBlock(&t, 0, true, 0.5F);
  AddBlock(&t, 1, true, 2.0F);
  GgufImage image(MiniMetadata(2, 0), t);
  Require(image.reader() != nullptr, "miniature rejected: " + image.error());
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "weights rejected: " + error);
  g4::Reference ref(*w, g4::Reference::Storage::kFloat32);
  ref.SetTrace(true);
  const std::vector<g4::TokenId> tokens = {3, 0};
  ref.Forward(tokens, nullptr, nullptr);
  const std::vector<float>& trace = ref.LayerTrace();
  const std::vector<float>& ple_in = ref.PerLayerInputs();
  Require(trace.size() == 2 * 2 * 64, "trace shape");
  Require(ple_in.size() == 2 * 2 * 16, "ple_in shape");
  const std::vector<float> emb = Values(64 * 8, 11);
  const float scales[2] = {0.5F, 2.0F};
  for (std::size_t r = 0; r < 2; ++r) {
    std::vector<double> x(64);
    for (std::size_t i = 0; i < 64; ++i) {
      x[i] = Half(emb[tokens[r] * 64 + i]) * 8.0;  // sqrt(64)
    }
    for (int l = 0; l < 2; ++l) {
      const std::vector<float> gw = Values(64 * 16, 91 + l);
      const std::vector<float> pw = Values(16 * 64, 93 + l);
      std::vector<double> act(16);
      for (std::size_t j = 0; j < 16; ++j) {
        double acc = 0.0;
        for (std::size_t c = 0; c < 64; ++c) acc += Half(gw[j * 64 + c]) * x[c];
        act[j] = GeluTanhRef(acc) * ple_in[(r * 2 + l) * 16 + j];
      }
      std::vector<double> branch(64);
      double ss = 0.0;
      for (std::size_t j = 0; j < 64; ++j) {
        double acc = 0.0;
        for (std::size_t c = 0; c < 16; ++c) acc += Half(pw[j * 16 + c]) * act[c];
        branch[j] = acc;
        ss += acc * acc;
      }
      const double rms = 1.0 / std::sqrt(ss / 64.0 + 1e-6);
      double peak_delta = 0.0;
      for (std::size_t i = 0; i < 64; ++i) {
        const double want = (x[i] + branch[i] * rms) * scales[l];
        peak_delta = std::max(peak_delta, std::fabs(branch[i] * rms));
        const double got = trace[(l * 2 + r) * 64 + i];
        Require(std::fabs(got - want) < 1e-4,
                "block output mismatch at layer " + std::to_string(l));
        x[i] = want;
      }
      Require(peak_delta > 0.01, "PLE branch must be non-trivial");
    }
  }
}

void CheckSharedKv() {
  Tensors t = Globals(3);
  AddBlock(&t, 0, true, 1.0F);
  AddBlock(&t, 1, true, 1.0F);
  AddBlock(&t, 2, false, 1.0F);  // shared tail: no K/V tensors
  GgufImage image(MiniMetadata(3, 1), t);
  Require(image.reader() != nullptr, "shared miniature rejected: " + image.error());
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "shared weights rejected: " + error);
  g4::Reference ref(*w, g4::Reference::Storage::kFloat32);
  ref.SetTrace(true);
  const std::vector<g4::TokenId> prefill = {1, 2};
  const std::vector<g4::TokenId> decode = {4};
  ref.Forward(prefill, nullptr, nullptr);  // prefill
  ref.Forward(decode, nullptr, nullptr);   // decode step, shared source reuse
  const std::vector<float>& trace = ref.LayerTrace();
  Require(trace.size() == 3 * 1 * 64, "shared trace shape");
  for (float v : trace) Require(std::isfinite(v), "shared trace finite");
}

}  // namespace

int main() {
  return Run([] {
    CheckOp();
    CheckEndToEnd();
    CheckSharedKv();
  });
}
