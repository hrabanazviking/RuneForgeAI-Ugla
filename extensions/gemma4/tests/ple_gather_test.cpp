// F16-020 gate: the PLE embedding gather (ple_gather.hpp, PLE_SPEC.md
// section 3.2) produces, from one token id, the token's raw per-layer
// embedding row split into num_layers slices of ple_dim -- exactly the
// stored table row, with no scaling at gather time (the sqrt(P) factor
// belongs to the section-4 per-layer input construction, F16-021).
// Proven at three levels:
//  1. Op level on synthetic 42-layer x 256 tables in every format the
//     binder admits for per_layer_token_embd (F16, Q8_0, Q6_K --
//     PLE_CENSUS.md section 3): token 0, the last vocab token, a mid
//     token and LCG-random tokens, all 42 layer slices compared
//     element-for-element. F16 and Q8_0 expectations are computed by
//     hand in this file from the stored bytes; Q6_K expectations use
//     the host's canonical DequantizeRow at an independently computed
//     byte offset (the stated dequant arithmetic for quantised tables).
//  2. Rejection: out-of-vocab token and wrong-width output fail.
//  3. End to end through Reference::Forward on a synthetic GGUF
//     miniature with PLE: the gathered rows of the call's tokens are
//     exposed unscaled and match the bound table's rows exactly.
#include "ple_gather.hpp"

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

constexpr std::uint32_t kLayers = 42;
constexpr std::uint32_t kPleDim = 256;
constexpr std::size_t kPleTotal = kLayers * kPleDim;  // 10752
constexpr std::uint32_t kVocab = 1024;

bool BitEqual(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::uint32_t Lcg(std::uint32_t& state) {
  state = state * 1664525U + 1013904223U;
  return state;
}

g4::TensorRef Ref(GgmlType type, const void* data, std::uint64_t cols,
                  std::uint64_t rows) {
  g4::TensorRef r;
  r.type = type;
  r.data = data;
  r.cols = cols;
  r.rows = rows;
  return r;
}

/// Independent reference gather: integer byte offset computed here,
/// dequantized with the host's canonical row dequant.
std::vector<float> RefGather(GgmlType type, const std::uint8_t* data,
                             std::uint32_t token) {
  std::vector<float> out(kPleTotal);
  const std::size_t row_bytes = Ref(type, data, kPleTotal, kVocab).RowBytes();
  Require(row_bytes != 0, "reference row bytes");
  Require(gufo::quant::DequantizeRow(
              type, data + static_cast<std::size_t>(token) * row_bytes,
              out.data(), kPleTotal),
          "reference dequant");
  return out;
}

void CheckTokens(GgmlType type, const std::vector<std::uint8_t>& bytes,
                 const std::vector<std::uint32_t>& tokens) {
  const g4::TensorRef table = Ref(type, bytes.data(), kPleTotal, kVocab);
  Require(table.RowBytes() != 0, "row bytes nonzero");
  for (std::uint32_t token : tokens) {
    std::vector<float> got(kPleTotal);
    Require(g4::GatherPerLayerTokenEmbeddings(table, token, got),
            "gather must succeed for an in-vocab token");
    const std::vector<float> want = RefGather(type, bytes.data(), token);
    Require(BitEqual(got, want), "gathered row must match the reference "
                                 "gather exactly, all layers");
    // Every layer slice individually, through the slice accessor.
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
      const auto slice = g4::PerLayerTokenSlice(got, layer, kPleDim);
      Require(slice.size() == kPleDim &&
                  std::memcmp(slice.data(),
                              want.data() + layer * kPleDim,
                              kPleDim * sizeof(float)) == 0,
              "layer slice must be the row segment for that layer");
    }
  }
}

std::vector<std::uint32_t> TestTokens() {
  std::vector<std::uint32_t> tokens = {0, kVocab - 1, kVocab / 2, 1};
  std::uint32_t state = 0xF16020U;
  for (int i = 0; i < 8; ++i) {
    tokens.push_back(Lcg(state) % kVocab);
  }
  return tokens;
}

void CheckF16() {
  std::vector<std::uint8_t> bytes(kVocab * kPleTotal * 2);
  std::uint32_t state = 12345;
  for (std::size_t i = 0; i < kVocab * kPleTotal; ++i) {
    const float v = static_cast<float>(Lcg(state) >> 8) / 16777216.0F - 0.5F;
    const auto half = static_cast<_Float16>(v);
    std::memcpy(bytes.data() + i * 2, &half, 2);
  }
  CheckTokens(GgmlType::kF16, bytes, TestTokens());
  // Hand-computed expectation for one element of the last token's last
  // layer slice, straight from the stored bits.
  const g4::TensorRef table = Ref(GgmlType::kF16, bytes.data(), kPleTotal, kVocab);
  std::vector<float> got(kPleTotal);
  Require(g4::GatherPerLayerTokenEmbeddings(table, kVocab - 1, got), "gather");
  const std::size_t idx =
      (static_cast<std::size_t>(kVocab - 1) * kPleTotal) + (kLayers - 1) * kPleDim + 255;
  std::uint16_t bits;
  std::memcpy(&bits, bytes.data() + idx * 2, 2);
  Require(got[kPleTotal - 1] == gufo::quant::Fp16ToFloat(bits),
          "F16 gathered value must be the exact stored value");
}

void CheckQ8_0() {
  constexpr std::size_t kBlocksPerRow = kPleTotal / 32;
  std::vector<std::uint8_t> bytes(kVocab * kBlocksPerRow * 34);
  std::uint32_t state = 777;
  for (std::size_t b = 0; b < kVocab * kBlocksPerRow; ++b) {
    std::uint8_t* blk = bytes.data() + b * 34;
    const auto d = static_cast<_Float16>(0.25F + 0.25F * (b % 4));
    std::memcpy(blk, &d, 2);
    for (int i = 0; i < 32; ++i) {
      blk[2 + i] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>((Lcg(state) >> 16) % 255) - 127);
    }
  }
  CheckTokens(GgmlType::kQ8_0, bytes, TestTokens());
  // Hand-computed dequant: value = fp16(d) * int8(q), element 33 of token 0.
  const g4::TensorRef table = Ref(GgmlType::kQ8_0, bytes.data(), kPleTotal, kVocab);
  std::vector<float> got(kPleTotal);
  Require(g4::GatherPerLayerTokenEmbeddings(table, 0, got), "gather");
  std::uint16_t dbits;
  std::memcpy(&dbits, bytes.data() + 34, 2);
  const auto q = static_cast<std::int8_t>(bytes[34 + 2 + 1]);
  Require(got[33] == gufo::quant::Fp16ToFloat(dbits) * static_cast<float>(q),
          "Q8_0 gathered value must equal d * q exactly");
}


/// F16-032: E2B-class gather -- 35 layers x 256 (ple_total 8960, the
/// real E2B stack, not 42 x 256 = 10752) from a Q8_0 table (the real
/// E2B artifact's table format), exact vs the canonical dequant
/// reference, every one of the 35 layer slices checked individually.
void CheckE2bQ8_0() {
  constexpr std::uint32_t kE2bLayers = 35;
  constexpr std::size_t kE2bTotal = kE2bLayers * kPleDim;  // 8960
  constexpr std::uint32_t kE2bVocab = 64;
  constexpr std::size_t kBlocksPerRow = kE2bTotal / 32;
  std::vector<std::uint8_t> bytes(kE2bVocab * kBlocksPerRow * 34);
  std::uint32_t state = 32032;
  for (std::size_t b = 0; b < kE2bVocab * kBlocksPerRow; ++b) {
    std::uint8_t* blk = bytes.data() + b * 34;
    const auto d = static_cast<_Float16>(0.25F + 0.25F * (b % 4));
    std::memcpy(blk, &d, 2);
    for (int i = 0; i < 32; ++i) {
      blk[2 + i] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>((Lcg(state) >> 16) % 255) - 127);
    }
  }
  const g4::TensorRef table =
      Ref(GgmlType::kQ8_0, bytes.data(), kE2bTotal, kE2bVocab);
  Require(table.RowBytes() != 0, "E2B row bytes nonzero");
  for (std::uint32_t token : {0U, kE2bVocab - 1, 17U}) {
    std::vector<float> got(kE2bTotal);
    Require(g4::GatherPerLayerTokenEmbeddings(table, token, got),
            "E2B gather must succeed");
    std::vector<float> want(kE2bTotal);
    Require(gufo::quant::DequantizeRow(
                GgmlType::kQ8_0,
                bytes.data() + static_cast<std::size_t>(token) *
                                   table.RowBytes(),
                want.data(), kE2bTotal),
            "E2B reference dequant");
    Require(BitEqual(got, want), "E2B gathered row must match exactly");
    for (std::uint32_t layer = 0; layer < kE2bLayers; ++layer) {
      const auto slice = g4::PerLayerTokenSlice(got, layer, kPleDim);
      Require(slice.size() == kPleDim &&
                  std::memcmp(slice.data(), want.data() + layer * kPleDim,
                              kPleDim * sizeof(float)) == 0,
              "E2B layer slice must be the row segment for that layer");
    }
  }
}

void CheckQ6_K() {
  constexpr std::size_t kBlocksPerRow = kPleTotal / 256;
  std::vector<std::uint8_t> bytes(kVocab * kBlocksPerRow * 210, 0);
  std::uint32_t state = 31337;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::uint8_t>(Lcg(state) >> 24);
  }
  // Keep every block's super-scale small and positive so dequantized
  // values stay finite: overwrite d (last 2 bytes of each 210-byte
  // block_q6_K) with fp16 0.5.
  const auto d = static_cast<_Float16>(0.5F);
  for (std::size_t b = 0; b < kVocab * kBlocksPerRow; ++b) {
    std::memcpy(bytes.data() + b * 210 + 208, &d, 2);
  }
  CheckTokens(GgmlType::kQ6_K, bytes, TestTokens());
}

void CheckRejections() {
  std::vector<std::uint8_t> bytes(kPleTotal * 2, 0);
  const g4::TensorRef table = Ref(GgmlType::kF16, bytes.data(), kPleTotal, 1);
  std::vector<float> out(kPleTotal);
  Require(!g4::GatherPerLayerTokenEmbeddings(table, 1, out),
          "out-of-vocab token must fail");
  std::vector<float> narrow(kPleTotal - 1);
  Require(!g4::GatherPerLayerTokenEmbeddings(table, 0, narrow),
          "wrong-width output must fail");
  const g4::TensorRef unbound;
  Require(!g4::GatherPerLayerTokenEmbeddings(unbound, 0, out),
          "unbound table must fail");
}

// ---- End-to-end miniature (hidden 64, 2 layers, ple_dim 16, vocab 8) ----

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
      {p + "embedding_length_per_layer_input", std::uint32_t{16}},
  };
}

Tensors MiniTensors() {
  Tensors t;
  t["token_embd.weight"] = F16Spec(64, 8, 11);
  t["output_norm.weight"] = F32Vec(64, 1.0F);
  t["rope_freqs.weight"] = F32Vec(64, 1.0F);
  t["per_layer_token_embd.weight"] = F16Spec(32, 8, 99);
  t["per_layer_model_proj.weight"] = F16Spec(64, 32, 97);
  t["per_layer_proj_norm.weight"] = F32Vec(16, 1.0F);
  const std::string blocks[2] = {"blk.0.", "blk.1."};
  const std::uint32_t seeds[2] = {0, 1};
  for (int b = 0; b < 2; ++b) {
    const std::string p = blocks[b];
    const std::uint32_t s = seeds[b];
    t[p + "attn_norm.weight"] = F32Vec(64, 1.0F);
    t[p + "attn_q.weight"] = F16Spec(64, b == 0 ? 256 : 512, 21 + s);
    t[p + "attn_k.weight"] = F16Spec(64, 128, 31 + s);
    if (b == 0) t[p + "attn_v.weight"] = F16Spec(64, 128, 41);
    t[p + "attn_q_norm.weight"] = F32Vec(b == 0 ? 64 : 128, 1.0F);
    t[p + "attn_k_norm.weight"] = F32Vec(b == 0 ? 64 : 128, 1.0F);
    t[p + "attn_output.weight"] = F16Spec(b == 0 ? 256 : 512, 64, 51 + s);
    t[p + "post_attention_norm.weight"] = F32Vec(64, 1.0F);
    t[p + "ffn_norm.weight"] = F32Vec(64, 1.0F);
    t[p + "ffn_gate.weight"] = F16Spec(64, 128, 61 + s);
    t[p + "ffn_up.weight"] = F16Spec(64, 128, 71 + s);
    t[p + "ffn_down.weight"] = F16Spec(128, 64, 81 + s);
    t[p + "post_ffw_norm.weight"] = F32Vec(64, 1.0F);
    t[p + "layer_output_scale.weight"] = F32Vec(1, 1.0F);
    t[p + "inp_gate.weight"] = F16Spec(64, 16, 91 + s);
    t[p + "proj.weight"] = F16Spec(16, 64, 93 + s);
    t[p + "post_norm.weight"] = F32Vec(64, 1.0F);
  }
  return t;
}

void CheckForwardGather() {
  GgufImage image(MiniMetadata(), MiniTensors());
  Require(image.reader() != nullptr, "miniature GGUF rejected: " + image.error());
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "miniature weights rejected: " + error);
  g4::Reference reference(*w, g4::Reference::Storage::kFloat32);
  const std::vector<g4::TokenId> tokens = {0, 7, 3};  // first, last, mid
  reference.Forward(tokens, nullptr, nullptr);
  const std::vector<float>& gathered = reference.PerLayerTokenEmbeddings();
  Require(gathered.size() == tokens.size() * 32, "gathered shape");
  const std::vector<float> raw = Values(32 * 8, 99);
  for (std::size_t r = 0; r < tokens.size(); ++r) {
    for (std::size_t i = 0; i < 32; ++i) {
      const float want =
          static_cast<float>(static_cast<_Float16>(raw[tokens[r] * 32 + i]));
      Require(gathered[r * 32 + i] == want,
              "Forward gather must be the exact unscaled table row");
    }
  }
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    CheckF16();
    CheckQ8_0();
    CheckE2bQ8_0();
    CheckQ6_K();
    CheckRejections();
    CheckForwardGather();
  });
}
