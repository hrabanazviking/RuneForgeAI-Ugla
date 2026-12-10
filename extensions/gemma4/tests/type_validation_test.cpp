// F16-149-D1 regression: a tensor redeclared in another role-admitted
// format must fail at load, by name — the F16 rung's token_embd.weight
// redeclared Q8_0 previously bound and served deterministic garbage.
// The miniature is the config_test two-layer layout; matrix formats and
// the general.file_type rung vary per case. Legitimate ladder variance
// (F16 rung, Q8_0 rung) must still bind.
#include <cstring>
#include <string>
#include <vector>

#include "tests/check.hpp"
#include "tests/gguf_builder.hpp"
#include "weights.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::BoolArray;
using gemma4_test::GgufImage;
using gemma4_test::I32Array;
using gemma4_test::Metadata;
using gemma4_test::Require;
using gemma4_test::TensorSpec;
using gemma4_test::Tensors;
using gufo::core::GgmlType;

namespace {

Metadata TargetMetadata(std::uint32_t file_type) {
  const std::string p = "gemma4.";
  return {
      {"general.architecture", std::string("gemma4")},
      {"general.file_type", file_type},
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

std::vector<std::uint8_t> Zeros(std::size_t n) {
  return std::vector<std::uint8_t>(n, 0);
}

/// Encoded bytes of a [cols, rows] matrix in `type`, zero-filled.
TensorSpec Matrix(GgmlType type, std::uint64_t cols, std::uint64_t rows) {
  std::size_t bytes = 0;
  switch (type) {
    case GgmlType::kF16:
    case GgmlType::kBF16:
      bytes = cols * rows * 2;
      break;
    case GgmlType::kQ8_0:
      bytes = cols / 32 * 34 * rows;
      break;
    default:
      break;
  }
  return {{cols, rows}, type, Zeros(bytes)};
}

TensorSpec F32Vec(std::uint64_t n) {
  std::vector<std::uint8_t> data(n * 4);
  const float one = 1.0F;
  for (std::uint64_t i = 0; i < n; ++i) {
    std::memcpy(data.data() + i * 4, &one, 4);
  }
  return {{n}, GgmlType::kF32, data};
}

/// All miniature tensors with every matrix in `matrix` format.
Tensors MiniTensors(GgmlType matrix) {
  Tensors t;
  const std::uint64_t hidden = 64, vocab = 96, ffn = 128;
  t["token_embd.weight"] = Matrix(matrix, hidden, vocab);
  t["output_norm.weight"] = F32Vec(hidden);
  t["rope_freqs.weight"] = F32Vec(64);
  const std::uint64_t qdim[2] = {256, 512};
  const std::uint64_t kvdim[2] = {128, 128};
  const std::uint64_t headdim[2] = {64, 128};
  for (std::uint32_t l = 0; l < 2; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    t[p + "attn_norm.weight"] = F32Vec(hidden);
    t[p + "attn_q.weight"] = Matrix(matrix, hidden, qdim[l]);
    t[p + "attn_k.weight"] = Matrix(matrix, hidden, kvdim[l]);
    if (l == 0) t[p + "attn_v.weight"] = Matrix(matrix, hidden, kvdim[l]);
    t[p + "attn_q_norm.weight"] = F32Vec(headdim[l]);
    t[p + "attn_k_norm.weight"] = F32Vec(headdim[l]);
    t[p + "attn_output.weight"] = Matrix(matrix, qdim[l], hidden);
    t[p + "post_attention_norm.weight"] = F32Vec(hidden);
    t[p + "ffn_norm.weight"] = F32Vec(hidden);
    t[p + "ffn_gate.weight"] = Matrix(matrix, hidden, ffn);
    t[p + "ffn_up.weight"] = Matrix(matrix, hidden, ffn);
    t[p + "ffn_down.weight"] = Matrix(matrix, ffn, hidden);
    t[p + "post_ffw_norm.weight"] = F32Vec(hidden);
  }
  return t;
}

std::string BindError(const Metadata& meta, const Tensors& tensors,
                      bool* bound) {
  GgufImage image(meta, tensors);
  Require(image.reader() != nullptr, "image rejected: " + image.error());
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  *bound = w.has_value();
  return error;
}

bool Contains(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    bool bound = false;
    // Legitimate rungs bind: F16 matrices under file_type 1, Q8_0
    // matrices under file_type 7.
    std::string error =
        BindError(TargetMetadata(1), MiniTensors(GgmlType::kF16), &bound);
    Require(bound, "F16 rung rejected: " + error);
    error = BindError(TargetMetadata(7), MiniTensors(GgmlType::kQ8_0), &bound);
    Require(bound, "Q8_0 rung rejected: " + error);

    // D1 replica: F16 rung, token_embd redeclared Q8_0 over F16 bytes.
    Tensors wrong = MiniTensors(GgmlType::kF16);
    wrong["token_embd.weight"].type = GgmlType::kQ8_0;
    error = BindError(TargetMetadata(1), wrong, &bound);
    Require(!bound, "D1 replica bound: token_embd F16->Q8_0 accepted");
    Require(Contains(error, "token_embd.weight") && Contains(error, "Q8_0"),
            "D1 error must name the tensor and its declared type: " + error);

    // Same-size redeclaration the layout cannot see: F16 -> BF16 is
    // caught by the file_type rung check, naming expected vs actual.
    wrong = MiniTensors(GgmlType::kF16);
    wrong["token_embd.weight"].type = GgmlType::kBF16;
    error = BindError(TargetMetadata(1), wrong, &bound);
    Require(!bound, "token_embd F16->BF16 accepted");
    Require(Contains(error, "token_embd.weight") &&
                Contains(error, "BF16") && Contains(error, "expected F16"),
            "rung error must name tensor, actual and expected: " + error);

    // A non-embedding tensor redeclared into another admitted format
    // breaks the packed layout and is rejected naming that tensor.
    wrong = MiniTensors(GgmlType::kF16);
    wrong["blk.0.ffn_down.weight"].type = GgmlType::kQ8_0;
    error = BindError(TargetMetadata(1), wrong, &bound);
    Require(!bound, "blk.0.ffn_down F16->Q8_0 accepted");
    Require(Contains(error, "blk.0.ffn_down.weight") &&
                Contains(error, "layout"),
            "layout error must name the tensor: " + error);

    // Rung mismatch with honestly-sized data: a complete Q8_0 tensor
    // set filed as an F16 rung is rejected by the rung check.
    error = BindError(TargetMetadata(1), MiniTensors(GgmlType::kQ8_0), &bound);
    Require(!bound, "Q8_0 tensors under an F16 file_type accepted");
    Require(Contains(error, "expected F16"),
            "rung mismatch must name the expected type: " + error);
  });
}
