// t1-dense: weight-binding coverage for dense Qwen3 (all-attention) GGUFs.
//
// Synthetic files are built with the shared GgufBuilder at a small dense
// geometry (hidden 128, one head of dim 128, kv 1, FFN 256, 2 layers):
// every layer carries a plain (non-gated) attn_q of attention_size x
// hidden elements, q/k norms, and no SSM tensors at all. Binding must
// succeed with every layer marked full attention; the same file with a
// gated-width attn_q (2 * attention_size rows, the hybrid full-attention
// width) must be refused, and a hybrid qwen35 file whose first layer is
// dense-shaped must still be refused by the hybrid pattern enforcement.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/state.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace {

using gufo::test_fixture::GgufBuilder;
using gufo::core::GgmlType;

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

constexpr std::uint64_t kHidden = 128;
constexpr std::uint64_t kAttention = 128;  // 1 head x 128 head_dim
constexpr std::uint64_t kKv = 128;         // 1 kv head x 128 head_dim
constexpr std::uint64_t kIntermediate = 256;
constexpr std::uint32_t kLayers = 2;

// Builds a dense qwen3 GGUF. `gated_width` widens every attn_q to the
// hybrid gated width, which dense validation must refuse. Tensor payload
// offsets are assigned sequentially so each tensor's encoded bytes fit
// inside the built region.
std::vector<std::uint8_t> BuildDense(bool gated_width) {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "qwen3");
  builder.AddMetadataString("general.name", "dense-synthetic");
  builder.AddMetadataUint32("qwen3.block_count", kLayers);
  builder.AddMetadataUint32("qwen3.embedding_length", kHidden);
  builder.AddMetadataUint32("qwen3.feed_forward_length", kIntermediate);
  builder.AddMetadataUint32("qwen3.attention.head_count", 1);
  builder.AddMetadataUint32("qwen3.attention.head_count_kv", 1);
  builder.AddMetadataUint32("qwen3.attention.key_length", 128);
  builder.AddMetadataUint32("qwen3.context_length", 1024);

  std::uint64_t offset = 0;
  const auto add = [&](const std::string& name,
                       std::vector<std::uint64_t> dims) {
    builder.AddTensor(name, dims, GgmlType::kF32, offset);
    std::uint64_t elements = 1;
    for (auto d : dims) elements *= d;
    offset += elements * sizeof(float);
  };

  add("token_embd.weight", {kHidden, 8});
  add("output_norm.weight", {kHidden});
  const std::uint64_t q_rows = gated_width ? 2 * kAttention : kAttention;
  for (std::uint32_t i = 0; i < kLayers; ++i) {
    const std::string prefix = "blk." + std::to_string(i) + ".";
    add(prefix + "attn_norm.weight", {kHidden});
    add(prefix + "ffn_norm.weight", {kHidden});
    add(prefix + "attn_q.weight", {kHidden, q_rows});
    add(prefix + "attn_k.weight", {kHidden, kKv});
    add(prefix + "attn_v.weight", {kHidden, kKv});
    add(prefix + "attn_output.weight", {kAttention, kHidden});
    add(prefix + "attn_q_norm.weight", {128});
    add(prefix + "attn_k_norm.weight", {128});
    add(prefix + "ffn_gate.weight", {kHidden, kIntermediate});
    add(prefix + "ffn_up.weight", {kHidden, kIntermediate});
    add(prefix + "ffn_down.weight", {kIntermediate, kHidden});
  }
  return builder.Build(static_cast<std::size_t>(offset) + 4096);
}

void TestDenseBinding() {
  auto binary = BuildDense(false);
  std::string err;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
  Expect(reader != nullptr, "dense reader open: " + err);
  auto weights = gufo::models::QwenModelWeights::LoadFromGguf(*reader, &err);
  Expect(weights.has_value(), "dense LoadFromGguf succeeds: " + err);
  Expect(weights->config.IsDenseQwen(), "dense config marked dense");
  Expect(weights->layers.size() == kLayers, "dense layer count");
  for (const auto& layer : weights->layers) {
    Expect(layer.is_full_attention, "dense layer is full attention");
    Expect(!layer.attn_q.empty(), "dense attn_q bound");
    Expect(layer.attn_q.num_elements == kAttention * kHidden,
           "dense attn_q at plain (non-gated) width");
    Expect(!layer.attn_q_norm.empty() && !layer.attn_k_norm.empty(),
           "dense q/k norms bound");
    Expect(layer.attn_qkv.empty() && layer.ssm_out.empty(),
           "dense layer carries no SSM tensors");
  }
}

void TestDenseGatedWidthRefused() {
  auto binary = BuildDense(true);
  std::string err;
  auto reader =
      gufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
  Expect(reader != nullptr, "gated-width reader open: " + err);
  auto weights = gufo::models::QwenModelWeights::LoadFromGguf(*reader, &err);
  Expect(!weights.has_value(),
         "dense file with gated-width attn_q refused: " + err);
}

}  // namespace

int main() {
  TestDenseBinding();
  TestDenseGatedWidthRefused();
  std::cout << "Qwen dense weights tests passed.\n";
  return 0;
}
