// t1-iq (Aesir -> Gufo transplant T1a): parity tests for the IQ2_XS,
// IQ2_S and IQ3_XXS DecodeQuantSub16 decoders in
// src/families/qwen/hip_common/quant_ops.hpp.
//
// Oracle: the fork's CPU dequant (quant::DequantizeRow, ggml_dequant.cpp),
// itself proven bit-exact against ggml by transplant T2. Blocks under test
// are REAL blocks sampled from pinned GGUF artifacts (tensor name and flat
// block index printed for every source), plus a PRNG-filled supplement
// that widens field coverage. Two levels are graded:
//
//   * element parity: QuantBlockElement (DecodeQuantSub16) vs
//     DequantizeRow, element for element;
//   * decode GEMV parity: LaunchQ8KBlockGEMV (QuantWarpBlockDot sub16
//     route) vs a DequantizeRow-based fp64 dot, on rows assembled from
//     real blocks.
//
// The test also prints the GgufReader tensor census of every artifact it
// opens (Step 0 of T1a: the settled census lives in EXPERIMENTS.md).
//
// Inputs (environment, with the pinned on-machine defaults):
//   GUFO_T1A_FIXTURE_DIR  SmolLM2 fixture models (default
//                         /home/volmarr/src/gufo-fixtures-models)
//   GUFO_T1A_U1_DIR       U1 audit artifacts (default
//                         /home/volmarr/u1-audit-models)
// Missing inputs or no GPU: SKIP (exit 77).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"

namespace {

using gufo::core::GgmlType;

bool g_failed = false;

std::string EnvOr(const char* name, const char* fallback) {
  const char* value = std::getenv(name);
  return (value != nullptr && *value != '\0') ? value : fallback;
}

std::uint32_t NextRandom(std::uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

void PrintCensus(const std::string& label,
                 const gufo::core::GgufReader& reader) {
  std::map<std::string, std::size_t> counts;
  for (const auto& tensor : reader.GetTensors()) {
    counts[std::string(gufo::core::ToString(tensor.type))]++;
  }
  std::printf("[census] %s total %zu:", label.c_str(),
              reader.GetTensors().size());
  for (const auto& [name, count] : counts) {
    std::printf(" %s x%zu", name.c_str(), count);
  }
  std::printf("\n");
}

struct BlockSample {
  GgmlType type;
  std::size_t block_bytes = 0;
  std::vector<std::uint8_t> bytes;
  std::size_t tensors_used = 0;
  std::size_t blocks() const { return bytes.size() / block_bytes; }
};

// Stride-samples up to `target` blocks of `type` across up to `max_tensors`
// tensors of the file, so the sample spans layers instead of one tensor.
BlockSample CollectBlocks(gufo::core::GgufReader& reader, GgmlType type,
                          std::size_t target, std::size_t max_tensors,
                          const char* source_label) {
  BlockSample sample;
  sample.type = type;
  sample.block_bytes = gufo::quant::QuantizedRowBytes(
      type, gufo::quant::QuantizedBlockElements(type));
  std::vector<const gufo::core::GgufTensorInfo*> tensors;
  for (const auto& tensor : reader.GetTensors()) {
    if (tensor.type == type && tensor.sized && tensor.data != nullptr &&
        !tensor.dimensions.empty() && tensor.dimensions[0] % 256 == 0) {
      tensors.push_back(&tensor);
    }
  }
  if (tensors.empty()) {
    return sample;
  }
  const std::size_t use =
      std::min(max_tensors, tensors.size());
  const std::size_t per_tensor = (target + use - 1) / use;
  for (std::size_t ti = 0; ti < use; ++ti) {
    // Spread the chosen tensors across the whole file, not just the front.
    const auto* tensor = tensors[(ti * tensors.size()) / use];
    const std::size_t flat_blocks = tensor->size_bytes / sample.block_bytes;
    const std::size_t take = std::min(per_tensor, flat_blocks);
    const std::size_t stride = std::max<std::size_t>(1, flat_blocks / take);
    const auto* base = static_cast<const std::uint8_t*>(tensor->data);
    for (std::size_t b = 0; b < take; ++b) {
      const std::size_t flat = b * stride;
      const auto* at = base + flat * sample.block_bytes;
      sample.bytes.insert(sample.bytes.end(), at, at + sample.block_bytes);
    }
    ++sample.tensors_used;
    std::printf("[sample] %s %s tensor %s blocks %zu (flat stride %zu)\n",
                source_label, gufo::core::ToString(type).data(),
                std::string(tensor->name).c_str(), take, stride);
  }
  return sample;
}

__global__ void DequantBlocksKernel(GgmlType type,
                                    const std::uint8_t* __restrict__ blocks,
                                    std::size_t block_bytes,
                                    float* __restrict__ out,
                                    std::size_t total) {
  const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::size_t block = idx / 256;
  const std::size_t j = idx % 256;
  out[idx] = gufo::hip::QuantBlockElement(
      type, blocks + block * block_bytes, j);
}

void TestElementParity(const char* label, const BlockSample& sample) {
  const std::size_t n_blocks = sample.blocks();
  const std::size_t total = n_blocks * 256;
  std::vector<float> expected(total);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    const bool ok = gufo::quant::DequantizeRow(
        sample.type, sample.bytes.data() + b * sample.block_bytes,
        expected.data() + b * 256, 256);
    if (!ok) {
      std::printf("[FAIL] %s: DequantizeRow rejected the type\n", label);
      g_failed = true;
      return;
    }
  }
  std::uint8_t* d_blocks = nullptr;
  float* d_out = nullptr;
  HIP_CHECK(hipMalloc(&d_blocks, sample.bytes.size()));
  HIP_CHECK(hipMalloc(&d_out, total * sizeof(float)));
  HIP_CHECK(hipMemcpy(d_blocks, sample.bytes.data(), sample.bytes.size(),
                      hipMemcpyHostToDevice));
  DequantBlocksKernel<<<(total + 255) / 256, 256>>>(
      sample.type, d_blocks, sample.block_bytes, d_out, total);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> gpu(total);
  HIP_CHECK(hipMemcpy(gpu.data(), d_out, total * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d_blocks));
  HIP_CHECK(hipFree(d_out));

  double max_abs = 0.0;
  double max_rel = 0.0;
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < total; ++i) {
    const double diff =
        std::abs(static_cast<double>(gpu[i]) - expected[i]);
    if (diff != 0.0) {
      ++mismatches;
    }
    max_abs = std::max(max_abs, diff);
    max_rel = std::max(
        max_rel, diff / std::max(1e-6, std::abs(static_cast<double>(expected[i]))));
  }
  const bool ok = max_abs <= 1e-5;
  std::printf(
      "[%s] element parity %s: blocks %zu tensors %zu elements %zu "
      "max_abs %.3g max_rel %.3g nonzero_diffs %zu\n",
      ok ? " OK " : "FAIL", label, n_blocks, sample.tensors_used, total,
      max_abs, max_rel, mismatches);
  if (!ok) {
    g_failed = true;
  }
}

void TestDecodeGemv(const char* label, const BlockSample& sample) {
  constexpr std::size_t kM = 32;
  constexpr std::size_t kK = 1024;
  constexpr std::size_t kBlocksPerRow = kK / 256;
  std::vector<std::uint8_t> weights(kM * kBlocksPerRow * sample.block_bytes);
  for (std::size_t i = 0; i < kM * kBlocksPerRow; ++i) {
    const std::size_t src = (i * 7 + 3) % sample.blocks();
    std::memcpy(weights.data() + i * sample.block_bytes,
                sample.bytes.data() + src * sample.block_bytes,
                sample.block_bytes);
  }
  std::vector<float> x(kK);
  std::uint32_t state = 0xA5A5A5A5U;
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  void* d_w = nullptr;
  void* d_x = nullptr;
  void* d_y = nullptr;
  HIP_CHECK(hipMalloc(&d_w, weights.size()));
  HIP_CHECK(hipMalloc(&d_x, x.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_y, kM * sizeof(float)));
  HIP_CHECK(hipMemcpy(d_w, weights.data(), weights.size(),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  gufo::hip::LaunchQ8KBlockGEMV(d_w, sample.type,
                                static_cast<float*>(d_x),
                                static_cast<float*>(d_y), kM, kK, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> gpu(kM);
  HIP_CHECK(hipMemcpy(gpu.data(), d_y, kM * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d_w));
  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_y));

  const std::size_t row_bytes = kBlocksPerRow * sample.block_bytes;
  std::vector<float> row_values(kK);
  double worst = 0.0;
  for (std::size_t row = 0; row < kM; ++row) {
    gufo::quant::DequantizeRow(sample.type,
                               weights.data() + row * row_bytes,
                               row_values.data(), kK);
    double expected = 0.0;
    double magnitude = 0.0;
    for (std::size_t j = 0; j < kK; ++j) {
      const double term =
          static_cast<double>(row_values[j]) * static_cast<double>(x[j]);
      expected += term;
      magnitude += std::abs(term);
    }
    const double scale = std::max(1e-6, magnitude);
    worst = std::max(
        worst, std::abs(static_cast<double>(gpu[row]) - expected) / scale);
  }
  const bool ok = worst <= 1e-6;
  std::printf("[%s] decode GEMV %s: rows %zu K %zu worst_rel %.3g "
              "(tolerance 1e-06)\n",
              ok ? " OK " : "FAIL", label, kM, kK, worst);
  if (!ok) {
    g_failed = true;
  }
}

BlockSample MakePrngSample(GgmlType type, std::size_t n_blocks,
                           std::uint32_t seed) {
  BlockSample sample;
  sample.type = type;
  sample.block_bytes = gufo::quant::QuantizedRowBytes(
      type, gufo::quant::QuantizedBlockElements(type));
  sample.bytes.resize(n_blocks * sample.block_bytes);
  std::uint32_t state = seed;
  for (auto& byte : sample.bytes) {
    byte = static_cast<std::uint8_t>(NextRandom(state) & 0xFFU);
  }
  // Tame the fp16 super-block scale to [0.5, 1.0), as in the q4kxl tests,
  // so random bit patterns do not manufacture denormals or infinities.
  for (std::size_t off = 0; off < sample.bytes.size();
       off += sample.block_bytes) {
    const std::uint16_t bits =
        static_cast<std::uint16_t>(0x3800U | (NextRandom(state) & 0x03FFU));
    std::memcpy(sample.bytes.data() + off, &bits, sizeof(bits));
  }
  sample.tensors_used = 0;
  return sample;
}

}  // namespace

int main() {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  const std::string fixtures = EnvOr("GUFO_T1A_FIXTURE_DIR",
                                     "/home/volmarr/src/gufo-fixtures-models");
  const std::string u1 = EnvOr("GUFO_T1A_U1_DIR", "/home/volmarr/u1-audit-models");
  const std::string iq2m = fixtures + "/SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf";
  const std::string iq1s = fixtures + "/SmolLM2-1.7B-Instruct-heretic.i1-IQ1_S.gguf";
  const std::string f_xs = u1 + "/iq2_xs.gguf";
  const std::string f_s = u1 + "/iq2_s.gguf";
  const std::string f_3xxs = u1 + "/iq3_xxs.gguf";
  const std::string f_2xxs = u1 + "/iq2_xxs.gguf";

  auto open = [](const std::string& path) {
    std::string error;
    auto reader = gufo::core::GgufReader::OpenFile(path, &error);
    if (!reader) {
      std::printf("SKIP: cannot open %s: %s\n", path.c_str(), error.c_str());
    }
    return reader;
  };

  auto r_iq2m = open(iq2m);
  auto r_iq1s = open(iq1s);
  auto r_xs = open(f_xs);
  auto r_s = open(f_s);
  auto r_3xxs = open(f_3xxs);
  auto r_2xxs = open(f_2xxs);
  if (!r_iq2m || !r_iq1s || !r_xs || !r_s || !r_3xxs || !r_2xxs) {
    return 77;
  }
  PrintCensus("SmolLM2 i1-IQ2_M (fixtures)", *r_iq2m);
  PrintCensus("SmolLM2 i1-IQ1_S (fixtures)", *r_iq1s);
  PrintCensus("u1 iq2_xs.gguf", *r_xs);
  PrintCensus("u1 iq2_s.gguf", *r_s);
  PrintCensus("u1 iq3_xxs.gguf", *r_3xxs);
  PrintCensus("u1 iq2_xxs.gguf", *r_2xxs);

  // Genuine sources per the settled census: iq2_s.gguf contains no IQ2_S
  // at all (it is an IQ2_XS artifact); real IQ2_S lives in the IQ2_M file
  // and inside iq3_xxs.gguf.
  BlockSample xs = CollectBlocks(*r_xs, GgmlType::kIQ2_XS, 640, 8, "iq2_xs");
  BlockSample s_main = CollectBlocks(*r_iq2m, GgmlType::kIQ2_S, 512, 6, "IQ2_M");
  BlockSample s_extra = CollectBlocks(*r_3xxs, GgmlType::kIQ2_S, 256, 4, "iq3_xxs");
  BlockSample xxs = CollectBlocks(*r_3xxs, GgmlType::kIQ3_XXS, 640, 8, "iq3_xxs");
  BlockSample s_all;
  s_all.type = GgmlType::kIQ2_S;
  s_all.block_bytes = s_main.block_bytes;
  s_all.bytes = s_main.bytes;
  s_all.bytes.insert(s_all.bytes.end(), s_extra.bytes.begin(),
                     s_extra.bytes.end());
  s_all.tensors_used = s_main.tensors_used + s_extra.tensors_used;

  if (xs.blocks() < 256 || s_all.blocks() < 256 || xxs.blocks() < 256) {
    std::printf("SKIP: too few genuine blocks (xs %zu, s %zu, 3xxs %zu)\n",
                xs.blocks(), s_all.blocks(), xxs.blocks());
    return 77;
  }

  TestElementParity("IQ2_XS real", xs);
  TestElementParity("IQ2_S real", s_all);
  TestElementParity("IQ3_XXS real", xxs);
  TestDecodeGemv("IQ2_XS real", xs);
  TestDecodeGemv("IQ2_S real", s_all);
  TestDecodeGemv("IQ3_XXS real", xxs);

  // t1-dense: Q2_K parity for the new DecodeQuantSub16 case. Real blocks
  // come from the pinned Zen IQ2_XS artifact's ffn_down tensors; that
  // input is optional here (its absence skips only this section), the
  // PRNG supplement always runs.
  const std::string zen_dir =
      EnvOr("GUFO_T1_DENSE_ZEN_DIR", "/home/volmarr/src/gufo-fixtures-models/zen");
  if (auto r_zen = open(zen_dir + "/zen-4b.i1-IQ2_XS.gguf")) {
    PrintCensus("Zen-4B i1-IQ2_XS (dense fixtures)", *r_zen);
    BlockSample q2k =
        CollectBlocks(*r_zen, GgmlType::kQ2_K, 256, 4, "zen-iq2_xs");
    if (q2k.blocks() >= 64) {
      TestElementParity("Q2_K real", q2k);
      TestDecodeGemv("Q2_K real", q2k);
    } else {
      std::printf("[skip] Q2_K real: only %zu blocks in Zen artifact\n",
                  q2k.blocks());
    }
  }
  TestElementParity("Q2_K prng",
                    MakePrngSample(GgmlType::kQ2_K, 256, 0x5EED0004U));

  TestElementParity("IQ2_XS prng",
                    MakePrngSample(GgmlType::kIQ2_XS, 256, 0x5EED0001U));
  TestElementParity("IQ2_S prng",
                    MakePrngSample(GgmlType::kIQ2_S, 256, 0x5EED0002U));
  TestElementParity("IQ3_XXS prng",
                    MakePrngSample(GgmlType::kIQ3_XXS, 256, 0x5EED0003U));

  std::printf(g_failed ? "T1A IQ LOWBIT TESTS FAILED\n"
                       : "T1A IQ LOWBIT TESTS PASSED\n");
  return g_failed ? 1 : 0;
}
