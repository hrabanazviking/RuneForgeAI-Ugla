// F16-023 gate (GPU): the device PLE embedding gather
// (hip/ple_gather.hpp) against the CPU gather (ple_gather.hpp) on
// synthetic tables at the real E4B row width (ple_total = 10752).
// Dequantization mirrors DequantizeRow element for element, so the
// device rows must be BIT-IDENTICAL to the CPU rows for every admitted
// format: F16 (F16 rung), Q8_0 (Q8_0 rung) and Q6_K (Q4_K_M rung,
// F16-029) -- the placement must not change results. Also pins the
// loud rejection of an unadmitted table format and of empty shapes.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define HIP_CHECK(call)                                                     \
  do {                                                                      \
    const hipError_t err_ = (call);                                         \
    if (err_ != hipSuccess) {                                               \
      throw std::runtime_error(std::string("HIP error: ") +                 \
                               hipGetErrorString(err_));                    \
    }                                                                       \
  } while (0)

#include "hip/ple_gather.hpp"
#include "ple_gather.hpp"
#include "tests/check.hpp"
#include "weights.hpp"

using gemma4_test::Require;
using gemma4_test::Run;
namespace g4 = gufo::models::gemma4;
namespace rocm = gufo::models::gemma4::rocm;

namespace {

constexpr std::uint32_t kTotal = 42 * 256;  // E4B ple_total
constexpr std::uint32_t kVocab = 1024;      // synthetic table rows

std::uint32_t Next(std::uint32_t& state) {
  state = state * 1664525U + 1013904223U;
  return state >> 8;
}

std::vector<_Float16> F16Table() {
  std::vector<_Float16> t(std::size_t{kVocab} * kTotal);
  std::uint32_t state = 11;
  for (std::size_t i = 0; i < t.size(); ++i) {
    const float v = static_cast<float>(Next(state) & 0xFFFF) / 65536.0F - 0.5F;
    t[i] = static_cast<_Float16>(v);
  }
  return t;
}

// Raw encoded table bytes for a quantized format: deterministic
// pseudo-random block payloads with each block's fp16 scale pinned to
// 1.0 (bytes 0x00, 0x3C) so every dequantized value is finite.
std::vector<std::uint8_t> QuantTable(gufo::core::GgmlType type) {
  const std::size_t block_values = type == gufo::core::GgmlType::kQ8_0 ? 32 : 256;
  const std::size_t block_bytes = type == gufo::core::GgmlType::kQ8_0 ? 34 : 210;
  const std::size_t d_offset = type == gufo::core::GgmlType::kQ8_0 ? 0 : 208;
  const std::size_t blocks_per_row = kTotal / block_values;
  std::vector<std::uint8_t> t(std::size_t{kVocab} * blocks_per_row * block_bytes);
  std::uint32_t state = 29;
  for (std::size_t i = 0; i < t.size(); ++i) {
    t[i] = static_cast<std::uint8_t>(Next(state) & 0xFF);
  }
  for (std::size_t b = 0; b < std::size_t{kVocab} * blocks_per_row; ++b) {
    t[b * block_bytes + d_offset] = 0x00;
    t[b * block_bytes + d_offset + 1] = 0x3C;
  }
  return t;
}

void CheckRows(gufo::core::GgmlType type, const void* table,
               std::size_t table_bytes,
               const std::vector<std::int32_t>& tokens) {
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  // CPU gather through a TensorRef over the same bytes.
  g4::TensorRef ref;
  ref.data = table;
  ref.type = type;
  ref.cols = kTotal;
  ref.rows = kVocab;
  std::vector<float> want(std::size_t{rows} * kTotal);
  for (std::uint32_t r = 0; r < rows; ++r) {
    Require(g4::GatherPerLayerTokenEmbeddings(
                ref, static_cast<std::uint32_t>(tokens[r]),
                std::span<float>(want.data() + std::size_t{r} * kTotal, kTotal)),
            "CPU gather rejected a valid token");
  }
  void* dtable = nullptr;
  HIP_CHECK(hipMalloc(&dtable, table_bytes));
  HIP_CHECK(hipMemcpy(dtable, table, table_bytes, hipMemcpyHostToDevice));
  std::int32_t* dtokens = nullptr;
  HIP_CHECK(hipMalloc(&dtokens, tokens.size() * sizeof(std::int32_t)));
  HIP_CHECK(hipMemcpy(dtokens, tokens.data(),
                      tokens.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice));
  float* dout = nullptr;
  HIP_CHECK(hipMalloc(&dout, std::size_t{rows} * kTotal * sizeof(float)));
  Require(rocm::PleGatherPerLayerEmbeddings(dtable, type, dtokens, rows,
                                            kTotal, dout, nullptr),
          "device gather rejected an admitted table format");
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> got(std::size_t{rows} * kTotal);
  HIP_CHECK(hipMemcpy(got.data(), dout, got.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  Require(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0,
          "device gather rows are not bit-identical to the CPU gather");
  std::cout << "rows=" << rows << " bit-identical\n";
  Require(!rocm::PleGatherPerLayerEmbeddings(
              dtable, gufo::core::GgmlType::kQ4_K, dtokens, rows, kTotal, dout,
              nullptr),
          "an unadmitted table format must be rejected, not gathered");
  Require(!rocm::PleGatherPerLayerEmbeddings(dtable, type, dtokens, 0, kTotal,
                                             dout, nullptr),
          "zero rows must be rejected");
  HIP_CHECK(hipFree(dtable));
  HIP_CHECK(hipFree(dtokens));
  HIP_CHECK(hipFree(dout));
}

}  // namespace

int main() {
  return Run([] {
    const std::vector<_Float16> f16 = F16Table();
    CheckRows(gufo::core::GgmlType::kF16, f16.data(),
              f16.size() * sizeof(_Float16), {0, 517, 1023});
    CheckRows(gufo::core::GgmlType::kF16, f16.data(),
              f16.size() * sizeof(_Float16), {791});
    const std::vector<std::uint8_t> q8 = QuantTable(gufo::core::GgmlType::kQ8_0);
    CheckRows(gufo::core::GgmlType::kQ8_0, q8.data(), q8.size(), {0, 517, 1023});
    CheckRows(gufo::core::GgmlType::kQ8_0, q8.data(), q8.size(), {791});
    const std::vector<std::uint8_t> q6 = QuantTable(gufo::core::GgmlType::kQ6_K);
    CheckRows(gufo::core::GgmlType::kQ6_K, q6.data(), q6.size(), {0, 517, 1023});
    CheckRows(gufo::core::GgmlType::kQ6_K, q6.data(), q6.size(), {791});
  });
}
