// F16-023 gate (GPU): the device PLE embedding gather
// (hip/ple_gather.hpp) against the CPU gather (ple_gather.hpp) on a
// synthetic F16 table at the real E4B row width (ple_total = 10752).
// F16 dequantization is exact, so the device rows must be BIT-IDENTICAL
// to the CPU rows -- the placement must not change results. Also pins
// the loud rejection of a non-F16 table (quantized rungs ride with
// F16-029) and of empty shapes.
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

std::vector<_Float16> Table() {
  std::vector<_Float16> t(std::size_t{kVocab} * kTotal);
  std::uint32_t state = 11;
  for (std::size_t i = 0; i < t.size(); ++i) {
    state = state * 1664525U + 1013904223U;
    const float v = static_cast<float>((state >> 8) & 0xFFFF) / 65536.0F - 0.5F;
    t[i] = static_cast<_Float16>(v);
  }
  return t;
}

void CheckRows(const std::vector<std::int32_t>& tokens) {
  const std::vector<_Float16> table = Table();
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  // CPU gather through a TensorRef over the same bytes.
  g4::TensorRef ref;
  ref.data = table.data();
  ref.type = gufo::core::GgmlType::kF16;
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
  HIP_CHECK(hipMalloc(&dtable, table.size() * sizeof(_Float16)));
  HIP_CHECK(hipMemcpy(dtable, table.data(), table.size() * sizeof(_Float16),
                      hipMemcpyHostToDevice));
  std::int32_t* dtokens = nullptr;
  HIP_CHECK(hipMalloc(&dtokens, tokens.size() * sizeof(std::int32_t)));
  HIP_CHECK(hipMemcpy(dtokens, tokens.data(),
                      tokens.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice));
  float* dout = nullptr;
  HIP_CHECK(hipMalloc(&dout, std::size_t{rows} * kTotal * sizeof(float)));
  Require(rocm::PleGatherPerLayerEmbeddings(dtable, gufo::core::GgmlType::kF16,
                                            dtokens, rows, kTotal, dout,
                                            nullptr),
          "device gather rejected the F16 table");
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> got(std::size_t{rows} * kTotal);
  HIP_CHECK(hipMemcpy(got.data(), dout, got.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  Require(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0,
          "device gather rows are not bit-identical to the CPU gather");
  std::cout << "rows=" << rows << " bit-identical\n";
  Require(!rocm::PleGatherPerLayerEmbeddings(
              dtable, gufo::core::GgmlType::kQ8_0, dtokens, rows, kTotal, dout,
              nullptr),
          "a non-F16 table must be rejected, not gathered");
  Require(!rocm::PleGatherPerLayerEmbeddings(dtable, gufo::core::GgmlType::kF16,
                                             dtokens, 0, kTotal, dout, nullptr),
          "zero rows must be rejected");
  HIP_CHECK(hipFree(dtable));
  HIP_CHECK(hipFree(dtokens));
  HIP_CHECK(hipFree(dout));
}

}  // namespace

int main() {
  return Run([] {
    CheckRows({0, 517, 1023});
    CheckRows({791});
  });
}
