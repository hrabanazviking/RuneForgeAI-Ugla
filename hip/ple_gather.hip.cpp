// Device PLE embedding gather (PLE_SPEC.md section 3.2): see
// hip/ple_gather.hpp. One workgroup per token row; each thread walks
// the row converting binary16 to FP32. F16 values convert exactly, so
// the device gather is bit-identical to the CPU gather's F16 path.
#include "hip/ple_gather.hpp"

#include <hip/hip_fp16.h>

#include <cstdint>

namespace gufo::models::gemma4::rocm {
namespace {

__global__ void PleGatherF16Kernel(const __half* __restrict__ table,
                                   const std::int32_t* __restrict__ tokens,
                                   std::uint32_t ple_total, float* ple_raw) {
  const std::uint32_t row = blockIdx.x;
  const std::int32_t token = tokens[row];
  const __half* src = table + static_cast<std::size_t>(token) * ple_total;
  float* dst = ple_raw + static_cast<std::size_t>(row) * ple_total;
  for (std::uint32_t i = threadIdx.x; i < ple_total; i += blockDim.x) {
    dst[i] = __half2float(src[i]);
  }
}

}  // namespace

bool PleGatherPerLayerEmbeddings(const void* table, core::GgmlType type,
                                 const std::int32_t* tokens,
                                 std::uint32_t rows, std::uint32_t ple_total,
                                 float* ple_raw, hipStream_t stream) {
  if (table == nullptr || tokens == nullptr || ple_raw == nullptr ||
      rows == 0 || ple_total == 0 || type != core::GgmlType::kF16) {
    return false;
  }
  PleGatherF16Kernel<<<rows, 256, 0, stream>>>(
      static_cast<const __half*>(table), tokens, ple_total, ple_raw);
  return true;
}

}  // namespace gufo::models::gemma4::rocm
