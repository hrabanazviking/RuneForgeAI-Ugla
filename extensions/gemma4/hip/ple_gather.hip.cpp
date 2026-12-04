// Device PLE embedding gather (PLE_SPEC.md section 3.2): see
// hip/ple_gather.hpp. One workgroup per token row; each thread walks
// the row dequantizing to FP32. The dequantization mirrors the CPU
// gather's DequantizeRow (ggml-quants.c semantics) element for element
// and in the same multiplication order, so device rows are
// bit-identical to the CPU gather's rows for every admitted format:
// F16 converts exactly; Q8_0 is d * qs[i]; Q6_K is
// d * scales[scale_index] * quant with the Q6Value unpacking of
// ggml_dequant.cpp (F16-029 adds the two quantized formats).
#include "hip/ple_gather.hpp"

#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstring>

namespace gufo::models::gemma4::rocm {
namespace {

__device__ inline float LoadHalf(const std::uint8_t* p) {
  __half h;
  std::memcpy(&h, p, sizeof(h));
  return __half2float(h);
}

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

// block_q8_0: {fp16 d; int8 qs[32]}, 34 bytes per 32 values.
__global__ void PleGatherQ8_0Kernel(const std::uint8_t* __restrict__ table,
                                    const std::int32_t* __restrict__ tokens,
                                    std::uint32_t ple_total,
                                    std::uint32_t row_bytes, float* ple_raw) {
  const std::uint32_t row = blockIdx.x;
  const std::int32_t token = tokens[row];
  const std::uint8_t* src =
      table + static_cast<std::size_t>(token) * row_bytes;
  float* dst = ple_raw + static_cast<std::size_t>(row) * ple_total;
  for (std::uint32_t i = threadIdx.x; i < ple_total; i += blockDim.x) {
    const std::uint8_t* block = src + (i / 32) * 34;
    const float d = LoadHalf(block);
    dst[i] = d * static_cast<float>(
                     static_cast<std::int8_t>(block[2 + (i % 32)]));
  }
}

// block_q6_K: {uint8 ql[128]; uint8 qh[64]; int8 scales[16]; fp16 d},
// 210 bytes per 256 values; element unpacking mirrors Q6Value in
// ggml_dequant.cpp exactly.
__global__ void PleGatherQ6_KKernel(const std::uint8_t* __restrict__ table,
                                    const std::int32_t* __restrict__ tokens,
                                    std::uint32_t ple_total,
                                    std::uint32_t row_bytes, float* ple_raw) {
  const std::uint32_t row = blockIdx.x;
  const std::int32_t token = tokens[row];
  const std::uint8_t* src =
      table + static_cast<std::size_t>(token) * row_bytes;
  float* dst = ple_raw + static_cast<std::size_t>(row) * ple_total;
  for (std::uint32_t i = threadIdx.x; i < ple_total; i += blockDim.x) {
    const std::uint8_t* block = src + (i / 256) * 210;
    const std::uint32_t index = i % 256;
    const std::uint32_t half = index / 128;
    const std::uint32_t within_half = index % 128;
    const std::uint32_t segment = within_half / 32;
    const std::uint32_t lane = within_half % 32;
    const std::uint32_t ql_base = half * 64;
    const std::uint8_t qh = block[128 + half * 32 + lane];
    std::uint8_t low = 0;
    std::uint8_t high = 0;
    switch (segment) {
      case 0:
        low = block[ql_base + lane] & 0x0FU;
        high = qh & 0x03U;
        break;
      case 1:
        low = block[ql_base + 32 + lane] & 0x0FU;
        high = (qh >> 2U) & 0x03U;
        break;
      case 2:
        low = block[ql_base + lane] >> 4U;
        high = (qh >> 4U) & 0x03U;
        break;
      default:
        low = block[ql_base + 32 + lane] >> 4U;
        high = (qh >> 6U) & 0x03U;
        break;
    }
    const std::uint32_t scale_index = half * 8 + (lane / 16) + segment * 2;
    const auto quant = static_cast<std::int8_t>(
        static_cast<int>((high << 4U) | low) - 32);
    const float d = LoadHalf(block + 208);
    dst[i] = d *
             static_cast<float>(
                 static_cast<std::int8_t>(block[192 + scale_index])) *
             static_cast<float>(quant);
  }
}

}  // namespace

bool PleGatherPerLayerEmbeddings(const void* table, core::GgmlType type,
                                 const std::int32_t* tokens,
                                 std::uint32_t rows, std::uint32_t ple_total,
                                 float* ple_raw, hipStream_t stream) {
  if (table == nullptr || tokens == nullptr || ple_raw == nullptr ||
      rows == 0 || ple_total == 0) {
    return false;
  }
  switch (type) {
    case core::GgmlType::kF16:
      PleGatherF16Kernel<<<rows, 256, 0, stream>>>(
          static_cast<const __half*>(table), tokens, ple_total, ple_raw);
      return true;
    case core::GgmlType::kQ8_0: {
      if (ple_total % 32 != 0) {
        return false;
      }
      const std::uint32_t row_bytes = (ple_total / 32) * 34;
      PleGatherQ8_0Kernel<<<rows, 256, 0, stream>>>(
          static_cast<const std::uint8_t*>(table), tokens, ple_total,
          row_bytes, ple_raw);
      return true;
    }
    case core::GgmlType::kQ6_K: {
      if (ple_total % 256 != 0) {
        return false;
      }
      const std::uint32_t row_bytes = (ple_total / 256) * 210;
      PleGatherQ6_KKernel<<<rows, 256, 0, stream>>>(
          static_cast<const std::uint8_t*>(table), tokens, ple_total,
          row_bytes, ple_raw);
      return true;
    }
    default:
      return false;
  }
}

}  // namespace gufo::models::gemma4::rocm
