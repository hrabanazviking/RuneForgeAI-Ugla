// Device PLE step 1 (PLE_SPEC.md section 4): see hip/ple_proj.hpp.
// The norm + combine stage is one workgroup per (token row, block slice):
// 256 threads over the P = 256 slice, an FP32 shared-memory reduction for
// mean(x^2), then the weighted norm, the scaled token-branch add and the
// 2**-0.5 input scale, in the HF order of ple_proj.hpp.
#include "hip/ple_proj.hpp"

#include <cmath>
#include <cstring>
#include <cstdint>

#include "hip/gemv.hpp"
#include "hip/half_gemm.hpp"

namespace gufo::models::gemma4::rocm {
namespace {

__global__ void PleNormCombineKernel(const float* __restrict__ proj,
                                     const float* __restrict__ norm_weight,
                                     const float* __restrict__ ple_raw,
                                     float proj_scale, float token_scale,
                                     float input_scale, float eps,
                                     std::uint32_t ple_dim,
                                     std::uint32_t total, float* ple_in) {
  const std::uint32_t slice = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  const float* src = proj + static_cast<std::size_t>(slice) * ple_dim;
  __shared__ float sums[256];
  // The H**-0.5 projection scale lands BEFORE the norm (HF order), so the
  // norm's eps sees the scaled values, exactly as ple_proj.hpp computes.
  const float v = src[i] * proj_scale;
  sums[i] = v * v;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (i < stride) {
      sums[i] += sums[i + stride];
    }
    __syncthreads();
  }
  const float rms =
      rsqrtf(sums[0] / static_cast<float>(ple_dim) + eps);
  const float normed = v * rms * norm_weight[i];
  const float raw =
      ple_raw[static_cast<std::size_t>(slice) * ple_dim + i];
  ple_in[static_cast<std::size_t>(slice) * ple_dim + i] =
      (normed + raw * token_scale) * input_scale;
  (void)total;
}

void LaunchPleNormCombine(const float* proj_scratch,
                          const float* norm_weight, const float* ple_raw,
                          float eps, const PleProjDims& dims,
                          std::uint32_t rows, float* ple_in,
                          hipStream_t stream) {
  const float proj_scale =
      1.0F / std::sqrt(static_cast<float>(dims.hidden));
  const float token_scale = std::sqrt(static_cast<float>(dims.ple_dim));
  const float input_scale = 0.70710678118654752440F;
  const std::uint32_t total = static_cast<std::uint32_t>(dims.Total());
  const std::uint32_t slices = rows * dims.layers;
  PleNormCombineKernel<<<slices, 256, 0, stream>>>(
      proj_scratch, norm_weight, ple_raw, proj_scale, token_scale,
      input_scale, eps, dims.ple_dim, total, ple_in);
}

}  // namespace

bool PleProjectPerLayerInputs(const PleProjDims& dims, const float* x0,
                              const void* model_proj,
                              const float* norm_weight, const float* ple_raw,
                              float eps, std::uint32_t rows,
                              float* proj_scratch, float* ple_in,
                              hipStream_t stream) {
  if (dims.hidden == 0 || dims.ple_dim != 256 || dims.layers == 0 ||
      rows == 0 || rows > kMaxHalfGemvRows) {
    return false;
  }
  const std::uint32_t total =
      static_cast<std::uint32_t>(dims.Total());
  if (!LaunchHalfGemv(model_proj, x0, proj_scratch, rows, total,
                      dims.hidden, stream)) {
    return false;
  }
  LaunchPleNormCombine(proj_scratch, norm_weight, ple_raw, eps, dims, rows,
                       ple_in, stream);
  return true;
}

bool PleProjectPerLayerInputsBatched(const PleProjDims& dims, const float* x0,
                                     const void* model_proj,
                                     const float* norm_weight,
                                     const float* ple_raw, float eps,
                                     std::uint32_t rows, float* proj_scratch,
                                     float* ple_in, void* half_scratch,
                                     hipStream_t stream) {
  if (rows <= kMaxHalfGemvRows) {
    return PleProjectPerLayerInputs(dims, x0, model_proj, norm_weight, ple_raw,
                                    eps, rows, proj_scratch, ple_in, stream);
  }
  if (dims.hidden == 0 || dims.ple_dim != 256 || dims.layers == 0 ||
      x0 == nullptr || model_proj == nullptr || norm_weight == nullptr ||
      ple_raw == nullptr || proj_scratch == nullptr || ple_in == nullptr ||
      half_scratch == nullptr) {
    return false;
  }
  const std::uint32_t total = static_cast<std::uint32_t>(dims.Total());
  NarrowActivations(x0, half_scratch,
                    static_cast<std::size_t>(rows) * dims.hidden, stream);
  if (!UnquantizedF16Gemm(model_proj, static_cast<const __half*>(half_scratch),
                          proj_scratch, rows, total, dims.hidden, stream,
                          /*wide_from=*/128)) {
    return false;
  }
  LaunchPleNormCombine(proj_scratch, norm_weight, ple_raw, eps, dims, rows,
                       ple_in, stream);
  return true;
}

}  // namespace gufo::models::gemma4::rocm

namespace gufo::models::gemma4::rocm {

// ---------------------------------------------------------------------------
// F16-096: fused-gather combine. Everything below mirrors
// hip/ple_gather.hip.cpp's per-element dequantization exactly (same
// operand order, same conversions), so the ple_raw value each thread
// computes in registers is bit-identical to the standalone gather's
// output; the [rows][ple_total] FP32 ple_raw round trip through
// device memory is the only thing removed.
namespace {

__device__ inline float FusedLoadHalf(const std::uint8_t* p) {
  __half h;
  std::memcpy(&h, p, sizeof(h));
  return __half2float(h);
}

// fmt: 0 = F16, 1 = Q8_0, 2 = Q6_K (host maps core::GgmlType).
__device__ inline float FusedGatherElement(const std::uint8_t* table,
                                           int fmt, std::int32_t token,
                                           std::uint32_t ple_total,
                                           std::uint32_t i) {
  if (fmt == 0) {
    const auto* src = reinterpret_cast<const __half*>(
        table + static_cast<std::size_t>(token) * ple_total * sizeof(__half));
    return __half2float(src[i]);
  }
  if (fmt == 1) {
    const std::uint32_t row_bytes = (ple_total / 32) * 34;
    const std::uint8_t* src =
        table + static_cast<std::size_t>(token) * row_bytes;
    const std::uint8_t* block = src + (i / 32) * 34;
    const float d = FusedLoadHalf(block);
    return d * static_cast<float>(
                   static_cast<std::int8_t>(block[2 + (i % 32)]));
  }
  const std::uint32_t row_bytes = (ple_total / 256) * 210;
  const std::uint8_t* src =
      table + static_cast<std::size_t>(token) * row_bytes;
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
  const float d = FusedLoadHalf(block + 208);
  return d *
         static_cast<float>(
             static_cast<std::int8_t>(block[192 + scale_index])) *
         static_cast<float>(quant);
}

__global__ void PleNormCombineFusedKernel(
    const float* __restrict__ proj, const float* __restrict__ norm_weight,
    const std::uint8_t* __restrict__ table, int fmt,
    const std::int32_t* __restrict__ tokens, float proj_scale,
    float token_scale, float input_scale, float eps,
    std::uint32_t ple_dim, std::uint32_t layers, std::uint32_t ple_total,
    float* ple_in) {
  const std::uint32_t slice = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t row = slice / layers;
  const std::uint32_t layer = slice % layers;
  const float* src = proj + static_cast<std::size_t>(slice) * ple_dim;
  __shared__ float sums[256];
  const float v = src[i] * proj_scale;
  sums[i] = v * v;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (i < stride) {
      sums[i] += sums[i + stride];
    }
    __syncthreads();
  }
  const float rms = rsqrtf(sums[0] / static_cast<float>(ple_dim) + eps);
  const float normed = v * rms * norm_weight[i];
  const float raw = FusedGatherElement(
      table, fmt, tokens[row], ple_total,
      layer * ple_dim + i);
  ple_in[static_cast<std::size_t>(slice) * ple_dim + i] =
      (normed + raw * token_scale) * input_scale;
}

}  // namespace

bool PleProjectPerLayerInputsFused(const PleProjDims& dims, const float* x0,
                                   const void* model_proj,
                                   const float* norm_weight,
                                   const void* table,
                                   core::GgmlType table_type,
                                   const std::int32_t* tokens, float eps,
                                   std::uint32_t rows, float* proj_scratch,
                                   float* ple_in, void* half_scratch,
                                   hipStream_t stream) {
  // Wide forwards only, and every check runs BEFORE any launch so a
  // decline leaves all outputs untouched and the executor's fallback
  // (gather + batched/chunked) recomputes from clean state.
  if (rows <= kMaxHalfGemvRows || dims.hidden == 0 ||
      dims.ple_dim != 256 || dims.layers == 0 || x0 == nullptr ||
      model_proj == nullptr || norm_weight == nullptr || table == nullptr ||
      tokens == nullptr || proj_scratch == nullptr || ple_in == nullptr ||
      half_scratch == nullptr) {
    return false;
  }
  const std::uint32_t total = static_cast<std::uint32_t>(dims.Total());
  int fmt = -1;
  switch (table_type) {
    case core::GgmlType::kF16:
      fmt = 0;
      break;
    case core::GgmlType::kQ8_0:
      if (total % 32 != 0) return false;
      fmt = 1;
      break;
    case core::GgmlType::kQ6_K:
      if (total % 256 != 0) return false;
      fmt = 2;
      break;
    default:
      return false;
  }
  NarrowActivations(x0, half_scratch,
                    static_cast<std::size_t>(rows) * dims.hidden, stream);
  if (!UnquantizedF16Gemm(model_proj, static_cast<const __half*>(half_scratch),
                          proj_scratch, rows, total, dims.hidden, stream,
                          /*wide_from=*/128)) {
    return false;
  }
  const float proj_scale =
      1.0F / std::sqrt(static_cast<float>(dims.hidden));
  const float token_scale = std::sqrt(static_cast<float>(dims.ple_dim));
  const float input_scale = 0.70710678118654752440F;
  const std::uint32_t slices = rows * dims.layers;
  PleNormCombineFusedKernel<<<slices, 256, 0, stream>>>(
      proj_scratch, norm_weight, static_cast<const std::uint8_t*>(table),
      fmt, tokens, proj_scale, token_scale, input_scale, eps, dims.ple_dim,
      dims.layers, total, ple_in);
  return true;
}

}  // namespace gufo::models::gemma4::rocm
