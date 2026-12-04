// Device PLE step 1 (PLE_SPEC.md section 4): see hip/ple_proj.hpp.
// The norm + combine stage is one workgroup per (token row, block slice):
// 256 threads over the P = 256 slice, an FP32 shared-memory reduction for
// mean(x^2), then the weighted norm, the scaled token-branch add and the
// 2**-0.5 input scale, in the HF order of ple_proj.hpp.
#include "hip/ple_proj.hpp"

#include <cmath>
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
