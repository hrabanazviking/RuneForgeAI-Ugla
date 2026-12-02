// F16-055: fused attention epilogue -- see attn_epilogue.hpp. The
// GEMV body is HalfGemvKernel's (hip/gemv.hip.cpp, via the F16-051
// copy) with its accumulation order preserved exactly; the
// epilogue body reproduces PostAttentionNormKernel<1024>'s
// arithmetic and reduction order (hip/kernels.hip.cpp).
#include "hip/attn_epilogue.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::gemma4::rocm {
namespace {

constexpr int kWave = 32;
constexpr int kWavesPerBlock = 8;
constexpr int kSlices = kWavesPerBlock;
constexpr int kThreads = kWave * kWavesPerBlock;  // 256
constexpr int kVirtualLanes = 1024;  // PostAttentionNorm's wide block
constexpr std::uint32_t kMaxDim = 6144;  // kernels.hip.cpp kRowElements

/// One HalfGemvKernel row reduction (the F16-051 GemvRow copy,
/// kRows == 1): thread 0 holds the row sum in sums[0] on return.
__device__ __forceinline__ void GemvRow(const __half* __restrict__ wrow,
                                        const float* __restrict__ x,
                                        std::uint32_t k,
                                        float partial[kSlices][1],
                                        float* sums) {
  const int lane = threadIdx.x % kWave;
  const int slice = threadIdx.x / kWave;
  const std::uint32_t units = (k + 255) / 256;
  float acc = 0.0F;
#pragma unroll 2
  for (std::uint32_t unit = slice; unit < units; unit += kSlices) {
    const std::uint32_t at = unit * 256 + static_cast<std::uint32_t>(lane) * 8;
    if (at >= k) continue;
    const uint4 packed = *reinterpret_cast<const uint4*>(wrow + at);
    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float wv[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 pair = __builtin_bit_cast(__half2, words[i]);
      wv[2 * i] = __low2float(pair);
      wv[2 * i + 1] = __high2float(pair);
    }
    const float4 x0 = *reinterpret_cast<const float4*>(x + at);
    const float4 x1 = *reinterpret_cast<const float4*>(x + at + 4);
    const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) acc = __builtin_fmaf(wv[i], xv[i], acc);
  }
#pragma unroll
  for (int offset = kWave / 2; offset > 0; offset >>= 1) {
    acc += __shfl_xor(acc, offset, kWave);
  }
  if (lane == 0) partial[slice][0] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = partial[0][0];
#pragma unroll
    for (int s = 1; s < kSlices; ++s) sum += partial[s][0];
    sums[0] = sum;
  }
  __syncthreads();
}

/// PostAttentionNormKernel<1024>'s BlockSumOf total, emulated on
/// this block's 256 threads from the 1024 virtual lanes' register
/// sums in `lane_part`: per wave, the xor shuffle tree (offsets
/// 16..1, every lane updated from the pre-step values); then wave
/// partials summed in wave order from 0. Bit-identical association.
__device__ __forceinline__ float VirtualBlockSum(float* lane_part,
                                                  float* wave_part,
                                                  float* total_out) {
  if (threadIdx.x < 32) {
    float tmp[kWave];
#pragma unroll
    for (int l = 0; l < kWave; ++l) tmp[l] = lane_part[threadIdx.x * kWave + l];
#pragma unroll
    for (int offset = kWave / 2; offset > 0; offset >>= 1) {
      float nxt[kWave];
#pragma unroll
      for (int l = 0; l < kWave; ++l) nxt[l] = tmp[l] + tmp[l ^ offset];
#pragma unroll
      for (int l = 0; l < kWave; ++l) tmp[l] = nxt[l];
    }
    wave_part[threadIdx.x] = tmp[0];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0F;
#pragma unroll
    for (int w = 0; w < kVirtualLanes / kWave; ++w) total += wave_part[w];
    *total_out = total;
  }
  __syncthreads();
  return *total_out;
}

__global__ void __launch_bounds__(kThreads) AttnOutputEpilogueKernel(
    const __half* __restrict__ w, const float* __restrict__ attn,
    float* __restrict__ o, const float* __restrict__ post_norm,
    float* __restrict__ x, const float* __restrict__ next_norm,
    float* __restrict__ h, std::uint32_t dim, std::uint32_t k, float eps,
    std::uint32_t* __restrict__ counter) {
  __shared__ float partial[kSlices][1];
  __shared__ float lane_part[kVirtualLanes];
  __shared__ float wave_part[kVirtualLanes / kWave];
  __shared__ float total_sh;
  __shared__ int last_flag;
  float sums[1];
  GemvRow(w + static_cast<std::size_t>(blockIdx.x) * k, attn, k, partial,
          sums);
  if (threadIdx.x == 0) {
    o[blockIdx.x] = sums[0];
    __threadfence();
    const unsigned ticket = atomicAdd(counter, 1u);
    last_flag = ticket == gridDim.x - 1 ? 1 : 0;
  }
  __syncthreads();
  if (!last_flag) return;
  __threadfence();
  // Epilogue: PostAttentionNormKernel<1024> over the finished row.
  // Phase 1: ss(o) in the wide kernel's lane order.
  for (int vl = static_cast<int>(threadIdx.x); vl < kVirtualLanes;
       vl += kThreads) {
    float s = 0.0F;
    for (std::uint32_t i = static_cast<std::uint32_t>(vl); i < dim;
         i += kVirtualLanes) {
      const float v = o[i];
      s += v * v;
    }
    lane_part[vl] = s;
  }
  __syncthreads();
  const float ss = VirtualBlockSum(lane_part, wave_part, &total_sh);
  const float r = rsqrtf(ss / static_cast<float>(dim) + eps);
  // Phase 2: the residual add, x[i] += o[i] * r * post_norm[i],
  // written back to x exactly as the norm kernel writes it, and
  // ss(x) in the same lane order.
  for (int vl = static_cast<int>(threadIdx.x); vl < kVirtualLanes;
       vl += kThreads) {
    float s = 0.0F;
    for (std::uint32_t i = static_cast<std::uint32_t>(vl); i < dim;
         i += kVirtualLanes) {
      const float xv = x[i] + o[i] * r * post_norm[i];
      x[i] = xv;
      s += xv * xv;
    }
    lane_part[vl] = s;
  }
  __syncthreads();
  const float ss2 = VirtualBlockSum(lane_part, wave_part, &total_sh);
  const float r2 = rsqrtf(ss2 / static_cast<float>(dim) + eps);
  // Phase 3: h[i] = x[i] * r2 * next_norm[i] (StoreNormedRow's
  // plain FP32 case; x read back is the value phase 2 stored).
  for (std::uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    h[i] = x[i] * r2 * next_norm[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicExch(counter, 0u);
  }
}

}  // namespace

bool LaunchAttnOutputEpilogue(const void* w, const float* attn, float* o,
                              const float* post_norm, float* x,
                              const float* next_norm, float* h,
                              std::uint32_t dim, std::uint32_t k, float eps,
                              std::uint32_t* counter, hipStream_t stream) {
  if (dim == 0 || dim > kMaxDim || k == 0 || k % 256 != 0 || k > 4096 ||
      counter == nullptr) {
    return false;
  }
  AttnOutputEpilogueKernel<<<dim, kThreads, 0, stream>>>(
      static_cast<const __half*>(w), attn, o, post_norm, x, next_norm, h, dim,
      k, eps, counter);
  return true;
}

}  // namespace gufo::models::gemma4::rocm
