// F16-051: fused SwiGLU GEMV chain -- see swiglu_gemv.hpp. The
// per-row GEMV body is HalfGemvKernel's (hip/gemv.hip.cpp) with
// its accumulation order preserved exactly; one block computes a
// gate row and its up twin, then applies the GeGLU epilogue.
#include "hip/swiglu_gemv.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "hip/gemv.hpp"

namespace gufo::models::gemma4::rocm {
namespace {

constexpr int kWave = 32;
constexpr int kWavesPerBlock = 8;
constexpr int kSlices = kWavesPerBlock;

/// kernels.hip.cpp GeGluValue's expression, verbatim arithmetic:
/// gelu_tanh(gate) * up.
__device__ __forceinline__ float SwiGluValue(float gate, float up) {
  constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876F;
  constexpr float kCoefA = 0.044715F;
  const float g =
      0.5F * gate * (1.0F + tanhf(kSqrt2OverPi * gate * (1.0F + kCoefA * gate * gate)));
  return g * up;
}

/// One HalfGemvKernel row reduction: writes the row's per-batch-row
/// sums into `sums` (thread r of slice 0 holds batch row r's sum in
/// sums[r] after the call; all threads must call it together).
template<int kRows>
__device__ __forceinline__ void GemvRow(const __half* __restrict__ wrow,
                                        const float* __restrict__ x,
                                        std::uint32_t k,
                                        float partial[kSlices][kRows],
                                        float* sums) {
  const int lane = threadIdx.x % kWave;
  const int slice = threadIdx.x / kWave;
  const std::uint32_t units = (k + 255) / 256;
  float acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) acc[r] = 0.0F;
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
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float* xr = x + static_cast<std::size_t>(r) * k + at;
      const float4 x0 = *reinterpret_cast<const float4*>(xr);
      const float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
      const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[r] = __builtin_fmaf(wv[i], xv[i], acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int offset = kWave / 2; offset > 0; offset >>= 1) {
      acc[r] += __shfl_xor(acc[r], offset, kWave);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) partial[slice][r] = acc[r];
  }
  __syncthreads();
  if (threadIdx.x < static_cast<unsigned>(kRows)) {
    const int r = static_cast<int>(threadIdx.x);
    float sum = partial[0][r];
#pragma unroll
    for (int s = 1; s < kSlices; ++s) sum += partial[s][r];
    sums[r] = sum;
  }
  __syncthreads();
}

template<int kRows>
__global__ void __launch_bounds__(kWave* kWavesPerBlock)
    FusedSwiGluKernel(const __half* __restrict__ w, const float* __restrict__ x,
                      float* __restrict__ y, std::uint32_t ffn,
                      std::uint32_t k) {
  __shared__ float partial[kSlices][kRows];
  __shared__ float gate_sums[kRows];
  const std::uint32_t i = blockIdx.x;
  float sums[kRows];
  GemvRow<kRows>(w + static_cast<std::size_t>(i) * k, x, k, partial, sums);
  if (threadIdx.x < static_cast<unsigned>(kRows)) gate_sums[threadIdx.x] = sums[threadIdx.x];
  __syncthreads();
  GemvRow<kRows>(w + static_cast<std::size_t>(ffn + i) * k, x, k, partial, sums);
  if (threadIdx.x < static_cast<unsigned>(kRows)) {
    const int r = static_cast<int>(threadIdx.x);
    y[static_cast<std::size_t>(r) * ffn + i] = SwiGluValue(gate_sums[r], sums[r]);
  }
}

template<int kRows>
void LaunchOne(const void* w, const float* x, float* y, std::uint32_t ffn,
               std::uint32_t k, hipStream_t stream) {
  FusedSwiGluKernel<kRows><<<ffn, kWave * kWavesPerBlock, 0, stream>>>(
      static_cast<const __half*>(w), x, y, ffn, k);
}

}  // namespace

bool LaunchFusedSwiGluHalfGemv(const void* w, const float* x, float* y,
                               std::uint32_t rows, std::uint32_t ffn,
                               std::uint32_t k, hipStream_t stream) {
  if (rows == 0 || rows > kMaxHalfGemvRows || ffn == 0 || k == 0 ||
      k % 256 != 0 || k > 4096) {
    return false;
  }
  switch (rows) {
    case 1: LaunchOne<1>(w, x, y, ffn, k, stream); return true;
    case 2: LaunchOne<2>(w, x, y, ffn, k, stream); return true;
    case 3: LaunchOne<3>(w, x, y, ffn, k, stream); return true;
    case 4: LaunchOne<4>(w, x, y, ffn, k, stream); return true;
    case 5: LaunchOne<5>(w, x, y, ffn, k, stream); return true;
    case 6: LaunchOne<6>(w, x, y, ffn, k, stream); return true;
    case 7: LaunchOne<7>(w, x, y, ffn, k, stream); return true;
    case 8: LaunchOne<8>(w, x, y, ffn, k, stream); return true;
    case 9: LaunchOne<9>(w, x, y, ffn, k, stream); return true;
    case 10: LaunchOne<10>(w, x, y, ffn, k, stream); return true;
    case 11: LaunchOne<11>(w, x, y, ffn, k, stream); return true;
    case 12: LaunchOne<12>(w, x, y, ffn, k, stream); return true;
    case 13: LaunchOne<13>(w, x, y, ffn, k, stream); return true;
    case 14: LaunchOne<14>(w, x, y, ffn, k, stream); return true;
    case 15: LaunchOne<15>(w, x, y, ffn, k, stream); return true;
    case 16: LaunchOne<16>(w, x, y, ffn, k, stream); return true;
    default: return false;
  }
}

}  // namespace gufo::models::gemma4::rocm
