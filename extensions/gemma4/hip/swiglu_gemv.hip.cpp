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


/// LDS-staged fused SwiGLU (F16-108): the verify-step shape of the
/// F16-049 LDS staging. One block computes eight consecutive FFN
/// indices (one wave each) and stages each 256-value unit of the
/// batch activations in LDS once -- row-major xs[r][pos], row stride
/// 264 floats (the +8 pad shifts the float4 phases against bank
/// conflicts, K3) -- instead of every FFN index's block re-loading
/// all of x from global memory twice (gate row, then up row). The
/// staged tile serves both rows of every index in the block.
/// Accumulation: per batch row, units in increasing order, lane-local
/// FMA chain in position order, then the same fixed xor tree -- the
/// HalfGemvLdsKernel order, a reassociation of the generic kernel's
/// slice-interleaved order, graded in the A-111 band (F16-049 record:
/// max abs 2.9e-06 vs the generic kernel across the census shapes).
/// Dispatched only where the F16-049/F16-108 measurements say staging
/// pays: rows >= 2, ffn >= 8192 (the E4B gate_up shape family);
/// rows == 1 and small-ffn shapes keep the generic kernel above, so
/// single-stream decode rounds exactly as before.
template<int kRows>
__global__ void __launch_bounds__(kWave* kWavesPerBlock)
    FusedSwiGluLdsKernel(const __half* __restrict__ w,
                         const float* __restrict__ x, float* __restrict__ y,
                         std::uint32_t ffn, std::uint32_t k) {
  __shared__ float xs[kRows][264];
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const std::uint32_t i = blockIdx.x * kWavesPerBlock +
                          static_cast<std::uint32_t>(wave);
  const std::uint32_t units = k / 256;
  float gate_acc[kRows];
  float up_acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    gate_acc[r] = 0.0F;
    up_acc[r] = 0.0F;
  }
  const __half* wgate = w + static_cast<std::size_t>(i) * k;
  const __half* wup = w + static_cast<std::size_t>(ffn + i) * k;
  for (std::uint32_t unit = 0; unit < units; ++unit) {
    const std::uint32_t base = unit * 256;
    const int chunks = static_cast<int>(k) / 4;
    const int uchunk = static_cast<int>(base) / 4;
    for (int idx = threadIdx.x; idx < kRows * 64;
         idx += kWave * kWavesPerBlock) {
      const int r = idx / 64;
      const int c = idx % 64;
      const int src = uchunk + c;
      float4 v = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      if (src < chunks) {
        v = reinterpret_cast<const float4*>(x +
                                            static_cast<std::size_t>(r) * k)[src];
      }
      reinterpret_cast<float4*>(xs[r])[c] = v;
    }
    __syncthreads();
    if (i < ffn) {
      const std::uint32_t at = base + static_cast<std::uint32_t>(lane) * 8;
      const uint4 pk_g = *reinterpret_cast<const uint4*>(wgate + at);
      const uint4 pk_u = *reinterpret_cast<const uint4*>(wup + at);
      const std::uint32_t words_g[4] = {pk_g.x, pk_g.y, pk_g.z, pk_g.w};
      const std::uint32_t words_u[4] = {pk_u.x, pk_u.y, pk_u.z, pk_u.w};
      float wv_g[8];
      float wv_u[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 pair_g = __builtin_bit_cast(__half2, words_g[j]);
        wv_g[2 * j] = __low2float(pair_g);
        wv_g[2 * j + 1] = __high2float(pair_g);
        const __half2 pair_u = __builtin_bit_cast(__half2, words_u[j]);
        wv_u[2 * j] = __low2float(pair_u);
        wv_u[2 * j + 1] = __high2float(pair_u);
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float4 x0 = reinterpret_cast<const float4*>(xs[r])[lane * 2];
        const float4 x1 =
            reinterpret_cast<const float4*>(xs[r])[lane * 2 + 1];
        const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          gate_acc[r] = __builtin_fmaf(wv_g[j], xv[j], gate_acc[r]);
          up_acc[r] = __builtin_fmaf(wv_u[j], xv[j], up_acc[r]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int offset = kWave / 2; offset > 0; offset >>= 1) {
      gate_acc[r] += __shfl_xor(gate_acc[r], offset, kWave);
      up_acc[r] += __shfl_xor(up_acc[r], offset, kWave);
    }
  }
  if (lane == 0 && i < ffn) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      y[static_cast<std::size_t>(r) * ffn + i] =
          SwiGluValue(gate_acc[r], up_acc[r]);
    }
  }
}

template<int kRows>
void LaunchLds(const void* w, const float* x, float* y, std::uint32_t ffn,
               std::uint32_t k, hipStream_t stream) {
  FusedSwiGluLdsKernel<kRows>
      <<<(ffn + kWavesPerBlock - 1) / kWavesPerBlock,
         kWave * kWavesPerBlock, 0, stream>>>(
          static_cast<const __half*>(w), x, y, ffn, k);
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
  // F16-108: verify-width batches on wide FFN shapes take the
  // LDS-staged kernel; every other admitted shape keeps the generic
  // kernel (rows == 1 included, so single-stream decode is untouched).
  if (rows >= 2 && ffn >= 8192) {
    switch (rows) {
      case 2: LaunchLds<2>(w, x, y, ffn, k, stream); return true;
      case 3: LaunchLds<3>(w, x, y, ffn, k, stream); return true;
      case 4: LaunchLds<4>(w, x, y, ffn, k, stream); return true;
      case 5: LaunchLds<5>(w, x, y, ffn, k, stream); return true;
      case 6: LaunchLds<6>(w, x, y, ffn, k, stream); return true;
      case 7: LaunchLds<7>(w, x, y, ffn, k, stream); return true;
      case 8: LaunchLds<8>(w, x, y, ffn, k, stream); return true;
      case 9: LaunchLds<9>(w, x, y, ffn, k, stream); return true;
      case 10: LaunchLds<10>(w, x, y, ffn, k, stream); return true;
      case 11: LaunchLds<11>(w, x, y, ffn, k, stream); return true;
      case 12: LaunchLds<12>(w, x, y, ffn, k, stream); return true;
      case 13: LaunchLds<13>(w, x, y, ffn, k, stream); return true;
      case 14: LaunchLds<14>(w, x, y, ffn, k, stream); return true;
      case 15: LaunchLds<15>(w, x, y, ffn, k, stream); return true;
      case 16: LaunchLds<16>(w, x, y, ffn, k, stream); return true;
      default: break;
    }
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
