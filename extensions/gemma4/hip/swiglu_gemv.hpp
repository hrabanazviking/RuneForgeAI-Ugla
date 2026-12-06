#ifndef GUFO_MODELS_GEMMA4_KERNELS_ROCM_SWIGLU_GEMV_HPP_
#define GUFO_MODELS_GEMMA4_KERNELS_ROCM_SWIGLU_GEMV_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::gemma4::rocm {

/// F16-051 fused SwiGLU GEMV chain (gate/up half of the FFN):
/// y[r][i] = GeGluValue(sum_k W[i][k] * x[r][k],
///                      sum_k W[ffn + i][k] * x[r][k])
/// for binary16 fused [gate | up] weights W ([2 * ffn][k]), FP32
/// activation rows x ([rows][k]) and FP32 activated rows y
/// ([rows][ffn]). One block per activated output computes both of
/// its GEMV rows from the same hidden-state row and applies the
/// GeGLU epilogue from registers, so the FP32 [gate | up]
/// intermediate is never materialized and no separate GeGluPacked
/// launch reads it back -- the design mirrors the quant path's
/// fused SwiGLU GEMV (RoutedGemvKernel kGeGlu, hip/moe.hip.cpp).
/// Each row's accumulation is the generic HalfGemvKernel's own:
/// 256-value units interleaved over the block's eight waves, one
/// FMA chain per lane, the same fixed xor tree, partials summed in
/// wave order -- so the gate and up sums are bit-identical to
/// LaunchHalfGemv's, and the epilogue is kernels.hip.cpp's
/// GeGluValue expression, making the whole op bit-identical to
/// LaunchHalfGemv + GeGluPacked on admitted shapes.
/// Admission: rows in [1, kMaxHalfGemvRows], k % 256 == 0,
/// k <= 4096, ffn > 0. Returns false without launching otherwise.
/// One named exception to the bit-identity above (F16-108): at
/// rows >= 2 with ffn >= 8192 the LDS-staged kernel serves the call;
/// its per-row units accumulate in increasing order (the F16-049
/// HalfGemvLdsKernel order) instead of the slice-interleaved order,
/// so batch rows there round within the A-111 band of the generic
/// result rather than bit-identically. Rows == 1 never takes that
/// path, so single-stream decode rounds exactly as before.
[[nodiscard]] bool LaunchFusedSwiGluHalfGemv(const void* w, const float* x,
                                             float* y, std::uint32_t rows,
                                             std::uint32_t ffn,
                                             std::uint32_t k,
                                             hipStream_t stream);

}  // namespace gufo::models::gemma4::rocm

#endif
