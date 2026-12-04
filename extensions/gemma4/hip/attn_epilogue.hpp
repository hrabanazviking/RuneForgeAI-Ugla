#ifndef GUFO_MODELS_GEMMA4_KERNELS_ROCM_ATTN_EPILOGUE_HPP_
#define GUFO_MODELS_GEMMA4_KERNELS_ROCM_ATTN_EPILOGUE_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::gemma4::rocm {

/// F16-055 fused attention epilogue: the attention-output
/// projection and the PostAttentionNorm residual finish in ONE
/// launch, for a single decode row:
///   o[i]  = sum_k W[i][k] * attn[k]        (binary16 W, FP32 attn)
///   x[i] += o[i] * rms(o) * post_norm[i]   (the residual add)
///   h[i]  = x[i] * rms(x) * next_norm[i]
/// One block per output computes its GEMV row with HalfGemvKernel's
/// own accumulation order (256-value units interleaved over the
/// block's eight waves, one FMA chain per lane, the same fixed xor
/// tree, partials summed in wave order), writes o[i], and takes an
/// atomic completion ticket; the LAST block then runs the epilogue
/// over the finished o row. The epilogue reproduces
/// PostAttentionNormKernel<1024>'s reduction order exactly (per-
/// virtual-lane register sums in j order, the xor shuffle tree per
/// wave, wave partials summed in wave order), so r and r2 -- and
/// therefore x and h -- round as the two-launch path's do.
/// `counter` is a device uint32 the caller zero-initializes once;
/// the epilogue block resets it to zero before the kernel retires,
/// so the same counter serves every later launch on the stream.
/// Admission (narrow, by name): rows == 1 is structural (the op
/// takes one row), dim in [1, 6144], k % 256 == 0, k <= 4096,
/// counter != nullptr. Returns false without launching otherwise;
/// every refused shape keeps the Project + PostAttentionNorm path.
[[nodiscard]] bool LaunchAttnOutputEpilogue(
    const void* w, const float* attn, float* o, const float* post_norm,
    float* x, const float* next_norm, float* h, std::uint32_t dim,
    std::uint32_t k, float eps, std::uint32_t* counter, hipStream_t stream);

}  // namespace gufo::models::gemma4::rocm

#endif
