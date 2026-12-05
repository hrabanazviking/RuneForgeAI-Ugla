#ifndef GUFO_MODELS_QWEN_HIP_OPS_PREFILL_DENSE_WMMA_HPP_
#define GUFO_MODELS_QWEN_HIP_OPS_PREFILL_DENSE_WMMA_HPP_
#include <cstddef>

#if defined(ENGINE_ENABLE_HIP) || defined(WMMA_BENCH_STANDALONE)
#include <hip/hip_runtime.h>
namespace gufo::hip {

// F16-088: dense F16 WMMA prefill GEMM. Y[batch][m] (FP32) =
// X[batch][k] (FP16) * W[m][k]^T (FP16), FP32 accumulation in K16 order,
// mirroring the quant WMMA GEMM's fragment orientation so the scalar
// oracle comparison is like-for-like. Variants are the K3 recipe steps,
// bench-selected; the production launcher uses the adopted config.
//   0 scalar-copy 128 tile   1 +128-bit copies      2 +tile growth 256
//   3 double buffer (128)    4 LDS pad (128)        5 +buffer descriptors
//   6 K-deepening BK8 (128)  7 +L2 group order     8 +prefetch interleave
//   9 stack+g5+iglp+DB (128) 10 same, no DB (128)
inline constexpr int kDenseWmmaVariantCount = 11;
// Adopted production variant; updated per measured step in F16-088.
inline constexpr int kDenseWmmaProductionVariant = 2;

void LaunchBatchedDenseGEMMF16Variant(int variant, const void* weights_f16,
                                      const void* input_f16, float* output,
                                      std::size_t batch, std::size_t m,
                                      std::size_t k, hipStream_t stream);
void LaunchBatchedDenseGEMMF16(const void* weights_f16,
                               const void* input_f16, float* output,
                               std::size_t batch, std::size_t m, std::size_t k,
                               hipStream_t stream);
}  // namespace gufo::hip
#endif

#endif
