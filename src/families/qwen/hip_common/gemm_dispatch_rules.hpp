#ifndef GUFO_MODELS_QWEN_GEMM_DISPATCH_RULES_HPP_
#define GUFO_MODELS_QWEN_GEMM_DISPATCH_RULES_HPP_

#include <cstddef>

#include "src/families/qwen/hip_common/gemm_route.hpp"

namespace gufo::models::qwen {

// F16-089: per-shape dense F16 GEMM dispatch, as DATA. Measured on
// purpleraider (gfx1151, ROCm 10.1) in the yardstick bench
// (~/src/gufo-f16-bench/yardstick89/{validate,sweep}.csv): the hand
// WMMA GEMM (F16-088 variants) vs hipBLASLt best-of-heuristic vs the
// rocBLAS hipblasGemmEx fallback. hipBLASLt was graded A-111 against
// the CPU FP32 scalar oracle before any routing (max rel err
// 1.14e-05 across the validate shapes, the same band as the hand
// kernel's own oracle error at the same shapes). Full record:
// docs/internal/DISPATCH_RULES.md + F16-089_RECORD.md.
//
// Gate rule encoded here: a shape is owned by the library only when
// hipBLASLt beats the BEST hand variant by >20%. That happens for no
// admitted census shape (the single library win, (256,256,256), is
// +6% over the best hand variant). Shapes below the WMMA admission
// floor are library-owned: there hipBLASLt-best beats the wired
// rocBLAS fallback by 3.4-3.5x, but no F16 hipBLASLt launcher exists
// in-tree (HipblasLtGemm is BF16-only), so production keeps the
// rocBLAS fallback for them this slice -- the exception and its
// justification are filed in DISPATCH_RULES.md.

enum class DenseGemmOwner : std::uint8_t {
  kHandWmma,
  kLibraryHipBlas,
};

struct DenseGemmDispatchRule {
  std::size_t batch;
  std::size_t m;
  std::size_t k;
  DenseGemmOwner owner;
  int wmma_variant;        // hand variant that owns the shape (-1: n/a)
  float hand_tflops;       // best hand variant, median TFLOPS
  float hipblaslt_tflops;  // hipBLASLt best-of-heuristic, median TFLOPS
};

// Exact measured census rows (F16-085 projections at pp512/2048/4096,
// the F16-088 shapes, the 8192^3 yardstick, and boundary shapes).
inline constexpr DenseGemmDispatchRule kDenseGemmDispatchTable[] = {
    {512, 4096, 2560, DenseGemmOwner::kHandWmma, 7, 31.95f, 26.89f},
    {512, 1024, 2560, DenseGemmOwner::kHandWmma, 10, 32.64f, 25.33f},
    {512, 2560, 4096, DenseGemmOwner::kHandWmma, 7, 35.66f, 25.34f},
    {512, 9728, 2560, DenseGemmOwner::kHandWmma, 2, 28.75f, 22.25f},
    {512, 2560, 9728, DenseGemmOwner::kHandWmma, 2, 29.18f, 19.07f},
    {512, 2560, 2560, DenseGemmOwner::kHandWmma, 7, 38.25f, 28.86f},
    {2048, 4096, 2560, DenseGemmOwner::kHandWmma, 7, 29.59f, 22.89f},
    {2048, 1024, 2560, DenseGemmOwner::kHandWmma, 10, 30.58f, 29.99f},
    {2048, 2560, 4096, DenseGemmOwner::kHandWmma, 7, 29.73f, 22.39f},
    {2048, 9728, 2560, DenseGemmOwner::kHandWmma, 2, 30.09f, 22.59f},
    {2048, 2560, 9728, DenseGemmOwner::kHandWmma, 2, 30.04f, 17.61f},
    {4096, 4096, 2560, DenseGemmOwner::kHandWmma, 7, 30.82f, 23.15f},
    {4096, 1024, 2560, DenseGemmOwner::kHandWmma, 10, 26.86f, 25.50f},
    {4096, 2560, 4096, DenseGemmOwner::kHandWmma, 7, 29.19f, 21.12f},
    {4096, 9728, 2560, DenseGemmOwner::kHandWmma, 2, 31.17f, 22.12f},
    {4096, 2560, 9728, DenseGemmOwner::kHandWmma, 2, 31.39f, 15.10f},
    {8192, 8192, 8192, DenseGemmOwner::kHandWmma, 1, 24.80f, 17.16f},
    {1024, 1024, 1024, DenseGemmOwner::kHandWmma, 2, 29.48f, 23.33f},
    {300, 400, 528, DenseGemmOwner::kHandWmma, 10, 6.89f, 6.70f},
    {256, 256, 256, DenseGemmOwner::kHandWmma, 1, 2.43f, 2.58f},
    {256, 4096, 2560, DenseGemmOwner::kHandWmma, 7, 29.36f, 23.79f},
};

struct DenseGemmDispatch {
  DenseGemmOwner owner;
  int wmma_variant;  // valid when owner == kHandWmma
};

// General variant rule for admitted shapes with no exact table row,
// distilled from the same sweep: the 128-thread-tile stack (variant
// 10) owns the narrow-M kv projections and edge-masked shapes, the
// plain 128 tile (variant 1) owns cubes and tiny shapes, and the
// adopted 256-tile production stack (variant 7) owns the rest.
[[nodiscard]] constexpr int SelectDenseWmmaVariantGeneral(
    std::size_t batch, std::size_t m, std::size_t k) noexcept {
  if (m == 1024) return 10;
  if (batch % 256 != 0 || m % 256 != 0 || k % 256 != 0) return 10;
  if (batch == m && m == k && batch >= 4096) return 1;
  if (batch <= 256 && m <= 256 && k <= 256) return 1;
  return 7;
}

[[nodiscard]] constexpr DenseGemmDispatch ResolveDenseGemmDispatch(
    std::size_t batch, std::size_t m, std::size_t k) noexcept {
  for (const auto& rule : kDenseGemmDispatchTable) {
    if (rule.batch == batch && rule.m == m && rule.k == k) {
      return {.owner = rule.owner, .wmma_variant = rule.wmma_variant};
    }
  }
  if (!UseDenseWmmaGemm(batch, m, k)) {
    return {.owner = DenseGemmOwner::kLibraryHipBlas, .wmma_variant = -1};
  }
  return {.owner = DenseGemmOwner::kHandWmma,
          .wmma_variant = SelectDenseWmmaVariantGeneral(batch, m, k)};
}

}  // namespace gufo::models::qwen

#endif  // GUFO_MODELS_QWEN_GEMM_DISPATCH_RULES_HPP_
