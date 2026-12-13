#include "src/families/qwen/hip_common/gemm_dispatch_rules.hpp"
#include "src/families/qwen/hip_common/gemm_route.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

using gufo::core::GgmlType;
using gufo::models::qwen::DescribeQwenGemmFormat;
using gufo::models::qwen::QwenGemmMode;
using gufo::models::qwen::QwenGemmRejection;
using gufo::models::qwen::QwenGemmRequest;
using gufo::models::qwen::QwenGemmRoute;
using gufo::models::qwen::ResolveQwenGemmRoute;
using gufo::models::qwen::DenseGemmOwner;
using gufo::models::qwen::ResolveDenseGemmDispatch;
using gufo::models::qwen::UseDenseWmmaGemm;
using gufo::models::qwen::kDenseGemmDispatchTable;

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "Qwen GEMM route test failure: " << message << '\n';
    std::abort();
  }
}

auto Resolution(GgmlType type, std::size_t m, std::size_t k, QwenGemmMode mode,
                std::size_t batch_size = 1) {
  return ResolveQwenGemmRoute(
      {.type = type, .batch_size = batch_size, .m = m, .k = k, .mode = mode});
}

QwenGemmRoute Route(GgmlType type, std::size_t m, std::size_t k,
                    QwenGemmMode mode, std::size_t batch_size = 1) {
  return Resolution(type, m, k, mode, batch_size).route;
}

void TestFormatCapabilities() {
  constexpr std::array all_types{
      GgmlType::kF32,    GgmlType::kF16,   GgmlType::kQ4_0,
      GgmlType::kQ4_1,   GgmlType::kQ5_0,  GgmlType::kQ5_1,
      GgmlType::kQ8_0,   GgmlType::kQ8_1,  GgmlType::kQ2_K,
      GgmlType::kQ3_K,   GgmlType::kQ4_K,  GgmlType::kQ5_K,
      GgmlType::kQ6_K,   GgmlType::kQ8_K,  GgmlType::kIQ2_XXS,
      GgmlType::kIQ4_NL, GgmlType::kIQ3_S, GgmlType::kIQ4_XS,
      GgmlType::kIQ2_XS, GgmlType::kIQ2_S, GgmlType::kIQ3_XXS,
      GgmlType::kBF16,
  };
  for (const auto type : all_types) {
    const auto descriptor = DescribeQwenGemmFormat(type);
    Check(descriptor.dense != descriptor.quantized,
          "every declared GGML type must classify as dense or quantized");
    const std::size_t k =
        descriptor.block_elements == 0 ? 32 : descriptor.block_elements;
    constexpr std::array modes{
        QwenGemmMode::kCpu,
        QwenGemmMode::kHipDecode,
        QwenGemmMode::kHipPrefill,
        QwenGemmMode::kHipMtp,
    };
    for (const auto mode : modes) {
      const auto resolution = Resolution(type, 1, k, mode);
      const bool expected = mode == QwenGemmMode::kCpu ? descriptor.cpu_direct
                            : mode == QwenGemmMode::kHipPrefill
                                ? descriptor.hip_prefill_direct
                                : descriptor.hip_decode_direct;
      Check(resolution.accepted() == expected,
            "route must match the format/mode capability descriptor");
      Check(expected
                ? resolution.rejection == QwenGemmRejection::kNone
                : resolution.rejection == QwenGemmRejection::kUnsupportedFormat,
            "format/mode route must expose the expected rejection reason");
    }
  }

  Check(DescribeQwenGemmFormat(GgmlType::kQ8_0).block_elements == 32,
        "Q8_0 block geometry");
  Check(DescribeQwenGemmFormat(GgmlType::kQ6_K).block_elements == 256,
        "K-quant block geometry");
  Check(DescribeQwenGemmFormat(GgmlType::kF16).cpu_direct, "CPU F16 support");
  Check(DescribeQwenGemmFormat(GgmlType::kF16).hip_decode_direct,
        "HIP F16 decode support");
  Check(DescribeQwenGemmFormat(GgmlType::kF16).hip_prefill_direct,
        "HIP F16 prefill support");
  Check(DescribeQwenGemmFormat(GgmlType::kQ5_K).hip_prefill_direct,
        "HIP prefill K-quant support");
  // opt-q4kxl: every format the UD-Q4_K_XL shard uses is decoded in-kernel, so
  // all of them are direct on both GPU paths. Q4_K in particular used to be
  // CPU-only.
  for (const auto type : {GgmlType::kQ4_K, GgmlType::kQ3_K, GgmlType::kIQ4_NL,
                          GgmlType::kIQ4_XS, GgmlType::kIQ3_S}) {
    Check(DescribeQwenGemmFormat(type).quantized,
          "mixed low-bit format is quantized");
    Check(DescribeQwenGemmFormat(type).cpu_direct, "mixed low-bit CPU support");
    Check(DescribeQwenGemmFormat(type).hip_decode_direct,
          "mixed low-bit HIP decode support");
    Check(DescribeQwenGemmFormat(type).hip_prefill_direct,
          "mixed low-bit HIP prefill support");
    Check(DescribeQwenGemmFormat(type).block_elements != 0,
          "mixed low-bit block geometry");
  }
  Check(DescribeQwenGemmFormat(GgmlType::kIQ4_NL).block_elements == 32,
        "IQ4_NL block geometry");
  Check(DescribeQwenGemmFormat(GgmlType::kIQ4_XS).block_elements == 256,
        "IQ4_XS block geometry");
  // Still unsupported everywhere, so the switch stays honest about its gaps.
  Check(!DescribeQwenGemmFormat(GgmlType::kQ2_K).cpu_direct,
        "HIP Q2_K rejection");
  // t1-iq (transplant T1a): IQ2_XS / IQ2_S / IQ3_XXS are decode-direct.
  // Their DecodeQuantSub16 decoders serve the HIP decode GEMV (and MTP
  // through the same flag); quant::Dot has no CPU dispatch for them.
  // t1-dense: prefill is admitted through the dequantize-to-BF16 fallback
  // (the prefill WMMA GEMM still does not instantiate them; the prefill
  // chunk routes these types to LaunchDequantizeToBf16 + BF16 GEMM).
  for (const auto type : {GgmlType::kIQ2_XS, GgmlType::kIQ2_S,
                          GgmlType::kIQ3_XXS}) {
    Check(DescribeQwenGemmFormat(type).quantized,
          "t1-iq format is quantized");
    Check(DescribeQwenGemmFormat(type).block_elements == 256,
          "t1-iq block geometry");
    Check(DescribeQwenGemmFormat(type).hip_decode_direct,
          "t1-iq HIP decode support");
    Check(!DescribeQwenGemmFormat(type).cpu_direct,
          "t1-iq CPU stays non-direct (no quant::Dot dispatch)");
    Check(DescribeQwenGemmFormat(type).hip_prefill_direct,
          "t1-dense HIP prefill admitted via BF16 dequant fallback");
  }
  // t1-iq1 (T1 second tranche): IQ1_S / IQ1_M are decode-direct under
  // the same terms as the first tranche (CPU non-direct, prefill via
  // the BF16 dequant fallback).
  for (const auto type : {GgmlType::kIQ1_S, GgmlType::kIQ1_M}) {
    Check(DescribeQwenGemmFormat(type).quantized,
          "t1-iq1 format is quantized");
    Check(DescribeQwenGemmFormat(type).block_elements == 256,
          "t1-iq1 block geometry");
    Check(DescribeQwenGemmFormat(type).hip_decode_direct,
          "t1-iq1 HIP decode support");
    Check(!DescribeQwenGemmFormat(type).cpu_direct,
          "t1-iq1 CPU stays non-direct (no quant::Dot dispatch)");
    Check(DescribeQwenGemmFormat(type).hip_prefill_direct,
          "t1-iq1 HIP prefill admitted via BF16 dequant fallback");
  }
  // t1-iq1: IQ2_XXS was unadmitted in T1a; the second tranche admits
  // it as a companion (the Zen IQ1 artifacts mix it x36) on the same
  // terms as IQ1_S / IQ1_M.
  Check(DescribeQwenGemmFormat(GgmlType::kIQ2_XXS).hip_decode_direct,
        "t1-iq1 IQ2_XXS HIP decode support");
  Check(!DescribeQwenGemmFormat(GgmlType::kIQ2_XXS).cpu_direct,
        "t1-iq1 IQ2_XXS CPU stays non-direct");
  Check(DescribeQwenGemmFormat(GgmlType::kIQ2_XXS).hip_prefill_direct,
        "t1-iq1 IQ2_XXS HIP prefill via BF16 dequant fallback");
}

void TestCpuRoutes() {
  Check(Route(GgmlType::kF32, 31, 31, QwenGemmMode::kCpu) ==
            QwenGemmRoute::kCpuF32Rows,
        "CPU F32 route");
  Check(Route(GgmlType::kBF16, 32, 32, QwenGemmMode::kCpu) ==
            QwenGemmRoute::kCpuBf16Rows,
        "CPU BF16 route");
  Check(Route(GgmlType::kF16, 255, 255, QwenGemmMode::kCpu) ==
            QwenGemmRoute::kCpuF16Rows,
        "CPU F16 route");
  Check(Route(GgmlType::kQ8_0, 1, 32, QwenGemmMode::kCpu) ==
            QwenGemmRoute::kCpuQuantDot,
        "CPU Q8_0 route");
  Check(Route(GgmlType::kQ3_K, 1, 256, QwenGemmMode::kCpu) ==
            QwenGemmRoute::kCpuQuantDot,
        "CPU K-quant route");
}

void TestDecodeAndMtpRoutes() {
  Check(Route(GgmlType::kBF16, 1, 31, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipBf16Baseline256,
        "BF16 unaligned K baseline");
  Check(Route(GgmlType::kBF16, 1, 32, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipBf16Wave32Single,
        "BF16 aligned K wave32");
  Check(Route(GgmlType::kBF16, 255, 4096, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipBf16Wave32Single,
        "BF16 M=255 remains wave32 single-row");
  Check(Route(GgmlType::kBF16, 256, 4096, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipBf16Wave32Single,
        "BF16 M=256 remains wave32 single-row");
  Check(Route(GgmlType::kBF16, 1, 8191, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipBf16Baseline256,
        "BF16 K=8191 baseline");
  Check(Route(GgmlType::kBF16, 1, 8192, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipBf16Baseline256,
        "BF16 K=8192 baseline");
  Check(Route(GgmlType::kBF16, 1, 16383, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipBf16Baseline256,
        "BF16 K=16383 baseline256");
  Check(Route(GgmlType::kBF16, 1, 16384, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipBf16Baseline512,
        "BF16 K=16384 baseline512");
  Check(Route(GgmlType::kF32, 1, 16383, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipF32Baseline256,
        "F32 K=16383 baseline256");
  Check(Route(GgmlType::kF32, 1, 16384, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipF32Baseline512,
        "F32 K=16384 baseline512");
  Check(Route(GgmlType::kQ8_0, 1, 32, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipQuantDirect,
        "decode Q8_0 direct route");
  Check(Route(GgmlType::kQ6_K, 1, 256, QwenGemmMode::kHipMtp) ==
            QwenGemmRoute::kHipQuantDirect,
        "MTP quantized output route");
  // t1-iq: the new decoders admit decode and MTP as quant-direct.
  for (const auto type : {GgmlType::kIQ2_XS, GgmlType::kIQ2_S,
                          GgmlType::kIQ3_XXS}) {
    Check(Route(type, 1, 256, QwenGemmMode::kHipDecode) ==
              QwenGemmRoute::kHipQuantDirect,
          "t1-iq decode direct route");
    Check(Route(type, 1, 256, QwenGemmMode::kHipMtp) ==
              QwenGemmRoute::kHipQuantDirect,
          "t1-iq MTP direct route");
    Check(Route(type, 1, 512, QwenGemmMode::kHipDecode) ==
              QwenGemmRoute::kHipQuantDirect,
          "t1-iq decode direct route at K=512");
  }
  // t1-iq1: IQ1_S / IQ1_M resolve decode and MTP as quant-direct,
  // exactly like the first tranche.
  for (const auto type : {GgmlType::kIQ1_S, GgmlType::kIQ1_M}) {
    Check(Route(type, 1, 256, QwenGemmMode::kHipDecode) ==
              QwenGemmRoute::kHipQuantDirect,
          "t1-iq1 decode direct route");
    Check(Route(type, 1, 256, QwenGemmMode::kHipMtp) ==
              QwenGemmRoute::kHipQuantDirect,
          "t1-iq1 MTP direct route");
    Check(Route(type, 1, 256, QwenGemmMode::kCpu) ==
              QwenGemmRoute::kRejected,
          "t1-iq1 CPU route rejected (no quant::Dot dispatch)");
  }
  Check(Route(GgmlType::kBF16, 256, 4096, QwenGemmMode::kHipMtp) ==
            QwenGemmRoute::kHipBf16Wave32Single,
        "MTP packed BF16 route");
}

void TestPrefillRoutes() {
  for (const auto batch : {1U, 25U, 41U, 94U, 135U, 2048U}) {
    Check(Route(GgmlType::kBF16, 12288, 5120, QwenGemmMode::kHipPrefill,
                batch) == QwenGemmRoute::kHipPrefillBf16Fp32,
          "BF16 prefill keeps FP32 arithmetic for every chunk shape");
  }
  Check(Route(GgmlType::kF32, 1024, 1024, QwenGemmMode::kHipPrefill) ==
            QwenGemmRoute::kHipPrefillF32Blas,
        "prefill F32 BLAS route");
  Check(Route(GgmlType::kF16, 1024, 1024, QwenGemmMode::kHipPrefill) ==
            QwenGemmRoute::kHipPrefillF16Fp32,
        "prefill F16 BLAS route");
  Check(Route(GgmlType::kQ5_K, 1024, 256, QwenGemmMode::kHipPrefill) ==
            QwenGemmRoute::kHipPrefillQuantDirect,
        "prefill quant direct route");
}

void TestBackendDimensionBoundaries() {
  const std::size_t int_max =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  const std::size_t uint_max =
      static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());

  Check(Resolution(GgmlType::kBF16, int_max, 1, QwenGemmMode::kHipPrefill)
            .accepted(),
        "dense prefill M=INT_MAX must remain representable");
  Check(Resolution(GgmlType::kBF16, 1, int_max, QwenGemmMode::kHipPrefill)
            .accepted(),
        "dense prefill K=INT_MAX must remain representable");
  Check(Resolution(GgmlType::kBF16, 1, 1, QwenGemmMode::kHipPrefill, int_max)
            .accepted(),
        "dense prefill batch=INT_MAX must remain representable");
  Check(Resolution(GgmlType::kBF16, int_max + 1U, 1, QwenGemmMode::kHipPrefill)
                .rejection == QwenGemmRejection::kShapeOverflow,
        "dense prefill M above INT_MAX must reject");
  Check(Resolution(GgmlType::kBF16, 1, int_max + 1U, QwenGemmMode::kHipPrefill)
                .rejection == QwenGemmRejection::kShapeOverflow,
        "dense prefill K above INT_MAX must reject");
  Check(
      Resolution(GgmlType::kBF16, 1, 1, QwenGemmMode::kHipPrefill, int_max + 1U)
              .rejection == QwenGemmRejection::kShapeOverflow,
      "dense prefill batch above INT_MAX must reject");

  Check(Resolution(GgmlType::kF32, uint_max, 1, QwenGemmMode::kHipDecode)
            .accepted(),
        "decode grid M=UINT_MAX must remain representable");
  Check(Resolution(GgmlType::kF32, uint_max + 1U, 1, QwenGemmMode::kHipDecode)
                .rejection == QwenGemmRejection::kShapeOverflow,
        "decode grid M above UINT_MAX must reject");
  Check(Resolution(GgmlType::kBF16, uint_max, 1, QwenGemmMode::kHipMtp)
            .accepted(),
        "MTP grid M=UINT_MAX must remain representable");
  Check(Resolution(GgmlType::kBF16, uint_max + 1U, 1, QwenGemmMode::kHipMtp)
                .rejection == QwenGemmRejection::kShapeOverflow,
        "MTP grid M above UINT_MAX must reject");

  Check(Resolution(GgmlType::kQ8_0, 1, 32, QwenGemmMode::kHipPrefill, uint_max)
            .accepted(),
        "quant prefill batch=UINT_MAX must remain representable");
  Check(Resolution(GgmlType::kQ8_0, 1, 32, QwenGemmMode::kHipPrefill,
                   uint_max + 1U)
                .rejection == QwenGemmRejection::kShapeOverflow,
        "quant prefill batch above UINT_MAX must reject");

  constexpr std::size_t rows_per_block = 4;
  if (uint_max <= std::numeric_limits<std::size_t>::max() / rows_per_block) {
    const std::size_t max_rounded_m = uint_max * rows_per_block;
    Check(Resolution(GgmlType::kQ8_0, max_rounded_m, 32,
                     QwenGemmMode::kHipPrefill)
              .accepted(),
          "quant prefill rounded grid at UINT_MAX must remain representable");
    Check(Resolution(GgmlType::kQ8_0, max_rounded_m + 1U, 32,
                     QwenGemmMode::kHipPrefill)
                  .rejection == QwenGemmRejection::kShapeOverflow,
          "quant prefill rounded grid above UINT_MAX must reject");
  }
}

void TestRejections() {
  auto result = ResolveQwenGemmRoute(
      {.type = GgmlType::kF32, .batch_size = 0, .m = 1, .k = 1});
  Check(result.rejection == QwenGemmRejection::kZeroShape,
        "zero batch rejection");
  result = ResolveQwenGemmRoute(
      {.type = GgmlType::kF32, .batch_size = 1, .m = 0, .k = 1});
  Check(result.rejection == QwenGemmRejection::kZeroShape, "zero M rejection");
  result = ResolveQwenGemmRoute(
      {.type = GgmlType::kF32, .batch_size = 1, .m = 1, .k = 0});
  Check(result.rejection == QwenGemmRejection::kZeroShape, "zero K rejection");
  result = ResolveQwenGemmRoute({.type = GgmlType::kF32,
                                 .batch_size = 1,
                                 .m = std::numeric_limits<std::size_t>::max(),
                                 .k = 2});
  Check(result.rejection == QwenGemmRejection::kShapeOverflow,
        "M*K overflow rejection");
  result = ResolveQwenGemmRoute(
      {.type = GgmlType::kF32,
       .batch_size = std::numeric_limits<std::size_t>::max(),
       .m = 2,
       .k = 1});
  Check(result.rejection == QwenGemmRejection::kShapeOverflow,
        "batch*M overflow rejection");
  result = ResolveQwenGemmRoute(
      {.type = GgmlType::kF32,
       .batch_size = std::numeric_limits<std::size_t>::max(),
       .m = 1,
       .k = 2});
  Check(result.rejection == QwenGemmRejection::kShapeOverflow,
        "batch*K overflow rejection");
  result = ResolveQwenGemmRoute(
      {.type = GgmlType::kQ8_0, .batch_size = 1, .m = 1, .k = 31});
  Check(result.rejection == QwenGemmRejection::kMisalignedQuantK,
        "Q8_0 K=31 rejection");
  result = ResolveQwenGemmRoute(
      {.type = GgmlType::kQ5_K, .batch_size = 1, .m = 1, .k = 255});
  Check(result.rejection == QwenGemmRejection::kMisalignedQuantK,
        "K-quant K=255 rejection");
  Check(Route(GgmlType::kQ4_K, 1, 256, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipQuantDirect,
        "HIP decode Q4_K direct route");
  Check(Route(GgmlType::kIQ4_XS, 1, 256, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipQuantDirect,
        "HIP decode IQ4_XS direct route");
  Check(Route(GgmlType::kIQ4_NL, 1, 32, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipQuantDirect,
        "HIP decode IQ4_NL direct route");
  Check(Route(GgmlType::kIQ4_NL, 1, 31, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kRejected,
        "IQ4_NL K=31 rejection");
  // t1-dense: Q2_K gained a DecodeQuantSub16 decoder for the dense
  // artifacts' ffn_down tensors, so decode and prefill (BF16 dequant
  // fallback) admit it; CPU stays rejected (no Qwen CPU GEMV accessor).
  Check(Route(GgmlType::kQ2_K, 1, 256, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipQuantDirect,
        "t1-dense HIP Q2_K decode direct route");
  Check(Route(GgmlType::kQ2_K, 1, 256, QwenGemmMode::kHipPrefill) ==
            QwenGemmRoute::kHipPrefillQuantDirect,
        "t1-dense HIP Q2_K prefill fallback route");
  Check(Resolution(GgmlType::kQ2_K, 1, 256, QwenGemmMode::kCpu).rejection ==
            QwenGemmRejection::kUnsupportedFormat,
        "Q2_K CPU rejection reason");
  // t1-iq/t1-dense: the CPU mode and misaligned shapes keep rejecting.
  for (const auto type : {GgmlType::kIQ2_XS, GgmlType::kIQ2_S,
                          GgmlType::kIQ3_XXS}) {
    Check(Resolution(type, 1, 256, QwenGemmMode::kCpu).rejection ==
              QwenGemmRejection::kUnsupportedFormat,
          "t1-iq CPU rejection reason");
    Check(Route(type, 1, 256, QwenGemmMode::kHipPrefill) ==
              QwenGemmRoute::kHipPrefillQuantDirect,
          "t1-dense prefill fallback route");
    Check(Resolution(type, 1, 255, QwenGemmMode::kHipDecode).rejection ==
              QwenGemmRejection::kMisalignedQuantK,
          "t1-iq K=255 rejection");
    Check(Resolution(type, 1, 128, QwenGemmMode::kHipDecode).rejection ==
              QwenGemmRejection::kMisalignedQuantK,
          "t1-iq K=128 rejection");
  }
  Check(Route(GgmlType::kF16, 1, 256, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipF16Baseline256,
        "F16 decode baseline 256 route");
  Check(Route(GgmlType::kF16, 1, 16384, QwenGemmMode::kHipDecode) ==
            QwenGemmRoute::kHipF16Baseline512,
        "F16 decode baseline 512 route");
  Check(Route(GgmlType::kF16, 1, 256, QwenGemmMode::kHipMtp) ==
            QwenGemmRoute::kHipF16Baseline256,
        "F16 MTP shares the decode GEMV route");
}

}  // namespace

void TestDenseWmmaPredicate() {
  Check(UseDenseWmmaGemm(2048, 2560, 2560),
        "dense WMMA admits Zen projection shape");
  Check(UseDenseWmmaGemm(8192, 8192, 8192),
        "dense WMMA admits yardstick shape");
  Check(!UseDenseWmmaGemm(128, 2560, 2560),
        "dense WMMA declines small batch");
  Check(!UseDenseWmmaGemm(2048, 2560, 2552),
        "dense WMMA declines k not divisible by 16");
  Check(!UseDenseWmmaGemm(2048, 128, 2560),
        "dense WMMA declines small m");
}

void TestDenseGemmDispatchRules() {
  // F16-089: the table is data, and it must obey the gate rule it
  // encodes -- a library-owned row would need hipBLASLt ahead of the
  // best hand variant by >20%; every table row is hand-owned, and the
  // one row where the library leads at all ((256,256,256)) leads by
  // less than the 20% routing threshold.
  for (const auto& rule : kDenseGemmDispatchTable) {
    Check(rule.owner == DenseGemmOwner::kHandWmma,
          "dispatch table rows are hand-owned (F16-089 gate)");
    Check(rule.wmma_variant >= 0, "hand-owned row names a variant");
    Check(!(rule.hipblaslt_tflops > rule.hand_tflops * 1.2f),
          "no table row leaves a >20% library win unrouted");
    Check(UseDenseWmmaGemm(rule.batch, rule.m, rule.k),
          "dispatch table rows are inside WMMA admission");
    const auto dispatch =
        ResolveDenseGemmDispatch(rule.batch, rule.m, rule.k);
    Check(dispatch.owner == rule.owner &&
              dispatch.wmma_variant == rule.wmma_variant,
          "resolve returns the table row for census shapes");
  }
  // Measured variant ownership off-table (general rule).
  Check(ResolveDenseGemmDispatch(1024, 1024, 2560).wmma_variant == 10,
        "narrow-M kv projection takes the 128-tile stack");
  Check(ResolveDenseGemmDispatch(16384, 16384, 16384).wmma_variant == 1,
        "cube-class shapes take the plain 128 tile");
  Check(ResolveDenseGemmDispatch(1000, 2560, 2560).wmma_variant == 10,
        "edge-masked shapes take the 128-tile stack");
  Check(ResolveDenseGemmDispatch(2048, 2560, 2560).wmma_variant == 7,
        "generic admitted shapes keep the production variant");
  // GEM-10 / REG-022: below the admission floor the hand kernel owns
  // every shape it can stage (k % 16 == 0), by variant 10; only an
  // unstageable k stays library-owned.
  Check(ResolveDenseGemmDispatch(128, 4096, 2560).owner ==
            DenseGemmOwner::kHandWmma &&
            ResolveDenseGemmDispatch(128, 4096, 2560).wmma_variant == 10,
        "small batch is hand-owned below the floor (GEM-10)");
  Check(ResolveDenseGemmDispatch(64, 2560, 2560).owner ==
            DenseGemmOwner::kHandWmma &&
            ResolveDenseGemmDispatch(64, 2560, 2560).wmma_variant == 10,
        "decode-class batch is hand-owned below the floor (GEM-10)");
  Check(ResolveDenseGemmDispatch(2048, 2560, 2552).owner ==
            DenseGemmOwner::kLibraryHipBlas,
        "k not divisible by 16 is library-owned");
  Check(ResolveDenseGemmDispatch(128, 4096, 2552).owner ==
            DenseGemmOwner::kLibraryHipBlas,
        "below-floor k not divisible by 16 is library-owned");
  Check(!gufo::models::qwen::UseDenseWmmaGemmBelowFloor(256, 4096, 2560),
        "admitted shapes are not below-floor shapes");
  Check(gufo::models::qwen::UseDenseWmmaGemmBelowFloor(128, 4096, 2560),
        "below-floor predicate admits the chunk-tail shape");
  // Owner agrees with the combined admission everywhere on a coarse
  // grid: hand-owned exactly where WMMA is admitted or the
  // below-floor hand predicate holds.
  for (std::size_t b : {64, 128, 256, 512, 2048}) {
    for (std::size_t m : {128, 256, 1024, 4096}) {
      for (std::size_t k : {128, 256, 2560}) {
        const bool hand = ResolveDenseGemmDispatch(b, m, k).owner ==
                          DenseGemmOwner::kHandWmma;
        Check(hand == (UseDenseWmmaGemm(b, m, k) ||
                       gufo::models::qwen::UseDenseWmmaGemmBelowFloor(b, m, k)),
              "dispatch owner matches combined WMMA admission");
      }
    }
  }
}

int main() {
  TestFormatCapabilities();
  TestDenseWmmaPredicate();
  TestDenseGemmDispatchRules();
  TestCpuRoutes();
  TestDecodeAndMtpRoutes();
  TestPrefillRoutes();
  TestBackendDimensionBoundaries();
  TestRejections();
  std::cout << "Qwen GEMM route tests passed.\n";
  return 0;
}
