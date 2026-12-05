#ifndef GUFO_MODELS_GEMMA4_HIP_PLE_PROJ_HPP_
#define GUFO_MODELS_GEMMA4_HIP_PLE_PROJ_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include <gufo/ext/gguf_reader.hpp>

#include "../ple_proj.hpp"

namespace gufo::models::gemma4::rocm {

/// Device form of ProjectPerLayerInputs (ple_proj.hpp, PLE_SPEC.md
/// section 4): ple_in[t][i] = (RMSNorm_P(per_layer_model_proj * x0[t]
/// * H**-0.5)[i] * per_layer_proj_norm + ple_raw[t][i] * sqrt(P))
/// * 2**-0.5, all device-resident.
///
/// The projection reuses LaunchHalfGemv (hip/gemv.hpp): binary16 weights
/// ([ple_total][hidden] row-major, the census layout), FP32 activation
/// rows, F32 accumulation, and an FMA order that depends only on K, so a
/// row rounds identically at every batch width. That bounds this entry
/// point to 1..kMaxHalfGemvRows rows per call -- decode (1 row) and
/// prefill chunks; wider prefill tiling rides with the executor
/// integration (F16-022+). Returns false without launching for any other
/// row count or a non-positive dimension. `proj_scratch` receives the raw
/// projection ([rows][ple_total] FP32) and is caller-owned scratch.
/// `norm_weight` is FP32 [ple_dim]; `ple_raw` is FP32 [rows][ple_total]
/// (the dequantized gather output).
[[nodiscard]] bool PleProjectPerLayerInputs(
    const PleProjDims& dims, const float* x0, const void* model_proj,
    const float* norm_weight, const float* ple_raw, float eps,
    std::uint32_t rows, float* proj_scratch, float* ple_in,
    hipStream_t stream);

/// Batched-prefill form (F16-024): the same computation for a whole
/// prefill chunk in ONE weight pass. Rows at or below kMaxHalfGemvRows
/// delegate to PleProjectPerLayerInputs unchanged, so decode and
/// verification rows round exactly like single tokens. Wider forwards
/// narrow x0 to binary16 (as every binary16 prefill projection in the
/// executor does), run one UnquantizedF16Gemm over all rows -- the
/// [ple_total][hidden] projection weight streams once per chunk instead
/// of once per 16-row GEMV pass (128 passes at the serve chunk of
/// 2048) -- and finish with the same norm + combine kernel, launched
/// once over rows x layers slices. `half_scratch` is caller-owned
/// binary16 scratch of rows x hidden values. Returns false without
/// launching the GEMM for a shape it declines; the executor then takes
/// the sequential chunked path, never a silent skip.
[[nodiscard]] bool PleProjectPerLayerInputsBatched(
    const PleProjDims& dims, const float* x0, const void* model_proj,
    const float* norm_weight, const float* ple_raw, float eps,
    std::uint32_t rows, float* proj_scratch, float* ple_in,
    void* half_scratch, hipStream_t stream);


/// Fused-gather batched form (F16-096): the F16-024 batched path with
/// the PLE embedding gather fused into the norm + combine stage. The
/// standalone gather materializes ple_raw ([rows][ple_total] FP32 --
/// 88 MiB of write + read traffic at the 2048-row serve chunk on the
/// E4B geometry) only for the combine kernel to read it back once;
/// here each combine thread dequantizes its own table element in
/// place, with the gather kernels' exact per-element arithmetic
/// (hip/ple_gather.hip.cpp), so ple_in is BYTE-IDENTICAL to the
/// gather + batched path for every admitted table format (F16, Q8_0,
/// Q6_K). The projection itself is the identical NarrowActivations +
/// UnquantizedF16Gemm sequence as PleProjectPerLayerInputsBatched.
/// Wide forwards only: rows at or below kMaxHalfGemvRows return
/// false (the executor keeps the sequential road there, untouched).
/// Any unsupported table format or shape returns false BEFORE any
/// launch, so the executor falls back to gather + batched, never a
/// silent skip.
[[nodiscard]] bool PleProjectPerLayerInputsFused(
    const PleProjDims& dims, const float* x0, const void* model_proj,
    const float* norm_weight, const void* table,
    core::GgmlType table_type, const std::int32_t* tokens, float eps,
    std::uint32_t rows, float* proj_scratch, float* ple_in,
    void* half_scratch, hipStream_t stream);

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_HIP_PLE_PROJ_HPP_
