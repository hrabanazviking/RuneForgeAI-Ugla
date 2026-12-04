#ifndef GUFO_MODELS_GEMMA4_HIP_PLE_GATHER_HPP_
#define GUFO_MODELS_GEMMA4_HIP_PLE_GATHER_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>

namespace gufo::models::gemma4::rocm {

/// Device form of the PLE embedding gather (F16-020, ple_gather.hpp;
/// device placement F16-023): for each token row t, ple_raw[t] =
/// per_layer_token_embd[tokens[t]] dequantized to FP32, the table
/// resident on the device (DeviceModel::per_layer_token_embd). The
/// gather touches exactly one table row per token: ple_total x row
/// size bytes (21,504 B/token at the E4B F16 geometry, 10752 x 2 B);
/// the table is never streamed per layer.
///
/// The table formats the binder admits for this tensor are implemented
/// (PLE_CENSUS.md section 3): F16 (F16 rung), Q8_0 (Q8_0 rung) and Q6_K
/// (Q4_K_M rung, F16-029) -- each dequantized with the CPU gather's
/// DequantizeRow semantics, bit-identical element for element. Any
/// other format returns false WITHOUT launching, so the executor fails
/// loudly instead of gathering zeros. `tokens` are device
/// int32 ids; callers must pass valid ids, as the CPU gather requires
/// and as the embedding lookup already assumes.
[[nodiscard]] bool PleGatherPerLayerEmbeddings(
    const void* table, core::GgmlType type, const std::int32_t* tokens,
    std::uint32_t rows, std::uint32_t ple_total, float* ple_raw,
    hipStream_t stream);

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_HIP_PLE_GATHER_HPP_
