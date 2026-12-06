#ifndef GUFO_MODELS_GEMMA4_KERNELS_ROCM_LOGPARTITION_HPP_
#define GUFO_MODELS_GEMMA4_KERNELS_ROCM_LOGPARTITION_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::gemma4::rocm {

/// F16-116: a row's log-partition flag bit set when the row carries a NaN
/// or +Inf logit (sampling::CollectLogprobs throws on those).
inline constexpr std::uint32_t kLogPartitionNonFinite = 1U;
/// Set when the row has no finite logit at all (CollectLogprobs throws).
inline constexpr std::uint32_t kLogPartitionNoFinite = 2U;

/// Per logit row r of [rows][vocab]: out[r] = max + log(sum(exp(x - max)))
/// over the row's finite logits, accumulated in double with a fixed
/// block-tree order (deterministic run to run), and flags[r] the
/// kLogPartition* bits above. -Inf logits contribute exp(-inf) = 0, as in
/// the host reference. This is the whole of CollectLogprobs that needs
/// the full row: with out[r] and the row's top candidates (LogitCandidates)
/// the host rebuilds the exact selected/top logprobs from at most
/// 8 + 768 bytes per row instead of the 1 MiB full-row copy.
/// Requires vocab % 4 == 0.
void LogitLogPartition(const float* logits, std::uint32_t rows,
                       std::uint32_t vocab, double* out,
                       std::uint32_t* flags, hipStream_t stream);

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_KERNELS_ROCM_LOGPARTITION_HPP_
