#ifndef GUFO_CACHE_KV_RETENTION_SELECTION_HPP_
#define GUFO_CACHE_KV_RETENTION_SELECTION_HPP_

// Divya R6 -- attention-aware KV retention pilot (SnapKV/H2O class),
// explicitly NOT KV quantisation. Standalone selection layer in
// src/cache/: the home of the R1 eviction policy, the R2 radix store
// and the R3 UMA placement layer (all in gufo_cache), and the module
// whose production cache would consume a retained-position set.
// Nothing in the production KV path calls this yet; the pilot's job
// is the fidelity ladder and an adopt/reject verdict per budget.
//
// Attribution (Divya study 08-ugla-applicability.md S4, R6 line):
// > This slice's attention-aware KV retention pilot tests the compression-fidelity axis of Divya Chukkapalli's (@divya0795) *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion), whose evidence matrix classifies the selection-based compression systems evaluated here.
//
// Original inventors, credited alongside (the Divya credit does not
// replace inventor credit): SnapKV -- Li et al., "SnapKV: LLM Knows
// What You are Looking for Before Generation" (2024), prefill-time
// observation-window scoring with pooled cluster selection; H2O --
// Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative
// Inference of Large Language Models" (2023), cumulative heavy-
// hitter retention; PyramidKV -- Cai et al. (2024), layer-wise
// budgets (named, not piloted here: this pilot grades one aggregated
// score stream, not per-layer streams); attention sinks / rolling
// window -- Xiao et al., StreamingLLM (2023), the sink + recent
// mandatory set every strategy here carries.
//
// Mechanism under test (study S2.2): at prefill time each KV position
// carries an attention score -- the attention mass it received from
// an observation window of late prompt queries, summed over heads
// (SnapKV), or accumulated over decode steps (H2O). A retention
// budget keeps that many positions AT FULL FIDELITY and evicts the
// rest. This is selection of which positions to keep, not shrinking
// stored bytes: the campaign's rejected KV q8_0 road (uniform scalar
// quantisation, -12% to -17% speed with bytes changed, rejected on
// every cell) is a different mechanism and is NOT re-opened here.
//
// Sourced constants (every number carries its source):
//  - Per-token KV costs, MEMORY_BASELINE.md (F16-009, header
//    arithmetic with trace-evidenced dtypes): Zen/qwen3 shape
//    147,456 B/token (36 layers x 8 KV heads x 128 head_dim x 2 B,
//    F16 KV) = 4.50 GiB at 32,768 tokens; SmolLM2/llama shape
//    393,216 B/token (24 x 32 x 64 x 4 B, F32 KV) = 12.0 GiB at
//    32,768 tokens.
//  - Decode attention share at depth 2048, CENSUS_F16_DECODE.md:
//    llama family 50.9%, qwen3 family 58.2% of decode-segment time
//    (attention ~12% at depth 0 on the llama fixture). The speed
//    model below prices retained-fraction savings only on that
//    attention share; it is a model, not a measured GPU number.

#include <cstddef>
#include <span>
#include <vector>

namespace gufo::cache {

inline constexpr double kZenKvBytesPerToken = 147456.0;
inline constexpr double kSmolLm2KvBytesPerToken = 393216.0;
inline constexpr double kLlamaDecodeAttentionShareD2048 = 0.509;
inline constexpr double kQwen3DecodeAttentionShareD2048 = 0.582;

enum class KvRetentionStrategy {
  kSnapKvPooled,   // pooled observation-window scores (SnapKV)
  kH2oCumulative,  // raw cumulative heavy-hitter scores (H2O)
  kUniformStride,  // control: evenly spaced positions
  kRecentOnly,     // control: sliding window (latest positions)
};

struct KvRetentionConfig {
  std::size_t budget = 0;         // total retained positions
  std::size_t sink_tokens = 4;    // leading positions always kept
  std::size_t recent_tokens = 64; // trailing positions always kept
  std::size_t pool_kernel = 5;    // SnapKV pooling width (odd)
};

struct KvRetentionSelection {
  std::vector<std::size_t> retained;  // sorted ascending, size = min(budget, n)
  double retained_score_mass = 0.0;   // sum of scores over retained / total
};

// Selects retained positions from per-position attention scores.
// Scores are non-negative accumulated attention mass per position
// (SnapKV observation-window sums or H2O cumulative sums -- the
// selector is agnostic; the strategy chooses how they are read).
// Sink and recent positions are mandatory while the budget covers
// them; if the budget is smaller than the mandatory set, sinks are
// filled first, then the most recent positions. Ties break toward
// the lower index. Deterministic: same input, same selection.
[[nodiscard]] KvRetentionSelection SelectKvRetention(
    std::span<const double> scores, const KvRetentionConfig& config,
    KvRetentionStrategy strategy);

struct KvFidelity {
  double retained_mass = 0.0;         // oracle weight mass retained
  double relative_output_error = 0.0; // ||retained - oracle|| / ||oracle||
};

// Oracle grading, in the campaign's fidelity discipline: the oracle
// output is the full-KV attention output sum_i w_i * v_i with the
// TRUE weights; the retained output renormalises the same sum over
// the retained set only. Values are row-major n x value_dim.
[[nodiscard]] KvFidelity GradeKvRetention(
    std::span<const double> oracle_weights, std::span<const double> values,
    std::size_t value_dim, std::span<const std::size_t> retained);

// Capacity model: retained positions x per-token KV cost (sources in
// the header comment). Linear in the retained count by construction
// -- selection keeps full-fidelity entries, it does not shrink them.
[[nodiscard]] double KvBytesForRetained(std::size_t retained,
                                          double bytes_per_token);

// Speed model: decode time splits into an attention share that
// scales with the retained fraction and a remainder that does not
// (Amdahl form, census shares above). A model, not a measurement.
[[nodiscard]] double ModelledDecodeSpeedup(double retained_fraction,
                                             double attention_share);

}  // namespace gufo::cache

#endif  // GUFO_CACHE_KV_RETENTION_SELECTION_HPP_
