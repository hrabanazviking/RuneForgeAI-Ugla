#ifndef GUFO_SCHED_MIXED_WORKLOAD_HPP_
#define GUFO_SCHED_MIXED_WORKLOAD_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/sched/policy.hpp"

namespace gufo::sched {
// Divya R4: Chunked prefill with decode protection [single-node].
//
// Chunked-prefill scheduling in this slice follows the stall-free serving designs catalogued under the Scheduling pillar of Divya Chukkapalli's (@divya0795) *Distributed LLM Serving* taxonomy (distributed-llm-serving-companion).
//
// Original inventor system credited as well: chunked prefill with
// stall-free batching is Sarathi-Serve's design (Agrawal et al.),
// catalogued under that Scheduling pillar. Divya credit does not
// replace inventor credit.
//
// What already exists on this base (verified by inspection, stated
// plainly so this slice covers only the uncovered part):
//  * The production Policy in this folder already implements the
//    Sarathi pattern: incremental prefill in kPrefillUnitTokens
//    (512-token) units, profile pass widths beside decoders, and
//    layer-group splitting with a decode round between groups sized
//    to kTargetDecoderWait (250 ms). tests/sched/policy_test.cpp
//    pins those decisions unit by unit.
//  * F16-095 already swept the chunk width on real GPU hardware for
//    the gemma4 line (one decoding stream + one 4096-token prefill,
//    E4B Q4_K_M, gfx1151) and tuned its profile pass to 256 tokens:
//    prefill beside decoders at 2478 tok/s, decode-step regression
//    +2.6%/+3.2% vs decode-alone, inside its 5% gate.
// What neither covers, and what this slice builds: a deterministic
// mixed-workload GATE over the production Policy that reports
// per-class latency (P50/P99 decode inter-token stall and prefill
// TTFT) for a long prefill arriving during steady decode, chunked
// vs the unchunked OFF control, with every request's output graded
// byte for byte against its oracle and single-request baselines
// checked for regression. Scheduling must never change results:
// any byte difference, in either mode, is a defect.
//
// Cost model -- every constant carries its campaign source:
//  * Prefill rate: Zen (qwen3 family) profiled prefill pp2048 =
//    1676.84 tok/s (F16-006 prefill census, CENSUS_F16_PREFILL.md;
//    F16-012's table cross-checks F16-006 within 1.6% on Zen). The
//    fixture's 8192-token prefill is priced at this per-token rate
//    for both modes, so the ONLY difference between modes is the
//    chunking itself.
//  * Decode rate: Zen tg128 at depth 0 clusters at 52-56 tok/s
//    (F16-012 baseline table, BASELINE_TABLE.md); the model uses
//    the 54 tok/s midpoint, stated, not hidden. One batched decode
//    round costs one token time at that rate.
//  * Chunk geometry: the production unit (512 tokens) and the
//    production 250 ms decoder-wait target, via Policy itself --
//    the gate drives the real Policy class with a PrefillRate
//    calibrated from the same constants, it does not re-implement
//    the scheduling decisions.
//
// Fidelity: each request's tokens are produced by a per-request
// incremental state machine advanced only by that request's own
// decode steps, and the prefill checksum is accumulated chunk by
// chunk over the prompt in arrival order. Both are compared
// against independently computed whole-run oracles; a scheduling
// interleave that disturbed either would surface as a byte
// mismatch or a checksum difference, and the gate fails on both.
inline constexpr double kZenPrefillTokensPerSecond = 1676.84;  // F16-006
inline constexpr double kZenDecodeTokensPerSecond = 54.0;  // F16-012 mid
inline constexpr double kPrefillMsPerToken =
    1000.0 / kZenPrefillTokensPerSecond;
inline constexpr double kDecodeMsPerRound =
    1000.0 / kZenDecodeTokensPerSecond;

// Whole-run oracles, computed independently of any scheduling.
std::uint64_t OracleToken(std::uint64_t request_seed, std::size_t index);
std::uint64_t PromptChecksum(std::size_t tokens);

struct MixedWorkloadConfig {
  bool chunked{true};  // false = the unchunked OFF control
  TextSchedulingProfile profile{.pass_tokens = kPrefillUnitTokens,
                                .max_layer_groups = 8,
                                .max_yield_decode_width = 8};
  std::size_t unit_tokens{kPrefillUnitTokens};
  std::size_t steady_decoders{2};
  std::size_t warmup_tokens{8};   // per steady decoder, before arrival
  std::size_t decode_tokens{48};  // per steady decoder, total
  std::size_t prefill_tokens{8192};
  std::size_t prefill_output_tokens{16};
  double prefill_ms_per_token{kPrefillMsPerToken};
  double decode_ms_per_round{kDecodeMsPerRound};
};

struct RequestTrace {
  std::uint64_t seed{};
  std::vector<std::uint64_t> output;         // tokens in produced order
  std::vector<double> completion_ms;         // per-token completion times
};

struct MixedWorkloadResult {
  double arrival_ms{};
  double prefill_ttft_ms{};  // arrival -> prefill complete
  std::uint64_t prefill_checksum{};
  std::size_t byte_mismatches{};
  // Post-arrival inter-token intervals of the steady decoders only:
  // the decode class whose stall this slice exists to bound.
  std::vector<double> steady_tpot_ms;
  // Traces: the steady decoders first, the prefill request last.
  std::vector<RequestTrace> traces;
  double makespan_ms{};
};

// Runs the fixture to completion under the production Policy.
// Throws std::runtime_error if the schedule does not converge.
MixedWorkloadResult RunMixedWorkload(const MixedWorkloadConfig& config);

// Nearest-rank percentile (q in [0,1]); sorts a copy of the samples.
double Percentile(std::vector<double> samples, double q);
}  // namespace gufo::sched
#endif
