// Divya R4 gate: Chunked prefill with decode protection [single-node].
//
// Chunked-prefill scheduling in this slice follows the stall-free serving designs catalogued under the Scheduling pillar of Divya Chukkapalli's (@divya0795) *Distributed LLM Serving* taxonomy (distributed-llm-serving-companion).
//
// Gate: a long prefill (8192 tokens) arrives during steady decode
// (2 streams x 48 tokens) and is scheduled by the production
// sched::Policy, chunked (incremental prefill) vs the unchunked
// OFF control, over the deterministic cost model whose constants
// are sourced in src/sched/mixed_workload.hpp (F16-006 prefill
// census, F16-012 decode baseline). Assertions: chunking bounds
// the steady decoders' P99 inter-token stall to one 512-token unit
// plus a decode round; the OFF control stalls for the whole
// prefill; chunked prefill TTFT stays within 25% of the control;
// single-request baselines do not regress; and every output byte
// of every request is identical to its oracle in BOTH modes --
// chunking must never change results.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/sched/mixed_workload.hpp"
using namespace gufo::sched;
namespace {
int failures{};
void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}
bool Near(double a, double b, double eps = 0.01) {
  return std::fabs(a - b) < eps;
}
void Report(const char* mode, const MixedWorkloadResult& r) {
  std::cout << mode << ": steady TPOT P50=" << Percentile(r.steady_tpot_ms, 0.50)
            << " ms P99=" << Percentile(r.steady_tpot_ms, 0.99)
            << " ms (n=" << r.steady_tpot_ms.size() << ")"
            << " prefill TTFT=" << r.prefill_ttft_ms
            << " ms byte_mismatches=" << r.byte_mismatches
            << " makespan=" << r.makespan_ms << " ms\n";
}
}  // namespace

int main() {
  // Cost constants carry their sources (header): assert them.
  Check(Near(kZenPrefillTokensPerSecond, 1676.84), "Zen prefill t/s (F16-006)");
  Check(Near(kZenDecodeTokensPerSecond, 54.0), "Zen decode t/s (F16-012)");
  const double unit_stall = kPrefillUnitTokens * kPrefillMsPerToken;  // ~305 ms
  const double full_stall = 8192 * kPrefillMsPerToken;                // ~4885 ms

  const MixedWorkloadResult chunked = RunMixedWorkload({.chunked = true});
  const MixedWorkloadResult control = RunMixedWorkload({.chunked = false});
  Report("CHUNKED  ", chunked);
  Report("UNCHUNKED", control);

  // Fidelity: byte-identity against the oracle in both modes, and
  // byte-identity of the two modes against each other.
  Check(chunked.byte_mismatches == 0, "chunked: zero byte mismatches");
  Check(control.byte_mismatches == 0, "unchunked: zero byte mismatches");
  Check(chunked.prefill_checksum == PromptChecksum(8192),
        "chunked: prefill checksum equals whole-run oracle");
  Check(control.prefill_checksum == PromptChecksum(8192),
        "unchunked: prefill checksum equals whole-run oracle");
  Check(chunked.traces.size() == control.traces.size(), "same request count");
  for (std::size_t i = 0; i < chunked.traces.size(); ++i) {
    Check(chunked.traces[i].output == control.traces[i].output,
          "request " + std::to_string(i) + ": outputs identical across modes");
    Check(chunked.traces[i].output.size() ==
              (i < 2 ? std::size_t{48} : std::size_t{16}),
          "request " + std::to_string(i) + ": full output produced");
  }

  // Decode protection: the steady class's tail stall is bounded by
  // one chunked unit in chunked mode, and is the whole prefill in
  // the OFF control.
  const double c99 = Percentile(chunked.steady_tpot_ms, 0.99);
  const double u99 = Percentile(control.steady_tpot_ms, 0.99);
  const double c50 = Percentile(chunked.steady_tpot_ms, 0.50);
  Check(c99 < unit_stall + kDecodeMsPerRound + 1.0,
        "chunked P99 stall within one unit + one decode round");
  Check(c99 < 400.0, "chunked P99 stall < 400 ms");
  Check(u99 > full_stall, "control P99 stall is the whole prefill");
  Check(c99 * 8 < u99, "chunked P99 at least 8x better than control");
  Check(Near(c50, kDecodeMsPerRound),
        "chunked P50 TPOT is the raw decode round (median unimpeded)");

  // Prefill class: chunking costs the prefill some interleaved
  // decode rounds but stays within the stated TTFT bound.
  Check(chunked.prefill_ttft_ms > full_stall, "chunked TTFT beyond raw prefill");
  Check(chunked.prefill_ttft_ms < control.prefill_ttft_ms * 1.25,
        "chunked TTFT within 25% of control");
  Check(Near(control.prefill_ttft_ms, full_stall, 0.5),
        "control TTFT is the uninterrupted prefill");

  // Single-request baselines: no regression from chunking.
  const MixedWorkloadResult alone_on =
      RunMixedWorkload({.chunked = true, .steady_decoders = 0});
  const MixedWorkloadResult alone_off =
      RunMixedWorkload({.chunked = false, .steady_decoders = 0});
  std::cout << "PREFILL ALONE: chunked TTFT=" << alone_on.prefill_ttft_ms
            << " ms unchunked TTFT=" << alone_off.prefill_ttft_ms << " ms\n";
  Check(Near(alone_on.prefill_ttft_ms, alone_off.prefill_ttft_ms),
        "prefill alone: chunking does not change TTFT");
  Check(alone_on.byte_mismatches == 0 && alone_off.byte_mismatches == 0,
        "prefill alone: zero byte mismatches");
  const MixedWorkloadResult decode_alone =
      RunMixedWorkload({.chunked = true, .prefill_tokens = 0});
  Check(Near(Percentile(decode_alone.steady_tpot_ms, 0.50), kDecodeMsPerRound),
        "decode alone: P50 TPOT is the raw decode round");
  Check(Near(Percentile(decode_alone.steady_tpot_ms, 0.99), kDecodeMsPerRound),
        "decode alone: P99 TPOT is the raw decode round");

  if (failures == 0) std::cout << "ALL CHECKS PASSED\n";
  return failures == 0 ? 0 : 1;
}
