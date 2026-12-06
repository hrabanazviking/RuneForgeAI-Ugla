#ifndef GUFO_MODELS_GEMMA4_GRAPH_TELEMETRY_HPP_
#define GUFO_MODELS_GEMMA4_GRAPH_TELEMETRY_HPP_

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace gufo::models::gemma4 {

/// Graph-decode telemetry (F16-054): the loud-fallback proof surface
/// for HIP graph capture of the F16 decode step, following the
/// F16-030 PleTelemetry pattern. Every decode-shaped forward the
/// graph path attempts is counted exactly once: as a capture (first
/// sight of a cache/position/logit-shape key), a replay (same key
/// seen again -- the token is data in device memory, so a replay
/// evaluates a new token at the captured position), a recapture
/// (the key moved -- in autoregressive decode the position moves
/// every step, so the bucketed graph is rebuilt), or a fallback to
/// the eager path. A fallback is NEVER silent: it increments
/// `fallbacks`, records its reason here, and prints the reason to
/// stderr the first time each distinct reason fires. The tests
/// assert these counters; a capture failure that degraded to eager
/// in silence -- the house's worst defect class -- fails loudly.
struct GraphTelemetry {
  std::uint64_t attempts{0};    ///< decode-shaped forwards offered
  std::uint64_t captures{0};   ///< graphs captured + instantiated
  std::uint64_t replays{0};    ///< exec-graph launches on a hit key
  std::uint64_t recaptures{0};  ///< captures that replaced a stale key
  std::uint64_t fallbacks{0};   ///< forwards served eager instead
  // F16-109: speculative-verify graph accounting. A verify forward
  // is graph-shaped only inside a fixed-shape bucket: single segment,
  // rows in [2, kMaxGraphStagedTokens] (bucket = exact row count =
  // draft length + 1 + siblings, all frozen in the capture key), no
  // images/hooks/fences/tap. attempts_by_rows[r] counts verify
  // forwards offered at width r; captures/replays/fallbacks split
  // the verify subset of the totals above so a serve hit rate
  // (replays / (captures + replays)) is computable per bucket.
  std::uint64_t verify_attempts{0};
  std::uint64_t verify_captures{0};
  std::uint64_t verify_replays{0};
  std::uint64_t verify_fallbacks{0};
  std::uint64_t verify_attempts_by_rows[17]{};
  std::string last_fallback_reason;
  std::vector<std::string> fallback_reasons_seen;

  void NoteFallback(const std::string& reason) {
    fallbacks += 1;
    last_fallback_reason = reason;
    for (const std::string& seen : fallback_reasons_seen) {
      if (seen == reason) return;
    }
    fallback_reasons_seen.push_back(reason);
    std::fprintf(stderr,
                 "gufo graph-decode: FALLBACK to eager: %s "
                 "(telemetry-counted, never silent)\n",
                 reason.c_str());
  }
};

/// The graph decode path is opt-in per process: GUFO_GRAPH_DECODE=1
/// enables it for every Executor constructed afterwards. Read once
/// per Executor construction (not cached process-wide), so a test
/// can run eager and graph executors side by side in one process.
inline bool GraphDecodeRequested() {
  const char* env = std::getenv("GUFO_GRAPH_DECODE");
  return env != nullptr && env[0] == '1' && env[1] == '\0';
}

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_GRAPH_TELEMETRY_HPP_
