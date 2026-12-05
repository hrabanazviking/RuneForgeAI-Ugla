#pragma once

#include <algorithm>
#include <cstddef>

#include <gufo/ext/scheduling.hpp>

namespace gufo::models::gemma4 {

// The scheduling profile every Gemma 4 runner declares (F16-039 S1/S2).
// Since API 0.3.20 the host rejects a text runner at load when any field
// is zero, and the fixed 512-token budget for profile-less runners is
// gone. The pass width started as the one the host gave runners without
// a profile; F16-095 swept it under mixed load (one decoding stream +
// one 4096-token prefill, E4B Q4_K_M on gfx1151) and tuned it to 256:
// at 256 the decode step's own latency regresses +2.6%/+3.2% vs
// decode-alone (the largest swept size inside the 5% gate; 512 measured
// +4.0%..+7.8%), the decoder's mean wait beside the prefill halves vs 512
// (~130 ms vs ~227 ms mean round latency), and prefill throughput
// keeps 2478 of 512's 2597 tok/s. The pass runs unsplit (the runner has
// no prefill yield / layered prefill), and decode steps between passes
// batch up to the eight sessions one forward serves.
[[nodiscard]] inline ::gufo::sched::TextSchedulingProfile GemmaSchedulingProfile(
    std::size_t max_context) {
  return ::gufo::sched::TextSchedulingProfile{
      .pass_tokens = std::min<std::size_t>(max_context, 256),
      .max_layer_groups = 1,
      .max_yield_decode_width = 8,
  };
}

}  // namespace gufo::models::gemma4
