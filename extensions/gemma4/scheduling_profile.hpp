#pragma once

#include <algorithm>
#include <cstddef>

#include <gufo/ext/scheduling.hpp>

namespace gufo::models::gemma4 {

// The scheduling profile every Gemma 4 runner declares (F16-039 S1/S2).
// Since API 0.3.20 the host rejects a text runner at load when any field
// is zero, and the fixed 512-token budget for profile-less runners is
// gone. The values are the ones the host gave runners without a profile:
// 512 prompt tokens per pass beside decoders, the pass unsplit (the
// runner has no prefill yield / layered prefill), and decode steps
// between passes batching up to the eight sessions one forward serves.
[[nodiscard]] inline ::gufo::sched::TextSchedulingProfile GemmaSchedulingProfile(
    std::size_t max_context) {
  return ::gufo::sched::TextSchedulingProfile{
      .pass_tokens = std::min<std::size_t>(max_context, 512),
      .max_layer_groups = 1,
      .max_yield_decode_width = 8,
  };
}

}  // namespace gufo::models::gemma4
