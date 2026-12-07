#pragma once

// F16-122: opt-in load-phase profiling. Set GUFO_LOAD_PROFILE=1 to print
// one [loadprof] line per load phase to stderr; unset, the timers cost one
// cached getenv check per phase. Load path only; no numerics are touched.

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace gufo::models::gemma4::loadprof {

inline bool Enabled() {
  static const bool on = std::getenv("GUFO_LOAD_PROFILE") != nullptr;
  return on;
}

inline std::chrono::steady_clock::time_point Now() {
  return std::chrono::steady_clock::now();
}

inline void Mark(const char* phase,
                 std::chrono::steady_clock::time_point since) {
  if (!Enabled()) {
    return;
  }
  const double seconds =
      std::chrono::duration<double>(Now() - since).count();
  std::fprintf(stderr, "[loadprof] %s: %.3f s\n", phase, seconds);
  std::fflush(stderr);
}

}  // namespace gufo::models::gemma4::loadprof
