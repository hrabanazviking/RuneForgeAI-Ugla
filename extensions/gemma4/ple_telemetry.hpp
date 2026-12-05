#ifndef GUFO_MODELS_GEMMA4_PLE_TELEMETRY_HPP_
#define GUFO_MODELS_GEMMA4_PLE_TELEMETRY_HPP_

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace gufo::models::gemma4 {

/// PLE telemetry counters (F16-030): the silent-skip audit's proof
/// surface. Every PLE forward counts its gathers (one per token row),
/// its per-layer-input projections (batched vs chunked fallback, so
/// the F16-024 fallback is observable, never silent), and its gated
/// residual injections per layer. On a correct PLE forward every
/// layer's injection count equals the number of token rows the
/// process has forwarded: exactly L injections per token. The tests
/// assert that equality; a path that skips an injection -- the
/// house's worst defect class -- fails the suite loudly instead of
/// degrading the output in silence.
struct PleTelemetry {
  std::uint64_t forwards{0};
  std::uint64_t token_rows{0};
  std::uint64_t gathers{0};              ///< one per token row
  std::uint64_t projections_batched{0};  ///< forwards on the batched road
  std::uint64_t projections_chunked{0};  ///< forwards on the chunked road
  std::uint64_t projections_fused{0};    ///< wide forwards on the F16-096 fused-gather road (also counted in projections_batched)
  std::uint64_t projections_cpu{0};      ///< reference-path projections
  std::vector<std::uint64_t> injections_per_layer;

  void Init(std::uint32_t layers) {
    if (injections_per_layer.size() != layers) {
      injections_per_layer.assign(layers, 0);
    }
  }
  void CountInjection(std::uint32_t layer, std::uint64_t rows) {
    if (layer < injections_per_layer.size()) {
      injections_per_layer[layer] += rows;
    }
  }
  [[nodiscard]] std::uint64_t TotalInjections() const noexcept {
    std::uint64_t total = 0;
    for (std::uint64_t v : injections_per_layer) total += v;
    return total;
  }
  /// True iff every layer injected exactly once per forwarded token
  /// row (vacuously true before any forward / without PLE).
  [[nodiscard]] bool Balanced() const noexcept {
    for (std::uint64_t v : injections_per_layer) {
      if (v != token_rows) return false;
    }
    return gathers == token_rows || token_rows == 0;
  }
};

/// TEST-ONLY sabotage switch (F16-030 gate a): the environment
/// variable GUFO_PLE_DISABLE_LAYERS holds a comma-separated list of
/// layer indices whose PLE injection is deliberately skipped (and
/// therefore not counted). It exists so the suite can prove that a
/// skipped injection is caught loudly by the telemetry assertions;
/// it is never set in production. Parsed once per process.
inline const std::vector<char>& PleDisabledLayers(std::uint32_t layers) {
  static std::vector<char> disabled;
  static std::uint32_t sized_for = 0;
  if (sized_for != layers) {
    sized_for = layers;
    disabled.assign(layers, 0);
    const char* env = std::getenv("GUFO_PLE_DISABLE_LAYERS");
    if (env != nullptr) {
      const std::string list(env);
      std::size_t at = 0;
      while (at <= list.size()) {
        const std::size_t comma = list.find(',', at);
        const std::string item =
            list.substr(at, comma == std::string::npos ? comma : comma - at);
        if (!item.empty()) {
          const unsigned long idx = std::strtoul(item.c_str(), nullptr, 10);
          if (idx < layers) disabled[static_cast<std::size_t>(idx)] = 1;
        }
        if (comma == std::string::npos) break;
        at = comma + 1;
      }
    }
  }
  return disabled;
}

inline bool PleLayerDisabled(std::uint32_t layer, std::uint32_t layers) {
  const std::vector<char>& d = PleDisabledLayers(layers);
  return layer < d.size() && d[layer] != 0;
}

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_PLE_TELEMETRY_HPP_
