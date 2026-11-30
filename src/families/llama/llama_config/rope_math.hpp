#ifndef GUFO_FAMILIES_LLAMA_LLAMA_CONFIG_ROPE_MATH_HPP_
#define GUFO_FAMILIES_LLAMA_LLAMA_CONFIG_ROPE_MATH_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "src/families/llama/llama_config/llama_config.hpp"

namespace gufo::models::llama {

/// RoPE scaling mathematics for one admitted file, derived entirely
/// from its LlamaConfig facts (rule M-1) and mirroring the reference
/// implementation (ggml's rope + llama.cpp's context wiring) exactly:
///
/// - No scaling in the file: plain RoPE (freq_scale 1, ext_factor 0,
///   attn_factor 1) -- the llama path, bit-identical in form to F3's.
/// - YaRN: freq_scale = 1/factor; ext_factor = 1 (llama.cpp's yarn
///   default); attn_factor from the context wiring: with a non-zero
///   yarn_log_multiplier, get_mscale(factor, 1) /
///   get_mscale(factor, log_mul), else get_mscale(factor, 1), where
///   get_mscale(s, m) = s <= 1 ? 1 : 0.1*m*log(s) + 1 -- and then,
///   because ext_factor != 0, multiplied by 1/(1 + 0.1*log(factor))
///   (the ggml cancellation the reference applies). Per pair, ggml's
///   rope_yarn then forms theta = interp*(1-ramp) + extrap*ramp with
///   ramp from the yarn correction dims (truncate form, as the
///   reference's rope op carries it), and scales cos/sin by
///   attn_factor * (1 + 0.1*log(1/freq_scale)).
/// - Attention temperature (mistral3): Q is scaled per query
///   position by log(floor(pos / orig_ctx) + 1) * temp_scale + 1
///   (llama.cpp llm_graph_input_attn_temp, log form; exactly 1.0 for
///   pos < orig_ctx, and 1.0 everywhere when the file has no scale).
struct LlamaRopeMath {
  bool yarn{false};
  double freq_scale{1.0};
  double ext_factor{0.0};
  double attn_factor{1.0};
  double corr_low{0.0};   ///< yarn correction dims (pair-index space)
  double corr_high{0.0};
  float attn_temp_scale{0.0F};
  std::uint32_t attn_temp_floor{0};

  static LlamaRopeMath FromConfig(const LlamaConfig& cfg) {
    LlamaRopeMath m;
    m.attn_temp_scale = cfg.attn_temperature_scale;
    m.attn_temp_floor = cfg.rope_original_context;
    if (cfg.rope_scaling_type != "yarn") return m;
    m.yarn = true;
    const double factor = static_cast<double>(cfg.rope_scaling_factor);
    m.freq_scale = 1.0 / factor;
    m.ext_factor = 1.0;
    const auto get_mscale = [](double scale, double mscale) {
      return scale <= 1.0 ? 1.0 : 0.1 * mscale * std::log(scale) + 1.0;
    };
    double attn = (cfg.yarn_log_multiplier != 0.0F)
                      ? get_mscale(factor, 1.0) /
                            get_mscale(factor,
                                       static_cast<double>(cfg.yarn_log_multiplier))
                      : get_mscale(factor, 1.0);
    attn *= 1.0 / (1.0 + 0.1 * std::log(factor));
    m.attn_factor = attn;
    // ggml_rope_yarn_corr_dims with truncate=true (the reference
    // rope op's carried flag): start = corr_dim(beta_fast),
    // end = corr_dim(beta_slow), floored/ceiled, clamped to
    // [0, n_dims - 1].
    const double n_dims = static_cast<double>(cfg.rotary_dim);
    const double base = static_cast<double>(cfg.rope_theta);
    const double orig = static_cast<double>(cfg.rope_original_context);
    const auto corr_dim = [&](double n_rot) {
      return n_dims * std::log(orig / (n_rot * 2.0 * 3.14159265358979323846)) /
             (2.0 * std::log(base));
    };
    const double start = corr_dim(static_cast<double>(cfg.yarn_beta_fast));
    const double end = corr_dim(static_cast<double>(cfg.yarn_beta_slow));
    m.corr_low = std::max(0.0, std::floor(start));
    m.corr_high = std::min(n_dims - 1.0, std::ceil(end));
    return m;
  }

  /// cos/sin for pair `pair` (of rotary_dim/2) at position `pos`,
  /// theta from the file's base. Mirrors ggml rope_yarn + the
  /// interleaved rotate (the family's proven pairing, F3).
  void PairCosSin(std::uint32_t pair, std::uint32_t rotary_dim, double theta,
                  std::uint32_t pos, float* cos_out, float* sin_out) const {
    const double freq = std::pow(theta, -2.0 * static_cast<double>(pair) /
                                            static_cast<double>(rotary_dim));
    const double theta_extrap = static_cast<double>(pos) * freq;
    double ang = theta_extrap;
    double mscale = attn_factor;
    if (yarn) {
      const double theta_interp = freq_scale * theta_extrap;
      const double y = (static_cast<double>(pair) - corr_low) /
                       std::max(0.001, corr_high - corr_low);
      const double ramp_mix =
          (1.0 - std::min(1.0, std::max(0.0, y))) * ext_factor;
      ang = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
      if (ext_factor != 0.0) mscale *= 1.0 + 0.1 * std::log(1.0 / freq_scale);
    }
    *cos_out = static_cast<float>(std::cos(ang) * mscale);
    *sin_out = static_cast<float>(std::sin(ang) * mscale);
  }

  /// Per-position Q multiplier of the attention-temperature tuning;
  /// 1.0 when the file carries no scale.
  [[nodiscard]] float AttnTempScale(std::uint32_t pos) const {
    if (attn_temp_scale == 0.0F || attn_temp_floor == 0) return 1.0F;
    const double band =
        std::floor(static_cast<double>(pos) / static_cast<double>(attn_temp_floor));
    return static_cast<float>(std::log(band + 1.0) *
                                  static_cast<double>(attn_temp_scale) +
                              1.0);
  }
};

}  // namespace gufo::models::llama

#endif  // GUFO_FAMILIES_LLAMA_LLAMA_CONFIG_ROPE_MATH_HPP_
