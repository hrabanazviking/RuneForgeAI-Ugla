#ifndef GUFO_MODELS_GEMMA4_PLE_PROJ_HPP_
#define GUFO_MODELS_GEMMA4_PLE_PROJ_HPP_

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace gufo::models::gemma4 {

/// PLE step 1 (PLE_SPEC.md section 4, F16-016): build the per-layer input
/// `ple_in` once per forward call, before the block loop, from the scaled
/// main embedding `x0` and the gathered per-layer embedding rows `ple_raw`
/// (F16-020's gather). Per token row t and block slice i of width P:
///
///   proj         = per_layer_model_proj * x0[t]        // [L*P], F16 weights
///   proj         = proj * H**-0.5    // per_layer_model_projection_scale
///   proj[i]      = RMSNorm_P(proj[i]) * per_layer_proj_norm.weight
///   ple_in[t][i] = (proj[i] + ple_raw[t][i] * sqrt(P)) * 2**-0.5
///                                        // per_layer_input_scale
///
/// HF order: projection x hidden**-0.5 (modeling_gemma4.py:1685), reshape
/// (1686-1690), per_layer_projection_norm (1691), then
/// (projection + per_layer_inputs) * per_layer_input_scale with
/// per_layer_input_scale = 2.0**-0.5 (1532) at 1696; the token branch's
/// sqrt(P) is embed_tokens_per_layer's embed_scale (1526-1531).
/// llama.cpp folds the same constants differently (gemma4.cpp:537-560);
/// this op uses the HF arrangement literally. The H**-0.5 factor appears
/// exactly once, as the multiply after the matmul: x0 arrives already
/// sqrt(H)-scaled (spec section 3.1) and is NOT divided by sqrt(H) first.
///
/// RMSNorm semantics (spec section 4): computed in float,
/// x * (mean(x^2) + eps)^-0.5, then multiplied by the norm weight; eps is
/// the config rms_norm_eps (1e-6 on the E4B ladder).
///
/// Accumulation: the projection reduction accumulates in FP32 over the
/// exact F16 weight values (engine policy, PRECISION_BOUNDS_GPU.md
/// F16-007: F16 storage, F32 accumulate; pure F16 accumulation is the
/// forbidden path at every K). K = hidden = 2560 on the ladder.
///
/// Shapes: `model_proj` is the census tensor per_layer_model_proj.weight,
/// GGUF ne [2560, 10752] = row-major [ple_total][hidden] (output-major);
/// F16 in all three rungs (PLE_CENSUS.md section 3). `norm_weight` is
/// per_layer_proj_norm.weight [P] F32. `rows` is the number of token rows
/// in this forward call: 1 in decode, the prompt length (or chunk) in
/// prefill; the computation is per-row, so a row's result never depends
/// on the batch it rides in. The no-token-input fallback of HF:1693-1694
/// (normed projection alone) is not implemented: Gufo's text path always
/// has token ids, so ple_raw always exists (spec section 9.2).
struct PleProjDims {
  std::uint32_t hidden{0};    ///< H (2560 on the ladder).
  std::uint32_t ple_dim{0};   ///< P (256 on the ladder).
  std::uint32_t layers{0};    ///< L (42 on the ladder).
  [[nodiscard]] std::size_t Total() const noexcept {
    return static_cast<std::size_t>(ple_dim) * layers;
  }
};

inline void ProjectPerLayerInputs(const PleProjDims& dims, const float* x0,
                                  const _Float16* model_proj,
                                  const float* norm_weight,
                                  const float* ple_raw, float eps,
                                  std::size_t rows, float* ple_in) {
  const std::size_t hidden = dims.hidden;
  const std::size_t ple = dims.ple_dim;
  const std::size_t total = dims.Total();
  const float proj_scale =
      1.0F / std::sqrt(static_cast<float>(hidden));  // H**-0.5
  const float token_scale = std::sqrt(static_cast<float>(ple));  // sqrt(P)
  const float input_scale = 0.70710678118654752440F;             // 2**-0.5
  for (std::size_t t = 0; t < rows; ++t) {
    const float* x = x0 + t * hidden;
    const float* raw = ple_raw + t * total;
    float* out = ple_in + t * total;
    for (std::size_t o = 0; o < total; ++o) {
      const _Float16* w = model_proj + o * hidden;
      float acc = 0.0F;
      for (std::size_t c = 0; c < hidden; ++c) {
        acc += static_cast<float>(w[c]) * x[c];
      }
      out[o] = acc * proj_scale;
    }
    for (std::uint32_t layer = 0; layer < dims.layers; ++layer) {
      float* slice = out + static_cast<std::size_t>(layer) * ple;
      float sumsq = 0.0F;
      for (std::size_t i = 0; i < ple; ++i) {
        sumsq += slice[i] * slice[i];
      }
      const float rms = 1.0F / std::sqrt(sumsq / static_cast<float>(ple) + eps);
      const float* raws = raw + static_cast<std::size_t>(layer) * ple;
      for (std::size_t i = 0; i < ple; ++i) {
        const float normed = slice[i] * rms * norm_weight[i];
        slice[i] = (normed + raws[i] * token_scale) * input_scale;
      }
    }
  }
}

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_PLE_PROJ_HPP_
