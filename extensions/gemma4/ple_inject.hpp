#ifndef GUFO_MODELS_GEMMA4_PLE_INJECT_HPP_
#define GUFO_MODELS_GEMMA4_PLE_INJECT_HPP_

#include <cmath>
#include <cstddef>

namespace gufo::models::gemma4 {

/// The gated PLE residual injection (F16-022, PLE_SPEC.md section 5):
/// exactly once per block, AFTER the FFN residual add, as its own
/// residual branch, in this order:
///
///   g = gelu( inp_gate * h )        // [P], h = post-FFN-residual state
///   g = g * ple_in[t][i]            // this block's slice of section 4
///   g = post_norm( proj * g )       // RMSNorm_H, [H]
///   h = h + g
///
/// after which ApplyLayerOutputScale multiplies the whole block output
/// as the block's last operation (PLE_SPEC.md section 6; HF
/// modeling_gemma4.py:1401-1410; llama.cpp gemma4.cpp:399-426). The
/// gate's input and the branch's residual add use the SAME h (HF:1402,
/// 1408; LC:401, 419). The multiply by ple_in happens in P-space,
/// BEFORE proj lifts back to H. There is no second injection (in
/// particular none after the attention residual) in either reference.
///
/// Activation flavour (spec OQ-2, resolved F16-022): HF's
/// gelu_pytorch_tanh and llama.cpp's ggml_gelu are the same tanh
/// approximation -- ggml ggml_gelu_f32 is
/// 0.5f*x*(1+tanhf(sqrt(2/pi)*x*(1+0.044715*x*x)))
/// (ggml/src/ggml-cpu/vec.h:1003-1005, constants at vec.h:998), which
/// is exactly the formula below. The branch therefore uses the tanh
/// form, matching both references.
inline double PleGeluTanh(double x) {
  constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
  return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + 0.044715 * x * x * x)));
}

/// The branch's P-space core: out[i] = gelu_tanh(gate[i]) * ple_slice[i]
/// for i in [0, ple_dim). `gate` is the inp_gate projection of the
/// post-FFN-residual hidden state; `ple_slice` is block i's slice of
/// the per-layer input built once per forward (ple_proj.hpp). The
/// surrounding matmuls (inp_gate, proj) and the RMSNorm_H + residual
/// add live with the executor's own projection machinery; this op pins
/// the activation and the P-space multiply, in that order.
inline void PleGateActivate(const float* gate, const float* ple_slice,
                            std::size_t ple_dim, float* out) {
  for (std::size_t i = 0; i < ple_dim; ++i) {
    out[i] = static_cast<float>(PleGeluTanh(static_cast<double>(gate[i])) *
                                static_cast<double>(ple_slice[i]));
  }
}

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_PLE_INJECT_HPP_
