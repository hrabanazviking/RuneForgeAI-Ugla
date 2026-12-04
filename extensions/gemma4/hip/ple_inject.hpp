#ifndef GUFO_MODELS_GEMMA4_HIP_PLE_INJECT_HPP_
#define GUFO_MODELS_GEMMA4_HIP_PLE_INJECT_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::gemma4::rocm {

/// Device form of PleGateActivate (ple_inject.hpp, PLE_SPEC.md
/// section 5): out[t][j] = gelu_tanh(gate[t][j]) * ple_in[t][layer][j],
/// the P-space core of the gated residual injection. `gate` is the
/// inp_gate projection of the post-FFN-residual hidden state
/// ([rows][ple_dim] FP32, produced by the executor's projection
/// machinery); `ple_in` is the device per-layer input ([rows][layers]
/// [ple_dim], hip/ple_proj.hpp); the result feeds the executor's proj
/// projection, whose output is RMSNormed by ple_post_norm and added to
/// the hidden state BEFORE the layer output scale -- inside the FFN
/// finish kernels, at the insertion point named by F16-019 section 4.
/// The device gelu is ggml's float tanh form (ggml-cpu/vec.h:1004),
/// the same approximation as HF gelu_pytorch_tanh (spec OQ-2,
/// resolved in ple_inject.hpp). Returns false without launching on a
/// zero dimension or row count.
[[nodiscard]] bool PleGateActivate(const float* gate, const float* ple_in,
                                   std::uint32_t layer, std::uint32_t layers,
                                   std::uint32_t ple_dim, std::uint32_t rows,
                                   float* out, hipStream_t stream);

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_HIP_PLE_INJECT_HPP_
