#ifndef GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_MODEL_OPS_HPP_
#define GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_MODEL_OPS_HPP_

// Qwen4-35B-A3B's qwen4exp operator table: the family default table
// (qwen4exp_default_ops.hip.hpp) instantiated at this model's Geometry,
// defined by the model's one HIP translation unit (model_ops.hip.cpp).
// Declared here so provider.cpp's HIP wiring can pass it to the shared
// qwen4exp engine runners.

#include "src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp"

namespace gufo::models::qwen4_35b_a3b::rocm {

/// The model's operator table (both entries outlive every runner).
[[nodiscard]] const qwen4exp::rocm::Qwen4expOps& Ops() noexcept;

}  // namespace gufo::models::qwen4_35b_a3b::rocm

#endif  // GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_MODEL_OPS_HPP_
