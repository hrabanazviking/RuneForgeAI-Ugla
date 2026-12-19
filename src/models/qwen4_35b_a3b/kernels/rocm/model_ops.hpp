#ifndef GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_MODEL_OPS_HPP_
#define GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_MODEL_OPS_HPP_

// Qwen4-35B-A3B's qwen4exp operator table: the family defaults at this
// model's Geometry (qwen4exp::kQwen4_35B_A3BGeometry), instantiated by
// the model's one HIP translation unit (model_ops.hip.cpp). The pattern
// is the one documented in
// src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp.

#include "src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp"

namespace gufo::models::qwen4_35b_a3b::rocm {

/// The model's operator table. The table outlives every runner.
[[nodiscard]] const qwen4exp::rocm::Qwen4expOps& Ops() noexcept;

}  // namespace gufo::models::qwen4_35b_a3b::rocm

#endif  // GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_MODEL_OPS_HPP_
