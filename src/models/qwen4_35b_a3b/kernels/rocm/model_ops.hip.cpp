// Qwen4-35B-A3B's one HIP translation unit: instantiates the qwen4exp
// family's default operator table at this model's Geometry
// (kQwen4_35B_A3BGeometry), per the pattern documented in
// qwen4exp_ops.hpp and proven by tests/families/qwen/qwen4exp/
// qwen4exp_test_ops.hip.cpp.

#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"

#include "src/families/qwen/qwen4exp_kernels/qwen4exp_default_ops.hip.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4_35b_a3b::rocm {

const qwen4exp::rocm::Qwen4expOps& Ops() noexcept {
  static constexpr qwen4exp::rocm::Qwen4expOps kOps =
      qwen4exp::rocm::DefaultOps<qwen4exp::kQwen4_35B_A3BGeometry>();
  return kOps;
}

}  // namespace gufo::models::qwen4_35b_a3b::rocm
