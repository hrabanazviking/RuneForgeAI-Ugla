// The one HIP translation unit of Qwen4-35B-A3B: it instantiates the
// family kernels at this model's Geometry through the default operator
// table (see qwen4exp_default_ops.hip.hpp).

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
