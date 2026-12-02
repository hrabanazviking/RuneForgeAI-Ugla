// Device PLE injection core (PLE_SPEC.md section 5): see
// hip/ple_inject.hpp. One workgroup per token row, ple_dim threads.
#include "hip/ple_inject.hpp"

#include <cmath>
#include <cstdint>

namespace gufo::models::gemma4::rocm {
namespace {

__device__ float PleGeluTanhF(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654F;
  return 0.5F * x * (1.0F + tanhf(kSqrt2OverPi * x * (1.0F + 0.044715F * x * x)));
}

__global__ void PleGateActivateKernel(const float* __restrict__ gate,
                                      const float* __restrict__ ple_in,
                                      std::uint32_t layer,
                                      std::uint32_t layers,
                                      std::uint32_t ple_dim, float* out) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t j = threadIdx.x;
  if (j >= ple_dim) return;
  const std::size_t g = static_cast<std::size_t>(row) * ple_dim + j;
  const std::size_t p =
      (static_cast<std::size_t>(row) * layers + layer) * ple_dim + j;
  out[g] = PleGeluTanhF(gate[g]) * ple_in[p];
}

}  // namespace

bool PleGateActivate(const float* gate, const float* ple_in,
                     std::uint32_t layer, std::uint32_t layers,
                     std::uint32_t ple_dim, std::uint32_t rows, float* out,
                     hipStream_t stream) {
  if (gate == nullptr || ple_in == nullptr || out == nullptr || rows == 0 ||
      ple_dim == 0 || ple_dim > 1024 || layers == 0 || layer >= layers) {
    return false;
  }
  PleGateActivateKernel<<<rows, ple_dim, 0, stream>>>(gate, ple_in, layer,
                                                      layers, ple_dim, out);
  return true;
}

}  // namespace gufo::models::gemma4::rocm
