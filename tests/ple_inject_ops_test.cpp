// F16-022 gate (GPU): the device PLE gate-activate op
// (hip/ple_inject.hpp) against the CPU op (ple_inject.hpp) at the real
// E4B slice shape (P = 256), decode (1 row) and prefill (8 rows).
// The device gelu is the float tanh form, the CPU op the double form;
// agreement must sit far inside the F16-007 filed band (abs <= 1.1e-3).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define HIP_CHECK(call)                                                     \
  do {                                                                      \
    const hipError_t err_ = (call);                                         \
    if (err_ != hipSuccess) {                                               \
      throw std::runtime_error(std::string("HIP error: ") +                 \
                               hipGetErrorString(err_));                    \
    }                                                                       \
  } while (0)

#include "hip/ple_inject.hpp"
#include "ple_inject.hpp"
#include "tests/check.hpp"

using gemma4_test::Require;
using gemma4_test::Run;
namespace g4 = gufo::models::gemma4;
namespace rocm = gufo::models::gemma4::rocm;

namespace {

std::vector<float> Values(std::size_t n, std::uint32_t seed) {
  std::vector<float> v(n);
  std::uint32_t state = seed;
  for (std::size_t i = 0; i < n; ++i) {
    state = state * 1664525U + 1013904223U;
    v[i] = static_cast<float>((state >> 8) & 0xFFFF) / 65536.0F - 0.5F;
  }
  return v;
}

template <class T>
T* Device(const T* host, std::size_t n) {
  T* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
  HIP_CHECK(hipMemcpy(ptr, host, n * sizeof(T), hipMemcpyHostToDevice));
  return ptr;
}

void CheckRows(std::uint32_t rows) {
  constexpr std::uint32_t kP = 256;
  constexpr std::uint32_t kL = 42;
  constexpr std::uint32_t kLayer = 17;
  const std::vector<float> gate = Values(rows * kP, 5);
  const std::vector<float> ple_in = Values(rows * kL * kP, 6);
  std::vector<float> want(rows * kP);
  for (std::uint32_t r = 0; r < rows; ++r) {
    g4::PleGateActivate(gate.data() + r * kP,
                        ple_in.data() + (r * kL + kLayer) * kP, kP,
                        want.data() + r * kP);
  }
  float* dg = Device(gate.data(), gate.size());
  float* dp = Device(ple_in.data(), ple_in.size());
  float* dout = nullptr;
  HIP_CHECK(hipMalloc(&dout, rows * kP * sizeof(float)));
  Require(rocm::PleGateActivate(dg, dp, kLayer, kL, kP, rows, dout, nullptr),
          "device op rejected");
  std::vector<float> got(rows * kP);
  HIP_CHECK(hipMemcpy(got.data(), dout, got.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  double max_abs = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    max_abs = std::max(max_abs, std::fabs(
        static_cast<double>(got[i]) - static_cast<double>(want[i])));
  }
  std::cout << "rows=" << rows << " max_abs=" << max_abs << '\n';
  Require(max_abs <= 1e-5, "device/CPU gate-activate mismatch");
  Require(!rocm::PleGateActivate(dg, dp, kL, kL, kP, rows, dout, nullptr),
          "out-of-range layer must be rejected");
  HIP_CHECK(hipFree(dg));
  HIP_CHECK(hipFree(dp));
  HIP_CHECK(hipFree(dout));
}

}  // namespace

int main() {
  return Run([] {
    CheckRows(1);
    CheckRows(8);
  });
}
