// F16-021 gate (GPU): the device PLE projection + norm op
// (hip/ple_proj.hpp) against the same independent Float64 reference as
// the CPU gate (tests/ple_proj_fixture.hpp), at the real E4B shapes for
// decode (1 row) and prefill (8 rows), graded against the F16-007 filed
// bounds for F32-accumulated GEMM/GEMV, K = 16384 class (abs <= 1.1e-3,
// rel <= 1.2e-4 over |ref| >= 1.0). Also checks the device op agrees
// with the CPU op and that a row rounds the same alone (decode) and
// inside a batch (prefill) -- the LaunchHalfGemv batch-invariance the
// executor relies on, graded in the A-111 band since F16-049 (the
// LDS-staged dispatch reassociates batch-row accumulation).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
// Local HIP_CHECK (tests/check.hpp style): this test deliberately does
// not pull the host hip_utils header, so it also builds standalone with
// hipcc alone for the F16-021 gate run.
#define HIP_CHECK(call)                                                    do {                                                                       const hipError_t err_ = (call);                                          if (err_ != hipSuccess) {                                                  throw std::runtime_error(std::string("HIP error: ") +                                             hipGetErrorString(err_));                     }                                                                      } while (0)
#include <iostream>
#include <vector>

#include "hip/gemv.hpp"
#include "hip/ple_proj.hpp"
#include "ple_proj.hpp"
#include "tests/check.hpp"
#include "tests/ple_proj_fixture.hpp"

using gemma4_test::Require;
using ple_proj_test::Errors;
using ple_proj_test::Fixture;
using ple_proj_test::MakeFixture;
using ple_proj_test::Measure;
using ple_proj_test::Reference;
namespace g4 = gufo::models::gemma4;
namespace rocm = gufo::models::gemma4::rocm;

namespace {

constexpr double kFiledAbs = 1.1e-3;
constexpr double kFiledRel = 1.2e-4;

template <class T>
T* Device(const T* host, std::size_t n) {
  T* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
  HIP_CHECK(hipMemcpy(ptr, host, n * sizeof(T), hipMemcpyHostToDevice));
  return ptr;
}

std::vector<float> RunGpu(const Fixture& f) {
  const std::size_t total = f.dims.Total();
  float* dx = Device(f.x0.data(), f.x0.size());
  auto* dw = Device(f.weights.data(), f.weights.size());
  float* dn = Device(f.norm_weight.data(), f.norm_weight.size());
  float* dr = Device(f.ple_raw.data(), f.ple_raw.size());
  float* dscratch = nullptr;
  float* dout = nullptr;
  HIP_CHECK(hipMalloc(&dscratch, f.rows * total * sizeof(float)));
  HIP_CHECK(hipMalloc(&dout, f.rows * total * sizeof(float)));
  Require(rocm::PleProjectPerLayerInputs(
              f.dims, dx, dw, dn, dr, f.eps,
              static_cast<std::uint32_t>(f.rows), dscratch, dout, nullptr),
          "device op rejected a supported shape");
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> got(f.rows * total);
  HIP_CHECK(hipMemcpy(got.data(), dout, got.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(dx));
  HIP_CHECK(hipFree(dw));
  HIP_CHECK(hipFree(dn));
  HIP_CHECK(hipFree(dr));
  HIP_CHECK(hipFree(dscratch));
  HIP_CHECK(hipFree(dout));
  return got;
}

void CheckClass(const char* name, std::size_t rows, std::uint32_t seed) {
  const Fixture f = MakeFixture({2560, 256, 42}, rows, seed);
  const std::vector<float> got = RunGpu(f);
  const Errors e = Measure(got, Reference(f));
  std::cout << name << ": rows=" << rows << " max_abs=" << e.max_abs
            << " max_rel=" << e.max_rel << " rel_count=" << e.rel_count
            << '\n';
  Require(e.rel_count > 1000, "rel gate must cover many outputs");
  Require(e.max_abs <= kFiledAbs, "GPU max_abs exceeds the filed bound");
  Require(e.max_rel <= kFiledRel, "GPU max_rel exceeds the filed bound");
  // CPU op agreement (both are F32-accumulated forms of the same spec).
  std::vector<float> cpu(f.rows * f.dims.Total());
  g4::ProjectPerLayerInputs(f.dims, f.x0.data(), f.weights.data(),
                            f.norm_weight.data(), f.ple_raw.data(), f.eps,
                            f.rows, cpu.data());
  const Errors d = Measure(got, cpu);
  std::cout << name << " gpu-vs-cpu: max_abs=" << d.max_abs << '\n';
  Require(d.max_abs <= kFiledAbs, "GPU and CPU ops diverge past the bound");
}

void CheckBatchInvariance() {
  // Row 0 of the 8-row prefill run must agree with the same row run
  // alone as a decode step. F16-049: the projection rides the
  // LDS-staged GEMV dispatch at this shape (10752x2560, rows >= 2),
  // whose accumulation reassociates, so the agreement is graded in
  // the A-111 band (the F16-007 filed bounds above) instead of
  // byte-identically; the measured gap prints below.
  const Fixture batch = MakeFixture({2560, 256, 42}, 8, 4242);
  Fixture single = batch;
  single.rows = 1;
  single.x0.resize(single.dims.hidden);
  single.ple_raw.resize(single.dims.Total());
  const std::vector<float> b = RunGpu(batch);
  const std::vector<float> s = RunGpu(single);
  double max_abs = 0.0;
  double max_rel = 0.0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    const double d = std::fabs(static_cast<double>(b[i]) - s[i]);
    max_abs = std::max(max_abs, d);
    if (std::fabs(static_cast<double>(s[i])) >= 1.0) {
      max_rel = std::max(max_rel, d / std::fabs(static_cast<double>(s[i])));
    }
  }
  std::cout << "batch-invariance: max_abs=" << max_abs
            << " max_rel=" << max_rel << '\n';
  Require(max_abs <= kFiledAbs && max_rel <= kFiledRel,
          "row result depends on the batch it rides in past the A-111 band");
}

void CheckRejection() {
  const Fixture f = MakeFixture({2560, 256, 42}, 1, 7);
  float* dx = Device(f.x0.data(), f.x0.size());
  auto* dw = Device(f.weights.data(), f.weights.size());
  float* dn = Device(f.norm_weight.data(), f.norm_weight.size());
  float* dr = Device(f.ple_raw.data(), f.ple_raw.size());
  float* dscratch = nullptr;
  float* dout = nullptr;
  HIP_CHECK(hipMalloc(&dscratch, f.dims.Total() * sizeof(float)));
  HIP_CHECK(hipMalloc(&dout, f.dims.Total() * sizeof(float)));
  Require(!rocm::PleProjectPerLayerInputs(f.dims, dx, dw, dn, dr, f.eps, 0,
                                          dscratch, dout, nullptr),
          "zero rows must be rejected");
  Require(!rocm::PleProjectPerLayerInputs(
              f.dims, dx, dw, dn, dr, f.eps,
              rocm::kMaxHalfGemvRows + 1, dscratch, dout, nullptr),
          "rows past the small-batch projection must be rejected");
  HIP_CHECK(hipFree(dx));
  HIP_CHECK(hipFree(dw));
  HIP_CHECK(hipFree(dn));
  HIP_CHECK(hipFree(dr));
  HIP_CHECK(hipFree(dscratch));
  HIP_CHECK(hipFree(dout));
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    CheckClass("decode", 1, 12345);
    CheckClass("prefill", 8, 777);
    CheckBatchInvariance();
    CheckRejection();
  });
}
