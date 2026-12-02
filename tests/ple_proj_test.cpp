// F16-021 gate (CPU): the PLE projection + norm op (ple_proj.hpp,
// PLE_SPEC.md section 4) against an independent Float64 reference over
// the exact stored inputs, at the real E4B shapes for both shape
// classes -- decode (1 token row) and prefill (8 token rows) -- graded
// against the F16-007 GPU filed bounds for F32-accumulated GEMM/GEMV
// (the projection reduction is K = hidden = 2560; the brief grades it
// against the K = 16384 class: abs <= 1.1e-3, rel <= 1.2e-4 over
// |ref| >= 1.0). A miniature case pins the scale placement exactly:
// zero weights isolate the token branch (ple_raw * sqrt(P) * 2**-0.5)
// and zero ple_raw isolates the normed projection branch.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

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

namespace {

constexpr double kFiledAbs = 1.1e-3;  // F16-007 GEMM F32 acc, K=16384 class
constexpr double kFiledRel = 1.2e-4;

void CheckClass(const char* name, std::size_t rows, std::uint32_t seed) {
  const Fixture f = MakeFixture({2560, 256, 42}, rows, seed);
  std::vector<float> got(f.rows * f.dims.Total());
  g4::ProjectPerLayerInputs(f.dims, f.x0.data(), f.weights.data(),
                            f.norm_weight.data(), f.ple_raw.data(), f.eps,
                            f.rows, got.data());
  const Errors e = Measure(got, Reference(f));
  std::cout << name << ": rows=" << rows << " max_abs=" << e.max_abs
            << " max_rel=" << e.max_rel << " rel_count=" << e.rel_count
            << '\n';
  Require(e.rel_count > 1000, "rel gate must cover many outputs");
  Require(e.max_abs <= kFiledAbs, "max_abs exceeds the F16-007 filed bound");
  Require(e.max_rel <= kFiledRel, "max_rel exceeds the F16-007 filed bound");
}


void CheckE2bClass() {
  // F16-032: E2B-class dims (hidden 1536, ple_dim 256, 35 layers,
  // ple_total 8960) through the same projection + norm op, graded
  // against the double reference with the same filed bounds. Guards
  // against any hidden assumption of the E4B reduction K = 2560 or
  // the 42-layer stack.
  const Fixture f = MakeFixture({1536, 256, 35}, 2, 32032);
  std::vector<float> got(f.rows * f.dims.Total());
  g4::ProjectPerLayerInputs(f.dims, f.x0.data(), f.weights.data(),
                            f.norm_weight.data(), f.ple_raw.data(), f.eps,
                            f.rows, got.data());
  const Errors e = Measure(got, Reference(f));
  std::cout << "e2b-class: rows=2 max_abs=" << e.max_abs
            << " max_rel=" << e.max_rel << " rel_count=" << e.rel_count
            << '\n';
  Require(e.rel_count > 1000, "E2B rel gate must cover many outputs");
  Require(e.max_abs <= kFiledAbs, "E2B max_abs exceeds the filed bound");
  Require(e.max_rel <= kFiledRel, "E2B max_rel exceeds the filed bound");
}

void CheckScalePlacement() {
  // Miniature: H=4, P=2, L=2. With zero projection weights the output is
  // exactly the token branch; with zero ple_raw it is the normed
  // projection alone (times 2**-0.5) -- both computed here in double.
  const g4::PleProjDims dims{4, 2, 2};
  const std::vector<float> x0 = {0.25F, -0.5F, 0.75F, 1.0F};
  const std::vector<float> norm_w = {0.5F, 2.0F};
  const std::vector<float> raw = {0.5F, -0.25F, 1.0F, 0.125F};
  const std::vector<_Float16> zero_w(dims.Total() * dims.hidden, static_cast<_Float16>(0.0F));
  std::vector<float> got(dims.Total());
  g4::ProjectPerLayerInputs(dims, x0.data(), zero_w.data(), norm_w.data(),
                            raw.data(), 1e-6F, 1, got.data());
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double want = static_cast<double>(raw[i]) * std::sqrt(2.0) *
                        0.70710678118654752440;
    Require(std::fabs(static_cast<double>(got[i]) - want) < 1e-6,
            "token branch must be ple_raw * sqrt(P) * 2**-0.5");
  }
  // Non-zero weights, zero token branch: full double reference.
  Fixture f = MakeFixture(dims, 1, 99);
  std::fill(f.ple_raw.begin(), f.ple_raw.end(), 0.0F);
  std::vector<float> got2(f.dims.Total());
  g4::ProjectPerLayerInputs(f.dims, f.x0.data(), f.weights.data(),
                            f.norm_weight.data(), f.ple_raw.data(), f.eps, 1,
                            got2.data());
  const Errors e = Measure(got2, Reference(f));
  std::cout << "miniature: max_abs=" << e.max_abs << '\n';
  Require(e.max_abs < 1e-5, "miniature normed-projection branch diverges");
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    CheckScalePlacement();
    CheckE2bClass();
    CheckClass("decode", 1, 12345);
    CheckClass("prefill", 8, 777);
  });
}
