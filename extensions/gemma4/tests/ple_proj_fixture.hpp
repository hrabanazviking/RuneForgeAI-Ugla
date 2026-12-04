#ifndef GUFO_TESTS_MODELS_GEMMA4_PLE_PROJ_FIXTURE_HPP_
#define GUFO_TESTS_MODELS_GEMMA4_PLE_PROJ_FIXTURE_HPP_

// Shared fixture for the F16-021 PLE projection + norm tests: deterministic
// synthetic inputs at the census shapes and an independent Float64 scalar
// reference of PLE_SPEC.md section 4. The reference consumes the EXACT
// stored inputs (F16 weight values as stored, FP32 activations as given),
// the F16-007 convention: input quantisation is an input property, not
// compute error.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ple_proj.hpp"

namespace ple_proj_test {

using gufo::models::gemma4::PleProjDims;

struct Fixture {
  PleProjDims dims;
  std::size_t rows{0};
  float eps{1e-6F};
  std::vector<float> x0;          // [rows][hidden], in [-1, 1]
  std::vector<_Float16> weights;  // [ple_total][hidden], in [-0.05, 0.05]
  std::vector<float> norm_weight; // [ple_dim], in [0.5, 1.5]
  std::vector<float> ple_raw;     // [rows][ple_total], in [-1, 1]
};

inline float LcgValue(std::uint32_t& state, float lo, float hi) {
  state = state * 1664525U + 1013904223U;
  const float u = static_cast<float>((state >> 8) & 0xFFFF) / 65536.0F;
  return lo + u * (hi - lo);
}

inline Fixture MakeFixture(PleProjDims dims, std::size_t rows,
                           std::uint32_t seed) {
  Fixture f;
  f.dims = dims;
  f.rows = rows;
  const std::size_t total = dims.Total();
  std::uint32_t state = seed;
  f.x0.resize(rows * dims.hidden);
  for (float& v : f.x0) v = LcgValue(state, -1.0F, 1.0F);
  f.weights.resize(total * dims.hidden);
  for (_Float16& v : f.weights) {
    v = static_cast<_Float16>(LcgValue(state, -0.05F, 0.05F));
  }
  f.norm_weight.resize(dims.ple_dim);
  for (float& v : f.norm_weight) v = LcgValue(state, 0.5F, 1.5F);
  f.ple_raw.resize(rows * total);
  for (float& v : f.ple_raw) v = LcgValue(state, -1.0F, 1.0F);
  return f;
}

/// Float64 reference, HF arrangement (PLE_SPEC.md section 4): projection,
/// x H**-0.5, per-slice RMSNorm_P x norm weight, + ple_raw * sqrt(P),
/// all x 2**-0.5.
inline std::vector<float> Reference(const Fixture& f) {
  const std::size_t hidden = f.dims.hidden;
  const std::size_t ple = f.dims.ple_dim;
  const std::size_t total = f.dims.Total();
  std::vector<float> out(f.rows * total);
  const double proj_scale = 1.0 / std::sqrt(static_cast<double>(hidden));
  const double token_scale = std::sqrt(static_cast<double>(ple));
  const double input_scale = 0.70710678118654752440;
  std::vector<double> proj(total);
  for (std::size_t t = 0; t < f.rows; ++t) {
    const float* x = f.x0.data() + t * hidden;
    for (std::size_t o = 0; o < total; ++o) {
      const _Float16* w = f.weights.data() + o * hidden;
      double acc = 0.0;
      for (std::size_t c = 0; c < hidden; ++c) {
        acc += static_cast<double>(static_cast<float>(w[c])) *
               static_cast<double>(x[c]);
      }
      proj[o] = acc * proj_scale;
    }
    for (std::uint32_t layer = 0; layer < f.dims.layers; ++layer) {
      const std::size_t base = static_cast<std::size_t>(layer) * ple;
      double sumsq = 0.0;
      for (std::size_t i = 0; i < ple; ++i) {
        sumsq += proj[base + i] * proj[base + i];
      }
      const double rms =
          1.0 / std::sqrt(sumsq / static_cast<double>(ple) + f.eps);
      for (std::size_t i = 0; i < ple; ++i) {
        const double normed = proj[base + i] * rms * f.norm_weight[i];
        const double raw = f.ple_raw[t * total + base + i];
        out[t * total + base + i] =
            static_cast<float>((normed + raw * token_scale) * input_scale);
      }
    }
  }
  return out;
}

struct Errors {
  double max_abs{0.0};
  double max_rel{0.0};  // over outputs with |ref| >= 1.0 (F16-007 GEMM gate)
  std::size_t rel_count{0};
};

inline Errors Measure(const std::vector<float>& got,
                      const std::vector<float>& ref) {
  Errors e;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d =
        std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    e.max_abs = std::max(e.max_abs, d);
    if (std::fabs(static_cast<double>(ref[i])) >= 1.0) {
      e.max_rel = std::max(e.max_rel, d / std::fabs(static_cast<double>(ref[i])));
      ++e.rel_count;
    }
  }
  return e;
}

}  // namespace ple_proj_test

#endif  // GUFO_TESTS_MODELS_GEMMA4_PLE_PROJ_FIXTURE_HPP_
