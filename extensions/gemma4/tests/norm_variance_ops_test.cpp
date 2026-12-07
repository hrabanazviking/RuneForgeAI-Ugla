// F16-132 gate (GPU): adversarial-scale norm tests. Every norm in the
// extension computes its variance / mean-of-squares in FP32 (audit:
// docs/internal/NORM_VARIANCE.md). These tests prove it at the scale
// where an FP16 variance dies: activations x100, pattern peaks ~300,
// whose squares (~9e4) exceed the FP16 maximum 65,504 -- an FP16
// sum-of-squares would overflow to inf and the normed outputs would
// come back NaN or zero. Each check grades against an FP64 reference
// and asserts finiteness; the host side first asserts the premise
// (the squares really do overflow FP16), so the test cannot silently
// stop being adversarial.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <gufo/ext/experimental/hip_utils.hpp>

#include "hip/kernels.hpp"
#include "hip/ple_proj.hpp"
#include "ple_proj.hpp"
#include "tests/check.hpp"
#include "tests/ple_proj_fixture.hpp"

namespace k = gufo::models::gemma4::rocm;
using gemma4_test::Require;

namespace {

template <class T>
T* Device(const std::vector<T>& host) {
  T* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, host.size() * sizeof(T) + 16));
  HIP_CHECK(hipMemcpy(ptr, host.data(), host.size() * sizeof(T),
                      hipMemcpyHostToDevice));
  return ptr;
}

template <class T>
std::vector<T> Host(const T* ptr, std::size_t n) {
  std::vector<T> out(n);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(out.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
  return out;
}

float FromHalf(std::uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

/// Deterministic row pattern in [-3, 3]; at x100 the peaks are ~300
/// and their squares ~9e4 > 65,504 (the FP16 maximum).
std::vector<float> Pattern(std::size_t n, float scale) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) {
    v[i] = scale * (3.0F * std::sin(static_cast<float>(i) * 0.37F) +
                    1.5F * std::cos(static_cast<float>(i) * 1.13F));
  }
  return v;
}

void RequirePremise(const std::vector<float>& v, const char* name) {
  float peak = 0.0F;
  for (float x : v) peak = std::max(peak, std::fabs(x));
  const _Float16 sq = static_cast<_Float16>(peak * peak);
  Require(!std::isfinite(static_cast<float>(sq)),
          std::string(name) + ": premise lost -- peak square fits FP16");
}

std::vector<double> RmsNormRef(const float* x, const float* w, std::size_t n,
                               double eps) {
  double ss = 0.0;
  for (std::size_t i = 0; i < n; ++i) ss += double{x[i]} * x[i];
  const double r = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
  std::vector<double> y(n);
  for (std::size_t i = 0; i < n; ++i)
    y[i] = x[i] * r * (w ? w[i] : 1.0);
  return y;
}

double WorstErr(const std::vector<float>& got,
                const std::vector<double>& want, const char* name) {
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    Require(std::isfinite(got[i]),
            std::string(name) + ": non-finite output at x100");
    worst = std::max(worst, std::fabs(got[i] - want[i]) /
                                std::max(1.0, std::fabs(want[i])));
  }
  return worst;
}

void CheckPlainAndScale(std::mt19937& rng) {
  constexpr std::uint32_t kRows = 3, kDim = 2560;
  constexpr float kEps = 1e-6F;
  auto x = Pattern(std::size_t{kRows} * kDim, 100.0F);
  RequirePremise(x, "RmsNorm");
  std::vector<float> w(kDim);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (float& v : w) v = 1.0F + 0.25F * normal(rng);
  float* dx = Device(x);
  float* dw = Device(w);
  float* dy = nullptr;
  HIP_CHECK(hipMalloc(&dy, x.size() * sizeof(float)));
  k::RmsNorm(dx, dw, dy, kRows, kDim, kEps, nullptr);
  const auto got = Host(dy, x.size());
  double worst = 0.0;
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const auto want = RmsNormRef(&x[r * kDim], w.data(), kDim, kEps);
    worst = std::max(worst,
                     WorstErr(std::vector<float>(got.begin() + r * kDim, got.begin() + (r + 1) * kDim),
                              want, "RmsNorm"));
  }
  Require(worst < 2e-5, "RmsNorm x100 error " + std::to_string(worst));
  // ScaleRmsNorm: x *= scale in place, then the same norm.
  auto xs = x;
  float* dxs = Device(xs);
  float* dh = nullptr;
  HIP_CHECK(hipMalloc(&dh, xs.size() * sizeof(float)));
  k::ScaleRmsNorm(dxs, 2.5F, dw, dh, kRows, kDim, kEps, nullptr);
  const auto got_h = Host(dh, xs.size());
  const auto got_x = Host(dxs, xs.size());
  worst = 0.0;
  for (std::uint32_t r = 0; r < kRows; ++r) {
    std::vector<float> scaled(kDim);
    for (std::uint32_t i = 0; i < kDim; ++i) scaled[i] = xs[r * kDim + i] * 2.5F;
    const auto want = RmsNormRef(scaled.data(), w.data(), kDim, kEps);
    worst = std::max(worst,
                     WorstErr(std::vector<float>(got_h.begin() + r * kDim, got_h.begin() + (r + 1) * kDim),
                              want, "ScaleRmsNorm"));
    for (std::uint32_t i = 0; i < kDim; ++i)
      Require(got_x[r * kDim + i] == scaled[i], "ScaleRmsNorm in-place scale");
  }
  Require(worst < 2e-5, "ScaleRmsNorm x100 error " + std::to_string(worst));
  HIP_CHECK(hipFree(dx));
  HIP_CHECK(hipFree(dw));
  HIP_CHECK(hipFree(dy));
  HIP_CHECK(hipFree(dxs));
  HIP_CHECK(hipFree(dh));
}

void CheckFusedResidualNorms() {
  constexpr std::uint32_t kRows = 3, kDim = 2560;
  constexpr float kEps = 1e-6F;
  const auto o = Pattern(std::size_t{kRows} * kDim, 100.0F);
  const auto x0 = Pattern(std::size_t{kRows} * kDim, 60.0F);
  RequirePremise(o, "PostNorms");
  std::vector<float> w1(kDim, 1.1F), w2(kDim, 0.9F);
  for (std::uint32_t i = 0; i < kDim; ++i) {
    w1[i] = 1.0F + 0.001F * static_cast<float>(i % 17);
    w2[i] = 1.0F - 0.001F * static_cast<float>(i % 13);
  }
  float* d_o = Device(o);
  float* d_w1 = Device(w1);
  float* d_w2 = Device(w2);
  // PostAttentionNorm: x += rms(o)*w1; h = rms(x)*w2.
  {
    auto x = x0;
    float* d_x = Device(x);
    float* d_h = nullptr;
    HIP_CHECK(hipMalloc(&d_h, x.size() * sizeof(float)));
    k::PostAttentionNorm(d_o, d_w1, d_x, d_w2, d_h, kRows, kDim, kEps,
                         nullptr);
    const auto got_x = Host(d_x, x.size());
    const auto got_h = Host(d_h, x.size());
    double worst = 0.0;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const auto on = RmsNormRef(&o[r * kDim], w1.data(), kDim, kEps);
      std::vector<float> xs(kDim);
      for (std::uint32_t i = 0; i < kDim; ++i) xs[i] = x0[r * kDim + i] + on[i];
      const auto hn = RmsNormRef(xs.data(), w2.data(), kDim, kEps);
      worst = std::max(worst, WorstErr(std::vector<float>(got_x.begin() + r * kDim, got_x.begin() + (r + 1) * kDim), std::vector<double>(xs.begin(), xs.end()), "PostAttn x"));
      worst = std::max(worst, WorstErr(std::vector<float>(got_h.begin() + r * kDim, got_h.begin() + (r + 1) * kDim), hn, "PostAttn h"));
    }
    Require(worst < 2e-5,
            "PostAttentionNorm x100 error " + std::to_string(worst));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_h));
  }
  // PostFeedForwardNorm with layer scale 0.5 (the PLE-finish shape).
  {
    auto x = x0;
    float* d_x = Device(x);
    float* d_h = nullptr;
    HIP_CHECK(hipMalloc(&d_h, x.size() * sizeof(float)));
    k::PostFeedForwardNorm(d_o, d_w1, 0.5F, d_x, d_w2, d_h, kRows, kDim,
                           kEps, nullptr);
    const auto got_x = Host(d_x, x.size());
    const auto got_h = Host(d_h, x.size());
    double worst = 0.0;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const auto on = RmsNormRef(&o[r * kDim], w1.data(), kDim, kEps);
      std::vector<float> xs(kDim);
      for (std::uint32_t i = 0; i < kDim; ++i)
        xs[i] = (x0[r * kDim + i] + on[i]) * 0.5;
      const auto hn = RmsNormRef(xs.data(), w2.data(), kDim, kEps);
      worst = std::max(worst, WorstErr(std::vector<float>(got_x.begin() + r * kDim, got_x.begin() + (r + 1) * kDim), std::vector<double>(xs.begin(), xs.end()), "PostFFN x"));
      worst = std::max(worst, WorstErr(std::vector<float>(got_h.begin() + r * kDim, got_h.begin() + (r + 1) * kDim), hn, "PostFFN h"));
    }
    Require(worst < 2e-5,
            "PostFeedForwardNorm x100 error " + std::to_string(worst));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_h));
  }
  HIP_CHECK(hipFree(d_o));
  HIP_CHECK(hipFree(d_w1));
  HIP_CHECK(hipFree(d_w2));
}

void RopeHeadRef(std::vector<double>& h, std::uint32_t pos, float theta) {
  const std::size_t half = h.size() / 2;
  const float scale = std::pow(theta, -2.0F / static_cast<float>(h.size()));
  for (std::size_t i = 0; i < half; ++i) {
    const float angle_f =
        static_cast<float>(pos) * std::pow(scale, static_cast<float>(i));
    const double angle = angle_f;
    const double a = h[i];
    const double b = h[i + half];
    h[i] = a * std::cos(angle) - b * std::sin(angle);
    h[i + half] = a * std::sin(angle) + b * std::cos(angle);
  }
}

void CheckQkvPostNorms() {
  constexpr std::uint32_t kDim = 256, kRows = 3, kHeads = 4, kKvHeads = 2;
  constexpr std::uint32_t kFirst = 7, kRing = 5;
  constexpr float kTheta = 1e4F, kEps = 1e-6F;
  const auto q = Pattern(std::size_t{kRows} * kHeads * kDim, 100.0F);
  const auto kraw = Pattern(std::size_t{kRows} * kKvHeads * kDim, 80.0F);
  const auto vraw = Pattern(std::size_t{kRows} * kKvHeads * kDim, 80.0F);
  RequirePremise(q, "QkvPost");
  std::vector<float> qn(kDim, 1.05F), kn(kDim, 0.95F);
  const std::uint32_t slots = kRing;
  std::vector<std::uint16_t> cache(std::size_t{slots} * kKvHeads * kDim, 0);
  float* dq = Device(q);
  float* dk = Device(kraw);
  float* dv = Device(vraw);
  float* dqn = Device(qn);
  float* dkn = Device(kn);
  auto* kc = Device(cache);
  auto* vc = Device(cache);
  k::QkvPostArgs a{};
  a.q = dq;
  a.k = dk;
  a.v = dv;
  a.q_norm = dqn;
  a.k_norm = dkn;
  a.theta_scale = std::pow(kTheta, -2.0F / static_cast<float>(kDim));
  a.freq_factors = nullptr;
  a.k_cache = kc;
  a.v_cache = vc;
  a.rows = kRows;
  a.heads = kHeads;
  a.kv_heads = kKvHeads;
  a.head_dim = kDim;
  a.first_position = kFirst;
  a.ring = kRing;
  a.eps = kEps;
  k::QkvPost(a, nullptr);
  const auto q_out = Host(dq, q.size());
  const auto k_out = Host(kc, cache.size());
  const auto v_out = Host(vc, cache.size());
  double worst = 0.0;
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::uint32_t pos = kFirst + r;
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      auto want = RmsNormRef(&q[(r * kHeads + h) * kDim], qn.data(), kDim,
                             kEps);
      RopeHeadRef(want, pos, kTheta);
      for (std::uint32_t d = 0; d < kDim; ++d) {
        const float got = q_out[(r * kHeads + h) * kDim + d];
        Require(std::isfinite(got), "QkvPost Q non-finite at x100");
        worst = std::max(worst, std::fabs(got - want[d]) /
                                    std::max(1.0, std::fabs(want[d])));
      }
    }
    const std::uint32_t slot = pos % kRing;
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      const float* kin = &kraw[(r * kKvHeads + h) * kDim];
      const float* vin = &vraw[(r * kKvHeads + h) * kDim];
      auto kw = RmsNormRef(kin, kn.data(), kDim, kEps);
      RopeHeadRef(kw, pos, kTheta);
      const auto vw = RmsNormRef(vin, nullptr, kDim, kEps);
      for (std::uint32_t d = 0; d < kDim; ++d) {
        const std::size_t at = (std::size_t{slot} * kKvHeads + h) * kDim + d;
        // K/V leave as binary16: grade at binary16 resolution.
        worst = std::max(worst, std::fabs(FromHalf(k_out[at]) - kw[d]) /
                                    std::max(1.0, std::fabs(kw[d])));
        worst = std::max(worst, std::fabs(FromHalf(v_out[at]) - vw[d]) /
                                    std::max(1.0, std::fabs(vw[d])));
      }
    }
  }
  Require(worst < 2e-3, "QkvPost x100 error " + std::to_string(worst));
  HIP_CHECK(hipFree(dq));
  HIP_CHECK(hipFree(dk));
  HIP_CHECK(hipFree(dv));
  HIP_CHECK(hipFree(dqn));
  HIP_CHECK(hipFree(dkn));
  HIP_CHECK(hipFree(kc));
  HIP_CHECK(hipFree(vc));
}

void CheckPleProjNorm() {
  // x100 on the projection input: the proj row squares sum in FP32 in
  // PleNormCombineKernel; an FP16 accumulator over the 256-wide slice
  // (partial sums ~1e6) would overflow. Graded vs the fixture's FP64
  // reference on the scaled fixture itself.
  auto f = ple_proj_test::MakeFixture({2560, 256, 42}, 1, 132);
  for (float& v : f.x0) v *= 100.0F;
  const std::vector<float> ref = ple_proj_test::Reference(f);
  const std::size_t total = f.dims.Total();
  float* dx = Device(f.x0);
  auto* dw = Device(f.weights);
  float* dn = Device(f.norm_weight);
  float* dr = Device(f.ple_raw);
  float* dscratch = nullptr;
  float* dout = nullptr;
  HIP_CHECK(hipMalloc(&dscratch, total * sizeof(float)));
  HIP_CHECK(hipMalloc(&dout, total * sizeof(float)));
  Require(k::PleProjectPerLayerInputs(f.dims, dx, dw, dn, dr, f.eps, 1,
                                      dscratch, dout, nullptr),
          "PLE proj op rejected the x100 fixture");
  const auto got = Host(dout, total);
  const auto err = ple_proj_test::Measure(got, ref);
  for (float v : got) Require(std::isfinite(v), "PLE ple_in non-finite");
  Require(err.max_rel <= 1.2e-4,
          "PLE proj_norm x100 rel error " + std::to_string(err.max_rel));
  Require(err.max_abs <= 1.1e-2,
          "PLE proj_norm x100 abs error " + std::to_string(err.max_abs));
  HIP_CHECK(hipFree(dx));
  HIP_CHECK(hipFree(dw));
  HIP_CHECK(hipFree(dn));
  HIP_CHECK(hipFree(dr));
  HIP_CHECK(hipFree(dscratch));
  HIP_CHECK(hipFree(dout));
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no HIP device\n";
    return 77;
  }
  return gemma4_test::Run([] {
    std::mt19937 rng(132);
    CheckPlainAndScale(rng);
    CheckFusedResidualNorms();
    CheckQkvPostNorms();
    CheckPleProjNorm();
  });
}
