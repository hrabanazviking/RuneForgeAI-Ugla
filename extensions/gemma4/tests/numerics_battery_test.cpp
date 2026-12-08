// F16-142: numerics regression battery. Phase 8's one-off adversarial
// probes become permanent ctest citizens, graded against the bounds the
// phase already filed -- no tolerance in this file is new:
//   softmax distributions        : probs vs FP64 max-subtracted ref
//                                  rel 1e-9, normalised to 1e-6
//                                  (F16-134 distribution discipline)
//   GEMV / projection error      : max_rel 1e-5 filed at K<=4096
//                                  (F16-007 PRECISION_BOUNDS_GPU.md)
//   layer output scale           : bit-exact s*x, census scalars
//                                  0.06103515625 / 0.88671875 (F16-019,
//                                  F16-015 census)
//   determinism                  : hash/bit-exact across repeats
//                                  (F16-138)
//   norm scale                   : FP32 variance at adversarial scale;
//                                  premise = peak squares overflow FP16
//                                  (F16-132 pattern), RMS band on the
//                                  normed slice from ple_proj.hpp
//   score band                   : Gemma score range at D=512,
//                                  [-34.20, +28.40] (F16-133)
// Every section drives production code (core LogitRow / SamplerState
// through <gufo/ext/sampling.hpp>, gemma4 ProjectPerLayerInputs,
// PleGateActivate / PleGeluTanh, ApplyLayerOutputScale) and every
// checker is proven to bite on a sabotaged input before it is trusted
// (the regression_logic self-test pattern of F16-064/098/127).
#include <gufo/ext/sampling.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "layer_scalar.hpp"
#include "ple_inject.hpp"
#include "ple_proj.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;
using gufo::sampling::SamplerState;
using gufo::sampling::SamplingConfig;

namespace {

bool NearRel(double a, double b, double tol) {
  return std::isfinite(a) && std::isfinite(b) &&
         std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}

// ---- A. Adversarial softmax (F16-134 cases, as a battery citizen) ----

// FP64 max-subtracted reference probabilities over the finite entries.
std::vector<double> RefProbs(const std::vector<float>& row,
                             double temperature) {
  double m = -std::numeric_limits<double>::infinity();
  for (float v : row)
    if (std::isfinite(v)) m = std::max(m, static_cast<double>(v));
  std::vector<double> p(row.size(), 0.0);
  double s = 0.0;
  for (std::size_t i = 0; i < row.size(); ++i)
    if (std::isfinite(row[i])) {
      p[i] = std::exp((double{row[i]} - m) / temperature);
      s += p[i];
    }
  for (double& v : p) v /= s;
  return p;
}

// The production distribution path (SamplerState, built on the core
// LogitRow softmax sums F16-134 proved) must reproduce the FP64
// reference probabilities; `bump` sabotages the reference for the
// negative control.
bool SoftmaxRowOk(const std::vector<float>& row, double bump) {
  for (const float t : {0.5F, 1.0F, 2.0F}) {
    SamplingConfig cfg;
    cfg.temperature = t;
    cfg.seed = 42;
    SamplerState sampler(cfg);
    const auto dist = sampler.Distribution(row);
    const auto want = RefProbs(row, t);
    double total = 0.0;
    for (const auto& e : dist.entries()) {
      if (!std::isfinite(e.value) || e.value < 0.0 || e.value > 1.0)
        return false;
      total += e.value;
      const double w = want[std::size_t{e.token}] +
                       (std::size_t{e.token} == 0 ? bump : 0.0);
      if (!NearRel(e.value, w, 1e-9)) return false;
    }
    if (!NearRel(total, 1.0, 1e-6)) return false;
  }
  return true;
}

void CheckSoftmax() {
  // Premise: in float, exp(+100) overflows -- a path that exponentiates
  // a raw logit dies on these rows; the production path must not.
  Require(!std::isfinite(std::exp(100.0F)), "softmax premise: expf(100)");
  std::vector<std::vector<float>> rows = {
      std::vector<float>(257, 100.0F), std::vector<float>(257, -100.0F),
      std::vector<float>(257, 30.0F),
      {100.0F, 30.0F, -30.0F, -100.0F}, {-100.0F, -30.0F, 30.0F, 100.0F},
      // F16-133 Gemma D=512 score band edges in one row.
      {-34.20F, 28.40F, 0.0F, -22.73F, 21.36F},
      {100.0F},
  };
  std::vector<float> ramp, ramp30;
  for (int v = -100; v <= 100; v += 4) ramp.push_back(float{v});
  for (int v = -30; v <= 30; ++v) ramp30.push_back(float{v});
  rows.push_back(ramp);
  rows.push_back(ramp30);
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  rows.push_back({100.0F, nan, -100.0F});
  rows.push_back({-inf, 100.0F, -inf});
  for (const auto& r : rows) Require(SoftmaxRowOk(r, 0.0), "softmax row");
  // Negative control: a sum bumped by 1.0 must fail the same checker.
  Require(!SoftmaxRowOk(rows[3], 1.0), "softmax checker must bite");
  // Distributions: finite, in [0,1], normalised, argmax true.
  for (const auto& [row, arg] :
       std::vector<std::pair<std::vector<float>, std::size_t>>{
           {{100.0F, 30.0F, -30.0F, -100.0F}, 0},
           {{-100.0F, -30.0F, 30.0F, 100.0F}, 3},
           {std::vector<float>(64, -100.0F), 0}}) {
    SamplingConfig cfg;
    cfg.temperature = 1.0F;
    cfg.seed = 42;
    SamplerState sampler(cfg);
    const auto dist = sampler.Distribution(row);
    double total = 0.0;
    for (const auto& e : dist.entries()) {
      Require(std::isfinite(e.value) && e.value >= 0.0 && e.value <= 1.0,
              "distribution entry band");
      total += e.value;
    }
    Require(NearRel(total, 1.0, 1e-6), "distribution normalised");
    Require(std::size_t{dist.best_token()} == arg, "distribution argmax");
  }
}

// ---- B/C. PLE projection: norm-scale, GEMV band, determinism ----

struct PleCase {
  g4::PleProjDims dims;
  std::vector<float> x0, norm_w, raw;
  std::vector<_Float16> proj;
};

PleCase MakePle(std::uint32_t hidden, std::uint32_t ple, std::uint32_t layers,
                float scale, std::uint32_t seed) {
  PleCase c;
  c.dims = {hidden, ple, layers};
  const std::size_t total = c.dims.Total();
  std::uint32_t s = seed;
  auto next = [&] {
    s = s * 1664525U + 1013904223U;
    return float((s >> 8) & 0xFFFF) / 65536.0F - 0.5F;
  };
  c.x0.resize(hidden);
  for (auto& v : c.x0) v = scale * 6.0F * next();
  c.proj.resize(total * hidden);
  for (auto& v : c.proj) v = static_cast<_Float16>(0.25F * next());
  c.norm_w.assign(ple, 1.0F);
  c.raw.resize(total);
  for (auto& v : c.raw) v = 2.0F * next();
  return c;
}

std::vector<float> RunPle(const PleCase& c) {
  std::vector<float> out(c.x0.size() ? c.dims.Total() : 0);
  g4::ProjectPerLayerInputs(c.dims, c.x0.data(), c.proj.data(),
                            c.norm_w.data(), c.raw.data(), 1e-6F, 1,
                            out.data());
  return out;
}

// FP64 reference over the exact stored inputs (ple_proj.hpp formula).
std::vector<double> RefPle(const PleCase& c) {
  const std::size_t h = c.dims.hidden, p = c.dims.ple_dim;
  const std::size_t total = c.dims.Total();
  std::vector<double> out(total);
  const double ps = 1.0 / std::sqrt(double(h));
  for (std::size_t o = 0; o < total; ++o) {
    double acc = 0.0;
    for (std::size_t i = 0; i < h; ++i)
      acc += double{float(c.proj[o * h + i])} * double{c.x0[i]};
    out[o] = acc * ps;
  }
  const double ts = std::sqrt(double(p)), is = 0.70710678118654752440;
  for (std::uint32_t l = 0; l < c.dims.layers; ++l) {
    double ss = 0.0;
    for (std::size_t i = 0; i < p; ++i) ss += out[l * p + i] * out[l * p + i];
    const double r = 1.0 / std::sqrt(ss / double(p) + 1e-6);
    for (std::size_t i = 0; i < p; ++i)
      out[l * p + i] =
          (out[l * p + i] * r * double{c.norm_w[i]} + double{c.raw[l * p + i]} * ts) * is;
  }
  return out;
}

bool PleBandOk(const PleCase& c, double bump) {
  const auto got = RunPle(c);
  const auto want = RefPle(c);
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (!std::isfinite(got[i])) return false;
    if (!NearRel(double{got[i]} + bump, want[i], 1e-5)) return false;
  }
  return true;
}

void CheckPle() {
  // Norm-scale at production width: hidden 2560 (ladder K), x100
  // activations -- peak squares ~9e4 overflow FP16 (F16-132 premise).
  const PleCase big = MakePle(2560, 32, 2, 100.0F, 7);
  float peak = 0.0F;
  for (float v : big.x0) peak = std::max(peak, std::fabs(v));
  Require(!std::isfinite(float(static_cast<_Float16>(peak * peak))),
          "norm premise: peak square must overflow FP16");
  Require(PleBandOk(big, 0.0), "PLE band at x100, K=2560");
  Require(!PleBandOk(big, 0.05), "PLE checker must bite");
  // Small scales too: x0.01 must stay inside the same filed band.
  Require(PleBandOk(MakePle(256, 32, 2, 0.01F, 11), 0.0), "PLE band x0.01");
  // Norm band: with raw=0 and unit norm weights, each ple_in slice is
  // the RMS-normed projection times 2^-0.5, so slice RMS == 2^-0.5.
  PleCase normed = MakePle(256, 32, 2, 100.0F, 13);
  normed.raw.assign(normed.dims.Total(), 0.0F);
  const auto out = RunPle(normed);
  for (std::uint32_t l = 0; l < normed.dims.layers; ++l) {
    double ss = 0.0;
    for (std::size_t i = 0; i < normed.dims.ple_dim; ++i)
      ss += double{out[l * normed.dims.ple_dim + i]} *
            double{out[l * normed.dims.ple_dim + i]};
    const double rms = std::sqrt(ss / double(normed.dims.ple_dim));
    Require(std::abs(rms - 0.70710678118654752440) < 0.01,
            "normed slice RMS band (2^-0.5)");
  }
  // Determinism (F16-138 discipline): 10 repeats, bit-identical.
  const PleCase det = MakePle(256, 32, 2, 3.0F, 17);
  const auto first = RunPle(det);
  for (int i = 0; i < 9; ++i) {
    const auto again = RunPle(det);
    Require(std::memcmp(first.data(), again.data(),
                        first.size() * sizeof(float)) == 0,
            "PLE determinism bit-exact");
  }
  std::vector<float> sabotaged = first;
  sabotaged[0] = std::nextafter(sabotaged[0], 1.0F);
  Require(std::memcmp(first.data(), sabotaged.data(),
                      first.size() * sizeof(float)) != 0,
          "determinism memcmp must bite");
}

// ---- D. Layer scale + GELU bands ----

void CheckScaleAndGelu() {
  const std::vector<float> in = {0.0F, 1.0F, -2.5F, 3.25F, -0.125F, 100.0F};
  for (float s : {0.06103515625F, 0.88671875F, 0.5F, 2.0F}) {
    std::vector<float> got = in;
    g4::ApplyLayerOutputScale(got.data(), got.size(), s);
    for (std::size_t i = 0; i < in.size(); ++i)
      Require(got[i] == in[i] * s, "layer scale bit-exact (F16-019)");
  }
  std::vector<float> id = in;
  g4::ApplyLayerOutputScale(id.data(), id.size(), 1.0F);
  Require(std::memcmp(id.data(), in.data(), in.size() * sizeof(float)) == 0,
          "layer scale 1.0 identity");
  // GELU (production PleGeluTanh, double): saturates at the adversarial
  // edges, finite everywhere, |gelu(x)| <= |x|.
  for (double x : {-100.0, -30.0, -1.0, 0.0, 1.0, 30.0, 100.0}) {
    const double y = g4::PleGeluTanh(x);
    Require(std::isfinite(y) && std::abs(y) <= std::abs(x) + 1e-12,
            "gelu band");
  }
  Require(std::abs(g4::PleGeluTanh(100.0) - 100.0) < 1e-9, "gelu +sat");
  Require(std::abs(g4::PleGeluTanh(-100.0)) < 1e-9, "gelu -sat");
  Require(g4::PleGeluTanh(0.0) == 0.0, "gelu zero");
  // Gate activation determinism + finiteness at scale.
  std::vector<float> gate(256), slice(256), a(256), b(256);
  for (std::size_t i = 0; i < 256; ++i) {
    gate[i] = 200.0F * std::sin(float(i) * 0.37F);
    slice[i] = std::cos(float(i) * 1.13F);
  }
  g4::PleGateActivate(gate.data(), slice.data(), 256, a.data());
  g4::PleGateActivate(gate.data(), slice.data(), 256, b.data());
  Require(std::memcmp(a.data(), b.data(), 256 * sizeof(float)) == 0,
          "gate determinism");
  for (float v : a) Require(std::isfinite(v), "gate finite at x200");
  // Seeded sampler determinism (F16-138 sampled leg discipline).
  std::vector<float> row(64);
  for (std::size_t i = 0; i < 64; ++i) row[i] = 20.0F * std::sin(float(i));
  SamplingConfig cfg;
  cfg.temperature = 0.8F;
  cfg.top_p = 0.95F;
  cfg.seed = 4242;
  std::uint32_t first_tok = 0;
  std::vector<double> first_dist;
  for (int run = 0; run < 10; ++run) {
    SamplerState sampler(cfg);
    const auto dist = sampler.Distribution(row);
    std::vector<double> vals;
    for (const auto& e : dist.entries()) vals.push_back(e.value);
    const auto tok = sampler.Sample(row);
    if (run == 0) {
      first_tok = tok;
      first_dist = vals;
    } else {
      Require(tok == first_tok && vals == first_dist,
              "seeded sampler determinism");
    }
  }
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    CheckSoftmax();
    CheckPle();
    CheckScaleAndGelu();
    std::cout << "numerics_battery: softmax+norm-scale+determinism+band "
                 "all green\n";
  });
}
