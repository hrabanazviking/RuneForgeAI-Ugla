// F16-090: depth-graded prefill attention bench + fidelity for head_dim
// 512 (Gemma global layers). The Phase 4 slices proved 512 decode; this
// battery proves 512 PREFILL at the gate depths 4096 and 16384 for the
// production global shapes:
//   * E4B ladder global  (8 heads / 2 KV, derived keys, rope_pairs 64)
//   * 26B-A4B global     (16 heads / 2 KV, derived keys, rope_pairs 64)
//   * plain global       (32 heads / 4 KV, full K cache)
// For every (shape, depth):
//   * fidelity -- a 512-row prefill segment ending at the depth, graded
//     against an FP64 oracle over the binary16 cache values in the
//     suite's prefill band (1e-2, the attention_ops binary16-WMMA band);
//     the filed number is the measured max abs error (A-111 filing).
//   * path proof -- AttentionPathTelemetry must count every launch on
//     the WMMA prefill road and the single-pass fallback count must
//     not move (F16-071/F16-081 discipline: no fallback taken).
//   * bench -- full prefill (rows == depth, causal from position 0),
//     median of 5 hipEvent-timed launches; filed as us, rows/s and
//     TFLOP/s so the blocking choice is graded at depth, not at 512
//     (the rocWMMA lesson).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <gufo/ext/experimental/hip_utils.hpp>

#include "hip/kernels.hpp"
#include "tests/check.hpp"

namespace k = gufo::models::gemma4::rocm;
using gemma4_test::Require;

namespace {

constexpr std::uint32_t kD = 512;
constexpr std::uint32_t kPairs = 64;
constexpr double kPrefillBand = 1e-2;  // attention_ops binary16 WMMA band

std::uint16_t ToHalf(float x) {
  const _Float16 h = static_cast<_Float16>(x);
  std::uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}
float FromHalf(std::uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

template <class T>
T* Device(const std::vector<T>& host) {
  T* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, host.size() * sizeof(T) + 16));
  HIP_CHECK(hipMemcpy(ptr, host.data(), host.size() * sizeof(T),
                      hipMemcpyHostToDevice));
  return ptr;
}

struct Shape {
  std::uint32_t heads;
  std::uint32_t kv_heads;
  bool derived;
  const char* name;
};

// One shape's device fixture at one depth. For derived shapes the K
// cache holds only the rotated dims (2 * kPairs per KV head) and the
// oracle's kref rebuilds the full keys exactly as attention_ops does.
struct Fixture {
  const Shape& s;
  std::uint32_t depth;
  std::vector<float> q;       // [rows * heads * D], rows set per call
  std::vector<std::uint16_t> kc, vc;
  std::vector<float> kref;    // [depth * kv_heads * D]
  float* dq = nullptr;
  std::uint16_t *dk = nullptr, *dv = nullptr;
  float *dout = nullptr, *dpart = nullptr;
  std::uint16_t* douth = nullptr;

  Fixture(const Shape& shape, std::uint32_t d, std::uint32_t max_rows,
          std::mt19937& rng)
      : s(shape), depth(d) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    q.resize(std::size_t{max_rows} * s.heads * kD);
    for (float& v : q) v = normal(rng) * 0.35F;
    vc.resize(std::size_t{depth} * s.kv_heads * kD);
    for (auto& v : vc) v = ToHalf(normal(rng));
    kref.resize(std::size_t{depth} * s.kv_heads * kD);
    if (!s.derived) {
      kc.resize(vc.size());
      for (auto& v : kc) v = ToHalf(normal(rng));
      for (std::size_t i = 0; i < kc.size(); ++i) kref[i] = FromHalf(kc[i]);
    } else {
      std::uniform_real_distribution<float> scale(0.75F, 1.25F);
      std::vector<float> weight(kD);
      for (float& w : weight) w = scale(rng);
      for (std::size_t row = 0; row < q.size() / kD; ++row) {
        for (std::uint32_t dim = 0; dim < kD; ++dim) {
          if (dim % (kD / 2) >= kPairs) q[row * kD + dim] *= weight[dim];
        }
      }
      kc.assign(std::size_t{depth} * s.kv_heads * 2 * kPairs, 0);
      for (std::uint32_t key = 0; key < depth; ++key) {
        for (std::uint32_t kvh = 0; kvh < s.kv_heads; ++kvh) {
          const std::size_t row = (std::size_t{key} * s.kv_heads + kvh) * kD;
          const std::size_t rot =
              (std::size_t{key} * s.kv_heads + kvh) * 2 * kPairs;
          for (std::uint32_t i = 0; i < kD / 2; ++i) {
            if (i >= kPairs) {
              kref[row + i] = FromHalf(vc[row + i]);
              kref[row + kD / 2 + i] = FromHalf(vc[row + kD / 2 + i]);
              continue;
            }
            const double x0 = double{FromHalf(vc[row + i])} * weight[i];
            const double x1 =
                double{FromHalf(vc[row + kD / 2 + i])} * weight[kD / 2 + i];
            const double theta =
                key * std::pow(1e6, -2.0 * i / static_cast<double>(kD));
            const double cs = std::cos(theta);
            const double sn = std::sin(theta);
            kc[rot + i] = ToHalf(static_cast<float>(x0 * cs - x1 * sn));
            kc[rot + kPairs + i] =
                ToHalf(static_cast<float>(x0 * sn + x1 * cs));
            kref[row + i] = FromHalf(kc[rot + i]);
            kref[row + kD / 2 + i] = FromHalf(kc[rot + kPairs + i]);
          }
        }
      }
    }
    dq = Device(q);
    dk = Device(kc);
    dv = Device(vc);
    std::vector<float> out(std::size_t{max_rows} * s.heads * kD, NAN);
    dout = Device(out);
    std::vector<std::uint16_t> outh(out.size(), 0);
    douth = Device(outh);
    std::vector<float> partials(
        k::AttentionPartialFloats(max_rows, s.heads, kD, depth));
    dpart = Device(partials);
  }
  ~Fixture() {
    hipFree(dq); hipFree(dk); hipFree(dv);
    hipFree(dout); hipFree(dpart); hipFree(douth);
  }

  k::AttentionArgs Args(std::uint32_t rows, std::uint32_t first_position) {
    k::AttentionArgs a{};
    a.q = dq;
    a.k_cache = dk;
    a.v_cache = dv;
    a.out = dout;
    a.out_half = douth;
    a.partials = dpart;
    a.rows = rows;
    a.heads = s.heads;
    a.kv_heads = s.kv_heads;
    a.head_dim = kD;
    a.first_position = first_position;
    a.shared_position = false;
    a.key_limit = std::numeric_limits<std::uint32_t>::max();
    a.window = 0;
    a.ring = 0;
    if (s.derived) a.rope_pairs = kPairs;
    return a;
  }
};

void CheckTelemetry(const k::AttentionPathTelemetry& before,
                    const k::AttentionPathTelemetry& after,
                    std::uint64_t launches, const std::string& what) {
  Require(after.wmma_prefill_launches - before.wmma_prefill_launches ==
              launches,
          what + ": WMMA prefill launches " +
              std::to_string(after.wmma_prefill_launches -
                             before.wmma_prefill_launches) +
              " != Attention calls " + std::to_string(launches));
  Require(after.single_pass_launches == before.single_pass_launches,
          what + ": single-pass fallback taken");
  Require(after.split_launches == before.split_launches,
          what + ": split road taken during prefill");
}

void RunFidelity(Fixture& f) {
  constexpr std::uint32_t kRows = 512;
  const std::uint32_t first = f.depth - kRows;
  auto a = f.Args(kRows, first);
  const auto before = k::SnapshotAttentionPathTelemetry();
  k::Attention(a, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto after = k::SnapshotAttentionPathTelemetry();
  CheckTelemetry(before, after, 1,
                 std::string(f.s.name) + " fidelity depth " +
                     std::to_string(f.depth));
  std::vector<float> out(std::size_t{kRows} * f.s.heads * kD);
  HIP_CHECK(hipMemcpy(out.data(), f.dout, out.size() * 4,
                      hipMemcpyDeviceToHost));
  double worst = 0.0;
  // Grade 16 sampled rows (incl. first and last) x all heads, FP64.
  for (std::uint32_t ri = 0; ri < 16; ++ri) {
    const std::uint32_t r = ri * (kRows - 1) / 15;
    const std::uint32_t pos = first + r;
    for (std::uint32_t h = 0; h < f.s.heads; ++h) {
      const std::uint32_t kvh = h / (f.s.heads / f.s.kv_heads);
      const float* qh = &f.q[(std::size_t{r} * f.s.heads + h) * kD];
      std::vector<double> scores;
      scores.reserve(pos + 1);
      double m = -INFINITY;
      for (std::uint32_t key = 0; key <= pos; ++key) {
        double sc = 0.0;
        const float* kr =
            &f.kref[(std::size_t{key} * f.s.kv_heads + kvh) * kD];
        for (std::uint32_t d = 0; d < kD; ++d) sc += qh[d] * double{kr[d]};
        scores.push_back(sc);
        m = std::max(m, sc);
      }
      double total = 0.0;
      for (double& sc : scores) { sc = std::exp(sc - m); total += sc; }
      for (std::uint32_t d = 0; d < kD; ++d) {
        double acc = 0.0;
        for (std::uint32_t key = 0; key <= pos; ++key) {
          acc += scores[key] *
                 FromHalf(f.vc[(std::size_t{key} * f.s.kv_heads + kvh) * kD +
                               d]);
        }
        const double got = out[(std::size_t{r} * f.s.heads + h) * kD + d];
        Require(std::isfinite(got), std::string(f.s.name) +
                                        ": non-finite fidelity output");
        worst = std::max(worst, std::fabs(got - acc / total));
      }
    }
  }
  std::cout << "FIDELITY " << f.s.name << " depth=" << f.depth
            << " max_abs_err=" << worst << " band=" << kPrefillBand << '\n';
  Require(worst < kPrefillBand,
          std::string(f.s.name) + " fidelity at depth " +
              std::to_string(f.depth) + ": max error " +
              std::to_string(worst));
}

void RunBench(Fixture& f) {
  const std::uint32_t rows = f.depth;
  auto a = f.Args(rows, 0);
  const auto before = k::SnapshotAttentionPathTelemetry();
  k::Attention(a, nullptr);  // warm-up
  HIP_CHECK(hipDeviceSynchronize());
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  constexpr int kIters = 5;
  std::vector<double> times;
  for (int i = 0; i < kIters; ++i) {
    HIP_CHECK(hipEventRecord(start, nullptr));
    k::Attention(a, nullptr);
    HIP_CHECK(hipEventRecord(stop, nullptr));
    HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    times.push_back(ms * 1e3);  // us
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  const auto after = k::SnapshotAttentionPathTelemetry();
  CheckTelemetry(before, after, 1 + kIters,
                 std::string(f.s.name) + " bench depth " +
                     std::to_string(f.depth));
  std::sort(times.begin(), times.end());
  const double us = times[kIters / 2];
  const double flops =
      2.0 * f.s.heads * kD * double{rows} * (rows + 1);  // QK + PV, causal
  std::cout << "BENCH " << f.s.name << " depth=" << f.depth
            << " median_us=" << us << " rows_per_s=" << (rows / us * 1e6)
            << " tflops=" << (flops / us / 1e6) << '\n';
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no HIP device\n";
    return 77;
  }
  return gemma4_test::Run([] {
    const Shape shapes[] = {
        {8, 2, true, "E4B-ladder-global-8/2-derived"},
        {16, 2, true, "26B-global-16/2-derived"},
        {32, 4, false, "plain-global-32/4"},
    };
    std::mt19937 rng(20261205);
    for (const Shape& s : shapes) {
      for (std::uint32_t depth : {4096U, 16384U}) {
        Fixture f(s, depth, depth, rng);
        RunFidelity(f);
        RunBench(f);
      }
    }
  });
}
