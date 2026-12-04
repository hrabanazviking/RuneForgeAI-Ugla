// F16-082: decode attention regression battery -- gemma4 extension.
// Phase 4 admitted (family, head_dim) pairs for gemma4: sliding
// head_dim 256 (E4B shape 8/2 G4, window 512, ring 768) and global
// head_dim 512 (production 32/4 and the 8/2 G4 shape). For every
// admitted pair this battery files, in one standing test:
//   * a depth curve -- median us/dispatch for single-row decode
//     (rows=1, the RowSplit road) at increasing key counts
//     (global: 512 / 4096 / 16384; sliding: 256 / 512 / 4096,
//     where the window caps the attended set at 512);
//   * slope checks -- global: non-decreasing curve and a marginal
//     slope streaming floor of 40 GB/s between the deep depths
//     (collapse floor, far under the F16-078 readings, so resident
//     contention cannot trip it); sliding: the curve must FLATTEN
//     past the window (t at 4096 keys <= 1.6x t at 512), which is
//     the window cap's own signature;
//   * an oracle grade at every depth -- FP64 oracle over the
//     binary16 cache values with the attention_ops window/ring
//     addressing (lo = pos+1-window, slot = key % ring), gate
//     2e-5 (F16-078 filed decode errors <= 4.92e-06 at 64K);
//   * a path proof -- the extension's AttentionPathTelemetry must
//     count the decode legs on the split (RowSplit) road and the
//     single-pass fallback count must not move: a silent fallback
//     is a suite failure (F16-071/F16-081 discipline).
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

constexpr double kOracleGate = 2e-5;
constexpr double kMinSlopeGbPerSec = 40.0;
int failures = 0;

void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "ok: " : "FAIL: ") << what << '\n';
  if (!ok) ++failures;
}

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
  std::uint32_t head_dim;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t window;
  std::uint32_t ring;
  const char* name;
  std::vector<std::uint32_t> depths;
};

struct Runner {
  const Shape& s;
  std::vector<float> q;
  std::vector<std::uint16_t> kc, vc;
  float* dq = nullptr;
  std::uint16_t *dk = nullptr, *dv = nullptr;
  float *dout = nullptr, *dpart = nullptr;
  explicit Runner(const Shape& shape, std::mt19937& rng) : s(shape) {
    const std::uint32_t D = s.head_dim;
    const std::uint32_t max_keys = *std::max_element(s.depths.begin(),
                                                     s.depths.end());
    const std::uint32_t slots = s.ring != 0 ? s.ring : max_keys;
    std::normal_distribution<float> normal(0.0F, 1.0F);
    q.resize(std::size_t{s.heads} * D);
    for (float& v : q) v = normal(rng) * 0.35F;
    kc.resize(std::size_t{slots} * s.kv_heads * D);
    vc.resize(kc.size());
    for (auto& v : kc) v = ToHalf(normal(rng));
    for (auto& v : vc) v = ToHalf(normal(rng));
    dq = Device(q);
    dk = Device(kc);
    dv = Device(vc);
    std::vector<float> out(std::size_t{s.heads} * D, NAN);
    dout = Device(out);
    std::vector<float> partials(
        k::AttentionPartialFloats(1, s.heads, D, max_keys));
    dpart = Device(partials);
  }
  ~Runner() {
    hipFree(dq);
    hipFree(dk);
    hipFree(dv);
    hipFree(dout);
    hipFree(dpart);
  }
  void Launch(std::uint32_t keys) {
    k::AttentionArgs a{};
    a.q = dq;
    a.k_cache = dk;
    a.v_cache = dv;
    a.out = dout;
    a.partials = dpart;
    a.rows = 1;
    a.heads = s.heads;
    a.kv_heads = s.kv_heads;
    a.head_dim = s.head_dim;
    a.first_position = keys - 1;
    a.shared_position = false;
    a.key_limit = std::numeric_limits<std::uint32_t>::max();
    a.window = s.window;
    a.ring = s.ring;
    k::Attention(a, nullptr);
  }
  std::vector<float> ReadOut() {
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> out(std::size_t{s.heads} * s.head_dim);
    HIP_CHECK(hipMemcpy(out.data(), dout, out.size() * 4,
                        hipMemcpyDeviceToHost));
    return out;
  }
};

double OracleWorst(const Shape& s, const Runner& r, std::uint32_t keys,
                   const std::vector<float>& got) {
  const std::uint32_t D = s.head_dim;
  const std::uint32_t pos = keys - 1;
  const std::uint32_t lo =
      s.window != 0 && pos + 1 > s.window ? pos + 1 - s.window : 0;
  double worst = 0.0;
  for (std::uint32_t h = 0; h < s.heads; ++h) {
    const std::uint32_t kvh = h / (s.heads / s.kv_heads);
    const float* qh = &r.q[std::size_t{h} * D];
    std::vector<double> scores;
    double m = -std::numeric_limits<double>::infinity();
    for (std::uint32_t key = lo; key <= pos; ++key) {
      const std::uint32_t slot = s.ring != 0 ? key % s.ring : key;
      double sc = 0.0;
      for (std::uint32_t d = 0; d < D; ++d)
        sc += qh[d] * static_cast<double>(FromHalf(
                          r.kc[(std::size_t{slot} * s.kv_heads + kvh) * D + d]));
      scores.push_back(sc);
      m = std::max(m, sc);
    }
    double total = 0.0;
    for (double& sc : scores) {
      sc = std::exp(sc - m);
      total += sc;
    }
    for (std::uint32_t d = 0; d < D; ++d) {
      double acc = 0.0;
      std::size_t idx = 0;
      for (std::uint32_t key = lo; key <= pos; ++key, ++idx) {
        const std::uint32_t slot = s.ring != 0 ? key % s.ring : key;
        acc += scores[idx] * static_cast<double>(FromHalf(
                                 r.vc[(std::size_t{slot} * s.kv_heads + kvh) *
                                          D +
                                      d]));
      }
      const double ref = acc / total;
      const double g = got[std::size_t{h} * D + d];
      if (!std::isfinite(g)) return std::numeric_limits<double>::infinity();
      worst = std::max(worst, std::abs(g - ref));
    }
  }
  return worst;
}

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void RunShape(const Shape& s, std::mt19937& rng) {
  Runner r(s, rng);
  const auto tele0 = k::SnapshotAttentionPathTelemetry();
  std::vector<double> curve_us;
  for (const std::uint32_t keys : s.depths) {
    r.Launch(keys);
    const auto out = r.ReadOut();
    const double worst = OracleWorst(s, r, keys, out);
    std::cout << "REG82 gemma4 " << s.name << " keys=" << keys
              << " oracle_worst_abs=" << worst << '\n';
    Check(worst < kOracleGate,
          std::string(s.name) + " oracle grade at keys " +
              std::to_string(keys));
    for (int i = 0; i < 3; ++i) r.Launch(keys);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<double> reps;
    for (int rep = 0; rep < 5; ++rep) {
      hipEvent_t t0, t1;
      HIP_CHECK(hipEventCreate(&t0));
      HIP_CHECK(hipEventCreate(&t1));
      HIP_CHECK(hipEventRecord(t0));
      for (int i = 0; i < 20; ++i) r.Launch(keys);
      HIP_CHECK(hipEventRecord(t1));
      HIP_CHECK(hipEventSynchronize(t1));
      float ms = 0.0F;
      HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
      reps.push_back(static_cast<double>(ms) * 1000.0 / 20.0);
      HIP_CHECK(hipEventDestroy(t0));
      HIP_CHECK(hipEventDestroy(t1));
    }
    const double us = Median(reps);
    curve_us.push_back(us);
    std::cout << "REG82 gemma4 " << s.name << " keys=" << keys
              << " median_us_per_dispatch=" << us << '\n';
  }
  if (s.window == 0) {
    Check(curve_us[1] >= 0.75 * curve_us[0] &&
              curve_us[2] >= 0.75 * curve_us[1],
          std::string(s.name) + " depth curve non-decreasing");
    const double bytes_per_token =
        static_cast<double>(s.kv_heads) * s.head_dim * 2.0 * 2.0;
    const double marginal_gb_s =
        bytes_per_token * static_cast<double>(s.depths[2] - s.depths[1]) /
        (curve_us[2] - curve_us[1]) * 1e-3;  // B/us == 1e-3 GB/s
    std::cout << "REG82 gemma4 " << s.name
              << " marginal_slope_gb_s=" << marginal_gb_s << '\n';
    Check(curve_us[2] > curve_us[1] && marginal_gb_s >= kMinSlopeGbPerSec,
          std::string(s.name) + " marginal slope above the collapse floor");
  } else {
    Check(curve_us[2] <= 1.6 * curve_us[1],
          std::string(s.name) + " curve flattens past the window cap");
  }
  const auto tele1 = k::SnapshotAttentionPathTelemetry();
  Check(tele1.single_pass_launches == tele0.single_pass_launches,
        std::string(s.name) + " no single-pass fallback launches");
  Check(tele1.split_launches > tele0.split_launches &&
            tele1.last_head_dim == s.head_dim &&
            tele1.last_heads == s.heads && tele1.last_kv_heads == s.kv_heads,
        std::string(s.name) + " split decode road recorded with shape");
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no HIP device\n";
    return 77;
  }
  return gemma4_test::Run([] {
    std::mt19937 rng(20261204);
    k::ResetAttentionPathTelemetry();
    RunShape({256, 8, 2, 512, 768, "sliding-256 E4B G4", {256, 512, 4096}},
             rng);
    RunShape({512, 8, 2, 0, 0, "global-512 G4", {512, 4096, 16384}}, rng);
    RunShape({512, 32, 4, 0, 0, "global-512 32/4", {512, 4096, 8192}}, rng);
    std::cout << (failures == 0 ? "REG82 GEMMA4 PASS\n" : "REG82 GEMMA4 FAIL\n");
    Require(failures == 0, "gemma4 regression battery failures");
  });
}
