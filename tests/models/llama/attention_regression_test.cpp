// F16-082: decode attention regression battery -- llama family.
// Phase 4 admitted (family, head_dim) pairs for llama: head_dim
// 64 / 96 / 128 / 256 / 512 (F16-069/070/072: templated set
// {64, 96, 128, 256} plus the generic register-blocked panel road
// for 512), all on LaunchLlamaAttention over the F32 KV cache.
// For every admitted head_dim this battery files, in one standing
// test:
//   * a depth curve -- median us/dispatch at depths 512 / 4096 /
//     16384 (hipEvent timing, production entry point);
//   * slope checks -- non-decreasing curve within a noise
//     tolerance, and per-dim marginal-slope collapse floors
//     between the two deep depths (filed at the RunDim call site
//     from the first-battery marginals: the serial online-softmax
//     road is not the bandwidth headline, but a path collapse
//     would fall through its floor);
//   * an oracle grade at every depth -- the F16-075 S-104 method
//     (FP64 oracle over the same Q/K/V, rank 0, sentinel-filled
//     output so a silent no-op dispatch fails), gate 1e-6;
//   * a path proof -- the F16-081 telemetry must record the
//     templated dims on the fast road with shape named and zero
//     fallback movement, and head_dim 512 on the generic road it
//     production-takes, named in last_fallback (never silent).
// Run under GUFO_F16_074_DPP_EXP=0 and =1 to grade both softmax
// reduction modes, as the F16-075 context test does.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/families/llama/kernels/ops.hpp"

namespace {

int failures = 0;
constexpr std::uint32_t kCtx = 17408;
constexpr std::uint32_t kDepths[] = {512, 4096, 16384};
constexpr double kOracleGate = 1e-6;
// Per-dim collapse floors, set at roughly 40% of the first-battery
// marginal slopes (serial F32-KV road: 18-21 GB/s at dims 64-128,
// 12.5 at 256, 4.9 at 512 on the generic register-blocked road).
constexpr double kSlopeFloorTemplatedGbPerSec = 8.0;
constexpr double kSlopeFloorGenericGbPerSec = 2.0;

void Check(bool ok, const char* what, std::uint32_t dim) {
  std::printf("%s: dim %u %s\n", ok ? "ok" : "FAIL", dim, what);
  if (!ok) ++failures;
}

struct Fixture {
  std::uint32_t dim;
  std::uint32_t heads = 8;
  std::uint32_t kv = 2;
  std::vector<float> q, kc, vc;
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
  explicit Fixture(std::uint32_t d) : dim(d) {
    std::mt19937 rng(104 + d);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    q.resize(static_cast<std::size_t>(heads) * dim);
    kc.resize(static_cast<std::size_t>(kv) * kCtx * dim);
    vc.resize(static_cast<std::size_t>(kv) * kCtx * dim);
    for (auto& v : q) v = dist(rng);
    for (auto& v : kc) v = dist(rng);
    for (auto& v : vc) v = dist(rng);
    hipMalloc(reinterpret_cast<void**>(&dq), q.size() * 4);
    hipMalloc(reinterpret_cast<void**>(&dk), kc.size() * 4);
    hipMalloc(reinterpret_cast<void**>(&dv), vc.size() * 4);
    hipMalloc(reinterpret_cast<void**>(&dout), q.size() * 4);
    hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dk, kc.data(), kc.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dv, vc.data(), vc.size() * 4, hipMemcpyHostToDevice);
  }
  ~Fixture() { hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dout); }
  bool Launch(std::uint32_t depth) {
    return gufo::llama_hip::LaunchLlamaAttention(
        dq, dk, dv, heads, kv, dim, depth - 1, kCtx, dout, nullptr);
  }
};

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void RunDim(std::uint32_t dim, double min_slope_gb_s) {
  Fixture f(dim);
  using namespace gufo::hip::detail;
  const auto before = SnapshotAttentionTelemetry();
  std::vector<double> curve_us;
  for (const std::uint32_t depth : kDepths) {
    constexpr float kSentinel = 1.0e30F;
    std::vector<float> sentinel(f.q.size(), kSentinel);
    hipMemcpy(f.dout, sentinel.data(), f.q.size() * 4,
              hipMemcpyHostToDevice);
    const bool ok = f.Launch(depth);
    hipDeviceSynchronize();
    std::vector<float> got(f.q.size());
    hipMemcpy(got.data(), f.dout, f.q.size() * 4, hipMemcpyDeviceToHost);
    std::size_t sentinel_left = 0;
    for (float v : got) sentinel_left += (v == kSentinel) ? 1 : 0;
    std::vector<double> oracle(f.q.size());
    double worst = 0.0;
    const std::uint32_t group = f.heads / f.kv;
    const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
    for (std::uint32_t h = 0; h < f.heads; ++h) {
      const std::uint32_t kvh = h / group;
      std::vector<double> sc(depth);
      double mx = -1e30;
      for (std::uint32_t t = 0; t < depth; ++t) {
        double dot = 0.0;
        for (std::uint32_t d = 0; d < dim; ++d)
          dot += static_cast<double>(f.q[h * dim + d]) *
                 f.kc[(static_cast<std::size_t>(kvh) * kCtx + t) * dim + d];
        sc[t] = dot * scale;
        mx = std::max(mx, sc[t]);
      }
      double denom = 0.0;
      for (auto& s : sc) { s = std::exp(s - mx); denom += s; }
      for (std::uint32_t d = 0; d < dim; ++d) {
        double acc = 0.0;
        for (std::uint32_t t = 0; t < depth; ++t)
          acc += (sc[t] / denom) *
                 f.vc[(static_cast<std::size_t>(kvh) * kCtx + t) * dim + d];
        oracle[h * dim + d] = acc;
        worst = std::max(worst, std::abs(acc - got[h * dim + d]));
      }
    }
    std::size_t gpu_argmax = 0;
    for (std::size_t i = 1; i < got.size(); ++i)
      if (got[i] > got[gpu_argmax]) gpu_argmax = i;
    long rank = 0;
    for (std::size_t i = 0; i < oracle.size(); ++i)
      if (oracle[i] > oracle[gpu_argmax]) ++rank;
    std::printf("REG82 llama dim %u depth %u rank %ld worst_abs_err %.3e "
                "sentinel_left %zu ok %d\n",
                dim, depth, rank, worst, sentinel_left, (int)ok);
    Check(ok && sentinel_left == 0 && rank == 0 && worst < kOracleGate,
          "oracle grade at depth", dim);

    for (int i = 0; i < 3; ++i) f.Launch(depth);
    hipDeviceSynchronize();
    std::vector<double> reps;
    for (int rep = 0; rep < 5; ++rep) {
      hipEvent_t t0, t1;
      hipEventCreate(&t0);
      hipEventCreate(&t1);
      hipEventRecord(t0);
      for (int i = 0; i < 20; ++i) f.Launch(depth);
      hipEventRecord(t1);
      hipEventSynchronize(t1);
      float ms = 0.0F;
      hipEventElapsedTime(&ms, t0, t1);
      reps.push_back(static_cast<double>(ms) * 1000.0 / 20.0);
      hipEventDestroy(t0);
      hipEventDestroy(t1);
    }
    const double us = Median(reps);
    curve_us.push_back(us);
    std::printf("REG82 llama dim %u depth %u median_us_per_dispatch %.2f\n",
                dim, depth, us);
  }
  Check(curve_us[1] >= 0.75 * curve_us[0] && curve_us[2] >= 0.75 * curve_us[1],
        "depth curve non-decreasing within tolerance", dim);
  const double bytes_per_token =
      static_cast<double>(f.kv) * dim * sizeof(float) * 2.0;
  const double marginal_gb_s =
      bytes_per_token * static_cast<double>(kDepths[2] - kDepths[1]) /
      (curve_us[2] - curve_us[1]) * 1e-3;  // B/us == 1e-3 GB/s
  std::printf("REG82 llama dim %u marginal_slope_gb_s %.2f\n", dim,
              marginal_gb_s);
  Check(curve_us[2] > curve_us[1] && marginal_gb_s >= min_slope_gb_s,
        "marginal slope above the collapse floor", dim);

  const auto after = SnapshotAttentionTelemetry();
  if (dim <= 256) {
    Check(after.fallback == before.fallback && after.fast > before.fast &&
              after.has_last && after.last.family == "llama" &&
              (after.last.kernel == "llama_templated" ||
               after.last.kernel == "llama_templated_dpp") &&
              after.last.head_dim == dim,
          "templated fast path recorded with shape, no fallback", dim);
  } else {
    Check(after.fallback > before.fallback && after.has_last_fallback &&
              after.last_fallback.family == "llama" &&
              (after.last_fallback.kernel == "llama_generic" ||
               after.last_fallback.kernel == "llama_generic_dpp") &&
              after.last_fallback.head_dim == dim,
          "generic road recorded with shape in last_fallback", dim);
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  using namespace gufo::hip::detail;
  ConfigureAttentionTelemetry(AttentionTelemetryMode::kFull);
  ResetAttentionTelemetry();
  for (std::uint32_t dim : {64u, 96u, 128u, 256u})
    RunDim(dim, kSlopeFloorTemplatedGbPerSec);
  RunDim(512u, kSlopeFloorGenericGbPerSec);
  std::printf(failures == 0 ? "REG82 LLAMA PASS\n" : "REG82 LLAMA FAIL (%d)\n",
              failures);
  return failures == 0 ? 0 : 1;
}
