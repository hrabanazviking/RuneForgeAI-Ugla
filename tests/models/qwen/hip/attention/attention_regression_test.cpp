// F16-082: decode attention regression battery -- qwen family.
// Phase 4 admitted (family, head_dim) pairs for qwen: (32 heads,
// 8 KV heads, head_dim 128, Zen shape) and (24 heads, 4 KV heads,
// head_dim 256, Qwen shape), both on the F16-KV graph decode path.
// For every admitted pair this battery files, in one standing test:
//   * a depth curve -- median us/dispatch at depths 512 / 4096 /
//     16384, timed with hipEvent over the production graph-path
//     LaunchAttention (device-pos overload, split-K scratch passed,
//     the exact entry decode_step.cpp uses);
//   * slope checks -- the curve must be non-decreasing within a
//     noise tolerance, and the marginal slope between the two deep
//     depths must imply a KV streaming bandwidth at or above the
//     per-shape filed floor (split-K shapes: 40 GB/s, far under
//     the ~180 GB/s measured at F16-077; the 256 online road has
//     its own latency-bound floor -- both are collapse catchers
//     resident contention cannot trip);
//   * an oracle grade at every depth -- FP64 CPU oracle over the
//     F16-rounded cache values (the F16-077 convention), gate
//     5e-4, so a fast-but-wrong dispatch fails loudly;
//   * a path proof -- the F16-081 attention telemetry must record
//     every leg on a fast road with this shape named, and the
//     fallback count must not move: a silent fallback is a suite
//     failure from F16-081 on, and this battery is where it bites.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

namespace {

constexpr std::uint32_t kCapacity = 17408;
constexpr std::uint32_t kDepths[] = {512, 4096, 16384};
constexpr double kOracleGate = 5e-4;
constexpr double kSlopeFloorFastGbPerSec = 40.0;
// The head_dim-256 graph road is the one-wave online kernel (no
// split-K for 256 in the graph path): latency-bound, not
// bandwidth-bound. First-battery marginal slope 4.31 GB/s; its
// floor is a collapse catcher at roughly a third of that.
constexpr double kSlopeFloorOnline256GbPerSec = 1.5;

float PatternK(std::size_t i) {
  return 0.07F * std::sin(static_cast<float>(i % 751) * 0.013F);
}
float PatternV(std::size_t i) {
  return 0.2F * std::cos(static_cast<float>(i % 509) * 0.017F);
}
float PatternQ(std::size_t i) {
  return 0.1F * std::sin(static_cast<float>((i % 257) + 1) * 0.023F);
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

int failures = 0;
void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "ok: " : "FAIL: ") << what << "\n";
  if (!ok) ++failures;
}

struct Shape {
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  const char* name;
  double min_slope_gb_s;
};

void RunShape(const Shape& s) {
  const std::size_t q_width = std::size_t{s.heads} * s.head_dim;
  const std::size_t kv_width = std::size_t{s.kv_heads} * s.head_dim;
  const std::size_t cache_elements = std::size_t{kCapacity} * kv_width;

  std::vector<float> h_q(q_width), h_k(kv_width), h_v(kv_width);
  for (std::size_t i = 0; i < q_width; ++i) h_q[i] = PatternQ(i);
  for (std::size_t i = 0; i < kv_width; ++i) {
    h_k[i] = PatternK(i);
    h_v[i] = PatternV(i);
  }
  std::vector<__half> half_k_cache(cache_elements), half_v_cache(cache_elements);
  std::vector<float> f_k_cache(cache_elements), f_v_cache(cache_elements);
  for (std::size_t i = 0; i < cache_elements; ++i) {
    half_k_cache[i] = __float2half_rn(PatternK(i));
    half_v_cache[i] = __float2half_rn(PatternV(i));
    f_k_cache[i] = __half2float(half_k_cache[i]);
    f_v_cache[i] = __half2float(half_v_cache[i]);
  }

  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
  void *d_k_cache = nullptr, *d_v_cache = nullptr;
  float* d_scratch = nullptr;
  std::uint32_t* d_pos = nullptr;
  HIP_CHECK(hipMalloc(&d_q, q_width * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k, kv_width * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v, kv_width * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out, q_width * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k_cache, cache_elements * sizeof(__half)));
  HIP_CHECK(hipMalloc(&d_v_cache, cache_elements * sizeof(__half)));
  HIP_CHECK(hipMalloc(
      &d_scratch,
      gufo::hip::detail::DecodeAttentionScratchElements(s.heads, s.head_dim) *
          sizeof(float)));
  HIP_CHECK(hipMalloc(&d_pos, sizeof(std::uint32_t)));
  HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_width * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k, h_k.data(), kv_width * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v, h_v.data(), kv_width * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k_cache, half_k_cache.data(),
                      cache_elements * sizeof(__half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v_cache, half_v_cache.data(),
                      cache_elements * sizeof(__half), hipMemcpyHostToDevice));

  const double scale = 1.0 / std::sqrt(static_cast<double>(s.head_dim));
  std::vector<float> output(q_width);
  std::vector<double> scores(kCapacity);
  std::vector<double> curve_us;

  using namespace gufo::hip::detail;
  ConfigureAttentionTelemetry(AttentionTelemetryMode::kFull);
  ResetAttentionTelemetry();

  for (const std::uint32_t depth : kDepths) {
    const std::uint32_t pos = depth - 1;
    HIP_CHECK(hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice));
    auto launch = [&] {
      gufo::hip::LaunchAttention(
          d_q, d_k, d_v, nullptr, nullptr, nullptr, d_k_cache, d_v_cache,
          d_out, 0, d_pos, kCapacity, s.heads, s.kv_heads, s.head_dim,
          nullptr, true, d_scratch);
    };

    launch();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(output.data(), d_out, q_width * sizeof(float),
                        hipMemcpyDeviceToHost));
    double max_diff = 0.0;
    for (std::uint32_t head = 0; head < s.heads; ++head) {
      const std::uint32_t kv_head = head / (s.heads / s.kv_heads);
      double max_score = -std::numeric_limits<double>::infinity();
      for (std::uint32_t token = 0; token < depth; ++token) {
        const std::size_t off =
            std::size_t{token} * kv_width + std::size_t{kv_head} * s.head_dim;
        double dot = 0.0;
        for (std::uint32_t dim = 0; dim < s.head_dim; ++dim)
          dot += static_cast<double>(h_q[std::size_t{head} * s.head_dim + dim]) *
                 f_k_cache[off + dim];
        scores[token] = dot * scale;
        max_score = std::max(max_score, scores[token]);
      }
      double denominator = 0.0;
      for (std::uint32_t token = 0; token < depth; ++token) {
        scores[token] = std::exp(scores[token] - max_score);
        denominator += scores[token];
      }
      for (std::uint32_t dim = 0; dim < s.head_dim; ++dim) {
        double acc = 0.0;
        for (std::uint32_t token = 0; token < depth; ++token) {
          const std::size_t off = std::size_t{token} * kv_width +
                                  std::size_t{kv_head} * s.head_dim;
          acc += scores[token] * f_v_cache[off + dim];
        }
        const double ref = acc / denominator;
        const double got = output[std::size_t{head} * s.head_dim + dim];
        if (!std::isfinite(got)) {
          Check(false, std::string(s.name) + " non-finite output at depth " +
                           std::to_string(depth));
          max_diff = std::numeric_limits<double>::infinity();
          break;
        }
        max_diff = std::max(max_diff, std::abs(got - ref));
      }
    }
    std::cout << "REG82 qwen " << s.name << " depth=" << depth
              << " oracle_max_diff=" << max_diff << "\n";
    Check(max_diff < kOracleGate,
          std::string(s.name) + " oracle grade at depth " +
              std::to_string(depth));

    for (int i = 0; i < 3; ++i) launch();
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<double> reps;
    for (int rep = 0; rep < 5; ++rep) {
      hipEvent_t t0, t1;
      HIP_CHECK(hipEventCreate(&t0));
      HIP_CHECK(hipEventCreate(&t1));
      HIP_CHECK(hipEventRecord(t0));
      for (int i = 0; i < 20; ++i) launch();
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
    std::cout << "REG82 qwen " << s.name << " depth=" << depth
              << " median_us_per_dispatch=" << us << "\n";
  }

  Check(curve_us[1] >= 0.75 * curve_us[0] && curve_us[2] >= 0.75 * curve_us[1],
        std::string(s.name) + " depth curve non-decreasing within tolerance");
  const double bytes_per_token =
      static_cast<double>(kv_width) * sizeof(__half) * 2.0;
  const double marginal_gb_s =
      bytes_per_token * static_cast<double>(kDepths[2] - kDepths[1]) /
      (curve_us[2] - curve_us[1]) * 1e-3;  // B/us == 1e-3 GB/s
  std::cout << "REG82 qwen " << s.name
            << " marginal_slope_gb_s=" << marginal_gb_s << "\n";
  Check(curve_us[2] > curve_us[1] && marginal_gb_s >= s.min_slope_gb_s,
        std::string(s.name) + " marginal slope above the collapse floor");

  const auto snap = SnapshotAttentionTelemetry();
  Check(snap.fallback == 0,
        std::string(s.name) + " no fallback recorded in telemetry");
  Check(snap.fast > 0 && snap.has_last && snap.last.family == "qwen" &&
            snap.last.head_dim == s.head_dim && snap.last.heads == s.heads &&
            snap.last.kv_heads == s.kv_heads,
        std::string(s.name) + " fast path recorded with kernel + shape");

  HIP_CHECK(hipFree(d_q));
  HIP_CHECK(hipFree(d_k));
  HIP_CHECK(hipFree(d_v));
  HIP_CHECK(hipFree(d_out));
  HIP_CHECK(hipFree(d_k_cache));
  HIP_CHECK(hipFree(d_v_cache));
  HIP_CHECK(hipFree(d_scratch));
  HIP_CHECK(hipFree(d_pos));
}

}  // namespace

int main() {
  RunShape({32, 8, 128, "zen-32/8/128", kSlopeFloorFastGbPerSec});
  RunShape({24, 4, 256, "qwen-24/4/256", kSlopeFloorOnline256GbPerSec});
  std::cout << (failures == 0 ? "REG82 QWEN PASS\n" : "REG82 QWEN FAIL\n");
  return failures == 0 ? 0 : 1;
}

#else
int main() { return 77; }
#endif
