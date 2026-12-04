// F16-077: long-context decode slope for the qwen head_dim-128 F16-KV
// graph decode path (F16-067 tiled / F16-068 split-K). The end-to-end
// bench cannot file depths past 32768 on the house Zen fixtures --
// their GGUF qwen3.context_length is 32768 and the executor refuses a
// larger requested context -- so this harness drives the production
// graph-path LaunchAttention (device-pos overload, the exact entry
// decode_step.cpp uses) directly at the Zen 4B shape (32 heads,
// 8 KV heads, head_dim 128, F16 KV) and times it at depths to 65536.
// Every timed depth is first graded against the FP64 CPU oracle over
// the F16-rounded cache values (the long_context_ops_test pattern),
// so a fast-but-wrong dispatch fails loudly instead of filing a slope.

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

#include "src/core/hip/hip_utils.hpp"
#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

namespace {

constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kKvHeads = 8;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kCapacity = 66560;
constexpr std::uint32_t kDepths[] = {8192, 16384, 24576, 32768, 49152, 65536};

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

}  // namespace

int main() {
  const std::size_t q_width = std::size_t{kHeads} * kHeadDim;
  const std::size_t kv_width = std::size_t{kKvHeads} * kHeadDim;
  const std::size_t cache_elements = std::size_t{kCapacity} * kv_width;

  std::vector<float> h_q(q_width), h_k(kv_width), h_v(kv_width);
  for (std::size_t i = 0; i < q_width; ++i) h_q[i] = PatternQ(i);
  for (std::size_t i = 0; i < kv_width; ++i) {
    h_k[i] = PatternK(i);
    h_v[i] = PatternV(i);
  }
  // Cache values are the F16-rounded patterns, so the oracle grades
  // attention arithmetic only (house long-context convention).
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
      gufo::hip::detail::DecodeAttentionScratchElements(kHeads, kHeadDim) *
          sizeof(float)));
  HIP_CHECK(hipMalloc(&d_pos, sizeof(std::uint32_t)));
  HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_width * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k, h_k.data(), kv_width * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v, h_v.data(), kv_width * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k_cache, half_k_cache.data(),
                      cache_elements * sizeof(__half),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v_cache, half_v_cache.data(),
                      cache_elements * sizeof(__half),
                      hipMemcpyHostToDevice));

  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
  std::vector<float> output(q_width);
  std::vector<double> scores(kCapacity);

  for (const std::uint32_t depth : kDepths) {
    const std::uint32_t pos = depth - 1;
    HIP_CHECK(hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice));

    auto launch = [&](float* scratch) {
      gufo::hip::LaunchAttention(
          d_q, d_k, d_v, nullptr, nullptr, nullptr, d_k_cache, d_v_cache,
          d_out, 0, d_pos, kCapacity, kHeads, kKvHeads, kHeadDim, nullptr,
          true, scratch);
    };

    // Oracle grade (split-K path), once per depth.
    launch(d_scratch);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(output.data(), d_out, q_width * sizeof(float),
                        hipMemcpyDeviceToHost));
    double max_diff = 0.0;
    for (std::uint32_t head = 0; head < kHeads; ++head) {
      const std::uint32_t kv_head = head / (kHeads / kKvHeads);
      double max_score = -std::numeric_limits<double>::infinity();
      for (std::uint32_t token = 0; token < depth; ++token) {
        const std::size_t off =
            std::size_t{token} * kv_width + std::size_t{kv_head} * kHeadDim;
        double dot = 0.0;
        for (std::uint32_t dim = 0; dim < kHeadDim; ++dim)
          dot += static_cast<double>(h_q[std::size_t{head} * kHeadDim + dim]) *
                 f_k_cache[off + dim];
        scores[token] = dot * scale;
        max_score = std::max(max_score, scores[token]);
      }
      double denominator = 0.0;
      for (std::uint32_t token = 0; token < depth; ++token) {
        scores[token] = std::exp(scores[token] - max_score);
        denominator += scores[token];
      }
      for (std::uint32_t dim = 0; dim < kHeadDim; ++dim) {
        double acc = 0.0;
        for (std::uint32_t token = 0; token < depth; ++token) {
          const std::size_t off = std::size_t{token} * kv_width +
                                  std::size_t{kv_head} * kHeadDim;
          acc += scores[token] * f_v_cache[off + dim];
        }
        const double ref = acc / denominator;
        const double got = output[std::size_t{head} * kHeadDim + dim];
        if (!std::isfinite(got)) {
          std::cerr << "SLOPE depth=" << depth << " non-finite output\n";
          return 1;
        }
        max_diff = std::max(max_diff, std::abs(got - ref));
      }
    }
    std::cout << "ORACLE depth=" << depth << " max_diff=" << max_diff << "\n";
    if (max_diff >= 5e-4) {
      std::cerr << "SLOPE depth=" << depth << " oracle mismatch\n";
      return 1;
    }
    // F16-078: grade BOTH dispatch variants against the FP64 oracle and
    // the F16-007 band extrapolated by its sqrt(K) rule (filed 8e-8 at
    // K=16384 for the attention output, F32 accumulate).
    const double band78 = 8e-8 * std::sqrt(static_cast<double>(depth) / 16384.0);
    std::cout << "NUM78 depth=" << depth << " path=splitk max_diff=" << max_diff
              << " band=" << band78 << "\n";
    if (max_diff > band78) {
      std::cerr << "NUM78 depth=" << depth << " splitk breaks F16-007 band\n";
      return 1;
    }
    launch(nullptr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(output.data(), d_out, q_width * sizeof(float),
                        hipMemcpyDeviceToHost));
    double max_diff_tiled = 0.0;
    for (std::uint32_t head = 0; head < kHeads; ++head) {
      const std::uint32_t kv_head = head / (kHeads / kKvHeads);
      double max_score = -std::numeric_limits<double>::infinity();
      for (std::uint32_t token = 0; token < depth; ++token) {
        const std::size_t off =
            std::size_t{token} * kv_width + std::size_t{kv_head} * kHeadDim;
        double dot = 0.0;
        for (std::uint32_t dim = 0; dim < kHeadDim; ++dim)
          dot += static_cast<double>(h_q[std::size_t{head} * kHeadDim + dim]) *
                 f_k_cache[off + dim];
        scores[token] = dot * scale;
        max_score = std::max(max_score, scores[token]);
      }
      double denominator = 0.0;
      for (std::uint32_t token = 0; token < depth; ++token) {
        scores[token] = std::exp(scores[token] - max_score);
        denominator += scores[token];
      }
      for (std::uint32_t dim = 0; dim < kHeadDim; ++dim) {
        double acc = 0.0;
        for (std::uint32_t token = 0; token < depth; ++token) {
          const std::size_t off = std::size_t{token} * kv_width +
                                  std::size_t{kv_head} * kHeadDim;
          acc += scores[token] * f_v_cache[off + dim];
        }
        const double ref = acc / denominator;
        const double got = output[std::size_t{head} * kHeadDim + dim];
        max_diff_tiled = std::max(max_diff_tiled, std::abs(got - ref));
      }
    }
    std::cout << "NUM78 depth=" << depth << " path=tiled max_diff=" << max_diff_tiled
              << " band=" << band78 << "\n";
    if (max_diff_tiled > band78) {
      std::cerr << "NUM78 depth=" << depth << " tiled breaks F16-007 band\n";
      return 1;
    }

    // Timing: 3 warmup + 5 reps x 20 launches, hipEvent, median rep.
    for (const bool splitk : {true, false}) {
      float* scratch = splitk ? d_scratch : nullptr;
      for (int i = 0; i < 3; ++i) launch(scratch);
      HIP_CHECK(hipDeviceSynchronize());
      std::vector<double> reps;
      for (int rep = 0; rep < 5; ++rep) {
        hipEvent_t t0, t1;
        HIP_CHECK(hipEventCreate(&t0));
        HIP_CHECK(hipEventCreate(&t1));
        HIP_CHECK(hipEventRecord(t0));
        for (int i = 0; i < 20; ++i) launch(scratch);
        HIP_CHECK(hipEventRecord(t1));
        HIP_CHECK(hipEventSynchronize(t1));
        float ms = 0.0F;
        HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
        reps.push_back(static_cast<double>(ms) * 1000.0 / 20.0);
        HIP_CHECK(hipEventDestroy(t0));
        HIP_CHECK(hipEventDestroy(t1));
      }
      std::cout << "SLOPE depth=" << depth
                << (splitk ? " path=splitk" : " path=tiled")
                << " median_us_per_dispatch=" << Median(reps) << "\n";
    }
  }

  HIP_CHECK(hipFree(d_q));
  HIP_CHECK(hipFree(d_k));
  HIP_CHECK(hipFree(d_v));
  HIP_CHECK(hipFree(d_out));
  HIP_CHECK(hipFree(d_k_cache));
  HIP_CHECK(hipFree(d_v_cache));
  HIP_CHECK(hipFree(d_scratch));
  HIP_CHECK(hipFree(d_pos));
  std::cout << "SLOPE77_KERNEL_PASS\n";
  return 0;
}

#else
int main() { return 77; }
#endif
