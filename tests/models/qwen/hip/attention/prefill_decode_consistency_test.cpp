// F16-079: prefill/decode attention consistency for the qwen family.
//
// The house was bitten by prefill-right/decode-wrong (the silent
// no-op); this test makes consistency a standing battery rule, not a
// memory. For every admitted qwen attention shape, a synthetic
// sequence is run two ways over the SAME F16 KV cache the prefill
// kernel packed:
//   PREFILL: LaunchBatchedAttentionTile (and, on the 24/4/256 shape,
//            LaunchQwenWmmaAttention) over all N tokens at once.
//   DECODE:  the production graph decode entry (device-pos
//            LaunchAttention, the exact overload decode_step.cpp
//            uses) one token at a time, in both dispatch variants
//            (split-K with scratch, tiled without), skip_kv_write
//            set so decode reads the prefill-packed cache.
// Per (layer, token) the prefill row and the decode row must agree
// at cosine 1.00 within the filed band (kCosGate). "Layer" here is
// an independent synthetic layer (own RNG stream, own cache), the
// kernel-level analogue of the per-layer hidden-state bisect; the
// model-level llama bisect lives in llama_gpu_forward_test and the
// llama kernel leg of this slice. Decode outputs are sentinel-
// filled before every launch: a silent no-op dispatch fails.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip/hip_utils.hpp"
#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

namespace {

constexpr std::uint32_t kTokens = 37;  // not a multiple of any tile
constexpr std::uint32_t kMaxContext = 128;
constexpr std::uint32_t kLayers = 3;
constexpr double kCosGate = 0.9999;    // cosine 1.00 +/- band
constexpr float kSentinel = 1.0e30F;

int failures = 0;
double worst_cos = 1.0;
char worst_tag[128] = "";

void Track(double cos, const char* tag, std::uint32_t layer,
           std::uint32_t token) {
  if (cos < worst_cos) {
    worst_cos = cos;
    std::snprintf(worst_tag, sizeof(worst_tag), "%s layer %u token %u",
                  tag, layer, token);
  }
  if (cos < kCosGate) {
    std::cerr << "CONS79 FAIL " << tag << " layer " << layer << " token "
              << token << " cosine " << cos << " < gate " << kCosGate
              << "\n";
    ++failures;
  }
}

double Cosine(const float* a, const float* b, std::size_t n) {
  double da = 0.0, db = 0.0, dd = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    da += static_cast<double>(a[i]) * a[i];
    db += static_cast<double>(b[i]) * b[i];
    dd += static_cast<double>(a[i]) * b[i];
  }
  return dd / std::sqrt(da * db);
}

float Pat(std::size_t i, std::uint32_t seed, float amp, float freq) {
  return amp * std::sin(static_cast<float>((i + seed * 977) % 751) * freq);
}

struct Shape {
  std::uint32_t heads, kv, dim;
  const char* name;
  bool wmma;
};

void RunShape(const Shape& s) {
  const std::size_t qw = std::size_t{s.heads} * s.dim;
  const std::size_t kvw = std::size_t{s.kv} * s.dim;
  const std::size_t cache_elems = std::size_t{s.kv} * kMaxContext * s.dim;
  const std::size_t scratch_elems =
      gufo::hip::detail::DecodeAttentionScratchElements(s.heads, s.dim);

  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  float *d_kc = nullptr, *d_vc = nullptr, *d_out = nullptr;
  float *d_dec = nullptr, *d_scratch = nullptr;
  void *d_kf16 = nullptr, *d_vf16 = nullptr;
  std::uint32_t* d_pos = nullptr;
  HIP_CHECK(hipMalloc(&d_q, kTokens * qw * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k, kTokens * kvw * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v, kTokens * kvw * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_kc, cache_elems * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_vc, cache_elems * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_kf16, cache_elems * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_vf16, cache_elems * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_out, kTokens * qw * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_dec, qw * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_scratch, scratch_elems * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_pos, sizeof(std::uint32_t)));

  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    std::vector<float> h_q(kTokens * qw), h_k(kTokens * kvw),
        h_v(kTokens * kvw);
    for (std::size_t i = 0; i < h_q.size(); ++i)
      h_q[i] = Pat(i, layer + 1, 0.10F, 0.023F);
    for (std::size_t i = 0; i < h_k.size(); ++i) {
      h_k[i] = Pat(i, layer + 11, 0.07F, 0.013F);
      h_v[i] = Pat(i, layer + 21, 0.20F, 0.017F);
    }
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    // Each prefill variant packs its own caches; decode then reads
    // that variant's F16 cache, so the comparison is prefill-vs-
    // decode over identical cache bytes.
    const int variants = s.wmma ? 2 : 1;
    for (int variant = 0; variant < variants; ++variant) {
      const char* tag = variant == 0 ? "tile" : "wmma";
      HIP_CHECK(hipMemset(d_kc, 0, cache_elems * sizeof(float)));
      HIP_CHECK(hipMemset(d_vc, 0, cache_elems * sizeof(float)));
      HIP_CHECK(hipMemset(d_kf16, 0, cache_elems * sizeof(std::uint16_t)));
      HIP_CHECK(hipMemset(d_vf16, 0, cache_elems * sizeof(std::uint16_t)));
      HIP_CHECK(hipMemset(d_out, 0, kTokens * qw * sizeof(float)));
      bool launched = false;
      if (variant == 0) {
        launched = gufo::hip::LaunchBatchedAttentionTile(
            d_q, d_k, d_v, nullptr, d_kc, d_vc, d_kf16, d_vf16, d_out,
            /*layer_idx=*/0, /*start_pos=*/0, kTokens, kMaxContext,
            s.heads, s.kv, s.dim, nullptr);
      } else {
        launched = gufo::hip::LaunchQwenWmmaAttention(
            d_q, d_k, d_v, nullptr, d_kc, d_vc, d_kf16, d_vf16, d_out,
            /*layer_idx=*/0, /*start_pos=*/0, kTokens, kMaxContext,
            s.heads, s.kv, s.dim, nullptr);
      }
      if (!launched) {
        std::cerr << "CONS79 FAIL " << s.name << " " << tag
                  << " prefill rejected the shape\n";
        ++failures;
        continue;
      }
      HIP_CHECK(hipDeviceSynchronize());
      std::vector<float> prefill(kTokens * qw);
      HIP_CHECK(hipMemcpy(prefill.data(), d_out,
                          prefill.size() * sizeof(float),
                          hipMemcpyDeviceToHost));

      for (const bool splitk : {true, false}) {
        const std::string dtag =
            std::string(s.name) + "/" + tag + (splitk ? "/splitk" : "/tiled");
        for (std::uint32_t t = 0; t < kTokens; ++t) {
          HIP_CHECK(hipMemcpy(d_pos, &t, sizeof(t), hipMemcpyHostToDevice));
          std::vector<float> sentinel(qw, kSentinel);
          HIP_CHECK(hipMemcpy(d_dec, sentinel.data(), qw * sizeof(float),
                              hipMemcpyHostToDevice));
          gufo::hip::LaunchAttention(
              d_q + t * qw, d_k + t * kvw, d_v + t * kvw, nullptr, nullptr,
              nullptr, d_kf16, d_vf16, d_dec, /*layer_idx=*/0, d_pos,
              kMaxContext, s.heads, s.kv, s.dim, nullptr,
              /*skip_kv_write=*/true, splitk ? d_scratch : nullptr);
          HIP_CHECK(hipGetLastError());
          HIP_CHECK(hipDeviceSynchronize());
          std::vector<float> dec(qw);
          HIP_CHECK(hipMemcpy(dec.data(), d_dec, qw * sizeof(float),
                              hipMemcpyDeviceToHost));
          std::size_t sentinel_left = 0;
          for (float v : dec) sentinel_left += (v == kSentinel) ? 1 : 0;
          if (sentinel_left != 0) {
            std::cerr << "CONS79 FAIL " << dtag << " layer " << layer
                      << " token " << t << ": decode left " << sentinel_left
                      << " sentinel slots (silent no-op)\n";
            ++failures;
            continue;
          }
          Track(Cosine(&prefill[t * qw], dec.data(), qw), dtag.c_str(),
                layer, t);
          for (std::uint32_t h = 0; h < s.heads; ++h) {
            Track(Cosine(&prefill[t * qw + h * s.dim], &dec[h * s.dim],
                         s.dim),
                  (dtag + "/head").c_str(), layer, t);
          }
        }
      }
    }
  }
  for (void* p : {static_cast<void*>(d_q), static_cast<void*>(d_k),
                  static_cast<void*>(d_v), static_cast<void*>(d_kc),
                  static_cast<void*>(d_vc), static_cast<void*>(d_kf16),
                  static_cast<void*>(d_vf16), static_cast<void*>(d_out),
                  static_cast<void*>(d_dec), static_cast<void*>(d_scratch),
                  static_cast<void*>(d_pos)}) {
    HIP_CHECK(hipFree(p));
  }
  std::cout << "CONS79 shape " << s.name << " done, worst cosine so far "
            << worst_cos << " at " << worst_tag << "\n";
}

}  // namespace

int main() {
  RunShape({32, 8, 128, "qwen-zen-32/8/128", false});
  RunShape({24, 4, 256, "qwen-24/4/256", true});
  std::cout << "CONS79 qwen worst cosine " << worst_cos << " at " << worst_tag
            << " gate " << kCosGate << "\n";
  if (failures != 0) {
    std::cout << "QWEN PREFILL/DECODE CONSISTENCY: FAIL (" << failures
              << " legs)\n";
    return 1;
  }
  std::cout << "QWEN PREFILL/DECODE CONSISTENCY: PASS\n";
  return 0;
}

#else
int main() { return 77; }
#endif
