// F16-079: prefill/decode attention consistency for the llama family.
//
// The llama GPU forward runs ONE attention entry (LaunchLlamaAttention)
// in both modes, but the two modes reach it through different cache
// traffic, which is exactly where a prefill-right/decode-wrong split
// would hide: prefill stores the whole chunk with one batched
// LaunchLlamaStoreKv and then attends token by token (gpu_forward.cpp
// prefill), decode stores one token per step and attends immediately
// (gpu_forward.cpp decode). This test drives both production patterns
// over the same synthetic sequence, for every admitted head_dim
// (64/96/128/256 templated + 512 generic register-blocked, F16-070),
// 3 independent synthetic layers per shape, and requires:
//   * the batched-store and per-token-store caches to be BIT-
//     IDENTICAL (a store that lands a row in the wrong slot fails
//     here even if attention would mask it), and
//   * per (layer, token) cosine 1.00 within the filed band between
//     the prefill-pattern output and the decode-pattern output.
// Outputs are sentinel-filled before every launch: a silent no-op
// dispatch fails. Run under GUFO_F16_074_DPP_EXP=0/1 to grade both
// softmax reduction modes (F16-074), as attention_context_test does.
// The model-level per-layer hidden bisect (real weights, GEMM prefill
// vs GEMV decode) remains llama_gpu_forward_test; this leg covers the
// attention shapes that fixture (head_dim 64) cannot.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/families/llama/kernels/ops.hpp"
#include <hip/hip_runtime.h>

namespace {

int failures = 0;
constexpr std::uint32_t kCtx = 1024;
constexpr std::uint32_t kTokens = 37;  // not a multiple of any tile
constexpr std::uint32_t kLayers = 3;
constexpr std::uint32_t kHeads = 8;
constexpr std::uint32_t kKv = 2;
constexpr double kCosGate = 0.9999;  // cosine 1.00 +/- band
constexpr float kSentinel = 1.0e30F;
double worst_cos = 1.0;
std::uint32_t worst_dim = 0, worst_layer = 0, worst_token = 0;

double Cosine(const float* a, const float* b, std::size_t n) {
  double da = 0.0, db = 0.0, dd = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    da += static_cast<double>(a[i]) * a[i];
    db += static_cast<double>(b[i]) * b[i];
    dd += static_cast<double>(a[i]) * b[i];
  }
  return dd / std::sqrt(da * db);
}

bool Attend(const float* q, const float* kc, const float* vc,
            std::uint32_t dim, std::uint32_t pos, float* out,
            std::vector<float>& host_out) {
  std::vector<float> sentinel(host_out.size(), kSentinel);
  hipMemcpy(out, sentinel.data(), host_out.size() * 4,
            hipMemcpyHostToDevice);
  const bool ok = gufo::llama_hip::LaunchLlamaAttention(
      q, kc, vc, kHeads, kKv, dim, pos, kCtx, out, nullptr);
  hipDeviceSynchronize();
  hipMemcpy(host_out.data(), out, host_out.size() * 4,
            hipMemcpyDeviceToHost);
  return ok;
}

void CheckDim(std::uint32_t dim) {
  const std::size_t qw = std::size_t{kHeads} * dim;
  const std::size_t kvw = std::size_t{kKv} * dim;
  const std::size_t cache_elems = std::size_t{kKv} * kCtx * dim;
  float *dq = nullptr, *dk = nullptr, *dv = nullptr;
  float *kca = nullptr, *vca = nullptr, *kcb = nullptr, *vcb = nullptr;
  float* dout = nullptr;
  hipMalloc(reinterpret_cast<void**>(&dq), kTokens * qw * 4);
  hipMalloc(reinterpret_cast<void**>(&dk), kTokens * kvw * 4);
  hipMalloc(reinterpret_cast<void**>(&dv), kTokens * kvw * 4);
  hipMalloc(reinterpret_cast<void**>(&kca), cache_elems * 4);
  hipMalloc(reinterpret_cast<void**>(&vca), cache_elems * 4);
  hipMalloc(reinterpret_cast<void**>(&kcb), cache_elems * 4);
  hipMalloc(reinterpret_cast<void**>(&vcb), cache_elems * 4);
  hipMalloc(reinterpret_cast<void**>(&dout), qw * 4);

  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    std::mt19937 rng(7900 + dim * 131 + layer * 17);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    std::vector<float> q(kTokens * qw), kk(kTokens * kvw),
        vv(kTokens * kvw);
    for (auto& v : q) v = dist(rng);
    for (auto& v : kk) v = dist(rng);
    for (auto& v : vv) v = dist(rng);
    hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dk, kk.data(), kk.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dv, vv.data(), vv.size() * 4, hipMemcpyHostToDevice);
    hipMemset(kca, 0, cache_elems * 4);
    hipMemset(vca, 0, cache_elems * 4);
    hipMemset(kcb, 0, cache_elems * 4);
    hipMemset(vcb, 0, cache_elems * 4);

    // Prefill pattern: one batched store of all tokens, then attend.
    if (!gufo::llama_hip::LaunchLlamaStoreKv(dk, dv, kca, vca, kKv, dim,
                                             /*pos0=*/0, kTokens, kCtx,
                                             nullptr)) {
      std::printf("CONS79 dim %u layer %u: batched store rejected\n", dim,
                  layer);
      ++failures;
      continue;
    }
    std::vector<std::vector<float>> pre(kTokens, std::vector<float>(qw));
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      if (!Attend(dq + t * qw, kca, vca, dim, t, dout, pre[t])) {
        std::printf("CONS79 dim %u layer %u token %u: prefill attend "
                    "rejected\n", dim, layer, t);
        ++failures;
      }
    }
    // Decode pattern: store one token, attend, repeat.
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      if (!gufo::llama_hip::LaunchLlamaStoreKv(dk + t * kvw, dv + t * kvw,
                                               kcb, vcb, kKv, dim, t, 1,
                                               kCtx, nullptr)) {
        std::printf("CONS79 dim %u layer %u token %u: decode store "
                    "rejected\n", dim, layer, t);
        ++failures;
        continue;
      }
      std::vector<float> dec(qw);
      if (!Attend(dq + t * qw, kcb, vcb, dim, t, dout, dec)) {
        std::printf("CONS79 dim %u layer %u token %u: decode attend "
                    "rejected\n", dim, layer, t);
        ++failures;
        continue;
      }
      std::size_t sentinel_left = 0;
      for (float v : dec) sentinel_left += (v == kSentinel) ? 1 : 0;
      if (sentinel_left != 0) {
        std::printf("CONS79 dim %u layer %u token %u: %zu sentinel slots "
                    "left (silent no-op)\n", dim, layer, t, sentinel_left);
        ++failures;
        continue;
      }
      const double c = Cosine(pre[t].data(), dec.data(), qw);
      if (c < worst_cos) {
        worst_cos = c;
        worst_dim = dim;
        worst_layer = layer;
        worst_token = t;
      }
      if (c < kCosGate) {
        std::printf("CONS79 dim %u layer %u token %u cosine %.6f < gate "
                    "%.4f\n", dim, layer, t, c, kCosGate);
        ++failures;
      }
    }
    // The two stores must have produced bit-identical caches.
    std::vector<float> ka(cache_elems), kb(cache_elems), va(cache_elems),
        vb(cache_elems);
    hipMemcpy(ka.data(), kca, cache_elems * 4, hipMemcpyDeviceToHost);
    hipMemcpy(kb.data(), kcb, cache_elems * 4, hipMemcpyDeviceToHost);
    hipMemcpy(va.data(), vca, cache_elems * 4, hipMemcpyDeviceToHost);
    hipMemcpy(vb.data(), vcb, cache_elems * 4, hipMemcpyDeviceToHost);
    if (std::memcmp(ka.data(), kb.data(), cache_elems * 4) != 0 ||
        std::memcmp(va.data(), vb.data(), cache_elems * 4) != 0) {
      std::printf("CONS79 dim %u layer %u: batched vs per-token store "
                  "caches differ\n", dim, layer);
      ++failures;
    }
  }
  hipFree(dq); hipFree(dk); hipFree(dv);
  hipFree(kca); hipFree(vca); hipFree(kcb); hipFree(vcb); hipFree(dout);
  std::printf("CONS79 dim %u done, worst cosine so far %.6f\n", dim,
              worst_cos);
}

}  // namespace

int main() {
  for (std::uint32_t dim : {64u, 96u, 128u, 256u, 512u}) CheckDim(dim);
  std::printf("CONS79 llama worst cosine %.6f at dim %u layer %u token %u "
              "gate %.4f\n", worst_cos, worst_dim, worst_layer, worst_token,
              kCosGate);
  if (failures != 0) {
    std::printf("LLAMA PREFILL/DECODE CONSISTENCY: FAIL (%d legs)\n",
                failures);
    return 1;
  }
  std::printf("LLAMA PREFILL/DECODE CONSISTENCY: PASS\n");
  return 0;
}
