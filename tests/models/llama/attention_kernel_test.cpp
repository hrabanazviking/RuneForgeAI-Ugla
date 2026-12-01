// Regression test for the M1 length-leg find (2026-11-30): the
// attention kernel's softmax pass rewrote scores in place from every
// thread while other threads still read them for the max/denominator
// -- a race invisible at short positions and corrupting from ~pos
// 100. GPU AttentionKernel vs CPU reference on random Q/K/V at
// several positions (single KV head group of 4); any position with
// worst_abs_err above 1e-5 fails the test. SR1: positions beyond
// 16384 added -- the old full-score-row kernel could not launch
// there at all (its dynamic shared request was max_context floats);
// the online-softmax kernel must stay exact at 24576 and 32768.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "src/families/llama/kernels/ops.hpp"
#include <hip/hip_runtime.h>

static int failures = 0;

int main() {
  const std::uint32_t kHeads = 32, kKv = 8, kDim = 128, kCtx = 32768;
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  std::vector<float> q(kHeads * kDim), kc(kKv * kCtx * kDim), vc(kKv * kCtx * kDim);
  for (auto& v : q) v = dist(rng);
  for (auto& v : kc) v = dist(rng);
  for (auto& v : vc) v = dist(rng);
  float *dq, *dk, *dv, *dout;
  hipMalloc(reinterpret_cast<void**>(&dq), q.size() * 4);
  hipMalloc(reinterpret_cast<void**>(&dk), kc.size() * 4);
  hipMalloc(reinterpret_cast<void**>(&dv), vc.size() * 4);
  hipMalloc(reinterpret_cast<void**>(&dout), q.size() * 4);
  hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dk, kc.data(), kc.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dv, vc.data(), vc.size() * 4, hipMemcpyHostToDevice);
  for (std::uint32_t pos : {10u, 63u, 100u, 127u, 128u, 191u, 500u, 16383u,
                            24575u, 32767u}) {
    const bool ok = gufo::llama_hip::LaunchLlamaAttention(
        dq, dk, dv, kHeads, kKv, kDim, pos, kCtx, dout, nullptr);
    hipDeviceSynchronize();
    std::vector<float> got(q.size());
    hipMemcpy(got.data(), dout, q.size() * 4, hipMemcpyDeviceToHost);
    double worst = 0.0;
    const std::uint32_t group = kHeads / kKv;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kDim));
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      const std::uint32_t kvh = h / group;
      std::vector<double> sc(pos + 1);
      double mx = -1e30;
      for (std::uint32_t t = 0; t <= pos; ++t) {
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d)
          dot += static_cast<double>(q[h * kDim + d]) * kc[(kvh * kCtx + t) * kDim + d];
        sc[t] = dot * scale;
        mx = std::max(mx, sc[t]);
      }
      double denom = 0.0;
      for (auto& s : sc) { s = std::exp(s - mx); denom += s; }
      for (std::uint32_t d = 0; d < kDim; ++d) {
        double acc = 0.0;
        for (std::uint32_t t = 0; t <= pos; ++t)
          acc += (sc[t] / denom) * vc[(kvh * kCtx + t) * kDim + d];
        worst = std::max(worst, std::abs(acc - got[h * kDim + d]));
      }
    }
    std::printf("pos %4u ok %d worst_abs_err %.3e\n", pos, (int) ok, worst);
    if (!ok || worst > 1e-5) failures++;
  }
  if (failures != 0) {
    std::printf("LLAMA ATTENTION KERNEL: FAIL (%d positions)\n", failures);
    return 1;
  }
  std::printf("LLAMA ATTENTION KERNEL: PASS\n");
  return 0;
}
