// F16-070: wide-head fallback register-blocked accumulator.
// Synthetic head_dim 384 / 512 cases for the llama family's generic
// attention launch (AttentionKernel<0>, block width 64): before this
// slice those shapes accumulated through a dynamically indexed local
// array (the ~2.2x spill trap recorded in llama_ops.hip); now the
// head is processed in block-width panels, each panel's accumulator
// a scalar register. This test (a) asserts the host shape predicate
// admits exactly the intended shapes to the blocked path -- the
// fast path is claimed by predicate, never by silence -- and
// (b) grades the GPU result against a double-precision CPU
// reference at the existing attention test's 1e-5 band, across
// positions that span multiple 2048-position softmax tiles.
// `bench` mode times the same launches (us/launch) for the
// speed-vs-array-accumulator leg; it is not a ctest.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/families/llama/kernels/ops.hpp"
#include <hip/hip_runtime.h>

namespace {

int failures = 0;

void CheckPredicate() {
  using gufo::llama_hip::LlamaAttentionBlockWidth;
  using gufo::llama_hip::LlamaAttentionUsesRegisterBlockedAccumulator;
  struct Case { std::uint32_t dim; std::uint32_t block; bool blocked; };
  const Case cases[] = {
      {64, 64, false},    // templated scalar path
      {128, 128, false},  // templated scalar path
      {256, 256, false},  // templated scalar path
      {320, 64, true},    // generic, 5 panels
      {384, 64, true},    // generic, 6 panels (gate shape)
      {512, 64, true},    // generic, 8 panels (gate shape)
      {1024, 64, true},   // generic, 16 panels (cap edge)
      {1088, 64, false},  // beyond the cap: legacy array path
      {2048, 64, false},  // beyond the cap: legacy array path
  };
  for (const Case& c : cases) {
    const bool block_ok = LlamaAttentionBlockWidth(c.dim) == c.block;
    const bool pred_ok =
        LlamaAttentionUsesRegisterBlockedAccumulator(c.dim) == c.blocked;
    std::printf("predicate dim %u block %u blocked %d (expect %d) %s\n",
                c.dim, LlamaAttentionBlockWidth(c.dim),
                (int)LlamaAttentionUsesRegisterBlockedAccumulator(c.dim),
                (int)c.blocked, (block_ok && pred_ok) ? "ok" : "MISMATCH");
    if (!block_ok || !pred_ok) failures++;
  }
}

struct Fixture {
  std::uint32_t dim;
  std::uint32_t heads = 8;
  std::uint32_t kv = 2;
  std::uint32_t ctx = 8192;
  std::vector<float> q, kc, vc;
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
  explicit Fixture(std::uint32_t d) : dim(d) {
    std::mt19937 rng(11 + d);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    q.resize(static_cast<std::size_t>(heads) * dim);
    kc.resize(static_cast<std::size_t>(kv) * ctx * dim);
    vc.resize(static_cast<std::size_t>(kv) * ctx * dim);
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
};

void CheckCorrectness(std::uint32_t dim) {
  Fixture f(dim);
  for (std::uint32_t pos : {10u, 500u, 2047u, 4095u, 5000u}) {
    const bool ok = gufo::llama_hip::LaunchLlamaAttention(
        f.dq, f.dk, f.dv, f.heads, f.kv, dim, pos, f.ctx, f.dout, nullptr);
    hipDeviceSynchronize();
    std::vector<float> got(f.q.size());
    hipMemcpy(got.data(), f.dout, f.q.size() * 4, hipMemcpyDeviceToHost);
    double worst = 0.0;
    const std::uint32_t group = f.heads / f.kv;
    const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
    for (std::uint32_t h = 0; h < f.heads; ++h) {
      const std::uint32_t kvh = h / group;
      std::vector<double> sc(pos + 1);
      double mx = -1e30;
      for (std::uint32_t t = 0; t <= pos; ++t) {
        double dot = 0.0;
        for (std::uint32_t d = 0; d < dim; ++d)
          dot += static_cast<double>(f.q[h * dim + d]) *
                 f.kc[(static_cast<std::size_t>(kvh) * f.ctx + t) * dim + d];
        sc[t] = dot * scale;
        mx = std::max(mx, sc[t]);
      }
      double denom = 0.0;
      for (auto& s : sc) { s = std::exp(s - mx); denom += s; }
      for (std::uint32_t d = 0; d < dim; ++d) {
        double acc = 0.0;
        for (std::uint32_t t = 0; t <= pos; ++t)
          acc += (sc[t] / denom) *
                 f.vc[(static_cast<std::size_t>(kvh) * f.ctx + t) * dim + d];
        worst = std::max(worst, std::abs(acc - got[h * dim + d]));
      }
    }
    std::printf("dim %u pos %u ok %d worst_abs_err %.3e\n", dim, pos,
                (int)ok, worst);
    if (!ok || worst > 1e-5) failures++;
  }
}

void Bench(std::uint32_t dim, std::uint32_t pos) {
  Fixture f(dim);
  for (int i = 0; i < 20; ++i)
    gufo::llama_hip::LaunchLlamaAttention(f.dq, f.dk, f.dv, f.heads, f.kv,
                                          dim, pos, f.ctx, f.dout, nullptr);
  hipDeviceSynchronize();
  hipEvent_t start, stop;
  hipEventCreate(&start);
  hipEventCreate(&stop);
  const int reps = 200;
  hipEventRecord(start);
  for (int i = 0; i < reps; ++i)
    gufo::llama_hip::LaunchLlamaAttention(f.dq, f.dk, f.dv, f.heads, f.kv,
                                          dim, pos, f.ctx, f.dout, nullptr);
  hipEventRecord(stop);
  hipDeviceSynchronize();
  float ms = 0.0F;
  hipEventElapsedTime(&ms, start, stop);
  std::printf("bench dim %u pos %u: %.2f us/launch (%d reps)\n", dim, pos,
              (ms * 1000.0) / reps, reps);
  hipEventDestroy(start);
  hipEventDestroy(stop);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    Bench(384, 2047);
    Bench(384, 8191 - 1);
    Bench(512, 2047);
    Bench(512, 8191 - 1);
    return 0;
  }
  CheckPredicate();
  CheckCorrectness(384);
  CheckCorrectness(512);
  CheckCorrectness(320);
  if (failures != 0) {
    std::printf("LLAMA WIDE-HEAD ATTENTION: FAIL (%d)\n", failures);
    return 1;
  }
  std::printf("LLAMA WIDE-HEAD ATTENTION: PASS\n");
  return 0;
}
