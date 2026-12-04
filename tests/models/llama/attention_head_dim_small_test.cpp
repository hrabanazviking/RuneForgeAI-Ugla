// F16-072: small-head (64 / 96) llama attention -- kernel extension +
// silent-no-op audit. head_dim 64 was already a templated
// instantiation (block width == head_dim, scalar-register
// accumulator); this slice adds the templated head_dim 96
// instantiation and proves BOTH shapes -- plus 80, an in-between
// shape that stays on the generic register-blocked panel path -- at
// decode positions spanning multiple 2048-position softmax tiles,
// against a double-precision CPU reference (the Aesir bisect method:
// the kernel isolated per shape, graded vs the oracle, never
// inferred from prefill). The output buffer is pre-filled with a
// sentinel before every launch: a silent no-op dispatch would leave
// the sentinel standing and fail loudly here.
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
      {64, 64, false},    // templated scalar path (pre-existing)
      {96, 96, false},    // templated scalar path (F16-072)
      {128, 128, false},  // templated scalar path
      {256, 256, false},  // templated scalar path
      {80, 64, true},     // generic, 2 panels (register-blocked)
      {384, 64, true},    // generic, 6 panels (F16-070 gate shape)
  };
  for (const Case& c : cases) {
    const bool block_ok = LlamaAttentionBlockWidth(c.dim) == c.block;
    const bool pred_ok =
        LlamaAttentionUsesRegisterBlockedAccumulator(c.dim) == c.blocked;
    std::printf("predicate dim %u block %u blocked %d (expect block %u "
                "blocked %d) %s\n",
                c.dim, LlamaAttentionBlockWidth(c.dim),
                (int)LlamaAttentionUsesRegisterBlockedAccumulator(c.dim),
                c.block, (int)c.blocked,
                (block_ok && pred_ok) ? "ok" : "MISMATCH");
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
  constexpr float kSentinel = 1.0e30F;
  for (std::uint32_t pos : {10u, 500u, 2047u, 4095u, 5000u}) {
    std::vector<float> sentinel(f.q.size(), kSentinel);
    hipMemcpy(f.dout, sentinel.data(), f.q.size() * 4,
              hipMemcpyHostToDevice);
    const bool ok = gufo::llama_hip::LaunchLlamaAttention(
        f.dq, f.dk, f.dv, f.heads, f.kv, dim, pos, f.ctx, f.dout, nullptr);
    hipDeviceSynchronize();
    std::vector<float> got(f.q.size());
    hipMemcpy(got.data(), f.dout, f.q.size() * 4, hipMemcpyDeviceToHost);
    std::size_t sentinel_left = 0;
    for (float v : got) sentinel_left += (v == kSentinel) ? 1 : 0;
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
    std::printf("dim %u pos %u ok %d worst_abs_err %.3e sentinel_left %zu\n",
                dim, pos, (int)ok, worst, sentinel_left);
    if (!ok || worst > 1e-5 || sentinel_left != 0) failures++;
  }
}

}  // namespace

int main() {
  CheckPredicate();
  CheckCorrectness(64);
  CheckCorrectness(96);
  CheckCorrectness(80);
  std::printf(failures == 0 ? "ALL OK\n" : "FAILURES %d\n", failures);
  return failures == 0 ? 0 : 1;
}
