// F16-075: context 65536 admission -- KV + online-softmax kernel.
// The proven cap before this slice was 32768 (attention kernel test
// + the S-104 legs; see the kernel comment in llama_ops.hip). This
// test extends the proven range with S-104-style oracle legs at the
// two new depths, 49152 and 65536, plus a 32768 control leg inside
// the old proven range. Per (head_dim, depth) leg: the GPU kernel
// (LaunchLlamaAttention, one decode step at pos = depth-1 over a
// full 65536-slot F32 KV cache) is graded against the double-
// precision CPU oracle computed from the same Q/K/V:
//   rank -- rank of the GPU output's argmax element in the oracle's
//           ordering (0 = the oracle's own argmax; S-104 rank rule)
//   gap  -- worst |gpu - oracle| over the whole output, printed at
//           6 decimals (S-104 gap rule: must print 0.000000)
// The output buffer is sentinel-filled before every launch: a
// silent no-op dispatch leaves the sentinel standing and fails.
// Shapes: head_dim 64 (templated scalar path), 128 (the headline
// shape of the kernel128 test), 512 (generic register-blocked panel
// path, F16-070). Run under GUFO_F16_074_DPP_EXP=0/1 to grade both
// softmax reduction modes of the same kernel.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/families/llama/kernels/ops.hpp"
#include <hip/hip_runtime.h>

namespace {

int failures = 0;
constexpr std::uint32_t kCtx = 65536;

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
};

void CheckDepth(std::uint32_t dim, std::uint32_t depth) {
  Fixture f(dim);
  const std::uint32_t pos = depth - 1;
  constexpr float kSentinel = 1.0e30F;
  std::vector<float> sentinel(f.q.size(), kSentinel);
  hipMemcpy(f.dout, sentinel.data(), f.q.size() * 4,
            hipMemcpyHostToDevice);
  const bool ok = gufo::llama_hip::LaunchLlamaAttention(
      f.dq, f.dk, f.dv, f.heads, f.kv, dim, pos, kCtx, f.dout, nullptr);
  hipDeviceSynchronize();
  std::vector<float> got(f.q.size());
  hipMemcpy(got.data(), f.dout, f.q.size() * 4, hipMemcpyDeviceToHost);
  std::size_t sentinel_left = 0;
  for (float v : got) sentinel_left += (v == kSentinel) ? 1 : 0;
  // Double-precision CPU oracle (the Aesir bisect method).
  std::vector<double> oracle(f.q.size());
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
               f.kc[(static_cast<std::size_t>(kvh) * kCtx + t) * dim + d];
      sc[t] = dot * scale;
      mx = std::max(mx, sc[t]);
    }
    double denom = 0.0;
    for (auto& s : sc) { s = std::exp(s - mx); denom += s; }
    for (std::uint32_t d = 0; d < dim; ++d) {
      double acc = 0.0;
      for (std::uint32_t t = 0; t <= pos; ++t)
        acc += (sc[t] / denom) *
               f.vc[(static_cast<std::size_t>(kvh) * kCtx + t) * dim + d];
      oracle[h * dim + d] = acc;
      worst = std::max(worst, std::abs(acc - got[h * dim + d]));
    }
  }
  // S-104 rank: rank of the GPU argmax element in the oracle order.
  std::size_t gpu_argmax = 0, oracle_argmax = 0;
  for (std::size_t i = 1; i < got.size(); ++i)
    if (got[i] > got[gpu_argmax]) gpu_argmax = i;
  for (std::size_t i = 1; i < oracle.size(); ++i)
    if (oracle[i] > oracle[oracle_argmax]) oracle_argmax = i;
  long rank = 0;
  for (std::size_t i = 0; i < oracle.size(); ++i)
    if (oracle[i] > oracle[gpu_argmax]) ++rank;
  // F16-078 band: F16-007 filed attention-output bound 8e-8 at
  // K=16384, extrapolated by its sqrt(K) accumulation rule.
  const double band = 8e-8 * std::sqrt(static_cast<double>(depth) / 16384.0);
  std::printf("dim %u depth %u rank %ld gap %.6f worst_abs_err %.3e "
              "band %.3e sentinel_left %zu ok %d\n",
              dim, depth, rank, worst, worst, band, sentinel_left, (int)ok);
  if (!ok || sentinel_left != 0 || rank != 0 || worst > band) ++failures;
}

}  // namespace

int main() {
  for (std::uint32_t dim : {64u, 128u, 512u}) {
    CheckDepth(dim, 16384);  // F16-078: the F16-007 band anchor depth
    CheckDepth(dim, 32768);  // control: inside the old proven range
    CheckDepth(dim, 49152);
    CheckDepth(dim, 65536);
  }
  if (failures != 0) {
    std::printf("LLAMA ATTENTION CONTEXT 65536: FAIL (%d legs)\n", failures);
    return 1;
  }
  std::printf("LLAMA ATTENTION CONTEXT 65536: PASS\n");
  return 0;
}
