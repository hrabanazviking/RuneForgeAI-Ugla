// F16-081: llama attention path proof. LaunchLlamaAttention previously
// recorded NOTHING: a shape that missed the templated instantiations
// {64, 96, 128, 256} took the generic AttentionKernel<0> road in
// silence. This gate launches a templated shape and a FORCED FALLBACK
// shape (head_dim 80, generic road) and asserts both appear in the
// attention telemetry snapshot with kernel + shape named -- a silent
// fallback fails the suite from now on.
#include <cstdio>
#include <random>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/families/llama/kernels/ops.hpp"

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  std::printf("%s: %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

bool Launch(std::uint32_t dim, std::uint32_t pos) {
  constexpr std::uint32_t kHeads = 8;
  constexpr std::uint32_t kKv = 2;
  constexpr std::uint32_t kCtx = 8192;
  std::mt19937 rng(11 + dim);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  std::vector<float> q(static_cast<std::size_t>(kHeads) * dim);
  std::vector<float> kc(static_cast<std::size_t>(kKv) * kCtx * dim);
  std::vector<float> vc(static_cast<std::size_t>(kKv) * kCtx * dim);
  for (auto& v : q) v = dist(rng);
  for (auto& v : kc) v = dist(rng);
  for (auto& v : vc) v = dist(rng);
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
  hipMalloc(reinterpret_cast<void**>(&dq), q.size() * 4);
  hipMalloc(reinterpret_cast<void**>(&dk), kc.size() * 4);
  hipMalloc(reinterpret_cast<void**>(&dv), vc.size() * 4);
  hipMalloc(reinterpret_cast<void**>(&dout), q.size() * 4);
  hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dk, kc.data(), kc.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dv, vc.data(), vc.size() * 4, hipMemcpyHostToDevice);
  const bool ok = gufo::llama_hip::LaunchLlamaAttention(
      dq, dk, dv, kHeads, kKv, dim, pos, kCtx, dout, nullptr);
  hipDeviceSynchronize();
  hipFree(dq);
  hipFree(dk);
  hipFree(dv);
  hipFree(dout);
  return ok;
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
  Check(Launch(128, 100), "templated launch runs");
  auto snap = SnapshotAttentionTelemetry();
  Check(snap.total == 1 && snap.fast == 1 && snap.fallback == 0 &&
            snap.has_last && snap.last.family == "llama" &&
            snap.last.kernel == "llama_templated" &&
            snap.last.head_dim == 128 && snap.last.heads == 8 &&
            snap.last.kv_heads == 2 && snap.last.sequence_length == 101,
        "fast path recorded with kernel + shape");
  Check(Launch(80, 100), "forced-fallback launch runs");
  snap = SnapshotAttentionTelemetry();
  Check(snap.total == 2 && snap.fast == 1 && snap.fallback == 1 &&
            snap.has_last_fallback &&
            snap.last_fallback.kernel == "llama_generic" &&
            snap.last_fallback.head_dim == 80,
        "forced fallback visible in telemetry with its shape");
  std::printf(failures == 0 ? "ALL OK\n" : "FAILURES %d\n", failures);
  return failures == 0 ? 0 : 1;
}
