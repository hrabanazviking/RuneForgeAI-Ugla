// F16-091: batched prefill attention for llama head_dim {64, 96}.
// The F16-085 census left the llama small-head shapes (S3 SmolLM2
// (32,32,64), S2 synth (8,8,64), and the templated 96 road) in the
// scalar-fallback column: prefill ran the single-query decode kernel
// once per token. The batched road (LaunchLlamaPrefillAttention)
// launches one block per (token, head) running the serial kernel's
// exact arithmetic, so the roadmap fidelity for this slice --
// byte-identical vs the scalar oracle -- is graded by memcmp
// against the per-token LaunchLlamaAttention loop itself, on shapes
// spanning MHA/GQA and positions crossing the 2048 softmax tile.
// The bench leg files the numbers that move the shapes out of the
// scalar-fallback column.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/families/llama/kernels/ops.hpp"
#include <hip/hip_runtime.h>

namespace {
int failures = 0;

struct Fixture {
  std::uint32_t heads, kv, dim, ctx;
  std::vector<float> q, kc, vc;
  float *dq = nullptr, *dk = nullptr, *dv = nullptr;
  Fixture(std::uint32_t h, std::uint32_t k, std::uint32_t d, std::uint32_t c,
          std::uint32_t rows)
      : heads(h), kv(k), dim(d), ctx(c) {
    std::mt19937 rng(91 + d * 131 + h);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    q.resize(static_cast<std::size_t>(rows) * heads * dim);
    kc.resize(static_cast<std::size_t>(kv) * ctx * dim);
    vc.resize(static_cast<std::size_t>(kv) * ctx * dim);
    for (auto& v : q) v = dist(rng);
    for (auto& v : kc) v = dist(rng);
    for (auto& v : vc) v = dist(rng);
    hipMalloc(reinterpret_cast<void**>(&dq), q.size() * 4);
    hipMalloc(reinterpret_cast<void**>(&dk), kc.size() * 4);
    hipMalloc(reinterpret_cast<void**>(&dv), vc.size() * 4);
    hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dk, kc.data(), kc.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dv, vc.data(), vc.size() * 4, hipMemcpyHostToDevice);
  }
  ~Fixture() { hipFree(dq); hipFree(dk); hipFree(dv); }
};

void CheckIdentical(std::uint32_t heads, std::uint32_t kv, std::uint32_t dim,
                    std::uint32_t pos0, std::uint32_t rows) {
  Fixture f(heads, kv, dim, 8192, rows);
  const std::size_t qw = static_cast<std::size_t>(heads) * dim;
  float* d_serial = nullptr;
  float* d_batched = nullptr;
  hipMalloc(reinterpret_cast<void**>(&d_serial), f.q.size() * 4);
  hipMalloc(reinterpret_cast<void**>(&d_batched), f.q.size() * 4);
  const std::vector<float> sentinel(f.q.size(), 1.0e30F);
  hipMemcpy(d_serial, sentinel.data(), f.q.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(d_batched, sentinel.data(), f.q.size() * 4, hipMemcpyHostToDevice);
  bool ok = true;
  for (std::uint32_t t = 0; t < rows; ++t) {
    ok = gufo::llama_hip::LaunchLlamaAttention(
             f.dq + t * qw, f.dk, f.dv, heads, kv, dim, pos0 + t, f.ctx,
             d_serial + t * qw, nullptr) &&
         ok;
  }
  gufo::hip::detail::ResetAttentionTelemetry();
  const bool bok = gufo::llama_hip::LaunchLlamaPrefillAttention(
      f.dq, f.dk, f.dv, heads, kv, dim, pos0, rows, f.ctx, d_batched, nullptr);
  hipDeviceSynchronize();
  const auto snap = gufo::hip::detail::SnapshotAttentionTelemetry();
  const bool tele_ok = snap.has_last && snap.last.kernel == "llama_prefill_batched" &&
                       snap.fallback == 0;
  std::vector<float> a(f.q.size()), b(f.q.size());
  hipMemcpy(a.data(), d_serial, f.q.size() * 4, hipMemcpyDeviceToHost);
  hipMemcpy(b.data(), d_batched, f.q.size() * 4, hipMemcpyDeviceToHost);
  const bool identical = std::memcmp(a.data(), b.data(), f.q.size() * 4) == 0;
  std::printf("identical heads %u kv %u dim %u pos0 %u rows %u serial_ok %d "
              "batched_ok %d memcmp %s telemetry %s\n",
              heads, kv, dim, pos0, rows, (int)ok, (int)bok,
              identical ? "BYTE-IDENTICAL" : "DIFFERS", tele_ok ? "ok" : "BAD");
  if (!ok || !bok || !identical || !tele_ok) failures++;
  hipFree(d_serial);
  hipFree(d_batched);
}

float TimeMs(bool batched, Fixture& f, std::uint32_t rows, float** dout) {
  const std::size_t qw = static_cast<std::size_t>(f.heads) * f.dim;
  hipEvent_t a, b;
  hipEventCreate(&a);
  hipEventCreate(&b);
  hipEventRecord(a);
  if (batched) {
    gufo::llama_hip::LaunchLlamaPrefillAttention(f.dq, f.dk, f.dv, f.heads,
                                                 f.kv, f.dim, 0, rows, f.ctx,
                                                 *dout, nullptr);
  } else {
    for (std::uint32_t t = 0; t < rows; ++t)
      gufo::llama_hip::LaunchLlamaAttention(f.dq + t * qw, f.dk, f.dv, f.heads,
                                            f.kv, f.dim, t, f.ctx,
                                            *dout + t * qw, nullptr);
  }
  hipEventRecord(b);
  hipDeviceSynchronize();
  float ms = 0;
  hipEventElapsedTime(&ms, a, b);
  hipEventDestroy(a);
  hipEventDestroy(b);
  return ms;
}

void Bench(std::uint32_t heads, std::uint32_t kv, std::uint32_t dim,
           std::uint32_t rows, int serial_reps, int batched_reps) {
  Fixture f(heads, kv, dim, 8192, rows);
  float* dout = nullptr;
  hipMalloc(reinterpret_cast<void**>(&dout), f.q.size() * 4);
  TimeMs(false, f, rows, &dout);  // warm-up both roads
  TimeMs(true, f, rows, &dout);
  float s_ms = 1e30F, b_ms = 1e30F;
  for (int i = 0; i < serial_reps; ++i)
    s_ms = std::min(s_ms, TimeMs(false, f, rows, &dout));
  for (int i = 0; i < batched_reps; ++i)
    b_ms = std::min(b_ms, TimeMs(true, f, rows, &dout));
  const double flops =
      4.0 * heads * dim * (static_cast<double>(rows) * (rows + 1) / 2.0);
  std::printf("bench heads %u kv %u dim %u rows %u serial %.2f ms "
              "(%.0f rows/s, %.3f TF) batched %.2f ms (%.0f rows/s, "
              "%.3f TF) speedup %.2fx\n",
              heads, kv, dim, rows, s_ms, rows / (s_ms / 1e3),
              flops / (s_ms / 1e3) / 1e12, b_ms, rows / (b_ms / 1e3),
              flops / (b_ms / 1e3) / 1e12, s_ms / b_ms);
  if (!(b_ms < s_ms)) failures++;
  hipFree(dout);
}
}  // namespace

int main() {
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || devs == 0) {
    std::printf("no HIP device; skip\n");
    return 77;
  }
  CheckIdentical(32, 32, 64, 0, 300);     // S3 SmolLM2 geometry
  CheckIdentical(8, 8, 64, 100, 129);     // S2 synth geometry
  CheckIdentical(32, 32, 64, 2500, 200);  // S3 across the 2048 tile edge
  CheckIdentical(8, 2, 96, 1900, 200);    // 96 GQA across the tile edge
  CheckIdentical(32, 8, 96, 0, 64);       // 96 GQA, group 4
  Bench(32, 32, 64, 512, 3, 5);
  Bench(32, 32, 64, 2048, 2, 5);
  Bench(32, 32, 64, 4096, 1, 5);
  Bench(8, 2, 96, 2048, 2, 5);
  std::printf(failures == 0 ? "PREFILL_SMALL PASS\n" : "PREFILL_SMALL FAIL %d\n",
              failures);
  return failures == 0 ? 0 : 1;
}
