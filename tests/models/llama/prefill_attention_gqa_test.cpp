// F16-092: GQA-aware group-batched prefill tiling for llama head_dim
// 128. F16-091 left head_dim 128 prefill on the per-token loop, and
// both prefill schedules (per-token and F16-091's batched) re-load
// the same KV tile once per query head. The group-batched road
// (LaunchLlamaPrefillGqaAttention) launches one block per (token,
// kv_head) that walks the position tiles once for the whole group,
// so the schedule's KV traffic per prefill token drops by the group
// factor. Fidelity is the roadmap's A-111 band for this slice: the
// grouped output is graded against an FP64 oracle (band 1e-2, the
// suite's prefill band) on sampled rows, and its max abs error
// against the per-token serial oracle is filed alongside. The bench
// leg files pp gains and the schedule KV-traffic model at the
// roadmap's G=4 and G=6 shapes.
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
constexpr std::uint32_t kDim = 128;
constexpr double kA111Band = 1e-2;    // prefill band vs FP64 oracle
constexpr double kSerialBand = 1e-4;  // filed bound vs serial oracle

struct Fixture {
  std::uint32_t heads, kv, ctx;
  std::vector<float> q, kc, vc;
  float *dq = nullptr, *dk = nullptr, *dv = nullptr;
  Fixture(std::uint32_t h, std::uint32_t k, std::uint32_t c, std::uint32_t rows)
      : heads(h), kv(k), ctx(c) {
    std::mt19937 rng(92 + h * 131 + k);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    q.resize(static_cast<std::size_t>(rows) * heads * kDim);
    kc.resize(static_cast<std::size_t>(kv) * ctx * kDim);
    vc.resize(static_cast<std::size_t>(kv) * ctx * kDim);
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

// FP64 oracle for one (row, head): causal attention over the host
// fixture in double precision.
double OracleErr(const Fixture& f, const std::vector<float>& got,
                 std::uint32_t t, std::uint32_t h, std::uint32_t pos0) {
  const std::uint32_t pos = pos0 + t;
  const std::uint32_t kvh = h / (f.heads / f.kv);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
  std::vector<double> s(pos + 1);
  double mx = -1e300;
  for (std::uint32_t i = 0; i <= pos; ++i) {
    double dot = 0;
    for (std::uint32_t d = 0; d < kDim; ++d) {
      dot += static_cast<double>(
                 f.q[(static_cast<std::size_t>(t) * f.heads + h) * kDim + d]) *
             static_cast<double>(
                 f.kc[(static_cast<std::size_t>(kvh) * f.ctx + i) * kDim + d]);
    }
    s[i] = dot * scale;
    mx = std::max(mx, s[i]);
  }
  double sum = 0;
  for (auto& v : s) { v = std::exp(v - mx); sum += v; }
  double err = 0;
  for (std::uint32_t d = 0; d < kDim; ++d) {
    double acc = 0;
    for (std::uint32_t i = 0; i <= pos; ++i) {
      acc += s[i] * static_cast<double>(
                        f.vc[(static_cast<std::size_t>(kvh) * f.ctx + i) * kDim + d]);
    }
    const double ref = acc / sum;
    const double g =
        got[(static_cast<std::size_t>(t) * f.heads + h) * kDim + d];
    err = std::max(err, std::fabs(ref - g));
  }
  return err;
}

void CheckBand(std::uint32_t heads, std::uint32_t kv, std::uint32_t pos0,
               std::uint32_t rows) {
  Fixture f(heads, kv, 8192, rows);
  const std::size_t qw = static_cast<std::size_t>(heads) * kDim;
  float* d_serial = nullptr;
  float* d_grouped = nullptr;
  hipMalloc(reinterpret_cast<void**>(&d_serial), f.q.size() * 4);
  hipMalloc(reinterpret_cast<void**>(&d_grouped), f.q.size() * 4);
  const std::vector<float> sentinel(f.q.size(), 1.0e30F);
  hipMemcpy(d_serial, sentinel.data(), f.q.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(d_grouped, sentinel.data(), f.q.size() * 4, hipMemcpyHostToDevice);
  bool ok = true;
  for (std::uint32_t t = 0; t < rows; ++t) {
    ok = gufo::llama_hip::LaunchLlamaAttention(
             f.dq + t * qw, f.dk, f.dv, heads, kv, kDim, pos0 + t, f.ctx,
             d_serial + t * qw, nullptr) &&
         ok;
  }
  gufo::hip::detail::ResetAttentionTelemetry();
  const bool gok = gufo::llama_hip::LaunchLlamaPrefillGqaAttention(
      f.dq, f.dk, f.dv, heads, kv, kDim, pos0, rows, f.ctx, d_grouped, nullptr);
  hipDeviceSynchronize();
  const auto snap = gufo::hip::detail::SnapshotAttentionTelemetry();
  const bool tele_ok =
      snap.has_last && snap.last.kernel == "llama_prefill_gqa_grouped" &&
      snap.fallback == 0;
  std::vector<float> a(f.q.size()), b(f.q.size());
  hipMemcpy(a.data(), d_serial, f.q.size() * 4, hipMemcpyDeviceToHost);
  hipMemcpy(b.data(), d_grouped, f.q.size() * 4, hipMemcpyDeviceToHost);
  double serial_err = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    serial_err = std::max(serial_err,
                          static_cast<double>(std::fabs(a[i] - b[i])));
  }
  double oracle_err = 0;
  const std::uint32_t sample_rows[] = {0, rows / 3, rows / 2, rows - 1};
  for (std::uint32_t t : sample_rows) {
    for (std::uint32_t h = 0; h < heads; h += std::max(1u, heads / 4)) {
      oracle_err = std::max(oracle_err, OracleErr(f, b, t, h, pos0));
    }
  }
  const bool pass = ok && gok && tele_ok && oracle_err <= kA111Band &&
                    serial_err <= kSerialBand;
  std::printf("band heads %u kv %u G %u dim %u pos0 %u rows %u serial_ok %d "
              "grouped_ok %d oracle_max_abs %.3e (A-111 band %.0e) "
              "serial_max_abs %.3e telemetry %s %s\n",
              heads, kv, heads / kv, kDim, pos0, rows, (int)ok, (int)gok,
              oracle_err, kA111Band, serial_err, tele_ok ? "ok" : "BAD",
              pass ? "PASS" : "FAIL");
  if (!pass) failures++;
  hipFree(d_serial);
  hipFree(d_grouped);
}

void CheckDeclines() {
  Fixture f(24, 8, 8192, 4);  // group 3 shape
  float* dout = nullptr;
  hipMalloc(reinterpret_cast<void**>(&dout), f.q.size() * 4);
  const bool g3 = gufo::llama_hip::LaunchLlamaPrefillGqaAttention(
      f.dq, f.dk, f.dv, 24, 8, kDim, 0, 4, f.ctx, dout, nullptr);
  const bool g1 = gufo::llama_hip::LaunchLlamaPrefillGqaAttention(
      f.dq, f.dk, f.dv, 8, 8, kDim, 0, 4, f.ctx, dout, nullptr);
  const bool d64 = gufo::llama_hip::LaunchLlamaPrefillGqaAttention(
      f.dq, f.dk, f.dv, 32, 8, 64, 0, 4, f.ctx, dout, nullptr);
  const bool empty = gufo::llama_hip::LaunchLlamaPrefillGqaAttention(
      f.dq, f.dk, f.dv, 32, 8, kDim, 0, 0, f.ctx, dout, nullptr);
  std::printf("declines group3 %d group1 %d dim64 %d empty %d "
              "(all must be 0)\n",
              (int)g3, (int)g1, (int)d64, (int)empty);
  if (g3 || g1 || d64 || empty) failures++;
  hipFree(dout);
}

float TimeMs(bool grouped, Fixture& f, std::uint32_t rows, float** dout) {
  const std::size_t qw = static_cast<std::size_t>(f.heads) * kDim;
  hipEvent_t a, b;
  hipEventCreate(&a);
  hipEventCreate(&b);
  hipEventRecord(a);
  if (grouped) {
    gufo::llama_hip::LaunchLlamaPrefillGqaAttention(f.dq, f.dk, f.dv, f.heads,
                                                    f.kv, kDim, 0, rows, f.ctx,
                                                    *dout, nullptr);
  } else {
    for (std::uint32_t t = 0; t < rows; ++t) {
      gufo::llama_hip::LaunchLlamaAttention(f.dq + t * qw, f.dk, f.dv, f.heads,
                                            f.kv, kDim, t, f.ctx,
                                            *dout + t * qw, nullptr);
    }
  }
  hipEventRecord(b);
  hipDeviceSynchronize();
  float ms = 0;
  hipEventElapsedTime(&ms, a, b);
  hipEventDestroy(a);
  hipEventDestroy(b);
  return ms;
}

void Bench(std::uint32_t heads, std::uint32_t kv, std::uint32_t rows,
           int serial_reps, int grouped_reps) {
  Fixture f(heads, kv, 8192, rows);
  float* dout = nullptr;
  hipMalloc(reinterpret_cast<void**>(&dout), f.q.size() * 4);
  TimeMs(false, f, rows, &dout);  // warm-up both roads
  TimeMs(true, f, rows, &dout);
  float s_ms = 1e30F, b_ms = 1e30F;
  for (int i = 0; i < serial_reps; ++i) {
    s_ms = std::min(s_ms, TimeMs(false, f, rows, &dout));
  }
  for (int i = 0; i < grouped_reps; ++i) {
    b_ms = std::min(b_ms, TimeMs(true, f, rows, &dout));
  }
  const double flops =
      4.0 * heads * kDim * (static_cast<double>(rows) * (rows + 1) / 2.0);
  // Schedule KV traffic: per query token at position p, the per-head
  // schedules load (p+1) K+V rows for EACH of the G heads sharing the
  // kv head; the grouped schedule loads them once. Bytes per row of
  // K (or V) = kDim * 4.
  const std::uint32_t g = heads / kv;
  const double mean_pos = (static_cast<double>(rows) + 1.0) / 2.0;
  const double kv_per_token_grouped = mean_pos * 2 * kDim * 4;
  const double kv_per_token_perhead = kv_per_token_grouped * g;
  std::printf("bench heads %u kv %u G %u dim %u rows %u serial %.2f ms "
              "(%.0f rows/s, %.3f TF) grouped %.2f ms (%.0f rows/s, "
              "%.3f TF) speedup %.2fx kv_bytes_per_token per-head %.0f "
              "grouped %.0f ratio %.1fx\n",
              heads, kv, g, kDim, rows, s_ms, rows / (s_ms / 1e3),
              flops / (s_ms / 1e3) / 1e12, b_ms, rows / (b_ms / 1e3),
              flops / (b_ms / 1e3) / 1e12, s_ms / b_ms,
              kv_per_token_perhead, kv_per_token_grouped,
              kv_per_token_perhead / kv_per_token_grouped);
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
  CheckBand(32, 8, 0, 300);      // G=4, Llama-3-class geometry
  CheckBand(32, 8, 2500, 200);   // G=4 across the 1024/2048 tile edges
  CheckBand(24, 4, 0, 300);      // G=6
  CheckBand(24, 4, 1900, 200);   // G=6 across tile edges
  CheckBand(16, 2, 0, 64);       // G=8 sanity
  CheckDeclines();
  Bench(32, 8, 512, 3, 5);    // G=4
  Bench(32, 8, 2048, 2, 5);
  Bench(32, 8, 4096, 1, 5);
  Bench(24, 4, 512, 3, 5);    // G=6
  Bench(24, 4, 2048, 2, 5);
  Bench(24, 4, 4096, 1, 5);
  std::printf(failures == 0 ? "PREFILL_GQA PASS\n" : "PREFILL_GQA FAIL %d\n",
              failures);
  return failures == 0 ? 0 : 1;
}
