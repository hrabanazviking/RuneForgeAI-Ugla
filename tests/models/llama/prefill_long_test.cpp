// F16-093: long-prompt prefill (16k-64k) scaling for the llama
// family. Prefill at serve-realistic long prompts is where the
// d8192-class collapses lived (F16-006/F16-012). This battery
// profiles the two production llama prefill attention roads --
// head_dim 128 GQA group-batched (F16-092, the Ministral/Llama-3
// shape 32/8/128) and head_dim 64 batched (F16-091, the SmolLM2
// shape 32/32/64) -- as full causal prefills from position 0 at
// rows 16384 / 32768 / 65536 (post-F16-075, whose oracle legs
// proved the kernels correct to depth 65536), and files the
// scaling table: total time, rows/s, TFLOPS (QK+PV causal), and
// per-token time, whose doubling ratio exposes any superlinear
// term beyond attention's inherent O(N) per token. Fidelity is
// validate-prefill at 16384: a 512-row segment ending at depth
// 16384 graded vs the FP64 oracle in the A-111 prefill band
// (dim 128) and byte-identical vs the serial oracle (dim 64).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/families/llama/kernels/ops.hpp"
#include <hip/hip_runtime.h>

namespace {
int failures = 0;
constexpr double kA111Band = 1e-2;

struct Fixture {
  std::uint32_t heads, kv, dim, ctx;
  std::vector<float> q, kc, vc;
  float *dq = nullptr, *dk = nullptr, *dv = nullptr;
  Fixture(std::uint32_t h, std::uint32_t k, std::uint32_t d, std::uint32_t c,
          std::uint32_t rows)
      : heads(h), kv(k), dim(d), ctx(c) {
    std::mt19937 rng(93 + d * 131 + h * 7 + k);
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

bool LaunchRoad(const Fixture& f, std::uint32_t pos0, std::uint32_t rows,
                float* dout) {
  if (f.dim == 128) {
    return gufo::llama_hip::LaunchLlamaPrefillGqaAttention(
        f.dq, f.dk, f.dv, f.heads, f.kv, f.dim, pos0, rows, f.ctx, dout,
        nullptr);
  }
  return gufo::llama_hip::LaunchLlamaPrefillAttention(
      f.dq, f.dk, f.dv, f.heads, f.kv, f.dim, pos0, rows, f.ctx, dout,
      nullptr);
}

const char* RoadName(std::uint32_t dim) {
  return dim == 128 ? "llama_prefill_gqa_grouped" : "llama_prefill_batched";
}

double OracleErr(const Fixture& f, const std::vector<float>& got,
                 std::uint32_t t, std::uint32_t h, std::uint32_t pos0) {
  const std::uint32_t dim = f.dim;
  const std::uint32_t pos = pos0 + t;
  const std::uint32_t kvh = h / (f.heads / f.kv);
  const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
  std::vector<double> s(pos + 1);
  double mx = -1e300;
  for (std::uint32_t i = 0; i <= pos; ++i) {
    double dot = 0;
    for (std::uint32_t d = 0; d < dim; ++d) {
      dot += static_cast<double>(
                 f.q[(static_cast<std::size_t>(t) * f.heads + h) * dim + d]) *
             static_cast<double>(
                 f.kc[(static_cast<std::size_t>(kvh) * f.ctx + i) * dim + d]);
    }
    s[i] = dot * scale;
    mx = std::max(mx, s[i]);
  }
  double sum = 0;
  for (auto& v : s) { v = std::exp(v - mx); sum += v; }
  double err = 0;
  for (std::uint32_t d = 0; d < dim; ++d) {
    double acc = 0;
    for (std::uint32_t i = 0; i <= pos; ++i) {
      acc += s[i] * static_cast<double>(
                        f.vc[(static_cast<std::size_t>(kvh) * f.ctx + i) * dim + d]);
    }
    const double ref = acc / sum;
    const double g = got[(static_cast<std::size_t>(t) * f.heads + h) * dim + d];
    err = std::max(err, std::fabs(ref - g));
  }
  return err;
}

void Validate16384(std::uint32_t heads, std::uint32_t kv, std::uint32_t dim) {
  constexpr std::uint32_t kCtx = 16384;
  constexpr std::uint32_t kRows = 512;
  constexpr std::uint32_t kPos0 = kCtx - kRows;
  Fixture f(heads, kv, dim, kCtx, kRows);
  const std::size_t qw = static_cast<std::size_t>(heads) * dim;
  float* d_serial = nullptr;
  float* d_road = nullptr;
  hipMalloc(reinterpret_cast<void**>(&d_serial), f.q.size() * 4);
  hipMalloc(reinterpret_cast<void**>(&d_road), f.q.size() * 4);
  const std::vector<float> sentinel(f.q.size(), 1.0e30F);
  hipMemcpy(d_serial, sentinel.data(), f.q.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(d_road, sentinel.data(), f.q.size() * 4, hipMemcpyHostToDevice);
  bool ok = true;
  for (std::uint32_t t = 0; t < kRows; ++t) {
    ok = gufo::llama_hip::LaunchLlamaAttention(
             f.dq + t * qw, f.dk, f.dv, heads, kv, dim, kPos0 + t, f.ctx,
             d_serial + t * qw, nullptr) &&
         ok;
  }
  gufo::hip::detail::ResetAttentionTelemetry();
  const bool rok = LaunchRoad(f, kPos0, kRows, d_road);
  hipDeviceSynchronize();
  const auto snap = gufo::hip::detail::SnapshotAttentionTelemetry();
  const bool tele_ok = snap.has_last && snap.last.kernel == RoadName(dim) &&
                       snap.fallback == 0;
  std::vector<float> a(f.q.size()), b(f.q.size());
  hipMemcpy(a.data(), d_serial, f.q.size() * 4, hipMemcpyDeviceToHost);
  hipMemcpy(b.data(), d_road, f.q.size() * 4, hipMemcpyDeviceToHost);
  bool pass = ok && rok && tele_ok;
  if (dim == 64) {
    const bool identical = std::memcmp(a.data(), b.data(), f.q.size() * 4) == 0;
    std::printf("validate16384 dim %u heads %u kv %u serial_ok %d road_ok %d "
                "memcmp %s telemetry %s %s\n",
                dim, heads, kv, (int)ok, (int)rok,
                identical ? "BYTE-IDENTICAL" : "DIFFERS",
                tele_ok ? "ok" : "BAD", (identical && pass) ? "PASS" : "FAIL");
    pass = pass && identical;
  } else {
    double serial_err = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
      serial_err = std::max(serial_err, static_cast<double>(std::fabs(a[i] - b[i])));
    double oracle_err = 0;
    const std::uint32_t sample_rows[] = {0, kRows / 3, kRows / 2, kRows - 1};
    for (std::uint32_t t : sample_rows)
      for (std::uint32_t h = 0; h < heads; h += std::max(1u, heads / 4))
        oracle_err = std::max(oracle_err, OracleErr(f, b, t, h, kPos0));
    std::printf("validate16384 dim %u heads %u kv %u serial_ok %d road_ok %d "
                "oracle_max_abs %.3e (A-111 band %.0e) serial_max_abs %.3e "
                "telemetry %s %s\n",
                dim, heads, kv, (int)ok, (int)rok, oracle_err, kA111Band,
                serial_err, tele_ok ? "ok" : "BAD",
                (pass && oracle_err <= kA111Band) ? "PASS" : "FAIL");
    pass = pass && oracle_err <= kA111Band;
  }
  if (!pass) failures++;
  hipFree(d_serial);
  hipFree(d_road);
}

struct BenchRow { double ms; };

BenchRow Bench(std::uint32_t heads, std::uint32_t kv, std::uint32_t dim,
               std::uint32_t rows, int reps) {
  Fixture f(heads, kv, dim, rows, rows);
  float* dout = nullptr;
  hipMalloc(reinterpret_cast<void**>(&dout), f.q.size() * 4);
  const std::vector<float> sentinel(f.q.size(), 1.0e30F);
  hipMemcpy(dout, sentinel.data(), f.q.size() * 4, hipMemcpyHostToDevice);
  auto run_once = [&]() {
    gufo::hip::detail::ResetAttentionTelemetry();
    hipEvent_t a, b;
    hipEventCreate(&a);
    hipEventCreate(&b);
    hipEventRecord(a);
    const bool ok = LaunchRoad(f, 0, rows, dout);
    hipEventRecord(b);
    hipDeviceSynchronize();
    float ms = 0;
    hipEventElapsedTime(&ms, a, b);
    hipEventDestroy(a);
    hipEventDestroy(b);
    const auto snap = gufo::hip::detail::SnapshotAttentionTelemetry();
    if (!ok || !snap.has_last || snap.last.kernel != RoadName(dim) ||
        snap.fallback != 0) {
      std::printf("bench dim %u rows %u LAUNCH/TELEMETRY FAIL ok %d\n", dim,
                  rows, (int)ok);
      failures++;
    }
    return static_cast<double>(ms);
  };
  run_once();  // warm-up (untimed verdict, timed value discarded)
  double best = 1e300;
  for (int r = 0; r < reps; ++r) best = std::min(best, run_once());
  // Completion proof: the last row's output must be written (no
  // sentinel survives) and finite.
  std::vector<float> tail(static_cast<std::size_t>(heads) * dim);
  hipMemcpy(tail.data(), dout + (static_cast<std::size_t>(rows - 1) * heads * dim),
            tail.size() * 4, hipMemcpyDeviceToHost);
  bool written = true;
  for (float v : tail) written = written && std::isfinite(v) && v != 1.0e30F;
  const double flops =
      static_cast<double>(rows) * (rows + 1) / 2.0 * heads * dim * 4.0;
  const double tf = flops / (best / 1e3) / 1e12;
  std::printf("pp dim %u heads %u kv %u rows %u reps %d best_ms %.1f "
              "rows_per_s %.0f TF %.3f us_per_token %.1f written %s\n",
              dim, heads, kv, rows, reps, best, rows / (best / 1e3), tf,
              best * 1e3 / rows, written ? "yes" : "NO");
  if (!written) failures++;
  hipFree(dout);
  return {best};
}

void ScalingTable(std::uint32_t heads, std::uint32_t kv, std::uint32_t dim) {
  const BenchRow r16 = Bench(heads, kv, dim, 16384, 2);
  const BenchRow r32 = Bench(heads, kv, dim, 32768, 2);
  const BenchRow r64 = Bench(heads, kv, dim, 65536, 1);
  const double pt16 = r16.ms / 16384, pt32 = r32.ms / 32768, pt64 = r64.ms / 65536;
  std::printf("scaling dim %u us_per_token 16384 %.1f 32768 %.1f (x%.3f) "
              "65536 %.1f (x%.3f) -- pure attention is x2.000 per doubling; "
              "excess over x2 is the superlinear term\n",
              dim, pt16 * 1e3, pt32 * 1e3, pt32 / pt16, pt64 * 1e3,
              pt64 / pt32);
}
}  // namespace

int main() {
  hipSetDevice(0);
  Validate16384(32, 8, 128);
  Validate16384(32, 32, 64);
  ScalingTable(32, 8, 128);
  ScalingTable(32, 32, 64);
  std::printf("F16-093 long-prefill %s (failures %d)\n",
              failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
