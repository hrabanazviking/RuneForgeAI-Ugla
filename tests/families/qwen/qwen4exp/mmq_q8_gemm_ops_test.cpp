// Q4-018 oracle + bench for the Q8_0 dense GEMM (prefill) scope of the
// qwen4exp_mmq library ported in Q4-017.
//
// Q4-017 proved qwen4exp_mmq_q8_0_dense only at N=1 (GEMV). This test
// grades the same entry at prefill shapes: batched token counts
// N=32/128/512 (real prefill chunk sizes: 32 = small prompt chunk,
// 128 = typical prefill tile, 512 = long-prompt chunk) at the real
// geometry dense shapes of Q4-017 (M x K = 2048x2048 hidden,
// 8192x2048 fused qkv_gate width, 2048x8192 down width, 256x2048 hc).
//
//   Leg A (GEMM vs FP64 reference): worst |out - FP64 reference over
//     dequantized weights x raw F32 inputs|, gated relative to the
//     reference scale at < 1e-2 -- upstream Run()'s tier tolerance,
//     as Q4-017 Leg A (the gap is the shared Q8_1 activation
//     quantization inside the dense entry).
//   Leg B (row consistency): each batched row vs the N=1 GEMV result
//     for the same row/weights. Worst diff reported plainly; graded
//     against the same 1e-2 relative tolerance (NOT assumed
//     byte-exact; the byte-exact row count is reported too).
//   Leg C (bench): median wall for the GEMM entry at the prefill
//     shapes, printed, not gated; tokens/s and GFLOP/s reported.
//
// Fixtures MakeWeights/Uniform are verbatim from upstream
// projection_ops_test.cpp @ 3a21d3c3, as in Q4-017.
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int g_checks = 0;
void Require(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) throw std::runtime_error(what);
}
void CheckHip(hipError_t e, const char* op) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(e));
}
// --- upstream fixtures, verbatim from projection_ops_test.cpp @ 3a21d3c3 ---
std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}
float Uniform(std::uint32_t* state, float scale) {
  return scale *
         static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                            32768) /
         32768.0F;
}
struct Q8Weights {
  std::vector<std::uint8_t> blocks;
  std::vector<float> values;
};
Q8Weights MakeWeights(std::size_t m, std::size_t k, std::uint32_t seed,
                      bool reference_values = true) {
  Q8Weights w;
  w.blocks.resize(m * (k / 32) * 34);
  if (reference_values) w.values.resize(m * k);
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t b = 0; b < k / 32; ++b) {
      float raw[32];
      float max_abs = 0.0F;
      for (float& v : raw) {
        v = Uniform(&seed, 1.0F);
        max_abs = std::max(max_abs, std::abs(v));
      }
      const __half d = __float2half(max_abs / 127.0F);
      const float df = __half2float(d);
      std::uint8_t* block = w.blocks.data() + (r * (k / 32) + b) * 34;
      std::memcpy(block, &d, 2);
      for (std::size_t i = 0; i < 32; ++i) {
        const auto qv = static_cast<std::int8_t>(
            std::lround(df != 0.0F ? raw[i] / df : 0.0F));
        block[2 + i] = static_cast<std::uint8_t>(qv);
        if (reference_values) w.values[r * k + b * 32 + i] = df * static_cast<float>(qv);
      }
    }
  }
  return w;
}
// --- end upstream fixtures ---
struct DevBuf {
  void* p = nullptr;
  explicit DevBuf(std::size_t bytes) { CheckHip(hipMalloc(&p, bytes), "hipMalloc"); }
  ~DevBuf() { (void)hipFree(p); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

// Grades one (M,K,N) GEMM case against the FP64 reference and, for
// consistency_rows tokens, against per-token N=1 GEMV launches.
void LegAB(std::size_t m, std::size_t k, int n, std::uint32_t seed,
           int consistency_rows) {
  const Q8Weights w = MakeWeights(m, k, seed);
  std::vector<float> x(std::size_t(n) * k);
  std::uint32_t st = seed ^ 0xABCDEF01U;
  for (float& v : x) v = Uniform(&st, 2.0F);
  DevBuf dw(w.blocks.size() + 4096), dx(x.size() * 4), dy(std::size_t(n) * m * 4);
  CheckHip(hipMemcpy(dw.p, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice), "upload W");
  CheckHip(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice), "upload x");
  Require(qwen4exp_mmq_q8_0_dense(dw.p, static_cast<const float*>(dx.p),
                                  static_cast<float*>(dy.p), (int)m, n, (int)k,
                                  nullptr) == 0, "q8_0_dense GEMM failed");
  CheckHip(hipDeviceSynchronize(), "sync");
  std::vector<float> y(std::size_t(n) * m);
  CheckHip(hipMemcpy(y.data(), dy.p, y.size() * 4, hipMemcpyDeviceToHost), "download");
  double worst = 0, scale = 0;
  for (int t = 0; t < n; ++t) {
    for (std::size_t r = 0; r < m; ++r) {
      double ref = 0;
      const float* wrow = &w.values[r * k];
      const float* xrow = &x[std::size_t(t) * k];
      for (std::size_t i = 0; i < k; ++i) ref += double(wrow[i]) * double(xrow[i]);
      const float out = y[std::size_t(t) * m + r];
      Require(std::isfinite(out), "non-finite GEMM output");
      worst = std::max(worst, std::abs(double(out) - ref));
      scale = std::max(scale, std::abs(ref));
    }
  }
  const double rel = worst / scale;
  std::cout << "LEG A q8_0_dense GEMM M=" << m << " K=" << k << " N=" << n
            << ": worst_abs=" << worst << " ref_scale=" << scale
            << " rel=" << rel << " (gate rel < 1e-2)\n";
  Require(rel < 1e-2, "Leg A GEMM exceeds upstream tier tolerance 1e-2 relative");
  // Leg B: row consistency vs N=1 GEMV for the same rows/weights.
  if (consistency_rows > 0) {
    const int rows = std::min(consistency_rows, n);
    DevBuf dy1(m * 4);
    double wdiff = 0;
    std::size_t exact = 0, total = 0;
    for (int t = 0; t < rows; ++t) {
      Require(qwen4exp_mmq_q8_0_dense(
                  dw.p, static_cast<const float*>(dx.p) + std::size_t(t) * k,
                  static_cast<float*>(dy1.p), (int)m, 1, (int)k,
                  nullptr) == 0, "q8_0_dense GEMV (consistency) failed");
      CheckHip(hipDeviceSynchronize(), "sync");
      std::vector<float> y1(m);
      CheckHip(hipMemcpy(y1.data(), dy1.p, m * 4, hipMemcpyDeviceToHost), "download");
      for (std::size_t r = 0; r < m; ++r) {
        const float a = y[std::size_t(t) * m + r];
        wdiff = std::max(wdiff, std::abs(double(a) - double(y1[r])));
        ++total;
        if (std::memcmp(&a, &y1[r], 4) == 0) ++exact;
      }
    }
    const double rrel = wdiff / scale;
    std::cout << "LEG B row consistency M=" << m << " K=" << k << " N=" << n
              << " rows_checked=" << rows << ": worst_abs_diff=" << wdiff
              << " rel_to_scale=" << rrel << " byte_exact=" << exact << "/"
              << total << " (gate rel < 1e-2)\n";
    Require(rrel < 1e-2, "Leg B row consistency exceeds 1e-2 relative");
  }
}

void BenchGemm(std::size_t m, std::size_t k, int n) {
  const Q8Weights w = MakeWeights(m, k, 0xBE4C, false);
  std::vector<float> x(std::size_t(n) * k, 0.25F);
  DevBuf dw(w.blocks.size() + 4096), dx(x.size() * 4), dy(std::size_t(n) * m * 4);
  CheckHip(hipMemcpy(dw.p, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice), "upload W");
  CheckHip(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice), "upload x");
  auto run = [&]() {
    if (qwen4exp_mmq_q8_0_dense(dw.p, static_cast<const float*>(dx.p),
                                static_cast<float*>(dy.p), (int)m, n, (int)k,
                                nullptr) != 0)
      throw std::runtime_error("bench dense GEMM");
  };
  for (int i = 0; i < 5; ++i) run();
  CheckHip(hipDeviceSynchronize(), "warmup sync");
  constexpr int kReps = 20;
  std::vector<double> walls;
  for (int i = 0; i < kReps; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    run();
    CheckHip(hipDeviceSynchronize(), "bench sync");
    walls.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(walls.begin(), walls.end());
  const double med = walls[kReps / 2];
  const double secs = med * 1e-6;
  const double wbytes = double(m) * (k / 32) * 34.0;
  const double flops = 2.0 * double(m) * double(k) * double(n);
  std::cout << "BENCH q8_0_dense GEMM M=" << m << " K=" << k << " N=" << n
            << ": median " << med << " us (20 reps, launch+sync), "
            << (double(n) / secs) << " tokens/s, " << (flops / secs / 1e9)
            << " GFLOP/s, " << (wbytes / med * 1e-3)
            << " GB/s weight-stream (weights reused across N rows)\n";
}
}  // namespace

int main() {
  try {
    if (qwen4exp_mmq_init(0) != 0) throw std::runtime_error("qwen4exp_mmq_init failed");
    LegAB(2048, 2048, 32, 0x5A11U, 32);
    LegAB(2048, 2048, 128, 0x5A12U, 4);
    LegAB(2048, 2048, 512, 0x5A13U, 4);
    LegAB(8192, 2048, 32, 0x5A21U, 32);
    LegAB(8192, 2048, 128, 0x5A22U, 4);
    LegAB(2048, 8192, 32, 0x5A31U, 32);
    LegAB(2048, 8192, 128, 0x5A32U, 4);
    LegAB(256, 2048, 32, 0x5A41U, 32);
    LegAB(256, 2048, 128, 0x5A42U, 4);
    LegAB(256, 2048, 512, 0x5A43U, 4);
    BenchGemm(2048, 2048, 32);
    BenchGemm(2048, 2048, 128);
    BenchGemm(2048, 2048, 512);
    BenchGemm(8192, 2048, 128);
    BenchGemm(2048, 8192, 128);
    BenchGemm(256, 2048, 512);
    std::cout << "Q4-018 MMQ Q8_0 GEMM oracle: PASS (" << g_checks << " checks)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Q4-018 MMQ Q8_0 GEMM oracle: FAIL: " << e.what() << "\n";
    return 1;
  }
}
