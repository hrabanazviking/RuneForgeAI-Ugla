// Q4-017 oracle + bench for the ported qwen4exp_mmq Q8_0 dense GEMV path.
//
// Fork-authored (Q4-013/014/015 test pattern). Upstream's own oracle for
// this tier, tests/families/qwen/qwen4exp/projection_ops_test.cpp @ pin
// 3a21d3c3, grades qwen4exp_mmq_q8_0_dense only against the engine's
// W8A8/F16 GEMM routes (qwen4exp_engine/rocm/kernels.hpp, Q4-023 — not yet
// in the fork) and grades qwen4exp_mmq_q8_0_dense_vec_preq only for batch
// grouping invariance plus one MTP-head FP64 dot-oracle leg. This test
// therefore takes upstream's fixtures (MakeWeights / Uniform, verbatim
// below) and upstream's filed tolerances, and grades the GEMV scope of
// Q4-017 directly against FP32/FP64 references:
//
//   Leg A (F32-input GEMV, qwen4exp_mmq_q8_0_dense with N=1): worst
//     |out - FP64 reference over dequantized weights x raw F32 input|,
//     gated relative to the reference scale at < 1e-2 — upstream Run()'s
//     tier tolerance ("well under 1% of the output scale"; the gap is the
//     shared Q8_1 activation quantization).
//   Leg B (caller-quantized GEMV, quantize_q8_1 +
//     qwen4exp_mmq_q8_0_dense_vec_preq): (i) exact FP64 integer-dot oracle
//     over the quantized input blocks (upstream CheckMtpOutputHead
//     pattern, tolerance 1e-3 absolute at its fixture scale), and
//     (ii) batch invariance: N=1..8 batched launches byte-identical to
//     per-row launches (upstream CheckDecodeGrouping pattern, exact).
//   Leg C (bench): median wall for both entry points at real Qwen4
//     geometry shapes, printed, not gated.
//
// Shapes are the real geometry's dense Q8_0 sites: hidden 2048;
// fused qkv_gate width 8192 (Q4-014), down width 2048 over K=8192,
// hc width 256.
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

void LegA(std::size_t m, std::size_t k, std::uint32_t seed) {
  const Q8Weights w = MakeWeights(m, k, seed);
  std::vector<float> x(k);
  std::uint32_t st = seed ^ 0xABCDEF01U;
  for (float& v : x) v = Uniform(&st, 2.0F);
  DevBuf dw(w.blocks.size() + 4096), dx(k * 4), dy(m * 4);
  CheckHip(hipMemcpy(dw.p, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice), "upload W");
  CheckHip(hipMemcpy(dx.p, x.data(), k * 4, hipMemcpyHostToDevice), "upload x");
  Require(qwen4exp_mmq_q8_0_dense(dw.p, static_cast<const float*>(dx.p),
                                  static_cast<float*>(dy.p), (int)m, 1, (int)k,
                                  nullptr) == 0, "q8_0_dense N=1 failed");
  CheckHip(hipDeviceSynchronize(), "sync");
  std::vector<float> y(m);
  CheckHip(hipMemcpy(y.data(), dy.p, m * 4, hipMemcpyDeviceToHost), "download");
  double worst = 0, scale = 0;
  for (std::size_t r = 0; r < m; ++r) {
    double ref = 0;
    for (std::size_t i = 0; i < k; ++i) ref += double(w.values[r * k + i]) * x[i];
    Require(std::isfinite(y[r]), "non-finite GEMV output");
    worst = std::max(worst, std::abs(double(y[r]) - ref));
    scale = std::max(scale, std::abs(ref));
  }
  const double rel = worst / scale;
  std::cout << "LEG A q8_0_dense N=1 M=" << m << " K=" << k
            << ": worst_abs=" << worst << " ref_scale=" << scale
            << " rel=" << rel << " (gate rel < 1e-2)\n";
  Require(rel < 1e-2, "Leg A exceeds upstream tier tolerance 1e-2 relative");
}

void LegB(std::size_t m, std::size_t k, std::uint32_t seed) {
  constexpr int kTokens = 8;
  const Q8Weights w = MakeWeights(m, k, seed);
  std::vector<float> x(kTokens * k);
  std::uint32_t st = seed ^ 0x51A17U;
  for (float& v : x) v = Uniform(&st, 2.0F);
  DevBuf dw(w.blocks.size() + 4096), dx(x.size() * 4);
  DevBuf dq(qwen4exp_mmq_q8_1_bytes(kTokens, (int)k));
  DevBuf dy((m * kTokens + 4) * 4);
  CheckHip(hipMemcpy(dw.p, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice), "upload W");
  CheckHip(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice), "upload x");
  Require(qwen4exp_mmq_quantize_q8_1(static_cast<const float*>(dx.p), dq.p,
                                     kTokens, (int)k, nullptr) == 0,
          "quantize_q8_1 failed");
  CheckHip(hipDeviceSynchronize(), "sync");
  const std::size_t row_bytes = qwen4exp_mmq_q8_1_bytes(1, (int)k);
  std::vector<std::uint8_t> qhost(qwen4exp_mmq_q8_1_bytes(kTokens, (int)k));
  CheckHip(hipMemcpy(qhost.data(), dq.p, qhost.size(), hipMemcpyDeviceToHost), "download q");
  // (i) exact FP64 integer-dot oracle on token 0.
  Require(qwen4exp_mmq_q8_0_dense_vec_preq(dw.p, nullptr, dq.p,
                                           static_cast<float*>(dy.p), (int)m, 1,
                                           (int)k, nullptr) == 0, "vec_preq N=1 failed");
  CheckHip(hipDeviceSynchronize(), "sync");
  std::vector<float> y(m);
  CheckHip(hipMemcpy(y.data(), dy.p, m * 4, hipMemcpyDeviceToHost), "download");
  double worst = 0;
  const std::size_t blocks = k / 32;
  for (std::size_t r = 0; r < m; ++r) {
    double expected = 0;
    for (std::size_t b = 0; b < blocks; ++b) {
      const auto* wb = w.blocks.data() + (r * blocks + b) * 34;
      const auto* xb = qhost.data() + b * 36;
      __half wd, xd;
      std::memcpy(&wd, wb, 2);
      std::memcpy(&xd, xb, 2);
      int dot = 0;
      for (int i = 0; i < 32; ++i)
        dot += int(std::int8_t(wb[2 + i])) * int(std::int8_t(xb[4 + i]));
      expected += double(__half2float(wd)) * __half2float(xd) * dot;
    }
    Require(std::isfinite(y[r]), "non-finite vec_preq output");
    worst = std::max(worst, std::abs(double(y[r]) - expected));
  }
  std::cout << "LEG B vec_preq exact-dot M=" << m << " K=" << k
            << ": worst_abs=" << worst << " (gate abs <= 1e-3, upstream MTP fixture)\n";
  Require(worst <= 1e-3, "Leg B exact-dot exceeds upstream 1e-3 tolerance");
  // (ii) batch invariance, byte-exact (upstream CheckDecodeGrouping pattern).
  std::vector<float> scalar(kTokens * m);
  for (int t = 0; t < kTokens; ++t) {
    const auto* qrow = static_cast<const std::uint8_t*>(dq.p) + t * row_bytes;
    Require(qwen4exp_mmq_q8_0_dense_vec_preq(
                dw.p, nullptr, qrow,
                static_cast<float*>(dy.p) + t * m, (int)m, 1, (int)k,
                nullptr) == 0, "vec_preq scalar failed");
  }
  CheckHip(hipDeviceSynchronize(), "sync");
  CheckHip(hipMemcpy(scalar.data(), dy.p, scalar.size() * 4, hipMemcpyDeviceToHost), "download scalar");
  for (int n = 2; n <= kTokens; ++n) {
    CheckHip(hipMemset(dy.p, 0xA5, (m * kTokens + 4) * 4), "poison");
    const auto* input = static_cast<const std::uint8_t*>(dq.p) + (kTokens - n) * row_bytes;
    Require(qwen4exp_mmq_q8_0_dense_vec_preq(dw.p, nullptr, input,
                                             static_cast<float*>(dy.p), (int)m, n,
                                             (int)k, nullptr) == 0, "vec_preq batch failed");
    CheckHip(hipDeviceSynchronize(), "sync");
    std::vector<float> batch(m * kTokens + 4);
    CheckHip(hipMemcpy(batch.data(), dy.p, batch.size() * 4, hipMemcpyDeviceToHost), "download batch");
    Require(std::memcmp(scalar.data() + (kTokens - n) * m, batch.data(),
                        std::size_t(n) * m * 4) == 0,
            "vec_preq batch grouping differs at N=" + std::to_string(n));
    for (std::size_t i = std::size_t(n) * m; i < batch.size(); ++i) {
      std::uint32_t bits;
      std::memcpy(&bits, &batch[i], 4);
      Require(bits == 0xA5A5A5A5U, "vec_preq overwrote its output guard");
    }
  }
  std::cout << "LEG B batch invariance N=2..8 byte-exact at M=" << m << " K=" << k << "\n";
}

double BenchDense(std::size_t m, std::size_t k, bool preq) {
  const Q8Weights w = MakeWeights(m, k, 0xBE4C, false);
  std::vector<float> x(k, 0.25F);
  DevBuf dw(w.blocks.size() + 4096), dx(k * 4), dy(m * 4);
  DevBuf dq(qwen4exp_mmq_q8_1_bytes(1, (int)k));
  CheckHip(hipMemcpy(dw.p, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice), "upload W");
  CheckHip(hipMemcpy(dx.p, x.data(), k * 4, hipMemcpyHostToDevice), "upload x");
  auto run = [&]() {
    if (preq) {
      if (qwen4exp_mmq_quantize_q8_1(static_cast<const float*>(dx.p), dq.p, 1, (int)k, nullptr) != 0) throw std::runtime_error("bench quantize");
      if (qwen4exp_mmq_q8_0_dense_vec_preq(dw.p, nullptr, dq.p, static_cast<float*>(dy.p), (int)m, 1, (int)k, nullptr) != 0) throw std::runtime_error("bench vec_preq");
    } else {
      if (qwen4exp_mmq_q8_0_dense(dw.p, static_cast<const float*>(dx.p), static_cast<float*>(dy.p), (int)m, 1, (int)k, nullptr) != 0) throw std::runtime_error("bench dense");
    }
  };
  for (int i = 0; i < 20; ++i) run();
  CheckHip(hipDeviceSynchronize(), "warmup sync");
  constexpr int kReps = 200;
  std::vector<double> walls;
  for (int i = 0; i < kReps; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    run();
    CheckHip(hipDeviceSynchronize(), "bench sync");
    walls.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(walls.begin(), walls.end());
  const double med = walls[kReps / 2];
  const double wbytes = double(m) * (k / 32) * 34.0;
  std::cout << "BENCH " << (preq ? "vec_preq(+quantize)" : "q8_0_dense")
            << " N=1 M=" << m << " K=" << k << ": median " << med << " us, "
            << (wbytes / med * 1e-3) << " GB/s weight-stream, " << (1e6 / med) << " GEMV/s\n";
  return med;
}
}  // namespace

int main() {
  try {
    if (qwen4exp_mmq_init(0) != 0) throw std::runtime_error("qwen4exp_mmq_init failed");
    LegA(2048, 2048, 0x4A11U);
    LegA(8192, 2048, 0x4A22U);
    LegA(2048, 8192, 0x4A33U);
    LegA(256, 2048, 0x4A44U);
    LegB(2048, 2048, 0x4B11U);
    LegB(256, 2048, 0x4B22U);
    BenchDense(2048, 2048, false);
    BenchDense(8192, 2048, false);
    BenchDense(2048, 8192, false);
    BenchDense(2048, 2048, true);
    BenchDense(8192, 2048, true);
    std::cout << "Q4-017 MMQ Q8_0 GEMV oracle: PASS (" << g_checks << " checks)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Q4-017 MMQ Q8_0 GEMV oracle: FAIL: " << e.what() << "\n";
    return 1;
  }
}
