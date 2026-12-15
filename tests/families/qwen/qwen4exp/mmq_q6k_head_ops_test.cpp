// Q4-020 oracle + bench for the Q6_K dense head entry of the
// qwen4exp_mmq library ported in Q4-017
// (qwen4exp_mmq_q6_K_dense_vec_preq), plus the batch-invariance leg.
//
// Context: the Heretic artifact (Q4-002 census) contains ZERO Q6_K
// tensors -- its output.weight head is Q8_0 [2048, 248320], not tied.
// The Q6_K dense head entry is a library entry upstream ships for
// its registered artifacts, whose head can be Q6_K (library.json:
// "Q6_K dense head"; the entry's own header comment: "A Q6_K output
// head kept in its GGUF format, 1-8 caller-quantized rows"). This
// slice grades that entry as a library entry at the real head
// geometry: K = 2048 (the model's hidden width, the head's input
// width) and M = 248320 (the vocab, the head's output width --
// output.weight is [2048, 248320] in ne order, i.e. M=248320 rows
// of K=2048). No Q6_K tensor in the Heretic file is claimed.
//
// Gap named plainly: NO upstream test fixture or filed tolerance
// exists for this entry (searched upstream's qwen4exp test estate
// at pin 3a21d3c3: projection_ops_test.cpp grades the Q8_0/Q4_K
// entries; nothing grades q6_K_dense_vec_preq). The grading here
// therefore follows the closest filed pattern in this campaign:
// Q4-017 Leg B's exact FP64 integer-dot oracle construction (the
// upstream CheckMtpOutputHead pattern for a caller-quantized head
// entry), with the gate read RELATIVE to the reference scale at
// the tier's filed tolerance 1e-2 (upstream Run() pattern, used by
// Q4-017 Leg A / Q4-018 / Q4-019), because an absolute 1e-3 gate is
// a fixture-scale gate (M=2048, K=2048, small fixture values) and
// does not transfer to a 248320-row head at K=2048. Worst absolute
// errors are printed beside the relative gate so nothing is hidden.
//
//   Leg A (exact-dot oracle, library shapes): M=2048 and M=256 at
//     K=2048, N=1, vs an FP64 sum over dequantized Q6_K weights x
//     the exact Q8_1-quantized input blocks (dequantization is the
//     fork core's own DequantizeQ6_K structured decode, mirrored
//     element-wise below).
//   Leg B (exact-dot oracle, real head geometry): M=248320,
//     K=2048, N=1, same FP64 construction, dequantized on the fly.
//   Leg C (batch invariance): N=2..8 batched launches byte-exact
//     vs per-row launches at M=2048, output guard intact (upstream
//     CheckDecodeGrouping pattern; the kernel's own comment states
//     a row's logits do not depend on the batch width).
//   Leg D (bench): per-launch medians (launch +
//     hipDeviceSynchronize) at the real head geometry, printed,
//     not gated.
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
void Require(bool ok, const std::string& what) { ++g_checks; if (!ok) throw std::runtime_error(what); }
void CheckHip(hipError_t e, const char* op) { if (e != hipSuccess) throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(e)); }
std::uint32_t NextRandom(std::uint32_t* state) noexcept { *state ^= *state << 13; *state ^= *state >> 17; *state ^= *state << 5; return *state; }
float Uniform(std::uint32_t* state, float scale) { return scale * static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) - 32768) / 32768.0F; }
struct DevBuf { void* p = nullptr; explicit DevBuf(std::size_t bytes) { CheckHip(hipMalloc(&p, bytes + 4096), "hipMalloc"); } ~DevBuf() { (void)hipFree(p); } DevBuf(const DevBuf&) = delete; DevBuf& operator=(const DevBuf&) = delete; };
// block_q6_K layout (ggml-common.h): ql[128] @0, qh[64] @128,
// scales[16] int8 @192, d half @208; 210 bytes, QK_K=256.
constexpr std::size_t kQ6KBlock = 210;
float Q6Value(const std::uint8_t* blk, int idx) {
  const int half = idx / 128, rem = idx % 128, segment = rem / 32, lane = rem % 32, lg = lane / 16;
  const std::uint8_t qh = blk[128 + half * 32 + lane];
  std::uint8_t low = 0, high = 0;
  switch (segment) {
    case 0: low = blk[half * 64 + lane] & 0x0FU; high = qh & 0x03U; break;
    case 1: low = blk[half * 64 + 32 + lane] & 0x0FU; high = (qh >> 2U) & 0x03U; break;
    case 2: low = blk[half * 64 + lane] >> 4U; high = (qh >> 4U) & 0x03U; break;
    default: low = blk[half * 64 + 32 + lane] >> 4U; high = (qh >> 6U) & 0x03U; break;
  }
  const int quant = static_cast<int>((high << 4U) | low) - 32;
  const int scale_index = half * 8 + lg + segment * 2;
  __half d; std::memcpy(&d, blk + 208, 2);
  return __half2float(d) * static_cast<float>(static_cast<std::int8_t>(blk[192 + scale_index])) * static_cast<float>(quant);
}
std::vector<std::uint8_t> MakeQ6K(std::size_t m, std::size_t k, std::uint32_t seed) {
  std::vector<std::uint8_t> packed(m * (k / 256) * kQ6KBlock);
  for (std::size_t b = 0; b < m * (k / 256); ++b) {
    std::uint8_t* blk = packed.data() + b * kQ6KBlock;
    for (int i = 0; i < 128; ++i) blk[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFFU);
    for (int i = 0; i < 64; ++i) blk[128 + i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFFU);
    for (int i = 0; i < 16; ++i) { int s = static_cast<int>(NextRandom(&seed) % 17U) - 8; if (s == 0) s = 3; blk[192 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(s)); }
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F); std::memcpy(blk + 208, &d, 2);
  }
  return packed;
}
double ExpectedDot(const std::uint8_t* row_packed, const std::uint8_t* qrow, std::size_t k) {
  double expected = 0;
  for (std::size_t i = 0; i < k; ++i) {
    const std::uint8_t* xb = qrow + (i / 32) * 36;
    __half xd; std::memcpy(&xd, xb, 2);
    const int q8 = static_cast<int>(static_cast<std::int8_t>(xb[4 + (i % 32)]));
    const float wv = Q6Value(row_packed + (i / 256) * kQ6KBlock, static_cast<int>(i % 256));
    expected += static_cast<double>(wv) * (static_cast<double>(__half2float(xd)) * q8);
  }
  return expected;
}
void LegExact(std::size_t m, std::size_t k, std::uint32_t seed, const char* label) {
  const auto w = MakeQ6K(m, k, seed);
  std::vector<float> x(k); std::uint32_t st = seed ^ 0x51A17U; for (float& v : x) v = Uniform(&st, 2.0F);
  DevBuf dw(w.size()), dx(x.size() * 4), dq(qwen4exp_mmq_q8_1_bytes(1, (int)k)), dy(m * 4);
  CheckHip(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice), "upload W");
  CheckHip(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice), "upload x");
  Require(qwen4exp_mmq_quantize_q8_1(static_cast<const float*>(dx.p), dq.p, 1, (int)k, nullptr) == 0, "quantize failed");
  CheckHip(hipDeviceSynchronize(), "sync");
  std::vector<std::uint8_t> qhost(qwen4exp_mmq_q8_1_bytes(1, (int)k));
  CheckHip(hipMemcpy(qhost.data(), dq.p, qhost.size(), hipMemcpyDeviceToHost), "download q");
  Require(qwen4exp_mmq_q6_K_dense_vec_preq(dw.p, dq.p, static_cast<float*>(dy.p), (int)m, 1, (int)k, nullptr) == 0, "q6_K_dense_vec_preq failed");
  CheckHip(hipDeviceSynchronize(), "sync");
  std::vector<float> y(m); CheckHip(hipMemcpy(y.data(), dy.p, m * 4, hipMemcpyDeviceToHost), "download");
  double worst = 0, scale = 0;
  const std::size_t row_bytes = (k / 256) * kQ6KBlock;
  for (std::size_t r = 0; r < m; ++r) {
    const double expected = ExpectedDot(w.data() + r * row_bytes, qhost.data(), k);
    Require(std::isfinite(y[r]), "non-finite q6 head output");
    worst = std::max(worst, std::abs(static_cast<double>(y[r]) - expected));
    scale = std::max(scale, std::abs(expected));
  }
  const double rel = worst / scale;
  std::cout << label << " q6_K_dense_vec_preq exact-dot M=" << m << " K=" << k << ": worst_abs=" << worst << " ref_scale=" << scale << " rel=" << rel << " (gate rel < 1e-2)\n";
  Require(rel < 1e-2, "exact-dot exceeds tier tolerance 1e-2 relative");
}
void LegBatch(std::size_t m, std::size_t k, std::uint32_t seed) {
  constexpr int kTokens = 8;
  const auto w = MakeQ6K(m, k, seed);
  std::vector<float> x(kTokens * k); std::uint32_t st = seed ^ 0xB17U; for (float& v : x) v = Uniform(&st, 2.0F);
  DevBuf dw(w.size()), dx(x.size() * 4), dq(qwen4exp_mmq_q8_1_bytes(kTokens, (int)k)), dy((m * kTokens + 4) * 4);
  CheckHip(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice), "upload W");
  CheckHip(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice), "upload x");
  Require(qwen4exp_mmq_quantize_q8_1(static_cast<const float*>(dx.p), dq.p, kTokens, (int)k, nullptr) == 0, "quantize failed");
  CheckHip(hipDeviceSynchronize(), "sync");
  const std::size_t row_bytes = qwen4exp_mmq_q8_1_bytes(1, (int)k);
  std::vector<float> scalar(kTokens * m);
  for (int t = 0; t < kTokens; ++t) {
    const auto* qrow = static_cast<const std::uint8_t*>(dq.p) + t * row_bytes;
    Require(qwen4exp_mmq_q6_K_dense_vec_preq(dw.p, qrow, static_cast<float*>(dy.p) + t * m, (int)m, 1, (int)k, nullptr) == 0, "scalar failed");
  }
  CheckHip(hipDeviceSynchronize(), "sync");
  CheckHip(hipMemcpy(scalar.data(), dy.p, scalar.size() * 4, hipMemcpyDeviceToHost), "download scalar");
  for (int n = 2; n <= kTokens; ++n) {
    CheckHip(hipMemset(dy.p, 0xA5, (m * kTokens + 4) * 4), "poison");
    const auto* input = static_cast<const std::uint8_t*>(dq.p) + (kTokens - n) * row_bytes;
    Require(qwen4exp_mmq_q6_K_dense_vec_preq(dw.p, input, static_cast<float*>(dy.p), (int)m, n, (int)k, nullptr) == 0, "batch failed");
    CheckHip(hipDeviceSynchronize(), "sync");
    std::vector<float> batch(m * kTokens + 4); CheckHip(hipMemcpy(batch.data(), dy.p, batch.size() * 4, hipMemcpyDeviceToHost), "download batch");
    Require(std::memcmp(scalar.data() + (kTokens - n) * m, batch.data(), std::size_t(n) * m * 4) == 0, "batch grouping differs at N=" + std::to_string(n));
    for (std::size_t i = std::size_t(n) * m; i < batch.size(); ++i) { std::uint32_t bits; std::memcpy(&bits, &batch[i], 4); Require(bits == 0xA5A5A5A5U, "overwrote output guard"); }
  }
  std::cout << "LEG C batch invariance N=2..8 byte-exact at M=" << m << " K=" << k << "\n";
}
double BenchHead(std::size_t m, std::size_t k, int n) {
  const auto w = MakeQ6K(m, k, 0xBE4C);
  std::vector<float> x(std::size_t(n) * k, 0.25F);
  DevBuf dw(w.size()), dx(x.size() * 4), dq(qwen4exp_mmq_q8_1_bytes(n, (int)k)), dy(m * std::size_t(n) * 4);
  CheckHip(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice), "upload W");
  CheckHip(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice), "upload x");
  Require(qwen4exp_mmq_quantize_q8_1(static_cast<const float*>(dx.p), dq.p, n, (int)k, nullptr) == 0, "bench quantize");
  auto run = [&]() { if (qwen4exp_mmq_q6_K_dense_vec_preq(dw.p, dq.p, static_cast<float*>(dy.p), (int)m, n, (int)k, nullptr) != 0) throw std::runtime_error("bench q6"); };
  for (int i = 0; i < 10; ++i) run(); CheckHip(hipDeviceSynchronize(), "warmup");
  constexpr int kReps = 50; std::vector<double> walls;
  for (int i = 0; i < kReps; ++i) { const auto t0 = std::chrono::steady_clock::now(); run(); CheckHip(hipDeviceSynchronize(), "bench sync"); walls.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); }
  std::sort(walls.begin(), walls.end()); const double med = walls[kReps / 2];
  const double wbytes = double(m) * (k / 256) * 210.0;
  std::cout << "BENCH q6_K_dense_vec_preq N=" << n << " M=" << m << " K=" << k << ": median " << med << " us, " << (wbytes / med * 1e-3) << " GB/s weight-stream\n";
  return med;
}
}  // namespace
int main() {
  try {
    if (qwen4exp_mmq_init(0) != 0) throw std::runtime_error("qwen4exp_mmq_init failed");
    LegExact(2048, 2048, 0x6A11U, "LEG A");
    LegExact(256, 2048, 0x6A22U, "LEG A");
    LegExact(248320, 2048, 0x6B11U, "LEG B");
    LegBatch(2048, 2048, 0x6C11U);
    BenchHead(248320, 2048, 1);
    BenchHead(248320, 2048, 8);
    BenchHead(2048, 2048, 1);
    std::cout << "Q4-020 MMQ Q6_K head oracle: PASS (" << g_checks << " checks)\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << "Q4-020 MMQ Q6_K head oracle: FAIL: " << e.what() << "\n"; return 1; }
}
