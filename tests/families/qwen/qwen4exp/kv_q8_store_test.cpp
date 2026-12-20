// KQ-6 gate battery: the qwen4exp q8_0 quantize-on-write store.
//
// Parity standard: the KQ-3 CPU oracle (src/mem/kv_q8_oracle.hpp) is the
// reference quantizer (F-VE3) -- the GPU store must match it, not merely
// resemble it. StoreKvQ8 is checked BYTE-EXACT against the oracle (the
// kernel divides by the fp32 scale exactly as the oracle does, so no
// reciprocal-multiply tie divergence is expected or absorbed).
// PrepareAttentionQ8 is checked against the fp16 PrepareAttention run on
// the same packed input: q/gate outputs must be identical, dequantized
// K/V must sit inside the KQ-1 per-block error bound of the fp16 rows,
// and the stored K must match the POST-RoPE fp16 K while differing
// materially from the pre-RoPE normed K -- the KQ-4 rotate-then-
// quantize ordering proof.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/mem/kv_q8_oracle.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace m = gufo::mem;
namespace {

int g_failures = 0;
long g_checks = 0;

void Check(bool ok, const char* what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}

void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    ++g_failures;
    std::cerr << "FAIL(hip): " << what << ": " << hipGetErrorString(e) << '\n';
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float Uniform(std::uint32_t* state, float lo, float hi) {
  const float u = static_cast<float>(NextRandom(state) & 0xFFFFFF) /
                  static_cast<float>(0x1000000);
  return lo + u * (hi - lo);
}

template <typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T)), "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "hipMemcpy H2D");
  return device;
}

template <typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(hipMemcpy(host.data(), device, count * sizeof(T),
                     hipMemcpyDeviceToHost),
           "hipMemcpy D2H");
  return host;
}

float StoredScale(const std::uint8_t* rowp, std::size_t values, std::size_t b) {
  const std::size_t so = m::Q8ScaleOffset(values, b);
  const auto bits = static_cast<std::uint16_t>(
      rowp[so] | (static_cast<std::uint16_t>(rowp[so + 1]) << 8));
  return m::Q8FloatFromFp16Bits(bits);
}

// ---------------------------------------------------------------- StoreKvQ8
void TestStoreKvQ8() {
  constexpr std::uint32_t kRowDim = 512;
  constexpr std::uint32_t kStart = 5;
  constexpr std::uint32_t kTokens = 6;
  constexpr std::uint32_t kCapacity = 16;
  constexpr std::size_t kRowBytes = (kRowDim / 32) * 34;  // 544

  std::vector<float> src(kTokens * kRowDim);
  std::uint32_t rng = 
  rng = 0x1234567U;
  // Rows 0..3: uniform [-1.27, 1.27] -- the KV-05-shaped population.
  for (std::size_t i = 0; i < 4 * kRowDim; ++i)
    src[i] = Uniform(&rng, -1.27F, 1.27F);
  // Row 4: tie/outlier craft -- block 0 has amax exactly 127 (scale 1.0),
  // half-way values at .5 steps; remaining blocks random in [-3, 3].
  float* tie = src.data() + 4 * kRowDim;
  tie[0] = 127.0F;
  tie[1] = 63.5F;
  tie[2] = -126.5F;
  tie[3] = 0.5F;
  tie[4] = -0.5F;
  for (std::size_t i = 5; i < 32; ++i) tie[i] = Uniform(&rng, -1.0F, 1.0F);
  for (std::size_t i = 32; i < kRowDim; ++i) tie[i] = Uniform(&rng, -3.0F, 3.0F);
  // Row 5: the zero group, whole-row form.
  std::fill(src.begin() + 5 * kRowDim, src.end(), 0.0F);

  std::vector<std::uint8_t> expected(kCapacity * kRowBytes, 0xAB);
  for (std::uint32_t r = 0; r < kTokens; ++r) {
    const auto st = m::QuantizeQ8Row(
        std::span<const float>(src.data() + r * kRowDim, kRowDim),
        expected.data() + (kStart + r) * kRowBytes);
    Check(st == m::Q8Status::kOk, "oracle quantize ok");
  }

  float* d_src = Upload(src);
  std::vector<std::uint8_t> zeros(kCapacity * kRowBytes, 0xAB);
  std::uint8_t* d_cache = Upload(zeros);
  std::vector<std::uint32_t> start{kStart};
  std::uint32_t* d_start = Upload(start);

  Check(q::StoreKvQ8(d_src, d_cache, kTokens, kRowDim, d_start, nullptr),
        "StoreKvQ8 accepts 512-wide rows");
  CheckHip(hipDeviceSynchronize(), "sync store");
  const auto got = Download(d_cache, kCapacity * kRowBytes);
  Check(got == expected,
        "StoreKvQ8 bytes are byte-exact vs the KQ-3 oracle (incl. rows "
        "outside the stored range staying untouched)");

  // KV-05 bar on the uniform population: max abs err <= 0.010000,
  // SNR >= 48.25 dB, measured GPU-store vs input via oracle dequant.
  double err_sq = 0.0, sig_sq = 0.0;
  float max_err = 0.0F;
  std::vector<float> back(kRowDim);
  for (std::uint32_t r = 0; r < 4; ++r) {
    const auto st = m::DequantizeQ8Row(
        got.data() + (kStart + r) * kRowBytes,
        std::span<float>(back.data(), kRowDim));
    Check(st == m::Q8Status::kOk, "oracle dequantize ok");
    for (std::size_t i = 0; i < kRowDim; ++i) {
      const float x = src[r * kRowDim + i];
      const float e = std::fabs(back[i] - x);
      max_err = std::max(max_err, e);
      err_sq += static_cast<double>(e) * e;
      sig_sq += static_cast<double>(x) * x;
    }
  }
  const double snr = 10.0 * std::log10(sig_sq / err_sq);
  std::cout << "StoreKvQ8 uniform population: max_err=" << max_err
            << " snr_db=" << snr << '\n';
  Check(max_err <= 0.010000F, "KV-05 bar: max abs err <= 0.010000");
  Check(snr >= 48.25, "KV-05 bar: SNR >= 48.25 dB");

  // Refusals are values: bad geometry writes nothing and returns false.
  Check(!q::StoreKvQ8(d_src, d_cache, 1, 100, d_start, nullptr),
        "StoreKvQ8 refuses row_dim % 32 != 0");
  Check(!q::StoreKvQ8(d_src, d_cache, 1, 0, d_start, nullptr),
        "StoreKvQ8 refuses row_dim 0");
  hipFree(d_src);
  hipFree(d_cache);
  hipFree(d_start);
}

// ------------------------------------------------------- PrepareAttentionQ8
void TestPrepareAttentionQ8() {
  constexpr std::uint32_t kHeads = 4;
  constexpr std::uint32_t kKvHeads = 2;
  constexpr std::uint32_t kD = 256;
  constexpr std::uint32_t kRotary = 64;
  constexpr std::uint32_t kTokens = 3;
  constexpr std::uint32_t kStart = 7;
  constexpr std::uint32_t kCapacity = 16;
  constexpr std::uint32_t kKvWidth = kKvHeads * kD;               // 512
  constexpr std::size_t kRowBytes = (kKvWidth / 32) * 34;         // 544
  constexpr std::size_t kStride = 2 * (kHeads + kKvHeads) * kD;   // 3072
  constexpr float kTheta = 10000.0F;
  constexpr float kEps = 1e-6F;

  std::vector<float> packed(kTokens * kStride);
  std::uint32_t rng = 0xABCDEF1U;
  for (float& v : packed) v = Uniform(&rng, -2.0F, 2.0F);
  std::vector<float> q_gamma(kD), k_gamma(kD);
  for (std::size_t i = 0; i < kD; ++i) {
    q_gamma[i] = Uniform(&rng, 0.5F, 1.5F);
    k_gamma[i] = Uniform(&rng, 0.5F, 1.5F);
  }
  std::vector<std::uint32_t> start{kStart};

  float* d_packed = Upload(packed);
  float* d_qg = Upload(q_gamma);
  float* d_kg = Upload(k_gamma);
  std::uint32_t* d_start = Upload(start);
  auto alloc_f = [](std::size_t n) {
    float* p = nullptr;
    CheckHip(hipMalloc(&p, n * sizeof(float)), "hipMalloc f");
    return p;
  };
  auto alloc_h = [](std::size_t n) {
    __half* p = nullptr;
    CheckHip(hipMalloc(&p, n * sizeof(__half)), "hipMalloc h");
    return p;
  };
  auto alloc_b = [](std::size_t n) {
    std::uint8_t* p = nullptr;
    CheckHip(hipMalloc(&p, n), "hipMalloc b");
    return p;
  };
  float* d_q1 = alloc_f(kTokens * kHeads * kD);
  float* d_gate1 = alloc_f(kTokens * kHeads * kD);
  float* d_q2 = alloc_f(kTokens * kHeads * kD);
  float* d_gate2 = alloc_f(kTokens * kHeads * kD);
  __half* d_k16 = alloc_h(kCapacity * kKvWidth);
  __half* d_v16 = alloc_h(kCapacity * kKvWidth);
  std::uint8_t* d_k8 = alloc_b(kCapacity * kRowBytes);
  std::uint8_t* d_v8 = alloc_b(kCapacity * kRowBytes);

  Check(q::PrepareAttention(d_packed, kStride, d_qg, d_kg, d_q1, d_gate1,
                            d_k16, d_v16, kTokens, kHeads, kKvHeads, kD,
                            kRotary, d_start, kTheta, kEps, nullptr, nullptr,
                            false, gufo::models::qwen4exp::YarnRope{}),
        "fp16 PrepareAttention runs");
  Check(q::PrepareAttentionQ8(d_packed, kStride, d_qg, d_kg, d_q2, d_gate2,
                              d_k8, d_v8, kTokens, kHeads, kKvHeads, kD,
                              kRotary, d_start, kTheta, kEps, nullptr,
                              nullptr, false, gufo::models::qwen4exp::YarnRope{}),
        "PrepareAttentionQ8 runs");
  CheckHip(hipDeviceSynchronize(), "sync prepare");

  // The float outputs are the same arithmetic in both kernels.
  Check(Download(d_q1, kTokens * kHeads * kD) ==
            Download(d_q2, kTokens * kHeads * kD),
        "q outputs identical between fp16 and q8 prepare");
  Check(Download(d_gate1, kTokens * kHeads * kD) ==
            Download(d_gate2, kTokens * kHeads * kD),
        "gate outputs identical between fp16 and q8 prepare");

  const auto k16 = Download(d_k16, kCapacity * kKvWidth);
  const auto v16 = Download(d_v16, kCapacity * kKvWidth);
  const auto k8 = Download(d_k8, kCapacity * kRowBytes);
  const auto v8 = Download(d_v8, kCapacity * kRowBytes);
  auto half_at = [](const std::vector<__half>& v, std::size_t i) {
    return __half2float(v[i]);
  };

  std::vector<float> back(kKvWidth);
  float worst_k = 0.0F, worst_v = 0.0F, worst_pre_rope = 0.0F;
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    const std::size_t row = kStart + t;
    // K: dequantized store vs the POST-RoPE fp16 cache, per-block bound
    // (one extra stored-scale step of slack covers the fp16 rounding of
    // the reference row and the amax sampling difference).
    Check(m::DequantizeQ8Row(k8.data() + row * kRowBytes,
                             std::span<float>(back.data(), kKvWidth)) ==
              m::Q8Status::kOk,
          "dequantize stored K");
    for (std::size_t b = 0; b < kKvWidth / 32; ++b) {
      float amax = 0.0F;
      for (std::size_t i = b * 32; i < b * 32 + 32; ++i)
        amax = std::max(amax, std::fabs(half_at(k16, row * kKvWidth + i)));
      const float stored = StoredScale(k8.data() + row * kRowBytes, kKvWidth, b);
      const float bound =
          m::Q8ErrorBound(amax / 127.0F, stored) + stored + 1e-5F;
      for (std::size_t i = b * 32; i < b * 32 + 32; ++i) {
        const float diff =
            std::fabs(back[i] - half_at(k16, row * kKvWidth + i));
        worst_k = std::max(worst_k, diff);
        Check(diff <= bound, "stored K within KQ-1 bound of post-RoPE fp16 K");
      }
    }
    // Ordering proof: the same dequantized K must NOT match the pre-RoPE
    // normed K (host-replicated RMS norm of the packed K slice) on the
    // rotated dimensions -- a pre-RoPE store would match it within the
    // quantization bound instead.
    for (std::uint32_t h = 0; h < kKvHeads; ++h) {
      const float* slice =
          packed.data() + t * kStride + 2 * kHeads * kD + h * kD;
      double ss = 0.0;
      for (std::size_t i = 0; i < kD; ++i) ss += double(slice[i]) * slice[i];
      const float norm_scale =
          static_cast<float>(1.0 / std::sqrt(ss / kD + kEps));
      for (std::size_t i = 0; i < kRotary; ++i) {
        const float pre = slice[i] * norm_scale * k_gamma[i];
        worst_pre_rope =
            std::max(worst_pre_rope, std::fabs(back[h * kD + i] - pre));
      }
    }
    // V: dequantized store vs the raw packed V slice (the exact values
    // the kernel quantized), per-block KQ-1 bound with no slack term
    // beyond the bound itself.
    Check(m::DequantizeQ8Row(v8.data() + row * kRowBytes,
                             std::span<float>(back.data(), kKvWidth)) ==
              m::Q8Status::kOk,
          "dequantize stored V");
    const float* vslice =
        packed.data() + t * kStride + 2 * kHeads * kD + kKvWidth;
    for (std::size_t b = 0; b < kKvWidth / 32; ++b) {
      float amax = 0.0F;
      for (std::size_t i = b * 32; i < b * 32 + 32; ++i)
        amax = std::max(amax, std::fabs(vslice[i]));
      const float stored = StoredScale(v8.data() + row * kRowBytes, kKvWidth, b);
      const float bound = m::Q8ErrorBound(amax / 127.0F, stored) + 1e-6F;
      for (std::size_t i = b * 32; i < b * 32 + 32; ++i) {
        const float diff = std::fabs(back[i] - vslice[i]);
        worst_v = std::max(worst_v, diff);
        Check(diff <= bound, "stored V within KQ-1 bound of the packed V row");
        Check(std::fabs(back[i] - half_at(v16, row * kKvWidth + i)) <=
                  bound + stored,
              "stored V consistent with the fp16 V cache");
      }
    }
  }
  std::cout << "PrepareAttentionQ8: worst K diff vs post-RoPE fp16=" << worst_k
            << " worst V diff=" << worst_v
            << " worst K diff vs PRE-RoPE normed K=" << worst_pre_rope
            << '\n';
  Check(worst_pre_rope > 0.05F,
        "stored K is post-RoPE: it differs materially from the pre-RoPE "
        "normed K on rotated dimensions (KQ-4 ordering)");

  // Geometry refusal: a head width not divisible by 32 is refused here
  // (the caller's Rope + StoreKvQ8 fallback owns that geometry).
  Check(!q::PrepareAttentionQ8(d_packed, kStride, d_qg, d_kg, d_q2, d_gate2,
                               d_k8, d_v8, 1, 1, 1, 100, 64, d_start, kTheta,
                               kEps, nullptr, nullptr, false, gufo::models::qwen4exp::YarnRope{}),
        "PrepareAttentionQ8 refuses d % 32 != 0");

  hipFree(d_packed); hipFree(d_qg); hipFree(d_kg); hipFree(d_start);
  hipFree(d_q1); hipFree(d_gate1); hipFree(d_q2); hipFree(d_gate2);
  hipFree(d_k16); hipFree(d_v16); hipFree(d_k8); hipFree(d_v8);
}

}  // namespace

int main() {
  TestStoreKvQ8();
  TestPrepareAttentionQ8();
  std::cout << "checks=" << g_checks << " failures=" << g_failures << '\n';
  if (g_failures == 0) std::cout << "ALL PASS\n";
  return g_failures == 0 ? 0 : 1;
}
