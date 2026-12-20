// KQ-8 gate battery: K-only live integration (Stage 1 isolation,
// roles swapped against KQ-7).
//
// Shape under test: (k_dtype = q8_0, v_dtype = fp16) -- the KQ-1
// descriptor's independent pair. Three legs:
//  1. PrepareAttentionKq8 vs PrepareAttention on the same packed
//     input: q/gate identical, the V cache BYTE-IDENTICAL (the V leg
//     is untouched by this slice), and the K bytes byte-identical to
//     the K leg of KQ-6's PrepareAttentionQ8 (the two GPU paths run
//     identical staged arithmetic through the shared
//     QuantizeStagedHeadQ8 helper). Against the KQ-3 oracle the K
//     leg is judged the way KQ-6 judged its prepare K leg: the
//     oracle quantizes the fp16-rounded post-RoPE row, whose codes
//     sit within one step of the GPU's fp32-staged codes (the
//     reference's rounding, not the store's error -- the same
//     caveat KQ-7 recorded for its V leg), the dequantized K sits
//     inside the KQ-1 per-block bound of the post-RoPE fp16 K, and
//     the stored K differs materially from the pre-RoPE normed K on
//     the rotated dimensions (KQ-4 rotate-then-quantize ordering).
//     Byte-exact oracle parity for the store primitive itself is
//     KQ-6's StoreKvQ8 battery, unchanged.
//  2. AttentionKq8 under the three-comparator discipline (Veyrunn
//     s7 Gate 2): (A) fp16 attention, (B) reference-decoded
//     quantized attention (oracle-dequantized K in an fp16 cache
//     through the stock reader), (C) the fused reader over q8_0 K
//     bytes (block-local dot over the codes, block scale factored
//     out). C vs B isolates implementation error; A vs C is the
//     isolated-K quantization effect, recorded with the per-tensor
//     relative Frobenius of dequantized K vs fp16 K. These numbers
//     are KQ-12 evidence, NOT a faithfulness verdict.
//  3. On the real GGUF (env GUFO_QWEN4_GGUF): the per-tensor
//     support gate at CreateSession (the (q8_0, fp16) pair is
//     REFUSED while the probe reports q8_0 unsupported -- light-up
//     stays KQ-15; pair pricing itself is KQ-7's battery and is not
//     duplicated here), and a live fixture run: an fp16 session
//     restamped to (q8_0, fp16) through the test-access seam feeds
//     the same prompt as an fp16 session; next-token logits are
//     compared teacher-forced style.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/mem/kv_q8_oracle.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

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
double RelFrob(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    num += d * d;
    den += static_cast<double>(b[i]) * b[i];
  }
  return den == 0 ? 0.0 : std::sqrt(num / den);
}
double MaxAbs(const std::vector<float>& a, const std::vector<float>& b) {
  double mx = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - b[i]));
  return mx;
}
float StoredScale(const std::uint8_t* rowp, std::size_t values, std::size_t b) {
  const std::size_t so = m::Q8ScaleOffset(values, b);
  const auto bits = static_cast<std::uint16_t>(
      rowp[so] | (static_cast<std::uint16_t>(rowp[so + 1]) << 8));
  return m::Q8FloatFromFp16Bits(bits);
}
std::uint16_t StoredScaleBits(const std::uint8_t* rowp, std::size_t values,
                              std::size_t b) {
  const std::size_t so = m::Q8ScaleOffset(values, b);
  return static_cast<std::uint16_t>(
      rowp[so] | (static_cast<std::uint16_t>(rowp[so + 1]) << 8));
}

// ------------------------------------------------------- PrepareAttentionKq8
void TestPrepareKq8() {
  constexpr std::uint32_t kHeads = 4, kKvHeads = 2, kD = 256, kRotary = 64;
  constexpr std::uint32_t kTokens = 3, kStart = 7, kCapacity = 16;
  constexpr std::uint32_t kKvDim = kKvHeads * kD;               // 512
  constexpr std::size_t kQ8Row = (kKvDim / 32) * 34;            // 544
  constexpr std::uint32_t kStride = 2 * (kHeads + kKvHeads) * kD;
  constexpr float kTheta = 10000.0F;
  constexpr float kEps = 1e-6F;

  std::vector<float> packed(kTokens * kStride);
  std::uint32_t rng = 0xABCDEF1U;
  for (auto& v : packed) v = Uniform(&rng, -2.0F, 2.0F);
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
    CheckHip(hipMemset(p, 0xAB, n), "hipMemset b");
    return p;
  };
  // fp16 reference run.
  float* q1 = alloc_f(kTokens * kHeads * kD);
  float* g1 = alloc_f(kTokens * kHeads * kD);
  __half* k1 = alloc_h(kCapacity * kKvDim);
  __half* v1 = alloc_h(kCapacity * kKvDim);
  Check(q::PrepareAttention(d_packed, kStride, d_qg, d_kg, q1, g1, k1, v1,
                            kTokens, kHeads, kKvHeads, kD, kRotary, d_start,
                            kTheta, kEps, 0),
        "PrepareAttention runs");
  // K-only run.
  float* q2 = alloc_f(kTokens * kHeads * kD);
  float* g2 = alloc_f(kTokens * kHeads * kD);
  std::uint8_t* k2 = alloc_b(kCapacity * kQ8Row);
  __half* v2 = alloc_h(kCapacity * kKvDim);
  Check(q::PrepareAttentionKq8(d_packed, kStride, d_qg, d_kg, q2, g2, k2, v2,
                               kTokens, kHeads, kKvHeads, kD, kRotary,
                               d_start, kTheta, kEps, 0),
        "PrepareAttentionKq8 runs");
  // Both-q8 run (KQ-6) for its K leg.
  float* q3 = alloc_f(kTokens * kHeads * kD);
  float* g3 = alloc_f(kTokens * kHeads * kD);
  std::uint8_t* k3 = alloc_b(kCapacity * kQ8Row);
  std::uint8_t* v3 = alloc_b(kCapacity * kQ8Row);
  Check(q::PrepareAttentionQ8(d_packed, kStride, d_qg, d_kg, q3, g3, k3, v3,
                              kTokens, kHeads, kKvHeads, kD, kRotary,
                              d_start, kTheta, kEps, 0),
        "PrepareAttentionQ8 runs");
  CheckHip(hipDeviceSynchronize(), "sync prepare");

  const auto hq1 = Download(q1, kTokens * kHeads * kD);
  const auto hq2 = Download(q2, kTokens * kHeads * kD);
  const auto hg1 = Download(g1, kTokens * kHeads * kD);
  const auto hg2 = Download(g2, kTokens * kHeads * kD);
  Check(hq1 == hq2, "Kq8 prepare: q identical to fp16 prepare");
  Check(hg1 == hg2, "Kq8 prepare: gate identical to fp16 prepare");
  const auto hv1 = Download(v1, kCapacity * kKvDim);
  const auto hv2 = Download(v2, kCapacity * kKvDim);
  Check(std::memcmp(hv1.data(), hv2.data(),
                    kCapacity * kKvDim * sizeof(__half)) == 0,
        "Kq8 prepare: V cache byte-identical to fp16 prepare");
  const auto hk1 = Download(k1, kCapacity * kKvDim);
  const auto hk2 = Download(k2, kCapacity * kQ8Row);
  const auto hk3 = Download(k3, kCapacity * kQ8Row);
  Check(std::memcmp(hk2.data() + kStart * kQ8Row, hk3.data() + kStart * kQ8Row,
                    kTokens * kQ8Row) == 0,
        "Kq8 prepare: K bytes identical to PrepareAttentionQ8 K leg");
  // Oracle cross-check + KQ-1 bound + ordering proof per stored row.
  // The oracle input is the POST-RoPE fp16 K row (the stored values,
  // fp16-rounded): its codes must sit within one step of the GPU's
  // fp32-staged codes and its scale bits within one fp16 ulp.
  std::vector<float> back(kKvDim);
  float worst_k = 0.0F, worst_pre_rope = 0.0F;
  int worst_code_step = 0, worst_scale_ulp = 0;
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    const std::size_t row = kStart + t;
    std::vector<float> krow(kKvDim);
    for (std::uint32_t i = 0; i < kKvDim; ++i)
      krow[i] = __half2float(hk1[row * kKvDim + i]);
    std::vector<std::uint8_t> expected(kQ8Row);
    Check(m::QuantizeQ8Row(std::span<const float>(krow.data(), kKvDim),
                           expected.data()) == m::Q8Status::kOk,
          "oracle quantize post-RoPE K row");
    const std::uint8_t* gpu_row = hk2.data() + row * kQ8Row;
    for (std::size_t b = 0; b < kKvDim / 32; ++b) {
      for (std::size_t i = 0; i < 32; ++i) {
        const int step =
            std::abs(static_cast<int>(
                         static_cast<std::int8_t>(gpu_row[b * 32 + i])) -
                     static_cast<int>(
                         static_cast<std::int8_t>(expected[b * 32 + i])));
        worst_code_step = std::max(worst_code_step, step);
      }
      const int ulp = std::abs(
          static_cast<int>(StoredScaleBits(gpu_row, kKvDim, b)) -
          static_cast<int>(StoredScaleBits(expected.data(), kKvDim, b)));
      worst_scale_ulp = std::max(worst_scale_ulp, ulp);
    }
    Check(m::DequantizeQ8Row(gpu_row,
                             std::span<float>(back.data(), kKvDim)) ==
              m::Q8Status::kOk,
          "oracle dequantize stored K");
    for (std::size_t b = 0; b < kKvDim / 32; ++b) {
      float amax = 0.0F;
      for (std::size_t i = b * 32; i < b * 32 + 32; ++i)
        amax = std::max(amax, std::fabs(krow[i]));
      const float stored = StoredScale(gpu_row, kKvDim, b);
      // KQ-6's prepare slack: one stored-scale step covers the fp16
      // rounding of the reference row.
      const float bound =
          m::Q8ErrorBound(amax / 127.0F, stored) + stored + 1e-5F;
      for (std::size_t i = b * 32; i < b * 32 + 32; ++i) {
        const float diff = std::fabs(back[i] - krow[i]);
        worst_k = std::max(worst_k, diff);
        Check(diff <= bound,
              "Kq8 prepare: dequantized K inside KQ-1 block bound");
      }
    }
    // Ordering proof (KQ-6's): the dequantized K must NOT match the
    // pre-RoPE normed K on the rotated dimensions.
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
  }
  Check(worst_code_step <= 1,
        "Kq8 prepare: K codes within one step of the KQ-3 oracle");
  Check(worst_scale_ulp <= 1,
        "Kq8 prepare: K scale bits within one fp16 ulp of the oracle");
  std::cout << "prepare_kq8: q/gate identical, V byte-identical, K "
               "byte-exact vs the KQ-6 K leg; vs oracle(fp16 row): "
               "worst code step="
            << worst_code_step << " worst scale ulp=" << worst_scale_ulp
            << " worst K diff vs post-RoPE fp16=" << worst_k
            << " worst K diff vs PRE-RoPE normed K=" << worst_pre_rope
            << '\n';
  Check(worst_pre_rope > 0.05F,
        "stored K is post-RoPE: it differs materially from the pre-RoPE "
        "normed K on rotated dimensions (KQ-4 ordering)");
  // Geometry refusal: a head width not divisible by 32 is refused
  // here (the caller's Rope + StoreKvQ8 fallback owns it).
  Check(!q::PrepareAttentionKq8(d_packed, kStride, d_qg, d_kg, q2, g2, k2, v2,
                                1, 1, 1, 100, 64, d_start, kTheta, kEps, 0),
        "PrepareAttentionKq8 refuses d % 32 != 0");
}

// ------------------------------------------------------------ AttentionKq8
struct AttnOut {
  std::vector<float> out;
};
// kq8 == nullptr: stock fp16 reader. Otherwise the fused Kq8 reader.
AttnOut RunAttention(const float* q, const __half* k, const __half* v,
                     const std::uint8_t* kq8, std::uint32_t kv_heads,
                     std::uint32_t n_tokens, std::uint32_t* d_start,
                     std::uint32_t splits) {
  // The scalar reader's launch rule needs (heads/kv_heads) % 4 == 0:
  // the model's own shape class (8 query heads over 2 KV heads, or
  // over a single KV head). Ratio 1 (kv_heads == heads) is refused
  // by the launcher itself, as it is for the fp16 reader.
  constexpr std::uint32_t kHeads = 8, kD = 256;
  float* out = nullptr;
  CheckHip(hipMalloc(&out, n_tokens * kHeads * kD * sizeof(float)),
           "hipMalloc out");
  float* partials = nullptr;
  if (splits > 1) {
    CheckHip(hipMalloc(&partials, n_tokens * kHeads * splits * (kD + 2) *
                                      sizeof(float)),
             "hipMalloc partials");
  }
  if (kq8 != nullptr) {
    q::AttentionKq8(q, kq8, v, nullptr, 0, out, partials, splits, n_tokens,
                    d_start, kHeads, kv_heads, kD, 4, 0);
  } else {
    q::Attention(q, k, v, nullptr, 0, out, partials, splits, n_tokens,
                 d_start, kHeads, kv_heads, kD, 4, 0);
  }
  CheckHip(hipDeviceSynchronize(), "sync attention");
  AttnOut r{Download(out, n_tokens * kHeads * kD)};
  hipFree(out);
  hipFree(partials);
  return r;
}

void TestAttentionKq8Geometry(std::uint32_t kv_heads, const char* label) {
  constexpr std::uint32_t kHeads = 8, kD = 256;
  const std::uint32_t kv_dim = kv_heads * kD;
  const std::size_t q8_row = (kv_dim / 32) * 34;
  constexpr std::uint32_t kStored = 40;

  std::uint32_t rng = 0x5EED1234U;
  std::vector<float> kf(kStored * kv_dim), vf(kStored * kv_dim);
  for (auto& x : kf) x = Uniform(&rng, -1.2F, 1.2F);
  for (auto& x : vf) x = Uniform(&rng, -1.2F, 1.2F);
  // Token 13: zero K row (zero-group at row scale). Token 20: an
  // outlier block in K (block 3 of the row carries +-40).
  std::fill(kf.begin() + 13 * kv_dim, kf.begin() + 14 * kv_dim, 0.0F);
  for (std::uint32_t i = 0; i < 32; ++i)
    kf[20 * kv_dim + 3 * 32 + i] = (i % 2 ? -40.0F : 40.0F);

  float* d_kf = Upload(kf);
  float* d_vf = Upload(vf);
  std::vector<std::uint32_t> zero{0};
  std::uint32_t* d_zero = Upload(zero);
  __half *d_k = nullptr, *d_v = nullptr;
  CheckHip(hipMalloc(&d_k, kStored * kv_dim * sizeof(__half)), "malloc k");
  CheckHip(hipMalloc(&d_v, kStored * kv_dim * sizeof(__half)), "malloc v");
  q::StoreKv(d_kf, d_k, kStored, kv_dim, d_zero, 0);
  q::StoreKv(d_vf, d_v, kStored, kv_dim, d_zero, 0);

  // q8 K bytes + oracle-dequantized fp16 K cache.
  std::vector<std::uint8_t> kq8(kStored * q8_row);
  std::vector<float> kdeq(kStored * kv_dim);
  for (std::uint32_t t = 0; t < kStored; ++t) {
    Check(m::QuantizeQ8Row(
              std::span<const float>(kf.data() + t * kv_dim, kv_dim),
              kq8.data() + t * q8_row) == m::Q8Status::kOk,
          "oracle quantize K row");
    Check(m::DequantizeQ8Row(
              kq8.data() + t * q8_row,
              std::span<float>(kdeq.data() + t * kv_dim, kv_dim)) ==
              m::Q8Status::kOk,
          "oracle dequantize K row");
  }
  const double k_frob = RelFrob(kdeq, kf);
  std::cout << label << " k_isolation: rel_frobenius(dequantized K vs "
               "fp16 K) = "
            << k_frob << " over " << kStored << " rows x " << kv_dim
            << " values\n";
  Check(k_frob > 0.0 && k_frob <= 0.01,
        "isolated-K Frobenius within the q8_0 sanity band (<=1%)");
  float* d_kdeq_f = Upload(kdeq);
  __half* d_kdeq = nullptr;
  CheckHip(hipMalloc(&d_kdeq, kStored * kv_dim * sizeof(__half)),
           "malloc kdeq");
  q::StoreKv(d_kdeq_f, d_kdeq, kStored, kv_dim, d_zero, 0);
  std::uint8_t* d_kq8 = Upload(kq8);
  CheckHip(hipDeviceSynchronize(), "sync stores");

  // Queries at positions 37..39 (start_pos 37, 3 tokens).
  std::vector<float> qf(3 * kHeads * kD);
  for (auto& x : qf) x = Uniform(&rng, -1.0F, 1.0F);
  float* d_q = Upload(qf);
  std::vector<std::uint32_t> start{37};
  std::uint32_t* d_start = Upload(start);

  const auto a = RunAttention(d_q, d_k, d_v, nullptr, kv_heads, 3, d_start, 1);
  Check(MaxAbs(a.out, std::vector<float>(a.out.size(), 0.0F)) > 0.1,
        "fp16 attention output is non-trivial (anti-vacuity guard)");
  const auto b =
      RunAttention(d_q, d_kdeq, d_v, nullptr, kv_heads, 3, d_start, 1);
  const auto c = RunAttention(d_q, nullptr, d_v, d_kq8, kv_heads, 3, d_start, 1);
  const double impl_max = MaxAbs(c.out, b.out);
  const double impl_frob = RelFrob(c.out, b.out);
  const double iso_frob = RelFrob(c.out, a.out);
  const double iso_max = MaxAbs(c.out, a.out);
  std::cout << label
            << " attention_kq8 (3 queries @37..39, dense): fused-vs-"
               "reference-decoded max_abs="
            << impl_max << " rel_frob=" << impl_frob
            << " | isolated-K effect vs fp16: rel_frob=" << iso_frob
            << " max_abs=" << iso_max << '\n';
  Check(impl_max <= 5e-3, "fused Kq8 reader matches reference-decoded "
                          "attention (implementation error isolated)");
  Check(iso_frob <= 0.05, "isolated-K attention effect inside sanity band");

  // Splits/partials road (n_tokens=2, splits=4) must agree with splits=1.
  std::vector<std::uint32_t> start2{38};
  std::uint32_t* d_start2 = Upload(start2);
  const auto c1 = RunAttention(d_q, nullptr, d_v, d_kq8, kv_heads, 2, d_start2, 1);
  const auto c4 = RunAttention(d_q, nullptr, d_v, d_kq8, kv_heads, 2, d_start2, 4);
  const double split_max = MaxAbs(c4.out, c1.out);
  std::cout << label << " attention_kq8 splits: max_abs(splits=4 vs "
               "splits=1) = "
            << split_max << '\n';
  Check(split_max <= 5e-3, "Kq8 reader: split partials merge agrees");

  // Single-token decode at depth 39 (start_pos 39, 1 token).
  std::vector<std::uint32_t> start3{39};
  std::uint32_t* d_start3 = Upload(start3);
  const auto b1 =
      RunAttention(d_q, d_kdeq, d_v, nullptr, kv_heads, 1, d_start3, 1);
  const auto c1d =
      RunAttention(d_q, nullptr, d_v, d_kq8, kv_heads, 1, d_start3, 1);
  const double dec_max = MaxAbs(c1d.out, b1.out);
  std::cout << label << " attention_kq8 decode@39: fused-vs-reference "
               "max_abs = "
            << dec_max << '\n';
  Check(dec_max <= 5e-3, "Kq8 reader: single-token decode agrees");
}

void TestAttentionKq8() {
  // GQA: the model's own shape class, 8 query heads over 2 KV heads.
  TestAttentionKq8Geometry(2, "[gqa 8/2]");
  // MQA: every query head on one KV head.
  TestAttentionKq8Geometry(1, "[mqa 8/1]");
}

}  // namespace

// ------------------------------------------------------ model pair + live leg
namespace gufo::models::qwen4exp {
struct LoraTestAccess {
  static rocm::Session* Native(Session& s) { return s.session_.get(); }
};
}  // namespace gufo::models::qwen4exp
namespace gufo::models::qwen4exp::rocm {
struct ExecutorTestAccess {
  static void StampKq8(Session& s) {
    for (auto& at : s.attention_) at.kv_dtype = gufo::mem::KvDtype::kQ8_0;
    s.mtp_.kv_dtype = gufo::mem::KvDtype::kQ8_0;
  }
  static bool AllKq8(const Session& s) {
    for (const auto& at : s.attention_)
      if (at.kv_dtype != gufo::mem::KvDtype::kQ8_0 ||
          at.v_dtype != gufo::mem::KvDtype::kFp16)
        return false;
    return true;
  }
};
}  // namespace gufo::models::qwen4exp::rocm

namespace {
void TestModelPair() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: model pair/live legs skipped\n";
    return;
  }
  using namespace gufo::models;
  using gufo::mem::KvDtype;
  qwen4exp::ModelOptions options;
  options.traits = &qwen4_35b_a3b::Traits();
  options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
  options.max_context = 32768;
  std::string err;
  auto model = qwen4exp::Model::Load(path, options, &err);
  Check(model != nullptr, ("Model::Load: " + err).c_str());
  if (!model) return;
  const auto mode = gufo::core::SessionMode::kAutoregressive;
  constexpr std::uint32_t kCtx = 4096;

  // Per-tensor support gate: the K-only pair is refused while the
  // probe is dark (light-up guard), the fp16 pair is admitted with
  // both stamps fp16. Pair pricing is KQ-7's battery, not repeated.
  std::string serr;
  auto refused = model->CreateSession(mode, kCtx, KvDtype::kQ8_0,
                                      KvDtype::kFp16, &serr);
  Check(refused == nullptr,
        "CreateSession (q8_0, fp16) refused while probe is dark");
  auto plain = model->CreateSession(mode, kCtx, KvDtype::kFp16,
                                    KvDtype::kFp16, &serr);
  Check(plain != nullptr, ("CreateSession (fp16, fp16): " + serr).c_str());
  if (plain) {
    Check(plain->kv_dtype() == KvDtype::kFp16 &&
              plain->v_dtype() == KvDtype::kFp16,
          "fp16 pair session stamps read back (fp16, fp16)");
  }

  // Live fixture run: restamp a second fp16 session's K to q8_0 via
  // the test-access seam (its K regions stay fp16-sized; the q8 rows
  // the dispatch writes are narrower, so every write lands inside
  // the region) and feed both sessions the same prompt.
  auto mixed = model->CreateSession(mode, kCtx, KvDtype::kFp16, &serr);
  Check(mixed != nullptr, ("CreateSession fixture: " + serr).c_str());
  if (!plain || !mixed) return;
  auto* native = qwen4exp::LoraTestAccess::Native(*mixed);
  Check(native != nullptr, "fixture native session");
  qwen4exp::rocm::ExecutorTestAccess::StampKq8(*native);
  Check(qwen4exp::rocm::ExecutorTestAccess::AllKq8(*native),
        "fixture session restamped (q8_0 K, fp16 V) on every layer");
  const auto prompt = model->Tokenize("The capital of France is");
  std::string ferr;
  Check(plain->Sync(prompt, &ferr), ("fp16 Sync: " + ferr).c_str());
  Check(mixed->Sync(prompt, &ferr), ("mixed Sync: " + ferr).c_str());
  const auto lf = plain->Logits();
  const auto lm = mixed->Logits();
  Check(lf.size() == lm.size() && !lf.empty(), "logits present");
  std::vector<float> a(lf.begin(), lf.end()), b(lm.begin(), lm.end());
  const auto top = [](const std::vector<float>& v) {
    return static_cast<std::int32_t>(
        std::max_element(v.begin(), v.end()) - v.begin());
  };
  const double lf_frob = RelFrob(b, a);
  const double lf_max = MaxAbs(b, a);
  std::cout << "live fixture: fp16 top1=" << top(a)
            << " mixed top1=" << top(b)
            << " logits rel_frob=" << lf_frob << " max_abs=" << lf_max
            << '\n';
  Check(top(a) == top(b),
        "live K-only session: next-token top-1 agrees with fp16");
  Check(lf_frob <= 0.05, "live K-only logits inside sanity band");
  // One decode step at depth: feed each session its own fp16 argmax.
  const std::int32_t next = top(a);
  Check(plain->Evaluate(next, &ferr),
        ("fp16 decode Evaluate: " + ferr).c_str());
  Check(mixed->Evaluate(next, &ferr),
        ("mixed decode Evaluate: " + ferr).c_str());
  const auto lf2 = plain->Logits();
  const auto lm2 = mixed->Logits();
  std::vector<float> a2(lf2.begin(), lf2.end()), b2(lm2.begin(), lm2.end());
  std::cout << "live fixture decode step: fp16 top1=" << top(a2)
            << " mixed top1=" << top(b2)
            << " logits rel_frob=" << RelFrob(b2, a2)
            << " max_abs=" << MaxAbs(b2, a2) << '\n';
  Check(top(a2) == top(b2),
        "live K-only session: decode-step top-1 agrees with fp16");
}
}  // namespace

int main() {
  try {
    TestPrepareKq8();
    TestAttentionKq8();
    TestModelPair();
  } catch (const std::exception& e) {
    std::cerr << "FAIL(exception): " << e.what() << '\n';
    return 1;
  }
  std::cout << "qwen4exp_kv_q8_k_only_test: " << g_checks << " checks, "
            << g_failures << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
