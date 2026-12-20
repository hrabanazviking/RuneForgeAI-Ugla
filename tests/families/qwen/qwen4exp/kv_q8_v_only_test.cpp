// KQ-7 gate battery: V-only live integration (Stage 1 isolation).
//
// Shape under test: (k_dtype = fp16, v_dtype = q8_0) -- the KQ-1
// descriptor's independent pair, Aesir J-090's protect-V-first order.
// Three legs:
//  1. PrepareAttentionVq8 vs PrepareAttention on the same packed
//     input: q/gate identical, the K cache BYTE-IDENTICAL (the K leg
//     is untouched by this slice), and the V bytes byte-identical to
//     both the KQ-3 oracle's quantization of the fp16 V rows and the
//     V leg of KQ-6's PrepareAttentionQ8.
//  2. AttentionVq8 under the three-comparator discipline (Veyrunn
//     s7 Gate 2): (A) fp16 attention, (B) reference-decoded quantized
//     attention (oracle-dequantized V in an fp16 cache through the
//     stock reader), (C) the fused reader over q8_0 V bytes. C vs B
//     isolates implementation error; A vs C is the isolated-V
//     quantization effect, recorded with the per-tensor relative
//     Frobenius of dequantized V vs fp16 V for KQ-12 to consume.
//  3. On the real GGUF (env GUFO_QWEN4_GGUF): pair pricing
//     (SessionBytes / DemandMappedBytes), the per-tensor support
//     gate at CreateSession (the mixed pair is REFUSED while the
//     probe reports q8_0 unsupported -- light-up stays KQ-15), and a
//     live fixture run: an fp16 session restamped to (fp16, q8_0)
//     through the test-access seam feeds the same prompt as an fp16
//     session; next-token logits are compared teacher-forced style.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

// ------------------------------------------------------- PrepareAttentionVq8
void TestPrepareVq8() {
  constexpr std::uint32_t kHeads = 4, kKvHeads = 2, kD = 256, kRotary = 64;
  constexpr std::uint32_t kTokens = 3, kStart = 7, kCapacity = 16;
  constexpr std::uint32_t kKvDim = kKvHeads * kD;               // 512
  constexpr std::size_t kQ8Row = (kKvDim / 32) * 34;            // 544
  constexpr std::uint32_t kStride = 2 * (kHeads + kKvHeads) * kD;

  std::vector<float> packed(kTokens * kStride);
  std::uint32_t rng = 0xC0FFEE11U;
  for (auto& v : packed) v = Uniform(&rng, -1.5F, 1.5F);
  std::vector<std::uint32_t> start{kStart};

  float* d_packed = Upload(packed);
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
  Check(q::PrepareAttention(d_packed, kStride, nullptr, nullptr, q1, g1, k1,
                            v1, kTokens, kHeads, kKvHeads, kD, kRotary,
                            d_start, 10000.0F, 1e-6F, 0),
        "PrepareAttention runs");
  // V-only run.
  float* q2 = alloc_f(kTokens * kHeads * kD);
  float* g2 = alloc_f(kTokens * kHeads * kD);
  __half* k2 = alloc_h(kCapacity * kKvDim);
  std::uint8_t* v2 = alloc_b(kCapacity * kQ8Row);
  Check(q::PrepareAttentionVq8(d_packed, kStride, nullptr, nullptr, q2, g2, k2,
                               v2, kTokens, kHeads, kKvHeads, kD, kRotary,
                               d_start, 10000.0F, 1e-6F, 0),
        "PrepareAttentionVq8 runs");
  // Both-q8 run (KQ-6) for its V leg.
  float* q3 = alloc_f(kTokens * kHeads * kD);
  float* g3 = alloc_f(kTokens * kHeads * kD);
  std::uint8_t* k3 = alloc_b(kCapacity * kQ8Row);
  std::uint8_t* v3 = alloc_b(kCapacity * kQ8Row);
  Check(q::PrepareAttentionQ8(d_packed, kStride, nullptr, nullptr, q3, g3, k3,
                              v3, kTokens, kHeads, kKvHeads, kD, kRotary,
                              d_start, 10000.0F, 1e-6F, 0),
        "PrepareAttentionQ8 runs");
  CheckHip(hipDeviceSynchronize(), "sync prepare");

  const auto hq1 = Download(q1, kTokens * kHeads * kD);
  const auto hq2 = Download(q2, kTokens * kHeads * kD);
  const auto hg1 = Download(g1, kTokens * kHeads * kD);
  const auto hg2 = Download(g2, kTokens * kHeads * kD);
  Check(hq1 == hq2, "Vq8 prepare: q identical to fp16 prepare");
  Check(hg1 == hg2, "Vq8 prepare: gate identical to fp16 prepare");
  const auto hk1 = Download(k1, kCapacity * kKvDim);
  const auto hk2 = Download(k2, kCapacity * kKvDim);
  Check(std::memcmp(hk1.data(), hk2.data(),
                    kCapacity * kKvDim * sizeof(__half)) == 0,
        "Vq8 prepare: K cache byte-identical to fp16 prepare");
  const auto hv1 = Download(v1, kCapacity * kKvDim);
  const auto hv2 = Download(v2, kCapacity * kQ8Row);
  const auto hv3 = Download(v3, kCapacity * kQ8Row);
  Check(std::memcmp(hv2.data() + kStart * kQ8Row, hv3.data() + kStart * kQ8Row,
                    kTokens * kQ8Row) == 0,
        "Vq8 prepare: V bytes identical to PrepareAttentionQ8 V leg");
  // Oracle parity + error bound per stored row. The oracle input is
  // the RAW packed V segment -- the values the GPU kernel actually
  // consumed -- not the fp16 cache row hv1 (quantizing the rounded
  // row instead shifts ~1% of codes by one step; that is the
  // reference's rounding, not the store's error).
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    std::vector<float> vrow(kKvDim);
    for (std::uint32_t i = 0; i < kKvDim; ++i)
      vrow[i] = packed[t * kStride + 2 * (kHeads * kD) + kKvDim + i];
    // Sanity: the fp16 prepare wrote exactly these values, rounded.
    for (std::uint32_t i = 0; i < kKvDim; ++i)
      Check(__half2float(hv1[(kStart + t) * kKvDim + i]) ==
                __half2float(__float2half(vrow[i])),
            "fp16 prepare V row is the raw segment, fp16-rounded");
    std::vector<std::uint8_t> expected(kQ8Row);
    const auto st = m::QuantizeQ8Row(
        std::span<const float>(vrow.data(), kKvDim), expected.data());
    Check(st == m::Q8Status::kOk, "oracle quantize ok");
    if (std::memcmp(expected.data(), hv2.data() + (kStart + t) * kQ8Row,
                    kQ8Row) != 0) {
      std::size_t ndiff = 0;
      for (std::size_t i = 0; i < kQ8Row; ++i)
        if (expected[i] != hv2[(kStart + t) * kQ8Row + i]) {
          if (ndiff < 8)
            std::cout << "  byte diff t=" << t << " off=" << i
                      << " oracle=" << static_cast<int>(expected[i])
                      << " gpu="
                      << static_cast<int>(hv2[(kStart + t) * kQ8Row + i])
                      << std::endl;
          ++ndiff;
        }
      std::cout << "  row t=" << t << " total byte diffs=" << ndiff
                << std::endl;
    }
    Check(std::memcmp(expected.data(), hv2.data() + (kStart + t) * kQ8Row,
                      kQ8Row) == 0,
          "Vq8 prepare: V row byte-exact vs KQ-3 oracle");
    std::vector<float> deq(kKvDim);
    const auto dst = m::DequantizeQ8Row(
        hv2.data() + (kStart + t) * kQ8Row,
        std::span<float>(deq.data(), kKvDim));
    Check(dst == m::Q8Status::kOk, "oracle dequantize ok");
    for (std::uint32_t b = 0; b < kKvDim / 32; ++b) {
      const std::size_t so = m::Q8ScaleOffset(kKvDim, b);
      const auto bits = static_cast<std::uint16_t>(
          hv2[(kStart + t) * kQ8Row + so] |
          (static_cast<std::uint16_t>(hv2[(kStart + t) * kQ8Row + so + 1])
           << 8));
      const float scale = m::Q8FloatFromFp16Bits(bits);
      float amax = 0.0F;
      for (std::uint32_t i = 0; i < 32; ++i)
        amax = std::max(amax, std::fabs(vrow[b * 32 + i]));
      // The KQ-1 bound with the fp16-stored scale (oracle's own
      // Q8ErrorBound): d/2 + 127*|d - d_stored|, d = amax/127.
      const float bound =
          amax == 0.0F ? 0.0F : m::Q8ErrorBound(amax / 127.0F, scale);
      for (std::uint32_t i = 0; i < 32; ++i) {
        const float err = std::fabs(deq[b * 32 + i] - vrow[b * 32 + i]);
        Check(err <= bound + 1e-6F,
              "Vq8 prepare: dequantized V inside KQ-1 block bound");
      }
    }
  }
  std::cout << "prepare_vq8: q/gate identical, K byte-identical, V "
               "byte-exact vs oracle and vs the KQ-6 V leg\n";
}

// ------------------------------------------------------------ AttentionVq8
struct AttnOut {
  std::vector<float> out;
};
AttnOut RunAttention(const float* q, const __half* k, const __half* v,
                     const std::uint8_t* vq8, std::uint32_t n_tokens,
                     std::uint32_t* d_start, std::uint32_t splits) {
  // The scalar reader's launch rule needs (heads/kv_heads) % 4 == 0:
  // the model's own shape class (8 query heads over 2 KV heads).
  constexpr std::uint32_t kHeads = 8, kKvHeads = 2, kD = 256;
  float* out = nullptr;
  CheckHip(hipMalloc(&out, n_tokens * kHeads * kD * sizeof(float)),
           "hipMalloc out");
  float* partials = nullptr;
  if (splits > 1) {
    CheckHip(hipMalloc(&partials, n_tokens * kHeads * splits * (kD + 2) *
                                      sizeof(float)),
             "hipMalloc partials");
  }
  if (vq8 != nullptr) {
    q::AttentionVq8(q, k, vq8, nullptr, 0, out, partials, splits, n_tokens,
                    d_start, kHeads, kKvHeads, kD, 4, 0);
  } else {
    q::Attention(q, k, v, nullptr, 0, out, partials, splits, n_tokens, d_start,
                 kHeads, kKvHeads, kD, 4, 0);
  }
  CheckHip(hipDeviceSynchronize(), "sync attention");
  AttnOut r{Download(out, n_tokens * kHeads * kD)};
  hipFree(out);
  hipFree(partials);
  return r;
}

void TestAttentionVq8() {
  constexpr std::uint32_t kHeads = 8, kKvHeads = 2, kD = 256;
  constexpr std::uint32_t kKvDim = kKvHeads * kD;
  constexpr std::size_t kQ8Row = (kKvDim / 32) * 34;
  constexpr std::uint32_t kStored = 40;

  std::uint32_t rng = 0x5EED1234U;
  std::vector<float> kf(kStored * kKvDim), vf(kStored * kKvDim);
  for (auto& x : kf) x = Uniform(&rng, -1.2F, 1.2F);
  for (auto& x : vf) x = Uniform(&rng, -1.2F, 1.2F);
  // Token 13: zero V row (zero-group at row scale). Token 20: an
  // outlier block in V (block 3 of the row carries +-40).
  std::fill(vf.begin() + 13 * kKvDim, vf.begin() + 14 * kKvDim, 0.0F);
  for (std::uint32_t i = 0; i < 32; ++i)
    vf[20 * kKvDim + 3 * 32 + i] = (i % 2 ? -40.0F : 40.0F);

  float* d_kf = Upload(kf);
  float* d_vf = Upload(vf);
  std::vector<std::uint32_t> zero{0};
  std::uint32_t* d_zero = Upload(zero);
  __half *d_k = nullptr, *d_v = nullptr;
  CheckHip(hipMalloc(&d_k, kStored * kKvDim * sizeof(__half)), "malloc k");
  CheckHip(hipMalloc(&d_v, kStored * kKvDim * sizeof(__half)), "malloc v");
  q::StoreKv(d_kf, d_k, kStored, kKvDim, d_zero, 0);
  q::StoreKv(d_vf, d_v, kStored, kKvDim, d_zero, 0);

  // q8 V bytes + oracle-dequantized fp16 V cache.
  std::vector<std::uint8_t> vq8(kStored * kQ8Row);
  std::vector<float> vdeq(kStored * kKvDim);
  for (std::uint32_t t = 0; t < kStored; ++t) {
    Check(m::QuantizeQ8Row(
              std::span<const float>(vf.data() + t * kKvDim, kKvDim),
              vq8.data() + t * kQ8Row) == m::Q8Status::kOk,
          "oracle quantize V row");
    Check(m::DequantizeQ8Row(
              vq8.data() + t * kQ8Row,
              std::span<float>(vdeq.data() + t * kKvDim, kKvDim)) ==
              m::Q8Status::kOk,
          "oracle dequantize V row");
  }
  const double v_frob = RelFrob(vdeq, vf);
  std::cout << "v_isolation: rel_frobenius(dequantized V vs fp16 V) = "
            << v_frob << " over " << kStored << " rows x " << kKvDim
            << " values\n";
  Check(v_frob > 0.0 && v_frob <= 0.01,
        "isolated-V Frobenius within the q8_0 sanity band (<=1%)");
  float* d_vdeq_f = Upload(vdeq);
  __half* d_vdeq = nullptr;
  CheckHip(hipMalloc(&d_vdeq, kStored * kKvDim * sizeof(__half)),
           "malloc vdeq");
  q::StoreKv(d_vdeq_f, d_vdeq, kStored, kKvDim, d_zero, 0);
  std::uint8_t* d_vq8 = Upload(vq8);
  CheckHip(hipDeviceSynchronize(), "sync stores");

  // Queries at positions 37..39 (start_pos 37, 3 tokens).
  std::vector<float> qf(3 * kHeads * kD);
  for (auto& x : qf) x = Uniform(&rng, -1.0F, 1.0F);
  float* d_q = Upload(qf);
  std::vector<std::uint32_t> start{37};
  std::uint32_t* d_start = Upload(start);

  const auto a = RunAttention(d_q, d_k, d_v, nullptr, 3, d_start, 1);
  Check(MaxAbs(a.out, std::vector<float>(a.out.size(), 0.0F)) > 0.1,
        "fp16 attention output is non-trivial (anti-vacuity guard)");
  const auto b = RunAttention(d_q, d_k, d_vdeq, nullptr, 3, d_start, 1);
  const auto c = RunAttention(d_q, d_k, nullptr, d_vq8, 3, d_start, 1);
  const double impl_max = MaxAbs(c.out, b.out);
  const double impl_frob = RelFrob(c.out, b.out);
  const double iso_frob = RelFrob(c.out, a.out);
  const double iso_max = MaxAbs(c.out, a.out);
  std::cout << "attention_vq8 (3 queries @37..39, dense): fused-vs-"
               "reference-decoded max_abs="
            << impl_max << " rel_frob=" << impl_frob
            << " | isolated-V effect vs fp16: rel_frob=" << iso_frob
            << " max_abs=" << iso_max << '\n';
  Check(impl_max <= 5e-3, "fused Vq8 reader matches reference-decoded "
                          "attention (implementation error isolated)");
  Check(iso_frob <= 0.05, "isolated-V attention effect inside sanity band");

  // Splits/partials road (n_tokens=2, splits=4) must agree with splits=1.
  std::vector<std::uint32_t> start2{38};
  std::uint32_t* d_start2 = Upload(start2);
  const auto c1 = RunAttention(d_q, d_k, nullptr, d_vq8, 2, d_start2, 1);
  const auto c4 = RunAttention(d_q, d_k, nullptr, d_vq8, 2, d_start2, 4);
  const double split_max = MaxAbs(c4.out, c1.out);
  std::cout << "attention_vq8 splits: max_abs(splits=4 vs splits=1) = "
            << split_max << '\n';
  Check(split_max <= 5e-3, "Vq8 reader: split partials merge agrees");

  // Single-token decode at depth 39 (start_pos 39, 1 token).
  std::vector<std::uint32_t> start3{39};
  std::uint32_t* d_start3 = Upload(start3);
  const auto b1 = RunAttention(d_q, d_k, d_vdeq, nullptr, 1, d_start3, 1);
  const auto c1d = RunAttention(d_q, d_k, nullptr, d_vq8, 1, d_start3, 1);
  const double dec_max = MaxAbs(c1d.out, b1.out);
  std::cout << "attention_vq8 decode@39: fused-vs-reference max_abs = "
            << dec_max << '\n';
  Check(dec_max <= 5e-3, "Vq8 reader: single-token decode agrees");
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
  static void StampVq8(Session& s) {
    for (auto& at : s.attention_) at.v_dtype = gufo::mem::KvDtype::kQ8_0;
    s.mtp_.v_dtype = gufo::mem::KvDtype::kQ8_0;
  }
  static bool AllVq8(const Session& s) {
    for (const auto& at : s.attention_)
      if (at.v_dtype != gufo::mem::KvDtype::kQ8_0 ||
          at.kv_dtype != gufo::mem::KvDtype::kFp16)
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
  // Pricing is page-granular (2 MiB pages): at 4096 tokens an fp16
  // KV region (4 MiB) and a q8_0 one (2.125 MiB) round to the same
  // page count, so the pair ordering is priced at 32768, where the
  // regions span 16 vs 9 pages and the deltas are exact.
  constexpr std::uint32_t kPriceCtx = 32768;

  const std::size_t b_ff = model->SessionBytes(mode, kPriceCtx, KvDtype::kFp16,
                                               KvDtype::kFp16);
  const std::size_t b_fq = model->SessionBytes(mode, kPriceCtx, KvDtype::kFp16,
                                               KvDtype::kQ8_0);
  const std::size_t b_qq = model->SessionBytes(mode, kPriceCtx, KvDtype::kQ8_0,
                                               KvDtype::kQ8_0);
  const std::size_t b_single_f =
      model->SessionBytes(mode, kPriceCtx, KvDtype::kFp16);
  const std::size_t b_single_q =
      model->SessionBytes(mode, kPriceCtx, KvDtype::kQ8_0);
  std::cout << "pair pricing: (f16,f16)=" << b_ff << " (f16,q8)=" << b_fq
            << " (q8,q8)=" << b_qq << '\n';
  Check(b_ff == b_single_f, "pair (f16,f16) == single-dtype fp16 bytes");
  Check(b_qq == b_single_q, "pair (q8,q8) == single-dtype q8_0 bytes");
  Check(b_qq < b_fq && b_fq < b_ff,
        "pair bytes order (q8,q8) < (f16,q8) < (f16,f16)");
  Check(b_ff - b_fq == b_fq - b_qq,
        "V-only saving equals K-only saving (symmetric regions)");
  const std::size_t d_ff = model->DemandMappedBytes(mode, kPriceCtx,
                                                     KvDtype::kFp16,
                                                     KvDtype::kFp16);
  const std::size_t d_fq = model->DemandMappedBytes(mode, kPriceCtx,
                                                     KvDtype::kFp16,
                                                     KvDtype::kQ8_0);
  const std::size_t d_qq = model->DemandMappedBytes(mode, kPriceCtx,
                                                     KvDtype::kQ8_0,
                                                     KvDtype::kQ8_0);
  std::cout << "pair demand-mapped: (f16,f16)=" << d_ff
            << " (f16,q8)=" << d_fq << " (q8,q8)=" << d_qq << '\n';
  Check(d_qq <= d_fq && d_fq <= d_ff,
        "demand-mapped pair bytes are monotone in the pair");

  // Per-tensor support gate: mixed pairs refused while the probe is
  // dark (light-up guard), fp16 pair admitted with both stamps fp16.
  std::string serr;
  auto refused = model->CreateSession(mode, kCtx, KvDtype::kFp16,
                                      KvDtype::kQ8_0, &serr);
  Check(refused == nullptr,
        "CreateSession (fp16, q8_0) refused while probe is dark");
  auto refused2 = model->CreateSession(mode, kCtx, KvDtype::kQ8_0,
                                       KvDtype::kFp16, &serr);
  Check(refused2 == nullptr,
        "CreateSession (q8_0, fp16) refused while probe is dark");
  auto plain = model->CreateSession(mode, kCtx, KvDtype::kFp16,
                                    KvDtype::kFp16, &serr);
  Check(plain != nullptr, ("CreateSession (fp16, fp16): " + serr).c_str());
  if (plain) {
    Check(plain->kv_dtype() == KvDtype::kFp16 &&
              plain->v_dtype() == KvDtype::kFp16,
          "fp16 pair session stamps read back (fp16, fp16)");
  }

  // Live fixture run: restamp a second fp16 session's V to q8_0 via
  // the test-access seam (its V regions stay fp16-sized; the q8 rows
  // the dispatch writes are narrower, so every write lands inside
  // the region) and feed both sessions the same prompt.
  auto mixed = model->CreateSession(mode, kCtx, KvDtype::kFp16, &serr);
  Check(mixed != nullptr, ("CreateSession fixture: " + serr).c_str());
  if (!plain || !mixed) return;
  auto* native = qwen4exp::LoraTestAccess::Native(*mixed);
  Check(native != nullptr, "fixture native session");
  qwen4exp::rocm::ExecutorTestAccess::StampVq8(*native);
  Check(qwen4exp::rocm::ExecutorTestAccess::AllVq8(*native),
        "fixture session restamped (fp16 K, q8_0 V) on every layer");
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
        "live V-only session: next-token top-1 agrees with fp16");
  Check(lf_frob <= 0.05, "live V-only logits inside sanity band");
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
        "live V-only session: decode-step top-1 agrees with fp16");
}
}  // namespace

int main() {
  try {
    TestPrepareVq8();
    TestAttentionVq8();
    TestModelPair();
  } catch (const std::exception& e) {
    std::cerr << "FAIL(exception): " << e.what() << '\n';
    return 1;
  }
  std::cout << "qwen4exp_kv_q8_v_only_test: " << g_checks << " checks, "
            << g_failures << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
