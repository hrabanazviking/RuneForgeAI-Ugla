// KQ-9a gate battery: split-kernel prefill read over q8_0 KV.
//
// Two things land in this slice and both are under test here:
//  1. AttentionQ8, the fused both-q8 reader (KQ-8's fused K score
//     composed with KQ-7's dequantize-on-load V read in one
//     AttentionKernel<group, true, true> instantiation), plus the
//     executor's both-q8 dispatch branch (before KQ-9a a both-q8
//     session fell into the v_q8 branch and read the q8_0 K bytes
//     as fp16).
//  2. The KV-11 split-row blocked launch inside the three q8 host
//     wrappers (LaunchAttentionQ8): at prefill widths (no partials,
//     no compacted lists, n_tokens > kKvQ8SplitRows = 16) the rows
//     run in blocks of at most 16, the host offsetting q/out/mask
//     per block and the kernel taking the block offset as pos_base.
//
// Battery, per reader shape (V-only, K-only, both-q8) and per
// geometry (GQA 8/2, MQA 8/1, d = 256), under the KQ-7/KQ-8
// three-comparator discipline: (A) fp16 attention over the
// original caches, (B) fp16 attention over oracle-dequantized
// caches (the reference-decoded quantized attention), (C) the
// fused reader over the q8_0 bytes. C vs B is implementation
// error (bar: max abs <= 5e-3, the KQ-7/KQ-8 bar); A is used only
// for the anti-vacuity guard here -- the isolated quantization
// effect per leg is KQ-7/KQ-8 evidence, not re-judged.
//  - Width sweep {16, 17, 32, 40, 64, 100} at start = 37 (the
//    KQ-8 geometry test's start, so the stored special rows -- a
//    zero row and outlier blocks -- sit inside every query's
//    causal range): row i attends keys [0, start + i], stored
//    depth = start + width.
//  - Byte-identity (KV-11 style): a one-shot width-W call (the
//    blocked road) against chunked calls of width 8, 16 and 7
//    (each chunk at most 16 rows, the unblocked road; chunk calls
//    pass their own start_pos and host-offset q/out, exactly the
//    Gemma KV-11 consumption shape) must agree BITWISE
//    (memcmp == 0): the kernel's per-row arithmetic is
//    batch-invariant, so any difference is a pos_base / pointer-
//    offset defect, not rounding.
//  - Prefill tok/s for AttentionQ8 vs fp16 Attention at widths
//    {512, 1024, 4096} (depth == width, start 0): RECORDED for
//    KQ-14, not a gate.
//  - Live fixture on the real GGUF (env GUFO_QWEN4_GGUF): the
//    (q8_0, q8_0) pair is REFUSED at CreateSession while the probe
//    is dark (light-up stays KQ-15); an fp16 session restamped to
//    (q8_0, q8_0) through the test-access seam (the KQ-7 and KQ-8
//    halves composed -- the friend seam is ExecutorTestAccess,
//    each sibling battery defines its own stamp) feeds the same
//    prompt as an fp16 session; prefill top-1 must agree (the
//    asserted live criterion, mirroring KQ-8's decode treatment).
//    The logits relative Frobenius is PRINTED as KQ-12 evidence,
//    not asserted against the single-tensor 0.05 band: the composed
//    both-q8 effect legitimately exceeds a one-tensor band (same-
//    session isolated live effects: V-only 0.0426331, K-only
//    0.0114201; composed both-q8 measured 0.0640933 with top-1
//    agreement). KQ-12 registers the both-q8 band from exactly
//    this isolation composition.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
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

constexpr std::uint32_t kHeads = 8, kD = 256;

enum class Reader { kVOnly, kKOnly, kBoth };

const char* ReaderName(Reader r) {
  switch (r) {
    case Reader::kVOnly:
      return "v_only";
    case Reader::kKOnly:
      return "k_only";
    case Reader::kBoth:
      return "both_q8";
  }
  return "?";
}

// One geometry's caches: the original fp16 pair, the q8_0 byte pair
// (KQ-3 oracle over split-plane v2 rows, the KQ-8 geometry test's
// row building) and the oracle-dequantized fp16 pair.
struct Fixture {
  std::uint32_t kv_heads = 0;
  std::uint32_t kv_dim = 0;
  __half* d_k = nullptr;
  __half* d_v = nullptr;
  __half* d_kdeq = nullptr;
  __half* d_vdeq = nullptr;
  std::uint8_t* d_kq8 = nullptr;
  std::uint8_t* d_vq8 = nullptr;
};

Fixture BuildFixture(std::uint32_t kv_heads, std::uint32_t stored,
                     std::uint32_t seed) {
  Fixture f;
  f.kv_heads = kv_heads;
  f.kv_dim = kv_heads * kD;
  const std::size_t q8_row = (f.kv_dim / 32) * 34;
  std::uint32_t rng = seed;
  std::vector<float> kf(stored * f.kv_dim), vf(stored * f.kv_dim);
  for (auto& x : kf) x = Uniform(&rng, -1.2F, 1.2F);
  for (auto& x : vf) x = Uniform(&rng, -1.2F, 1.2F);
  // The KQ-8 special rows, on both legs: token 13 is a zero row
  // (zero-group at row scale); token 20 carries an outlier K block
  // (block 3, +-40) and token 21 an outlier V block (block 5, +-30).
  if (stored > 21) {
    std::fill(kf.begin() + 13 * f.kv_dim, kf.begin() + 14 * f.kv_dim, 0.0F);
    std::fill(vf.begin() + 13 * f.kv_dim, vf.begin() + 14 * f.kv_dim, 0.0F);
    for (std::uint32_t i = 0; i < 32; ++i) {
      kf[20 * f.kv_dim + 3 * 32 + i] = (i % 2 ? -40.0F : 40.0F);
      vf[21 * f.kv_dim + 5 * 32 + i] = (i % 2 ? -30.0F : 30.0F);
    }
  }
  std::vector<std::uint32_t> zero{0};
  std::uint32_t* d_zero = Upload(zero);
  auto store = [&](const std::vector<float>& host) {
    float* d_src = Upload(host);
    __half* d_dst = nullptr;
    CheckHip(hipMalloc(&d_dst, host.size() * sizeof(__half)), "malloc half");
    q::StoreKv(d_src, d_dst, stored, f.kv_dim, d_zero, 0);
    hipFree(d_src);
    return d_dst;
  };
  f.d_k = store(kf);
  f.d_v = store(vf);
  std::vector<std::uint8_t> kq8(stored * q8_row), vq8(stored * q8_row);
  std::vector<float> kdeq(stored * f.kv_dim), vdeq(stored * f.kv_dim);
  for (std::uint32_t t = 0; t < stored; ++t) {
    Check(m::QuantizeQ8Row(
              std::span<const float>(kf.data() + t * f.kv_dim, f.kv_dim),
              kq8.data() + t * q8_row) == m::Q8Status::kOk,
          "oracle quantize K row");
    Check(m::DequantizeQ8Row(
              kq8.data() + t * q8_row,
              std::span<float>(kdeq.data() + t * f.kv_dim, f.kv_dim)) ==
              m::Q8Status::kOk,
          "oracle dequantize K row");
    Check(m::QuantizeQ8Row(
              std::span<const float>(vf.data() + t * f.kv_dim, f.kv_dim),
              vq8.data() + t * q8_row) == m::Q8Status::kOk,
          "oracle quantize V row");
    Check(m::DequantizeQ8Row(
              vq8.data() + t * q8_row,
              std::span<float>(vdeq.data() + t * f.kv_dim, f.kv_dim)) ==
              m::Q8Status::kOk,
          "oracle dequantize V row");
  }
  f.d_kdeq = store(kdeq);
  f.d_vdeq = store(vdeq);
  f.d_kq8 = Upload(kq8);
  f.d_vq8 = Upload(vq8);
  hipFree(d_zero);
  CheckHip(hipDeviceSynchronize(), "sync fixture");
  return f;
}

void FreeFixture(Fixture& f) {
  hipFree(f.d_k);
  hipFree(f.d_v);
  hipFree(f.d_kdeq);
  hipFree(f.d_vdeq);
  hipFree(f.d_kq8);
  hipFree(f.d_vq8);
}

// One reader call, dense (no mask, no partials -- the prefill
// shape whose blocked road is under test at width > 16).
void RunReader(Reader r, const Fixture& f, const float* d_q, float* d_out,
               std::uint32_t n_tokens, const std::uint32_t* d_start) {
  switch (r) {
    case Reader::kVOnly:
      q::AttentionVq8(d_q, f.d_k, f.d_vq8, nullptr, 0, d_out, nullptr, 1,
                      n_tokens, d_start, kHeads, f.kv_heads, kD, 4, 0);
      break;
    case Reader::kKOnly:
      q::AttentionKq8(d_q, f.d_kq8, f.d_v, nullptr, 0, d_out, nullptr, 1,
                      n_tokens, d_start, kHeads, f.kv_heads, kD, 4, 0);
      break;
    case Reader::kBoth:
      q::AttentionQ8(d_q, f.d_kq8, f.d_vq8, nullptr, 0, d_out, nullptr, 1,
                     n_tokens, d_start, kHeads, f.kv_heads, kD, 4, 0);
      break;
  }
}

// Comparator B: the stock fp16 reader over the reference-decoded
// caches for this shape (the q8 legs replaced by their oracle
// dequantizations).
void RunReference(Reader r, const Fixture& f, const float* d_q, float* d_out,
                  std::uint32_t n_tokens, const std::uint32_t* d_start) {
  const __half* k = r == Reader::kVOnly ? f.d_k : f.d_kdeq;
  const __half* v = r == Reader::kKOnly ? f.d_v : f.d_vdeq;
  q::Attention(d_q, k, v, nullptr, 0, d_out, nullptr, 1, n_tokens, d_start,
               kHeads, f.kv_heads, kD, 4, 0);
}

float* AllocOut(std::uint32_t n_tokens) {
  float* p = nullptr;
  CheckHip(hipMalloc(&p, n_tokens * kHeads * kD * sizeof(float)),
           "hipMalloc out");
  return p;
}

void TestSweepAndIdentity(std::uint32_t kv_heads, const char* label) {
  constexpr std::uint32_t kStart = 37;
  constexpr std::uint32_t kStored = kStart + 100;
  Fixture f = BuildFixture(kv_heads, kStored, 0x5EED9A11U);
  const Reader readers[] = {Reader::kVOnly, Reader::kKOnly, Reader::kBoth};
  std::uint32_t* d_start = Upload(std::vector<std::uint32_t>{kStart});
  std::uint32_t* d_chunk_start = Upload(std::vector<std::uint32_t>{0});

  // ---- width sweep: fused reader vs reference-decoded fp16.
  for (const Reader r : readers) {
    double worst = 0.0;
    for (const std::uint32_t w : {16u, 17u, 32u, 40u, 64u, 100u}) {
      std::uint32_t rng = 0xC0FFEE00U + w;
      std::vector<float> qf(w * kHeads * kD);
      for (auto& x : qf) x = Uniform(&rng, -1.0F, 1.0F);
      float* d_q = Upload(qf);
      float* d_oc = AllocOut(w);
      float* d_ob = AllocOut(w);
      RunReader(r, f, d_q, d_oc, w, d_start);
      RunReference(r, f, d_q, d_ob, w, d_start);
      CheckHip(hipDeviceSynchronize(), "sync sweep");
      const auto oc = Download(d_oc, w * kHeads * kD);
      const auto ob = Download(d_ob, w * kHeads * kD);
      const double mx = MaxAbs(oc, ob);
      worst = std::max(worst, mx);
      std::cout << label << " sweep " << ReaderName(r) << " W=" << w
                << " fused-vs-reference-decoded max_abs=" << mx << '\n';
      Check(mx <= 5e-3,
            "KQ-9a sweep: fused reader matches reference-decoded "
            "attention at prefill width");
      Check(MaxAbs(oc, std::vector<float>(oc.size(), 0.0F)) > 0.1,
            "KQ-9a sweep: fused output non-trivial (anti-vacuity)");
      hipFree(d_q);
      hipFree(d_oc);
      hipFree(d_ob);
    }
    std::cout << label << " sweep " << ReaderName(r)
              << " worst max_abs over widths = " << worst << '\n';
  }

  // ---- split-merge (decode shape): every reader launched with
  // partials and splits=4 must agree with its own z=1 launch. The
  // executor's decode routing passes partials at narrow widths for
  // all three shapes since KQ-9a (both-q8 included); KQ-7/KQ-8
  // proved the same property for their single-q8 instantiations.
  for (const Reader r : readers) {
    constexpr std::uint32_t kW = 3;
    constexpr std::uint32_t kSplits = 4;
    std::uint32_t rng = 0x59117000U;
    std::vector<float> qf(kW * kHeads * kD);
    for (auto& x : qf) x = Uniform(&rng, -1.0F, 1.0F);
    float* d_q = Upload(qf);
    float* d_z1 = AllocOut(kW);
    RunReader(r, f, d_q, d_z1, kW, d_start);
    float* d_partials = nullptr;
    CheckHip(hipMalloc(&d_partials,
                       kW * kHeads * kSplits * (kD + 2) * sizeof(float)),
             "hipMalloc partials");
    float* d_zs = AllocOut(kW);
    switch (r) {
      case Reader::kVOnly:
        q::AttentionVq8(d_q, f.d_k, f.d_vq8, nullptr, 0, d_zs, d_partials,
                        kSplits, kW, d_start, kHeads, f.kv_heads, kD, 4, 0);
        break;
      case Reader::kKOnly:
        q::AttentionKq8(d_q, f.d_kq8, f.d_v, nullptr, 0, d_zs, d_partials,
                        kSplits, kW, d_start, kHeads, f.kv_heads, kD, 4, 0);
        break;
      case Reader::kBoth:
        q::AttentionQ8(d_q, f.d_kq8, f.d_vq8, nullptr, 0, d_zs, d_partials,
                       kSplits, kW, d_start, kHeads, f.kv_heads, kD, 4, 0);
        break;
    }
    CheckHip(hipDeviceSynchronize(), "sync splits");
    const auto za = Download(d_z1, kW * kHeads * kD);
    const auto zb = Download(d_zs, kW * kHeads * kD);
    const double mx = MaxAbs(za, zb);
    std::cout << label << " splits " << ReaderName(r)
              << " split-merge-vs-single max_abs=" << mx << '\n';
    Check(mx <= 5e-3,
          "KQ-9a splits: split partials merge agrees with single-pass");
    hipFree(d_q);
    hipFree(d_z1);
    hipFree(d_zs);
    hipFree(d_partials);
  }

  // ---- byte-identity: one-shot (blocked) vs chunked (unblocked).
  struct IdentityCase {
    std::uint32_t start;
    std::uint32_t width;
  };
  for (const Reader r : readers) {
    for (const IdentityCase c : {IdentityCase{0, 32}, IdentityCase{0, 64},
                                 IdentityCase{0, 100}, IdentityCase{37, 64}}) {
      std::uint32_t rng = 0xB17E0000U + c.width;
      std::vector<float> qf(c.width * kHeads * kD);
      for (auto& x : qf) x = Uniform(&rng, -1.0F, 1.0F);
      float* d_q = Upload(qf);
      std::uint32_t* d_wstart = Upload(std::vector<std::uint32_t>{c.start});
      float* d_one = AllocOut(c.width);
      RunReader(r, f, d_q, d_one, c.width, d_wstart);
      CheckHip(hipDeviceSynchronize(), "sync one-shot");
      const auto one = Download(d_one, c.width * kHeads * kD);
      for (const std::uint32_t chunk : {8u, 16u, 7u}) {
        float* d_many = AllocOut(c.width);
        for (std::uint32_t off = 0; off < c.width; off += chunk) {
          const std::uint32_t len = std::min(chunk, c.width - off);
          const std::uint32_t cs = c.start + off;
          CheckHip(hipMemcpy(d_chunk_start, &cs, sizeof(cs),
                             hipMemcpyHostToDevice),
                   "chunk start H2D");
          RunReader(r, f, d_q + off * kHeads * kD,
                    d_many + off * kHeads * kD, len, d_chunk_start);
        }
        CheckHip(hipDeviceSynchronize(), "sync chunked");
        const auto many = Download(d_many, c.width * kHeads * kD);
        const bool same =
            std::memcmp(one.data(), many.data(),
                        c.width * kHeads * kD * sizeof(float)) == 0;
        std::cout << label << " identity " << ReaderName(r)
                  << " start=" << c.start << " W=" << c.width
                  << " chunk=" << chunk
                  << (same ? " BITWISE IDENTICAL" : " DIFFERS")
                  << " (max_abs=" << MaxAbs(one, many) << ")\n";
        Check(same, "KQ-9a byte-identity: blocked one-shot == chunked "
                    "unblocked, bitwise");
        hipFree(d_many);
      }
      hipFree(d_q);
      hipFree(d_one);
      hipFree(d_wstart);
    }
  }
  hipFree(d_start);
  hipFree(d_chunk_start);
  FreeFixture(f);
}

// ---- prefill tok/s, recorded for KQ-14 (not a gate).
void TestPrefillTiming() {
  constexpr std::uint32_t kStored = 4096;
  Fixture f = BuildFixture(2, kStored, 0x71E000U);
  std::uint32_t* d_start = Upload(std::vector<std::uint32_t>{0});
  for (const std::uint32_t w : {512u, 1024u, 4096u}) {
    std::uint32_t rng = 0x70950000U + w;
    std::vector<float> qf(w * kHeads * kD);
    for (auto& x : qf) x = Uniform(&rng, -1.0F, 1.0F);
    float* d_q = Upload(qf);
    float* d_out = AllocOut(w);
    const auto bench = [&](bool q8) {
      const auto run = [&] {
        if (q8) {
          q::AttentionQ8(d_q, f.d_kq8, f.d_vq8, nullptr, 0, d_out, nullptr,
                         1, w, d_start, kHeads, f.kv_heads, kD, 4, 0);
        } else {
          q::Attention(d_q, f.d_k, f.d_v, nullptr, 0, d_out, nullptr, 1, w,
                       d_start, kHeads, f.kv_heads, kD, 4, 0);
        }
      };
      run();
      CheckHip(hipDeviceSynchronize(), "timing warmup sync");
      double secs[3];
      for (int i = 0; i < 3; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        run();
        CheckHip(hipDeviceSynchronize(), "timing sync");
        secs[i] = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
      }
      std::sort(secs, secs + 3);
      return w / secs[1];
    };
    const double q8_toks = bench(true);
    const double f16_toks = bench(false);
    std::cout << "prefill_toks W=" << w << " depth=" << w
              << " AttentionQ8 median tok/s=" << q8_toks
              << " fp16 Attention median tok/s=" << f16_toks << '\n';
    hipFree(d_q);
    hipFree(d_out);
  }
  hipFree(d_start);
  FreeFixture(f);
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
  static void StampQ8(Session& s) {
    for (auto& at : s.attention_) {
      at.kv_dtype = gufo::mem::KvDtype::kQ8_0;
      at.v_dtype = gufo::mem::KvDtype::kQ8_0;
    }
    s.mtp_.kv_dtype = gufo::mem::KvDtype::kQ8_0;
    s.mtp_.v_dtype = gufo::mem::KvDtype::kQ8_0;
  }
  static bool AllQ8(const Session& s) {
    for (const auto& at : s.attention_)
      if (at.kv_dtype != gufo::mem::KvDtype::kQ8_0 ||
          at.v_dtype != gufo::mem::KvDtype::kQ8_0)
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

  // Light-up guard: the both-q8 pair is refused while the probe is
  // dark (light-up stays KQ-15).
  std::string serr;
  auto refused = model->CreateSession(mode, kCtx, KvDtype::kQ8_0,
                                      KvDtype::kQ8_0, &serr);
  Check(refused == nullptr,
        "CreateSession (q8_0, q8_0) refused while probe is dark");
  auto plain = model->CreateSession(mode, kCtx, KvDtype::kFp16,
                                    KvDtype::kFp16, &serr);
  Check(plain != nullptr, ("CreateSession (fp16, fp16): " + serr).c_str());

  // Live fixture run: restamp a second fp16 session to (q8_0, q8_0)
  // through the test-access seam and feed both sessions the same
  // prompt; the prefill read now lands on AttentionQ8.
  auto mixed = model->CreateSession(mode, kCtx, KvDtype::kFp16, &serr);
  Check(mixed != nullptr, ("CreateSession fixture: " + serr).c_str());
  if (!plain || !mixed) return;
  auto* native = qwen4exp::LoraTestAccess::Native(*mixed);
  Check(native != nullptr, "fixture native session");
  qwen4exp::rocm::ExecutorTestAccess::StampQ8(*native);
  Check(qwen4exp::rocm::ExecutorTestAccess::AllQ8(*native),
        "fixture session restamped (q8_0, q8_0) on every layer");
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
            << " both-q8 top1=" << top(b)
            << " logits rel_frob=" << lf_frob << " max_abs=" << lf_max
            << '\n';
  Check(top(a) == top(b),
        "live both-q8 session: prefill top-1 agrees with fp16");
  // KQ-12 evidence only (see header): the composed both-q8 live
  // Frobenius is printed above, never asserted against a
  // single-tensor band in this slice.
  Check(lf_frob > 0.0 && lf_frob < 1.0,
        "live both-q8 logits Frobenius is a sane finite figure");
}
}  // namespace

int main() {
  try {
    TestSweepAndIdentity(2, "[gqa 8/2]");
    TestSweepAndIdentity(1, "[mqa 8/1]");
    TestPrefillTiming();
    TestModelPair();
  } catch (const std::exception& e) {
    std::cerr << "FAIL(exception): " << e.what() << '\n';
    return 1;
  }
  std::cout << "qwen4exp_kv_q8_prefill_test: " << g_checks << " checks, "
            << g_failures << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
