// KQ-10 gate battery: full q8_0 integration (Stage 3) -- the
// (q8_0, q8_0) pair live together, mixed-dtype concurrent sessions,
// and session-level decode on the integrated path.
//
// What KQ-6..KQ-9a already proved (not re-judged here): the store
// (KQ-6), the V-only and K-only readers in isolation (KQ-7/KQ-8),
// and the fused both-q8 reader's width sweep / split-merge /
// blocked-launch byte-identity (KQ-9a). The gaps this slice closes:
//  A. MIXED CONCURRENT SESSIONS at the reader level: an fp16
//     session and a both-q8 session with independent caches and
//     independent token streams, executed INTERLEAVED (prefill
//     widths and single-token decode steps alternating between the
//     two sessions) must reproduce their solo-run outputs BITWISE
//     -- any cross-session state (scratch reuse, stream state,
//     cache aliasing) shows up as a bit difference. Substitution in
//     either direction is a failure: the fp16 session's outputs are
//     the stock reader's, the q8 session's are AttentionQ8's.
//  B. SESSION-SHAPE CONTINUATION: a both-q8 session that prefills
//     32 wide and then decodes single tokens at growing depth must
//     track the reference-decoded fp16 attention at every step
//     (bar 5e-3, the KQ-7/KQ-8/KQ-9a implementation-error bar).
//  C. LIVE FIXTURE (env GUFO_QWEN4_GGUF): an fp16 session and a
//     restamped (q8_0, q8_0) session co-resident on the real model:
//     interleaved Sync (prefill) and three interleaved Evaluate
//     decode steps, next-token top-1 agreement at every step --
//     the session-level both-q8 decode proof KQ-9a's live leg
//     lacked. The (q8_0, q8_0) pair stays REFUSED at CreateSession
//     while the probe is dark: no light-up in this slice (KQ-15).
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
double MaxAbs(const std::vector<float>& a, const std::vector<float>& b) {
  double mx = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - b[i]));
  return mx;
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
constexpr std::uint32_t kHeads = 8, kD = 256, kKvHeads = 2;
constexpr std::uint32_t kKvDim = kKvHeads * kD;
struct Fixture {
  __half* d_k = nullptr;
  __half* d_v = nullptr;
  __half* d_kdeq = nullptr;
  __half* d_vdeq = nullptr;
  std::uint8_t* d_kq8 = nullptr;
  std::uint8_t* d_vq8 = nullptr;
};
Fixture BuildFixture(std::uint32_t stored, std::uint32_t seed) {
  Fixture f;
  const std::size_t q8_row = (kKvDim / 32) * 34;
  std::uint32_t rng = seed;
  std::vector<float> kf(stored * kKvDim), vf(stored * kKvDim);
  for (auto& x : kf) x = Uniform(&rng, -1.2F, 1.2F);
  for (auto& x : vf) x = Uniform(&rng, -1.2F, 1.2F);
  if (stored > 21) {
    std::fill(kf.begin() + 13 * kKvDim, kf.begin() + 14 * kKvDim, 0.0F);
    std::fill(vf.begin() + 13 * kKvDim, vf.begin() + 14 * kKvDim, 0.0F);
    for (std::uint32_t i = 0; i < 32; ++i) {
      kf[20 * kKvDim + 3 * 32 + i] = (i % 2 ? -40.0F : 40.0F);
      vf[21 * kKvDim + 5 * 32 + i] = (i % 2 ? -30.0F : 30.0F);
    }
  }
  std::vector<std::uint32_t> zero{0};
  std::uint32_t* d_zero = Upload(zero);
  auto store = [&](const std::vector<float>& host) {
    float* d_src = Upload(host);
    __half* d_dst = nullptr;
    CheckHip(hipMalloc(&d_dst, host.size() * sizeof(__half)), "malloc half");
    q::StoreKv(d_src, d_dst, stored, kKvDim, d_zero, 0);
    hipFree(d_src);
    return d_dst;
  };
  f.d_k = store(kf);
  f.d_v = store(vf);
  std::vector<std::uint8_t> kq8(stored * q8_row), vq8(stored * q8_row);
  std::vector<float> kdeq(stored * kKvDim), vdeq(stored * kKvDim);
  for (std::uint32_t t = 0; t < stored; ++t) {
    Check(m::QuantizeQ8Row(std::span<const float>(kf.data() + t * kKvDim, kKvDim),
                           kq8.data() + t * q8_row) == m::Q8Status::kOk,
          "oracle quantize K row");
    Check(m::DequantizeQ8Row(kq8.data() + t * q8_row,
                             std::span<float>(kdeq.data() + t * kKvDim, kKvDim)) ==
              m::Q8Status::kOk,
          "oracle dequantize K row");
    Check(m::QuantizeQ8Row(std::span<const float>(vf.data() + t * kKvDim, kKvDim),
                           vq8.data() + t * q8_row) == m::Q8Status::kOk,
          "oracle quantize V row");
    Check(m::DequantizeQ8Row(vq8.data() + t * q8_row,
                             std::span<float>(vdeq.data() + t * kKvDim, kKvDim)) ==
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
  hipFree(f.d_k); hipFree(f.d_v); hipFree(f.d_kdeq); hipFree(f.d_vdeq);
  hipFree(f.d_kq8); hipFree(f.d_vq8);
}
float* AllocOut(std::uint32_t n_tokens) {
  float* p = nullptr;
  CheckHip(hipMalloc(&p, n_tokens * kHeads * kD * sizeof(float)), "hipMalloc out");
  return p;
}
// shape: 0 = fp16 session reader, 1 = both-q8 session reader,
// 2 = reference-decoded fp16 (comparator for the both-q8 session).
void RunShape(int shape, const Fixture& f, const float* d_q, float* d_out,
              std::uint32_t n_tokens, const std::uint32_t* d_start) {
  switch (shape) {
    case 0:
      q::Attention(d_q, f.d_k, f.d_v, nullptr, 0, d_out, nullptr, 1,
                   n_tokens, d_start, kHeads, kKvHeads, kD, 4, 0);
      break;
    case 1:
      q::AttentionQ8(d_q, f.d_kq8, f.d_vq8, nullptr, 0, d_out, nullptr, 1,
                     n_tokens, d_start, kHeads, kKvHeads, kD, 4, 0);
      break;
    default:
      q::Attention(d_q, f.d_kdeq, f.d_vdeq, nullptr, 0, d_out, nullptr, 1,
                   n_tokens, d_start, kHeads, kKvHeads, kD, 4, 0);
      break;
  }
}
struct Step {
  std::uint32_t width;
  std::uint32_t start;
  std::vector<float> q;
};
std::vector<Step> MakeSteps(std::uint32_t seed) {
  std::vector<Step> steps;
  std::uint32_t rng = seed;
  auto add = [&](std::uint32_t w, std::uint32_t start) {
    Step s; s.width = w; s.start = start;
    s.q.resize(w * kHeads * kD);
    for (auto& x : s.q) x = Uniform(&rng, -1.0F, 1.0F);
    steps.push_back(std::move(s));
  };
  add(24, 37);            // prefill width
  add(17, 61);            // second prefill chunk (blocked road edge)
  for (std::uint32_t i = 0; i < 6; ++i) add(1, 78 + i);  // decode steps
  add(32, 84);            // wide prefill after decode steps
  return steps;
}
std::vector<std::vector<float>> RunSolo(int shape, const Fixture& f,
                                        const std::vector<Step>& steps) {
  std::vector<std::vector<float>> outs;
  for (const auto& s : steps) {
    float* d_q = Upload(s.q);
    std::uint32_t* d_start = Upload(std::vector<std::uint32_t>{s.start});
    float* d_out = AllocOut(s.width);
    RunShape(shape, f, d_q, d_out, s.width, d_start);
    CheckHip(hipDeviceSynchronize(), "sync solo");
    outs.push_back(Download(d_out, s.width * kHeads * kD));
    hipFree(d_q); hipFree(d_start); hipFree(d_out);
  }
  return outs;
}
void TestMixedConcurrent() {
  constexpr std::uint32_t kStored = 160;
  Fixture fa = BuildFixture(kStored, 0xA5510001U);
  Fixture fb = BuildFixture(kStored, 0xB5510002U);
  const auto steps_a = MakeSteps(0xA57E0001U);
  const auto steps_b = MakeSteps(0xB57E0002U);
  const auto solo_a = RunSolo(0, fa, steps_a);
  const auto solo_b = RunSolo(1, fb, steps_b);
  // Interleaved execution: A-step, B-step, A-step, ... on the same
  // stream, exactly as two co-resident sessions interleave in the
  // scheduler. Every output must equal its solo run BITWISE.
  for (std::size_t i = 0; i < steps_a.size(); ++i) {
    for (int which = 0; which < 2; ++which) {
      const Fixture& f = which == 0 ? fa : fb;
      const Step& s = which == 0 ? steps_a[i] : steps_b[i];
      const int shape = which == 0 ? 0 : 1;
      float* d_q = Upload(s.q);
      std::uint32_t* d_start = Upload(std::vector<std::uint32_t>{s.start});
      float* d_out = AllocOut(s.width);
      RunShape(shape, f, d_q, d_out, s.width, d_start);
      CheckHip(hipDeviceSynchronize(), "sync interleaved");
      const auto got = Download(d_out, s.width * kHeads * kD);
      const auto& want = which == 0 ? solo_a[i] : solo_b[i];
      const bool same = std::memcmp(got.data(), want.data(),
                                    want.size() * sizeof(float)) == 0;
      std::cout << "mixed step " << i << (which == 0 ? " fp16" : " both-q8")
                << " W=" << s.width << " start=" << s.start
                << (same ? " BITWISE == solo" : " DIFFERS FROM SOLO") << '\n';
      Check(same, "KQ-10 mixed concurrent: interleaved == solo bitwise");
      Check(MaxAbs(got, std::vector<float>(got.size(), 0.0F)) > 0.1,
            "KQ-10 mixed concurrent: output non-trivial (anti-vacuity)");
      hipFree(d_q); hipFree(d_start); hipFree(d_out);
    }
  }
  FreeFixture(fa);
  FreeFixture(fb);
}
void TestContinuation() {
  constexpr std::uint32_t kStored = 160;
  Fixture f = BuildFixture(kStored, 0xC0510003U);
  std::vector<Step> steps;
  std::uint32_t rng = 0xC57E0003U;
  auto add = [&](std::uint32_t w, std::uint32_t start) {
    Step s; s.width = w; s.start = start;
    s.q.resize(w * kHeads * kD);
    for (auto& x : s.q) x = Uniform(&rng, -1.0F, 1.0F);
    steps.push_back(std::move(s));
  };
  add(32, 0);
  for (std::uint32_t i = 0; i < 8; ++i) add(1, 32 + i);
  for (std::size_t i = 0; i < steps.size(); ++i) {
    float* d_q = Upload(steps[i].q);
    std::uint32_t* d_start = Upload(std::vector<std::uint32_t>{steps[i].start});
    float* d_q8 = AllocOut(steps[i].width);
    float* d_ref = AllocOut(steps[i].width);
    RunShape(1, f, d_q, d_q8, steps[i].width, d_start);
    RunShape(2, f, d_q, d_ref, steps[i].width, d_start);
    CheckHip(hipDeviceSynchronize(), "sync continuation");
    const auto a = Download(d_q8, steps[i].width * kHeads * kD);
    const auto b = Download(d_ref, steps[i].width * kHeads * kD);
    const double mx = MaxAbs(a, b);
    std::cout << "continuation step " << i << " W=" << steps[i].width
              << " start=" << steps[i].start << " both-q8-vs-ref max_abs="
              << mx << '\n';
    Check(mx <= 5e-3,
          "KQ-10 continuation: both-q8 tracks reference-decoded at every step");
    hipFree(d_q); hipFree(d_start); hipFree(d_q8); hipFree(d_ref);
  }
  FreeFixture(f);
}
}  // namespace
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
void TestModelLive() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: live leg skipped\n";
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
  std::string serr;
  auto refused = model->CreateSession(mode, kCtx, KvDtype::kQ8_0,
                                      KvDtype::kQ8_0, &serr);
  Check(refused == nullptr,
        "CreateSession (q8_0, q8_0) refused while probe is dark (no light-up)");
  Check(model->ProbeKvDtypeSupport().q8_0 == false,
        "probe still reports q8_0 unsupported (no light-up)");
  auto plain = model->CreateSession(mode, kCtx, KvDtype::kFp16,
                                    KvDtype::kFp16, &serr);
  Check(plain != nullptr, ("CreateSession (fp16, fp16): " + serr).c_str());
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
  Check(mixed->Sync(prompt, &ferr), ("both-q8 Sync: " + ferr).c_str());
  const auto top = [](const std::span<const float> v) {
    return static_cast<std::int32_t>(
        std::max_element(v.begin(), v.end()) - v.begin());
  };
  {
    const auto lf = plain->Logits();
    const auto lm = mixed->Logits();
    Check(lf.size() == lm.size() && !lf.empty(), "logits present");
    std::vector<float> a(lf.begin(), lf.end()), b(lm.begin(), lm.end());
    std::cout << "live prefill: fp16 top1=" << top(a) << " both-q8 top1="
              << top(b) << " rel_frob=" << RelFrob(b, a) << '\n';
    Check(top(a) == top(b), "live co-resident: prefill top-1 agrees");
  }
  for (int step = 0; step < 3; ++step) {
    const std::int32_t next = top(plain->Logits());
    Check(plain->Evaluate(next, &ferr),
          ("fp16 decode Evaluate: " + ferr).c_str());
    Check(mixed->Evaluate(next, &ferr),
          ("both-q8 decode Evaluate: " + ferr).c_str());
    const auto lf = plain->Logits();
    const auto lm = mixed->Logits();
    std::vector<float> a(lf.begin(), lf.end()), b(lm.begin(), lm.end());
    std::cout << "live decode step " << step << ": fp16 top1=" << top(a)
              << " both-q8 top1=" << top(b)
              << " rel_frob=" << RelFrob(b, a) << '\n';
    Check(top(a) == top(b),
          "live co-resident: decode-step top-1 agrees with fp16");
  }
}
}  // namespace
int main() {
  try {
    TestMixedConcurrent();
    TestContinuation();
    TestModelLive();
  } catch (const std::exception& e) {
    std::cerr << "FAIL(exception): " << e.what() << '\n';
    return 1;
  }
  std::cout << "qwen4exp_kv_q8_integration_test: " << g_checks << " checks, "
            << g_failures << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
