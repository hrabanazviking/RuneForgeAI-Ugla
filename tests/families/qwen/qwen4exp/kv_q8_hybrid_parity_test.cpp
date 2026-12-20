// KQ-12-HYB (HYB-C1) gate battery: teacher-forced faithfulness
// qualification of a HYBRID q8_0 KV configuration on qwen4exp's
// integrated path: q8_0 on attention layer 3 ONLY (K and V), fp16 on
// attention layers 7,11,15,19,23,27,31,35,39, MTP fp16.
//
// This file is a near-verbatim copy of the KQ-12 parity harness
// (kv_q8_parity_test.cpp, banked at 45b49176, sha256 73e72c57...).
// Corpus, Grade(), thresholds (99.0 / 0 reversals / dPPL<=0.01 /
// Frobenius 0.015 / nonfinite 0 / >=400 steps), A/A control, greedy
// tripwire, and the env hard-fail are BYTE-IDENTICAL to the KQ-12
// registration + Amendment 1, incorporated by reference. Thresholds
// were NOT moved. The ONLY differences are the arm-B configuration
// points enumerated in W-HARNESS-analysis.md section 8:
// StampHybrid/ExactlyHybrid (kHybridLayer=3, global layer index),
// per-layer Frobenius branch, exact-delta identity Check
// (bref-bhyb == prompt_tokens*960), post-restore ExactlyHybrid Check
// in the spot leg, 'hyb' print labels, and the final line's name.
//
// Cutoff reasoning: DIAG integrated K/V at L3 was 0.53/0.63% (within
// the 1.5% bar); L7 was already 1.90/2.04% -- the deepest in-bar
// prefix is layer 3 only.
//
// LIGHT-UP GUARD (unchanged): CreateSession (q8_0, q8_0) must still
// be refused and ProbeKvDtypeSupport().q8_0 still false -- asserted
// here. The hybrid arm is an fp16 fixture session restamped through
// the test-access seam. Nothing flips a probe or lifts a refusal.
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
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/mem/kv_q8_oracle.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace m = gufo::mem;

namespace {
int g_failures = 0;
long g_checks = 0;
void Check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}
void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    ++g_failures;
    std::cerr << "FAIL(hip): " << what << ": " << hipGetErrorString(e)
              << '\n';
  }
}

std::int32_t ArgMax(const std::vector<float>& v) {
  return static_cast<std::int32_t>(
      std::max_element(v.begin(), v.end()) - v.begin());
}

struct StepGrade {
  bool agree = false;
  bool top5_same = false;    // top-5 token SETS identical (Amendment A-9)
  int rank = 0;              // rank of fp16 top token under q8 (1 = top)
  double gap_milli = 0.0;    // 1000 * (q8_top_logit - q8_logit[ref_top])
  double kl = 0.0;           // KL(fp16 || q8) at this step
  double nll_ref = 0.0;      // NLL of the forced token under fp16
  double nll_q8 = 0.0;       // NLL of the forced token under q8
  bool nonfinite = false;
};

bool Top5Same(const std::vector<float>& a, const std::vector<float>& b) {
  auto top5 = [](const std::vector<float>& v) {
    std::vector<std::int32_t> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](std::int32_t x, std::int32_t y) {
                        return v[static_cast<std::size_t>(x)] >
                               v[static_cast<std::size_t>(y)];
                      });
    idx.resize(5);
    std::sort(idx.begin(), idx.end());
    return idx;
  };
  return top5(a) == top5(b);
}

StepGrade Grade(const std::vector<float>& a, const std::vector<float>& b,
                std::int32_t forced) {
  StepGrade g;
  const std::size_t n = a.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) g.nonfinite = true;
  }
  const std::int32_t ref_top = ArgMax(a);
  const std::int32_t q8_top = ArgMax(b);
  g.agree = (ref_top == q8_top);
  g.top5_same = Top5Same(a, b);
  int rank = 1;
  const float ref_in_b = b[static_cast<std::size_t>(ref_top)];
  for (std::size_t i = 0; i < n; ++i)
    if (b[i] > ref_in_b) ++rank;
  g.rank = rank;
  g.gap_milli = 1000.0 * (static_cast<double>(b[static_cast<std::size_t>(q8_top)]) -
                          static_cast<double>(ref_in_b));
  // Softmax statistics in fp64.
  auto logsumexp = [](const std::vector<float>& v) {
    double mx = -1e300;
    for (float x : v) mx = std::max(mx, static_cast<double>(x));
    double s = 0.0;
    for (float x : v) s += std::exp(static_cast<double>(x) - mx);
    return mx + std::log(s);
  };
  const double lse_a = logsumexp(a), lse_b = logsumexp(b);
  double kl = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double pa = std::exp(static_cast<double>(a[i]) - lse_a);
    if (pa > 0.0) {
      const double logpa = static_cast<double>(a[i]) - lse_a;
      const double logpb = static_cast<double>(b[i]) - lse_b;
      kl += pa * (logpa - logpb);
    }
  }
  g.kl = kl;
  g.nll_ref = lse_a - static_cast<double>(a[static_cast<std::size_t>(forced)]);
  g.nll_q8 = lse_b - static_cast<double>(b[static_cast<std::size_t>(forced)]);
  return g;
}

struct Divergence {
  std::string item;
  int step = 0;
  std::int32_t ref_top = 0;
  std::int32_t q8_top = 0;
  int rank = 0;
  double gap_milli = 0.0;
  bool near_tie = false;
};

struct CorpusItem {
  const char* name;
  const char* prompt;
  const char* continuation;
};

// The registered corpus -- verbatim from
// KQ-12-THRESHOLD-REGISTRATION.md. Do not edit without a new
// registration predating a re-run.
const CorpusItem kCorpus[] = {
    {"prose-narrative",
     "The old lighthouse keeper climbed the stairs at dusk, carrying a "
     "lantern and a letter he had never sent.",
     " The wind pressed against the glass, and somewhere below, the "
     "sea kept its slow count of the years, one wave at a time, "
     "patient as grief."},
    {"factual-qa",
     "The capital of France is Paris. The capital of Japan is Tokyo. "
     "The capital of Brazil is",
     " Brasilia. The capital of Australia is Canberra, and the "
     "capital of Canada is Ottawa."},
    {"code-python",
     "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
     " fibonacci(n - 1) + fibonacci(n - 2)\n\nfor i in range(10):\n"
     "    print(fibonacci(i))"},
    {"arithmetic",
     "17 + 25 = 42. 38 + 14 = 52. 91 - 37 = 54. 12 * 6 = 72. 144 / "
     "12 =",
     " 12. 250 + 375 = 625. 1000 - 1 = 999."},
    {"list-structured", "Shopping list:\n- milk\n- eggs\n- bread\n-",
     " cheese\n- apples\n- coffee\n- butter\n- rice"},
    {"dialogue",
     "Alice: Did you lock the door?\nBob: I thought you did.\nAlice: "
     "Then who has the key?\nBob:",
     " Nobody. We left it under the mat again, same as last winter."},
    {"technical-prose",
     "In a transformer, attention scores are computed by taking the "
     "dot product of queries and keys, scaling by the square root of "
     "the head dimension, and applying",
     " a softmax over the sequence dimension. The result weights the "
     "value vectors, whose weighted sum forms the output of the "
     "attention head."},
    {"repetition-sink", "ha ha ha ha ha ha ha ha ha ha",
     " ha ha ha ha ha ha ha ha ha ha ha ha"},
    // Items 9-14 added by Amendment 1 (2026-12-20 ~08:14 EST, still
    // before any run): held-out public-domain members (gettysburg,
    // dickens-opening) and longer, less predictable continuations so
    // the graded-step count supports the registered claim.
    {"gettysburg",
     "Four score and seven years ago our fathers brought forth on "
     "this continent, a new nation, conceived in Liberty, and "
     "dedicated to the proposition that all men are created equal.",
     " Now we are engaged in a great civil war, testing whether that "
     "nation, or any nation so conceived and so dedicated, can long "
     "endure. We are met on a great battle-field of that war. We have "
     "come to dedicate a portion of that field, as a final resting "
     "place for those who here gave their lives that that nation "
     "might live."},
    {"dickens-opening",
     "It was the best of times, it was the worst of times, it was "
     "the age of wisdom, it was the age of foolishness, it was the "
     "epoch of belief, it was the epoch of incredulity,",
     " it was the season of Light, it was the season of Darkness, it "
     "was the spring of hope, it was the winter of despair, we had "
     "everything before us, we had nothing before us, we were all "
     "going direct to Heaven, we were all going direct the other "
     "way."},
    {"memory-hierarchy",
     "A modern processor does not read main memory directly for "
     "every load. Instead, data moves through a hierarchy of caches, "
     "each smaller and faster than the level below it, so that the "
     "values a program touches most often are the cheapest to reach "
     "again.",
     " The first level sits on the core itself and answers in a "
     "handful of cycles. The second and third levels are shared or "
     "sliced across cores, and a miss there falls through to DRAM, "
     "which is hundreds of cycles away. Every layer of the hierarchy "
     "exists because the layer below it is too slow, and every layer "
     "is a bet about which data the future will ask for."},
    {"harbour-narrative",
     "The ferry came in late, sliding through the harbour mist with "
     "its lights smeared across the black water, and Mara stood on "
     "the pier with her father's coat over her shoulders, watching "
     "the gulls settle on the posts.",
     " She had not planned to be there. The letter had arrived that "
     "morning, three lines in a hand she almost recognized, asking "
     "her to meet the evening boat and bring the brass key from the "
     "drawer by the stove. She had brought it. It sat in her pocket "
     "now, heavier than any key had a right to be, and the ferry's "
     "horn sounded once, low and tired, as the ropes went over the "
     "side."},
    {"code-merge-sort",
     "def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n"
     "    mid = len(xs) // 2\n    left = merge_sort(xs[:mid])\n"
     "    right = merge_sort(xs[mid:])\n    return",
     " merge(left, right)\n\ndef merge(a, b):\n    out = []\n    i = "
     "j = 0\n    while i < len(a) and j < len(b):\n        if a[i] "
     "<= b[j]:\n            out.append(a[i])\n            i += 1\n"
     "        else:\n            out.append(b[j])\n            j "
     "+= 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    "
     "return out"},
    {"workshop-dialogue",
     "Tomas: The axle is cracked clean through. We cannot patch "
     "it.\nRuth: Then we forge a new one. How long?\nTomas: Two "
     "days, if the coal holds out.\nRuth:",
     " The coal will hold. I traded the spare harness for three "
     "more sacks this morning.\nTomas: You traded the harness? What "
     "if the cart throws a wheel on the north road?\nRuth: Then we "
     "will walk, Tomas. We have walked before, and the load is "
     "lighter than it was in your grandfather's time."},
};

}  // namespace

namespace gufo::models::qwen4exp {
struct LoraTestAccess {
  static rocm::Session* Native(Session& s) { return s.session_.get(); }
};
}  // namespace gufo::models::qwen4exp

namespace gufo::models::qwen4exp::rocm {
struct ExecutorTestAccess {
  // HYB-C1: q8_0 on attention layer 3 ONLY (global layer index),
  // fp16 explicitly on every other slot; MTP explicitly fp16.
  static constexpr std::size_t kHybridLayer = 3;
  static void StampHybrid(Session& s) {
    for (std::size_t il = 0; il < s.attention_.size(); ++il) {
      auto& at = s.attention_[il];
      if (il == kHybridLayer) {
        at.kv_dtype = gufo::mem::KvDtype::kQ8_0;
        at.v_dtype = gufo::mem::KvDtype::kQ8_0;
      } else {
        at.kv_dtype = gufo::mem::KvDtype::kFp16;
        at.v_dtype = gufo::mem::KvDtype::kFp16;
      }
    }
    s.mtp_.kv_dtype = gufo::mem::KvDtype::kFp16;
    s.mtp_.v_dtype = gufo::mem::KvDtype::kFp16;
  }
  static bool HybridLayerIsAttention(const Session& s) {
    const auto& cfg = s.owner_->config();
    return !cfg.IsLinearLayer(
        static_cast<std::uint32_t>(kHybridLayer));
  }
  static gufo::mem::KvDtype LayerKDtype(const Session& s,
                                        std::size_t il) {
    return s.attention_[il].kv_dtype;
  }
  static gufo::mem::KvDtype LayerVDtype(const Session& s,
                                        std::size_t il) {
    return s.attention_[il].v_dtype;
  }
  static std::size_t AttentionCount(const Session& s) {
    return s.attention_.size();
  }
  static const __half* KCache(const Session& s, std::size_t il) {
    return s.attention_[il].k_cache;
  }
  static const __half* VCache(const Session& s, std::size_t il) {
    return s.attention_[il].v_cache;
  }
  static std::uint32_t KvDim(const Session& s) {
    const auto& cfg = s.owner_->config();
    return cfg.num_kv_heads * cfg.head_dim;
  }
  static bool ExactlyHybrid(const Session& s) {
    for (std::size_t il = 0; il < s.attention_.size(); ++il) {
      const auto& at = s.attention_[il];
      if (il == kHybridLayer) {
        if (at.kv_dtype != gufo::mem::KvDtype::kQ8_0 ||
            at.v_dtype != gufo::mem::KvDtype::kQ8_0)
          return false;
      } else if (at.kv_dtype != gufo::mem::KvDtype::kFp16 ||
                 at.v_dtype != gufo::mem::KvDtype::kFp16) {
        return false;
      }
    }
    return s.mtp_.kv_dtype == gufo::mem::KvDtype::kFp16 &&
           s.mtp_.v_dtype == gufo::mem::KvDtype::kFp16;
  }
};
}  // namespace gufo::models::qwen4exp::rocm

namespace {
using namespace gufo::models;
using gufo::mem::KvDtype;
using SessionPtr = std::unique_ptr<qwen4exp::Session>;
using qwen4exp::LoraTestAccess;
using qwen4exp::rocm::ExecutorTestAccess;

std::vector<float> LogitsOf(qwen4exp::Session& s) {
  const auto l = s.Logits();
  return {l.begin(), l.end()};
}

// Per-layer Frobenius accumulators over all registered prefills.
struct FrobAcc {
  std::vector<double> k_num, k_den, v_num, v_den;
  std::vector<double> k_worst, v_worst;  // worst single-item rel frob
};

void FrobeniusLeg(qwen4exp::Session& ref, qwen4exp::Session& q8,
                  std::uint32_t positions, const char* item, FrobAcc& acc) {
  auto* rn = LoraTestAccess::Native(ref);
  auto* qn = LoraTestAccess::Native(q8);
  Check(rn != nullptr && qn != nullptr, "frobenius: native sessions");
  if (!rn || !qn) return;
  const std::uint32_t kv_dim = ExecutorTestAccess::KvDim(*rn);
  Check(kv_dim == ExecutorTestAccess::KvDim(*qn),
        "frobenius: kv_dim agrees across arms");
  Check(kv_dim % 32 == 0 && kv_dim > 0, "frobenius: kv_dim block geometry");
  const std::size_t layers = ExecutorTestAccess::AttentionCount(*rn);
  if (acc.k_num.empty()) {
    acc.k_num.assign(layers, 0.0);
    acc.k_den.assign(layers, 0.0);
    acc.v_num.assign(layers, 0.0);
    acc.v_den.assign(layers, 0.0);
    acc.k_worst.assign(layers, 0.0);
    acc.v_worst.assign(layers, 0.0);
  }
  const std::size_t q8_row = (kv_dim / 32) * 34;
  std::vector<__half> hrow(kv_dim);
  std::vector<__half> hrow_b(kv_dim);
  std::vector<std::uint8_t> brow(q8_row);
  std::vector<float> deq(kv_dim);
  for (std::size_t il = 0; il < layers; ++il) {
    const __half* rk = ExecutorTestAccess::KCache(*rn, il);
    const __half* rv = ExecutorTestAccess::VCache(*rn, il);
    const __half* qk = ExecutorTestAccess::KCache(*qn, il);
    const __half* qv = ExecutorTestAccess::VCache(*qn, il);
    if (!rk || !qk) continue;  // non-attention layer slot: no KV cache
    // HYB: branch per layer on arm B's own stamp for that layer; K and
    // V branch independently. q8_0 layers use the 544B + KQ-3 oracle
    // path (unchanged); fp16 layers download __half rows and compare
    // directly. Aggregation/prints/gate-4 Checks are UNCHANGED.
    const bool k_q8 = ExecutorTestAccess::LayerKDtype(*qn, il) ==
                      gufo::mem::KvDtype::kQ8_0;
    const bool v_q8 = ExecutorTestAccess::LayerVDtype(*qn, il) ==
                      gufo::mem::KvDtype::kQ8_0;
    double kn = 0, kd = 0, vn = 0, vd = 0;
    for (std::uint32_t p = 0; p < positions; ++p) {
      CheckHip(hipMemcpy(hrow.data(), rk + static_cast<std::size_t>(p) * kv_dim,
                         kv_dim * sizeof(__half), hipMemcpyDeviceToHost),
               "frobenius: fp16 K row download");
      if (k_q8) {
        CheckHip(hipMemcpy(brow.data(),
                           reinterpret_cast<const std::uint8_t*>(qk) +
                               static_cast<std::size_t>(p) * q8_row,
                           q8_row, hipMemcpyDeviceToHost),
                 "frobenius: q8 K row download");
        Check(m::DequantizeQ8Row(brow.data(), std::span<float>(deq)) ==
                  m::Q8Status::kOk,
              "frobenius: K row dequantizes via the KQ-3 oracle");
        for (std::uint32_t i = 0; i < kv_dim; ++i) {
          const double r = __half2float(hrow[i]);
          const double d = static_cast<double>(deq[i]) - r;
          kn += d * d;
          kd += r * r;
        }
      } else {
        CheckHip(hipMemcpy(hrow_b.data(),
                           qk + static_cast<std::size_t>(p) * kv_dim,
                           kv_dim * sizeof(__half), hipMemcpyDeviceToHost),
                 "frobenius: hyb fp16 K row download");
        for (std::uint32_t i = 0; i < kv_dim; ++i) {
          const double r = __half2float(hrow[i]);
          const double d = static_cast<double>(__half2float(hrow_b[i])) - r;
          kn += d * d;
          kd += r * r;
        }
      }
      if (rv && qv) {
        CheckHip(hipMemcpy(hrow.data(),
                           rv + static_cast<std::size_t>(p) * kv_dim,
                           kv_dim * sizeof(__half), hipMemcpyDeviceToHost),
                 "frobenius: fp16 V row download");
        if (v_q8) {
          CheckHip(hipMemcpy(brow.data(),
                             reinterpret_cast<const std::uint8_t*>(qv) +
                                 static_cast<std::size_t>(p) * q8_row,
                             q8_row, hipMemcpyDeviceToHost),
                   "frobenius: q8 V row download");
          Check(m::DequantizeQ8Row(brow.data(), std::span<float>(deq)) ==
                    m::Q8Status::kOk,
                "frobenius: V row dequantizes via the KQ-3 oracle");
          for (std::uint32_t i = 0; i < kv_dim; ++i) {
            const double r = __half2float(hrow[i]);
            const double d = static_cast<double>(deq[i]) - r;
            vn += d * d;
            vd += r * r;
          }
        } else {
          CheckHip(hipMemcpy(hrow_b.data(),
                             qv + static_cast<std::size_t>(p) * kv_dim,
                             kv_dim * sizeof(__half), hipMemcpyDeviceToHost),
                   "frobenius: hyb fp16 V row download");
          for (std::uint32_t i = 0; i < kv_dim; ++i) {
            const double r = __half2float(hrow[i]);
            const double d = static_cast<double>(__half2float(hrow_b[i])) - r;
            vn += d * d;
            vd += r * r;
          }
        }
      }
    }
    acc.k_num[il] += kn;
    acc.k_den[il] += kd;
    acc.v_num[il] += vn;
    acc.v_den[il] += vd;
    const double kr = kd > 0 ? std::sqrt(kn / kd) : 0.0;
    const double vr = vd > 0 ? std::sqrt(vn / vd) : 0.0;
    acc.k_worst[il] = std::max(acc.k_worst[il], kr);
    acc.v_worst[il] = std::max(acc.v_worst[il], vr);
    std::cout << "  frobenius item=" << item << " layer=" << il
              << " K=" << kr << " V=" << vr << '\n';
  }
}

}  // namespace

int main() {
  const auto t0 = std::chrono::steady_clock::now();
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cerr << "FAIL: GUFO_QWEN4_GGUF unset -- KQ-12 live leg cannot "
                 "run; a vacuous pass is not proof (KQ-11 lesson)\n";
    return 1;
  }
  try {
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = 32768;
    std::string err;
    auto model = qwen4exp::Model::Load(path, options, &err);
    Check(model != nullptr, "Model::Load: " + err);
    if (!model) return 1;
    const auto mode = gufo::core::SessionMode::kAutoregressive;
    constexpr std::uint32_t kCtx = 4096;
    std::string serr;
    // Light-up guard, asserted before any grading.
    auto refused = model->CreateSession(mode, kCtx, KvDtype::kQ8_0,
                                        KvDtype::kQ8_0, &serr);
    Check(refused == nullptr,
          "CreateSession (q8_0, q8_0) refused while probe is dark "
          "(no light-up)");
    Check(model->ProbeKvDtypeSupport().q8_0 == false,
          "probe still reports q8_0 unsupported (no light-up)");

    auto make_arm = [&](bool q8) -> SessionPtr {
      auto s = model->CreateSession(mode, kCtx, KvDtype::kFp16,
                                    KvDtype::kFp16, &serr);
      Check(s != nullptr, "CreateSession fp16 fixture: " + serr);
      if (s && q8) {
        auto* native = LoraTestAccess::Native(*s);
        Check(native != nullptr, "fixture native session");
        Check(ExecutorTestAccess::HybridLayerIsAttention(*native),
              "HYB-C1 target layer 3 is an attention layer "
              "(!IsLinearLayer)");
        ExecutorTestAccess::StampHybrid(*native);
        // Amendment A-6(i), hybrid form: layer 3 is (q8_0, q8_0),
        // every other layer and MTP explicitly fp16 -- an
        // fp16-vs-fp16 or all-q8 accident fails here, loudly.
        Check(ExecutorTestAccess::ExactlyHybrid(*native),
              "arm B effective stamp is ExactlyHybrid: q8_0 at "
              "layer 3 only, fp16 elsewhere, MTP fp16");
      }
      return s;
    };

    // A/A control leg (Amendment A-7): item 1 graded with BOTH arms
    // fp16 through the identical grading path. Determinism is the
    // F16-187 template's premise; the control prices harness noise.
    {
      auto a1 = make_arm(false);
      auto a2 = make_arm(false);
      if (!a1 || !a2) return 1;
      const auto prompt = model->Tokenize(kCorpus[0].prompt);
      const auto cont = model->Tokenize(kCorpus[0].continuation);
      std::string ferr;
      Check(a1->Sync(prompt, &ferr), "control: arm A Sync");
      Check(a2->Sync(prompt, &ferr), "control: arm A2 Sync");
      long ctrl_agree = 0;
      double ctrl_maxdiff = 0.0;
      for (std::size_t s = 0; s < cont.size(); ++s) {
        const auto la = LogitsOf(*a1);
        const auto lb = LogitsOf(*a2);
        if (ArgMax(la) == ArgMax(lb)) ++ctrl_agree;
        for (std::size_t i = 0; i < la.size(); ++i)
          ctrl_maxdiff =
              std::max(ctrl_maxdiff, std::fabs(static_cast<double>(la[i]) -
                                               static_cast<double>(lb[i])));
        if (s + 1 < cont.size()) {
          Check(a1->Evaluate(cont[s], &ferr), "control: A Evaluate");
          Check(a2->Evaluate(cont[s], &ferr), "control: A2 Evaluate");
        }
      }
      std::cout << "CONTROL fp16-vs-fp16: steps=" << cont.size()
                << " agree=" << ctrl_agree
                << " max_abs_logit_diff=" << ctrl_maxdiff << '\n';
      Check(ctrl_agree == static_cast<long>(cont.size()),
            "control: fp16-vs-fp16 top-1 agreement is 100% "
            "(determinism premise)");
    }

    // Arm-identity leg (Amendment A-6(ii)): same prompt, materialized
    // snapshot payload of the q8 arm must be SMALLER than the fp16
    // arm's (q8_0 rows price below fp16 rows).
    {
      auto ref = make_arm(false);
      auto q8 = make_arm(true);
      if (!ref || !q8) return 1;
      const auto prompt = model->Tokenize(kCorpus[0].prompt);
      std::string ferr;
      Check(ref->Sync(prompt, &ferr), "identity: fp16 Sync");
      Check(q8->Sync(prompt, &ferr), "identity: hyb Sync");
      Check(ExecutorTestAccess::ExactlyHybrid(
                *LoraTestAccess::Native(*q8)),
            "identity: arm B stamp census is ExactlyHybrid");
      std::string snap_err;
      auto sref = ref->SaveSnapshot(
          &snap_err, qwen4exp::Session::SnapshotMode::kMaterialized);
      auto sq8 = q8->SaveSnapshot(
          &snap_err, qwen4exp::Session::SnapshotMode::kMaterialized);
      Check(sref != nullptr && sq8 != nullptr,
            "identity: snapshots materialize: " + snap_err);
      if (sref && sq8) {
        const auto bref = sref->bytes().size();
        const auto bhyb = sq8->bytes().size();
        const std::uint64_t expected_delta =
            static_cast<std::uint64_t>(prompt.size()) * 960;
        std::cout << "IDENTITY snapshot_bytes fp16=" << bref
                  << " hyb=" << bhyb
                  << " expected_hyb=" << (bref - expected_delta)
                  << " prompt_tokens=" << prompt.size() << '\n';
        Check(bhyb < bref,
              "identity: hyb snapshot payload smaller than fp16 "
              "(arm B really stores q8_0 rows at layer 3)");
        Check(bref - bhyb == expected_delta,
              "identity: exact delta bref-bhyb == prompt_tokens*960 "
              "(one q8_0 layer K+V saving at kv_dim 512)");
      }
    }

    long total_steps = 0, agree_steps = 0, top5_steps = 0;
    double nll_ref_sum = 0.0, nll_q8_sum = 0.0;
    double kl_sum = 0.0, kl_max = 0.0, gap_max = 0.0;
    long nonfinite_steps = 0;
    std::vector<Divergence> divergences;
    FrobAcc frob;

    for (const auto& item : kCorpus) {
      auto ref = make_arm(false);
      auto q8 = make_arm(true);
      if (!ref || !q8) return 1;
      const auto prompt = model->Tokenize(item.prompt);
      const auto cont = model->Tokenize(item.continuation);
      Check(!prompt.empty() && !cont.empty(),
            std::string("tokenize ") + item.name);
      std::string ferr;
      Check(ref->Sync(prompt, &ferr),
            std::string(item.name) + " fp16 Sync: " + ferr);
      Check(q8->Sync(prompt, &ferr),
            std::string(item.name) + " hyb Sync: " + ferr);
      FrobeniusLeg(*ref, *q8, static_cast<std::uint32_t>(prompt.size()),
                   item.name, frob);
      // Teacher-forced grading: step s grades the prediction of
      // cont[s]; both arms are fed cont[s] itself, never their own
      // choice.
      for (std::size_t s = 0; s < cont.size(); ++s) {
        const auto la = LogitsOf(*ref);
        const auto lb = LogitsOf(*q8);
        Check(la.size() == lb.size() && !la.empty(), "logits present");
        const StepGrade g = Grade(la, lb, cont[s]);
        ++total_steps;
        if (g.nonfinite) ++nonfinite_steps;
        if (g.agree) {
          ++agree_steps;
        } else {
          Divergence d;
          d.item = item.name;
          d.step = static_cast<int>(s);
          d.ref_top = ArgMax(la);
          d.q8_top = ArgMax(lb);
          d.rank = g.rank;
          d.gap_milli = g.gap_milli;
          d.near_tie = (g.rank <= 2 && g.gap_milli < 1000.0);
          divergences.push_back(d);
          std::cout << "  DIVERGENCE item=" << d.item << " step=" << d.step
                    << " ref_top=" << d.ref_top << " hyb_top=" << d.q8_top
                    << " rank=" << d.rank << " gap_milli=" << d.gap_milli
                    << (d.near_tie ? " NEAR-TIE" : " HIGH-CONFIDENCE-REVERSAL")
                    << '\n';
        }
        nll_ref_sum += g.nll_ref;
        nll_q8_sum += g.nll_q8;
        kl_sum += g.kl;
        kl_max = std::max(kl_max, g.kl);
        if (g.top5_same) ++top5_steps;
        gap_max = std::max(gap_max, g.gap_milli);
        if (s + 1 < cont.size()) {
          Check(ref->Evaluate(cont[s], &ferr),
                std::string(item.name) + " fp16 Evaluate: " + ferr);
          Check(q8->Evaluate(cont[s], &ferr),
                std::string(item.name) + " hyb Evaluate: " + ferr);
        }
      }
      // Second Frobenius call (Amendment A-8): rows now include the
      // decode-written continuation rows, not just the prefill rows.
      FrobeniusLeg(*ref, *q8,
                   static_cast<std::uint32_t>(prompt.size() + cont.size() - 1),
                   item.name, frob);
      std::cout << "item " << item.name << ": prompt_tokens=" << prompt.size()
                << " graded_steps=" << cont.size() << '\n';
    }

    // Checkpoint-grouped spot leg (registered): item 1's q8 session,
    // snapshotted and restored into a fresh q8 session, must reproduce
    // the unrestored q8 arm's logits BITWISE at every re-graded step.
    {
      const auto& item = kCorpus[0];
      auto q8 = make_arm(true);
      auto rst = make_arm(true);
      if (!q8 || !rst) return 1;
      const auto prompt = model->Tokenize(item.prompt);
      const auto cont = model->Tokenize(item.continuation);
      std::string ferr;
      Check(q8->Sync(prompt, &ferr), "spot: q8 Sync: " + ferr);
      std::string snap_err;
      auto snap = q8->SaveSnapshot(
          &snap_err, qwen4exp::Session::SnapshotMode::kMaterialized);
      Check(snap != nullptr, "spot: SaveSnapshot: " + snap_err);
      if (snap) {
        const auto bytes = snap->bytes();
        Check(rst->RestoreSnapshot(
                  std::span<const std::uint8_t>(bytes.begin(), bytes.end()),
                  &snap_err),
              "spot: RestoreSnapshot into fresh q8 session: " + snap_err);
        {
          auto* rst_native = LoraTestAccess::Native(*rst);
          Check(rst_native != nullptr &&
                    ExecutorTestAccess::ExactlyHybrid(*rst_native),
                "spot: hybrid stamp survives restore (ExactlyHybrid "
                "on the restored session)");
        }
        auto bitwise = [&](const char* what) {
          const auto a = LogitsOf(*q8);
          const auto b = LogitsOf(*rst);
          const bool same =
              a.size() == b.size() &&
              std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
          Check(same, std::string("spot: restored logits bitwise == "
                                  "unrestored q8 logits at ") +
                          what);
        };
        bitwise("prefill");
        for (std::size_t s = 0; s + 1 < cont.size(); ++s) {
          Check(q8->Evaluate(cont[s], &ferr), "spot: q8 Evaluate");
          Check(rst->Evaluate(cont[s], &ferr), "spot: rst Evaluate");
          bitwise("decode step");
        }
        std::cout << "spot leg: snapshot/restore re-grade steps="
                  << cont.size() << " (bitwise comparison)\n";
      }
    }

    // Greedy first-token tripwire (registered item 9): each arm feeds
    // its OWN top-1 for 16 tokens on a trivial prompt; sequences must
    // be byte-identical, any divergence named with rank/gap.
    {
      auto ref = make_arm(false);
      auto q8 = make_arm(true);
      if (!ref || !q8) return 1;
      const auto prompt = model->Tokenize("The capital of France is");
      std::string ferr;
      Check(ref->Sync(prompt, &ferr), "greedy: fp16 Sync");
      Check(q8->Sync(prompt, &ferr), "greedy: q8 Sync");
      bool diverged = false;
      for (int s = 0; s < 16; ++s) {
        const auto la = LogitsOf(*ref);
        const auto lb = LogitsOf(*q8);
        const std::int32_t ta = ArgMax(la), tb = ArgMax(lb);
        std::cout << "  greedy step " << s << ": fp16=" << ta
                  << " hyb=" << tb << '\n';
        if (ta != tb && !diverged) {
          diverged = true;
          const StepGrade g = Grade(la, lb, ta);
          std::cout << "  GREEDY DIVERGENCE step=" << s << " ref_top=" << ta
                    << " hyb_top=" << tb << " rank=" << g.rank
                    << " gap_milli=" << g.gap_milli
                    << ((g.rank <= 2 && g.gap_milli < 1000.0)
                            ? " NEAR-TIE"
                            : " HIGH-CONFIDENCE-REVERSAL")
                    << '\n';
          Check(g.rank <= 2 && g.gap_milli < 1000.0,
                "greedy tripwire: divergence is a named near-tie");
        }
        if (diverged) break;  // histories differ past this step
        Check(ref->Evaluate(ta, &ferr), "greedy: fp16 Evaluate");
        Check(q8->Evaluate(tb, &ferr), "greedy: q8 Evaluate");
      }
      std::cout << "greedy tripwire: "
                << (diverged ? "diverged (named above; near-tie asserted)"
                             : "16/16 tokens byte-identical")
                << '\n';
    }

    // Registered gates.
    const double agreement =
        total_steps ? 100.0 * static_cast<double>(agree_steps) /
                          static_cast<double>(total_steps)
                    : 0.0;
    const double ppl_ref =
        total_steps ? std::exp(nll_ref_sum / total_steps) : 0.0;
    const double ppl_q8 =
        total_steps ? std::exp(nll_q8_sum / total_steps) : 0.0;
    const double dppl = ppl_ref > 0 ? (ppl_q8 / ppl_ref - 1.0) : 0.0;
    long reversals = 0;
    for (const auto& d : divergences)
      if (!d.near_tie) ++reversals;
    std::cout << "SUMMARY graded_steps=" << total_steps
              << " agree=" << agree_steps << " agreement_pct=" << agreement
              << " divergences=" << divergences.size()
              << " high_confidence_reversals=" << reversals
              << " nonfinite_steps=" << nonfinite_steps << '\n';
    std::cout << "SUMMARY ppl_fp16=" << ppl_ref << " ppl_hyb=" << ppl_q8
              << " dPPL_rel=" << dppl << " kl_mean="
              << (total_steps ? kl_sum / total_steps : 0.0)
              << " kl_max=" << kl_max << '\n';
    std::cout << "SUMMARY top5_set_agreement_pct="
              << (total_steps ? 100.0 * static_cast<double>(top5_steps) /
                                    static_cast<double>(total_steps)
                              : 0.0)
              << " gap_milli_max=" << gap_max << '\n';
    {
      // Rank histogram over divergent steps (Amendment A-9) and the
      // Clopper-Pearson 95% lower bound on the agreement rate (A-2).
      std::cout << "SUMMARY rank_histogram(divergent steps):";
      int printed = 0;
      for (const auto& d : divergences) {
        std::cout << " [rank " << d.rank << ": item " << d.item << " step "
                  << d.step << " gap_milli " << d.gap_milli << "]";
        ++printed;
      }
      if (!printed) std::cout << " none";
      std::cout << '\n';
      // CP lower bound via the beta quantile relation, computed by
      // bisection on the binomial CDF (exact, no approximation).
      auto binom_cdf = [](long n, long k, double p) {
        double s = 0.0;
        for (long i = 0; i <= k; ++i) {
          double c = 1.0;
          for (long j = 1; j <= i; ++j)
            c = c * static_cast<double>(n - j + 1) / static_cast<double>(j);
          s += c * std::pow(p, static_cast<double>(i)) *
               std::pow(1.0 - p, static_cast<double>(n - i));
        }
        return s;
      };
      double lo = 0.0, hi = 1.0;
      if (agree_steps < total_steps) {
        for (int it = 0; it < 60; ++it) {
          const double mid = 0.5 * (lo + hi);
          // P(X >= agree) at p=mid; lower bound solves P(X>=k)=0.025.
          if (1.0 - binom_cdf(total_steps, agree_steps - 1, mid) > 0.025)
            lo = mid;
          else
            hi = mid;
        }
      } else {
        lo = std::pow(0.025, 1.0 / static_cast<double>(total_steps));
      }
      std::cout << "SUMMARY clopper_pearson_95_lower_bound_pct=" << 100.0 * lo
                << " (claim scoped: >=99% OBSERVED on the registered "
                   "corpus, Amendment A-2)\n";
    }
    Check(total_steps >= 400,
          "amended registered corpus yields >= 400 graded steps (else "
          "INCONCLUSIVE by Amendment A-2)");
    Check(agreement >= 99.0, "gate 1: teacher-forced top-1 agreement >= 99%");
    Check(reversals == 0,
          "gate 2: zero high-confidence reversals; every divergence a "
          "named near-tie exception");
    Check(dppl <= 0.01, "gate 3: dPPL <= +1% relative to fp16");
    Check(nonfinite_steps == 0,
          "gate 5: zero nonfinite logits attributable to quantization");
    // Gate 4: per-layer Frobenius.
    double k_max = 0, v_max = 0;
    std::size_t k_worst_layer = 0, v_worst_layer = 0;
    for (std::size_t il = 0; il < frob.k_num.size(); ++il) {
      const double kr =
          frob.k_den[il] > 0 ? std::sqrt(frob.k_num[il] / frob.k_den[il]) : 0.0;
      const double vr =
          frob.v_den[il] > 0 ? std::sqrt(frob.v_num[il] / frob.v_den[il]) : 0.0;
      if (frob.k_den[il] > 0) {
        std::cout << "  frobenius-aggregate layer=" << il << " K=" << kr
                  << " V=" << vr << " K_worst_item=" << frob.k_worst[il]
                  << " V_worst_item=" << frob.v_worst[il] << '\n';
        if (kr > k_max) { k_max = kr; k_worst_layer = il; }
        if (vr > v_max) { v_max = vr; v_worst_layer = il; }
        Check(kr <= 0.015, "gate 4: per-layer K Frobenius <= 1.5%");
        Check(vr <= 0.015, "gate 4: per-layer V Frobenius <= 1.5%");
        Check(frob.k_worst[il] <= 0.015,
              "gate 4 (A-8): worst single-item K Frobenius <= 1.5%");
        Check(frob.v_worst[il] <= 0.015,
              "gate 4 (A-8): worst single-item V Frobenius <= 1.5%");
      }
    }
    std::cout << "SUMMARY frobenius K_max=" << k_max << " layer "
              << k_worst_layer << " V_max=" << v_max << " layer "
              << v_worst_layer << '\n';
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    std::cout << "qwen4exp_kv_q8_hybrid_parity_test: " << g_checks << " checks, "
              << g_failures << " failures, wall_s=" << wall << '\n';
    return g_failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "FAIL(exception): " << e.what() << '\n';
    return 1;
  }
}
