// KQ-12-DIAG: decomposition experiment for the KQ-12 Frobenius
// failure. Code audits of (a) scale/block geometry, (b) head_dim
// group-32 alignment, (c) RoPE interaction and (e) layer special
// cases are ALL CLEAN against the KQ-3 oracle. This harness is the
// decisive experiment for check (d) + compounding: it separates
// PURE codec error on REAL activations from INTEGRATED error.
//
// For every attention layer, position and KV head it measures, on
// the live sessions' own caches (fp16 arm vs q8_0 arm, teacher-
// forced exactly as KQ-12):
//   INTEGRATED: dequantize the q8 arm's stored row via the KQ-3
//     oracle vs the fp16 arm's stored row (the parity leg's number).
//   PURE: oracle QuantizeQ8Row on the fp16 arm's row (the identical
//     real activations) -> DequantizeQ8Row -> vs the fp16 row. This
//     is the honest codec error floor on the same data.
// If pure ~= integrated at the worst layers, the KQ-12 failure is
// honest codec error amplified by outlier activations / cross-step
// compounding. If pure << integrated, an integration defect remains
// and the top-10 worst segments + the position-shift test localize
// it (a dramatically better match at p-1 or p+1 names an off-by-one
// in row placement).
//
// NO GATES, NO VERDICTS: this binary returns 0 unless a hard harness
// error occurs (model/session/download/oracle failure). Corpus is
// restricted to the 4 registered items named in the KQ-12-DIAG
// brief, with their full registered text and steps. The q8 arm is a
// fixture session restamped through the test-access seam, exactly
// as KQ-10/KQ-11/KQ-12 did; nothing here flips a probe, lifts a
// refusal, or changes an admission capability.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/mem/kv_q8_oracle.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace m = gufo::mem;

namespace {
int g_hard_errors = 0;
long g_checks = 0;
void Check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_hard_errors;
    std::cerr << "DIAG HARD-ERROR: " << what << '\n';
  }
}
void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    ++g_hard_errors;
    std::cerr << "DIAG HARD-ERROR(hip): " << what << ": "
              << hipGetErrorString(e) << '\n';
  }
}

struct CorpusItem {
  const char* name;
  const char* prompt;
  const char* continuation;
};

// KQ-12-DIAG corpus: the 4 items named in the brief, with their
// full registered text/steps verbatim from the KQ-12 parity file.
const CorpusItem kCorpus[] = {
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
    {"dickens-opening",
     "It was the best of times, it was the worst of times, it was "
     "the age of wisdom, it was the age of foolishness, it was the "
     "epoch of belief, it was the epoch of incredulity,",
     " it was the season of Light, it was the season of Darkness, it "
     "was the spring of hope, it was the winter of despair, we had "
     "everything before us, we had nothing before us, we were all "
     "going direct to Heaven, we were all going direct the other "
     "way."},
    {"prose-narrative",
     "The old lighthouse keeper climbed the stairs at dusk, carrying a "
     "lantern and a letter he had never sent.",
     " The wind pressed against the glass, and somewhere below, the "
     "sea kept its slow count of the years, one wave at a time, "
     "patient as grief."},
    {"arithmetic",
     "17 + 25 = 42. 38 + 14 = 52. 91 - 37 = 54. 12 * 6 = 72. 144 / "
     "12 =",
     " 12. 250 + 375 = 625. 1000 - 1 = 999."},
};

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
  static bool AllQ8(const Session& s) {
    for (const auto& at : s.attention_)
      if (at.kv_dtype != gufo::mem::KvDtype::kQ8_0 ||
          at.v_dtype != gufo::mem::KvDtype::kQ8_0)
        return false;
    return s.mtp_.kv_dtype == gufo::mem::KvDtype::kQ8_0 &&
           s.mtp_.v_dtype == gufo::mem::KvDtype::kQ8_0;
  }
};
}  // namespace gufo::models::qwen4exp::rocm

namespace {
using namespace gufo::models;
using gufo::mem::KvDtype;
using SessionPtr = std::unique_ptr<qwen4exp::Session>;
using qwen4exp::LoraTestAccess;
using qwen4exp::rocm::ExecutorTestAccess;

// Head geometry per the KQ-12-DIAG brief: kv_dim = 512 = 2 KV heads
// x 256 dims. A segment is one head's 256 dims at one position.
constexpr std::uint32_t kHeadDim = 256;
constexpr int kTrackLayerA = 27;  // worst V layer in KQ-12
constexpr int kTrackLayerB = 31;  // worst K layer in KQ-12

// Frobenius numerator/denominator pairs for integrated and pure
// error, K and V separately.
struct Frob4 {
  double ki_n = 0, ki_d = 0, kp_n = 0, kp_d = 0;
  double vi_n = 0, vi_d = 0, vp_n = 0, vp_d = 0;
};

double Rel(double num, double den) {
  return den > 0 ? std::sqrt(num / den) : 0.0;
}

struct SegKey {
  std::string item;
  int layer = -1;
  char kv = '?';
  int head = -1;
  std::uint32_t pos = 0;
  bool SameAs(const SegKey& o) const {
    return item == o.item && layer == o.layer && kv == o.kv &&
           head == o.head && pos == o.pos;
  }
};

struct WorstEntry {
  SegKey key;
  double int_rel = 0;
  double pure_rel = 0;
  double norm_ref = 0;  // ||fp16 segment||
  double norm_deq = 0;  // ||dequant(q8) segment||
};

// W4 follow-up: blowup positions for the per-position layer profile.
struct TargetPos { const char* item; std::uint32_t pos; };
constexpr TargetPos kTargets[] = {{"code-merge-sort", 138},
                                  {"code-merge-sort", 141},
                                  {"dickens-opening", 56}};
constexpr std::size_t kNumTargets = 3;
struct PosProfAcc {
  double kn = 0, kd = 0, vn = 0, vd = 0;
  double hkn[2] = {0, 0}, hkd[2] = {0, 0};
  double hvn[2] = {0, 0}, hvd[2] = {0, 0};
};

// Stash for the position-shift test: everything needed to compare
// the dequantized q8 segment at p against the fp16 segments at
// p-1, p and p+1 without the live sessions.
struct ShiftStash {
  bool valid = false;
  SegKey key;
  double int_rel = 0;
  double pure_rel = 0;
  std::vector<float> deq;     // dequantized q8 row at p (integrated)
  std::vector<float> ref_m1;  // fp16 row at p-1 (if has_m1)
  std::vector<float> ref_p1;  // fp16 row at p+1 (if has_p1)
  bool has_m1 = false;
  bool has_p1 = false;
};

struct DiagState {
  std::vector<Frob4> grand;              // per layer, all items pooled
  std::vector<Frob4> item;               // per layer, current item
  Frob4 head[2][2];                      // [tracked layer][head]
  std::vector<WorstEntry> top10;         // by integrated rel, desc
  ShiftStash worst_overall;
  ShiftStash worst_l27v;
  std::vector<PosProfAcc> posprof[kNumTargets];  // per layer slot
};

void ConsiderTop10(DiagState& st, const SegKey& key, double int_rel,
                   double pure_rel, double norm_ref, double norm_deq) {
  for (const auto& e : st.top10)
    if (e.key.SameAs(key)) return;  // same segment seen at 2nd call site
  WorstEntry cand;
  cand.key = key;
  cand.int_rel = int_rel;
  cand.pure_rel = pure_rel;
  cand.norm_ref = norm_ref;
  cand.norm_deq = norm_deq;
  auto it = std::lower_bound(
      st.top10.begin(), st.top10.end(), cand,
      [](const WorstEntry& a, const WorstEntry& b) {
        return a.int_rel > b.int_rel;
      });
  st.top10.insert(it, cand);
  if (st.top10.size() > 10) st.top10.resize(10);
}

void ConsiderStash(ShiftStash& stash, const SegKey& key, double int_rel,
                   double pure_rel, const std::vector<float>& deq_row,
                   const std::vector<float>& ref_row,
                   const __half* ref_base, std::uint32_t p,
                   std::uint32_t positions, std::uint32_t kv_dim) {
  const bool better = !stash.valid || int_rel > stash.int_rel;
  const bool refresh =
      stash.valid && stash.key.SameAs(key) && int_rel == stash.int_rel &&
      !stash.has_p1 && (p + 1 < positions);
  if (!better && !refresh) return;
  stash.valid = true;
  stash.key = key;
  stash.int_rel = int_rel;
  stash.pure_rel = pure_rel;
  stash.deq = deq_row;
  stash.has_m1 = false;
  stash.has_p1 = false;
  stash.ref_m1.clear();
  stash.ref_p1.clear();
  (void)ref_row;
  std::vector<__half> hrow(kv_dim);
  if (p > 0) {
    CheckHip(hipMemcpy(hrow.data(),
                       ref_base + static_cast<std::size_t>(p - 1) * kv_dim,
                       kv_dim * sizeof(__half), hipMemcpyDeviceToHost),
             "diag: shift fp16 row p-1 download");
    stash.ref_m1.resize(kv_dim);
    for (std::uint32_t i = 0; i < kv_dim; ++i)
      stash.ref_m1[i] = __half2float(hrow[i]);
    stash.has_m1 = true;
  }
  if (p + 1 < positions) {
    CheckHip(hipMemcpy(hrow.data(),
                       ref_base + static_cast<std::size_t>(p + 1) * kv_dim,
                       kv_dim * sizeof(__half), hipMemcpyDeviceToHost),
             "diag: shift fp16 row p+1 download");
    stash.ref_p1.resize(kv_dim);
    for (std::uint32_t i = 0; i < kv_dim; ++i)
      stash.ref_p1[i] = __half2float(hrow[i]);
    stash.has_p1 = true;
  }
}

// One row of one cache (K or V) at one position: integrated vs pure.
void ProcessRow(const __half* ref_base, const __half* q8_base,
                std::uint32_t p, std::uint32_t positions, char kv_char,
                int layer, const char* item_name, std::uint32_t kv_dim,
                std::uint32_t n_heads, DiagState& st) {
  const std::size_t q8_row = m::Q8RowBytes(kv_dim);
  std::vector<__half> hrow(kv_dim);
  std::vector<std::uint8_t> brow(q8_row);
  std::vector<std::uint8_t> pbrow(q8_row);
  std::vector<float> fref(kv_dim), deq_int(kv_dim), deq_pure(kv_dim);
  CheckHip(hipMemcpy(hrow.data(), ref_base + static_cast<std::size_t>(p) * kv_dim,
                     kv_dim * sizeof(__half), hipMemcpyDeviceToHost),
           "diag: fp16 row download");
  CheckHip(hipMemcpy(brow.data(),
                     reinterpret_cast<const std::uint8_t*>(q8_base) +
                         static_cast<std::size_t>(p) * q8_row,
                     q8_row, hipMemcpyDeviceToHost),
           "diag: q8 row download");
  Check(m::DequantizeQ8Row(brow.data(), std::span<float>(deq_int)) ==
            m::Q8Status::kOk,
        "diag: stored row dequantizes via the KQ-3 oracle");
  for (std::uint32_t i = 0; i < kv_dim; ++i)
    fref[i] = __half2float(hrow[i]);
  Check(m::QuantizeQ8Row(std::span<const float>(fref), pbrow.data()) ==
            m::Q8Status::kOk,
        "diag: pure quantize of fp16 row via the KQ-3 oracle");
  Check(m::DequantizeQ8Row(pbrow.data(), std::span<float>(deq_pure)) ==
            m::Q8Status::kOk,
        "diag: pure row dequantizes via the KQ-3 oracle");
  double rn_i = 0, rn_p = 0, rd = 0;
  for (std::uint32_t i = 0; i < kv_dim; ++i) {
    const double r = static_cast<double>(fref[i]);
    const double di = static_cast<double>(deq_int[i]) - r;
    const double dp = static_cast<double>(deq_pure[i]) - r;
    rn_i += di * di;
    rn_p += dp * dp;
    rd += r * r;
  }
  auto add_row = [&](Frob4& a) {
    if (kv_char == 'K') {
      a.ki_n += rn_i; a.ki_d += rd; a.kp_n += rn_p; a.kp_d += rd;
    } else {
      a.vi_n += rn_i; a.vi_d += rd; a.vp_n += rn_p; a.vp_d += rd;
    }
  };
  add_row(st.grand[static_cast<std::size_t>(layer)]);
  add_row(st.item[static_cast<std::size_t>(layer)]);
  const int track = (layer == kTrackLayerA) ? 0
                    : (layer == kTrackLayerB) ? 1 : -1;
  for (std::uint32_t h = 0; h < n_heads; ++h) {
    const std::uint32_t lo = h * kHeadDim;
    double sn_i = 0, sn_p = 0, sd = 0, sdq = 0;
    for (std::uint32_t i = lo; i < lo + kHeadDim; ++i) {
      const double r = static_cast<double>(fref[i]);
      const double di = static_cast<double>(deq_int[i]) - r;
      const double dp = static_cast<double>(deq_pure[i]) - r;
      sn_i += di * di;
      sn_p += dp * dp;
      sd += r * r;
      sdq += static_cast<double>(deq_int[i]) *
             static_cast<double>(deq_int[i]);
    }
    for (std::size_t t = 0; t < kNumTargets; ++t) {
      if (p == kTargets[t].pos &&
          std::string(item_name) == kTargets[t].item &&
          layer >= 0 &&
          static_cast<std::size_t>(layer) < st.posprof[t].size()) {
        PosProfAcc& pp = st.posprof[t][static_cast<std::size_t>(layer)];
        if (kv_char == 'K') {
          pp.kn += sn_i; pp.kd += sd;
          pp.hkn[h] += sn_i; pp.hkd[h] += sd;
        } else {
          pp.vn += sn_i; pp.vd += sd;
          pp.hvn[h] += sn_i; pp.hvd[h] += sd;
        }
      }
    }
    if (track >= 0) {
      Frob4& ha = st.head[track][h];
      if (kv_char == 'K') {
        ha.ki_n += sn_i; ha.ki_d += sd; ha.kp_n += sn_p; ha.kp_d += sd;
      } else {
        ha.vi_n += sn_i; ha.vi_d += sd; ha.vp_n += sn_p; ha.vp_d += sd;
      }
    }
    if (sd <= 0) continue;
    SegKey key;
    key.item = item_name;
    key.layer = layer;
    key.kv = kv_char;
    key.head = static_cast<int>(h);
    key.pos = p;
    const double int_rel = std::sqrt(sn_i / sd);
    const double pure_rel = std::sqrt(sn_p / sd);
    ConsiderTop10(st, key, int_rel, pure_rel, std::sqrt(sd), std::sqrt(sdq));
    ConsiderStash(st.worst_overall, key, int_rel, pure_rel, deq_int,
                  fref, ref_base, p, positions, kv_dim);
    if (layer == kTrackLayerA && kv_char == 'V')
      ConsiderStash(st.worst_l27v, key, int_rel, pure_rel, deq_int,
                    fref, ref_base, p, positions, kv_dim);
  }
}

// The decomposition leg: same call shape as the parity Frobenius
// leg (both call sites kept), measuring integrated AND pure error.
void DiagLeg(qwen4exp::Session& ref, qwen4exp::Session& q8,
             std::uint32_t positions, const char* item, DiagState& st) {
  auto* rn = LoraTestAccess::Native(ref);
  auto* qn = LoraTestAccess::Native(q8);
  Check(rn != nullptr && qn != nullptr, "diag: native sessions");
  if (!rn || !qn) return;
  const std::uint32_t kv_dim = ExecutorTestAccess::KvDim(*rn);
  Check(kv_dim == ExecutorTestAccess::KvDim(*qn),
        "diag: kv_dim agrees across arms");
  Check(kv_dim == 512 && kv_dim % kHeadDim == 0,
        "diag: kv_dim is 512 = 2 heads x 256 (brief geometry)");
  if (kv_dim == 0 || kv_dim % kHeadDim != 0) return;
  const std::uint32_t n_heads = kv_dim / kHeadDim;
  const std::size_t layers = ExecutorTestAccess::AttentionCount(*rn);
  for (std::size_t t = 0; t < kNumTargets; ++t)
    if (st.posprof[t].size() != layers)
      st.posprof[t].assign(layers, PosProfAcc{});
  if (st.grand.empty()) {
    st.grand.assign(layers, Frob4{});
    std::cout << "DIAG GEOMETRY kv_dim=" << kv_dim
              << " heads=" << n_heads << " head_dim=" << kHeadDim
              << " layer_slots=" << layers << '\n';
  }
  if (st.item.size() != layers) st.item.assign(layers, Frob4{});
  for (std::size_t il = 0; il < layers; ++il) {
    const __half* rk = ExecutorTestAccess::KCache(*rn, il);
    const __half* rv = ExecutorTestAccess::VCache(*rn, il);
    const __half* qk = ExecutorTestAccess::KCache(*qn, il);
    const __half* qv = ExecutorTestAccess::VCache(*qn, il);
    if (!rk || !qk) continue;  // non-attention layer slot: no KV cache
    for (std::uint32_t p = 0; p < positions; ++p)
      ProcessRow(rk, qk, p, positions, 'K', static_cast<int>(il), item,
                 kv_dim, n_heads, st);
    if (rv && qv)
      for (std::uint32_t p = 0; p < positions; ++p)
        ProcessRow(rv, qv, p, positions, 'V', static_cast<int>(il), item,
                   kv_dim, n_heads, st);
  }
}

void PrintLayerTable(const char* tag, const std::vector<Frob4>& acc) {
  for (std::size_t il = 0; il < acc.size(); ++il) {
    const Frob4& a = acc[il];
    if (a.ki_d <= 0 && a.vi_d <= 0) continue;
    std::cout << "DIAG " << tag << " layer=" << il
              << " K_int=" << Rel(a.ki_n, a.ki_d)
              << " K_pure=" << Rel(a.kp_n, a.kp_d)
              << " V_int=" << Rel(a.vi_n, a.vi_d)
              << " V_pure=" << Rel(a.vp_n, a.vp_d) << '\n';
  }
}

void PrintShift(const char* tag, const ShiftStash& s) {
  if (!s.valid) {
    std::cout << "DIAG " << tag << " NONE" << '\n';
    return;
  }
  const std::uint32_t lo =
      static_cast<std::uint32_t>(s.key.head) * kHeadDim;
  auto shifted = [&](const std::vector<float>& other) {
    double n = 0, d = 0;
    for (std::uint32_t i = lo; i < lo + kHeadDim; ++i) {
      const double diff =
          static_cast<double>(s.deq[i]) - static_cast<double>(other[i]);
      n += diff * diff;
      d += static_cast<double>(other[i]) * static_cast<double>(other[i]);
    }
    return Rel(n, d);
  };
  std::cout << "DIAG " << tag << " item=" << s.key.item
            << " layer=" << s.key.layer << " kv=" << s.key.kv
            << " head=" << s.key.head << " pos=" << s.key.pos
            << " rel_at_p=" << s.int_rel << " pure_at_p=" << s.pure_rel
            << " rel_at_p_minus1=";
  if (s.has_m1)
    std::cout << shifted(s.ref_m1);
  else
    std::cout << "NA";
  std::cout << " rel_at_p_plus1=";
  if (s.has_p1)
    std::cout << shifted(s.ref_p1);
  else
    std::cout << "NA";
  std::cout << '\n';
}

}  // namespace

int main() {
  const auto t0 = std::chrono::steady_clock::now();
  std::cout << std::scientific << std::setprecision(6);
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cerr << "DIAG HARD-ERROR: GUFO_QWEN4_GGUF unset -- the diag "
                 "leg cannot run; a vacuous pass is not proof "
                 "(KQ-11 lesson)\n";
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
    // Light-up guard, asserted as harness setup exactly as KQ-12.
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
        ExecutorTestAccess::StampQ8(*native);
        Check(ExecutorTestAccess::AllQ8(*native),
              "arm B effective storage pair is (q8_0, q8_0) on every "
              "layer after restamp");
      }
      return s;
    };

    DiagState st;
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
            std::string(item.name) + " q8 Sync: " + ferr);
      st.item.clear();
      std::cout << "DIAG ITEM_BEGIN item=" << item.name
                << " prompt_tokens=" << prompt.size()
                << " cont_tokens=" << cont.size() << '\n';
      // Call site 1: prefill rows only (as the parity leg).
      DiagLeg(*ref, *q8, static_cast<std::uint32_t>(prompt.size()),
              item.name, st);
      // Teacher-forced run: both arms are fed the registered
      // continuation tokens, never their own choices (as KQ-12).
      for (std::size_t s = 0; s + 1 < cont.size(); ++s) {
        Check(ref->Evaluate(cont[s], &ferr),
              std::string(item.name) + " fp16 Evaluate: " + ferr);
        Check(q8->Evaluate(cont[s], &ferr),
              std::string(item.name) + " q8 Evaluate: " + ferr);
      }
      // Call site 2: rows now include the decode-written
      // continuation rows (as the parity leg, Amendment A-8).
      DiagLeg(*ref, *q8,
              static_cast<std::uint32_t>(prompt.size() + cont.size() - 1),
              item.name, st);
      PrintLayerTable("ITEM_LAYER", st.item);
      std::cout << "DIAG ITEM_END item=" << item.name << '\n';
    }

    std::cout << "DIAG === PER-LAYER TABLE (pooled over all 4 items) "
                 "===\n";
    PrintLayerTable("LAYER", st.grand);
    std::cout << "DIAG === PER-HEAD L27 / L31 (pooled) ===\n";
    const int track_layers[2] = {kTrackLayerA, kTrackLayerB};
    for (int t = 0; t < 2; ++t) {
      for (std::uint32_t h = 0; h < 2; ++h) {
        const Frob4& a = st.head[t][h];
        std::cout << "DIAG HEAD layer=" << track_layers[t]
                  << " head=" << h
                  << " K_int=" << Rel(a.ki_n, a.ki_d)
                  << " K_pure=" << Rel(a.kp_n, a.kp_d)
                  << " V_int=" << Rel(a.vi_n, a.vi_d)
                  << " V_pure=" << Rel(a.vp_n, a.vp_d) << '\n';
      }
    }
    std::cout << "DIAG === TOP-10 WORST SEGMENTS (per-row-segment "
                 "integrated rel err) ===\n";
    int rank = 0;
    for (const auto& e : st.top10) {
      std::cout << "DIAG TOP10 rank=" << ++rank
                << " item=" << e.key.item << " layer=" << e.key.layer
                << " kv=" << e.key.kv << " head=" << e.key.head
                << " pos=" << e.key.pos << " int_rel=" << e.int_rel
                << " pure_rel=" << e.pure_rel << '\n';
    }
    std::cout << "DIAG === SEGMENT NORMS (top-10) ===\n";
    rank = 0;
    for (const auto& e : st.top10) {
      std::cout << "DIAG NORM rank=" << ++rank
                << " item=" << e.key.item << " layer=" << e.key.layer
                << " kv=" << e.key.kv << " head=" << e.key.head
                << " pos=" << e.key.pos << " int_rel=" << e.int_rel
                << " pure_rel=" << e.pure_rel
                << " norm_fp16=" << e.norm_ref
                << " norm_deq=" << e.norm_deq << " ratio="
                << (e.norm_ref > 0 ? e.norm_deq / e.norm_ref : 0.0)
                << '\n';
    }
    std::cout << "DIAG === POSITION PROFILES (integrated, per layer) "
                 "===\n";
    for (std::size_t t = 0; t < kNumTargets; ++t) {
      for (std::size_t il = 0; il < st.posprof[t].size(); ++il) {
        const PosProfAcc& pp = st.posprof[t][il];
        if (pp.kd <= 0 && pp.vd <= 0) continue;
        std::cout << "DIAG POSPROF item=" << kTargets[t].item
                  << " pos=" << kTargets[t].pos << " layer=" << il
                  << " K_int=" << Rel(pp.kn, pp.kd)
                  << " V_int=" << Rel(pp.vn, pp.vd);
        if (static_cast<int>(il) == kTrackLayerA) {
          for (int h = 0; h < 2; ++h)
            std::cout << " K_h" << h << "=" << Rel(pp.hkn[h], pp.hkd[h])
                      << " V_h" << h << "=" << Rel(pp.hvn[h], pp.hvd[h]);
        }
        std::cout << '\n';
      }
      // L3 (first attention layer) per-head, explicitly.
      if (st.posprof[t].size() > 3) {
        const PosProfAcc& pp = st.posprof[t][3];
        for (int h = 0; h < 2; ++h)
          std::cout << "DIAG POSPROF item=" << kTargets[t].item
                    << " pos=" << kTargets[t].pos << " layer=3 head=" << h
                    << " K_int=" << Rel(pp.hkn[h], pp.hkd[h])
                    << " V_int=" << Rel(pp.hvn[h], pp.hvd[h]) << '\n';
      }
    }
    std::cout << "DIAG === POSITION-SHIFT TEST ===\n";
    PrintShift("SHIFT_WORST_OVERALL", st.worst_overall);
    PrintShift("SHIFT_WORST_L27V", st.worst_l27v);
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    std::cout << "DIAG DONE checks=" << g_checks
              << " hard_errors=" << g_hard_errors << " wall_s=" << wall
              << '\n';
    return g_hard_errors == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "DIAG HARD-ERROR(exception): " << e.what() << '\n';
    return 1;
  }
}
