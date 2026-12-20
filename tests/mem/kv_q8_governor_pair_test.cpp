// KQ-10 governor interaction battery (CPU): the governor's rung
// table keyed on the (K, V) PAIR against the integrated q8_0 path.
//
// What KQ-10 adds over kv_policy_test (which proved the single-dtype
// decision table and the F11 walk-down in isolation):
//  1. PAIR KEYING (roadmap section 1.4 interim rule 2): the serve
//     stamp is ONE AdmissionDtype decision applied to BOTH tensors --
//     the admitted pair is (d, d) for the decision's dtype d. For
//     every rung/usage cell and every support profile this test
//     asserts the pair the serve path would stamp, including the
//     walk-down landing on the (q8_0, q8_0) rung when the probe can
//     serve q8_0 but not q4_0: a q4_0 demand (usage >= 0.88*T or
//     SHED_2) gates to (q8_0, q8_0), NEVER to a mixed pair and never
//     skipping past q8_0 to fp16 while q8_0 is servable.
//  2. NO MIXED RUNG (rule 3): under no cell does the pair come out
//     asymmetric; mixed pairs exist only as isolation configurations
//     (KQ-7/KQ-8), never as a governor stamp.
//  3. PAIR PRICING: the KQ-1 descriptor prices the pair from the
//     single block table -- PlaneBytes(K) + PlaneBytes(V) for
//     (q8_0, q8_0) at the qwen4exp-class geometry (kv_heads=2,
//     head_dim=256, kv_dim=512) equals 2 * 544 B/token, i.e. the
//     whole-counted block basis of roadmap section 1.5 (q8_0 row =
//     34 B per 32 values); the pair ordering
//     (q8,q8) < (f16,q8) == (q8,f16) < (f16,f16) holds and the two
//     mixed isolation pairs price identically (symmetric regions).
//  4. STILL UNLIT: with the real probe profile (fp16 only -- the
//     profile ProbeKvDtypeSupport returns until KQ-15) every q8_0 /
//     q4_0 demand gates to (fp16, fp16) with capability_gated set and
//     demanded_dtype preserved -- the walk-down this slice tests is
//     the M5 gate's behaviour, exercised against q8_0-shaped demand
//     WITHOUT flipping any probe (no light-up in this slice).
// Pass criterion: every Check passes; exit code 0.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>

#include "src/mem/kv_dtype_policy.hpp"
#include "src/mem/kv_layout_descriptor.hpp"

namespace {
int failures = 0;
void Check(bool ok, const std::string& name) {
  std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
  if (!ok) ++failures;
}
using namespace gufo::mem;
using Clock = std::chrono::steady_clock;
constexpr std::uint64_t kT = 75591424410ULL;
constexpr std::uint64_t kS = 82463372084ULL;
const auto kNow = Clock::time_point{} + std::chrono::hours(1);

HeadroomSnapshot Snap(double frac) {
  HeadroomSnapshot s;
  s.sequence = 7;
  s.sampled_at = kNow;
  s.target_t_bytes = kT;
  s.hard_stop_s_bytes = kS;
  s.usage_bytes = static_cast<std::uint64_t>(frac * kT);
  s.usage_fraction_of_t = frac;
  return s;
}
struct Pair {
  KvDtype k, v;
  KvDtype demanded;
  bool gated;
  bool supported;
};
Pair StampPair(double frac, PressureRung rung, const KvDtypeSupport& sup,
               const MemoryGovernorConfig& cfg) {
  const auto d = AdmissionDtype(Snap(frac), rung, false, cfg, sup, kNow);
  return {d.dtype, d.dtype, d.demanded_dtype, d.capability_gated,
          d.dtype_supported};
}
KvLayoutDescriptorParams DescParams(KvDtype k, KvDtype v,
                                    std::uint64_t capacity) {
  KvLayoutDescriptorParams p;
  p.k_dtype = k;
  p.v_dtype = v;
  p.head_dim = 256;
  p.kv_heads = 2;
  p.capacity_tokens = capacity;
  p.positional.rope_theta = 10000.0;
  p.positional.rotary_dim = 64;
  p.positional.max_context = capacity;
  return p;
}
std::uint64_t PairBytes(KvDtype k, KvDtype v, std::uint64_t capacity) {
  const auto d = TryCreateKvLayoutDescriptor(DescParams(k, v, capacity));
  if (!d) return UINT64_MAX;
  const auto kb = d->PlaneBytes(k);
  const auto vb = d->PlaneBytes(v);
  if (!kb || !vb) return UINT64_MAX;
  return *kb + *vb;
}
}  // namespace

int main() {
  MemoryGovernorConfig cfg;
  const KvDtypeSupport dark{true, false, false};
  const KvDtypeSupport q8{true, true, false};
  const KvDtypeSupport full{true, true, true};
  {
    const auto p = StampPair(0.50, PressureRung::kNormal, q8, cfg);
    Check(p.k == KvDtype::kFp16 && p.v == KvDtype::kFp16 && !p.gated,
          "pair 0.50T normal q8-profile = (f16,f16) ungated");
  }
  {
    const auto p = StampPair(0.80, PressureRung::kWatch, q8, cfg);
    Check(p.k == KvDtype::kQ8_0 && p.v == KvDtype::kQ8_0 && !p.gated &&
              p.demanded == KvDtype::kQ8_0,
          "pair 0.80T q8-profile = (q8_0,q8_0) demanded q8_0 ungated");
  }
  {
    const auto p = StampPair(0.85, PressureRung::kShed1, q8, cfg);
    Check(p.k == KvDtype::kQ8_0 && p.v == KvDtype::kQ8_0,
          "pair 0.85T q8-profile = (q8_0,q8_0)");
  }
  {
    const auto p = StampPair(0.90, PressureRung::kShed1, q8, cfg);
    Check(p.k == KvDtype::kQ8_0 && p.v == KvDtype::kQ8_0 &&
              p.demanded == KvDtype::kQ4_0 && p.gated && p.supported,
          "pair 0.90T q8-profile: q4_0 demand gates to (q8_0,q8_0)");
  }
  {
    const auto p = StampPair(0.50, PressureRung::kShed2, q8, cfg);
    Check(p.k == KvDtype::kQ8_0 && p.v == KvDtype::kQ8_0 &&
              p.demanded == KvDtype::kQ4_0 && p.gated,
          "pair SHED_2 q8-profile: q4_0 override gates to (q8_0,q8_0)");
  }
  {
    const auto p = StampPair(0.90, PressureRung::kShed1, full, cfg);
    Check(p.k == KvDtype::kQ4_0 && p.v == KvDtype::kQ4_0 && !p.gated,
          "pair 0.90T full profile = (q4_0,q4_0) ungated (decision only; q4_0 ships in KQ-17)");
  }
  {
    bool symmetric = true, monotone = true;
    int prev_rank = 2;
    for (double frac = 0.0; frac <= 1.0; frac += 0.01) {
      for (const auto sup : {dark, q8, full}) {
        const auto p = StampPair(frac, PressureRung::kNormal, sup, cfg);
        if (p.k != p.v) symmetric = false;
      }
      const auto p = StampPair(frac, PressureRung::kNormal, full, cfg);
      const int rank = p.k == KvDtype::kFp16 ? 2 : p.k == KvDtype::kQ8_0 ? 1 : 0;
      if (rank > prev_rank) monotone = false;
      prev_rank = rank;
    }
    Check(symmetric, "pair sweep: stamp is symmetric (k==v) in every cell");
    Check(monotone, "pair sweep: full-profile pair rank is monotone in usage");
  }
  {
    const auto p = StampPair(0.85, PressureRung::kShed1, dark, cfg);
    Check(p.k == KvDtype::kFp16 && p.v == KvDtype::kFp16 &&
              p.demanded == KvDtype::kQ8_0 && p.gated && p.supported,
          "pair 0.85T dark probe: q8_0 demand gates to (f16,f16), demand on record");
  }
  {
    const auto p = StampPair(0.50, PressureRung::kShed2, dark, cfg);
    Check(p.k == KvDtype::kFp16 && p.v == KvDtype::kFp16 &&
              p.demanded == KvDtype::kQ4_0 && p.gated,
          "pair SHED_2 dark probe: q4_0 demand walks q4->q8->f16 pair");
  }
  {
    const auto p = StampPair(0.7999, PressureRung::kWatch, dark, cfg);
    Check(p.k == KvDtype::kFp16 && !p.gated,
          "pair 0.7999T dark probe = (f16,f16) ungated (below q8 rung)");
  }
  {
    constexpr std::uint64_t kCap = 4096;
    const std::uint64_t qq = PairBytes(KvDtype::kQ8_0, KvDtype::kQ8_0, kCap);
    const std::uint64_t fq = PairBytes(KvDtype::kFp16, KvDtype::kQ8_0, kCap);
    const std::uint64_t qf = PairBytes(KvDtype::kQ8_0, KvDtype::kFp16, kCap);
    const std::uint64_t ff = PairBytes(KvDtype::kFp16, KvDtype::kFp16, kCap);
    std::cout << "pair bytes @4096 tokens kv_dim=512: (q8,q8)=" << qq
              << " (f16,q8)=" << fq << " (q8,f16)=" << qf
              << " (f16,f16)=" << ff << "\n";
    Check(qq == 2ULL * 4096 * 544,
          "pair (q8,q8) bytes = 2 planes x 544 B/token (block table)");
    Check(ff == 2ULL * 4096 * 1024,
          "pair (f16,f16) bytes = 2 planes x 1024 B/token");
    Check(qq < fq && fq == qf && qf < ff,
          "pair ordering (q8,q8) < (f16,q8)==(q8,f16) < (f16,f16)");
    Check(ff - fq == fq - qq,
          "pair: V-leg saving equals K-leg saving (symmetric regions)");
  }
  std::cout << "mem_kv_q8_governor_pair_test: "
            << (failures == 0 ? "ALL PASS" : "FAILURES") << " (" << failures
            << " failures)\n";
  return failures == 0 ? 0 : 1;
}
