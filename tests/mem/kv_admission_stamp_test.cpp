// KV-03 (MC6 M4): the admission support gate over the banked KV-02
// policy core -- CPU form. REVISED by the M5 second-blocker slice
// (founder-directed, MC9-R2 verdict 2026-12-19): the original W07
// section 5.3 refuse/queue semantics for an unsupported DEMAND
// livelocked the 128k sweep leg (416,724 refusals, zero completed
// requests); the demand is now capability-gated inside Admission-
// Dtype and the refuse/queue gate survives only for the residue.
//
// Policy clauses under test, stated before the first run:
//  1. fp16-only support probe + a q8_0 demand: the capability gate
//     admits fp16 (demanded_dtype=q8_0, capability_gated set) and
//     GateUnsupportedDecision returns kAdmit under BOTH configs --
//     the ReserveState road issues a ticket at fp16, priced fp16,
//     with the rung-skip logged once per admission. No refusal.
//  2. Partial support (q8_0 servable, q4_0 not): a q4_0 demand
//     admits q8_0, the highest servable dtype at or below it.
//  3. A supported decision (fp16 at low usage, any config) gates to
//     kAdmit with the decided dtype unchanged and no gate step:
//     demanded_dtype == dtype, capability_gated false.
//  4. The SHED_2 override demand (q4_0 at 0.50*T) is capability-
//     gated exactly like a usage demand (fp16 under the fp16-only
//     probe, q8_0 under the q8-only probe).
//  5. Residual: a probe supporting NOTHING leaves dtype_supported
//     false, and the config action still governs -- kRefuse gates
//     to kRefuseUnsupported, kQueue to kQueueUnsupported. The only
//     surviving refuse/queue case.
// Fixture: synthetic HeadroomSnapshots against the shipped
// MemoryGovernorConfig defaults (q8 at 0.80*T, q4 at 0.88*T, refuse
// default), T = 75,591,424,410 B and S = 82,463,372,084 B (Gate 0
// byte-exact values at C = 80 GiB). Deterministic; no clock but the
// fixture's own sampled_at/now pair.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string_view>

#include "src/mem/kv_dtype_policy.hpp"

namespace {
using namespace gufo::mem;
int g_failures = 0;
void Check(bool ok, std::string_view what) {
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}

HeadroomSnapshot Snap(double usage_fraction) {
  HeadroomSnapshot snap;
  snap.sequence = 7;
  snap.sampled_at = std::chrono::steady_clock::time_point{} +
                    std::chrono::seconds(100);
  snap.target_t_bytes = 75591424410ULL;
  snap.hard_stop_s_bytes = 82463372084ULL;
  snap.usage_fraction_of_t = usage_fraction;
  snap.usage_bytes = static_cast<std::uint64_t>(
      usage_fraction * static_cast<double>(snap.target_t_bytes));
  return snap;
}
constexpr auto kNow = std::chrono::steady_clock::time_point{} +
                      std::chrono::seconds(100);
}  // namespace

int main() {
  const MemoryGovernorConfig refuse_cfg;  // shipped defaults: kRefuse
  MemoryGovernorConfig queue_cfg;
  queue_cfg.kv_unsupported_action = KvUnsupportedAction::kQueue;
  const KvDtypeSupport fp16_only{true, false, false};

  // Case 1: q8_0 demand at 0.85*T, fp16-only probe: the capability
  // gate admits fp16 and records the demand; the gate admits under
  // both configs (the F11 livelock shape, now a ticket at fp16).
  const auto d_q8 = AdmissionDtype(Snap(0.85), PressureRung::kShed1, false,
                                   refuse_cfg, fp16_only, kNow);
  Check(d_q8.status == AdmissionStatus::kAdmitted &&
            d_q8.demanded_dtype == KvDtype::kQ8_0 &&
            d_q8.dtype == KvDtype::kFp16 && d_q8.dtype_supported &&
            d_q8.capability_gated,
        "case 1: 0.85*T demands q8_0, capability gate admits fp16");
  Check(GateUnsupportedDecision(d_q8, refuse_cfg) == UnsupportedGate::kAdmit,
        "case 1: gated decision admitted under kRefuse config");
  Check(GateUnsupportedDecision(d_q8, queue_cfg) == UnsupportedGate::kAdmit,
        "case 1: gated decision admitted under kQueue config");

  // Case 2: partial support -- q4_0 demand at 0.90*T admits q8_0.
  const KvDtypeSupport q8_only{true, true, false};
  const auto d_part = AdmissionDtype(Snap(0.90), PressureRung::kShed1, false,
                                     refuse_cfg, q8_only, kNow);
  Check(d_part.demanded_dtype == KvDtype::kQ4_0 &&
            d_part.dtype == KvDtype::kQ8_0 && d_part.dtype_supported &&
            d_part.capability_gated,
        "case 2: q4_0 demand admits q8_0 under q8-only probe");
  Check(GateUnsupportedDecision(d_part, refuse_cfg) == UnsupportedGate::kAdmit,
        "case 2: partially gated decision admitted");

  // Case 3: supported decisions pass the gate with the dtype unchanged.
  const auto d_fp16 = AdmissionDtype(Snap(0.50), PressureRung::kNormal, false,
                                     refuse_cfg, fp16_only, kNow);
  Check(d_fp16.demanded_dtype == KvDtype::kFp16 &&
            d_fp16.dtype == KvDtype::kFp16 && !d_fp16.capability_gated,
        "case 3: fp16 decision carries no gate step");
  Check(GateUnsupportedDecision(d_fp16, refuse_cfg) == UnsupportedGate::kAdmit,
        "case 3: fp16 decision admitted under kRefuse config");
  Check(GateUnsupportedDecision(d_fp16, queue_cfg) == UnsupportedGate::kAdmit,
        "case 3: fp16 decision admitted under kQueue config");

  // Case 4: SHED_2 override demands q4_0 at 0.50*T; the capability
  // gate applies to the override exactly as to a usage demand.
  const auto d_shed2 = AdmissionDtype(Snap(0.50), PressureRung::kShed2, false,
                                      refuse_cfg, fp16_only, kNow);
  Check(d_shed2.demanded_dtype == KvDtype::kQ4_0 &&
            d_shed2.dtype == KvDtype::kFp16 && d_shed2.capability_gated,
        "case 4: SHED_2 q4_0 demand gated to fp16 (fp16-only probe)");
  Check(GateUnsupportedDecision(d_shed2, refuse_cfg) == UnsupportedGate::kAdmit,
        "case 4: gated SHED_2 decision admitted under kRefuse");
  const auto d_shed2_q8 = AdmissionDtype(Snap(0.50), PressureRung::kShed2,
                                         false, refuse_cfg, q8_only, kNow);
  Check(d_shed2_q8.demanded_dtype == KvDtype::kQ4_0 &&
            d_shed2_q8.dtype == KvDtype::kQ8_0 &&
            d_shed2_q8.capability_gated,
        "case 4: SHED_2 q4_0 demand gated to q8_0 (q8-only probe)");

  // Case 5: residual -- a probe supporting nothing. The decision
  // keeps dtype_supported=false and the config action still governs.
  const KvDtypeSupport none{false, false, false};
  const auto d_dead = AdmissionDtype(Snap(0.85), PressureRung::kShed1, false,
                                     refuse_cfg, none, kNow);
  Check(d_dead.status == AdmissionStatus::kAdmitted &&
            !d_dead.dtype_supported,
        "case 5: no servable dtype keeps dtype_supported=false");
  Check(GateUnsupportedDecision(d_dead, refuse_cfg) ==
            UnsupportedGate::kRefuseUnsupported,
        "case 5: residue refuses under kRefuse");
  Check(GateUnsupportedDecision(d_dead, queue_cfg) ==
            UnsupportedGate::kQueueUnsupported,
        "case 5: residue queues under kQueue");

  // A ladder refusal is not the gate's business and stays a refusal
  // value: the gate admits nothing on its behalf.
  auto stale = Snap(0.50);
  stale.sequence = 0;
  const auto d_stale = AdmissionDtype(stale, PressureRung::kNormal, false,
                                      refuse_cfg, fp16_only, kNow);
  Check(d_stale.status == AdmissionStatus::kRefusedStaleSnapshot,
        "stale snapshot refuses inside AdmissionDtype");

  if (g_failures == 0)
    std::cout << "mem_kv_admission_stamp_test: all checks passed\n";
  return g_failures == 0 ? 0 : 1;
}
