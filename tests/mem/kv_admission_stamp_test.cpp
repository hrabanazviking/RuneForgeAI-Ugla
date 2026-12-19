// KV-03 (MC6 M4): the admission support gate over the banked KV-02
// policy core -- W07 section 5.3 / section 7 case 5, CPU form.
//
// Policy clauses under test, stated before the first run:
//  1. fp16-only support probe + a q8_0 decision under kRefuse gates to
//     kRefuseUnsupported (the ReserveState road returns no ticket, so
//     no session is ever created at a substituted dtype).
//  2. The same decision under kQueue gates to kQueueUnsupported, and
//     the decision is RE-TAKEN at each re-evaluation: a later
//     publication at 0.50*T decides fp16, which the gate admits.
//  3. A supported decision (fp16 at low usage, any config) gates to
//     kAdmit with the decided dtype unchanged -- the gate never
//     substitutes a dtype in either direction.
//  4. The SHED_2 override decision (q4_0 at 0.50*T) is unsupported
//     under the fp16-only probe and gates exactly like case 1/2.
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

  // Case 1: q8_0 decision at 0.85*T, fp16-only probe, kRefuse.
  const auto d_q8 = AdmissionDtype(Snap(0.85), PressureRung::kShed1, false,
                                   refuse_cfg, fp16_only, kNow);
  Check(d_q8.status == AdmissionStatus::kAdmitted &&
            d_q8.dtype == KvDtype::kQ8_0 && !d_q8.dtype_supported,
        "0.85*T decides q8_0, recorded unsupported");
  Check(GateUnsupportedDecision(d_q8, refuse_cfg) ==
            UnsupportedGate::kRefuseUnsupported,
        "case 1: refuse gate -- no ticket, no session, no substitution");

  // Case 2: same decision under kQueue gates to queue; a later
  // publication at 0.50*T re-decides fp16 and the gate admits it.
  Check(GateUnsupportedDecision(d_q8, queue_cfg) ==
            UnsupportedGate::kQueueUnsupported,
        "case 2: queue gate for the unsupported q8_0 decision");
  const auto d_later = AdmissionDtype(Snap(0.50), PressureRung::kNormal,
                                      false, queue_cfg, fp16_only, kNow);
  Check(d_later.status == AdmissionStatus::kAdmitted &&
            d_later.dtype == KvDtype::kFp16 && d_later.dtype_supported,
        "case 2: re-decision at 0.50*T decides fp16");
  Check(GateUnsupportedDecision(d_later, queue_cfg) == UnsupportedGate::kAdmit,
        "case 2: the re-taken fp16 decision is admitted");

  // Case 3: supported decisions pass the gate with the dtype unchanged.
  const auto d_fp16 = AdmissionDtype(Snap(0.50), PressureRung::kNormal, false,
                                     refuse_cfg, fp16_only, kNow);
  Check(GateUnsupportedDecision(d_fp16, refuse_cfg) == UnsupportedGate::kAdmit,
        "case 3: fp16 decision admitted under kRefuse config");
  Check(GateUnsupportedDecision(d_fp16, queue_cfg) == UnsupportedGate::kAdmit,
        "case 3: fp16 decision admitted under kQueue config");

  // Case 4: SHED_2 override decides q4_0 at 0.50*T; unsupported here.
  const auto d_shed2 = AdmissionDtype(Snap(0.50), PressureRung::kShed2, false,
                                      refuse_cfg, fp16_only, kNow);
  Check(d_shed2.dtype == KvDtype::kQ4_0 && !d_shed2.dtype_supported,
        "case 4: SHED_2 override decides q4_0 regardless of usage");
  Check(GateUnsupportedDecision(d_shed2, refuse_cfg) ==
            UnsupportedGate::kRefuseUnsupported,
        "case 4: SHED_2 q4_0 refuses under kRefuse (F11 semantics)");
  Check(GateUnsupportedDecision(d_shed2, queue_cfg) ==
            UnsupportedGate::kQueueUnsupported,
        "case 4: SHED_2 q4_0 queues under kQueue");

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
