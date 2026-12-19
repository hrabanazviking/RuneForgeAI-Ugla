#ifndef GUFO_MEM_KV_TRIM_POLICY_HPP_
#define GUFO_MEM_KV_TRIM_POLICY_HPP_

// Context-trim DECISION core (MC6 KV-02, W10 section 4.3 / W09 design)
// plus the W09 exhaustion-evidence struct as SCAFFOLDING.
//
// Gate 0 ruling 8, binding: there is NO TRIM RUNG IN M4 v1. This
// header ships a pure decision function and the exhaustion-evidence
// record ONLY -- no executor, no scheduler wiring, and no code path
// here or in any caller of this slice may be named or logged as an
// executed trim. The true trim rung is deferred to the window-offset
// follow-on program (WO). The decision function exists so the
// arithmetic and the LAST-resort gate are pinned by unit tests now.

#include <chrono>
#include <cstdint>

#include "src/mem/kv_shed_policy.hpp"  // ActuationSlot
#include "src/mem/memory_governor_config.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

/// W09 section 2 exhaustion evidence, as scaffolding: the record a
/// future trim rung must assemble in full before it may even ask the
/// decision. Every field is an explicit input -- who RECORDS the
/// shed-attempt bookkeeping is the scheduler Impl (KV-08); this slice
/// only defines the shape and consumes it.
struct TrimExhaustionEvidence {
  PressureRung rung = PressureRung::kNormal;  // must == kShed2
  bool admission_hold = false;
  bool pass_width_rung_applied = false;
  bool micro_batch_rung_applied = false;
  bool reclaim_attempted_this_episode = false;
  bool shed_attempted_since_shed2_entry = false;  // explicit input field
  std::uint64_t last_shed_freed_bytes = 0;        // < quantum, or...
  bool last_shed_no_sheddable = false;            // ...kNoSheddableKv
  bool shed_reevaluate_window_elapsed = false;
};

/// The session facts the decision prices. bytes_per_token is the
/// session's own stamped-dtype rate (KV-03 supplies it); trimmable is
/// the tokens above the working-set floor (W09 section 5).
struct TrimSessionView {
  std::uint64_t bytes_per_token = 0;
  std::uint64_t trimmable_tokens = 0;
};

enum class TrimStatus {
  kTrim,
  kRefusedNotLastResort,  // exhaustion evidence incomplete
  kRefusedNoSlot,         // actuation slot != kTrim
  kRefusedStaleSnapshot,
  kRefusedBelowMinimum,   // tokens_to_drop < min_trim_tokens (incl. 0)
  kRefusedWrongRung,      // rung != kShed2
};

struct TrimDecision {
  TrimStatus status = TrimStatus::kRefusedStaleSnapshot;
  std::uint64_t tokens_to_drop = 0;   // valid iff status == kTrim
  std::uint64_t overage_bytes = 0;    // max(0, usage - T), always reported
};

/// Decide (never execute) a trim size. Arithmetic (W10 4.3 / W09 3):
/// overage = max(0, usage_bytes - target_T_bytes); trim_bytes =
/// ceil(overage * trim_overage_num / trim_overage_den) -- W09's
/// ceil(overage/3) at the shipped 1/3; tokens = trim_bytes /
/// bytes_per_token (floor), capped at the session's trimmable tokens;
/// below min_trim_tokens refuses. At SHED_2 entry (usage 0.95*T) the
/// overage above T is 0 and the honest decision is 0 tokens refused
/// as below-minimum (W14 2.2) -- never a phantom trim.
[[nodiscard]] inline TrimDecision DecideTrim(
    const HeadroomSnapshot& snap, const TrimExhaustionEvidence& evidence,
    ActuationSlot slot, const TrimSessionView& session,
    const MemoryGovernorConfig& cfg,
    std::chrono::steady_clock::time_point now) noexcept {
  TrimDecision out;
  out.overage_bytes = snap.usage_bytes > snap.target_t_bytes
                          ? snap.usage_bytes - snap.target_t_bytes
                          : 0;
  const bool stale =
      snap.sequence == 0 ||
      now - snap.sampled_at > std::chrono::milliseconds(cfg.snapshot_stale_ms);
  if (stale) {
    out.status = TrimStatus::kRefusedStaleSnapshot;
    return out;
  }
  if (evidence.rung != PressureRung::kShed2) {
    out.status = TrimStatus::kRefusedWrongRung;
    return out;
  }
  if (slot != ActuationSlot::kTrim) {
    out.status = TrimStatus::kRefusedNoSlot;
    return out;
  }
  const bool shed_exhausted =
      evidence.shed_attempted_since_shed2_entry &&
      (evidence.last_shed_no_sheddable ||
       evidence.last_shed_freed_bytes < cfg.shed_quantum_bytes);
  if (!evidence.admission_hold || !evidence.pass_width_rung_applied ||
      !evidence.micro_batch_rung_applied ||
      !evidence.reclaim_attempted_this_episode || !shed_exhausted ||
      !evidence.shed_reevaluate_window_elapsed) {
    out.status = TrimStatus::kRefusedNotLastResort;
    return out;
  }
  if (session.bytes_per_token == 0) {
    out.status = TrimStatus::kRefusedBelowMinimum;
    return out;
  }
  const std::uint64_t num = cfg.trim_overage_num;
  const std::uint64_t den = cfg.trim_overage_den;
  const std::uint64_t trim_bytes =
      (out.overage_bytes * num + den - 1) / den;  // ceil, exact rational
  std::uint64_t tokens = trim_bytes / session.bytes_per_token;
  if (tokens > session.trimmable_tokens) tokens = session.trimmable_tokens;
  out.tokens_to_drop = tokens;
  if (tokens < cfg.min_trim_tokens) {
    out.status = TrimStatus::kRefusedBelowMinimum;
    return out;
  }
  out.status = TrimStatus::kTrim;
  return out;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_KV_TRIM_POLICY_HPP_
