#ifndef GUFO_MEM_KV_TRIM_POLICY_HPP_
#define GUFO_MEM_KV_TRIM_POLICY_HPP_

// Context-trim DECISION scaffolding (MC6 KV-02 core, extended by KV-07):
// the W09 exhaustion-evidence assembly, the pure would-be trim decision,
// and the working-set floor -- DECISIONS ONLY, never executed.
//
// Gate 0 ruling 8, binding: there is NO TRIM RUNG IN M4 v1. Nothing in
// this header executes anything, drops anything, or is named or logged
// as an executed trim. The true trim rung is deferred to the
// window-offset follow-on program (WO), which inherits this proven
// evidence + visibility contract. The visibility event shape lives in
// src/cli/serve/kv_trim_scaffolding.hpp.
//
// Honesty rule (W09 section 2): unknown never defaults to "exhausted".
// Every evidence condition carries an explicit availability flag; a
// condition whose producer does not exist on this tree yet is carried
// as available=false and BLOCKS the decision (kRefusedNotLastResort).
// The missing producers are named in the KV-07 slice record
// (hidden_files/mc4r/H-kv07-trim-scaffolding.md), not papered over here.

#include <algorithm>
#include <chrono>
#include <cstdint>

#include "src/mem/kv_dtype_policy.hpp"  // KvDtype (admission dtype in force)
#include "src/mem/kv_shed_policy.hpp"   // ActuationSlot
#include "src/mem/memory_governor_config.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

/// A ReclaimState attempt as the trim evidence consumes it (W09 2d):
/// attempted at least once this episode, and it under-delivered
/// (freed < requested) or the estimator now reports nothing
/// reclaimable. No episode record of this shape is published on this
/// tree yet -- callers without one leave the pointer null and the
/// assembled evidence marks reclaim unavailable.
struct ReclaimAttemptRecord {
  bool attempted = false;
  std::uint64_t requested_bytes = 0;
  std::uint64_t freed_bytes = 0;
  std::uint64_t reclaimable_bytes_now = 0;
};

/// A fixed shed step's attempt record (W09 2e), shaped to be filled
/// from KV-05/KV-06's KvShedder ShedStepResult by the scheduler seam
/// (KV-08): attempted, exact bytes freed, whether the step found
/// nothing sheddable, and whether victims are exhausted.
/// snapshot_sequence / evaluated_at anchor the freshness rule: the
/// deciding snapshot must be NEWER than this attempt.
struct ShedAttemptRecord {
  bool attempted = false;
  std::uint64_t freed_bytes = 0;
  bool no_sheddable = false;       // step returned kNoSheddableKv shape
  bool victims_exhausted = false;  // no victim above its floor remains
  std::uint64_t snapshot_sequence = 0;
  std::chrono::steady_clock::time_point evaluated_at{};
};

/// Inputs to the evidence assembly. Every pointer may be null; null
/// means the producer does not exist / did not publish, and the
/// corresponding condition assembles as UNAVAILABLE (never true).
struct TrimEvidenceInputs {
  const HeadroomSnapshot* snapshot = nullptr;
  // MC5's ladder publication (caps + hold read from it, never inferred
  // from usage or elapsed time -- W09 2c).
  const LadderOutput* ladder = nullptr;
  const ReclaimAttemptRecord* reclaim = nullptr;
  const ShedAttemptRecord* shed = nullptr;
  // MC4 bounded pause-wait / scheduler all-paused branch facts.
  const bool* pause_bound_exceeded = nullptr;
  const bool* all_paused_deadlock_imminent = nullptr;
  // Admission dtype currently in force (KV-03 stamps it per admission;
  // a published in-force value is supplied here when a caller has one).
  const KvDtype* admission_dtype_in_force = nullptr;
  // Whether the shed re-evaluate window has elapsed since the last
  // shed evaluation (caller-owned clock fact, W09 section 2 gate).
  const bool* shed_reevaluate_window_elapsed = nullptr;
};

/// W09 section 2 exhaustion evidence, fully assembled. All conditions
/// must hold AND be available for a decision to be granted; any false
/// or unavailable condition refuses kRefusedNotLastResort.
struct TrimExhaustionEvidence {
  PressureRung rung = PressureRung::kNormal;  // must == kShed2
  bool rung_available = false;
  bool admission_hold = false;
  // (b) pause-wait relief is the thing asking: one of these must hold.
  bool pause_bound_available = false;
  bool pause_bound_exceeded = false;
  bool all_paused_deadlock_imminent = false;
  // (c) MC5 halvings, read from the ladder publication only.
  bool ladder_publication_available = false;
  bool pass_width_rung_applied = false;
  bool micro_batch_rung_applied = false;
  // (d) ReclaimState attempted and under-delivered (or nothing left).
  bool reclaim_available = false;
  bool reclaim_attempted_this_episode = false;
  bool reclaim_under_delivered = false;
  std::uint64_t reclaimable_bytes_now = 0;
  // (e) >= 1 fixed shed step evaluated, victims exhausted.
  bool shed_record_available = false;
  bool shed_attempted_since_shed2_entry = false;
  std::uint64_t last_shed_freed_bytes = 0;
  bool last_shed_no_sheddable = false;
  bool shed_victims_exhausted = false;
  bool shed_reevaluate_window_elapsed = false;
  // (f) Admission dtype in force == q4_0 (admission-only lever, W09 2f).
  bool admission_dtype_available = false;
  KvDtype admission_dtype_in_force = KvDtype::kFp16;
  // (g) Fresh post-shed snapshot: newer than the last shed attempt.
  bool fresh_snapshot_available = false;
  bool snapshot_after_last_shed = false;
};

/// Assemble the evidence from the producers that exist. Pure: reads
/// the inputs, writes nothing. A null producer leaves its conditions
/// unavailable; this function never invents a true value.
[[nodiscard]] inline TrimExhaustionEvidence AssembleTrimExhaustionEvidence(
    const TrimEvidenceInputs& in) noexcept {
  TrimExhaustionEvidence e;
  if (in.ladder != nullptr) {
    e.ladder_publication_available = true;
    e.rung_available = true;
    e.rung = in.ladder->rung;
    e.admission_hold = in.ladder->admission_hold;
    // "Applied" = the SHED_2 caps are in force in the publication:
    // both caps carry values at kShed2 (they are applied once per
    // upward entry, floors included -- W09 2c). Read, never inferred.
    e.pass_width_rung_applied =
        in.ladder->rung == PressureRung::kShed2 &&
        in.ladder->pass_width_cap.has_value();
    e.micro_batch_rung_applied =
        in.ladder->rung == PressureRung::kShed2 &&
        in.ladder->micro_batch_cap.has_value();
  }
  if (in.pause_bound_exceeded != nullptr ||
      in.all_paused_deadlock_imminent != nullptr) {
    e.pause_bound_available = true;
    e.pause_bound_exceeded =
        in.pause_bound_exceeded != nullptr && *in.pause_bound_exceeded;
    e.all_paused_deadlock_imminent =
        in.all_paused_deadlock_imminent != nullptr &&
        *in.all_paused_deadlock_imminent;
  }
  if (in.reclaim != nullptr) {
    e.reclaim_available = true;
    e.reclaim_attempted_this_episode = in.reclaim->attempted;
    e.reclaim_under_delivered =
        in.reclaim->attempted &&
        (in.reclaim->freed_bytes < in.reclaim->requested_bytes ||
         in.reclaim->reclaimable_bytes_now == 0);
    e.reclaimable_bytes_now = in.reclaim->reclaimable_bytes_now;
  }
  if (in.shed != nullptr) {
    e.shed_record_available = true;
    e.shed_attempted_since_shed2_entry = in.shed->attempted;
    e.last_shed_freed_bytes = in.shed->freed_bytes;
    e.last_shed_no_sheddable = in.shed->no_sheddable;
    e.shed_victims_exhausted = in.shed->victims_exhausted;
  }
  if (in.shed_reevaluate_window_elapsed != nullptr)
    e.shed_reevaluate_window_elapsed = *in.shed_reevaluate_window_elapsed;
  if (in.admission_dtype_in_force != nullptr) {
    e.admission_dtype_available = true;
    e.admission_dtype_in_force = *in.admission_dtype_in_force;
  }
  if (in.snapshot != nullptr && in.shed != nullptr) {
    e.fresh_snapshot_available = true;
    e.snapshot_after_last_shed =
        in.snapshot->sequence > in.shed->snapshot_sequence &&
        !(in.snapshot->sampled_at < in.shed->evaluated_at);
  }
  return e;
}

/// The session facts the decision prices (W09 sections 3 and 5).
/// bytes_per_token is the session's own stamped-dtype rate (KV-03
/// supplies it). When position_tokens > 0 the floor is computed from
/// the token fields and the effective trimmable count is derived;
/// position_tokens == 0 is the legacy decision-only view where the
/// caller supplies trimmable_tokens directly (unit fixtures).
struct TrimSessionView {
  std::uint64_t bytes_per_token = 0;
  std::uint64_t trimmable_tokens = 0;  // legacy view; see above
  std::uint64_t pinned_tokens = 0;     // [0, pinned) never counted
  std::uint64_t position_tokens = 0;   // live frontier; 0 = legacy view
  std::uint64_t current_turn_tokens = 0;
  std::uint64_t uncheckpointed_tail_tokens = 0;
  std::uint64_t need_tokens = 0;  // account->need_tokens()
};

/// Working-set floor (W09 5.1): pinned + max(current turn,
/// uncheckpointed tail, configured minimum suffix), and always at
/// least the account's need_tokens(). The floor outranks the quantum.
[[nodiscard]] inline std::uint64_t TrimFloorTokens(
    const TrimSessionView& s, const MemoryGovernorConfig& cfg) noexcept {
  const std::uint64_t working = std::max({
      s.current_turn_tokens, s.uncheckpointed_tail_tokens,
      static_cast<std::uint64_t>(cfg.working_set_min_tokens)});
  return std::max(s.pinned_tokens + working, s.need_tokens);
}

enum class TrimStatus {
  kTrim,                         // decision granted (value only)
  kRefusedNotLastResort,         // evidence false OR unavailable
  kRefusedNoSlot,                // actuation slot != kTrim
  kRefusedStaleSnapshot,
  kRefusedBelowMinimum,          // tokens_to_drop < min_trim_tokens
  kRefusedWrongRung,             // rung != kShed2
  kRefusedAtWorkingSetFloor,     // floor leaves nothing to decide over
  kRefusedNeedsFreshSnapshot,    // no-loop: this evidence set was used
};

struct TrimDecision {
  TrimStatus status = TrimStatus::kRefusedStaleSnapshot;
  std::uint64_t tokens_to_drop = 0;   // valid iff status == kTrim
  std::uint64_t overage_bytes = 0;    // max(0, usage - T), always reported
  std::uint64_t quantum_bytes = 0;    // ceil(overage * num / den), once
  std::uint64_t floor_tokens = 0;     // W09 5.1 floor for the session
  std::uint64_t trimmable_tokens = 0;  // effective, after the floor
};

/// Decide (never execute) a would-be trim size. Arithmetic (W09 3):
/// overage = max(0, usage_bytes - target_T_bytes) from the SAME fresh
/// snapshot that satisfied the evidence; quantum_bytes =
/// ceil(overage * trim_overage_num / trim_overage_den) computed ONCE
/// (exact rational from config; 1/3 as shipped); tokens =
/// quantum_bytes / bytes_per_token (floor), CLAMPED at the session's
/// trimmable tokens -- the floor outranks the quantum -- and a session
/// at its floor refuses kRefusedAtWorkingSetFloor. At SHED_2 entry
/// (usage 0.95*T) the overage above T is 0, the quantum is honestly
/// ZERO, and the decision refuses below-minimum (W14 2.2).
[[nodiscard]] inline TrimDecision DecideTrim(
    const HeadroomSnapshot& snap, const TrimExhaustionEvidence& evidence,
    ActuationSlot slot, const TrimSessionView& session,
    const MemoryGovernorConfig& cfg,
    std::chrono::steady_clock::time_point now) noexcept {
  TrimDecision out;
  out.overage_bytes = snap.usage_bytes > snap.target_t_bytes
                          ? snap.usage_bytes - snap.target_t_bytes
                          : 0;
  out.floor_tokens = TrimFloorTokens(session, cfg);
  out.trimmable_tokens = session.trimmable_tokens;
  if (session.position_tokens > 0) {
    out.trimmable_tokens =
        session.position_tokens > out.floor_tokens
            ? session.position_tokens - out.floor_tokens
            : 0;
  }
  const std::uint64_t num = cfg.trim_overage_num;
  const std::uint64_t den = cfg.trim_overage_den;
  out.quantum_bytes =
      den == 0 ? 0 : (out.overage_bytes * num + den - 1) / den;
  const bool stale =
      snap.sequence == 0 ||
      now - snap.sampled_at > std::chrono::milliseconds(cfg.snapshot_stale_ms);
  if (stale) {
    out.status = TrimStatus::kRefusedStaleSnapshot;
    return out;
  }
  if (!evidence.rung_available) {
    out.status = TrimStatus::kRefusedNotLastResort;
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
      evidence.shed_record_available &&
      evidence.shed_attempted_since_shed2_entry &&
      (evidence.last_shed_no_sheddable ||
       evidence.last_shed_freed_bytes < cfg.shed_quantum_bytes) &&
      evidence.shed_victims_exhausted &&
      evidence.shed_reevaluate_window_elapsed;
  const bool reclaim_exhausted =
      evidence.reclaim_available && evidence.reclaim_attempted_this_episode &&
      evidence.reclaim_under_delivered;
  const bool pause_relief_asked =
      evidence.pause_bound_available &&
      (evidence.pause_bound_exceeded ||
       evidence.all_paused_deadlock_imminent);
  const bool halvings_applied = evidence.ladder_publication_available &&
                                evidence.pass_width_rung_applied &&
                                evidence.micro_batch_rung_applied;
  const bool dtype_fully_pulled = evidence.admission_dtype_available &&
                                  evidence.admission_dtype_in_force ==
                                      KvDtype::kQ4_0;
  const bool fresh_after_shed = evidence.fresh_snapshot_available &&
                                evidence.snapshot_after_last_shed;
  if (!evidence.admission_hold || !pause_relief_asked || !halvings_applied ||
      !reclaim_exhausted || !shed_exhausted || !dtype_fully_pulled ||
      !fresh_after_shed) {
    out.status = TrimStatus::kRefusedNotLastResort;
    return out;
  }
  if (session.position_tokens > 0 && out.trimmable_tokens == 0) {
    out.status = TrimStatus::kRefusedAtWorkingSetFloor;
    return out;
  }
  if (session.bytes_per_token == 0) {
    out.status = TrimStatus::kRefusedBelowMinimum;
    return out;
  }
  std::uint64_t tokens = out.quantum_bytes / session.bytes_per_token;
  if (tokens > out.trimmable_tokens) tokens = out.trimmable_tokens;
  out.tokens_to_drop = tokens;
  if (tokens < cfg.min_trim_tokens) {
    out.status = TrimStatus::kRefusedBelowMinimum;
    return out;
  }
  out.status = TrimStatus::kTrim;
  return out;
}

/// No-loop gate (W09 3): one decision per evidence set. A second
/// decision over the SAME snapshot sequence refuses
/// kRefusedNeedsFreshSnapshot; a further decision needs a NEW
/// snapshot (higher sequence) and a full re-evaluation from scratch.
struct TrimDecisionGate {
  bool has_decision = false;
  std::uint64_t snapshot_sequence = 0;
};

[[nodiscard]] inline TrimDecision DecideTrimOnce(
    TrimDecisionGate& gate, const HeadroomSnapshot& snap,
    const TrimExhaustionEvidence& evidence, ActuationSlot slot,
    const TrimSessionView& session, const MemoryGovernorConfig& cfg,
    std::chrono::steady_clock::time_point now) noexcept {
  if (gate.has_decision && gate.snapshot_sequence == snap.sequence &&
      snap.sequence != 0) {
    TrimDecision out;
    out.overage_bytes = snap.usage_bytes > snap.target_t_bytes
                            ? snap.usage_bytes - snap.target_t_bytes
                            : 0;
    out.floor_tokens = TrimFloorTokens(session, cfg);
    out.status = TrimStatus::kRefusedNeedsFreshSnapshot;
    return out;
  }
  TrimDecision out = DecideTrim(snap, evidence, slot, session, cfg, now);
  if (out.status != TrimStatus::kRefusedStaleSnapshot) {
    gate.has_decision = true;
    gate.snapshot_sequence = snap.sequence;
  }
  return out;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_KV_TRIM_POLICY_HPP_
