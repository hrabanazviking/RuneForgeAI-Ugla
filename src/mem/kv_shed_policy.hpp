#ifndef GUFO_MEM_KV_SHED_POLICY_HPP_
#define GUFO_MEM_KV_SHED_POLICY_HPP_

// KV shed-step DECISION core (MC6 KV-02, W08 section 2.2 / W10 4.2).
// Pure decision over the frozen HeadroomSnapshot: may a shed step run
// now, and if so for exactly the configured fixed quantum? The victim
// walk itself is KV-05/KV-06 executor work; this header decides only.
//
// Shed-to-target is impossible BY CONSTRUCTION (W08 2.2 barriers):
// ShedContext has NO byte-target field, NO usage figure and NO deficit
// field -- a caller cannot express "shed until X" through it, and the
// decision's only byte output is the configured quantum itself.
//
// Tier vocabulary (Gate 0 ruling 8): Tier A (lossless tails) + Tier B
// (whole idle frontiers) ship in M4 v1; Tier C is a follow-on
// (window-offset program). Every decision therefore reports
// tier_c_available=false, rendered tier_c=unavailable by callers.

#include <chrono>
#include <cstdint>

#include "src/mem/memory_governor_config.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

/// The one actuation slot the scheduler grants per turn (W10 3.2.1).
enum class ActuationSlot { kCapChange, kShed, kTrim, kNone };

/// Everything a shed decision is allowed to know about why it was
/// called. Deliberately contains NO target (see header comment).
struct ShedContext {
  const HeadroomSnapshot* snapshot = nullptr;
  PressureRung rung = PressureRung::kNormal;
  ActuationSlot slot = ActuationSlot::kNone;
  // MC4 pause-wait escalation (W10 4.2's one named exception): a
  // request paused past max_state_wait_ms may request ONE shed step
  // at kWatch/kNormal through this flag. Minting discipline is the
  // caller's (KV-08 wires it to the governor's pause-wait path only);
  // this pure core only consumes the fact.
  bool pause_wait_escalation = false;
  std::chrono::steady_clock::time_point now{};
  // Re-evaluation gate state (caller-owned bookkeeping): when the last
  // shed step ran. has_last_step=false means no step has run yet.
  bool has_last_step = false;
  std::chrono::steady_clock::time_point last_step_at{};
  // Bytes above the working-set floor that a victim walk could free
  // (the floor computation itself is the executor's, W08 section 6).
  // Zero is the decision-level floor refusal: kNoSheddableKv.
  std::uint64_t sheddable_above_floor_bytes = 0;
};

enum class ShedStatus {
  kShed,                    // step approved for exactly quantum_bytes
  kRefusedWrongRung,        // rung not in {kShed1, kShed2}, no token
  kRefusedTooSoon,          // < shed_reevaluate_ms since the last step
  kRefusedNoSlot,           // actuation slot != kShed
  kRefusedStaleSnapshot,    // stale / never-refreshed snapshot (F6)
  kNoSheddableKv,           // nothing above the working-set floor
};

struct ShedDecision {
  ShedStatus status = ShedStatus::kRefusedStaleSnapshot;
  // Valid iff status == kShed: exactly cfg.shed_quantum_bytes. A partial
  // final step (victims exhausted below the quantum) is the executor's
  // measured outcome, never a decision input (W08 2.1 / W12 2.2 case 7).
  std::uint64_t quantum_bytes = 0;
  std::uint64_t snapshot_seq = 0;  // F6: the snapshot this decision read
  bool tier_c_available = false;   // Gate 0: tier_c=unavailable in v1
};

/// Decide one shed step. Refusals are values; no state is touched.
[[nodiscard]] inline ShedDecision ShedStep(const ShedContext& ctx,
                                           const MemoryGovernorConfig& cfg) noexcept {
  ShedDecision out;
  if (ctx.snapshot == nullptr) return out;
  out.snapshot_seq = ctx.snapshot->sequence;
  const bool stale =
      ctx.snapshot->sequence == 0 ||
      ctx.now - ctx.snapshot->sampled_at >
          std::chrono::milliseconds(cfg.snapshot_stale_ms);
  if (stale) {
    out.status = ShedStatus::kRefusedStaleSnapshot;
    return out;
  }
  const bool rung_ok = ctx.rung == PressureRung::kShed1 ||
                       ctx.rung == PressureRung::kShed2;
  if (!rung_ok && !ctx.pause_wait_escalation) {
    out.status = ShedStatus::kRefusedWrongRung;
    return out;
  }
  if (ctx.slot != ActuationSlot::kShed) {
    out.status = ShedStatus::kRefusedNoSlot;
    return out;
  }
  if (ctx.has_last_step &&
      ctx.now - ctx.last_step_at <
          std::chrono::milliseconds(cfg.shed_reevaluate_ms)) {
    out.status = ShedStatus::kRefusedTooSoon;
    return out;
  }
  if (ctx.sheddable_above_floor_bytes == 0) {
    out.status = ShedStatus::kNoSheddableKv;
    return out;
  }
  out.status = ShedStatus::kShed;
  out.quantum_bytes = cfg.shed_quantum_bytes;
  return out;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_KV_SHED_POLICY_HPP_
