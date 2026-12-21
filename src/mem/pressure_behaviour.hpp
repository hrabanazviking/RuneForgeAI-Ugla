#ifndef GUFO_MEM_PRESSURE_BEHAVIOUR_HPP_
#define GUFO_MEM_PRESSURE_BEHAVIOUR_HPP_
// Pressure behaviour order (Strix memory stability study, slice D5,
// 2026-12-21). PURE staged state machine over the governor's rung:
// no world-reading, no rung re-evaluation (the LadderEvaluator alone
// decides rungs; this surface only maps a rung to the stage the
// engine must have reached and walks the stages in order).
//
// THE STUDY REQUIREMENT (Ugla dossier): "Lower prefill chunk size
// and concurrency before shedding key persistent allocations. Pause
// speculative draft work and prefix publications first when their
// expected latency benefit is smaller than movement cost." Read with
// the section 1 pressure ladder: Protect lowers new prefill batch and
// concurrency and pauses background work; Drain evicts idle caches
// and sheds -- shedding is a LATE response, never the first.
//
// THE ORDER IS THE CONTRACT, ENCODED AS STAGES. Stage 1 pauses
// speculative draft work and prefix publications. Stage 2 lowers
// prefill chunk size and concurrency. Stage 3 sheds / evicts
// persistent allocations. The stage is a single integer walked one
// step at a time: stage 3 is reachable only by passing through
// stages 1 and 2, so the state "shed persistent while speculation
// still runs" is INEXPRESSIBLE through this API -- there is no flag
// combination that produces it, because the action set is DERIVED
// from the stage, never stored per-action. Relaxing pressure unwinds
// in exact reverse: stage 3 releases first, stage 1 last, so
// speculation resumes only after shedding has ceased and throughput
// has been restored.
//
// RUNG -> STAGE (the ladder's own semantics): kNormal -> 0 (no
// responses), kWatch -> 1 (first/cheapest responses: pause
// speculation + prefix publications), kShed1 -> 2 (Protect: lower
// prefill chunk + concurrency), kShed2 -> 3 (Drain/Contain: shed
// persistent allocations). This surface never decides a rung and
// never re-evaluates one; the governor's published rung is the only
// input. Layering matches D1-D4: refusal/ordering only, above the
// allocation guard, which stays the last word.
#include <cstdint>
#include <string_view>
#include <vector>

#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

enum class PressureStage : std::uint32_t {
  kNone = 0,
  kSpeculationPaused = 1,
  kThroughputReduced = 2,
  kPersistentShed = 3
};

// The rung -> stage mapping (see header contract). Pure projection of
// the governor's published rung; NOT a rung evaluation.
[[nodiscard]] constexpr PressureStage TargetStageForRung(
    PressureRung rung) noexcept {
  switch (rung) {
    case PressureRung::kNormal:
      return PressureStage::kNone;
    case PressureRung::kWatch:
      return PressureStage::kSpeculationPaused;
    case PressureRung::kShed1:
      return PressureStage::kThroughputReduced;
    case PressureRung::kShed2:
      return PressureStage::kPersistentShed;
  }
  return PressureStage::kNone;
}

// One behaviour action, in engagement order within its stage.
enum class BehaviourAction {
  kPauseSpeculation,         // stage 1
  kPausePrefixPublications,  // stage 1
  kReducePrefillChunk,       // stage 2
  kReduceConcurrency,        // stage 2
  kShedPersistent            // stage 3
};
[[nodiscard]] constexpr std::string_view BehaviourActionName(
    BehaviourAction a) noexcept {
  switch (a) {
    case BehaviourAction::kPauseSpeculation:
      return "pause_speculation";
    case BehaviourAction::kPausePrefixPublications:
      return "pause_prefix_publications";
    case BehaviourAction::kReducePrefillChunk:
      return "reduce_prefill_chunk";
    case BehaviourAction::kReduceConcurrency:
      return "reduce_concurrency";
    case BehaviourAction::kShedPersistent:
      return "shed_persistent";
  }
  return "unknown";
}
// The exact reverse of an engagement action, applied on unwind.
enum class BehaviourRelease {
  kResumeSpeculation,
  kResumePrefixPublications,
  kRestorePrefillChunk,
  kRestoreConcurrency,
  kCeasePersistentShed
};
[[nodiscard]] constexpr std::string_view BehaviourReleaseName(
    BehaviourRelease r) noexcept {
  switch (r) {
    case BehaviourRelease::kResumeSpeculation:
      return "resume_speculation";
    case BehaviourRelease::kResumePrefixPublications:
      return "resume_prefix_publications";
    case BehaviourRelease::kRestorePrefillChunk:
      return "restore_prefill_chunk";
    case BehaviourRelease::kRestoreConcurrency:
      return "restore_concurrency";
    case BehaviourRelease::kCeasePersistentShed:
      return "cease_persistent_shed";
  }
  return "unknown";
}

// The action set in effect at the current stage, DERIVED from the
// stage (never stored): stage >= 1 sets the stage-1 flags, >= 2 the
// stage-2 flags, >= 3 the shed flag. shed_persistent therefore
// implies every earlier flag -- the forbidden combination cannot be
// represented.
struct BehaviourActions {
  bool pause_speculation = false;
  bool pause_prefix_publications = false;
  bool reduce_prefill_chunk = false;
  bool reduce_concurrency = false;
  bool shed_persistent = false;
};

struct BehaviourTransition {
  PressureStage from = PressureStage::kNone;
  PressureStage to = PressureStage::kNone;
  // Engagement actions in the order they must be applied (empty when
  // the transition moved down or not at all).
  std::vector<BehaviourAction> engaged;
  // Release actions in the order they must be applied: exact reverse
  // of engagement (empty when the transition moved up or not at all).
  std::vector<BehaviourRelease> released;
  [[nodiscard]] bool moved() const noexcept { return from != to; }
};

class PressureBehaviourOrder {
public:
  // Walk the stage one step at a time toward `target`, recording the
  // actions each step engages (up) or releases (down, in reverse).
  // A multi-stage jump engages every intermediate stage in order --
  // stage 3 is never reached without stages 1 and 2 having engaged.
  BehaviourTransition Engage(PressureStage target) noexcept {
    BehaviourTransition t;
    t.from = stage_;
    while (stage_ < target) {
      stage_ =
          static_cast<PressureStage>(static_cast<std::uint32_t>(stage_) + 1);
      AppendEngaged(stage_, t.engaged);
    }
    while (stage_ > target) {
      AppendReleased(stage_, t.released);
      stage_ =
          static_cast<PressureStage>(static_cast<std::uint32_t>(stage_) - 1);
    }
    t.to = stage_;
    return t;
  }
  [[nodiscard]] PressureStage stage() const noexcept { return stage_; }
  [[nodiscard]] BehaviourActions Actions() const noexcept {
    BehaviourActions a;
    const auto s = static_cast<std::uint32_t>(stage_);
    a.pause_speculation = s >= 1;
    a.pause_prefix_publications = s >= 1;
    a.reduce_prefill_chunk = s >= 2;
    a.reduce_concurrency = s >= 2;
    a.shed_persistent = s >= 3;
    return a;
  }
  // True only at stage 3 -- which by construction means stages 1 and
  // 2 are engaged. There is no other road to shedding.
  [[nodiscard]] bool CanShedPersistent() const noexcept {
    return stage_ == PressureStage::kPersistentShed;
  }

private:
  static void AppendEngaged(PressureStage entered,
                            std::vector<BehaviourAction>& out) {
    switch (entered) {
      case PressureStage::kSpeculationPaused:
        out.push_back(BehaviourAction::kPauseSpeculation);
        out.push_back(BehaviourAction::kPausePrefixPublications);
        break;
      case PressureStage::kThroughputReduced:
        out.push_back(BehaviourAction::kReducePrefillChunk);
        out.push_back(BehaviourAction::kReduceConcurrency);
        break;
      case PressureStage::kPersistentShed:
        out.push_back(BehaviourAction::kShedPersistent);
        break;
      case PressureStage::kNone:
        break;
    }
  }
  static void AppendReleased(PressureStage leaving,
                             std::vector<BehaviourRelease>& out) {
    // Reverse of AppendEngaged for the stage being left: the caller
    // walks stages downward, so releases come out in exact reverse
    // engagement order overall.
    switch (leaving) {
      case PressureStage::kPersistentShed:
        out.push_back(BehaviourRelease::kCeasePersistentShed);
        break;
      case PressureStage::kThroughputReduced:
        out.push_back(BehaviourRelease::kRestoreConcurrency);
        out.push_back(BehaviourRelease::kRestorePrefillChunk);
        break;
      case PressureStage::kSpeculationPaused:
        out.push_back(BehaviourRelease::kResumePrefixPublications);
        out.push_back(BehaviourRelease::kResumeSpeculation);
        break;
      case PressureStage::kNone:
        break;
    }
  }
  PressureStage stage_ = PressureStage::kNone;
};
}  // namespace gufo::mem
#endif  // GUFO_MEM_PRESSURE_BEHAVIOUR_HPP_
