#ifndef GUFO_CLI_SERVE_KV_TRIM_SCAFFOLDING_HPP_
#define GUFO_CLI_SERVE_KV_TRIM_SCAFFOLDING_HPP_

// Trim DECISION visibility scaffolding (MC6 KV-07; Gate 0 ruling 8).
//
// There is NO trim rung in M4 v1 and this header executes nothing: it
// defines the event shape a future WO-program trim rung inherits, and
// emits it for DECISIONS (grants and refusals) produced by the pure
// decision core in src/mem/kv_trim_policy.hpp, so the never-silent
// contract is proven now, before any execution exists.
//
// Naming law for this slice: the event is event=kv_trim_decision -- a
// decision record. No line, counter, or field here may claim an
// executed trim: every line carries executed=0, and the caller-notice
// state is recorded as the GAP it is (notice_state=no_channel), never
// as sent. No client-facing channel for a caller notice exists on
// this tree (MC6 W16 F7 / W18 G5, unclaimed), so a sent claim would
// be false by construction.

#include <cstdint>
#include <string>
#include <vector>

#include "src/core/logging/logging.hpp"
#include "src/mem/kv_trim_policy.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::server {

/// Identity + context for one decision event. session/request are the
/// at-risk request the decision was about (W09 5.3: the victim is the
/// request that was about to be preempted; the scaffolding records
/// that identity without choosing or touching any session).
struct TrimDecisionContext {
  std::uint64_t session_id = 0;
  std::uint64_t request_id = 0;
  std::uint64_t pinned_tokens = 0;
  const char* reason = "none";  // pause_bound_exceeded |
                                // all_paused_deadlock | none
};

[[nodiscard]] inline const char* TrimStatusName(mem::TrimStatus s) noexcept {
  switch (s) {
    case mem::TrimStatus::kTrim: return "granted";
    case mem::TrimStatus::kRefusedNotLastResort: return "not_last_resort";
    case mem::TrimStatus::kRefusedNoSlot: return "no_slot";
    case mem::TrimStatus::kRefusedStaleSnapshot: return "stale_snapshot";
    case mem::TrimStatus::kRefusedBelowMinimum: return "below_minimum";
    case mem::TrimStatus::kRefusedWrongRung: return "wrong_rung";
    case mem::TrimStatus::kRefusedAtWorkingSetFloor:
      return "at_working_set_floor";
    case mem::TrimStatus::kRefusedNeedsFreshSnapshot:
      return "needs_fresh_snapshot";
  }
  return "unknown";
}

/// Emits exactly one event=kv_trim_decision line per decision or
/// refusal, on the house "memory" component, and keeps the lines for
/// inspection (the kv_shed pattern). Counters sit beside the line so a
/// test can prove the fail-if-silent gate: decisions_made must equal
/// lines emitted, always.
class TrimDecisionEmitter {
 public:
  const std::string& Emit(const mem::HeadroomSnapshot& snap,
                          const mem::TrimDecision& decision,
                          const TrimDecisionContext& ctx) {
    const bool granted = decision.status == mem::TrimStatus::kTrim;
    std::string line =
        "event=kv_trim_decision executed=0" +
        std::string(" decision=") + (granted ? "granted" : "refused") +
        " refusal=" +
        std::string(granted ? "none" : TrimStatusName(decision.status)) +
        " session=" + std::to_string(ctx.session_id) +
        " request=" + std::to_string(ctx.request_id) +
        " rung=shed_2" +
        " used_bytes=" + std::to_string(snap.usage_bytes) +
        " target_t_bytes=" + std::to_string(snap.target_t_bytes) +
        " overage_bytes=" + std::to_string(decision.overage_bytes) +
        " quantum_bytes=" + std::to_string(decision.quantum_bytes) +
        " tokens_to_drop=" + std::to_string(decision.tokens_to_drop) +
        " pinned_tokens=" + std::to_string(ctx.pinned_tokens) +
        " floor_tokens=" + std::to_string(decision.floor_tokens) +
        " snapshot_seq=" + std::to_string(snap.sequence) +
        " reason=" + std::string(ctx.reason) +
        // The caller-notice GAP, recorded as a gap (F7/G5): no client
        // channel exists, so the state is no_channel -- never sent.
        " notice_state=no_channel" +
        " usage_series=memgetinfo_prospective";
    log_lines_.push_back(line);
    ++decisions_made_;
    if (!granted) ++refusals_;
    Logger::Info("memory", log_lines_.back());
    return log_lines_.back();
  }

  [[nodiscard]] const std::vector<std::string>& log_lines() const noexcept {
    return log_lines_;
  }
  [[nodiscard]] std::uint64_t decisions_made() const noexcept {
    return decisions_made_;
  }
  [[nodiscard]] std::uint64_t refusals() const noexcept { return refusals_; }
  // Fail-if-silent gate: true iff every decision this emitter was
  // asked to record produced exactly one line. A caller that decided
  // without emitting has lines < decisions at ITS gate, not here.
  [[nodiscard]] bool AllDecisionsVisible() const noexcept {
    return log_lines_.size() == decisions_made_;
  }

 private:
  std::vector<std::string> log_lines_;
  std::uint64_t decisions_made_ = 0;
  std::uint64_t refusals_ = 0;
};

}  // namespace gufo::server

#endif  // GUFO_CLI_SERVE_KV_TRIM_SCAFFOLDING_HPP_
