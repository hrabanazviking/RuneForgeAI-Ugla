#ifndef GUFO_CLI_SERVE_KV_SCHEDULER_WIRING_HPP_
#define GUFO_CLI_SERVE_KV_SCHEDULER_WIRING_HPP_

// KV-08 scheduler wiring core (MC6 W19 section KV-08; W06 hook points;
// W10 section 3.2 slot rule; Gate 0 contract).
//
// This header is the turn-level state machine that connects the KV
// policies to the scheduler. It owns, on the scheduler thread:
//  - the latest governor publication, consumed through an injected
//    provider seam (GovernorSnapshotProvider). The live
//    PressureGovernor lives on the governor-wiring lineage
//    (yrsa/mc4-governor-wiring @ 91ec5db5), whose publication shape is
//    RungPublication + HeadroomSnapshot accessors; this seam carries
//    exactly that pair (snapshot + LadderOutput) so MC10 integration
//    is a composition (an adapter from the wiring branch's
//    pressure_publication()/Latest() accessors), not a rewrite. In
//    THIS lineage no live governor exists: a null provider, or a
//    provider reporting unavailable, means NO shed ever runs and no
//    new log lines appear -- behaviour is today's, bit-for-bit.
//  - the next_shed_eval steady_clock deadline (W06 section 2.3 road 1):
//    one optional check per turn, no clock/sysfs/HIP reads inside
//    work units (the caller supplies `now`, read once at the turn
//    head).
//  - the one-actuation-slot discipline (W10 3.2): cap change > shed;
//    a cap change NEVER coincides with a shed in the same turn; the
//    rung-entry turn is cap-only; shed is eligible only from the turn
//    AFTER a SHED_1/SHED_2 entry turn.
//  - staleness (W10 2.4): a snapshot older than snapshot_stale_ms
//    refuses shed (and, via KV-03's AdmissionDtype, dtype); the
//    event=governor_snapshot_stale line is emitted ONCE per episode.
//  - shed-attempt-since-SHED_2-entry bookkeeping: the
//    mem::ShedAttemptRecord KV-07's exhaustion evidence consumes.
//  - the admission-dtype-in-force publication seam KV-07 named: the
//    last dtype actually admitted (fed by the pool's ReserveState
//    stamp via NoteAdmissionDtype) is readable here for evidence
//    assembly; absent until the first governed admission.
//  - the pause-wait escalation seam (W10 4.2 exception; Gate 0's
//    arbiter answer for the pause-wait case): ONE shed step at
//    WATCH/NORMAL through the same shed execution path, gated by an
//    escalation token; the KV policy (the shedder's own rung/deadline
//    gates inside ShedOneStep) still decides, with the same refusal
//    semantics -- a non-executed step is a refusal, counted as one.
//
// NO trim execution exists here (Gate 0 ruling 8): this wiring may
// assemble KV-07 evidence inputs (shed record + dtype in force) but
// never invokes any trim execution, and nothing is named or logged
// as one. sched::Policy is NOT touched (stateless/const is
// load-bearing, W06 section 3.2).
//
// DECISION counters only: shed_steps / shed_bytes / shed_refusals
// count shedder DECISIONS and their measured primitive returns at
// this seam (the kv_trim_scaffolding precedent); they are not trim
// execution counters and no trim counter exists.

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/core/logging/logging.hpp"
#include "src/mem/kv_dtype_policy.hpp"
#include "src/mem/kv_trim_policy.hpp"
#include "src/mem/memory_governor_config.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::server {

/// One governor publication, in the wiring branch's shape: the frozen
/// HeadroomSnapshot plus the ladder's LadderOutput for the same
/// sequence. available=false is the honest "no live feed in this
/// lineage" state: consumers must treat it as no governor.
struct GovernorPublication {
  bool available = false;
  mem::HeadroomSnapshot snapshot;
  mem::LadderOutput ladder;
};

/// The injected provider seam (house injection-seam precedent, W12).
/// The scheduler test harness supplies synthetic publications; MC10
/// supplies the adapter over the governor-wiring branch's published
/// snapshot/rung accessors. Implementations must be cheap and must
/// not read the world: the governor refreshes on its own cadence.
class GovernorSnapshotProvider {
 public:
  virtual ~GovernorSnapshotProvider() = default;
  [[nodiscard]] virtual GovernorPublication Latest() = 0;
};

/// Outcome of one shed execution at the seam, shaped from KV-05/06's
/// ShedStepResult by the executor callback.
struct KvShedExecution {
  bool executed = false;  // false = the shedder refused (deadline/rung)
  std::uint64_t released_bytes = 0;
  bool no_sheddable = false;
  bool victims_exhausted = false;
};

using KvShedExecutor = std::function<KvShedExecution(
    mem::PressureRung rung, std::chrono::steady_clock::time_point now,
    bool pause_wait_escalation)>;

struct KvWiringCounters {
  std::uint64_t shed_steps = 0;     // executed steps (decisions granted)
  std::uint64_t shed_bytes = 0;     // sum of primitive returns
  std::uint64_t shed_refusals = 0;  // evaluated-but-refused attempts
};

enum class KvTurnAction { kInactive, kNone, kCapSlot, kShedExecuted, kShedRefused };

struct KvTurnResult {
  KvTurnAction action = KvTurnAction::kInactive;
  bool publication_forwarded = false;  // fresh snapshot reached the pool
  bool stale = false;
};

class KvSchedulerWiring {
 public:
  KvSchedulerWiring(mem::MemoryGovernorConfig config,
                    std::shared_ptr<GovernorSnapshotProvider> provider,
                    KvShedExecutor executor)
      : config_(config),
        provider_(std::move(provider)),
        executor_(std::move(executor)) {}

  [[nodiscard]] bool configured() const noexcept {
    return provider_ != nullptr && executor_ != nullptr;
  }

  /// Turn-head evaluation (W06 1.3 site 1): called once per scheduler
  /// turn beside ExtendDecodeState, and once per idle tick from the
  /// idle branch (the way down must not wait for load to return).
  /// `forward_publication` is invoked with each FRESH publication so
  /// the caller can publish it to the runner pool (KV-03's seam).
  KvTurnResult EvaluateTurn(
      std::chrono::steady_clock::time_point now,
      const std::function<void(const GovernorPublication&)>&
          forward_publication = {}) {
    KvTurnResult out;
    if (!configured()) return out;  // knob unset: today's behaviour
    out.action = KvTurnAction::kNone;
    const GovernorPublication pub = provider_->Latest();
    if (!pub.available) return out;  // no live feed in this lineage
    latest_ = pub;
    // Staleness (W10 2.4): stale => no shed; one stale event per episode.
    const bool stale =
        pub.snapshot.sequence == 0 ||
        now - pub.snapshot.sampled_at >
            std::chrono::milliseconds(config_.snapshot_stale_ms);
    out.stale = stale;
    if (stale) {
      if (!stale_episode_) {
        stale_episode_ = true;
        EmitStaleLine(pub, now);
      }
      return out;
    }
    if (stale_episode_) stale_episode_ = false;
    out.publication_forwarded = true;
    if (forward_publication) forward_publication(pub);
    const mem::PressureRung rung = pub.ladder.rung;
    const bool entry_turn = !has_rung_ || rung != prev_rung_;
    if (entry_turn) {
      has_rung_ = true;
      prev_rung_ = rung;
      if (rung == mem::PressureRung::kShed2) {
        // KV-07 evidence episode opens at SHED_2 entry: no shed has
        // been attempted since entry until one is recorded below.
        shed_attempt_since_shed2_entry_ = mem::ShedAttemptRecord{};
      }
    }
    // Cap-slot detection: the ladder's published caps/hold changed
    // with this publication -- that change owns this turn's slot.
    const bool cap_changed =
        !has_caps_ || pub.ladder.pass_width_cap != prev_pass_cap_ ||
        pub.ladder.micro_batch_cap != prev_micro_cap_ ||
        pub.ladder.admission_hold != prev_hold_;
    prev_pass_cap_ = pub.ladder.pass_width_cap;
    prev_micro_cap_ = pub.ladder.micro_batch_cap;
    prev_hold_ = pub.ladder.admission_hold;
    has_caps_ = true;
    if (entry_turn || cap_changed) {
      out.action = KvTurnAction::kCapSlot;  // shed never coincides
      return out;
    }
    if (rung != mem::PressureRung::kShed1 &&
        rung != mem::PressureRung::kShed2)
      return out;
    if (next_shed_eval_ && now < *next_shed_eval_) return out;
    return AttemptShed(now, rung, /*escalation=*/false, out);
  }

  /// Pause-wait escalation (W10 4.2 exception): a request paused past
  /// max_state_wait_ms requests ONE shed step at any rung through the
  /// same execution path. The token is this call itself; the shedder
  /// still decides (its deadline/rung gates live inside the executor's
  /// ShedOneStep in production; here the executor reports executed).
  /// Returns true iff a step executed. Refusal semantics are the
  /// shedder's own: stale snapshot or unavailable governor refuses.
  bool RequestEscalationShed(std::chrono::steady_clock::time_point now) {
    if (!configured() || !latest_) return false;
    const bool stale =
        latest_->snapshot.sequence == 0 ||
        now - latest_->snapshot.sampled_at >
            std::chrono::milliseconds(config_.snapshot_stale_ms);
    if (stale) {
      ++counters_.shed_refusals;
      return false;
    }
    KvTurnResult scratch;
    return AttemptShed(now, latest_->ladder.rung, /*escalation=*/true,
                       scratch)
               .action == KvTurnAction::kShedExecuted;
  }

  // ---- KV-07 producer seams -------------------------------------------
  /// The shed-attempt record since SHED_2 entry (feeds
  /// TrimEvidenceInputs.shed at evidence assembly).
  [[nodiscard]] const mem::ShedAttemptRecord&
  shed_attempt_since_shed2_entry() const noexcept {
    return shed_attempt_since_shed2_entry_;
  }
  /// Admission-dtype-in-force publication seam: the pool's admission
  /// path notes each dtype it actually stamps; evidence assembly
  /// reads the in-force value here. Null until the first governed
  /// admission -- unavailable, never a defaulted fp16 claim.
  void NoteAdmissionDtype(mem::KvDtype dtype) noexcept {
    dtype_in_force_ = dtype;
  }
  [[nodiscard]] const std::optional<mem::KvDtype>& dtype_in_force()
      const noexcept {
    return dtype_in_force_;
  }
  [[nodiscard]] const KvWiringCounters& counters() const noexcept {
    return counters_;
  }
  [[nodiscard]] const std::optional<std::chrono::steady_clock::time_point>&
  next_shed_eval() const noexcept {
    return next_shed_eval_;
  }
  [[nodiscard]] const std::vector<std::string>& log_lines() const noexcept {
    return log_lines_;
  }

 private:
  KvTurnResult AttemptShed(std::chrono::steady_clock::time_point now,
                           mem::PressureRung rung, bool escalation,
                           KvTurnResult out) {
    const KvShedExecution exec = executor_(rung, now, escalation);
    if (!exec.executed) {
      ++counters_.shed_refusals;
      out.action = KvTurnAction::kShedRefused;
      return out;
    }
    ++counters_.shed_steps;
    counters_.shed_bytes += exec.released_bytes;
    next_shed_eval_ = now + std::chrono::milliseconds(
                                config_.shed_reevaluate_ms);
    if (prev_rung_ == mem::PressureRung::kShed2 ||
        rung == mem::PressureRung::kShed2) {
      auto& rec = shed_attempt_since_shed2_entry_;
      rec.attempted = true;
      rec.freed_bytes += exec.released_bytes;
      rec.no_sheddable = exec.no_sheddable;
      rec.victims_exhausted = exec.victims_exhausted;
      if (latest_) {
        rec.snapshot_sequence = latest_->snapshot.sequence;
        rec.evaluated_at = now;
      }
    }
    out.action = KvTurnAction::kShedExecuted;
    return out;
  }
  void EmitStaleLine(const GovernorPublication& pub,
                     std::chrono::steady_clock::time_point now) {
    const auto age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            now - pub.snapshot.sampled_at)
                            .count();
    std::string line = "event=governor_snapshot_stale last_seq=" +
                       std::to_string(pub.snapshot.sequence) +
                       " age_ms=" + std::to_string(age_ms) +
                       " usage_series=memgetinfo_prospective";
    log_lines_.push_back(line);
    Logger::Info("memory", line);
  }

  mem::MemoryGovernorConfig config_;
  std::shared_ptr<GovernorSnapshotProvider> provider_;
  KvShedExecutor executor_;
  std::optional<GovernorPublication> latest_;
  bool has_rung_ = false;
  mem::PressureRung prev_rung_ = mem::PressureRung::kNormal;
  bool has_caps_ = false;
  std::optional<std::uint32_t> prev_pass_cap_, prev_micro_cap_;
  bool prev_hold_ = false;
  std::optional<std::chrono::steady_clock::time_point> next_shed_eval_;
  bool stale_episode_ = false;
  mem::ShedAttemptRecord shed_attempt_since_shed2_entry_;
  std::optional<mem::KvDtype> dtype_in_force_;
  KvWiringCounters counters_;
  std::vector<std::string> log_lines_;
};

}  // namespace gufo::server

#endif  // GUFO_CLI_SERVE_KV_SCHEDULER_WIRING_HPP_
