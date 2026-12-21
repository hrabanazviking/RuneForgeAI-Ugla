#ifndef GUFO_CLI_SERVE_KV_SHED_HPP_
#define GUFO_CLI_SERVE_KV_SHED_HPP_

// Fixed-step KV shedder (MC6 KV-05/KV-06, design W08; Gate 0 contract).
//
// A shed step releases ONE fixed quantum of KV state and then stops,
// unconditionally. Shed-to-target is impossible BY CONSTRUCTION:
// ShedEvaluation carries a rung and a timestamp ONLY -- no byte target,
// no usage figure, no deficit field exists anywhere in this header, and
// the step's only loop terminates on released >= quantum or victim
// exhaustion. The shedder NEVER calls ComponentTextCache::ReclaimState
// (that entry point is shed-to-target; its admission/decode-failure
// callers are unchanged), NEVER calls Uncharge/TryCharge/SetPromiseCap
// (INV-LEDGER-1: byte returns happen only inside TrimTo's Recharge),
// and NEVER calls TrimTo(N) with N below a live session's frontier
// (INV-TRIM-1: that is trim, and there is NO trim rung in M4 v1).
//
// Tier A (KV-05): lossless tails -- per victim, oldest first,
// TrimTo(max(need_tokens, observed_written_tokens)), ReclaimState
// phase 1 verbatim. Zero state loss; busy and idle sessions eligible.
// Tier B (KV-06): whole idle frontiers, added to the same walk.
// F6b (Survey C section 3, 2026-12-21): a step also carries a wall-time
// gate on its own eval_ms. W08's remedy for the scheduler-stall concern
// (a step's device-wide unmap wait can stall the scheduler thread) was
// to log the duration and set no bound; this slice sets the bound. The
// design records name NO number for it: the threshold is 5000 ms,
// chosen because W08 section 2.4's contract is that a shed step lands
// within one 5 s re-evaluation window -- a step whose own evaluation
// exceeds 5000 ms has consumed more than a full window. Over the gate
// the step still completes (no policy change); exactly one extra Warn
// line, event=kv_shed_eval_slow, is emitted after the step line. The
// existing event=kv_shed line is unchanged.
//
// Tier C does not exist in v1: every step line carries
// tiers=...,c=unavailable and tier_c=unavailable (Gate 0 ruling 8).
// Within-session oldest-first and in-place suffix preservation are NOT
// realised by tiers A+B (W08 section 5.2): session granularity only.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/core/logging/logging.hpp"
#include "src/mem/account.hpp"
#include "src/mem/ledger.hpp"
#include "src/mem/memory_governor_config.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::server {

/// Everything a step is allowed to know about why it was called.
/// Deliberately NO byte target, NO usage figure, NO deficit field.
struct ShedEvaluation {
  mem::PressureRung rung = mem::PressureRung::kNormal;
  std::chrono::steady_clock::time_point evaluated_at{};
};

enum class ShedOutcome {
  kShed,              // released > 0 bytes
  kNothingSheddable,  // victims existed, all refused by the floor
  kNoVictims,         // no eligible session state at all
};

/// One victim as presented by a ShedVictimSource (ComponentTextCache in
/// production, a fake in tests). The shedder owns no cache state.
struct ShedVictim {
  // Admission order key: the creating request's ScheduledRequest::id.
  // Cache entries do not carry it today (W08 section 3.1 named gap):
  // has_admission_id=false marks the entry unstamped, and the walk then
  // uses the source's ColdRank order with order=coldrank_fallback in
  // the step line -- visible, never silent.
  std::uint64_t admission_id = 0;
  bool has_admission_id = false;
  std::shared_ptr<mem::StateAccount> account;
  // The session's written frontier (ObservedWrites.tokens in the cache).
  std::size_t observed_written_tokens = 0;
  bool busy = false;           // in-flight GPU work touches its regions
  bool keep_excluded = false;  // frontier an in-flight admission continues
  // Tier B (KV-06) fields:
  bool write_in_flight = false;  // disk write still reads the frontier:
                                 // deferred inside write_wait, not dropped
  std::size_t pinned_tokens = 0;  // KV-04 stamp on the account
  bool prompt_retained = false;   // prompt (incl. system segment) is
                                  // retained for re-prefill (INV-PIN-2)
  bool checkpoint_covers_pinned = false;  // a checkpoint covers
                                          // [0, pinned_tokens)
  // Tier B release primitive, supplied by the victim source: re-drives
  // ReclaimState phase 2 for this one frontier (slot reassignment
  // preserving checkpoint-borrowed rows, then TrimTo(0)) and returns
  // the exact bytes released. F2 guard (MC6 W16): the implementation
  // MUST keep ReclaimState's borrowed-row copy-out ordering explicit
  // -- the slot is acquired (borrowed rows copied out) BEFORE
  // TrimTo(0); the turn head is not a blanket quiesce, because
  // restore/capture side-stream readers exist. The shed-to-target
  // entry point ReclaimState(bytes, ...) is never called.
  std::function<std::size_t()> release_frontier;
};

struct ShedStepResult {
  bool executed = false;  // false: deadline guard / wrong rung / disabled
  ShedOutcome outcome = ShedOutcome::kNoVictims;
  std::size_t released_bytes = 0;  // exact sum of primitive returns
  std::size_t victims_touched = 0;
  std::uint64_t first_victim_id = 0;
  bool overshot_quantum = false;
  bool eval_over_gate = false;  // F6b: eval_ms exceeded the wall-time gate
  std::size_t tier_a_bytes = 0;
  std::size_t tier_b_bytes = 0;
  std::size_t refused_floor = 0;
  std::size_t deferred = 0;
  std::string pinned_via = "n/a";  // reprefill | checkpoint | n/a
  std::string ledger_check;  // ok | mismatch | skipped_concurrent
  bool order_coldrank_fallback = false;
};

// F6b default wall-time gate for one shed step's evaluation, in ms.
// NOT a MemoryGovernorConfig knob: no governor config surface exists
// for it and this slice adds none (see the header note for its source).
inline constexpr double kShedEvalMsGateDefaultMs = 5000.0;

struct ShedConfig {
  std::size_t quantum_bytes = 0;  // from MemoryGovernorConfig, never a literal
  std::chrono::milliseconds reeval_interval{0};
  double eval_ms_gate_ms = kShedEvalMsGateDefaultMs;  // F6b
};

[[nodiscard]] inline ShedConfig ShedConfigFrom(
    const mem::MemoryGovernorConfig& cfg) noexcept {
  return ShedConfig{cfg.shed_quantum_bytes,
                    std::chrono::milliseconds(cfg.shed_reevaluate_ms)};
}

class KvShedder {
 public:
  explicit KvShedder(ShedConfig config) noexcept : config_(config) {}

  [[nodiscard]] std::chrono::steady_clock::time_point NextEvaluation()
      const noexcept {
    return next_evaluation_;
  }
  [[nodiscard]] bool disabled() const noexcept { return disabled_; }
  // F6b gate predicate: strictly over the threshold escalates; a step
  // landing exactly on the threshold does not.
  [[nodiscard]] static bool EvalMsExceedsGate(double eval_ms,
                                              double gate_ms) noexcept {
    return eval_ms > gate_ms;
  }
  // Test/inspection surface: the exact lines this shedder emitted.
  [[nodiscard]] const std::vector<std::string>& log_lines() const noexcept {
    return log_lines_;
  }
  // The cache seam reports whether admission activity on other threads
  // moved the ledger during the walk (W08 section 7.4): when set and
  // true, the per-step ledger check is skipped_concurrent.
  void SetConcurrentActivityProbe(std::function<bool()> probe) {
    concurrent_probe_ = std::move(probe);
  }

  // Releases at most one quantum, then returns. A call before
  // NextEvaluation() is a no-op too-soon outcome: it logs NOTHING and
  // is not a step (W08 section 2.2 barrier 3).
  ShedStepResult ShedOneStep(const ShedEvaluation& eval,
                             std::vector<ShedVictim> victims) {
    ShedStepResult result;
    if (disabled_ || eval.evaluated_at < next_evaluation_)
      return result;  // executed=false; not a step, no log line
    if (eval.rung != mem::PressureRung::kShed1 &&
        eval.rung != mem::PressureRung::kShed2)
      return result;  // the scheduler seam gates the rung; not a step
    result.executed = true;
    next_evaluation_ = eval.evaluated_at + config_.reeval_interval;
    const auto step_start = std::chrono::steady_clock::now();

    // Victim order (INV-ORDER-1): ascending admission id when every
    // victim is stamped; otherwise the source's ColdRank order, marked.
    const bool all_stamped =
        !victims.empty() &&
        std::all_of(victims.begin(), victims.end(),
                    [](const ShedVictim& v) { return v.has_admission_id; });
    if (all_stamped)
      std::stable_sort(victims.begin(), victims.end(),
                       [](const ShedVictim& a, const ShedVictim& b) {
                         return a.admission_id < b.admission_id;
                       });
    result.order_coldrank_fallback = !all_stamped && !victims.empty();
    // F3 anti-starvation cursor: the walk starts just after the victim
    // touched last in the previous step (wrapping), so no session can
    // be first in every 5 s step while others starve; within one step
    // every victim is visited at most once, in rotated oldest-first
    // order. A fresh shedder starts at the oldest victim.
    std::size_t start = 0;
    if (has_cursor_) {
      for (std::size_t i = 0; i < victims.size(); ++i)
        if (VictimKey(victims[i], i, all_stamped) > cursor_key_) {
          start = i;
          break;
        }
    }
    auto& ledger = mem::StateLedger::Process();
    const std::size_t charged_before = ledger.ChargedBytes();
    std::size_t eligible = 0;
    const std::size_t n = victims.size();
    for (std::size_t k = 0; k < n; ++k) {
      if (result.released_bytes >= config_.quantum_bytes) break;
      const std::size_t i = (start + k) % n;
      ShedVictim& v = victims[i];
      if (!v.account || v.keep_excluded ||
          v.account->charged_bytes() == 0)
        continue;
      ++eligible;  // tier A population; tier B re-checks eligibility
      // Tier A floor (W08 section 6): max(need, observed frontier) --
      // ReclaimState phase 1 verbatim. INV-TRIM-1: this TrimTo target
      // is >= the written frontier by construction; it can only
      // release pages mapped PAST the frontier, never written rows.
      const std::size_t floor_tokens =
          std::max(v.account->need_tokens(), v.observed_written_tokens);
      const std::size_t got = v.account->TrimTo(floor_tokens);
      if (got == 0) continue;  // no tail: tier B may still take it whole
      result.tier_a_bytes += got;
      result.released_bytes += got;
      ++result.victims_touched;
      if (result.victims_touched == 1)
        result.first_victim_id = v.has_admission_id ? v.admission_id : 0;
      cursor_key_ = VictimKey(v, i, all_stamped);
      has_cursor_ = true;
    }
    // Tier B (KV-06): whole idle frontiers, same rotated oldest-first
    // order, under the same step budget. A frontier is an atomic
    // victim: never split; taking it whole past the quantum records
    // the true step_bytes + overshoot and stops (W08 section 2.1).
    // PagePool::ReleaseFree is NOT called inside the step: freed pages
    // land in the pool, and the step line must not claim GTT relief it
    // did not perform (W08 section 7.3).
    if (result.released_bytes < config_.quantum_bytes) {
      for (std::size_t k = 0; k < n; ++k) {
        if (result.released_bytes >= config_.quantum_bytes) break;
        const std::size_t i = (start + k) % n;
        ShedVictim& v = victims[i];
        if (!v.account || v.keep_excluded || !v.release_frontier ||
            v.account->charged_bytes() == 0)
          continue;
        if (v.busy) {  // tier B never touches a busy session (W08 3.3)
          ++result.refused_floor;
          continue;
        }
        if (v.write_in_flight) {  // deferred inside write_wait only
          ++result.deferred;
          continue;
        }
        // INV-PIN-2: the pinned range survives only as re-suppliable
        // prompt text or a covering checkpoint; otherwise the
        // frontier is not sheddable at tier B.
        if (!v.prompt_retained && !v.checkpoint_covers_pinned) {
          ++result.refused_floor;
          continue;
        }
        const std::size_t got = v.release_frontier();
        if (got == 0) {
          ++result.refused_floor;
          continue;
        }
        result.tier_b_bytes += got;
        result.released_bytes += got;
        ++result.victims_touched;
        if (result.first_victim_id == 0)
          result.first_victim_id = v.has_admission_id ? v.admission_id : 0;
        cursor_key_ = VictimKey(v, i, all_stamped);
        has_cursor_ = true;
        if (result.pinned_via == "n/a" || v.prompt_retained)
          result.pinned_via = v.prompt_retained ? "reprefill" : "checkpoint";
      }
    }
    const std::size_t charged_after = ledger.ChargedBytes();
    // Ledger verification (W08 section 7.4): the step's authoritative
    // figure is the sum of TrimTo returns; the ledger delta must agree
    // unless concurrent admission moved the books during the walk.
    const std::size_t delta =
        charged_before > charged_after ? charged_before - charged_after : 0;
    if (concurrent_probe_ && concurrent_probe_())
      result.ledger_check = "skipped_concurrent";
    else if (delta == result.released_bytes)
      result.ledger_check = "ok";
    else {
      result.ledger_check = "mismatch";
      disabled_ = true;  // never shed on unaccountable books
    }
    result.outcome =
        result.released_bytes > 0
            ? ShedOutcome::kShed
            : ((eligible == 0 && result.refused_floor == 0 &&
                result.deferred == 0)
                   ? ShedOutcome::kNoVictims
                   : ShedOutcome::kNothingSheddable);
    result.overshot_quantum = result.released_bytes > config_.quantum_bytes;
    const double eval_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - step_start)
            .count();
    result.eval_over_gate = EvalMsExceedsGate(eval_ms, config_.eval_ms_gate_ms);
    EmitLogLine(eval, result, ledger.ChargeableBytes(), eval_ms);
    return result;
  }

 private:
  static std::uint64_t VictimKey(const ShedVictim& v, std::size_t index,
                                 bool all_stamped) noexcept {
    return all_stamped ? v.admission_id : static_cast<std::uint64_t>(index);
  }
  static const char* RungName(mem::PressureRung rung) noexcept {
    switch (rung) {
      case mem::PressureRung::kNormal: return "normal";
      case mem::PressureRung::kWatch: return "watch";
      case mem::PressureRung::kShed1: return "shed_1";
      case mem::PressureRung::kShed2: return "shed_2";
    }
    return "normal";
  }
  void EmitLogLine(const ShedEvaluation& eval, const ShedStepResult& r,
                   std::size_t chargeable_bytes, double eval_ms) {
    // Exactly ONE event=kv_shed line per executed step, zero-byte
    // steps included (INV-LOG-1). step_bytes is the sum of primitive
    // returns, never rounded to the quantum.
    std::string line =
        "event=kv_shed rung=" + std::string(RungName(eval.rung)) +
        " step_bytes=" + std::to_string(r.released_bytes) +
        " quantum_bytes=" + std::to_string(config_.quantum_bytes) +
        " overshoot=" + std::string(r.overshot_quantum ? "1" : "0") +
        " victims=" + std::to_string(r.victims_touched) +
        " first_victim=" + std::to_string(r.first_victim_id) +
        " tiers=a=" + std::to_string(r.tier_a_bytes) +
        ",b=" + std::to_string(r.tier_b_bytes) + ",c=unavailable" +
        " tier_c=unavailable" +
        " refused_floor=" + std::to_string(r.refused_floor) +
        " deferred=" + std::to_string(r.deferred) +
        " pinned_via=" + r.pinned_via +
        " order=" +
        std::string(r.order_coldrank_fallback ? "coldrank_fallback"
                                              : "admission_id") +
        " ledger_check=" + r.ledger_check +
        " chargeable_bytes=" + std::to_string(chargeable_bytes) +
        " eval_ms=" + std::to_string(eval_ms);
    log_lines_.push_back(line);
    if (r.ledger_check == "mismatch")
      Logger::Warn("memory", line);
    else
      Logger::Info("memory", line);
    // F6b: ONE threshold check, one Warn escalation line, emitted after
    // the (unchanged) step line when the step's own evaluation exceeded
    // the wall-time gate. The step is never aborted or retried.
    if (r.eval_over_gate) {
      const std::string slow_line =
          "event=kv_shed_eval_slow rung=" +
          std::string(RungName(eval.rung)) +
          " eval_ms=" + std::to_string(eval_ms) +
          " eval_ms_gate_ms=" + std::to_string(config_.eval_ms_gate_ms) +
          " step_bytes=" + std::to_string(r.released_bytes);
      log_lines_.push_back(slow_line);
      Logger::Warn("memory", slow_line);
    }
  }

  ShedConfig config_;
  std::chrono::steady_clock::time_point next_evaluation_{};
  bool disabled_ = false;
  bool has_cursor_ = false;
  std::uint64_t cursor_key_ = 0;
  std::function<bool()> concurrent_probe_;
  std::vector<std::string> log_lines_;
};

}  // namespace gufo::server

#endif  // GUFO_CLI_SERVE_KV_SHED_HPP_
