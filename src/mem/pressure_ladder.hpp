#ifndef GUFO_MEM_PRESSURE_LADDER_HPP_
#define GUFO_MEM_PRESSURE_LADDER_HPP_

// Pure pressure ladder (Ugla memory campaign, M4; MC5 owns this logic per
// the MC4-R Gate 0 signed contract, which adopts MC4-W8 as THE contract).
//
// Conformance to W8 / Gate 0 (this file replaces the MC5 draft, whose
// PressureSnapshot / optional-double PSI / dwell=0 / .cpp-literal
// thresholds are superseded -- W19-S9):
// - Consumes ONLY mem::HeadroomSnapshot from src/mem/pressure_contract.hpp
//   (contract v1, fixed-point PsiSnapshot embedded). No second snapshot
//   type exists.
// - EVERY threshold, dwell, tripwire and cap number comes from
//   MemoryGovernorConfig (src/mem/pressure_governor.hpp). No literals here.
// - Downward moves are ONE rung per evaluation, gated by the current
//   rung's exit fraction sustained for config.exit_dwell (default
//   3000 ms). Upward moves are immediate and may cascade.
// - THRASH conditioning is gap-aware (W8 section 5): a qualifying restore
//   rate sample arriving more than config.thrash_max_gap (500 ms) after
//   the previous qualifying sample restarts the sustain window; a
//   below-rate or unavailable sample clears it; a silent feed expires the
//   active level. EVICT_FAULT: >= config.evict_fault_count events in any
//   trailing config.evict_fault_window (3 in 10 s) forces kShed2.
// - Caps are absolute std::optional<uint32_t> (nullopt = unconstrained):
//   pass width halved once per upward entry into >= kShed1 (floor
//   config.pass_width_floor, 128), micro-batch halved once per upward
//   entry into kShed2 (floor config.micro_batch_floor, 1), cumulative;
//   restored one doubling per downward step, removed at the baseline --
//   never a one-way ratchet (W8 section 4).
// - admission_hold is level-triggered: true iff rung == kShed2 (which
//   includes usage >= hard_stop_s_bytes, forced in the same evaluation).
// - usage_fraction_of_t is NEVER clamped.
//
// The evaluator is pure: no I/O, no clock reads; time enters only through
// the snapshot and the explicit `now` argument. PressureGovernor (MC4)
// runs it once per refresh and publishes exactly one rung.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>

#include "src/mem/memory_governor_config.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

/// Why a transition happened (priority: hardstop > evict > thrash >
/// usage). Downward transitions always report kUsage.
enum class LadderTrigger { kNone, kUsage, kThrash, kEvictFault, kHardStop };

struct LadderTransition {
  bool occurred = false;
  PressureRung from = PressureRung::kNormal;
  PressureRung to = PressureRung::kNormal;
  LadderTrigger trigger = LadderTrigger::kNone;
  std::uint64_t usage_bytes = 0;
  double usage_fraction_of_t = 0.0;
  std::uint64_t snapshot_sequence = 0;
  std::chrono::steady_clock::time_point sampled_at{};
};

struct LadderStepResult {
  LadderOutput output;
  RungPublication publication;
  LadderTransition transition;
  bool degraded = false;
  bool thrash_active = false;
  bool evict_fault_active = false;
  bool hard_stop_active = false;
  bool snapshot_rejected = false;
};

[[nodiscard]] const char* LadderTriggerName(LadderTrigger trigger) noexcept;
[[nodiscard]] std::string FormatLadderTransition(const LadderTransition& t);

/// Gap-aware tripwire conditioning (W8 sections 5 and 8). Feed it samples
/// (scheduler thread only; not synchronised). Shared by LadderEvaluator's
/// snapshot-driven path and by PressureGovernor's atomic-post drain, so
/// the sustain/window rules exist in exactly one place.
class TripwireConditioner {
 public:
  explicit TripwireConditioner(const MemoryGovernorConfig& config) noexcept;
  /// nullopt = feed unavailable: clears the THRASH sustain and level.
  void ObserveRestoreRate(std::optional<double> events_per_sec,
                          std::chrono::steady_clock::time_point at);
  /// Incremental: each call reports only events not previously reported.
  void ObserveEvictFaults(std::uint32_t new_events,
                          std::chrono::steady_clock::time_point at);
  /// Level reads; calling with a later `now` expires a dead THRASH feed
  /// and ages eviction faults out of the window.
  [[nodiscard]] bool ThrashActive(std::chrono::steady_clock::time_point now);
  [[nodiscard]] bool EvictActive(std::chrono::steady_clock::time_point now);
  [[nodiscard]] std::size_t EvictCount(std::chrono::steady_clock::time_point now);

 private:
  const MemoryGovernorConfig& config_;
  bool thrash_timing_{false};
  bool thrash_active_{false};
  std::chrono::steady_clock::time_point thrash_since_{};
  std::chrono::steady_clock::time_point thrash_last_{};
  std::deque<std::chrono::steady_clock::time_point> evict_faults_;
};

/// The single ladder evaluator for the whole governor (Gate 0 ruling 2).
class LadderEvaluator {
 public:
  explicit LadderEvaluator(MemoryGovernorConfig config);

  /// Snapshot-driven evaluation: tripwire levels are conditioned from the
  /// snapshot's own restore_rate_per_s / evict_fault_events_10s fields
  /// (the evict count is MC4's pre-windowed level, per W8 section 5).
  LadderStepResult Evaluate(const HeadroomSnapshot& snapshot,
                            std::chrono::steady_clock::time_point now);
  /// Governor-driven evaluation: tripwire levels pre-conditioned by the
  /// caller (PressureGovernor drains its atomic posts through its own
  /// TripwireConditioner). All rung/dwell/cap logic is identical.
  LadderStepResult Evaluate(const HeadroomSnapshot& snapshot, bool thrash_active,
                            bool evict_active,
                            std::chrono::steady_clock::time_point now);

  [[nodiscard]] PressureRung rung() const noexcept { return rung_; }
  [[nodiscard]] const LadderOutput& latest() const noexcept { return latest_output_; }
  [[nodiscard]] const MemoryGovernorConfig& config() const noexcept { return config_; }

 private:
  LadderStepResult Core(const HeadroomSnapshot& snapshot, bool thrash_active,
                        bool evict_active, std::chrono::steady_clock::time_point now);
  LadderStepResult Emit(const HeadroomSnapshot& snapshot,
                        std::chrono::steady_clock::time_point now, bool rejected);

  MemoryGovernorConfig config_;
  TripwireConditioner conditioner_;
  PressureRung rung_{PressureRung::kNormal};         // published rung
  PressureRung usage_rung_{PressureRung::kNormal};   // usage-only rung (dwell state)
  bool exit_pending_{false};
  std::chrono::steady_clock::time_point exit_since_{};
  std::optional<std::uint32_t> pass_width_cap_;
  std::optional<std::uint32_t> micro_batch_cap_;
  std::uint64_t last_sequence_{0};
  bool has_evaluated_{false};
  std::chrono::steady_clock::time_point rung_entered_at_{};
  LadderOutput latest_output_{};
};

}  // namespace gufo::mem

#endif  // GUFO_MEM_PRESSURE_LADDER_HPP_
