#ifndef GUFO_MEM_PRESSURE_CONTRACT_HPP_
#define GUFO_MEM_PRESSURE_CONTRACT_HPP_

// Pressure-governor contract types (Ugla memory campaign, M4, contract v1).
// Types-only header per MC4-W8 joint interface design section 2: no HIP, no
// ledger, no scheduler headers. ONE snapshot type exists in the system:
// HeadroomSnapshot (MC4 name; MC5-W6 / MC6-W10 fields merged in by W8).
// Bump kPressureContractVersion on ANY field-meaning change (W8 section 8).

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace gufo::mem {

inline constexpr std::uint32_t kPressureContractVersion = 1;

enum class PressureRung { kNormal, kWatch, kShed1, kShed2 };

// ---- PsiSnapshot (MC4-W5 design section 4.4) -------------------------------
// Fixed-point: *_cpc are hundredths of a percent (0..10000). Absence is data
// (availability), never an error and never a fabricated zero.
enum class PsiResource { kMemory, kCpu, kIo };
enum class PsiAvailability { kOk, kUnavailable };

struct PsiSnapshot {
  PsiResource resource = PsiResource::kMemory;
  PsiAvailability availability = PsiAvailability::kUnavailable;
  std::uint64_t sampled_at_mono_us = 0;
  std::uint32_t some_avg10_cpc = 0, some_avg60_cpc = 0, some_avg300_cpc = 0;
  std::uint32_t full_avg10_cpc = 0, full_avg60_cpc = 0, full_avg300_cpc = 0;
  std::uint64_t some_total_us = 0, full_total_us = 0;
  bool rate_valid = false;  // false on first sample / after a > 5 s gap
  std::uint32_t some_rate_cpc = 0, full_rate_cpc = 0;
  std::uint64_t interval_us = 0;
};

// ---- HeadroomSnapshot (W8 section 2) ---------------------------------------
struct HeadroomSnapshot {
  std::uint64_t sequence = 0;  // +1 per refresh; 0 = never refreshed
  std::chrono::steady_clock::time_point sampled_at{};
  // Budget, derived by MC4 from the configured cap C (W11's knob):
  // R = max(0.12*C, 6 GiB), T = C - R, S = C - 0.04*C.
  std::uint64_t budget_c_bytes = 0, reserve_r_bytes = 0;
  std::uint64_t target_t_bytes = 0, hard_stop_s_bytes = 0;
  // Governing usage: THE byte count thresholds compare against T.
  std::uint64_t usage_bytes = 0;
  std::uint64_t ledger_charged_bytes = 0;
  double usage_fraction_of_t = 0.0;  // unclamped; > 1.0 is real overshoot
  // Measured world (every source may be absent; absence is never a zero).
  std::optional<std::uint64_t> heap_free_bytes;
  std::optional<std::uint64_t> host_free_bytes;
  std::optional<std::uint64_t> mem_available_bytes;
  PsiSnapshot psi_memory;
  std::optional<double> restore_rate_per_s;
  std::optional<std::uint32_t> evict_fault_events_10s;
};

// ---- Ladder output (MC5 logic, published by MC4; W8 section 2) -------------
struct LadderOutput {
  PressureRung rung = PressureRung::kNormal;
  std::optional<std::uint32_t> pass_width_cap;   // absolute; nullopt = unconstrained
  std::optional<std::uint32_t> micro_batch_cap;  // absolute; nullopt = unconstrained
  bool admission_hold = false;  // level-triggered: true iff rung == kShed2
  std::optional<std::chrono::milliseconds> sample_rate_request;  // WATCH => 250 ms
  double usage_fraction_of_t = 0.0;
  std::uint64_t snapshot_sequence = 0;
  std::chrono::steady_clock::time_point evaluated_at{};
};

// ---- Rung publication (every evaluation, not just transitions; W8 section 2)
struct RungPublication {
  PressureRung rung = PressureRung::kNormal;
  double usage_fraction_of_t = 0.0;
  std::chrono::steady_clock::time_point entered_at{};
  std::chrono::steady_clock::time_point evaluated_at{};
  std::uint64_t snapshot_sequence = 0;
};


// ---- MemoryGovernorConfig (W8 section 7: the ONLY home for every
// threshold / dwell / tripwire / cap number; no literals in governor,
// ladder, or KV code). Defaults are the Gate 0 signed values.
struct MemoryGovernorConfig {
  double watch_enter_frac = 0.85;  // NORMAL -> WATCH when frac >  this
  double watch_exit_frac = 0.78;
  double shed1_enter_frac = 0.92;  // -> SHED_1 when frac >= this
  double shed1_exit_frac = 0.82;
  double shed2_enter_frac = 0.95;  // -> SHED_2 when frac >= this
  double shed2_exit_frac = 0.85;
  /// Downward transitions require the exit threshold sustained this long
  /// (Gate 0 ruling 4: default 3000 ms), one rung per evaluation.
  std::chrono::milliseconds exit_dwell{3000};
  /// Governor refresh cadence (Gate 0 ruling 3: default 250 ms).
  std::chrono::milliseconds refresh_interval{250};
  /// A snapshot older than this is stale: the ladder ignores it (W8 s.3).
  std::chrono::milliseconds snapshot_stale{1000};
  /// THRASH: restore rate >= this (events/sec) sustained thrash_sustain
  /// forces at least SHED_1 while qualifying samples keep arriving.
  double thrash_rate_per_sec = 50.0;
  std::chrono::milliseconds thrash_sustain{5000};
  /// A gap between qualifying restore-rate samples larger than this, a
  /// below-rate sample, an unavailable sample, or a silent feed clears
  /// the sustain AND the active THRASH level (W8 sections 5 and 8).
  std::chrono::milliseconds thrash_max_gap{500};
  /// EVICT_FAULT: this many faults inside the window forces SHED_2.
  std::size_t evict_fault_count = 3;
  std::chrono::milliseconds evict_fault_window{10000};
  /// Budget-model fractions (Vince s2.1; carried W11 knob code consumes
  /// these -- MC4R-C2 convergence adaptation: B1's struct is the config
  /// the governor/ladder compile against, per MC4-R ruling 2 of
  /// 2026-12-19 02:03 EST, and these fields keep their W11 defaults so
  /// src/mem/budget.hpp and the pool's cap refresh compile against this
  /// ONE struct; no second config home is created).
  double reserve_fraction = 0.12;
  std::uint64_t reserve_floor_bytes = std::uint64_t{6} << 30;
  double hard_stop_headroom_fraction = 0.04;
  /// Promise-cap re-issue quieting (MC4-W19 S6): refreshed caps are
  /// rounded down to this grid; a raise is re-issued only once it clears
  /// promise_cap_raise_quanta quanta (consumed by TextRunnerPool).
  std::uint64_t promise_cap_quantum_bytes = std::uint64_t{64} << 20;
  std::uint32_t promise_cap_raise_quanta = 4;
  /// Ladder cap baselines and floors (W8 section 4): pass width halved
  /// once per upward entry into >= SHED_1 (floor 128), micro-batch
  /// halved once per upward entry into SHED_2 (floor 1), cumulative,
  /// restored one doubling per downward step.
  std::uint32_t baseline_pass_width = 1024;
  std::uint32_t baseline_micro_batch = 8;
  std::uint32_t pass_width_floor = 128;
  std::uint32_t micro_batch_floor = 1;
};

}  // namespace gufo::mem

#endif  // GUFO_MEM_PRESSURE_CONTRACT_HPP_
