#ifndef GUFO_MEM_PRESSURE_CONTRACT_HPP_
#define GUFO_MEM_PRESSURE_CONTRACT_HPP_

// Pressure-governor contract types (Ugla memory campaign, M4, contract v1).
// Types-only header per MC4-W8 joint interface design section 2: no HIP, no
// ledger, no scheduler headers. ONE snapshot type exists in the system:
// HeadroomSnapshot (MC4 name; MC5-W6 / MC6-W10 fields merged in by W8).
// Bump kPressureContractVersion on ANY field-meaning change (W8 section 8).

#include <chrono>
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

// ---- MemoryGovernorConfig (W8 section 7) -----------------------------------
// EVERY governor number lives in this one struct and nowhere else: no
// threshold, fraction, quantum or interval as a literal in governor,
// ladder or KV code. The ONE operator knob (--memory-budget-bytes, W11)
// feeds it: the configured capacity C is carried by the serve plumbing,
// and the budget model below derives R/T/S from C with these fractions.
struct MemoryGovernorConfig {
  // Budget model (Vince s2.1): R = max(reserve_fraction * C,
  // reserve_floor_bytes), T = C - R, S = C - hard_stop_headroom_fraction
  // * C. The fractions are whole percents (0.12, 0.04) by contract.
  double reserve_fraction = 0.12;
  std::uint64_t reserve_floor_bytes = std::uint64_t{6} << 30;
  double hard_stop_headroom_fraction = 0.04;
  // Cadence and freshness (W8 s0-C3, s3).
  std::uint32_t refresh_interval_ms = 250;   // range 100-1000
  std::uint32_t snapshot_stale_ms = 1000;    // must exceed the interval
  std::uint32_t hysteresis_dwell_ms = 3000;  // exit-threshold dwell (C4)
  // Rung thresholds, fractions of T (Vince s2.2).
  double watch_enter_frac = 0.85, watch_exit_frac = 0.78;
  double shed1_enter_frac = 0.92, shed1_exit_frac = 0.82;
  double shed2_enter_frac = 0.95, shed2_exit_frac = 0.85;
  // Tripwires (Vince s2.2, W8 s5).
  double thrash_rate_per_s = 50;
  std::uint32_t thrash_sustain_ms = 5000;
  std::uint32_t evict_fault_count = 3;
  std::uint32_t evict_fault_window_ms = 10000;
  // KV shed / trim (Vince s2.4-2.5, MC6-W10 s5).
  std::uint64_t shed_quantum_bytes = std::uint64_t{1} << 30;
  std::uint32_t shed_reevaluate_ms = 5000;
  std::uint32_t trim_overage_num = 1;  // trim = num/den of the overage
  std::uint32_t trim_overage_den = 3;
  std::uint32_t min_trim_tokens = 256;
  // Bounded pause-wait (W8 s6): policy-struct default, applies when the
  // budget knob is set.
  std::uint32_t max_state_wait_ms = 30000;
  // Actuator floors (Vince s2.2).
  std::uint32_t pass_width_floor = 128;
  std::uint32_t micro_batch_floor = 1;
  // Promise-cap re-issue quieting (MC4-W19 S6): the refreshed cap is
  // rounded down to this grid; a raise is re-issued only once it clears
  // promise_cap_raise_quanta quanta.
  std::uint64_t promise_cap_quantum_bytes = std::uint64_t{64} << 20;
  std::uint32_t promise_cap_raise_quanta = 4;
};

}  // namespace gufo::mem

#endif  // GUFO_MEM_PRESSURE_CONTRACT_HPP_
