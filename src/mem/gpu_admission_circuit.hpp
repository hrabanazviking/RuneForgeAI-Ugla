#ifndef GUFO_MEM_GPU_ADMISSION_CIRCUIT_HPP_
#define GUFO_MEM_GPU_ADMISSION_CIRCUIT_HPP_
// GPU admission circuit on a verified wedge (Strix memory stability
// study, slice D5, 2026-12-21). PURE signal tracker: fence progress
// enters only as caller-supplied samples with an injected clock;
// no world-reading, no timers of its own.
//
// THE STUDY REQUIREMENT (Ugla dossier): "Record fence
// progress/timeout separately from host/GTT fullness and open the
// GPU admission circuit on a verified wedge." The platform
// chapter's driver/scheduler-wedge failure class is defined by the
// signal bundle "stopped fence progress with work outstanding ...
// despite host headroom", and its response is "stop submission" --
// NOT "free more RAM". This circuit is that response, kept strictly
// separate from every memory-fullness signal:
//
// - FENCE SIGNALS AND MEMORY SIGNALS ARE DISTINCT. This class sees
//   only (fence sequence completed, work outstanding, now). It has
//   no byte counters, no headroom input, and its refusal reason
//   "gpu_admission_circuit_open" is distinct from every memory
//   refusal (D2's phase_forecast_exceeds_headroom, D4's byte-class
//   reasons): a wedge refusal with ample headroom and a memory
//   refusal with healthy fences are distinguishable by reason alone.
// - VERIFIED, NOT SUSPECTED. A stall is timed from the first sample
//   that shows the fence sequence frozen while work is outstanding.
//   Inside config.gpu_wedge_stall_bound_ms the stall is merely
//   SUSPECTED (exposed via SuspectedStall/StalledDurationMs) and the
//   circuit stays closed. Only when the frozen-with-work-outstanding
//   condition has held for the full bound is the wedge VERIFIED and
//   the circuit opens. An idle queue (no work outstanding) is never
//   a stall: frozen fences with nothing submitted are health, and
//   they clear any stall timing.
// - OPEN MEANS OPEN. While open (including the close-dwell state),
//   CheckAdmission refuses every new GPU admission regardless of
//   memory headroom. Memory freeing up NEVER closes the circuit --
//   this class cannot even see memory.
// - CLOSE ONLY ON OBSERVED PROGRESS + DWELL. The circuit closes
//   only inside Observe(), on samples that show the fence sequence
//   ADVANCING again, after the resumed progress has held for
//   config.gpu_circuit_close_dwell_ms. It never closes on a timer
//   alone (no sample, no close; a lone time read changes nothing),
//   and if the fence freezes again with work outstanding during the
//   dwell, the dwell is void and the circuit returns to fully open.
#include <chrono>
#include <cstdint>
#include <string_view>

#include "src/mem/memory_governor_config.hpp"

namespace gufo::mem {

struct FenceProgressSample {
  std::uint64_t fence_seq_completed = 0;  // highest completed fence seq
  std::uint64_t work_outstanding = 0;     // submitted, not yet completed
};

enum class CircuitState { kClosed, kOpen, kOpenDwell };
[[nodiscard]] constexpr std::string_view CircuitStateName(
    CircuitState s) noexcept {
  switch (s) {
    case CircuitState::kClosed:
      return "closed";
    case CircuitState::kOpen:
      return "open";
    case CircuitState::kOpenDwell:
      return "open_dwell";
  }
  return "unknown";
}
inline constexpr std::string_view kGpuAdmissionCircuitOpen =
    "gpu_admission_circuit_open";

struct GpuAdmissionDecision {
  bool admitted = false;
  CircuitState state = CircuitState::kClosed;
  std::string_view reason = "";  // "admitted" or kGpuAdmissionCircuitOpen
  [[nodiscard]] bool ok() const noexcept { return admitted; }
};

// Fence-side counters, deliberately separate from every memory
// counter in the governor: samples seen, fence advances, verified
// wedges, circuit opens/closes, admissions refused by the circuit.
struct CircuitCounters {
  std::uint64_t samples = 0;
  std::uint64_t fence_advances = 0;
  std::uint64_t verified_wedges = 0;
  std::uint64_t circuit_opens = 0;
  std::uint64_t circuit_closes = 0;
  std::uint64_t refused_admissions = 0;
};

class GpuAdmissionCircuit {
public:
  using Clock = std::chrono::steady_clock;
  explicit GpuAdmissionCircuit(const MemoryGovernorConfig& cfg) noexcept
      : stall_bound_ms_(cfg.gpu_wedge_stall_bound_ms),
        close_dwell_ms_(cfg.gpu_circuit_close_dwell_ms) {}

  // Feed one fence observation. All state changes happen here, on
  // observed samples only.
  void Observe(const FenceProgressSample& s, Clock::time_point now) noexcept {
    counters_.samples += 1;
    if (!have_sample_) {
      have_sample_ = true;
      last_seq_ = s.fence_seq_completed;
      last_progress_at_ = now;
      return;
    }
    if (s.fence_seq_completed > last_seq_) {
      // Observed fence progress.
      counters_.fence_advances += 1;
      last_seq_ = s.fence_seq_completed;
      last_progress_at_ = now;
      stall_timing_ = false;
      if (state_ == CircuitState::kOpen) {
        state_ = CircuitState::kOpenDwell;
        resume_timing_ = true;
        resume_since_ = now;
      } else if (state_ == CircuitState::kOpenDwell && resume_timing_ &&
                 ElapsedMs(resume_since_, now) >= close_dwell_ms_) {
        Close();
      }
      return;
    }
    if (s.fence_seq_completed < last_seq_)
      return;  // regressed: not evidence
    // Fence sequence frozen at last_seq_.
    if (state_ == CircuitState::kOpenDwell) {
      if (s.work_outstanding > 0) {
        // Progress did not hold: dwell void, fully open again, and
        // the new stall times from here.
        state_ = CircuitState::kOpen;
        resume_timing_ = false;
        stall_timing_ = true;
        stall_since_ = now;
      } else if (resume_timing_ &&
                 ElapsedMs(resume_since_, now) >= close_dwell_ms_) {
        Close();  // progress resumed and held; queue has drained
      }
      return;
    }
    if (s.work_outstanding == 0) {
      stall_timing_ = false;  // idle queue: frozen fence is health
      return;
    }
    if (!stall_timing_) {
      stall_timing_ = true;  // first frozen-with-work sample: suspected
      stall_since_ = now;
      return;
    }
    if (state_ == CircuitState::kClosed &&
        ElapsedMs(stall_since_, now) >= stall_bound_ms_) {
      state_ = CircuitState::kOpen;  // verified wedge
      counters_.verified_wedges += 1;
      counters_.circuit_opens += 1;
    }
  }

  // The admission gate: refused while open or in close-dwell,
  // whatever the memory headroom (this class sees none).
  GpuAdmissionDecision CheckAdmission() noexcept {
    GpuAdmissionDecision d;
    d.state = state_;
    if (state_ == CircuitState::kClosed) {
      d.admitted = true;
      d.reason = "admitted";
    } else {
      d.admitted = false;
      d.reason = kGpuAdmissionCircuitOpen;
      counters_.refused_admissions += 1;
    }
    return d;
  }

  [[nodiscard]] CircuitState state() const noexcept { return state_; }
  [[nodiscard]] bool IsOpen() const noexcept {
    return state_ != CircuitState::kClosed;
  }
  [[nodiscard]] const CircuitCounters& counters() const noexcept {
    return counters_;
  }
  [[nodiscard]] std::uint64_t LastFenceSeq() const noexcept {
    return last_seq_;
  }
  // Current frozen-fence duration (0 when not timing a stall). A
  // positive value below the bound is a SUSPECTED stall only.
  [[nodiscard]] std::uint64_t StalledDurationMs(
      Clock::time_point now) const noexcept {
    return stall_timing_ ? ElapsedMs(stall_since_, now) : 0;
  }
  [[nodiscard]] bool SuspectedStall(Clock::time_point now) const noexcept {
    return state_ == CircuitState::kClosed && stall_timing_ &&
           ElapsedMs(stall_since_, now) < stall_bound_ms_;
  }

private:
  static std::uint64_t ElapsedMs(Clock::time_point from,
                                 Clock::time_point to) noexcept {
    if (to <= from)
      return 0;
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(to - from)
            .count());
  }
  void Close() noexcept {
    state_ = CircuitState::kClosed;
    resume_timing_ = false;
    stall_timing_ = false;
    counters_.circuit_closes += 1;
  }
  std::uint32_t stall_bound_ms_;
  std::uint32_t close_dwell_ms_;
  CircuitState state_ = CircuitState::kClosed;
  bool have_sample_ = false;
  std::uint64_t last_seq_ = 0;
  Clock::time_point last_progress_at_{};
  bool stall_timing_ = false;
  Clock::time_point stall_since_{};
  bool resume_timing_ = false;
  Clock::time_point resume_since_{};
  CircuitCounters counters_;
};
}  // namespace gufo::mem
#endif  // GUFO_MEM_GPU_ADMISSION_CIRCUIT_HPP_
