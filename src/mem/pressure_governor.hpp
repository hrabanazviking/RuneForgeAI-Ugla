#ifndef GUFO_MEM_PRESSURE_GOVERNOR_HPP_
#define GUFO_MEM_PRESSURE_GOVERNOR_HPP_

// Runtime pressure governor (Ugla memory campaign, mandate M4, MC4 core).
// Implements the MC4-W8 joint interface design (normative):
//
// - ONE snapshot type: HeadroomSnapshot in src/mem/pressure_contract.hpp
//   (contract v1, W5's PsiSnapshot embedded). This header defines no
//   competing snapshot or rung type.
// - Ownership split (W8 section 0, C2; Gate 0 ruling 2, B1 CLOSED):
//   MC5 owns the PURE ladder decision logic (LadderEvaluator +
//   TripwireConditioner in src/mem/pressure_ladder.{hpp,cpp}, conformed
//   to this contract header); MC4 (this class) owns running it once per
//   refresh and publishing exactly one rung. Evaluate() delegates to
//   the evaluator; there is no second state machine in this file.
//   Rung() projects the last ladder output.
// - Threading (W1 recon / W8 section 2, W19-B5): SINGLE-WRITER. All state
//   mutation happens on the scheduler thread inside RefreshIfDue() /
//   Evaluate(). Off-thread tripwire feeds (MC1 sampler, MC5
//   instrumentation) NEVER touch governor state: Observe*() only posts
//   to atomic accumulators, drained by RefreshIfDue()/Evaluate().
//   Off-thread readers use RungAtomic() (one atomic load) only.
// - Placement (W14's slice): RefreshIfDue() is called at the head of the
//   scheduler Impl::Run loop, once per turn, before Admit. It is
//   noexcept and non-blocking: no device poll, no sleep, and every
//   exception from the source / ladder step / log sink is swallowed
//   (Run is noexcept; W8 section 8: degrade, never abort).
// - Budget seam (W11 owns the --memory-budget-bytes knob and the
//   StateLedger::SetPromiseCap refresh; neither is in this slice): T and
//   S come from the snapshot (target_t_bytes / hard_stop_s_bytes) or,
//   for T, from the installed budget provider returning T in bytes. The
//   C -> T/S derivation functions below are the shared arithmetic W16's
//   tests pin byte-exact; the governor itself only consumes T and S.
// - Hard stop (W8 section 1): usage_bytes >= S forces SHED_2 immediately;
//   admission_hold is level-triggered, true iff the rung is SHED_2
//   (W8 section 0, C7). The usage fraction is NEVER clamped: at S it is
//   ~1.0909 for C = 80 GiB, and that overshoot is real information.
// - Logging: gufo_mem links only gufo_platform (package boundary), so
//   each rung transition formats exactly one line for the installed sink
//   (W14 wires it to the serve logger):
//     event=pressure_rung from=<RUNG> to=<RUNG> used_frac=<f> psi_some=<p>
//   psi_some is the PSI some avg10 percent, or the literal "unavailable"
//   when PSI is absent -- a fabricated 0.00 is never emitted (W19-S4).

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <string>

#include "src/mem/admission_lease.hpp"
#include "src/mem/byte_classes.hpp"
#include "src/mem/gpu_admission_circuit.hpp"
#include "src/mem/memory_governor_config.hpp"
#include "src/mem/op_rate_budget.hpp"
#include "src/mem/phase_forecast.hpp"
#include "src/mem/pressure_behaviour.hpp"
#include "src/mem/pressure_contract.hpp"
#include "src/mem/pressure_ladder.hpp"
#include "src/mem/retirement_ack.hpp"

namespace gufo::mem {

[[nodiscard]] const char* PressureRungName(PressureRung rung) noexcept;

/// The C -> T / C -> S budget derivation (Vince: R = max(0.12*C, 6 GiB),
/// T = C - R, S = C - 0.04*C). ONE rounding rule, integer-only, matching
/// MC4-W16's byte-exact expectations: every percentage is taken as
/// floor(C * pct / 100) computed exactly (no floating point anywhere in
/// the derivation), the reserve is max(floor(C*12/100), 6 GiB), and the
/// subtractions saturate at 0. At C = 80 GiB: T = 75591424410 bytes,
/// S = 82463372084 bytes. (W11's budget.hpp carries a parallel
/// ComputeMemoryBudget; at integration the two must converge to this one
/// derivation site -- flagged in the W12 record, W19-S3.)
[[nodiscard]] std::size_t BudgetTargetBytes(std::size_t cap_bytes) noexcept;
[[nodiscard]] std::size_t BudgetHardStopBytes(std::size_t cap_bytes) noexcept;

/// Formats the one transition log line (see header comment). psi_some is
/// nullopt when PSI is unavailable, rendered as "unavailable".
[[nodiscard]] std::string FormatPressureRungTransition(PressureRung from, PressureRung to, double used_frac, std::optional<std::uint32_t> psi_some_avg10_cpc);

class PressureGovernor {
 public:
  using Clock = std::chrono::steady_clock;
  using SnapshotSource = std::function<HeadroomSnapshot()>;
  using BudgetProvider = std::function<std::size_t()>;  // returns T, bytes
  using LogSink = std::function<void(const std::string& line)>;

  explicit PressureGovernor(MemoryGovernorConfig config = {});

  void SetSnapshotSource(SnapshotSource source) { source_ = std::move(source); }
  void SetBudgetProvider(BudgetProvider provider) { provider_ = std::move(provider); }
  void SetLogSink(LogSink sink) { sink_ = std::move(sink); }

  /// Scheduler thread only. Throttled sampling: pulls and evaluates a
  /// fresh snapshot at most once per refresh_interval, after draining the
  /// tripwire accumulators. noexcept, non-blocking (W8 section 2).
  void RefreshIfDue(Clock::time_point now) noexcept;

  /// Scheduler thread only. Evaluates one snapshot now (the pure core;
  /// tests drive this directly). Drains the tripwire accumulators first.
  /// Stale or replayed snapshots are ignored; the current rung is returned.
  PressureRung Evaluate(const HeadroomSnapshot& snapshot, Clock::time_point now);

  /// Tripwire feeds -- ANY thread. These ONLY post to atomic accumulators
  /// (W8 section 2, W19-B5); they never mutate governor state, never apply
  /// a rung, and never invoke the sink. The governor drains the posts on
  /// the scheduler thread in RefreshIfDue()/Evaluate(). The optional
  /// overload with nullopt posts "feed unavailable", which clears the
  /// THRASH sustain when drained.
  void ObserveRestoreRate(double events_per_sec) noexcept;
  void ObserveRestoreRate(double events_per_sec, Clock::time_point now) noexcept;
  void ObserveRestoreRate(std::optional<double> events_per_sec, Clock::time_point now) noexcept;
  /// Incremental eviction-fault feed: each call posts only new events.
  void ObserveEvictFaults(std::uint32_t new_events) noexcept;

  /// Scheduler-thread read: projects the last ladder output.
  [[nodiscard]] PressureRung Rung() const noexcept { return rung_; }
  /// Off-thread read: one atomic load, the only cross-thread read surface.
  [[nodiscard]] PressureRung RungAtomic() const noexcept { return rung_atomic_.load(std::memory_order_acquire); }
  /// Level-triggered admission hold: true iff the rung is SHED_2.
  [[nodiscard]] bool AdmissionHold() const noexcept { return rung_ == PressureRung::kShed2; }
  [[nodiscard]] const HeadroomSnapshot& Latest() const noexcept { return latest_; }
  /// D1 admission lease freshness interlock (src/mem/admission_lease.hpp):
  /// decides one NEW admission against Latest() at `now`. Pure read of
  /// the published snapshot -- no refresh is forced, no rung is
  /// re-evaluated, and already-admitted work is never consulted.
  [[nodiscard]] AdmissionLeaseDecision CheckAdmission(
      const AdmissionLeaseRequest& request, Clock::time_point now) const;
  /// D2 phase forecast admission (src/mem/phase_forecast.hpp):
  /// composes, in order, (1) forecast validity -- an overflowing
  /// forecast is refused outright; (2) the D1 freshness lease over
  /// the computed peak (high_cost_class is the caller class flag: new
  /// session / model load); (3) the headroom test, forecast peak vs
  /// T minus the snapshot governing usage. Pure read of Latest();
  /// no refresh is forced and no rung is re-evaluated.
  [[nodiscard]] PhaseAdmissionDecision CheckPhaseAdmission(
      const PhaseForecastInputs& inputs, bool high_cost_class,
      Clock::time_point now) const;
  // D3 retirement acknowledgement surface (retirement_ack.hpp): the
  // governor owns the ledger. BeginRetirement charges pending (bytes
  // stay charged); AcknowledgeRetirement credits ONLY on a real
  // free/fence success presented with the exact token. Callers whose
  // free lives outside src/mem (KvShedder/ReclaimState) invoke the
  // ack hook on success -- see retirement_ack.hpp contract.
  [[nodiscard]] RetirementToken BeginRetirement(std::uint64_t bytes, std::uint64_t generation) noexcept { return retirement_ledger_.BeginRetirement(bytes, generation); }
  RetirementAckResult AcknowledgeRetirement(const RetirementToken& token, RetirementAckSource source) noexcept { return retirement_ledger_.Acknowledge(token, source); }
  [[nodiscard]] RetirementCounters RetirementAccounting() const noexcept { return retirement_ledger_.Counters(); }
  [[nodiscard]] bool OldGenerationRetirementConfirmed(std::uint64_t generation) const noexcept { return retirement_ledger_.GenerationRetirementConfirmed(generation); }
  // D2 forecast driven by the REAL ack state for `generation`: the
  // caller flag is overridden by the ledger (unconfirmed = charged).
  [[nodiscard]] PhaseAdmissionDecision CheckPhaseAdmissionForGeneration(const PhaseForecastInputs& inputs, std::uint64_t generation, bool high_cost_class, Clock::time_point now) const { PhaseForecastInputs driven = inputs; driven.old_generation_retirement_confirmed = OldGenerationRetirementConfirmed(generation); return CheckPhaseAdmission(driven, high_cost_class, now); }
  // D4 byte-class surface (byte_classes.hpp): the governor owns the
  // ledger. Charges are per (class, backend, view, device GUID);
  // views are never summed (no cross-view accessor exists).
  [[nodiscard]] ByteClassOpStatus ChargeBytes(const ByteClassKey& key, std::uint64_t bytes) noexcept { return byte_class_ledger_.Charge(key, bytes); }
  [[nodiscard]] ByteClassOpStatus RefundBytes(const ByteClassKey& key, std::uint64_t bytes) noexcept { return byte_class_ledger_.Refund(key, bytes); }
  [[nodiscard]] const ByteClassLedger& ByteClasses() const noexcept { return byte_class_ledger_; }
  // D4 composable dual-constraint leg for phase admission: runs D2's
  // CheckPhaseAdmission FIRST (its refusal is returned unchanged),
  // then the two separate inequalities of byte_classes.hpp -- driver
  // budget (driver_used = this ledger's driver-budget view total for
  // the device) and system-available (available = Latest()
  // mem_available_bytes when present, pressure = Latest() governing
  // usage, so spare GTT never admits under high host pressure). The
  // allocation guard remains the last word; this leg is refusal-only
  // and re-evaluates no rung. driver_budget_bytes==0 leaves the
  // driver leg inert (unknown budget is never guessed).
  struct ByteClassPhaseDecision {
    PhaseAdmissionDecision phase;
    DualConstraintDecision dual;
    bool dual_evaluated = false;  // false when the phase leg refused
    [[nodiscard]] bool admitted() const noexcept { return phase.admitted() && (!dual_evaluated || dual.admitted); }
  };
  [[nodiscard]] ByteClassPhaseDecision CheckPhaseAdmissionWithByteClasses(const PhaseForecastInputs& inputs, bool high_cost_class, Clock::time_point now, std::uint64_t driver_demand_bytes, std::uint64_t host_demand_bytes, std::uint64_t driver_budget_bytes, const std::string& device_guid) const;
  // D5 pressure behaviour order (pressure_behaviour.hpp): drives the
  // staged response state machine to the stage the governor's
  // PUBLISHED rung implies. The rung is consumed, never re-evaluated;
  // stage 3 (shed persistent) is reachable only through stages 1-2.
  BehaviourTransition ApplyPressureBehaviour(PressureRung rung) {
    return behaviour_order_.Engage(TargetStageForRung(rung));
  }
  BehaviourTransition ApplyCurrentRungBehaviour() {
    return ApplyPressureBehaviour(rung_);
  }
  [[nodiscard]] const PressureBehaviourOrder& BehaviourOrder() const noexcept {
    return behaviour_order_;
  }
  // D5 operation-rate budget (op_rate_budget.hpp): the governor owns
  // the per-class token buckets; bursts beyond budget are deferred
  // with reason op_rate_budget_exceeded.
  OpRateDecision TryConsumeOp(OpClass cls, std::uint32_t count,
                              Clock::time_point now) {
    return op_budget_.TryConsume(cls, count, now);
  }
  [[nodiscard]] const OpRateBudget& OpBudget() const noexcept {
    return op_budget_;
  }
  // D5 GPU admission circuit (gpu_admission_circuit.hpp): the governor
  // owns the circuit. Fence samples are fed explicitly; the circuit
  // opens only on a verified wedge and closes only on observed
  // progress resuming (+ dwell) -- never on memory freeing up.
  void ObserveFenceProgress(const FenceProgressSample& sample,
                            Clock::time_point now) {
    circuit_.Observe(sample, now);
  }
  GpuAdmissionDecision CheckGpuAdmission() { return circuit_.CheckAdmission(); }
  [[nodiscard]] const GpuAdmissionCircuit& Circuit() const noexcept {
    return circuit_;
  }
  // D5 composed admission: runs D2's CheckPhaseAdmission FIRST (its
  // refusal -- e.g. phase_forecast_exceeds_headroom -- is returned
  // unchanged with the circuit leg unevaluated), then the circuit leg:
  // an open circuit refuses with gpu_admission_circuit_open however
  // much headroom exists. The two refusal families stay
  // distinguishable by reason; the guard remains the last word.
  struct CircuitPhaseDecision {
    PhaseAdmissionDecision phase;
    GpuAdmissionDecision circuit;
    bool circuit_evaluated = false;  // false when the phase leg refused
    [[nodiscard]] bool admitted() const noexcept {
      return phase.admitted() && (!circuit_evaluated || circuit.admitted);
    }
    [[nodiscard]] std::string_view reason() const noexcept {
      if (!phase.admitted())
        return phase.reason();
      if (circuit_evaluated && !circuit.admitted)
        return circuit.reason;
      return phase.reason();
    }
  };
  [[nodiscard]] CircuitPhaseDecision CheckPhaseAdmissionWithCircuit(
      const PhaseForecastInputs& inputs, bool high_cost_class,
      Clock::time_point now);
  [[nodiscard]] const RungPublication& Publication() const noexcept { return publication_; }
  /// The last ladder output as the serve path consumes it (caps and
  /// sample_rate_request come from the LadderEvaluator, W8 section 4).
  [[nodiscard]] LadderOutput LatestOutput() const noexcept;
  [[nodiscard]] const std::string& LastTransitionLine() const noexcept { return last_transition_line_; }
  [[nodiscard]] const MemoryGovernorConfig& Config() const noexcept { return config_; }

 private:
  // Scheduler-thread internals (never called from Observe*).
  void DrainTripwires(Clock::time_point now);
  void ApplyRung(PressureRung next, const HeadroomSnapshot& snapshot, Clock::time_point now);

  ByteClassLedger byte_class_ledger_;
  RetirementAckLedger retirement_ledger_;
  MemoryGovernorConfig config_;
  // D5 surfaces, constructed from config_ (declared after it so the
  // constructor initialises them from the installed config).
  PressureBehaviourOrder behaviour_order_;
  OpRateBudget op_budget_;
  GpuAdmissionCircuit circuit_;
  SnapshotSource source_;
  BudgetProvider provider_;
  LogSink sink_;
  HeadroomSnapshot latest_{};
  bool have_sample_{false};
  Clock::time_point last_refresh_{};
  PressureRung rung_{PressureRung::kNormal};
  std::atomic<PressureRung> rung_atomic_{PressureRung::kNormal};
  RungPublication publication_{};
  // The ONE ladder (MC5 logic, run by this governor; Gate 0 ruling 2).
  LadderEvaluator evaluator_;
  // Tripwire conditioning for the atomic-post feeds (scheduler thread).
  TripwireConditioner tripwires_;
  LadderOutput last_output_{};
  std::string last_transition_line_;
  // Tripwire accumulators: the ONLY state Observe* touches (any thread).
  // The rate post is (value, at, available) sequenced by rate_post_seq_:
  // writers store the fields then bump the sequence (release); the drain
  // reads the sequence, the fields, and re-checks the sequence.
  std::atomic<double> rate_post_value_{0.0};
  std::atomic<std::int64_t> rate_post_at_ns_{0};
  std::atomic<bool> rate_post_available_{false};
  std::atomic<std::uint64_t> rate_post_seq_{0};
  std::uint64_t rate_drained_seq_{0};  // scheduler thread only
  std::atomic<std::uint32_t> evict_post_count_{0};
};

}  // namespace gufo::mem

#endif  // GUFO_MEM_PRESSURE_GOVERNOR_HPP_
