#include "src/mem/pressure_ladder.hpp"

#include <algorithm>
#include <cstdio>

#include "src/mem/pressure_governor.hpp"  // PressureRungName

namespace gufo::mem {
namespace {

int Rank(PressureRung r) noexcept {
  switch (r) {
    case PressureRung::kNormal: return 0;
    case PressureRung::kWatch: return 1;
    case PressureRung::kShed1: return 2;
    case PressureRung::kShed2: return 3;
  }
  return 0;
}
PressureRung RungOfRank(int rank) noexcept {
  switch (rank) {
    case 1: return PressureRung::kWatch;
    case 2: return PressureRung::kShed1;
    case 3: return PressureRung::kShed2;
    default: return PressureRung::kNormal;
  }
}
double ExitFracFor(const MemoryGovernorConfig& c, PressureRung r) noexcept {
  switch (r) {
    case PressureRung::kWatch: return c.watch_exit_frac;
    case PressureRung::kShed1: return c.shed1_exit_frac;
    case PressureRung::kShed2: return c.shed2_exit_frac;
    case PressureRung::kNormal: return 0.0;
  }
  return 0.0;
}
PressureRung UsageTargetFor(const MemoryGovernorConfig& c, double frac) noexcept {
  if (frac >= c.shed2_enter_frac) return PressureRung::kShed2;
  if (frac >= c.shed1_enter_frac) return PressureRung::kShed1;
  if (frac > c.watch_enter_frac) return PressureRung::kWatch;
  return PressureRung::kNormal;
}
// W8 section 4 caps: halve = max(floor, x/2); restore = one doubling per
// downward step, removed (nullopt) when it reaches the baseline.
std::uint32_t Halve(std::uint32_t x, std::uint32_t floor_value) noexcept {
  return std::max(floor_value, x / 2);
}
std::optional<std::uint32_t> Restore(std::optional<std::uint32_t> cap,
                                     std::uint32_t nominal) noexcept {
  if (!cap) return std::nullopt;
  const std::uint64_t doubled = std::uint64_t{*cap} * 2;
  if (doubled >= nominal) return std::nullopt;
  return static_cast<std::uint32_t>(doubled);
}
}  // namespace

const char* LadderTriggerName(LadderTrigger trigger) noexcept {
  switch (trigger) {
    case LadderTrigger::kUsage: return "usage";
    case LadderTrigger::kThrash: return "thrash";
    case LadderTrigger::kEvictFault: return "evict";
    case LadderTrigger::kHardStop: return "hardstop";
    case LadderTrigger::kNone: return "usage";
  }
  return "usage";
}

std::string FormatLadderTransition(const LadderTransition& t) {
  char buffer[224];
  std::snprintf(buffer, sizeof(buffer),
                "event=ladder_rung from=%s to=%s usage=%llu frac=%.3f trigger=%s",
                PressureRungName(t.from), PressureRungName(t.to),
                static_cast<unsigned long long>(t.usage_bytes),
                t.usage_fraction_of_t, LadderTriggerName(t.trigger));
  return std::string(buffer);
}

// ---- TripwireConditioner ---------------------------------------------------

TripwireConditioner::TripwireConditioner(const MemoryGovernorConfig& config) noexcept
    : config_(config) {}

void TripwireConditioner::ObserveRestoreRate(
    std::optional<double> events_per_sec, std::chrono::steady_clock::time_point at) {
  const bool qualifies =
      events_per_sec.has_value() && *events_per_sec >= config_.thrash_rate_per_sec;
  if (qualifies) {
    // A gap over thrash_max_gap since the last qualifying sample restarts
    // the sustain window (W8 section 5).
    if (!thrash_timing_ || at - thrash_last_ > std::chrono::milliseconds(config_.thrash_max_gap_ms)) {
      thrash_timing_ = true;
      thrash_since_ = at;
    }
    thrash_last_ = at;
    if (at - thrash_since_ >= std::chrono::milliseconds(config_.thrash_sustain_ms)) thrash_active_ = true;
  } else {
    thrash_timing_ = false;
    thrash_active_ = false;
  }
}

void TripwireConditioner::ObserveEvictFaults(
    std::uint32_t new_events, std::chrono::steady_clock::time_point at) {
  for (std::uint32_t i = 0; i < new_events; ++i) evict_faults_.push_back(at);
}

bool TripwireConditioner::ThrashActive(std::chrono::steady_clock::time_point now) {
  // A silent feed expires the level (W8 section 8).
  if (thrash_active_ && now - thrash_last_ > std::chrono::milliseconds(config_.thrash_max_gap_ms)) {
    thrash_active_ = false;
    thrash_timing_ = false;
  }
  return thrash_active_;
}

std::size_t TripwireConditioner::EvictCount(std::chrono::steady_clock::time_point now) {
  while (!evict_faults_.empty() &&
         now - evict_faults_.front() > std::chrono::milliseconds(config_.evict_fault_window_ms))
    evict_faults_.pop_front();
  return evict_faults_.size();
}

bool TripwireConditioner::EvictActive(std::chrono::steady_clock::time_point now) {
  return EvictCount(now) >= config_.evict_fault_count;
}

// ---- LadderEvaluator -------------------------------------------------------

LadderEvaluator::LadderEvaluator(MemoryGovernorConfig config)
    : config_(config), conditioner_(config_) {}

LadderStepResult LadderEvaluator::Emit(const HeadroomSnapshot& snapshot,
                                       std::chrono::steady_clock::time_point now,
                                       bool rejected) {
  LadderStepResult result;
  result.output = latest_output_;
  result.output.rung = rung_;
  result.output.pass_width_cap = pass_width_cap_;
  result.output.micro_batch_cap = micro_batch_cap_;
  result.output.admission_hold = rung_ == PressureRung::kShed2;
  result.output.sample_rate_request =
      rung_ == PressureRung::kWatch
          ? std::optional<std::chrono::milliseconds>(config_.governor_refresh_interval_ms)
          : std::nullopt;
  result.output.evaluated_at = now;
  result.snapshot_rejected = rejected;
  result.publication.rung = rung_;
  result.publication.usage_fraction_of_t = latest_output_.usage_fraction_of_t;
  result.publication.entered_at = rung_entered_at_;
  result.publication.evaluated_at = now;
  result.publication.snapshot_sequence = latest_output_.snapshot_sequence;
  latest_output_ = result.output;
  return result;
}

LadderStepResult LadderEvaluator::Evaluate(const HeadroomSnapshot& snapshot,
                                           std::chrono::steady_clock::time_point now) {
  conditioner_.ObserveRestoreRate(snapshot.restore_rate_per_s, snapshot.sampled_at);
  const bool thrash = conditioner_.ThrashActive(now);
  const bool evict = snapshot.evict_fault_events_10s.has_value() &&
                     *snapshot.evict_fault_events_10s >= config_.evict_fault_count;
  LadderStepResult result = Core(snapshot, thrash, evict, now);
  result.degraded =
      !snapshot.restore_rate_per_s || !snapshot.evict_fault_events_10s;
  return result;
}

LadderStepResult LadderEvaluator::Evaluate(const HeadroomSnapshot& snapshot,
                                           bool thrash_active, bool evict_active,
                                           std::chrono::steady_clock::time_point now) {
  return Core(snapshot, thrash_active, evict_active, now);
}

LadderStepResult LadderEvaluator::Core(const HeadroomSnapshot& snapshot,
                                       bool thrash_active, bool evict_active,
                                       std::chrono::steady_clock::time_point now) {
  // Rejection (W8 sections 3, 8): never-refreshed (seq 0), replayed, or
  // stale snapshots are not evaluated; previous outputs re-emit and no
  // window or dwell state is touched. (No S-vs-T sanity rejection: the
  // governor battery pins synthetic T/S pairs, and a T==0 snapshot is
  // evaluated on its precomputed fraction -- plumbing faults must not
  // manufacture transitions, and rejecting here would manufacture a
  // stuck rung instead.)
  const bool stale =
      snapshot.sampled_at != std::chrono::steady_clock::time_point{} &&
      now - snapshot.sampled_at > std::chrono::milliseconds(config_.snapshot_stale_ms);
  if (snapshot.sequence == 0 || stale ||
      (has_evaluated_ && snapshot.sequence <= last_sequence_)) {
    return Emit(snapshot, now, /*rejected=*/true);
  }

  // Governing fraction: usage_bytes / T when T is known, else the
  // snapshot's precomputed fraction. NEVER clamped (W8 section 1).
  double frac = snapshot.usage_fraction_of_t;
  if (snapshot.target_t_bytes > 0 && snapshot.usage_bytes > 0) {
    frac = static_cast<double>(snapshot.usage_bytes) /
           static_cast<double>(snapshot.target_t_bytes);
  }
  const bool hard_stop = snapshot.hard_stop_s_bytes > 0 &&
                         snapshot.usage_bytes >= snapshot.hard_stop_s_bytes;

  // Usage rung: upward immediate (may cascade); downward ONE rung per
  // evaluation, only after the current rung's exit fraction has held
  // continuously for config.exit_dwell. A still-true tripwire floor
  // blocks the exit (W8 section 4).
  PressureRung floor = PressureRung::kNormal;
  if (evict_active || hard_stop) floor = PressureRung::kShed2;
  else if (thrash_active) floor = PressureRung::kShed1;
  const PressureRung target = UsageTargetFor(config_, frac);
  if (Rank(target) > Rank(usage_rung_)) {
    usage_rung_ = target;
    exit_pending_ = false;
  } else if (Rank(target) < Rank(usage_rung_)) {
    if (Rank(floor) >= Rank(usage_rung_)) {
      exit_pending_ = false;  // held by a tripwire: does not exit
    } else if (frac < ExitFracFor(config_, usage_rung_)) {
      if (!exit_pending_) { exit_pending_ = true; exit_since_ = now; }
      if (now - exit_since_ >= std::chrono::milliseconds(config_.hysteresis_dwell_ms)) {
        usage_rung_ = RungOfRank(Rank(usage_rung_) - 1);
        exit_pending_ = false;
      }
    } else {
      exit_pending_ = false;  // exit condition broke; dwell restarts
    }
  } else {
    exit_pending_ = false;
  }
  if (hard_stop) usage_rung_ = PressureRung::kShed2;

  const PressureRung next =
      Rank(usage_rung_) >= Rank(floor) ? usage_rung_ : floor;

  LadderStepResult result;
  result.thrash_active = thrash_active;
  result.evict_fault_active = evict_active;
  result.hard_stop_active = hard_stop;
  if (next != rung_) {
    LadderTrigger trigger = LadderTrigger::kUsage;
    if (Rank(next) > Rank(rung_)) {
      if (hard_stop) trigger = LadderTrigger::kHardStop;
      else if (evict_active && Rank(next) >= Rank(PressureRung::kShed2)) trigger = LadderTrigger::kEvictFault;
      else if (thrash_active && Rank(next) >= Rank(PressureRung::kShed1)) trigger = LadderTrigger::kThrash;
      // Cumulative caps, halved once per upward entry (never per tick).
      if (Rank(rung_) < Rank(PressureRung::kShed1) &&
          Rank(next) >= Rank(PressureRung::kShed1)) {
        pass_width_cap_ = Halve(pass_width_cap_.value_or(config_.baseline_pass_width),
                                config_.pass_width_floor);
      }
      if (Rank(next) >= Rank(PressureRung::kShed2) &&
          Rank(rung_) < Rank(PressureRung::kShed2)) {
        micro_batch_cap_ = Halve(micro_batch_cap_.value_or(config_.baseline_micro_batch),
                                 config_.micro_batch_floor);
      }
    } else {
      // Staircase restore: one doubling per downward step.
      if (rung_ == PressureRung::kShed2)
        micro_batch_cap_ = Restore(micro_batch_cap_, config_.baseline_micro_batch);
      else if (rung_ == PressureRung::kShed1)
        pass_width_cap_ = Restore(pass_width_cap_, config_.baseline_pass_width);
    }
    result.transition.occurred = true;
    result.transition.from = rung_;
    result.transition.to = next;
    result.transition.trigger = trigger;
    result.transition.usage_bytes = snapshot.usage_bytes;
    result.transition.usage_fraction_of_t = frac;
    result.transition.snapshot_sequence = snapshot.sequence;
    result.transition.sampled_at = snapshot.sampled_at;
    rung_ = next;
    rung_entered_at_ = now;
  }
  last_sequence_ = snapshot.sequence;
  has_evaluated_ = true;
  result.output.rung = rung_;
  result.output.pass_width_cap = pass_width_cap_;
  result.output.micro_batch_cap = micro_batch_cap_;
  result.output.admission_hold = rung_ == PressureRung::kShed2;
  result.output.sample_rate_request =
      rung_ == PressureRung::kWatch
          ? std::optional<std::chrono::milliseconds>(config_.governor_refresh_interval_ms)
          : std::nullopt;
  result.output.usage_fraction_of_t = frac;
  result.output.snapshot_sequence = snapshot.sequence;
  result.output.evaluated_at = now;
  latest_output_ = result.output;
  result.publication.rung = rung_;
  result.publication.usage_fraction_of_t = frac;
  result.publication.entered_at = rung_entered_at_;
  result.publication.evaluated_at = now;
  result.publication.snapshot_sequence = snapshot.sequence;
  return result;
}

}  // namespace gufo::mem
