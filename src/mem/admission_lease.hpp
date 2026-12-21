#ifndef GUFO_MEM_ADMISSION_LEASE_HPP_
#define GUFO_MEM_ADMISSION_LEASE_HPP_

// Admission lease freshness interlock (Strix memory stability study,
// slice D1, 2026-12-21). PURE decision over the governor's latest
// HeadroomSnapshot: no world-reading, no threshold literals (every
// number comes from MemoryGovernorConfig), no exceptions -- refusals
// are VALUES with machine-readable reasons.
//
// THE GAP THIS CLOSES. The governor already rejects stale/replayed
// snapshots at evaluation time and keeps its prior rung when a refresh
// fails (pressure_governor.cpp: degrade, never abort). That is right
// for continuity of ADMITTED work, but the scheduler's admission path
// consulted only the published rung / admission_hold: if the refresh
// source dies while the rung stands at NORMAL, the frozen rung kept
// admitting new work forever -- the publication never aged out at the
// admission seam. This interlock is the missing lease: the latest
// snapshot acts as a time-bounded admission lease for NEW high-cost
// work, and the lease expires on its own whether or not the rung moves.
//
// CONTRACT.
// - High-cost work (either test marks it): (a) the caller-declared
//   class flag `new_session_or_model_load` -- a new session admission,
//   a model load, or a large KV-growth step, i.e. work that commits a
//   new long-lived state footprint; or (b) a byte forecast STRICTLY
//   greater than config.admission_high_cost_fraction of the snapshot's
//   target T (target_t_bytes). When T is unknown (0) the size test is
//   inert and the class flag alone decides -- an unknown budget never
//   fabricates a size verdict.
// - A high-cost admission is granted by this layer only while the
//   snapshot's age (now - sampled_at) is <=
//   config.admission_lease_freshness_ms (the lease window; the boundary
//   itself is still fresh). Past the window the decision is
//   kRefusedLeaseStale with reason "admission_lease_stale". A governor
//   that has NEVER refreshed (snapshot sequence 0) holds no lease at
//   all: kRefusedNoSnapshot, reason "admission_lease_no_snapshot".
// - Low-cost admissions (neither test marks them) always pass THIS
//   layer, fresh or stale: the interlock never starves small work.
// - Already-admitted work is untouched: this function is consulted only
//   at the admission instant, holds no state, and revokes nothing.
// - Layering: the interlock sits ABOVE the existing allocation guard
//   (StateLedger::TryCharge / promise cap) and is refusal-only -- it
//   can refuse what the rung and the guard would have allowed, and can
//   never admit what they refuse. The rung decision stays the
//   LadderEvaluator's alone; nothing here re-evaluates a rung.
// - Recovery needs no restart and no reset: the next fresh snapshot
//   (a later sampled_at / higher sequence, accepted by the governor's
//   own stale/replay rules) re-admits high-cost work immediately.

#include <chrono>
#include <cstdint>
#include <string_view>

#include "src/mem/memory_governor_config.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

enum class AdmissionLeaseStatus {
  kAdmitted,           // this layer grants; rung + guard still decide
  kRefusedLeaseStale,  // high-cost, snapshot older than the lease window
  kRefusedNoSnapshot,  // high-cost, governor has never refreshed
};

/// Machine-readable refusal reason for logs / status surfaces. These
/// spellings are the D1 contract vocabulary; do not paraphrase them at
/// call sites.
[[nodiscard]] constexpr std::string_view AdmissionLeaseReasonName(
    AdmissionLeaseStatus status) noexcept {
  switch (status) {
    case AdmissionLeaseStatus::kAdmitted:
      return "admitted";
    case AdmissionLeaseStatus::kRefusedLeaseStale:
      return "admission_lease_stale";
    case AdmissionLeaseStatus::kRefusedNoSnapshot:
      return "admission_lease_no_snapshot";
  }
  return "admission_lease_unknown";
}

struct AdmissionLeaseRequest {
  // Caller's byte forecast for the work being admitted (0 = unknown).
  std::uint64_t forecast_bytes = 0;
  // Caller-declared class: new session / model load / large KV growth.
  bool new_session_or_model_load = false;
};

struct AdmissionLeaseDecision {
  AdmissionLeaseStatus status = AdmissionLeaseStatus::kRefusedNoSnapshot;
  bool high_cost = false;
  std::uint64_t snapshot_age_ms = 0;  // 0 when never refreshed / clock skew
  [[nodiscard]] bool admitted() const noexcept {
    return status == AdmissionLeaseStatus::kAdmitted;
  }
  [[nodiscard]] std::string_view reason() const noexcept {
    return AdmissionLeaseReasonName(status);
  }
};

/// The high-cost classification alone (see contract above).
[[nodiscard]] constexpr bool AdmissionLeaseHighCost(
    const AdmissionLeaseRequest& request, const HeadroomSnapshot& snapshot,
    const MemoryGovernorConfig& cfg) noexcept {
  if (request.new_session_or_model_load)
    return true;
  if (snapshot.target_t_bytes == 0 || request.forecast_bytes == 0)
    return false;
  return static_cast<long double>(request.forecast_bytes) >
         static_cast<long double>(cfg.admission_high_cost_fraction) *
             static_cast<long double>(snapshot.target_t_bytes);
}

/// The interlock decision for one admission instant. `now` is supplied
/// by the caller (the governor/scheduler clock); this function reads
/// no clock and no world state.
[[nodiscard]] inline AdmissionLeaseDecision CheckAdmissionLease(
    const HeadroomSnapshot& snapshot, const AdmissionLeaseRequest& request,
    const MemoryGovernorConfig& cfg,
    std::chrono::steady_clock::time_point now) noexcept {
  AdmissionLeaseDecision out;
  out.high_cost = AdmissionLeaseHighCost(request, snapshot, cfg);
  if (snapshot.sequence == 0) {
    // No lease was ever granted: high-cost work waits for the first
    // refresh; low-cost work follows the existing rules uninterrupted.
    out.status = out.high_cost ? AdmissionLeaseStatus::kRefusedNoSnapshot
                               : AdmissionLeaseStatus::kAdmitted;
    return out;
  }
  const auto age = now - snapshot.sampled_at;
  if (age > std::chrono::steady_clock::duration::zero())
    out.snapshot_age_ms = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(age).count());
  if (!out.high_cost) {
    out.status = AdmissionLeaseStatus::kAdmitted;
    return out;
  }
  out.status = age > std::chrono::milliseconds(cfg.admission_lease_freshness_ms)
                   ? AdmissionLeaseStatus::kRefusedLeaseStale
                   : AdmissionLeaseStatus::kAdmitted;
  return out;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_ADMISSION_LEASE_HPP_
