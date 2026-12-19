#ifndef GUFO_MEM_KV_DTYPE_POLICY_HPP_
#define GUFO_MEM_KV_DTYPE_POLICY_HPP_

// KV dtype policy core (MC6 KV-02, W07 design / W10 section 4.1 /
// Gate 0 contract). PURE decisions over the frozen HeadroomSnapshot:
// no world-reading, no threshold literals (every number comes from
// MemoryGovernorConfig), no exceptions -- refusals are VALUES.
//
// F11 semantics, in one sentence: when the SHED_2 q4_0 override (or any
// usage rule) decides a dtype the support probe does not support, the
// decision still returns that dtype with dtype_supported=false
// recorded explicitly, and the KV-03 admission path -- never this
// function -- applies the config's refuse/queue action to it.

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "src/mem/memory_governor_config.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

/// The KV storage dtypes the admission policy may stamp (W10 4.1).
/// Mapping to core::GgmlType (kF16/kQ8_0/kQ4_0) is KV-03's stamp site.
enum class KvDtype { kFp16, kQ8_0, kQ4_0 };

[[nodiscard]] constexpr bool IsKvDtype(KvDtype type) noexcept {
  return type == KvDtype::kFp16 || type == KvDtype::kQ8_0 ||
         type == KvDtype::kQ4_0;
}

/// Bytes of one K (or V) row of `kv_dim` elements stored as `type`.
/// GGML block layouts: q8_0 = 34 B per 32 values (32 int8 + fp16
/// scale), q4_0 = 18 B per 32 values (16 B nibbles + fp16 scale),
/// fp16 = 2 B per value. Returns 0 when the layout cannot represent
/// the row (kv_dim not divisible by 32 for a quantized type) -- the
/// caller treats 0 as "unsupported", never as a free row (W07 1.3).
[[nodiscard]] constexpr std::size_t KvRowBytes(KvDtype type,
                                               std::size_t kv_dim) noexcept {
  switch (type) {
    case KvDtype::kFp16:
      return kv_dim * 2;
    case KvDtype::kQ8_0:
      return kv_dim % 32 == 0 ? (kv_dim / 32) * 34 : 0;
    case KvDtype::kQ4_0:
      return kv_dim % 32 == 0 ? (kv_dim / 32) * 18 : 0;
  }
  return 0;
}

/// Which KV dtypes this build's attention kernels can execute
/// (W07 section 5.2). Probed once at runner creation by KV-03; today
/// it truthfully reports fp16 only. This core only consumes it.
struct KvDtypeSupport {
  bool fp16{true};
  bool q8_0{false};
  bool q4_0{false};
};

[[nodiscard]] constexpr bool Supports(const KvDtypeSupport& support,
                                      KvDtype type) noexcept {
  switch (type) {
    case KvDtype::kFp16: return support.fp16;
    case KvDtype::kQ8_0: return support.q8_0;
    case KvDtype::kQ4_0: return support.q4_0;
  }
  return false;
}

enum class AdmissionStatus {
  kAdmitted,
  kRefusedStaleSnapshot,  // stale or never-refreshed snapshot (retryable)
  kRefusedHardStop,       // usage >= S (retryable)
  kRefusedHeld,           // admission_hold raised (retryable)
};

struct AdmissionDecision {
  AdmissionStatus status = AdmissionStatus::kRefusedStaleSnapshot;
  KvDtype dtype = KvDtype::kFp16;  // valid iff status == kAdmitted
  // F11: explicit record of whether the decided dtype is executable by
  // this build. False does NOT change the status here; KV-03 applies
  // the configured refuse/queue action. Never a silent substitution.
  bool dtype_supported = true;
  // Audit: which usage series decided this (Gate 0 frozen formula).
  // Always "memgetinfo_prospective" for governor-fed decisions.
  const char* usage_series = "memgetinfo_prospective";
};

/// The dtype a session admitted NOW carries for its whole life.
/// First-match order (W10 4.1 / W07 2.2): stale/invalid => refuse;
/// usage >= S => refuse; admission_hold => refuse; rung == kShed2 =>
/// q4_0 REGARDLESS of usage; usage_fraction_of_T >= dtype_q4_fraction
/// => q4_0; >= dtype_q8_fraction => q8_0; else fp16. Comparisons are
/// >= (boundary behaviour is spec). NO hysteresis in this function --
/// hysteresis is the ladder's; a stamp is taken once and cannot flap.
[[nodiscard]] inline AdmissionDecision AdmissionDtype(
    const HeadroomSnapshot& snap, PressureRung rung, bool admission_hold,
    const MemoryGovernorConfig& cfg, const KvDtypeSupport& support,
    std::chrono::steady_clock::time_point now) noexcept {
  AdmissionDecision out;
  const bool stale =
      snap.sequence == 0 ||
      now - snap.sampled_at > std::chrono::milliseconds(cfg.snapshot_stale_ms);
  if (stale) {
    out.status = AdmissionStatus::kRefusedStaleSnapshot;
    return out;
  }
  if (snap.usage_bytes >= snap.hard_stop_s_bytes) {
    out.status = AdmissionStatus::kRefusedHardStop;
    return out;
  }
  if (admission_hold) {
    out.status = AdmissionStatus::kRefusedHeld;
    return out;
  }
  out.status = AdmissionStatus::kAdmitted;
  if (rung == PressureRung::kShed2)
    out.dtype = KvDtype::kQ4_0;  // override: regardless of usage (Vince 2.3)
  else if (snap.usage_fraction_of_t >= cfg.dtype_q4_fraction)
    out.dtype = KvDtype::kQ4_0;
  else if (snap.usage_fraction_of_t >= cfg.dtype_q8_fraction)
    out.dtype = KvDtype::kQ8_0;
  else
    out.dtype = KvDtype::kFp16;
  out.dtype_supported = Supports(support, out.dtype);
  return out;
}

/// Log spelling of a stamp (the Gate 0 event vocabulary).
[[nodiscard]] constexpr std::string_view KvDtypeLogName(KvDtype type) noexcept {
  switch (type) {
    case KvDtype::kFp16: return "f16";
    case KvDtype::kQ8_0: return "q8_0";
    case KvDtype::kQ4_0: return "q4_0";
  }
  return "unknown";
}

/// Log spelling of a ladder rung (the Gate 0 event vocabulary).
[[nodiscard]] constexpr std::string_view PressureRungLogName(
    PressureRung rung) noexcept {
  switch (rung) {
    case PressureRung::kNormal: return "kNormal";
    case PressureRung::kWatch: return "kWatch";
    case PressureRung::kShed1: return "kShed1";
    case PressureRung::kShed2: return "kShed2";
  }
  return "unknown";
}

/// What the admission path does with a finished decision (KV-03,
/// W07 section 5.3). A decision the ladder refused (status !=
/// kAdmitted) stays refused. An admitted decision whose dtype the
/// support probe cannot execute follows the config's unsupported
/// action -- kRefuse (retryable refusal now) or kQueue (the request
/// waits and the decision is RE-TAKEN from the fresh publication at
/// each re-evaluation, bounded by max_state_wait). Substitution of a
/// different dtype is forbidden in both directions and has no
/// enumerator here by construction.
enum class UnsupportedGate { kAdmit, kRefuseUnsupported, kQueueUnsupported };

[[nodiscard]] constexpr UnsupportedGate GateUnsupportedDecision(
    const AdmissionDecision& decision,
    const MemoryGovernorConfig& cfg) noexcept {
  if (decision.status != AdmissionStatus::kAdmitted || decision.dtype_supported)
    return UnsupportedGate::kAdmit;
  return cfg.kv_unsupported_action == KvUnsupportedAction::kQueue
             ? UnsupportedGate::kQueueUnsupported
             : UnsupportedGate::kRefuseUnsupported;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_KV_DTYPE_POLICY_HPP_
