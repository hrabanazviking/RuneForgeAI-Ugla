#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_DTYPE_STAMP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_DTYPE_STAMP_HPP_

// KV-03 (MC6, M4): the qwen4exp KV dtype stamp surface -- the spellings,
// codes and pure gates that tie the banked policy core
// (src/mem/kv_dtype_policy.hpp: AdmissionDtype, KvRowBytes,
// KvDtypeSupport) to this family's sessions, continuation layout,
// checkpoint header and compatibility identity.
//
// F1 (MC6-W16, CRITICAL) lives here: before KV-03, cache slots were
// created by ContinuationAdapter::CreateSlot directly, outside the
// admission stamp, and nothing anywhere recorded a dtype -- a shared
// restore could silently reinterpret fp16 rows at another dtype's
// geometry. The three mechanisms below close it, one per restore path:
//   * RAM/disk checkpoint restore: the checkpoint header (the adapter's
//     Metadata) carries an explicit kv_dtype field from format
//     version 3; KvCheckpointDtype() applies the migration rule and
//     KvRestoreDtypeAllowed() is the refusal gate Validate() enforces.
//   * Shared remap + disk compatibility: the dtype is folded into the
//     adapter's CompatibilityIdentity construction by
//     AppendKvDtypeIdentityMarker(); the cache's existing identity
//     equality (shared remap) and the disk manifest's compatibility
//     digest (SHA-256 of that identity) then refuse cross-dtype
//     restores by the existing mechanism, not a new one.
// MIGRATION RULE (stated in code, binding): a checkpoint written before
// M4 has header version 2 and NO dtype field, and carries NO identity
// marker. Missing dtype = fp16, forever: version 2 decodes as fp16 and
// the fp16 identity is byte-identical to the pre-M4 identity, so
// pre-M4 checkpoints keep matching fp16 pools and restore as fp16 --
// and ONLY into fp16-stamped slots.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/mem/kv_dtype_policy.hpp"

namespace gufo::models::qwen4exp {

/// Log spelling of a stamp (the policy core's Gate 0 spelling).
[[nodiscard]] constexpr std::string_view KvDtypeName(
    mem::KvDtype type) noexcept {
  return mem::KvDtypeLogName(type);
}

/// KQ-11: the snapshot-refusal spelling of a stamp. The Gate 0 log
/// spelling (KvDtypeName) abbreviates fp16 to "f16"; snapshot refusal
/// messages spell it in full -- "fp16" -- so a refusal names the
/// format a reader expects ("k=q8_0, v=fp16"). q8_0/q4_0 agree in
/// both spellings.
[[nodiscard]] constexpr std::string_view KvDtypeSnapshotName(
    mem::KvDtype type) noexcept {
  return type == mem::KvDtype::kFp16 ? "fp16" : KvDtypeName(type);
}

/// Stable numeric code for the stamp, used in the checkpoint header and
/// the identity marker. The values are the GGML type codes
/// (core::GgmlType: kF16=1, kQ4_0=2, kQ8_0=8) so a code read from a
/// checkpoint means the same thing in every tool that knows GGML.
[[nodiscard]] constexpr std::uint32_t KvDtypeCode(mem::KvDtype type) noexcept {
  switch (type) {
    case mem::KvDtype::kFp16: return 1;
    case mem::KvDtype::kQ8_0: return 8;
    case mem::KvDtype::kQ4_0: return 2;
  }
  return 0;
}

[[nodiscard]] constexpr std::optional<mem::KvDtype> KvDtypeFromCode(
    std::uint32_t code) noexcept {
  switch (code) {
    case 1: return mem::KvDtype::kFp16;
    case 8: return mem::KvDtype::kQ8_0;
    case 2: return mem::KvDtype::kQ4_0;
  }
  return std::nullopt;
}

/// The continuation checkpoint header format versions (the adapter's
/// Metadata::version). Version 2 is the pre-M4 format: no dtype field
/// exists in it. Version 3 adds the explicit kv_dtype code.
inline constexpr std::uint32_t kCheckpointHeaderVersionPreDtype = 2;
inline constexpr std::uint32_t kCheckpointHeaderVersion = 3;

/// The dtype a checkpoint header attests, applying the migration rule:
/// a version-2 (pre-M4) header has no dtype field and is fp16, forever;
/// a version-3 header carries its code explicitly. Any other version,
/// or a version-3 header with an unknown code, attests nothing and the
/// restore is refused.
[[nodiscard]] constexpr std::optional<mem::KvDtype> KvCheckpointDtype(
    std::uint32_t header_version, std::uint32_t dtype_code) noexcept {
  if (header_version == kCheckpointHeaderVersionPreDtype)
    return mem::KvDtype::kFp16;  // missing dtype = fp16, forever
  if (header_version == kCheckpointHeaderVersion)
    return KvDtypeFromCode(dtype_code);
  return std::nullopt;
}

/// The F1 refusal gate for checkpoint restore (the RAM path's
/// Validate()): a checkpoint may restore only into a slot whose stamp
/// equals the dtype the checkpoint attests. Anything else would
/// reinterpret rows at the wrong geometry and is refused.
[[nodiscard]] constexpr bool KvRestoreDtypeAllowed(
    std::optional<mem::KvDtype> checkpoint_dtype,
    mem::KvDtype slot_dtype) noexcept {
  return checkpoint_dtype.has_value() && *checkpoint_dtype == slot_dtype;
}

/// KQ-11: the named form of the F1 refusal. ContinuationAdapter::Validate()
/// returns bool only -- the cache framework gives it no error or log
/// channel -- so a dtype refusal there is anonymous at the call site.
/// This helper gives the refusal its canonical name (used by tests and
/// by any future channel the framework grows): both dtypes, spelled
/// with KvDtypeName. An unattested checkpoint (nullopt) is "unknown".
[[nodiscard]] inline std::string KvRestoreRefusalName(
    std::optional<mem::KvDtype> checkpoint_dtype,
    mem::KvDtype slot_dtype) {
  return std::string("kv dtype mismatch: checkpoint=") +
         (checkpoint_dtype.has_value()
              ? std::string(KvDtypeSnapshotName(*checkpoint_dtype))
              : std::string("unknown")) +
         " slot=" + std::string(KvDtypeSnapshotName(slot_dtype));
}

/// Folds the KV dtype into a compatibility identity under construction
/// (the shared-remap and disk paths' guard). fp16 appends NOTHING: the
/// pre-M4 identity is the fp16 identity, byte for byte, which is what
/// makes "missing = fp16" true for identities already on disk. Any
/// other dtype appends an explicit marker, so a non-fp16 pool's
/// identity can never equal another dtype's.
inline void AppendKvDtypeIdentityMarker(std::vector<std::uint8_t>* identity,
                                        mem::KvDtype type) {
  if (type == mem::KvDtype::kFp16)
    return;  // missing marker = fp16, forever (migration rule)
  const std::string_view marker =
      type == mem::KvDtype::kQ8_0 ? "kv_dtype=q8_0\n" : "kv_dtype=q4_0\n";
  for (const char c : marker)
    identity->push_back(static_cast<std::uint8_t>(c));
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_DTYPE_STAMP_HPP_
