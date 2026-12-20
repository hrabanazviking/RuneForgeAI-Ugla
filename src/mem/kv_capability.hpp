#ifndef GUFO_MEM_KV_CAPABILITY_HPP_
#define GUFO_MEM_KV_CAPABILITY_HPP_

// Per-capability-key KV qualification record (KQ-5, roadmap section
// 6.4 verdict, Veyrunn KVCapabilityKey design). PURE header: no
// world-reading, no I/O, no exceptions -- states are values in a map.
//
// This record REPLACES the notion of one global per-pool support
// record: qualification is per KEY, where a key names one family's
// KV geometry at one (k_dtype, v_dtype) stamp in one execution mode
// with one qualified context limit. A dtype counts as supported for
// admission only when its trunk key is QUALIFIED (see DeriveSupport);
// every other state (UNIMPLEMENTED / IMPLEMENTED / EXPERIMENTAL /
// BLOCKED / REGRESSED, or no entry at all) is not support. Execution
// mode is a key dimension (roadmap section 6.3): an MTP/draft key
// qualifies or rests independently of the trunk key with the same
// stamp, and in this slice every MTP key rests UNIMPLEMENTED.
//
// KQ-5 wires this record and seeds it from the runner probe; it does
// NOT light anything up: the probe still reports fp16 only, so the
// seeded record holds fp16 QUALIFIED and q8_0/q4_0 UNIMPLEMENTED,
// exactly the legacy KvDtypeSupport the pool already consumed.
// KQ-15 owns moving any key to QUALIFIED, per family, on evidence.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "src/mem/kv_dtype_policy.hpp"

namespace gufo::mem {

/// Format version carried in every key: bumps when the on-disk or
/// wire meaning of a stamp changes, so records from different format
/// generations never compare equal by accident.
inline constexpr std::uint32_t kKvCapabilityFormatVersion = 1;

/// Which execution path a key qualifies (roadmap section 6.3).
enum class KvExecutionMode : std::uint8_t { kTrunk, kMtpDraft };

/// Qualification state of one capability key (roadmap section 6.4).
/// Only kQualified admits: admission requires QUALIFIED, nothing less.
enum class CapabilityState : std::uint8_t {
  kUnimplemented,  // no implementation exists for this key
  kImplemented,    // code exists; no qualification evidence yet
  kExperimental,   // runs behind explicit opt-in; not qualified
  kQualified,      // evidence-backed: admission may stamp this key
  kBlocked,        // qualification attempted; a named blocker stands
  kRegressed,      // was qualified; later evidence revoked it
};

/// One capability key: a family's KV geometry at one stamp in one
/// execution mode. `family` / `architecture` are the runner's own
/// identifiers (descriptor model_id / state_abi at the pool layer);
/// geometry fields are 0 where the recording layer does not know
/// them (the pool layer knows no geometry; the family layer does).
/// qualified_context_limit is a FIELD of the key: qualification at
/// 32k says nothing about 128k, so the two are different keys.
struct KVCapabilityKey {
  std::string family;
  std::string architecture;
  std::uint32_t kv_dim{0};
  std::uint32_t head_dim{0};
  std::uint32_t kv_heads{0};
  KvDtype k_dtype{KvDtype::kFp16};
  KvDtype v_dtype{KvDtype::kFp16};
  KvExecutionMode execution_mode{KvExecutionMode::kTrunk};
  std::uint32_t qualified_context_limit{0};
  std::uint32_t format_version{kKvCapabilityFormatVersion};

  [[nodiscard]] bool operator==(const KVCapabilityKey&) const = default;
  [[nodiscard]] bool operator<(const KVCapabilityKey& other) const {
    return std::tie(family, architecture, kv_dim, head_dim, kv_heads, k_dtype,
                    v_dtype, execution_mode, qualified_context_limit,
                    format_version) <
           std::tie(other.family, other.architecture, other.kv_dim,
                    other.head_dim, other.kv_heads, other.k_dtype,
                    other.v_dtype, other.execution_mode,
                    other.qualified_context_limit, other.format_version);
  }
};

struct KVCapabilityKeyHash {
  [[nodiscard]] std::size_t operator()(const KVCapabilityKey& key) const {
    std::size_t seed = std::hash<std::string>{}(key.family);
    const auto combine = [&seed](std::size_t value) {
      seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    };
    combine(std::hash<std::string>{}(key.architecture));
    combine(std::hash<std::uint32_t>{}(key.kv_dim));
    combine(std::hash<std::uint32_t>{}(key.head_dim));
    combine(std::hash<std::uint32_t>{}(key.kv_heads));
    combine(std::hash<int>{}(static_cast<int>(key.k_dtype)));
    combine(std::hash<int>{}(static_cast<int>(key.v_dtype)));
    combine(std::hash<int>{}(static_cast<int>(key.execution_mode)));
    combine(std::hash<std::uint32_t>{}(key.qualified_context_limit));
    combine(std::hash<std::uint32_t>{}(key.format_version));
    return seed;
  }
};

/// The qualification record: key -> state, nothing else. An absent
/// key has NO state (Query returns nullopt); callers must not read
/// absence as any particular state, though DeriveSupport treats
/// absence as not-qualified, which is the only safe reading.
class KvCapabilityRecord {
public:
  void Set(KVCapabilityKey key, CapabilityState state) {
    entries_[std::move(key)] = state;
  }
  [[nodiscard]] std::optional<CapabilityState> Query(
      const KVCapabilityKey& key) const {
    const auto found = entries_.find(key);
    if (found == entries_.end())
      return std::nullopt;
    return found->second;
  }
  [[nodiscard]] bool IsQualified(const KVCapabilityKey& key) const {
    const auto state = Query(key);
    return state.has_value() && *state == CapabilityState::kQualified;
  }
  [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
  [[nodiscard]] const std::map<KVCapabilityKey, CapabilityState>& entries()
      const noexcept {
    return entries_;
  }

private:
  std::map<KVCapabilityKey, CapabilityState> entries_;
};

/// Derives the legacy per-family KvDtypeSupport from the record, for
/// a trunk prototype key (its k_dtype/v_dtype fields are ignored and
/// replaced per dtype): a dtype is supported iff the trunk key with
/// k_dtype == v_dtype == that dtype is QUALIFIED in the record. MTP
/// keys never contribute: the prototype's execution_mode is forced
/// to kTrunk here, so a qualified draft key cannot leak into trunk
/// support (and vice versa -- per-key independence is the point).
[[nodiscard]] inline KvDtypeSupport DeriveSupport(
    const KvCapabilityRecord& record, KVCapabilityKey trunk_prototype) {
  trunk_prototype.execution_mode = KvExecutionMode::kTrunk;
  KvDtypeSupport support;
  const auto qualified = [&](KvDtype dtype) {
    trunk_prototype.k_dtype = dtype;
    trunk_prototype.v_dtype = dtype;
    return record.IsQualified(trunk_prototype);
  };
  support.fp16 = qualified(KvDtype::kFp16);
  support.q8_0 = qualified(KvDtype::kQ8_0);
  support.q4_0 = qualified(KvDtype::kQ4_0);
  return support;
}

/// The trunk key for `dtype` (k == v == dtype) over a prototype whose
/// dtype fields are replaced; the shape pool seeding and KQ-15 share.
[[nodiscard]] inline KVCapabilityKey TrunkKey(KVCapabilityKey prototype,
                                              KvDtype dtype) {
  prototype.execution_mode = KvExecutionMode::kTrunk;
  prototype.k_dtype = dtype;
  prototype.v_dtype = dtype;
  return prototype;
}

/// The MTP/draft key for `dtype` over the same prototype.
[[nodiscard]] inline KVCapabilityKey MtpKey(KVCapabilityKey prototype,
                                            KvDtype dtype) {
  prototype.execution_mode = KvExecutionMode::kMtpDraft;
  prototype.k_dtype = dtype;
  prototype.v_dtype = dtype;
  return prototype;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_KV_CAPABILITY_HPP_
