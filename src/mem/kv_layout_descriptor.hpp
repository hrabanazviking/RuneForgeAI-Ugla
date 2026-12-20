#ifndef GUFO_MEM_KV_LAYOUT_DESCRIPTOR_HPP_
#define GUFO_MEM_KV_LAYOUT_DESCRIPTOR_HPP_

// Shared KV layout descriptor (KQ-1 freeze, landed by KQ-5 W-DESC).
//
// The freeze: hidden_files/kq1/KQ-1-FORMAT-SPEC-AND-DESCRIPTOR-FREEZE.md
// section 3 (F-VE2). One shared, IMMUTABLE layout descriptor is the
// single authority for offsets, strides, and accounting: no attention
// kernel, store, reader, snapshot, or copy path may reconstruct
// offsets or byte counts from a dtype assumption of its own. All
// allocation sizes and offsets use CHECKED 64-bit arithmetic, and
// refusals (unrepresentable geometry, overflow, out-of-range block)
// are VALUES (std::nullopt), never exceptions.
//
// Accounting: there is exactly ONE block table in the house --
// mem::KvRowBytes in src/mem/kv_dtype_policy.hpp. RowBytes below
// DELEGATES to it; this header adds no second accounting scheme
// (freeze section 3.3 invariant 1). The scale plane is INSIDE the
// row's single reservation, never a side allocation.
//
// Physical arrangement: SPLIT-PLANE V2 ships (layout_version 2): per
// row, a payload plane (all blocks' codes contiguous, in row order)
// followed by a scale plane (all blocks' fp16 scales, same order) --
// Gemma's in-tree KvQ8Layout::kSplitScaleV2, adopted verbatim.
// Interleaved v1 (layout_version 1) is EXPRESSIBLE in the enum so a
// descriptor can name it, but it is superseded and never shipped:
// the offset functions below refuse (nullopt) for any arrangement
// other than split-plane v2, so no v1 slice can compute v1 offsets
// through this descriptor.
//
// NO LIGHT-UP: this header touches no admission capability. It does
// not probe kernel support, does not change ProbeKvDtypeSupport or
// any CreateSession refusal, and stamps nothing.

#include <cstdint>
#include <limits>
#include <optional>

#include "src/mem/kv_dtype_policy.hpp"

namespace gufo::mem {

/// Version of the frozen format contract (KQ-1 freeze section 3.1).
/// Bumped only by re-opening KQ-1.
inline constexpr std::uint32_t kKvFormatVersion = 1;

/// Frozen block geometry: one block covers 32 consecutive values.
inline constexpr std::uint32_t kKvBlockElements = 32;
/// Payload bytes per block: q8_0 stores 32 int8 codes; q4_0 stores
/// 32 nibbles in 16 bytes. fp16 has no blocks (element-priced).
inline constexpr std::uint32_t kKvQ8PayloadBytesPerBlock = 32;
inline constexpr std::uint32_t kKvQ4PayloadBytesPerBlock = 16;
/// Every quantized block carries exactly one fp16 scale (2 bytes),
/// accounted in-block, inside the row reservation.
inline constexpr std::uint32_t kKvScaleBytesPerBlock = 2;

/// Physical arrangement of a stored row (freeze sections 1.2 / 3.1).
/// The numeric values ARE the layout_version values.
enum class PhysicalArrangement : std::uint32_t {
  /// Superseded interleaved GGML blocks (codes+scale per 34 B block).
  /// Expressible, never shipped by v1 slices.
  kInterleavedV1 = 1,
  /// Shipping layout: payload plane then scale plane, per row.
  kSplitPlaneV2 = 2,
};

/// The execution mode a layout instance serves (freeze section 3.1,
/// roadmap 6.3): capability is keyed per execution mode -- ordinary
/// decode/prefill and MTP/draft are DIFFERENT keys. An MTP key rests
/// unimplemented until a draft fixture exists; the descriptor only
/// carries the mode, it grants no capability.
enum class ExecutionMode : std::uint32_t {
  kOrdinary = 0,
  kMtpDraft = 1,
};

/// RoPE variant carried as positional identity (freeze section 3.1).
/// YaRN *semantics* are KQ-4's decision; the field is frozen here so
/// no later path retrofits identity.
enum class RopeVariant : std::uint32_t {
  kNone = 0,
  kStandard = 1,
  kYarn = 2,
  kLinearScaling = 3,
};

/// Block bytes per dtype from the single block table (freeze
/// section 2): q8_0 = 34, q4_0 = 18 (RESERVED for KQ-17, not part of
/// the v1 shipping format). fp16 is element-priced, so it has no
/// block bytes: nullopt ("n/a"), not 0 and not a refusal of the row.
[[nodiscard]] constexpr std::optional<std::uint32_t> BlockBytes(
    KvDtype type) noexcept {
  switch (type) {
    case KvDtype::kQ8_0:
      return kKvQ8PayloadBytesPerBlock + kKvScaleBytesPerBlock;  // 34
    case KvDtype::kQ4_0:
      return kKvQ4PayloadBytesPerBlock + kKvScaleBytesPerBlock;  // 18
    case KvDtype::kFp16:
      return std::nullopt;
  }
  return std::nullopt;
}

/// Payload (code) bytes per block for a quantized dtype; nullopt for
/// fp16 (no blocks).
[[nodiscard]] constexpr std::optional<std::uint32_t> PayloadBytesPerBlock(
    KvDtype type) noexcept {
  switch (type) {
    case KvDtype::kQ8_0:
      return kKvQ8PayloadBytesPerBlock;
    case KvDtype::kQ4_0:
      return kKvQ4PayloadBytesPerBlock;
    case KvDtype::kFp16:
      return std::nullopt;
  }
  return std::nullopt;
}

namespace kv_layout_detail {

[[nodiscard]] constexpr std::optional<std::uint64_t> CheckedMul(
    std::uint64_t a, std::uint64_t b) noexcept {
  if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
    return std::nullopt;
  return a * b;
}

[[nodiscard]] constexpr std::optional<std::uint64_t> CheckedAdd(
    std::uint64_t a, std::uint64_t b) noexcept {
  if (b > std::numeric_limits<std::uint64_t>::max() - a) return std::nullopt;
  return a + b;
}

}  // namespace kv_layout_detail

/// Number of blocks in a row of `values` values. Exact under the
/// frozen group-32 rule: a quantized row whose value count is not a
/// multiple of 32 is REFUSED (nullopt) -- the governor takes neither
/// Gemma's host padding nor its device-side silent assumption (freeze
/// section 4). fp16 rows have no blocks: nullopt.
[[nodiscard]] constexpr std::optional<std::uint64_t> BlockCount(
    KvDtype type, std::uint64_t values) noexcept {
  if (type == KvDtype::kFp16) return std::nullopt;
  if (values % kKvBlockElements != 0) return std::nullopt;
  return values / kKvBlockElements;
}

/// Bytes of one row of `kv_dim` values stored as `type`, delegated
/// to the single block table mem::KvRowBytes (freeze sections 2 /
/// 3.3 invariant 1). nullopt is the refusal VALUE for geometry the
/// table cannot represent (KvRowBytes == 0 for kv_dim % 32 != 0 on a
/// quantized dtype); a genuinely empty row (kv_dim == 0) is 0 bytes.
[[nodiscard]] constexpr std::optional<std::uint64_t> RowBytes(
    KvDtype type, std::uint64_t kv_dim) noexcept {
  const std::uint64_t bytes =
      static_cast<std::uint64_t>(KvRowBytes(type, static_cast<std::size_t>(kv_dim)));
  if (bytes == 0 && kv_dim != 0) return std::nullopt;
  return bytes;
}

/// Frozen split-plane v2 payload offset (freeze section 3.2):
/// PayloadOffset(block) = block * 32, the byte offset of block
/// `block`'s codes within the row's payload plane. (The formula is
/// the q8_0 one named by the freeze; q4_0's 16-byte payload stride is
/// KQ-17 territory and is not computed here.)
[[nodiscard]] constexpr std::optional<std::uint64_t> PayloadOffset(
    std::uint64_t block) noexcept {
  return kv_layout_detail::CheckedMul(block, kKvQ8PayloadBytesPerBlock);
}

/// Frozen split-plane v2 scale offset (freeze section 3.2):
/// ScaleOffset(values, block) = BlockCount(values) * 32 + block * 2
/// -- the scale plane follows the WHOLE payload plane of the row.
/// Refuses (nullopt) when the row is unrepresentable under the
/// group-32 rule or when `block` is outside the row.
[[nodiscard]] constexpr std::optional<std::uint64_t> ScaleOffset(
    std::uint64_t values, std::uint64_t block) noexcept {
  const auto blocks = BlockCount(KvDtype::kQ8_0, values);
  if (!blocks.has_value() || block >= *blocks) return std::nullopt;
  const auto plane = kv_layout_detail::CheckedMul(*blocks, kKvQ8PayloadBytesPerBlock);
  const auto within = kv_layout_detail::CheckedMul(block, kKvScaleBytesPerBlock);
  if (!plane.has_value() || !within.has_value()) return std::nullopt;
  return kv_layout_detail::CheckedAdd(*plane, *within);
}

/// Positional configuration: the cache's positional identity
/// (freeze section 3.1). Designed NOW, including the rotation
/// epoch/theta snapshot fields (Vince section 4, roadmap 1.3 item
/// 2), even though v1's fixed config never increments the epoch, so
/// no later path retrofits identity. KQ-4 semantics: rotation_epoch
/// starts at 0 and v1 NEVER increments it; rotation_theta is the
/// theta snapshot in force at that epoch.
struct PositionalConfig {
  RopeVariant rope_variant = RopeVariant::kStandard;
  /// Channels participating in rotation (rotary dims).
  std::uint32_t rotary_dim = 0;
  /// True when RoPE pairs adjacent channels (interleaved pairing);
  /// false for half-split (NeoX-style) pairing.
  bool interleaved_pairing = false;
  /// Base frequency parameter (theta) of the fixed configuration.
  double rope_theta = 0.0;
  /// YaRN factor / scaling in force (1.0 = no scaling).
  double yarn_factor = 1.0;
  double yarn_alpha = 0.0;
  double yarn_beta = 0.0;
  /// Longest context this positional identity covers.
  std::uint64_t max_context = 0;
  /// Whether the positional configuration may change in place. v1 is
  /// fixed-config (KQ-4 Option A): false.
  bool mutable_config = false;
  /// Rotation epoch: starts at 0; v1 never increments it.
  std::uint64_t rotation_epoch = 0;
  /// Theta snapshot in force at `rotation_epoch`. Defaults (in the
  /// descriptor factory) to the fixed config's rope_theta.
  double rotation_theta = 0.0;
};

/// Kernel-compatibility dimension (freeze section 3.1): which kernel
/// identities are compatible with a descriptor instance. This is the
/// F-VE4 dispatch contract PREPARED, not frozen -- the freeze lands
/// when KQ-8/KQ-9 dispatch lands, so every flag defaults to false
/// (no compatibility claimed by this header).
struct KernelCompatibility {
  bool store = false;
  bool scalar_decode = false;
  bool split_prefill = false;
  bool wmma_stretch = false;
};

/// The immutable shared layout descriptor (freeze section 3).
/// Fields are const and there are no setters: a descriptor is made
/// once, through TryCreate (refusal is a VALUE), and never mutated.
/// K and V dtypes are INDEPENDENT fields from day one (roadmap 1.4
/// interim rule 1); no coupled single-enum dtype exists here. The
/// governor rung table is keyed on the (K, V) pair:
/// (fp16,fp16) -> (q8_0,q8_0) -> (q8_0,q4_0) -> (q4_0,q4_0).
struct KvLayoutDescriptor {
  const std::uint32_t format_version;
  const std::uint32_t layout_version;
  const PhysicalArrangement physical_arrangement;
  const std::uint32_t block_elements;
  const KvDtype k_dtype;
  const KvDtype v_dtype;
  // Geometry: kv_dim == kv_heads * head_dim (checked at creation).
  const std::uint32_t head_dim;
  const std::uint32_t kv_heads;
  const std::uint64_t kv_dim;
  const std::uint64_t capacity_tokens;
  const PositionalConfig positional;
  const ExecutionMode execution_mode;
  const KernelCompatibility kernel_compatibility;

  /// Row bytes for the K plane / V plane, from the single block
  /// table via RowBytes above; nullopt = refused geometry.
  [[nodiscard]] std::optional<std::uint64_t> KRowBytes() const noexcept {
    return RowBytes(k_dtype, kv_dim);
  }
  [[nodiscard]] std::optional<std::uint64_t> VRowBytes() const noexcept {
    return RowBytes(v_dtype, kv_dim);
  }

  /// Payload offset of `block` in a row of this descriptor. Refuses
  /// for any arrangement other than split-plane v2 (v1 offsets are
  /// never computed; freeze sections 1.2 / 3.2) and for blocks
  /// outside the row of the named dtype.
  [[nodiscard]] std::optional<std::uint64_t> PayloadOffsetFor(
      KvDtype type, std::uint64_t block) const noexcept {
    if (physical_arrangement != PhysicalArrangement::kSplitPlaneV2)
      return std::nullopt;
    const auto blocks = BlockCount(type, kv_dim);
    if (!blocks.has_value() || block >= *blocks) return std::nullopt;
    const auto payload = PayloadBytesPerBlock(type);
    if (!payload.has_value()) return std::nullopt;
    return kv_layout_detail::CheckedMul(block, *payload);
  }

  /// Scale offset of `block` in a row of this descriptor: the scale
  /// plane follows the whole payload plane of that dtype's row.
  [[nodiscard]] std::optional<std::uint64_t> ScaleOffsetFor(
      KvDtype type, std::uint64_t block) const noexcept {
    if (physical_arrangement != PhysicalArrangement::kSplitPlaneV2)
      return std::nullopt;
    const auto blocks = BlockCount(type, kv_dim);
    if (!blocks.has_value() || block >= *blocks) return std::nullopt;
    const auto payload = PayloadBytesPerBlock(type);
    if (!payload.has_value()) return std::nullopt;
    const auto plane = kv_layout_detail::CheckedMul(*blocks, *payload);
    const auto within =
        kv_layout_detail::CheckedMul(block, kKvScaleBytesPerBlock);
    if (!plane.has_value() || !within.has_value()) return std::nullopt;
    return kv_layout_detail::CheckedAdd(*plane, *within);
  }

  /// Byte offset where row `row` of the named dtype's plane begins:
  /// row * RowBytes, checked. K and V planes are separate
  /// allocations priced by this same descriptor (freeze section 3.2).
  /// Refuses rows at or beyond capacity_tokens.
  [[nodiscard]] std::optional<std::uint64_t> RowOffset(
      KvDtype type, std::uint64_t row) const noexcept {
    if (row >= capacity_tokens) return std::nullopt;
    const auto row_bytes = RowBytes(type, kv_dim);
    if (!row_bytes.has_value()) return std::nullopt;
    return kv_layout_detail::CheckedMul(row, *row_bytes);
  }

  /// Total reservation bytes of one plane at capacity: the figure
  /// the ledger prices. Freeze invariant (sections 2 / 3.3):
  /// StateBytesFor(pair) == allocator_reservation(pair) BY
  /// CONSTRUCTION, because this is the only accounting and the scale
  /// plane lives inside the row reservation.
  [[nodiscard]] std::optional<std::uint64_t> PlaneBytes(
      KvDtype type) const noexcept {
    const auto row_bytes = RowBytes(type, kv_dim);
    if (!row_bytes.has_value()) return std::nullopt;
    return kv_layout_detail::CheckedMul(*row_bytes, capacity_tokens);
  }

  /// Serialization compatibility (freeze section 3.1): snapshot /
  /// checkpoint identity folds in the dtype pair + format/layout
  /// version + geometry + positional config + execution mode (the
  /// qwen4exp CompatibilityIdentity marker pattern; KQ-11 owns the
  /// full identity slice). Two descriptors are serialization-
  /// compatible iff every folded input matches exactly. Cross-format
  /// restore is REFUSED BY NAME through this check, never converted
  /// silently: a false result names incompatibility, and no path in
  /// this header converts stored bytes between formats.
  [[nodiscard]] bool SerializationCompatibleWith(
      const KvLayoutDescriptor& other) const noexcept {
    return format_version == other.format_version &&
           layout_version == other.layout_version &&
           physical_arrangement == other.physical_arrangement &&
           block_elements == other.block_elements &&
           k_dtype == other.k_dtype && v_dtype == other.v_dtype &&
           head_dim == other.head_dim && kv_heads == other.kv_heads &&
           kv_dim == other.kv_dim &&
           capacity_tokens == other.capacity_tokens &&
           execution_mode == other.execution_mode &&
           positional.rope_variant == other.positional.rope_variant &&
           positional.rotary_dim == other.positional.rotary_dim &&
           positional.interleaved_pairing ==
               other.positional.interleaved_pairing &&
           positional.rope_theta == other.positional.rope_theta &&
           positional.yarn_factor == other.positional.yarn_factor &&
           positional.yarn_alpha == other.positional.yarn_alpha &&
           positional.yarn_beta == other.positional.yarn_beta &&
           positional.max_context == other.positional.max_context &&
           positional.mutable_config == other.positional.mutable_config &&
           positional.rotation_epoch == other.positional.rotation_epoch &&
           positional.rotation_theta == other.positional.rotation_theta;
  }
};

/// Inputs for TryCreate. rotation_theta defaults to rope_theta (the
/// fixed config's snapshot) when left at its sentinel of 0 and
/// rope_theta is nonzero -- see TryCreate.
struct KvLayoutDescriptorParams {
  KvDtype k_dtype = KvDtype::kFp16;
  KvDtype v_dtype = KvDtype::kFp16;
  std::uint32_t head_dim = 0;
  std::uint32_t kv_heads = 0;
  std::uint64_t capacity_tokens = 0;
  PositionalConfig positional{};
  ExecutionMode execution_mode = ExecutionMode::kOrdinary;
  KernelCompatibility kernel_compatibility{};
  PhysicalArrangement physical_arrangement =
      PhysicalArrangement::kSplitPlaneV2;
};

/// Creates the immutable descriptor, or refuses AS A VALUE
/// (nullopt) when: a dtype is not a KvDtype; the geometry is empty
/// or kv_heads * head_dim overflows 64 bits; a quantized dtype meets
/// kv_dim % 32 != 0 (the frozen refusal rule, freeze section 4); or
/// the arrangement is not split-plane v2 (v1 is expressible in the
/// enum but never shipped, so no v1 descriptor is created here).
[[nodiscard]] inline std::optional<KvLayoutDescriptor> TryCreateKvLayoutDescriptor(
    const KvLayoutDescriptorParams& params) noexcept {
  if (!IsKvDtype(params.k_dtype) || !IsKvDtype(params.v_dtype))
    return std::nullopt;
  if (params.physical_arrangement != PhysicalArrangement::kSplitPlaneV2)
    return std::nullopt;
  if (params.head_dim == 0 || params.kv_heads == 0) return std::nullopt;
  const auto kv_dim = kv_layout_detail::CheckedMul(params.head_dim, params.kv_heads);
  if (!kv_dim.has_value() || *kv_dim == 0) return std::nullopt;
  if (!RowBytes(params.k_dtype, *kv_dim).has_value() ||
      !RowBytes(params.v_dtype, *kv_dim).has_value())
    return std::nullopt;
  PositionalConfig positional = params.positional;
  if (positional.rotation_theta == 0.0 && positional.rope_theta != 0.0)
    positional.rotation_theta = positional.rope_theta;
  return KvLayoutDescriptor{
      /*format_version=*/kKvFormatVersion,
      /*layout_version=*/
      static_cast<std::uint32_t>(params.physical_arrangement),
      /*physical_arrangement=*/params.physical_arrangement,
      /*block_elements=*/kKvBlockElements,
      /*k_dtype=*/params.k_dtype,
      /*v_dtype=*/params.v_dtype,
      /*head_dim=*/params.head_dim,
      /*kv_heads=*/params.kv_heads,
      /*kv_dim=*/*kv_dim,
      /*capacity_tokens=*/params.capacity_tokens,
      /*positional=*/positional,
      /*execution_mode=*/params.execution_mode,
      /*kernel_compatibility=*/params.kernel_compatibility,
  };
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_KV_LAYOUT_DESCRIPTOR_HPP_
