#ifndef GUFO_MODELS_QWEN_HIP_DETAIL_ATTENTION_POLICY_HPP_
#define GUFO_MODELS_QWEN_HIP_DETAIL_ATTENTION_POLICY_HPP_

#include <cstddef>
#include <cstdint>
#include <utility>

#include "src/families/qwen/hip_common/execution_policy.hpp"

namespace gufo::hip::detail {

inline constexpr std::size_t kOptimizedAttentionMinBatch{1024};
inline constexpr std::uint32_t kTiledAttentionQueryHeads{24};
inline constexpr std::uint32_t kTiledAttentionKvHeads{4};
inline constexpr std::uint32_t kTiledAttentionHeadDim{256};
inline constexpr std::uint32_t kTiledAttentionZenQueryHeads{32};
inline constexpr std::uint32_t kTiledAttentionZenKvHeads{8};
inline constexpr std::uint32_t kTiledAttentionZenHeadDim{128};
inline constexpr std::size_t kSplitKDecodeAttentionMinContext{128};
inline constexpr std::uint32_t kSplitKDecodeAttentionMaxSplits{32};
inline constexpr std::uint32_t kFusedQkNormMaxHeadDim{256};

// gfx1151 has 64 KiB LDS per workgroup. The baseline also reserves one
// float per reduction lane, so a full 16K score row already exceeds it.
[[nodiscard]] constexpr bool BatchedAttentionScoresFitLds(
    std::size_t sequence_length) noexcept {
  return sequence_length <= (64 * 1024 / sizeof(float) - 256);
}

struct AttentionSupportParams {
  std::size_t batch_size{0};
  std::uint32_t start_pos{0};
  std::uint32_t max_context{0};
  std::uint32_t num_heads{0};
  std::uint32_t num_kv_heads{0};
  std::uint32_t head_dim{0};
  bool has_k_cache_f16{false};
  bool has_v_cache_f16{false};
};

// F16-086: per-kernel admission is structural, not remembered. Each
// prefill kernel owns exactly one predicate, and each predicate reads
// its admitted shapes from its own compile-time table below -- widening
// one kernel's admission never edits another kernel's table. A shape
// admitted by no table and not admitted by the online leg is classified
// PrefillAttentionKernel::kNone by ClassifyPrefillAttention and falls
// back LOUDLY: prefill dispatch records a `prefill_unadmitted` telemetry
// record (F16-081) before the baseline launcher throws, and the policy
// test fails on any table or classification drift.
struct AttentionShape {
  std::uint32_t num_heads{0};
  std::uint32_t num_kv_heads{0};
  std::uint32_t head_dim{0};
  [[nodiscard]] constexpr bool operator==(
      const AttentionShape&) const noexcept = default;
};

inline constexpr AttentionShape kWmmaAttentionShapes[]{
    {kTiledAttentionQueryHeads, kTiledAttentionKvHeads,
     kTiledAttentionHeadDim}};
inline constexpr AttentionShape kTiledAttentionShapes[]{
    {kTiledAttentionQueryHeads, kTiledAttentionKvHeads,
     kTiledAttentionHeadDim},
    {kTiledAttentionZenQueryHeads, kTiledAttentionZenKvHeads,
     kTiledAttentionZenHeadDim}};
// The online (bounded-memory) leg of the baseline launcher instantiates
// exactly one head_dim; every other shape at a context whose score row
// overflows LDS is admitted nowhere.
inline constexpr std::uint32_t kOnlineAttentionHeadDim{256};

template <std::size_t N>
[[nodiscard]] constexpr bool ShapeInTable(
    const AttentionShape (&table)[N],
    const AttentionSupportParams& params) noexcept {
  const AttentionShape shape{params.num_heads, params.num_kv_heads,
                             params.head_dim};
  for (const AttentionShape& entry : table) {
    if (entry == shape) {
      return true;
    }
  }
  return false;
}

// The runtime conditions every table-admitted prefill kernel shares:
// a non-empty batch that fits the context, on F16 cache planes.
[[nodiscard]] constexpr bool AttentionRuntimeAdmitted(
    const AttentionSupportParams& params) noexcept {
  return params.batch_size != 0 &&
         static_cast<std::size_t>(params.start_pos) + params.batch_size <=
             params.max_context &&
         params.has_k_cache_f16 && params.has_v_cache_f16;
}

[[nodiscard]] constexpr bool ShouldAttemptOptimizedAttention(
    std::size_t visible_context) noexcept {
  return visible_context >= kOptimizedAttentionMinBatch;
}

// opt-c010-qk-rope-kv: fuse per-head Q/K RMSNorm, RoPE, and the KV-cache write
// into a single kernel per token (decode) / per token row (prefill). Flip to
// false to revert to the unfused chain (PerHeadRMSNorm x2 + RoPE +
// WriteKVCache*), which stays wired as the independent reference.
[[nodiscard]] constexpr bool ShouldFuseQKNormRoPEKvWrite(
    const QwenExecutionPolicy& policy) noexcept {
  return policy.fuse_qk_norm_rope_kv;
}

[[nodiscard]] constexpr bool ShouldFuseQKNormRoPEKvWrite() noexcept {
  return ShouldFuseQKNormRoPEKvWrite(QwenExecutionPolicy::Production());
}

[[nodiscard]] constexpr std::uint32_t SelectDecodeAttentionSplitCount(
    std::size_t sequence_length) noexcept {
  if (sequence_length < kSplitKDecodeAttentionMinContext) {
    return 1;
  }
  return kSplitKDecodeAttentionMaxSplits;
}

[[nodiscard]] constexpr bool IsFusedQkNormSupported(
    std::uint32_t head_dim) noexcept {
  return head_dim != 0 && head_dim <= kFusedQkNormMaxHeadDim;
}

/// F16-072: the graph-capture decode launch
/// (attention_decode_graph.hip LaunchAttention) instantiates only
/// head_dim {128, 256}; every other head_dim launches NOTHING there.
/// Graph eligibility must therefore reject those shapes so decode
/// runs the eager step, whose baseline kernel computes any head_dim
/// -- before this predicate existed, a 64/96 qwen shape admitted to
/// graph capture would have decoded through a silent no-op.
[[nodiscard]] constexpr bool IsGraphDecodeAttentionSupported(
    std::uint32_t head_dim) noexcept {
  return head_dim == 128 || head_dim == 256;
}

[[nodiscard]] constexpr bool IsSplitKDecodeAttentionSupported(
    std::size_t sequence_length, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim) noexcept {
  return SelectDecodeAttentionSplitCount(sequence_length) > 1 &&
         num_heads != 0 && num_kv_heads != 0 &&
         (num_heads % num_kv_heads) == 0 && head_dim == 256;
}

[[nodiscard]] constexpr std::size_t DecodeAttentionScratchElements(
    std::uint32_t num_heads, std::uint32_t head_dim) noexcept {
  return static_cast<std::size_t>(num_heads) * kSplitKDecodeAttentionMaxSplits *
         (static_cast<std::size_t>(head_dim) + 2);
}

[[nodiscard]] constexpr bool IsTiledAttentionSupported(
    const AttentionSupportParams& params) noexcept {
  return AttentionRuntimeAdmitted(params) &&
         ShapeInTable(kTiledAttentionShapes, params);
}

// WMMA attention stays specialised to the original 24/4/256 shape; the
// tiled path's wider admission must not leak into it.
[[nodiscard]] constexpr bool IsWmmaAttentionSupported(
    const AttentionSupportParams& params) noexcept {
  return AttentionRuntimeAdmitted(params) &&
         ShapeInTable(kWmmaAttentionShapes, params);
}

/// The online leg of the baseline launcher (attention_batched.hip):
/// when the score row overflows LDS, the bounded-memory online kernel
/// is instantiated only for kOnlineAttentionHeadDim with a valid GQA
/// grouping. This predicate is the single source for that condition;
/// the launcher throws on exactly its negation.
[[nodiscard]] constexpr bool IsOnlineAttentionSupported(
    const AttentionSupportParams& params) noexcept {
  const std::size_t visible_context =
      static_cast<std::size_t>(params.start_pos) + params.batch_size;
  return !BatchedAttentionScoresFitLds(visible_context) &&
         params.head_dim == kOnlineAttentionHeadDim &&
         params.num_heads != 0 && params.num_kv_heads != 0 &&
         (params.num_heads % params.num_kv_heads) == 0;
}

enum class PrefillAttentionKernel : std::uint8_t {
  kWmma,
  kTiled,
  kOnline,
  kBaseline,
  kNone,
};

/// Predicate-level admission, in prefill dispatch order (WMMA, tiled,
/// baseline): kOnline / kBaseline are the baseline launcher's two legs,
/// split by the LDS score-row bound. Launcher-level declines (scratch,
/// workspace) still fall through exactly as before; kNone is the loud
/// case -- no kernel admits the shape at this context, and the baseline
/// launcher will throw rather than compute it.
[[nodiscard]] constexpr PrefillAttentionKernel ClassifyPrefillAttention(
    const AttentionSupportParams& params) noexcept {
  if (IsWmmaAttentionSupported(params)) {
    return PrefillAttentionKernel::kWmma;
  }
  // GEM-10 / REG-021: the tiled road owns its table shapes at every
  // visible context, including the short leg below 1024. The 1024
  // floor was a dispatch policy, not a kernel limit: the tiled
  // kernel's own admission (IsTiledAttentionSupported) carries no
  // context floor, its grid is ceil(batch/16) query tiles by
  // per-KV-head blocks, and its key loop tiles the visible prefix in
  // 64-row steps -- exact at short contexts (kernel-level proof: the
  // backend-ops tile leg at batch 128 and chunked 64+64). Until this
  // slice the floor kept every <1024 qwen3 (32,8,128) prefill on the
  // scalar-class baseline leg. ShouldAttemptOptimizedAttention keeps
  // its 1024 meaning for the kernel-bench gate that reads it.
  if (IsTiledAttentionSupported(params)) {
    return PrefillAttentionKernel::kTiled;
  }
  const std::size_t visible_context =
      static_cast<std::size_t>(params.start_pos) + params.batch_size;
  if (!BatchedAttentionScoresFitLds(visible_context)) {
    return IsOnlineAttentionSupported(params)
               ? PrefillAttentionKernel::kOnline
               : PrefillAttentionKernel::kNone;
  }
  return PrefillAttentionKernel::kBaseline;
}

/// The row-split recurrence needs two scratch planes and a 128 x 128 state
/// tile.
[[nodiscard]] constexpr bool ShouldUseSsmRowSplitRecurrence(
    bool shape_supported, bool scratch_ready) noexcept {
  return shape_supported && scratch_ready;
}

/// Executes the existing prefill attention fallback chain without virtual
/// dispatch: tiled, then the baseline implementation. GEM-10 / REG-021:
/// the tiled attempt is gated on the shape's own admission predicate
/// (IsTiledAttentionSupported), not on a visible-context floor, so a
/// table shape takes the tiled road at short contexts too; a shape the
/// table does not admit goes straight to the baseline leg, exactly as
/// the floored dispatch did for it.
template<typename TiledLauncher, typename BaselineLauncher>
inline void DispatchPrefillAttention(const AttentionSupportParams& params,
                                     TiledLauncher&& launch_tiled,
                                     BaselineLauncher&& launch_baseline) {
  if (IsTiledAttentionSupported(params)) {
    if (std::forward<TiledLauncher>(launch_tiled)()) {
      return;
    }
  }
  std::forward<BaselineLauncher>(launch_baseline)();
}

}  // namespace gufo::hip::detail

#endif  // GUFO_MODELS_QWEN_HIP_DETAIL_ATTENTION_POLICY_HPP_
