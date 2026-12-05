#ifndef GUFO_FAMILIES_LLAMA_KERNELS_OPS_HPP_
#define GUFO_FAMILIES_LLAMA_KERNELS_OPS_HPP_

// Host launchers for the llama family's own HIP kernels (slice F4).
// Compiled only in HIP builds; consumers guard with ENGINE_ENABLE_HIP.

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::llama_hip {

/// Dequantizes `num_elements` of a row-major tensor (starting at the
/// tensor base `src`) into fp32 `dst`. Admitted for the F4 GPU route
/// set (F32 + the Sub16 quant types); false for anything else.
bool LaunchLlamaDequantize(const void* src, core::GgmlType type,
                           std::size_t num_elements, float* dst,
                           hipStream_t stream);

/// y[r] = dot(W_row_r, x) for a quantized or F32 tensor (rows x K).
/// Quantized rows run packed through QuantWarpBlockDot (decode-direct);
/// F32 runs a dense warp dot. False when the type has no GPU route.
bool LaunchLlamaGemv(const void* w, core::GgmlType type, const float* x,
                     std::size_t rows, std::size_t k, float* y,
                     hipStream_t stream);

/// Batched dense GEMM over a PRE-DEQUANTIZED fp32 weight matrix:
/// y[t*rows + r] = dot(W[r], x[t*K]) for t in [0, tokens). This is the
/// prefill dequant-fallback surface (weights dequantized once via
/// LaunchLlamaDequantize, then dense math).
bool LaunchLlamaDenseGemm(const float* w, const float* x, std::size_t rows,
                          std::size_t k, std::size_t tokens, float* y,
                          hipStream_t stream);

/// out = rmsnorm(x, w) in place-safe form (out may alias x), one row of
/// `n` elements. `w` is an F32 norm tensor.
bool LaunchLlamaRmsNorm(const float* x, const float* w, float eps,
                        std::size_t n, float* out, hipStream_t stream);

/// Interleaved-pairing RoPE (the family's proven file layout, F3) over
/// `vectors` head vectors of `head_dim`, at position `pos`.
bool LaunchLlamaRopeInterleaved(float* vecs, std::size_t vectors,
                                std::uint32_t head_dim,
                                std::uint32_t rotary_dim, std::uint32_t pos,
                                float theta, hipStream_t stream);

/// The scaled form (slice M1): ggml YaRN parameters from the file
/// (freq_scale = 1/factor, ext_factor, attn_factor, yarn correction
/// dims in pair space) plus a post-rotation multiplier applied to
/// every lane (the attention-temperature Q scale; 1.0 for K and for
/// files without the tuning). With freq_scale 1 / ext_factor 0 /
/// attn_factor 1 / post_scale 1 this is exactly
/// LaunchLlamaRopeInterleaved.
bool LaunchLlamaRopeInterleavedScaled(float* vecs, std::size_t vectors,
                                      std::uint32_t head_dim,
                                      std::uint32_t rotary_dim,
                                      std::uint32_t pos, float theta,
                                      float freq_scale, float ext_factor,
                                      float attn_factor, float corr_low,
                                      float corr_high, float post_scale,
                                      hipStream_t stream);

/// F16-070: the wide-head register-blocked accumulator's shape
/// predicate. LaunchLlamaAttention dispatches head_dim {64, 96, 128,
/// 256} (96 added by F16-072)
/// to templated instantiations whose block width equals head_dim (a
/// scalar-register accumulator per thread); every other head_dim
/// takes the generic AttentionKernel<0> at this block width.
inline constexpr std::uint32_t kLlamaAttentionGenericBlockWidth{64};
/// A generic-launch head is processed in block-width panels; each
/// panel's accumulator is one scalar register per thread. The panel
/// count is capped so the unrolled panel set stays register-resident
/// (the dynamically indexed array it replaces spills to local
/// memory -- the ~2.2x trap recorded in llama_ops.hip).
inline constexpr std::uint32_t kLlamaAttentionWideHeadMaxPanels{16};

[[nodiscard]] inline constexpr std::uint32_t LlamaAttentionBlockWidth(
    std::uint32_t head_dim) noexcept {
  return (head_dim == 96 || head_dim == 128 || head_dim == 256)
             ? head_dim
             : kLlamaAttentionGenericBlockWidth;
}

/// True when LaunchLlamaAttention's kernel for `head_dim` accumulates
/// through the register-blocked panel set: wider than one block width
/// (so the scalar path cannot apply) but within the panel cap (wider
/// heads keep the legacy array accumulator, unchanged).
[[nodiscard]] inline constexpr bool LlamaAttentionUsesRegisterBlockedAccumulator(
    std::uint32_t head_dim) noexcept {
  const std::uint32_t block = LlamaAttentionBlockWidth(head_dim);
  return head_dim > block &&
         head_dim <= block * kLlamaAttentionWideHeadMaxPanels;
}

/// Single-query causal attention for one token at position `pos`:
/// q is [num_heads x head_dim]; K/V caches are
/// [kv_head][max_context][head_dim] for THIS layer; out is
/// [num_heads x head_dim]. head_dim dispatch set {64, 96, 128, 256}
/// + generic -- 64 is a real instantiation, never a no-op (F4 audit).
bool LaunchLlamaAttention(const float* q, const float* k_cache,
                          const float* v_cache, std::uint32_t num_heads,
                          std::uint32_t num_kv_heads, std::uint32_t head_dim,
                          std::uint32_t pos, std::uint32_t max_context,
                          float* out, hipStream_t stream);

/// F16-091: batched prefill attention for head_dim {64, 96}: q is
/// [token_count][num_heads x head_dim] for the consecutive positions
/// pos0 .. pos0+token_count-1 (all of whose K/V rows must already be
/// stored in the caches); out has the same layout as q. Each output
/// row is byte-identical to the per-token LaunchLlamaAttention call
/// for that position. Returns false (declines) for any other
/// head_dim, an empty batch, or the F16-074 DPP experiment -- the
/// caller then keeps the per-token loop.
bool LaunchLlamaPrefillAttention(const float* q, const float* k_cache,
                                 const float* v_cache,
                                 std::uint32_t num_heads,
                                 std::uint32_t num_kv_heads,
                                 std::uint32_t head_dim, std::uint32_t pos0,
                                 std::uint32_t token_count,
                                 std::uint32_t max_context, float* out,
                                 hipStream_t stream);

/// F16-092: GQA-aware group-batched prefill attention for head_dim
/// 128: one block per (token, kv_head) walks the position tiles once
/// for the whole GQA group (group in {2, 4, 6, 8}), loading each KV
/// tile once per group instead of once per query head. Outputs round
/// within the A-111 band of the per-token LaunchLlamaAttention oracle
/// (1024-position online-softmax tiles). Returns false (declines)
/// for any other head_dim or group, an empty batch, or the F16-074
/// DPP experiment -- the caller then keeps the F16-091 batched road
/// or the per-token loop.
bool LaunchLlamaPrefillGqaAttention(const float* q, const float* k_cache,
                                    const float* v_cache,
                                    std::uint32_t num_heads,
                                    std::uint32_t num_kv_heads,
                                    std::uint32_t head_dim, std::uint32_t pos0,
                                    std::uint32_t token_count,
                                    std::uint32_t max_context, float* out,
                                    hipStream_t stream);

/// Batched RMS norm: `rows` independent rows of `n` elements each.
bool LaunchLlamaRmsNormRows(const float* x, const float* w, float eps,
                            std::size_t n, std::size_t rows, float* out,
                            hipStream_t stream);

/// Stores T tokens of K/V (row-major [T][kv_width]) into this layer's
/// caches ([kv_head][max_context][head_dim]) at positions pos0.. .
bool LaunchLlamaStoreKv(const float* k_src, const float* v_src,
                        float* k_cache, float* v_cache,
                        std::uint32_t num_kv_heads, std::uint32_t head_dim,
                        std::uint32_t pos0, std::uint32_t tokens,
                        std::uint32_t max_context, hipStream_t stream);

/// out[i] = silu(gate[i]) * up[i], elementwise over n.
bool LaunchLlamaSiluMul(const float* gate, const float* up, std::size_t n,
                        float* out, hipStream_t stream);

/// a[i] += b[i], elementwise over n.
bool LaunchLlamaAddInPlace(float* a, const float* b, std::size_t n,
                           hipStream_t stream);

/// Copies row `token` of a (possibly quantized) embedding tensor into
/// fp32 `out` (hidden elements) through the GPU decode route.
bool LaunchLlamaEmbedRow(const void* embd, core::GgmlType type,
                         std::uint32_t token, std::size_t hidden, float* out,
                         hipStream_t stream);

}  // namespace gufo::llama_hip

#endif  // defined(ENGINE_ENABLE_HIP)
#endif  // GUFO_FAMILIES_LLAMA_KERNELS_OPS_HPP_
