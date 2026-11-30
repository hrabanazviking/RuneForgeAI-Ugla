#ifndef GUFO_MODELS_LLAMA_ROUTES_HPP_
#define GUFO_MODELS_LLAMA_ROUTES_HPP_

#include <cstddef>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <span>
#include <string_view>

#include "src/models/llama/weights.hpp"

namespace gufo::models::llama {

/// F3 route admission for the llama family (slice F3, stage 1).
///
/// BOUNDARY-LAW FINDING (gate evidence in F3_RECORD.md): the extension
/// isolation gates bar the llama extension from including or linking
/// the qwen family's hip_common (family libraries are claimed by their
/// owning extension's manifest; llama's manifest claims only
/// gufo_llama_config). The IQ/K decoder MATH therefore cannot be
/// shared at the HIP layer. What the tree DOES share by design is the
/// core CPU dequant library behind the public boundary header
/// <gufo/ext/experimental/ggml_dequant.hpp> -- the same canonical CPU
/// oracle the qwen tranches proved their GPU decoders bit-exact
/// against. The llama family owns its route TABLE here and decodes
/// through that public core surface; no qwen header is included and
/// no qwen symbol is referenced.
///
/// Admission rule, per type: a type is admitted for CPU decode iff
/// core's DequantizeRow covers it (the set below, each proven by the
/// parity battery in llama_routes_test against an independent
/// per-type decoder call). GPU (HIP) decode routes are NOT admitted
/// for any type in F3: LlamaHasGpuDecodeRoute stays false and the
/// forward refuses GPU execution by name rather than falling back
/// silently. Prefill on the CPU path runs the same dequant route
/// row-by-row (the dense pattern's BF16-dequant fallback analogue:
/// dequantize-then-GEMM in fp32); there is no separate native prefill
/// kernel claim.
[[nodiscard]] bool LlamaHasCpuDecodeRoute(core::GgmlType type) noexcept;

/// Named route for a type, e.g. "cpu-dequant/iq2_s"; empty when the
/// type has no admitted route (callers refuse by name, fail closed).
[[nodiscard]] std::string_view LlamaCpuDecodeRouteName(
    core::GgmlType type) noexcept;

/// Dequantizes one row of `tensor` (row index `row`, `columns`
/// elements) into `out` through the admitted CPU route. Returns false
/// -- and writes nothing -- when the type has no admitted route or the
/// row does not fit the tensor's storage. This is the ONLY row-decode
/// entry point the llama forward uses, so an unrouted type can never
/// be silently decoded as another type (rule L-5's forward half).
[[nodiscard]] bool LlamaDequantizeRow(const LlamaTensorRef& tensor,
                                      std::size_t row, std::size_t columns,
                                      std::span<float> out) noexcept;

/// Embedding lookup through the admitted route: copies token `token`'s
/// embedding row (hidden_size elements) into `out`, dispatching on the
/// EMBEDDING tensor's own type (rule L-5). False when unrouted.
[[nodiscard]] bool LlamaEmbedToken(const LlamaModelWeights& weights,
                                   std::uint32_t token,
                                   std::span<float> out) noexcept;

/// y = W x for a bound projection tensor (rows = out features,
/// columns = in features) through the admitted CPU route: each row is
/// dequantized via LlamaDequantizeRow and dotted in fp32. False when
/// any row's type is unrouted.
[[nodiscard]] bool LlamaMatVec(const LlamaTensorRef& tensor,
                               std::span<const float> x, std::size_t rows,
                               std::size_t columns, std::span<float> y);

}  // namespace gufo::models::llama

#endif  // GUFO_MODELS_LLAMA_ROUTES_HPP_
