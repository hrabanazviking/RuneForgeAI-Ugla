#ifndef GUFO_MEM_KV_LEDGER_PRICING_HPP_
#define GUFO_MEM_KV_LEDGER_PRICING_HPP_

// KQ-2 ledger pricing for quantized KV dtypes (q8_0 / q4_0).
//
// PRICING IS NOT CAPABILITY: nothing here probes, admits, stamps or
// executes a dtype. This header only answers "what would a session's
// state cost if its KV rows were stored as dtype X" in the allocator's
// own arithmetic, so a reservation quoted for a quantized dtype can
// never drift from the bytes a session built from that dtype's layout
// would actually charge. Admission capability stays exactly where it
// was (ProbeKvDtypeSupport / CreateSession / AdmissionDtype).
//
// Two figures, never to be confused:
//  * RAW bytes (KvPairRawBytes): tokens * layers * (K row + V row),
//    no page rounding. The ledger-table / reporting figure.
//  * RESERVATION bytes (KvPairReservationBytes,
//    StateAccount::BytesForKvDtype): the same regions priced through
//    StateAccount::BytesFor, i.e. after RowsFor (margin, compression)
//    and RegionPageBytes (2 MiB page rounding). This is the figure a
//    budget may be charged.
//
// The reservation guarantee is BY CONSTRUCTION: KvPairReservationBytes
// builds a temporary StateAccount from the substituted shapes and
// returns its BytesFor(tokens) -- there is no second arithmetic to
// drift. A temporary account charges nothing (its need is zero and it
// is never Claimed), so constructing one is pure arithmetic.
//
// Refusal is a VALUE: a dtype/geometry KvRowBytes cannot represent
// (returns 0, e.g. kv_dim not divisible by 32 for a quantized type)
// prices as SIZE_MAX (never fits), never as zero (free).
// All multiplications/additions here are checked and saturate to
// SIZE_MAX on overflow.

#include <cstddef>
#include <limits>
#include <vector>

#include "src/mem/account.hpp"
#include "src/mem/kv_dtype_policy.hpp"

namespace gufo::mem {

/// Checked 64-bit arithmetic: saturates to SIZE_MAX on overflow.
[[nodiscard]] constexpr std::size_t CheckedAddSat(std::size_t a,
                                                  std::size_t b) noexcept {
  return b > std::numeric_limits<std::size_t>::max() - a
             ? std::numeric_limits<std::size_t>::max()
             : a + b;
}
[[nodiscard]] constexpr std::size_t CheckedMulSat(std::size_t a,
                                                  std::size_t b) noexcept {
  return a != 0 && b > std::numeric_limits<std::size_t>::max() / a
             ? std::numeric_limits<std::size_t>::max()
             : a * b;
}

/// `shape_template` re-priced as one KV region stored as `dtype`:
/// the returned shape is the template with row_bytes replaced by
/// KvRowBytes(dtype, kv_dim). The caller marks a region as KV by
/// calling this -- nothing is inferred from the template's own
/// row_bytes. `kv_dim` is explicit (elements per K or V row) because
/// a template row may pack several heads/planes and cannot be halved
/// blindly. A refused geometry yields row_bytes == 0; callers treat
/// that as unpriceable (see KvPairReservationBytes' SIZE_MAX).
[[nodiscard]] inline RegionShape PriceKvRegion(RegionShape shape_template,
                                               KvDtype dtype,
                                               std::size_t kv_dim) noexcept {
  shape_template.row_bytes = KvRowBytes(dtype, kv_dim);
  return shape_template;
}

/// One region handed to KvPairReservationBytes: a shape template plus
/// the tokens_per_row StateAccount would carry for it (1 for K/V, the
/// compression ratio for compressed rows).
struct PricedRegion {
  RegionShape shape{};
  std::size_t tokens_per_row{1};
};

/// Reservation bytes (post-page-rounding) for `tokens` tokens of a
/// session whose K regions are stored as `k_dtype` and V regions as
/// `v_dtype`, with `other_regions` priced unchanged and the session's
/// `margin_tokens` margin. k_regions / v_regions are fp16 (or any)
/// templates: only their geometry (rows, segments, stride) is read;
/// row_bytes is substituted via PriceKvRegion(dtype, kv_dim).
/// Returns SIZE_MAX when either dtype cannot represent kv_dim.
[[nodiscard]] inline std::size_t KvPairReservationBytes(
    const std::vector<PricedRegion>& k_regions,
    const std::vector<PricedRegion>& v_regions,
    const std::vector<PricedRegion>& other_regions, std::size_t margin_tokens,
    std::size_t tokens, KvDtype k_dtype, KvDtype v_dtype, std::size_t kv_dim) {
  if (KvRowBytes(k_dtype, kv_dim) == 0 || KvRowBytes(v_dtype, kv_dim) == 0)
    return std::numeric_limits<std::size_t>::max();
  StateAccount account(margin_tokens);
  const auto add = [&account](const PricedRegion& region) {
    account.AddRegion(region.shape, region.tokens_per_row, [](std::size_t) {});
  };
  for (const auto& region : k_regions) {
    PricedRegion priced = region;
    priced.shape = PriceKvRegion(region.shape, k_dtype, kv_dim);
    add(priced);
  }
  for (const auto& region : v_regions) {
    PricedRegion priced = region;
    priced.shape = PriceKvRegion(region.shape, v_dtype, kv_dim);
    add(priced);
  }
  for (const auto& region : other_regions)
    add(region);
  return account.BytesFor(tokens);
}

/// Raw bytes (NO page rounding) of one token-layer K+V pair summed
/// over `tokens` and `layers`: tokens * layers * (KvRowBytes(k_dtype,
/// kv_dim) + KvRowBytes(v_dtype, kv_dim)), checked/saturating.
/// SIZE_MAX when either row is unrepresentable. For ledger tables and
/// reporting; budgets charge KvPairReservationBytes instead.
[[nodiscard]] constexpr std::size_t KvPairRawBytes(std::size_t tokens,
                                                   std::size_t layers,
                                                   std::size_t kv_dim,
                                                   KvDtype k_dtype,
                                                   KvDtype v_dtype) noexcept {
  const std::size_t k_row = KvRowBytes(k_dtype, kv_dim);
  const std::size_t v_row = KvRowBytes(v_dtype, kv_dim);
  if (k_row == 0 || v_row == 0)
    return std::numeric_limits<std::size_t>::max();
  return CheckedMulSat(CheckedMulSat(tokens, layers),
                       CheckedAddSat(k_row, v_row));
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_KV_LEDGER_PRICING_HPP_
