#ifndef GUFO_MEM_KV_Q8_ORACLE_HPP_
#define GUFO_MEM_KV_Q8_ORACLE_HPP_

// KQ-3: the CPU q8_0 oracle -- the deterministic reference quantizer
// of freeze F-VE3. Every GPU quantize-on-write store (KQ-6) and every
// parity test (KQ-8/KQ-9/KQ-12) judges against THIS implementation,
// never against a re-derivation. It implements the KQ-1 frozen
// numerical contract exactly (hidden_files/kq1/KQ-1-FORMAT-SPEC-AND-
// DESCRIPTOR-FREEZE.md, sections 2.1/3.2/4):
//
//   block  = 32 consecutive values along the row (head_dim direction)
//   scale  = amax / 127, amax computed in fp32, scale STORED fp16
//   code   = clamp(round(x / scale_fp32), -127, 127)
//   dequant = code * scale_stored (fp16 bits promoted to fp32)
//   zero group: amax == 0 -> scale 0, codes 0; no division by scale
//     occurs on any path.
//   rounding: round-half-away-from-zero (std::round == GGML roundf),
//     stated here so the behaviour vs the GGML reference is testable.
//   nonfinite input is NEVER silently converted: quantize refuses
//     with kNonfiniteInput and writes nothing.
//   rows are written whole; kv_dim % 32 != 0 is REFUSED
//     (kRefusedGeometry), matching KvRowBytes == 0 -- the Gemma host
//     header's padded tail block is deliberately NOT taken (KQ-1 s4).
//
// Physical layout: split-plane v2 (the KQ-1 freeze). Per row, the
// payload plane (all blocks' 32 codes, block order) is followed by
// the scale plane (all blocks' fp16 scales, same order). Row bytes
// come from KvRowBytes (the KQ-2 ledger's single block table) --
// this header is not a second accounting scheme (F-V1/F-V2).
//
// Quantize divides by the fp32 scale (the GGML/Gemma-device shape);
// dequantize multiplies by the STORED fp16 scale, so the honest
// per-element error bound carries the storage term (KQ-1 s2.1):
//   |x - x_hat| <= d/2 + 127 * |d - d_stored|
// The clamp is load-bearing, not decorative: it is the contract's
// guarantee that no code ever leaves [-127, 127] (the 127-not-128
// trap), whatever a future caller feeds the block quantizer.
//
// Header-only, no exceptions: refusals are VALUES (house style).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#include "src/mem/kv_dtype_policy.hpp"

namespace gufo::mem {

inline constexpr std::size_t kQ8BlockValues = 32;
inline constexpr std::size_t kQ8BlockBytes = 34;  // 32 codes + fp16 scale

enum class Q8Status {
  kOk,
  kNonfiniteInput,   // NaN or +-Inf present; nothing was written
  kRefusedGeometry,  // row size 0 or not divisible by 32
  kNullArgument,
};

/// fp16 (binary16) bit conversion, round-to-nearest-even, subnormals
/// both ways -- the same algorithm as the Gemma format header's host
/// conversion, restated here because src/mem may not include the
/// extension header (package boundary, tests/mem mem_boundary_test).
[[nodiscard]] inline std::uint16_t Q8Fp16BitsFromFloat(float value) noexcept {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000U;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 112;
  const std::uint32_t mant = bits & 0x7FFFFFU;
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U |
                                      (mant != 0 ? 0x200U : 0U));
  }
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    const std::uint32_t m = mant | 0x800000U;
    const int shift = 14 - exp;
    std::uint32_t half = m >> shift;
    const std::uint32_t rest = m & ((1U << shift) - 1U);
    const std::uint32_t halfway = 1U << (shift - 1);
    if (rest > halfway || (rest == halfway && (half & 1U) != 0)) ++half;
    return static_cast<std::uint16_t>(sign | half);
  }
  std::uint32_t half = (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
  const std::uint32_t rest = mant & 0x1FFFU;
  if (rest > 0x1000U || (rest == 0x1000U && (half & 1U) != 0)) ++half;
  return static_cast<std::uint16_t>(sign | half);
}

[[nodiscard]] inline float Q8FloatFromFp16Bits(std::uint16_t half) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(half & 0x8000U) << 16);
  const std::uint32_t exp = (half >> 10) & 0x1FU;
  const std::uint32_t mant = half & 0x3FFU;
  std::uint32_t bits;
  if (exp == 0x1FU) {
    bits = sign | 0x7F800000U | (mant << 13);
  } else if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      std::uint32_t m = mant;
      std::int32_t e = -14;
      while ((m & 0x400U) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFU;
      bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else {
    bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

/// Blocks in a row of `values` values. Precondition of every offset
/// below: values % 32 == 0 (the frozen refusal rule); the row API
/// enforces it, the block API is only called under it.
[[nodiscard]] constexpr std::size_t Q8BlockCount(std::size_t values) noexcept {
  return values / kQ8BlockValues;
}

/// Row bytes from the ledger's block table (KvRowBytes): 0 when the
/// geometry is refused. The oracle prices nothing by any other road.
[[nodiscard]] constexpr std::size_t Q8RowBytes(std::size_t values) noexcept {
  return KvRowBytes(KvDtype::kQ8_0, values);
}

/// Frozen offset arithmetic (KQ-1 s3.2, split-plane v2).
[[nodiscard]] constexpr std::size_t Q8PayloadOffset(std::size_t block) noexcept {
  return block * kQ8BlockValues;
}
[[nodiscard]] constexpr std::size_t Q8ScaleOffset(std::size_t values,
                                                  std::size_t block) noexcept {
  return Q8BlockCount(values) * kQ8BlockValues + block * 2;
}

/// The KQ-1 error bound for one block, given its fp32 scale and the
/// stored (fp16-rounded) scale: |x - x_hat| <= d/2 + 127*|d - d_stored|.
/// A zero group has bound 0. When the fp16 store underflows d to 0
/// (amax below ~7.6e-6), dequantization yields zeros and the honest
/// bound is amax itself; callers use Q8BlockErrorBound on the fp32
/// scale BEFORE storage for that case -- see the oracle test.
[[nodiscard]] inline float Q8ErrorBound(float scale_fp32,
                                        float scale_stored) noexcept {
  return scale_fp32 * 0.5F + 127.0F * std::fabs(scale_fp32 - scale_stored);
}

/// Quantizes one 32-value block. On kNonfiniteInput nothing is
/// written (codes/scale_bits untouched), so a refused block can
/// never masquerade as plausible integers downstream.
[[nodiscard]] inline Q8Status QuantizeQ8Block(const float* values,
                                              std::uint8_t* codes,
                                              std::uint16_t* scale_bits) noexcept {
  if (values == nullptr || codes == nullptr || scale_bits == nullptr)
    return Q8Status::kNullArgument;
  float amax = 0.0F;
  for (std::size_t i = 0; i < kQ8BlockValues; ++i) {
    if (!std::isfinite(values[i])) return Q8Status::kNonfiniteInput;
    amax = std::max(amax, std::fabs(values[i]));
  }
  if (amax == 0.0F) {  // zero-group rule: no division by the scale
    for (std::size_t i = 0; i < kQ8BlockValues; ++i) codes[i] = 0;
    *scale_bits = 0;
    return Q8Status::kOk;
  }
  const float scale = amax / 127.0F;
  for (std::size_t i = 0; i < kQ8BlockValues; ++i) {
    const float q = std::round(values[i] / scale);
    const float clamped = std::clamp(q, -127.0F, 127.0F);  // 127, never 128
    codes[i] = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(clamped));
  }
  *scale_bits = Q8Fp16BitsFromFloat(scale);
  return Q8Status::kOk;
}

/// Inverse of QuantizeQ8Block: value = int8 code * stored scale.
/// A zero scale yields zeros; no division occurs on any read path.
inline void DequantizeQ8Block(const std::uint8_t* codes,
                              std::uint16_t scale_bits, float* values) noexcept {
  const float scale = Q8FloatFromFp16Bits(scale_bits);
  for (std::size_t i = 0; i < kQ8BlockValues; ++i) {
    values[i] = static_cast<float>(static_cast<std::int8_t>(codes[i])) * scale;
  }
}

/// Quantizes a whole row into `out` (Q8RowBytes(row.size()) bytes,
/// split-plane v2). Whole-row writes only: a size that is 0 or not
/// divisible by 32 is kRefusedGeometry and a row containing a
/// nonfinite value is kNonfiniteInput; on any refusal `out` is
/// untouched (the scan completes before the first byte is written).
[[nodiscard]] inline Q8Status QuantizeQ8Row(std::span<const float> row,
                                            std::uint8_t* out) noexcept {
  if (out == nullptr) return Q8Status::kNullArgument;
  if (row.empty() || row.size() % kQ8BlockValues != 0)
    return Q8Status::kRefusedGeometry;
  for (const float v : row)
    if (!std::isfinite(v)) return Q8Status::kNonfiniteInput;
  const std::size_t blocks = Q8BlockCount(row.size());
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint16_t scale_bits = 0;
    const Q8Status st = QuantizeQ8Block(row.data() + b * kQ8BlockValues,
                                        out + Q8PayloadOffset(b), &scale_bits);
    if (st != Q8Status::kOk) return st;  // unreachable post-scan; kept honest
    const std::size_t so = Q8ScaleOffset(row.size(), b);
    out[so] = static_cast<std::uint8_t>(scale_bits & 0xFFU);
    out[so + 1] = static_cast<std::uint8_t>(scale_bits >> 8);
  }
  return Q8Status::kOk;
}

/// Inverse of QuantizeQ8Row. Same geometry refusal; stored bytes are
/// always decodable (any bit pattern is a valid code/scale pair).
[[nodiscard]] inline Q8Status DequantizeQ8Row(const std::uint8_t* in,
                                              std::span<float> row) noexcept {
  if (in == nullptr) return Q8Status::kNullArgument;
  if (row.empty() || row.size() % kQ8BlockValues != 0)
    return Q8Status::kRefusedGeometry;
  const std::size_t blocks = Q8BlockCount(row.size());
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::size_t so = Q8ScaleOffset(row.size(), b);
    const auto scale_bits = static_cast<std::uint16_t>(
        in[so] | (static_cast<std::uint16_t>(in[so + 1]) << 8));
    DequantizeQ8Block(in + Q8PayloadOffset(b), scale_bits,
                      row.data() + b * kQ8BlockValues);
  }
  return Q8Status::kOk;
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_KV_Q8_ORACLE_HPP_
