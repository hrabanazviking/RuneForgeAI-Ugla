// Llama-family HIP quant decoders (slice F4, stage 1).
//
// BOUNDARY LAW (F3 determination, carried honestly to the kernel
// layer): the extension-isolation gates bar the llama extension from
// including or linking the qwen family's hip_common, so the llama
// family OWNS this instantiation of the Sub16 decoder math. The math
// itself is dictated by the GGUF block formats and the canonical CPU
// oracle (src/core/quant/ggml_dequant.cpp + ggml_iq_grids.inc, the
// shared core surface both families prove against); it is transcribed
// here under the llama family's own namespace and target, and F4's
// parity battery (llama_hip_quant_ops_test) proves every admitted
// type BIT-EXACT against that CPU oracle on real pinned blocks +
// PRNG blocks. No qwen header is included; no qwen symbol is used.
//
#ifndef GUFO_FAMILIES_LLAMA_HIP_QUANT_OPS_HPP_
#define GUFO_FAMILIES_LLAMA_HIP_QUANT_OPS_HPP_

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>

namespace gufo::llama_hip {

// Shared quantized block layouts + quant row-dot helpers for the decode and
// prefill GPU paths, matching the CPU oracles in ggml_dequant.cpp.

// block_q8_0 layout: {__half d; int8_t qs[32];}, 34 bytes, QK=32. Dominant
// quant in the Q8_K_L model.
constexpr std::size_t kQ8_0BlockSize = 32;

struct Q8_0Block {
  __half d;
  std::int8_t qs[kQ8_0BlockSize];
};
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

// opt-r4-q5k-q6k: block_q5_K layout ({half d; half dmin; uint8 scales[12];
// uint8 qh[32]; uint8 qs[128]; }, 176 bytes, QK_K=256). Dequant-to-fp path:
// Q5KValue read a fp16 d/dmin and the packed 4-bit qs + qh sign bits, then
// apply the (scale, min) pair from GetQKScaleMin. Requires K % 256 == 0.
constexpr std::size_t kQ5KBlockSize = 256;

struct Q5KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q5KBlock) == 176, "block_q5_K must be 176 bytes");

// opt-r4-q5k-q6k: block_q6_K layout ({uint8 ql[128]; uint8 qh[64]; int8
// scales[16]; half d; }, 210 bytes, QK_K=256). Dequant-to-fp path: Q6KValue
// reads a fp16 d and the packed 4-bit ql + 2-bit qh, then applies the int8
// scale. Requires K % 256 == 0.
constexpr std::size_t kQ6KBlockSize = 256;

struct Q6KBlock {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  __half d;
};
static_assert(sizeof(Q6KBlock) == 210, "block_q6_K must be 210 bytes");

// opt-c1xx-q8k-gemv: block_q8_K layout ({ float d; int8_t qs[256];
// int16_t bsums[16]; }, 292 bytes, QK_K=256). The dot runs AT Q8, not by
// casting weights to fp16: each 256-wide fp32 x block is quantized in-register
// to int8 (d_x = max|x|, scale = d_x/127) and accumulated as an int32 integer
// MAC with qs; the single fp scale (d_w * scale_x) is applied at block end.
// Requires K % 256 == 0.
constexpr std::size_t kQ8KBlockSize = 256;

struct Q8KBlock {
  float d;
  std::int8_t qs[kQ8KBlockSize];
  std::int16_t bsums[16];
};
static_assert(sizeof(Q8KBlock) == 292, "block_q8_K must be 292 bytes");

// opt-q4kxl: the Unsloth UD-Q4_K_XL Qwen3.8-27B shard mixes Q5_K, IQ4_XS,
// Q4_K, Q6_K, IQ4_NL, Q3_K, IQ3_S and Q8_0. Pre-dequantizing the K-quants to
// BF16 the way the Q8_K_XL loader does would turn a 17.5 GB shard back into
// 54 GB and throw away the whole reason for using Q4, so every one of these
// types is decoded in-kernel from its packed form.

// block_q4_K layout ({half d; half dmin; uint8 scales[12]; uint8 qs[128];},
// 144 bytes, QK_K=256). Eight 32-wide sub-blocks, each with a 6-bit scale and
// a 6-bit minimum: value = d*sc*q - dmin*m.
constexpr std::size_t kQ4KBlockSize = 256;

struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

// block_q3_K layout ({uint8 hmask[32]; uint8 qs[64]; uint8 scales[12];
// half d;}, 110 bytes, QK_K=256). Sixteen 16-wide sub-blocks; the scale is a
// 6-bit biased value and the quant is 2 low bits plus an inverted high bit.
constexpr std::size_t kQ3KBlockSize = 256;

struct Q3KBlock {
  std::uint8_t hmask[32];
  std::uint8_t qs[64];
  std::uint8_t scales[12];
  __half d;
};
static_assert(sizeof(Q3KBlock) == 110, "block_q3_K must be 110 bytes");

// block_iq4_nl layout ({half d; uint8 qs[16];}, 18 bytes, QK=32). Non-linear
// 4-bit codebook, one scale per 32 elements.
constexpr std::size_t kIQ4NLBlockSize = 32;

struct IQ4NLBlock {
  __half d;
  std::uint8_t qs[16];
};
static_assert(sizeof(IQ4NLBlock) == 18, "block_iq4_nl must be 18 bytes");

// block_iq4_xs layout ({half d; uint16 scales_h; uint8 scales_l[4];
// uint8 qs[128];}, 136 bytes, QK_K=256). Same codebook as IQ4_NL with eight
// 6-bit sub-block scales split across scales_l (low 4) and scales_h (high 2).
constexpr std::size_t kIQ4XSBlockSize = 256;

struct IQ4XSBlock {
  __half d;
  std::uint16_t scales_h;
  std::uint8_t scales_l[4];
  std::uint8_t qs[128];
};
static_assert(sizeof(IQ4XSBlock) == 136, "block_iq4_xs must be 136 bytes");

// block_iq3_s layout ({half d; uint8 qs[64]; uint8 qh[8]; uint8 signs[32];
// uint8 scales[4];}, 110 bytes, QK_K=256). Each group of four elements is one
// entry of the 512-word grid; signs are carried per group of eight.
constexpr std::size_t kIQ3SBlockSize = 256;

struct IQ3SBlock {
  __half d;
  std::uint8_t qs[64];
  std::uint8_t qh[8];
  std::uint8_t signs[32];
  std::uint8_t scales[4];
};
static_assert(sizeof(IQ3SBlock) == 110, "block_iq3_s must be 110 bytes");

// t1-iq (Aesir -> Gufo transplant T1a): block_iq2_xs layout ({half d;
// uint16 qs[32]; uint8 scales[8];}, 74 bytes, QK=256). Each uint16 packs a
// nine-bit grid index (low) and a seven-bit sign group (high); the scale
// nibble is shared by the two 16-element halves of each 32-element group.
constexpr std::size_t kIQ2XSBlockSize = 256;

struct IQ2XSBlock {
  __half d;
  std::uint16_t qs[32];
  std::uint8_t scales[8];
};
static_assert(sizeof(IQ2XSBlock) == 74, "block_iq2_xs must be 74 bytes");

// t1-iq: block_iq2_s layout ({half d; uint8 qs[32]; uint8 signs[32];
// uint8 qh[8]; uint8 scales[8];}, 82 bytes, QK=256). The grid index is ten
// bits: qs is the low byte and two bits of qh per group of eight.
constexpr std::size_t kIQ2SBlockSize = 256;

struct IQ2SBlock {
  __half d;
  std::uint8_t qs[32];
  std::uint8_t signs[32];
  std::uint8_t qh[8];
  std::uint8_t scales[8];
};
static_assert(sizeof(IQ2SBlock) == 82, "block_iq2_s must be 82 bytes");

// t1-iq: block_iq3_xxs layout ({half d; uint8 qs[64]; uint32 aux[8];},
// 98 bytes, QK=256). Each aux word carries four seven-bit sign groups and
// a four-bit scale in its top bits, one word per 32 elements. The aux
// words sit at byte offset 66, unaligned, so they are stored as bytes and
// loaded with memcpy in the decoder.
constexpr std::size_t kIQ3XXSBlockSize = 256;

struct IQ3XXSBlock {
  __half d;
  std::uint8_t qs[64];
  std::uint8_t scales_and_signs[32];
};
static_assert(sizeof(IQ3XXSBlock) == 98, "block_iq3_xxs must be 98 bytes");

// t1-dense: block_q2_K layout ({uint8 scales[16]; uint8 qs[64]; half d;
// half dmin;}, 84 bytes, QK=256). Scales pack a 4-bit scale (low nibble)
// and a 4-bit minimum (high nibble) per 32-element group; qs packs four
// 2-bit values per byte. Present on a few ffn_down tensors of the pinned
// IQ2_XS dense artifact.
constexpr std::size_t kQ2KBlockSize = 256;

struct Q2KBlock {
  std::uint8_t scales[16];
  std::uint8_t qs[64];
  __half d;
  __half dmin;
};
static_assert(sizeof(Q2KBlock) == 84, "block_q2_K must be 84 bytes");

// t1-iq1 (T1 second tranche): block_iq1_s layout ({half d; uint8 qs[32];
// uint16 qh[8];}, 50 bytes, QK=256). Each qh word carries three grid-high
// bit-triples (one per group of eight), a three-bit scale in bits 12..14
// and the delta sign in bit 15; the grid itself is the shared IQ1 grid
// (kDeviceIq1sGridGpu below). Mirrors CPU DequantizeIQ1_S.
constexpr std::size_t kIQ1SBlockSize = 256;

struct IQ1SBlock {
  __half d;
  std::uint8_t qs[32];
  std::uint16_t qh[8];
};
static_assert(sizeof(IQ1SBlock) == 50, "block_iq1_s must be 50 bytes");

// t1-iq1: block_iq1_m layout ({uint8 qs[32]; uint8 qh[16]; uint16
// scales[4];}, 56 bytes, QK=256). There is no leading d: the F16 super-
// block scale is reassembled from the top nibbles of the four scale
// words, which also carry twelve three-bit scales (two per 32-element
// group). qh bytes carry the grid highs and one delta sign per group of
// eight. Mirrors CPU DequantizeIQ1_M.
constexpr std::size_t kIQ1MBlockSize = 256;

struct IQ1MBlock {
  std::uint8_t qs[32];
  std::uint8_t qh[16];
  std::uint16_t scales[4];
};
static_assert(sizeof(IQ1MBlock) == 56, "block_iq1_m must be 56 bytes");

// t1-iq1 (companion admission): block_iq2_xxs layout ({half d; uint8
// qs[64];}, 66 bytes, QK=256). Per 32 elements: four grid-index bytes
// and an unaligned aux word (four seven-bit sign groups + a four-bit
// scale in the top bits). The pinned Zen IQ1_S / IQ1_M artifacts carry
// IQ2_XXS x36 (the attn_output projections), so this tranche's serving
// gate cannot load without it; the decoder mirrors CPU
// DequantizeIQ2_XXS and the U1 audit verified this arithmetic.
constexpr std::size_t kIQ2XXSBlockSize = 256;

struct IQ2XXSBlock {
  __half d;
  std::uint8_t qs[64];
};
static_assert(sizeof(IQ2XXSBlock) == 66, "block_iq2_xxs must be 66 bytes");

// Non-linear 4-bit codebook shared by IQ4_NL and IQ4_XS. Mirrors
// quant::kValuesIq4Nl (kvalues_iq4nl in ggml-common.h).
__device__ inline constexpr std::int8_t kDeviceValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// opt-r2-q8_0: type-aware quant block geometry helpers so RowDot can own the
// per-type row stride (bytes per block and elements per block).
__device__ inline std::size_t QuantBlockBytes(core::GgmlType t) {
  switch (t) {
    case core::GgmlType::kQ8_0:
      return sizeof(Q8_0Block);
    case core::GgmlType::kQ8_K:
      return sizeof(Q8KBlock);
    case core::GgmlType::kQ5_K:
      return sizeof(Q5KBlock);
    case core::GgmlType::kQ6_K:
      return sizeof(Q6KBlock);
    case core::GgmlType::kQ4_K:
      return sizeof(Q4KBlock);
    case core::GgmlType::kQ3_K:
      return sizeof(Q3KBlock);
    case core::GgmlType::kIQ4_NL:
      return sizeof(IQ4NLBlock);
    case core::GgmlType::kIQ4_XS:
      return sizeof(IQ4XSBlock);
    case core::GgmlType::kIQ3_S:
      return sizeof(IQ3SBlock);
    case core::GgmlType::kIQ2_XS:
      return sizeof(IQ2XSBlock);
    case core::GgmlType::kIQ2_S:
      return sizeof(IQ2SBlock);
    case core::GgmlType::kIQ3_XXS:
      return sizeof(IQ3XXSBlock);
    case core::GgmlType::kQ2_K:
      return sizeof(Q2KBlock);
    case core::GgmlType::kIQ1_S:
      return sizeof(IQ1SBlock);
    case core::GgmlType::kIQ1_M:
      return sizeof(IQ1MBlock);
    case core::GgmlType::kIQ2_XXS:
      return sizeof(IQ2XXSBlock);
    default:
      return 0;
  }
}

__device__ inline std::size_t QuantBlockQK(core::GgmlType t) {
  switch (t) {
    case core::GgmlType::kQ8_0:
      return kQ8_0BlockSize;
    case core::GgmlType::kQ8_K:
      return kQ8KBlockSize;
    case core::GgmlType::kQ5_K:
      return kQ5KBlockSize;
    case core::GgmlType::kQ6_K:
      return kQ6KBlockSize;
    case core::GgmlType::kQ4_K:
      return kQ4KBlockSize;
    case core::GgmlType::kQ3_K:
      return kQ3KBlockSize;
    case core::GgmlType::kIQ4_NL:
      return kIQ4NLBlockSize;
    case core::GgmlType::kIQ4_XS:
      return kIQ4XSBlockSize;
    case core::GgmlType::kIQ3_S:
      return kIQ3SBlockSize;
    case core::GgmlType::kIQ2_XS:
      return kIQ2XSBlockSize;
    case core::GgmlType::kIQ2_S:
      return kIQ2SBlockSize;
    case core::GgmlType::kIQ3_XXS:
      return kIQ3XXSBlockSize;
    case core::GgmlType::kQ2_K:
      return kQ2KBlockSize;
    case core::GgmlType::kIQ1_S:
      return kIQ1SBlockSize;
    case core::GgmlType::kIQ1_M:
      return kIQ1MBlockSize;
    case core::GgmlType::kIQ2_XXS:
      return kIQ2XXSBlockSize;
    default:
      return 0;
  }
}

// opt-r4-q5k-q6k: unpack the (scale, minimum) pair for Q5_K from the packed
// 12-byte scales array. index 0..7; mirrors CPU GetQ4ScaleMin in
// ggml_dequant.cpp (Q5_K uses the same scale/min encoding as Q4_K).
template<bool SharedScales = false>
__device__ inline void GetQKScaleMin(std::size_t index,
                                     const std::uint8_t* packed,
                                     std::uint8_t& sc,
                                     std::uint8_t& m) noexcept {
  // Batched projections amortize one extra byte load across token rows and
  // benefit from avoiding divergent execution of the two encodings. Scalar
  // GEMV keeps the fewer-load spelling.
  if constexpr (SharedScales) {
    const std::size_t base = index & 3U;
    const unsigned low = packed[base];
    const unsigned middle = packed[base + 4];
    const unsigned high = packed[base + 8];
    const unsigned upper_mask = 0U - static_cast<unsigned>(index >> 2U);
    const unsigned lower_scale = low & 63U;
    const unsigned upper_scale = (high & 15U) | ((low >> 6U) << 4U);
    const unsigned lower_minimum = middle & 63U;
    const unsigned upper_minimum = (high >> 4U) | ((middle >> 6U) << 4U);
    sc = static_cast<std::uint8_t>(lower_scale ^
                                   ((lower_scale ^ upper_scale) & upper_mask));
    m = static_cast<std::uint8_t>(
        lower_minimum ^ ((lower_minimum ^ upper_minimum) & upper_mask));
    return;
  }
  if (index < 4) {
    sc = packed[index] & 0x3FU;
    m = packed[index + 4] & 0x3FU;
    return;
  }
  sc = static_cast<std::uint8_t>((packed[index + 4] & 0x0FU) |
                                 ((packed[index - 4] >> 6U) << 4U));
  m = static_cast<std::uint8_t>((packed[index + 4] >> 4U) |
                                ((packed[index] >> 6U) << 4U));
}

// opt-r4-q5k-q6k: dequantize one Q5_K element (index i in [0,256)) to fp32.
// Mirrors CPU Q5Value in ggml_dequant.cpp exactly.
__device__ inline float Q5KValue(const Q5KBlock& block,
                                 std::size_t index) noexcept {
  const std::size_t gg = index / 64;  // 0..3
  const std::size_t wv = index % 64;  // 0..63
  const std::size_t lane = wv % 32;   // 0..31
  const bool lohalf = (wv < 32);
  const std::uint8_t qb = block.qs[(gg * 32) + lane];
  const std::uint8_t quant4 = lohalf ? (qb & 0x0FU) : (qb >> 4U);
  const int bit = static_cast<int>(2 * gg) + (lohalf ? 0 : 1);  // 0..7
  const std::uint8_t quant = static_cast<std::uint8_t>(
      quant4 + (((block.qh[lane] >> bit) & 1U) ? 16U : 0U));  // 0..31
  const std::size_t sis = (2 * gg) + (lohalf ? 0 : 1);        // 0..7
  std::uint8_t sc = 0;
  std::uint8_t m = 0;
  GetQKScaleMin(sis, block.scales, sc, m);
  return __half2float(block.d) * static_cast<float>(sc) *
             static_cast<float>(quant) -
         __half2float(block.dmin) * static_cast<float>(m);
}

// opt-r4-q5k-q6k: dequantize one Q6_K element (index i in [0,256)) to fp32.
// Mirrors CPU Q6Value in ggml_dequant.cpp exactly.
__device__ inline float Q6KValue(const Q6KBlock& block,
                                 std::size_t index) noexcept {
  const std::size_t half = index / 128;
  const std::size_t within = index % 128;
  const std::size_t segment = within / 32;
  const std::size_t lane = within % 32;
  const std::size_t ql_base = half * 64;
  const std::uint8_t qh_byte = block.qh[(half * 32) + lane];

  std::uint8_t low = 0;
  std::uint8_t high = 0;
  switch (segment) {
    case 0:
      low = block.ql[ql_base + lane] & 0x0FU;
      high = (qh_byte >> 0U) & 0x03U;
      break;
    case 1:
      low = block.ql[ql_base + 32 + lane] & 0x0FU;
      high = (qh_byte >> 2U) & 0x03U;
      break;
    case 2:
      low = block.ql[ql_base + lane] >> 4U;
      high = (qh_byte >> 4U) & 0x03U;
      break;
    default:
      low = block.ql[ql_base + 32 + lane] >> 4U;
      high = (qh_byte >> 6U) & 0x03U;
      break;
  }
  const std::size_t scale_index = (half * 8) + (lane / 16) + (segment * 2);
  const int quant = static_cast<int>((high << 4U) | low) - 32;
  return __half2float(block.d) * static_cast<float>(block.scales[scale_index]) *
         static_cast<float>(quant);
}

// opt-q4kxl: 512-entry IQ3_S grid, verbatim from ggml-common.h. Each word packs
// four uint8 magnitudes for one group of four elements.
__device__ inline constexpr std::uint32_t kDeviceIq3sGrid[512] = {
    0x01010101U, 0x01010103U, 0x01010105U, 0x0101010bU, 0x0101010fU,
    0x01010301U, 0x01010303U, 0x01010305U, 0x01010309U, 0x0101030dU,
    0x01010501U, 0x01010503U, 0x0101050bU, 0x01010707U, 0x01010901U,
    0x01010905U, 0x0101090bU, 0x0101090fU, 0x01010b03U, 0x01010b07U,
    0x01010d01U, 0x01010d05U, 0x01010f03U, 0x01010f09U, 0x01010f0fU,
    0x01030101U, 0x01030103U, 0x01030105U, 0x01030109U, 0x01030301U,
    0x01030303U, 0x0103030bU, 0x01030501U, 0x01030507U, 0x0103050fU,
    0x01030703U, 0x0103070bU, 0x01030909U, 0x01030d03U, 0x01030d0bU,
    0x01030f05U, 0x01050101U, 0x01050103U, 0x0105010bU, 0x0105010fU,
    0x01050301U, 0x01050307U, 0x0105030dU, 0x01050503U, 0x0105050bU,
    0x01050701U, 0x01050709U, 0x01050905U, 0x0105090bU, 0x0105090fU,
    0x01050b03U, 0x01050b07U, 0x01050f01U, 0x01050f07U, 0x01070107U,
    0x01070303U, 0x0107030bU, 0x01070501U, 0x01070505U, 0x01070703U,
    0x01070707U, 0x0107070dU, 0x01070909U, 0x01070b01U, 0x01070b05U,
    0x01070d0fU, 0x01070f03U, 0x01070f0bU, 0x01090101U, 0x01090307U,
    0x0109030fU, 0x01090503U, 0x01090509U, 0x01090705U, 0x01090901U,
    0x01090907U, 0x01090b03U, 0x01090f01U, 0x010b0105U, 0x010b0109U,
    0x010b0501U, 0x010b0505U, 0x010b050dU, 0x010b0707U, 0x010b0903U,
    0x010b090bU, 0x010b090fU, 0x010b0d0dU, 0x010b0f07U, 0x010d010dU,
    0x010d0303U, 0x010d0307U, 0x010d0703U, 0x010d0b05U, 0x010d0f03U,
    0x010f0101U, 0x010f0105U, 0x010f0109U, 0x010f0501U, 0x010f0505U,
    0x010f050dU, 0x010f0707U, 0x010f0b01U, 0x010f0b09U, 0x03010101U,
    0x03010103U, 0x03010105U, 0x03010109U, 0x03010301U, 0x03010303U,
    0x03010307U, 0x0301030bU, 0x0301030fU, 0x03010501U, 0x03010505U,
    0x03010703U, 0x03010709U, 0x0301070dU, 0x03010b09U, 0x03010b0dU,
    0x03010d03U, 0x03010f05U, 0x03030101U, 0x03030103U, 0x03030107U,
    0x0303010dU, 0x03030301U, 0x03030309U, 0x03030503U, 0x03030701U,
    0x03030707U, 0x03030903U, 0x03030b01U, 0x03030b05U, 0x03030f01U,
    0x03030f0dU, 0x03050101U, 0x03050305U, 0x0305030bU, 0x0305030fU,
    0x03050501U, 0x03050509U, 0x03050705U, 0x03050901U, 0x03050907U,
    0x03050b0bU, 0x03050d01U, 0x03050f05U, 0x03070103U, 0x03070109U,
    0x0307010fU, 0x03070301U, 0x03070307U, 0x03070503U, 0x0307050fU,
    0x03070701U, 0x03070709U, 0x03070903U, 0x03070d05U, 0x03070f01U,
    0x03090107U, 0x0309010bU, 0x03090305U, 0x03090309U, 0x03090703U,
    0x03090707U, 0x03090905U, 0x0309090dU, 0x03090b01U, 0x03090b09U,
    0x030b0103U, 0x030b0301U, 0x030b0307U, 0x030b0503U, 0x030b0701U,
    0x030b0705U, 0x030b0b03U, 0x030d0501U, 0x030d0509U, 0x030d050fU,
    0x030d0909U, 0x030d090dU, 0x030f0103U, 0x030f0107U, 0x030f0301U,
    0x030f0305U, 0x030f0503U, 0x030f070bU, 0x030f0903U, 0x030f0d05U,
    0x030f0f01U, 0x05010101U, 0x05010103U, 0x05010107U, 0x0501010bU,
    0x0501010fU, 0x05010301U, 0x05010305U, 0x05010309U, 0x0501030dU,
    0x05010503U, 0x05010507U, 0x0501050fU, 0x05010701U, 0x05010705U,
    0x05010903U, 0x05010907U, 0x0501090bU, 0x05010b01U, 0x05010b05U,
    0x05010d0fU, 0x05010f01U, 0x05010f07U, 0x05010f0bU, 0x05030101U,
    0x05030105U, 0x05030301U, 0x05030307U, 0x0503030fU, 0x05030505U,
    0x0503050bU, 0x05030703U, 0x05030709U, 0x05030905U, 0x05030b03U,
    0x05050103U, 0x05050109U, 0x0505010fU, 0x05050503U, 0x05050507U,
    0x05050701U, 0x0505070fU, 0x05050903U, 0x05050b07U, 0x05050b0fU,
    0x05050f03U, 0x05050f09U, 0x05070101U, 0x05070105U, 0x0507010bU,
    0x05070303U, 0x05070505U, 0x05070509U, 0x05070703U, 0x05070707U,
    0x05070905U, 0x05070b01U, 0x05070d0dU, 0x05090103U, 0x0509010fU,
    0x05090501U, 0x05090507U, 0x05090705U, 0x0509070bU, 0x05090903U,
    0x05090f05U, 0x05090f0bU, 0x050b0109U, 0x050b0303U, 0x050b0505U,
    0x050b070fU, 0x050b0901U, 0x050b0b07U, 0x050b0f01U, 0x050d0101U,
    0x050d0105U, 0x050d010fU, 0x050d0503U, 0x050d0b0bU, 0x050d0d03U,
    0x050f010bU, 0x050f0303U, 0x050f050dU, 0x050f0701U, 0x050f0907U,
    0x050f0b01U, 0x07010105U, 0x07010303U, 0x07010307U, 0x0701030bU,
    0x0701030fU, 0x07010505U, 0x07010703U, 0x07010707U, 0x0701070bU,
    0x07010905U, 0x07010909U, 0x0701090fU, 0x07010b03U, 0x07010d07U,
    0x07010f03U, 0x07030103U, 0x07030107U, 0x0703010bU, 0x07030309U,
    0x07030503U, 0x07030507U, 0x07030901U, 0x07030d01U, 0x07030f05U,
    0x07030f0dU, 0x07050101U, 0x07050305U, 0x07050501U, 0x07050705U,
    0x07050709U, 0x07050b01U, 0x07070103U, 0x07070301U, 0x07070309U,
    0x07070503U, 0x07070507U, 0x0707050fU, 0x07070701U, 0x07070903U,
    0x07070907U, 0x0707090fU, 0x07070b0bU, 0x07070f07U, 0x07090107U,
    0x07090303U, 0x0709030dU, 0x07090505U, 0x07090703U, 0x07090b05U,
    0x07090d01U, 0x07090d09U, 0x070b0103U, 0x070b0301U, 0x070b0305U,
    0x070b050bU, 0x070b0705U, 0x070b0909U, 0x070b0b0dU, 0x070b0f07U,
    0x070d030dU, 0x070d0903U, 0x070f0103U, 0x070f0107U, 0x070f0501U,
    0x070f0505U, 0x070f070bU, 0x09010101U, 0x09010109U, 0x09010305U,
    0x09010501U, 0x09010509U, 0x0901050fU, 0x09010705U, 0x09010903U,
    0x09010b01U, 0x09010f01U, 0x09030105U, 0x0903010fU, 0x09030303U,
    0x09030307U, 0x09030505U, 0x09030701U, 0x0903070bU, 0x09030907U,
    0x09030b03U, 0x09030b0bU, 0x09050103U, 0x09050107U, 0x09050301U,
    0x0905030bU, 0x09050503U, 0x09050707U, 0x09050901U, 0x09050b0fU,
    0x09050d05U, 0x09050f01U, 0x09070109U, 0x09070303U, 0x09070307U,
    0x09070501U, 0x09070505U, 0x09070703U, 0x0907070bU, 0x09090101U,
    0x09090105U, 0x09090509U, 0x0909070fU, 0x09090901U, 0x09090f03U,
    0x090b010bU, 0x090b010fU, 0x090b0503U, 0x090b0d05U, 0x090d0307U,
    0x090d0709U, 0x090d0d01U, 0x090f0301U, 0x090f030bU, 0x090f0701U,
    0x090f0907U, 0x090f0b03U, 0x0b010105U, 0x0b010301U, 0x0b010309U,
    0x0b010505U, 0x0b010901U, 0x0b010909U, 0x0b01090fU, 0x0b010b05U,
    0x0b010d0dU, 0x0b010f09U, 0x0b030103U, 0x0b030107U, 0x0b03010bU,
    0x0b030305U, 0x0b030503U, 0x0b030705U, 0x0b030f05U, 0x0b050101U,
    0x0b050303U, 0x0b050507U, 0x0b050701U, 0x0b05070dU, 0x0b050b07U,
    0x0b070105U, 0x0b07010fU, 0x0b070301U, 0x0b07050fU, 0x0b070909U,
    0x0b070b03U, 0x0b070d0bU, 0x0b070f07U, 0x0b090103U, 0x0b090109U,
    0x0b090501U, 0x0b090705U, 0x0b09090dU, 0x0b0b0305U, 0x0b0b050dU,
    0x0b0b0b03U, 0x0b0b0b07U, 0x0b0d0905U, 0x0b0f0105U, 0x0b0f0109U,
    0x0b0f0505U, 0x0d010303U, 0x0d010307U, 0x0d01030bU, 0x0d010703U,
    0x0d010707U, 0x0d010d01U, 0x0d030101U, 0x0d030501U, 0x0d03050fU,
    0x0d030d09U, 0x0d050305U, 0x0d050709U, 0x0d050905U, 0x0d050b0bU,
    0x0d050d05U, 0x0d050f01U, 0x0d070101U, 0x0d070309U, 0x0d070503U,
    0x0d070901U, 0x0d09050bU, 0x0d090907U, 0x0d090d05U, 0x0d0b0101U,
    0x0d0b0107U, 0x0d0b0709U, 0x0d0b0d01U, 0x0d0d010bU, 0x0d0d0901U,
    0x0d0f0303U, 0x0d0f0307U, 0x0f010101U, 0x0f010109U, 0x0f01010fU,
    0x0f010501U, 0x0f010505U, 0x0f01070dU, 0x0f010901U, 0x0f010b09U,
    0x0f010d05U, 0x0f030105U, 0x0f030303U, 0x0f030509U, 0x0f030907U,
    0x0f03090bU, 0x0f050103U, 0x0f050109U, 0x0f050301U, 0x0f05030dU,
    0x0f050503U, 0x0f050701U, 0x0f050b03U, 0x0f070105U, 0x0f070705U,
    0x0f07070bU, 0x0f070b07U, 0x0f090103U, 0x0f09010bU, 0x0f090307U,
    0x0f090501U, 0x0f090b01U, 0x0f0b0505U, 0x0f0b0905U, 0x0f0d0105U,
    0x0f0d0703U, 0x0f0f0101U,
};

// t1-iq: device copies of the IQ2/IQ3_XXS grid + sign tables, values
// verbatim from src/core/quant/ggml_iq_grids.inc (the CPU oracle tables).
__device__ inline constexpr std::uint8_t kDeviceKsignsIq2xs[128] = {
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

__device__ inline constexpr std::uint64_t kDeviceIq2xsGrid[512] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192bULL,
    0x0808080808192b19ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192bULL,
    0x0808080819082b19ULL, 0x0808080819190808ULL, 0x080808081919082bULL, 0x0808080819191919ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x080808082b080808ULL,
    0x080808082b08082bULL, 0x080808082b081919ULL, 0x080808082b082b08ULL, 0x080808082b190819ULL,
    0x080808082b191908ULL, 0x080808082b192b19ULL, 0x080808082b2b0808ULL, 0x0808081908080819ULL,
    0x0808081908081908ULL, 0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL,
    0x080808190819082bULL, 0x0808081908191919ULL, 0x0808081908192b08ULL, 0x0808081908192b2bULL,
    0x08080819082b0819ULL, 0x08080819082b1908ULL, 0x0808081919080808ULL, 0x080808191908082bULL,
    0x0808081919081919ULL, 0x0808081919082b08ULL, 0x0808081919190819ULL, 0x0808081919191908ULL,
    0x08080819192b0808ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL, 0x080808192b081908ULL,
    0x080808192b190808ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b08081919ULL,
    0x0808082b08082b08ULL, 0x0808082b08190819ULL, 0x0808082b08191908ULL, 0x0808082b082b0808ULL,
    0x0808082b19080819ULL, 0x0808082b19081908ULL, 0x0808082b19190808ULL, 0x0808082b19191919ULL,
    0x0808082b2b080808ULL, 0x0808082b2b082b2bULL, 0x0808190808080819ULL, 0x0808190808081908ULL,
    0x080819080808192bULL, 0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL,
    0x0808190808191919ULL, 0x0808190808192b08ULL, 0x08081908082b0819ULL, 0x08081908082b1908ULL,
    0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL, 0x0808190819082b08ULL,
    0x0808190819190819ULL, 0x0808190819191908ULL, 0x080819081919192bULL, 0x08081908192b0808ULL,
    0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL, 0x0808191908080808ULL,
    0x080819190808082bULL, 0x0808191908081919ULL, 0x0808191908082b08ULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x08081919082b0808ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x0808191919190808ULL, 0x08081919192b0819ULL, 0x080819192b080808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b08190808ULL, 0x0808192b082b192bULL, 0x0808192b19080808ULL,
    0x0808192b1908082bULL, 0x0808192b2b081908ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808082b2bULL, 0x08082b0808190819ULL,
    0x08082b0808191908ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b0819192b08ULL, 0x08082b082b080808ULL,
    0x08082b082b2b0808ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL, 0x08082b1908081908ULL,
    0x08082b1908190808ULL, 0x08082b1919080808ULL, 0x08082b192b080819ULL, 0x08082b192b082b19ULL,
    0x08082b2b08080808ULL, 0x08082b2b082b0808ULL, 0x08082b2b082b2b08ULL, 0x08082b2b2b19192bULL,
    0x08082b2b2b2b0808ULL, 0x0819080808080819ULL, 0x0819080808081908ULL, 0x081908080808192bULL,
    0x0819080808082b19ULL, 0x0819080808190808ULL, 0x081908080819082bULL, 0x0819080808191919ULL,
    0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL, 0x0819080819080808ULL,
    0x081908081908082bULL, 0x0819080819081919ULL, 0x0819080819082b08ULL, 0x0819080819190819ULL,
    0x0819080819191908ULL, 0x08190808192b0808ULL, 0x08190808192b2b2bULL, 0x081908082b080819ULL,
    0x081908082b081908ULL, 0x081908082b190808ULL, 0x0819081908080808ULL, 0x081908190808082bULL,
    0x0819081908081919ULL, 0x0819081908082b08ULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x08190819082b0808ULL, 0x0819081919080819ULL, 0x0819081919081908ULL, 0x0819081919190808ULL,
    0x081908192b080808ULL, 0x081908192b191908ULL, 0x081908192b19192bULL, 0x0819082b08080819ULL,
    0x0819082b08081908ULL, 0x0819082b0808192bULL, 0x0819082b08190808ULL, 0x0819082b19080808ULL,
    0x0819082b192b0808ULL, 0x0819190808080808ULL, 0x081919080808082bULL, 0x0819190808081919ULL,
    0x0819190808082b08ULL, 0x0819190808190819ULL, 0x0819190808191908ULL, 0x08191908082b0808ULL,
    0x0819190819080819ULL, 0x0819190819081908ULL, 0x0819190819082b19ULL, 0x0819190819190808ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x0819191908080819ULL, 0x0819191908081908ULL,
    0x0819191908190808ULL, 0x0819191919080808ULL, 0x0819192b08080808ULL, 0x0819192b08191908ULL,
    0x0819192b19082b19ULL, 0x08192b0808080819ULL, 0x08192b0808081908ULL, 0x08192b0808190808ULL,
    0x08192b080819082bULL, 0x08192b0819080808ULL, 0x08192b0819191908ULL, 0x08192b082b08192bULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b19192b192bULL, 0x08192b2b19190819ULL,
    0x08192b2b2b2b2b19ULL, 0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL,
    0x082b080808082b08ULL, 0x082b080808082b2bULL, 0x082b080808190819ULL, 0x082b080808191908ULL,
    0x082b0808082b0808ULL, 0x082b080819080819ULL, 0x082b080819081908ULL, 0x082b080819190808ULL,
    0x082b08082b080808ULL, 0x082b08082b2b0808ULL, 0x082b081908080819ULL, 0x082b081908081908ULL,
    0x082b081908190808ULL, 0x082b081919080808ULL, 0x082b081919082b08ULL, 0x082b0819192b1919ULL,
    0x082b082b08080808ULL, 0x082b082b082b082bULL, 0x082b082b2b080808ULL, 0x082b082b2b2b2b08ULL,
    0x082b190808080819ULL, 0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b1908082b2b19ULL,
    0x082b190819080808ULL, 0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b19191919082bULL,
    0x082b19192b192b19ULL, 0x082b192b08080819ULL, 0x082b192b08192b2bULL, 0x082b192b2b2b192bULL,
    0x082b2b0808080808ULL, 0x082b2b0808082b08ULL, 0x082b2b0808082b2bULL, 0x082b2b08082b0808ULL,
    0x082b2b0819191919ULL, 0x082b2b082b082b08ULL, 0x082b2b082b2b082bULL, 0x082b2b19192b2b08ULL,
    0x082b2b192b190808ULL, 0x082b2b2b08082b08ULL, 0x082b2b2b082b0808ULL, 0x082b2b2b2b08082bULL,
    0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL, 0x1908080808081908ULL,
    0x190808080808192bULL, 0x1908080808082b19ULL, 0x1908080808190808ULL, 0x190808080819082bULL,
    0x1908080808191919ULL, 0x1908080808192b08ULL, 0x19080808082b0819ULL, 0x19080808082b1908ULL,
    0x1908080819080808ULL, 0x190808081908082bULL, 0x1908080819081919ULL, 0x1908080819082b08ULL,
    0x1908080819082b2bULL, 0x1908080819190819ULL, 0x1908080819191908ULL, 0x19080808192b0808ULL,
    0x19080808192b1919ULL, 0x190808082b080819ULL, 0x190808082b081908ULL, 0x190808082b190808ULL,
    0x1908081908080808ULL, 0x190808190808082bULL, 0x1908081908081919ULL, 0x1908081908082b08ULL,
    0x1908081908190819ULL, 0x1908081908191908ULL, 0x19080819082b0808ULL, 0x1908081919080819ULL,
    0x1908081919081908ULL, 0x1908081919190808ULL, 0x190808192b080808ULL, 0x190808192b081919ULL,
    0x190808192b2b082bULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL, 0x1908082b08190808ULL,
    0x1908082b0819082bULL, 0x1908082b082b2b19ULL, 0x1908082b19080808ULL, 0x1908190808080808ULL,
    0x190819080808082bULL, 0x1908190808081919ULL, 0x1908190808082b08ULL, 0x1908190808190819ULL,
    0x1908190808191908ULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL, 0x1908190819080819ULL,
    0x1908190819081908ULL, 0x1908190819190808ULL, 0x190819082b080808ULL, 0x190819082b191908ULL,
    0x1908191908080819ULL, 0x1908191908081908ULL, 0x1908191908190808ULL, 0x19081919082b1908ULL,
    0x1908191919080808ULL, 0x190819192b192b2bULL, 0x1908192b08080808ULL, 0x1908192b08082b2bULL,
    0x1908192b19081908ULL, 0x1908192b19190808ULL, 0x19082b0808080819ULL, 0x19082b0808081908ULL,
    0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL, 0x19082b0819191908ULL,
    0x19082b08192b082bULL, 0x19082b1908080808ULL, 0x19082b1908190819ULL, 0x19082b1919081908ULL,
    0x19082b1919190808ULL, 0x19082b19192b2b19ULL, 0x19082b2b08081908ULL, 0x1919080808080808ULL,
    0x191908080808082bULL, 0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL,
    0x1919080808191908ULL, 0x19190808082b0808ULL, 0x19190808082b2b08ULL, 0x1919080819080819ULL,
    0x1919080819081908ULL, 0x1919080819190808ULL, 0x191908082b080808ULL, 0x1919081908080819ULL,
    0x1919081908081908ULL, 0x1919081908190808ULL, 0x1919081908191919ULL, 0x1919081919080808ULL,
    0x191908191908082bULL, 0x1919082b08080808ULL, 0x1919082b19081908ULL, 0x1919082b2b2b2b2bULL,
    0x1919190808080819ULL, 0x1919190808081908ULL, 0x1919190808190808ULL, 0x19191908082b0819ULL,
    0x1919190819080808ULL, 0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b2b0819ULL,
    0x1919191908080808ULL, 0x1919191908082b08ULL, 0x191919192b080808ULL, 0x191919192b082b08ULL,
    0x1919192b082b0819ULL, 0x1919192b192b2b08ULL, 0x1919192b2b2b0819ULL, 0x19192b0808080808ULL,
    0x19192b0808191908ULL, 0x19192b0819080819ULL, 0x19192b0819190808ULL, 0x19192b082b192b19ULL,
    0x19192b1908192b2bULL, 0x19192b1919080808ULL, 0x19192b191908082bULL, 0x19192b2b2b081919ULL,
    0x192b080808080819ULL, 0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL,
    0x192b080819191908ULL, 0x192b0808192b082bULL, 0x192b08082b08192bULL, 0x192b08082b2b2b19ULL,
    0x192b081908080808ULL, 0x192b082b082b1908ULL, 0x192b082b19082b2bULL, 0x192b082b2b19082bULL,
    0x192b190808080808ULL, 0x192b19080819192bULL, 0x192b191908190808ULL, 0x192b191919080808ULL,
    0x192b191919081919ULL, 0x192b19192b2b1908ULL, 0x192b2b0808080819ULL, 0x192b2b08192b2b2bULL,
    0x192b2b19082b1919ULL, 0x192b2b2b0808192bULL, 0x192b2b2b19191908ULL, 0x192b2b2b192b082bULL,
    0x2b08080808080808ULL, 0x2b0808080808082bULL, 0x2b08080808081919ULL, 0x2b08080808082b08ULL,
    0x2b08080808190819ULL, 0x2b08080808191908ULL, 0x2b080808082b0808ULL, 0x2b080808082b2b2bULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL, 0x2b0808082b080808ULL,
    0x2b0808082b08082bULL, 0x2b0808082b2b2b08ULL, 0x2b0808082b2b2b2bULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b0808190808192bULL, 0x2b08081908190808ULL, 0x2b08081919080808ULL,
    0x2b08081919190819ULL, 0x2b08081919192b19ULL, 0x2b08082b08080808ULL, 0x2b08082b082b0808ULL,
    0x2b08082b2b080808ULL, 0x2b08082b2b08082bULL, 0x2b08082b2b2b0808ULL, 0x2b08082b2b2b2b08ULL,
    0x2b08190808080819ULL, 0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190819080808ULL, 0x2b081908192b0808ULL, 0x2b0819082b082b19ULL,
    0x2b08191908080808ULL, 0x2b08191919081908ULL, 0x2b0819192b2b1919ULL, 0x2b08192b08192b08ULL,
    0x2b08192b192b2b2bULL, 0x2b082b0808080808ULL, 0x2b082b0808082b08ULL, 0x2b082b08082b1919ULL,
    0x2b082b0819192b2bULL, 0x2b082b082b080808ULL, 0x2b082b082b08082bULL, 0x2b082b082b2b2b08ULL,
    0x2b082b190808192bULL, 0x2b082b2b082b082bULL, 0x2b082b2b2b080808ULL, 0x2b082b2b2b082b08ULL,
    0x2b082b2b2b19192bULL, 0x2b082b2b2b2b2b08ULL, 0x2b19080808080819ULL, 0x2b19080808081908ULL,
    0x2b19080808190808ULL, 0x2b19080819080808ULL, 0x2b1908081919192bULL, 0x2b1908082b081908ULL,
    0x2b19081908080808ULL, 0x2b190819082b082bULL, 0x2b190819192b1908ULL, 0x2b19082b1919192bULL,
    0x2b19082b2b082b19ULL, 0x2b19190808080808ULL, 0x2b19190808081919ULL, 0x2b19190819081908ULL,
    0x2b19190819190808ULL, 0x2b19190819192b08ULL, 0x2b191919082b2b19ULL, 0x2b1919192b190808ULL,
    0x2b1919192b19082bULL, 0x2b19192b19080819ULL, 0x2b192b0819190819ULL, 0x2b192b082b2b192bULL,
    0x2b192b1919082b19ULL, 0x2b192b2b08191919ULL, 0x2b192b2b192b0808ULL, 0x2b2b080808080808ULL,
    0x2b2b08080808082bULL, 0x2b2b080808082b08ULL, 0x2b2b080808082b2bULL, 0x2b2b0808082b0808ULL,
    0x2b2b0808082b2b2bULL, 0x2b2b08082b2b0808ULL, 0x2b2b081919190819ULL, 0x2b2b081919192b19ULL,
    0x2b2b08192b2b192bULL, 0x2b2b082b08080808ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b08ULL,
    0x2b2b082b082b2b2bULL, 0x2b2b082b2b080808ULL, 0x2b2b082b2b2b0808ULL, 0x2b2b190819080808ULL,
    0x2b2b19082b191919ULL, 0x2b2b192b192b1919ULL, 0x2b2b192b2b192b08ULL, 0x2b2b2b0808082b2bULL,
    0x2b2b2b08082b0808ULL, 0x2b2b2b08082b082bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b0808ULL,
    0x2b2b2b082b2b2b08ULL, 0x2b2b2b1908081908ULL, 0x2b2b2b192b081908ULL, 0x2b2b2b192b08192bULL,
    0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b082b2b2bULL, 0x2b2b2b2b2b190819ULL, 0x2b2b2b2b2b2b2b2bULL,
};

__device__ inline constexpr std::uint64_t kDeviceIq2sGrid[1024] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192bULL,
    0x0808080808192b19ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192bULL,
    0x0808080819082b19ULL, 0x0808080819190808ULL, 0x080808081919082bULL, 0x0808080819191919ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x08080808192b192bULL,
    0x08080808192b2b19ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b081919ULL,
    0x080808082b082b08ULL, 0x080808082b190819ULL, 0x080808082b191908ULL, 0x080808082b2b0808ULL,
    0x080808082b2b1919ULL, 0x080808082b2b2b2bULL, 0x0808081908080819ULL, 0x0808081908081908ULL,
    0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL, 0x080808190819082bULL,
    0x0808081908191919ULL, 0x0808081908192b08ULL, 0x08080819082b0819ULL, 0x08080819082b1908ULL,
    0x0808081919080808ULL, 0x080808191908082bULL, 0x0808081919081919ULL, 0x0808081919082b08ULL,
    0x0808081919190819ULL, 0x0808081919191908ULL, 0x080808191919192bULL, 0x0808081919192b19ULL,
    0x08080819192b0808ULL, 0x08080819192b1919ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL,
    0x080808192b081908ULL, 0x080808192b190808ULL, 0x080808192b19082bULL, 0x080808192b191919ULL,
    0x080808192b2b0819ULL, 0x080808192b2b1908ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL,
    0x0808082b08081919ULL, 0x0808082b08082b08ULL, 0x0808082b08190819ULL, 0x0808082b08191908ULL,
    0x0808082b082b0808ULL, 0x0808082b082b2b2bULL, 0x0808082b19080819ULL, 0x0808082b19081908ULL,
    0x0808082b1908192bULL, 0x0808082b19082b19ULL, 0x0808082b19190808ULL, 0x0808082b19191919ULL,
    0x0808082b2b080808ULL, 0x0808082b2b081919ULL, 0x0808082b2b082b2bULL, 0x0808082b2b191908ULL,
    0x0808082b2b2b082bULL, 0x0808190808080819ULL, 0x0808190808081908ULL, 0x080819080808192bULL,
    0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL, 0x0808190808191919ULL,
    0x0808190808192b08ULL, 0x08081908082b0819ULL, 0x08081908082b1908ULL, 0x08081908082b192bULL,
    0x08081908082b2b19ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL,
    0x0808190819082b08ULL, 0x0808190819082b2bULL, 0x0808190819190819ULL, 0x0808190819191908ULL,
    0x080819081919192bULL, 0x0808190819192b19ULL, 0x08081908192b0808ULL, 0x08081908192b082bULL,
    0x08081908192b1919ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b08192bULL,
    0x080819082b082b19ULL, 0x080819082b190808ULL, 0x080819082b191919ULL, 0x080819082b192b08ULL,
    0x080819082b2b0819ULL, 0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL,
    0x0808191908081919ULL, 0x0808191908082b08ULL, 0x0808191908082b2bULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x080819190819192bULL, 0x0808191908192b19ULL, 0x08081919082b0808ULL,
    0x08081919082b1919ULL, 0x08081919082b2b08ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x080819191908192bULL, 0x0808191919082b19ULL, 0x0808191919190808ULL, 0x080819191919082bULL,
    0x0808191919191919ULL, 0x0808191919192b08ULL, 0x08081919192b0819ULL, 0x08081919192b1908ULL,
    0x080819192b080808ULL, 0x080819192b08082bULL, 0x080819192b081919ULL, 0x080819192b082b08ULL,
    0x080819192b190819ULL, 0x080819192b191908ULL, 0x080819192b2b0808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b0808192bULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL,
    0x0808192b08191919ULL, 0x0808192b19080808ULL, 0x0808192b19081919ULL, 0x0808192b19082b08ULL,
    0x0808192b19190819ULL, 0x0808192b19191908ULL, 0x0808192b192b0808ULL, 0x0808192b2b080819ULL,
    0x0808192b2b081908ULL, 0x0808192b2b190808ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808190819ULL, 0x08082b0808191908ULL,
    0x08082b080819192bULL, 0x08082b0808192b19ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL,
    0x08082b08082b2b2bULL, 0x08082b0819080819ULL, 0x08082b0819081908ULL, 0x08082b081908192bULL,
    0x08082b0819082b19ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b0819191919ULL,
    0x08082b0819192b08ULL, 0x08082b08192b0819ULL, 0x08082b08192b1908ULL, 0x08082b082b080808ULL,
    0x08082b082b081919ULL, 0x08082b082b191908ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL,
    0x08082b1908081908ULL, 0x08082b1908190808ULL, 0x08082b190819082bULL, 0x08082b1908191919ULL,
    0x08082b1908192b08ULL, 0x08082b19082b0819ULL, 0x08082b1919080808ULL, 0x08082b1919081919ULL,
    0x08082b1919082b08ULL, 0x08082b1919190819ULL, 0x08082b1919191908ULL, 0x08082b19192b0808ULL,
    0x08082b192b080819ULL, 0x08082b192b190808ULL, 0x08082b2b08080808ULL, 0x08082b2b08190819ULL,
    0x08082b2b08191908ULL, 0x08082b2b082b082bULL, 0x08082b2b082b2b08ULL, 0x08082b2b082b2b2bULL,
    0x08082b2b19190808ULL, 0x08082b2b2b192b19ULL, 0x0819080808080819ULL, 0x0819080808081908ULL,
    0x081908080808192bULL, 0x0819080808082b19ULL, 0x0819080808190808ULL, 0x081908080819082bULL,
    0x0819080808191919ULL, 0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL,
    0x08190808082b192bULL, 0x0819080819080808ULL, 0x081908081908082bULL, 0x0819080819081919ULL,
    0x0819080819082b08ULL, 0x0819080819190819ULL, 0x0819080819191908ULL, 0x081908081919192bULL,
    0x0819080819192b19ULL, 0x08190808192b0808ULL, 0x08190808192b082bULL, 0x08190808192b1919ULL,
    0x08190808192b2b08ULL, 0x081908082b080819ULL, 0x081908082b081908ULL, 0x081908082b08192bULL,
    0x081908082b190808ULL, 0x081908082b191919ULL, 0x081908082b192b08ULL, 0x081908082b2b0819ULL,
    0x081908082b2b1908ULL, 0x0819081908080808ULL, 0x081908190808082bULL, 0x0819081908081919ULL,
    0x0819081908082b08ULL, 0x0819081908082b2bULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x081908190819192bULL, 0x0819081908192b19ULL, 0x08190819082b0808ULL, 0x08190819082b082bULL,
    0x08190819082b1919ULL, 0x08190819082b2b08ULL, 0x0819081919080819ULL, 0x0819081919081908ULL,
    0x081908191908192bULL, 0x0819081919082b19ULL, 0x0819081919190808ULL, 0x081908191919082bULL,
    0x0819081919191919ULL, 0x0819081919192b08ULL, 0x08190819192b0819ULL, 0x08190819192b1908ULL,
    0x081908192b080808ULL, 0x081908192b08082bULL, 0x081908192b081919ULL, 0x081908192b082b08ULL,
    0x081908192b190819ULL, 0x081908192b191908ULL, 0x0819082b08080819ULL, 0x0819082b08081908ULL,
    0x0819082b08082b19ULL, 0x0819082b08190808ULL, 0x0819082b08191919ULL, 0x0819082b082b0819ULL,
    0x0819082b082b1908ULL, 0x0819082b19080808ULL, 0x0819082b19081919ULL, 0x0819082b19190819ULL,
    0x0819082b19191908ULL, 0x0819082b2b080819ULL, 0x0819082b2b081908ULL, 0x0819082b2b190808ULL,
    0x0819190808080808ULL, 0x081919080808082bULL, 0x0819190808081919ULL, 0x0819190808082b08ULL,
    0x0819190808190819ULL, 0x0819190808191908ULL, 0x081919080819192bULL, 0x0819190808192b19ULL,
    0x08191908082b0808ULL, 0x08191908082b1919ULL, 0x08191908082b2b08ULL, 0x0819190819080819ULL,
    0x0819190819081908ULL, 0x081919081908192bULL, 0x0819190819082b19ULL, 0x0819190819190808ULL,
    0x081919081919082bULL, 0x0819190819191919ULL, 0x0819190819192b08ULL, 0x08191908192b0819ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x081919082b08082bULL, 0x081919082b081919ULL,
    0x081919082b082b08ULL, 0x081919082b190819ULL, 0x081919082b191908ULL, 0x081919082b2b0808ULL,
    0x0819191908080819ULL, 0x0819191908081908ULL, 0x081919190808192bULL, 0x0819191908082b19ULL,
    0x0819191908190808ULL, 0x081919190819082bULL, 0x0819191908191919ULL, 0x0819191908192b08ULL,
    0x08191919082b0819ULL, 0x08191919082b1908ULL, 0x0819191919080808ULL, 0x081919191908082bULL,
    0x0819191919081919ULL, 0x0819191919082b08ULL, 0x0819191919190819ULL, 0x0819191919191908ULL,
    0x08191919192b0808ULL, 0x081919192b080819ULL, 0x081919192b081908ULL, 0x081919192b190808ULL,
    0x0819192b08080808ULL, 0x0819192b08081919ULL, 0x0819192b08082b08ULL, 0x0819192b08190819ULL,
    0x0819192b08191908ULL, 0x0819192b082b0808ULL, 0x0819192b19080819ULL, 0x0819192b19081908ULL,
    0x0819192b19190808ULL, 0x0819192b2b080808ULL, 0x0819192b2b2b2b2bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b080808192bULL, 0x08192b0808082b19ULL, 0x08192b0808190808ULL,
    0x08192b0808191919ULL, 0x08192b0808192b08ULL, 0x08192b08082b0819ULL, 0x08192b0819080808ULL,
    0x08192b081908082bULL, 0x08192b0819081919ULL, 0x08192b0819082b08ULL, 0x08192b0819190819ULL,
    0x08192b0819191908ULL, 0x08192b08192b0808ULL, 0x08192b082b080819ULL, 0x08192b082b081908ULL,
    0x08192b1908080808ULL, 0x08192b190808082bULL, 0x08192b1908081919ULL, 0x08192b1908082b08ULL,
    0x08192b1908190819ULL, 0x08192b1908191908ULL, 0x08192b19082b0808ULL, 0x08192b1919080819ULL,
    0x08192b1919081908ULL, 0x08192b1919190808ULL, 0x08192b19192b2b19ULL, 0x08192b192b2b082bULL,
    0x08192b2b08081908ULL, 0x08192b2b08190808ULL, 0x08192b2b19080808ULL, 0x08192b2b1919192bULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL, 0x082b080808082b08ULL,
    0x082b080808190819ULL, 0x082b080808191908ULL, 0x082b08080819192bULL, 0x082b080808192b19ULL,
    0x082b0808082b0808ULL, 0x082b0808082b1919ULL, 0x082b0808082b2b2bULL, 0x082b080819080819ULL,
    0x082b080819081908ULL, 0x082b080819190808ULL, 0x082b08081919082bULL, 0x082b080819191919ULL,
    0x082b0808192b1908ULL, 0x082b08082b080808ULL, 0x082b08082b082b2bULL, 0x082b08082b191908ULL,
    0x082b08082b2b2b2bULL, 0x082b081908080819ULL, 0x082b081908081908ULL, 0x082b081908190808ULL,
    0x082b08190819082bULL, 0x082b081908191919ULL, 0x082b0819082b0819ULL, 0x082b081919080808ULL,
    0x082b08191908082bULL, 0x082b081919081919ULL, 0x082b081919190819ULL, 0x082b081919191908ULL,
    0x082b0819192b0808ULL, 0x082b08192b080819ULL, 0x082b08192b081908ULL, 0x082b08192b190808ULL,
    0x082b082b08080808ULL, 0x082b082b08082b2bULL, 0x082b082b082b082bULL, 0x082b082b082b2b08ULL,
    0x082b082b082b2b2bULL, 0x082b082b19081908ULL, 0x082b082b19190808ULL, 0x082b082b2b082b08ULL,
    0x082b082b2b082b2bULL, 0x082b082b2b2b2b08ULL, 0x082b190808080819ULL, 0x082b190808081908ULL,
    0x082b19080808192bULL, 0x082b190808082b19ULL, 0x082b190808190808ULL, 0x082b190808191919ULL,
    0x082b190808192b08ULL, 0x082b1908082b0819ULL, 0x082b1908082b1908ULL, 0x082b190819080808ULL,
    0x082b19081908082bULL, 0x082b190819081919ULL, 0x082b190819082b08ULL, 0x082b190819190819ULL,
    0x082b190819191908ULL, 0x082b1908192b0808ULL, 0x082b19082b080819ULL, 0x082b19082b081908ULL,
    0x082b19082b190808ULL, 0x082b191908080808ULL, 0x082b191908081919ULL, 0x082b191908082b08ULL,
    0x082b191908190819ULL, 0x082b191908191908ULL, 0x082b1919082b0808ULL, 0x082b191919080819ULL,
    0x082b191919081908ULL, 0x082b191919190808ULL, 0x082b1919192b192bULL, 0x082b19192b080808ULL,
    0x082b192b08080819ULL, 0x082b192b08081908ULL, 0x082b192b08190808ULL, 0x082b192b19080808ULL,
    0x082b192b19192b19ULL, 0x082b2b0808080808ULL, 0x082b2b0808081919ULL, 0x082b2b0808190819ULL,
    0x082b2b0808191908ULL, 0x082b2b0819080819ULL, 0x082b2b0819081908ULL, 0x082b2b0819190808ULL,
    0x082b2b082b082b2bULL, 0x082b2b082b2b2b2bULL, 0x082b2b1908080819ULL, 0x082b2b1908081908ULL,
    0x082b2b1908190808ULL, 0x082b2b192b191919ULL, 0x082b2b2b08082b2bULL, 0x082b2b2b082b082bULL,
    0x082b2b2b192b1908ULL, 0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL,
    0x1908080808081908ULL, 0x190808080808192bULL, 0x1908080808082b19ULL, 0x1908080808190808ULL,
    0x190808080819082bULL, 0x1908080808191919ULL, 0x1908080808192b08ULL, 0x1908080808192b2bULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x19080808082b192bULL, 0x1908080819080808ULL,
    0x190808081908082bULL, 0x1908080819081919ULL, 0x1908080819082b08ULL, 0x1908080819082b2bULL,
    0x1908080819190819ULL, 0x1908080819191908ULL, 0x190808081919192bULL, 0x1908080819192b19ULL,
    0x19080808192b0808ULL, 0x19080808192b082bULL, 0x19080808192b1919ULL, 0x190808082b080819ULL,
    0x190808082b081908ULL, 0x190808082b190808ULL, 0x190808082b191919ULL, 0x190808082b192b08ULL,
    0x190808082b2b0819ULL, 0x190808082b2b1908ULL, 0x1908081908080808ULL, 0x190808190808082bULL,
    0x1908081908081919ULL, 0x1908081908082b08ULL, 0x1908081908190819ULL, 0x1908081908191908ULL,
    0x190808190819192bULL, 0x1908081908192b19ULL, 0x19080819082b0808ULL, 0x19080819082b082bULL,
    0x19080819082b1919ULL, 0x1908081919080819ULL, 0x1908081919081908ULL, 0x190808191908192bULL,
    0x1908081919082b19ULL, 0x1908081919190808ULL, 0x190808191919082bULL, 0x1908081919191919ULL,
    0x1908081919192b08ULL, 0x19080819192b0819ULL, 0x19080819192b1908ULL, 0x190808192b080808ULL,
    0x190808192b08082bULL, 0x190808192b081919ULL, 0x190808192b082b08ULL, 0x190808192b190819ULL,
    0x190808192b191908ULL, 0x190808192b2b0808ULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL,
    0x1908082b08190808ULL, 0x1908082b0819082bULL, 0x1908082b08191919ULL, 0x1908082b08192b08ULL,
    0x1908082b082b1908ULL, 0x1908082b19080808ULL, 0x1908082b19081919ULL, 0x1908082b19082b08ULL,
    0x1908082b19190819ULL, 0x1908082b19191908ULL, 0x1908082b192b0808ULL, 0x1908082b2b080819ULL,
    0x1908082b2b081908ULL, 0x1908190808080808ULL, 0x190819080808082bULL, 0x1908190808081919ULL,
    0x1908190808082b08ULL, 0x1908190808082b2bULL, 0x1908190808190819ULL, 0x1908190808191908ULL,
    0x190819080819192bULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL, 0x19081908082b082bULL,
    0x19081908082b1919ULL, 0x19081908082b2b08ULL, 0x1908190819080819ULL, 0x1908190819081908ULL,
    0x190819081908192bULL, 0x1908190819082b19ULL, 0x1908190819190808ULL, 0x190819081919082bULL,
    0x1908190819191919ULL, 0x1908190819192b08ULL, 0x19081908192b0819ULL, 0x19081908192b1908ULL,
    0x190819082b080808ULL, 0x190819082b08082bULL, 0x190819082b081919ULL, 0x190819082b082b08ULL,
    0x190819082b190819ULL, 0x190819082b191908ULL, 0x190819082b2b0808ULL, 0x1908191908080819ULL,
    0x1908191908081908ULL, 0x190819190808192bULL, 0x1908191908082b19ULL, 0x1908191908190808ULL,
    0x190819190819082bULL, 0x1908191908191919ULL, 0x1908191908192b08ULL, 0x19081919082b0819ULL,
    0x19081919082b1908ULL, 0x1908191919080808ULL, 0x190819191908082bULL, 0x1908191919081919ULL,
    0x1908191919082b08ULL, 0x1908191919190819ULL, 0x1908191919191908ULL, 0x19081919192b0808ULL,
    0x19081919192b2b2bULL, 0x190819192b080819ULL, 0x190819192b081908ULL, 0x190819192b190808ULL,
    0x1908192b08080808ULL, 0x1908192b0808082bULL, 0x1908192b08081919ULL, 0x1908192b08082b08ULL,
    0x1908192b08190819ULL, 0x1908192b08191908ULL, 0x1908192b082b0808ULL, 0x1908192b19080819ULL,
    0x1908192b19081908ULL, 0x1908192b19190808ULL, 0x1908192b2b080808ULL, 0x1908192b2b2b1919ULL,
    0x19082b0808080819ULL, 0x19082b0808081908ULL, 0x19082b0808082b19ULL, 0x19082b0808190808ULL,
    0x19082b080819082bULL, 0x19082b0808191919ULL, 0x19082b0808192b08ULL, 0x19082b08082b0819ULL,
    0x19082b08082b1908ULL, 0x19082b0819080808ULL, 0x19082b081908082bULL, 0x19082b0819081919ULL,
    0x19082b0819082b08ULL, 0x19082b0819190819ULL, 0x19082b0819191908ULL, 0x19082b08192b0808ULL,
    0x19082b082b081908ULL, 0x19082b082b190808ULL, 0x19082b1908080808ULL, 0x19082b190808082bULL,
    0x19082b1908081919ULL, 0x19082b1908082b08ULL, 0x19082b1908190819ULL, 0x19082b1908191908ULL,
    0x19082b19082b0808ULL, 0x19082b1919080819ULL, 0x19082b1919081908ULL, 0x19082b1919190808ULL,
    0x19082b192b080808ULL, 0x19082b192b19192bULL, 0x19082b2b08080819ULL, 0x19082b2b08081908ULL,
    0x19082b2b08190808ULL, 0x19082b2b19080808ULL, 0x1919080808080808ULL, 0x191908080808082bULL,
    0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL, 0x1919080808191908ULL,
    0x191908080819192bULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x19190808082b082bULL,
    0x19190808082b1919ULL, 0x19190808082b2b08ULL, 0x1919080819080819ULL, 0x1919080819081908ULL,
    0x191908081908192bULL, 0x1919080819082b19ULL, 0x1919080819190808ULL, 0x191908081919082bULL,
    0x1919080819191919ULL, 0x1919080819192b08ULL, 0x19190808192b0819ULL, 0x19190808192b1908ULL,
    0x191908082b080808ULL, 0x191908082b08082bULL, 0x191908082b081919ULL, 0x191908082b082b08ULL,
    0x191908082b190819ULL, 0x191908082b191908ULL, 0x1919081908080819ULL, 0x1919081908081908ULL,
    0x191908190808192bULL, 0x1919081908082b19ULL, 0x1919081908190808ULL, 0x191908190819082bULL,
    0x1919081908191919ULL, 0x1919081908192b08ULL, 0x19190819082b0819ULL, 0x19190819082b1908ULL,
    0x1919081919080808ULL, 0x191908191908082bULL, 0x1919081919081919ULL, 0x1919081919082b08ULL,
    0x1919081919190819ULL, 0x1919081919191908ULL, 0x19190819192b0808ULL, 0x191908192b080819ULL,
    0x191908192b081908ULL, 0x191908192b190808ULL, 0x1919082b08080808ULL, 0x1919082b08081919ULL,
    0x1919082b08082b08ULL, 0x1919082b08190819ULL, 0x1919082b08191908ULL, 0x1919082b082b0808ULL,
    0x1919082b19080819ULL, 0x1919082b19081908ULL, 0x1919082b19190808ULL, 0x1919082b192b2b19ULL,
    0x1919082b2b080808ULL, 0x1919190808080819ULL, 0x1919190808081908ULL, 0x191919080808192bULL,
    0x1919190808082b19ULL, 0x1919190808190808ULL, 0x191919080819082bULL, 0x1919190808191919ULL,
    0x1919190808192b08ULL, 0x19191908082b0819ULL, 0x19191908082b1908ULL, 0x1919190819080808ULL,
    0x191919081908082bULL, 0x1919190819081919ULL, 0x1919190819082b08ULL, 0x1919190819190819ULL,
    0x1919190819191908ULL, 0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b081908ULL,
    0x191919082b190808ULL, 0x1919191908080808ULL, 0x191919190808082bULL, 0x1919191908081919ULL,
    0x1919191908082b08ULL, 0x1919191908190819ULL, 0x1919191908191908ULL, 0x19191919082b0808ULL,
    0x1919191919080819ULL, 0x1919191919081908ULL, 0x1919191919190808ULL, 0x191919192b080808ULL,
    0x1919192b08080819ULL, 0x1919192b08081908ULL, 0x1919192b08190808ULL, 0x1919192b082b192bULL,
    0x1919192b19080808ULL, 0x19192b0808080808ULL, 0x19192b080808082bULL, 0x19192b0808081919ULL,
    0x19192b0808082b08ULL, 0x19192b0808190819ULL, 0x19192b0808191908ULL, 0x19192b08082b0808ULL,
    0x19192b0819080819ULL, 0x19192b0819081908ULL, 0x19192b0819190808ULL, 0x19192b0819192b2bULL,
    0x19192b082b080808ULL, 0x19192b1908080819ULL, 0x19192b1908081908ULL, 0x19192b1908190808ULL,
    0x19192b1919080808ULL, 0x19192b2b08080808ULL, 0x19192b2b08192b19ULL, 0x19192b2b2b081919ULL,
    0x19192b2b2b2b2b08ULL, 0x192b080808080819ULL, 0x192b080808081908ULL, 0x192b08080808192bULL,
    0x192b080808190808ULL, 0x192b08080819082bULL, 0x192b080808191919ULL, 0x192b080808192b08ULL,
    0x192b0808082b0819ULL, 0x192b0808082b1908ULL, 0x192b080819080808ULL, 0x192b080819081919ULL,
    0x192b080819082b08ULL, 0x192b080819190819ULL, 0x192b080819191908ULL, 0x192b0808192b0808ULL,
    0x192b08082b081908ULL, 0x192b08082b190808ULL, 0x192b081908080808ULL, 0x192b08190808082bULL,
    0x192b081908081919ULL, 0x192b081908082b08ULL, 0x192b081908190819ULL, 0x192b081908191908ULL,
    0x192b0819082b0808ULL, 0x192b081919080819ULL, 0x192b081919081908ULL, 0x192b081919190808ULL,
    0x192b08192b080808ULL, 0x192b08192b192b19ULL, 0x192b082b08081908ULL, 0x192b082b08190808ULL,
    0x192b082b19080808ULL, 0x192b082b1919192bULL, 0x192b082b2b2b0819ULL, 0x192b190808080808ULL,
    0x192b190808081919ULL, 0x192b190808082b08ULL, 0x192b190808190819ULL, 0x192b190808191908ULL,
    0x192b1908082b0808ULL, 0x192b190819080819ULL, 0x192b190819081908ULL, 0x192b190819190808ULL,
    0x192b19082b080808ULL, 0x192b191908080819ULL, 0x192b191908081908ULL, 0x192b191908190808ULL,
    0x192b191919080808ULL, 0x192b191919082b2bULL, 0x192b1919192b2b08ULL, 0x192b19192b19082bULL,
    0x192b192b08080808ULL, 0x192b192b2b191908ULL, 0x192b2b0808080819ULL, 0x192b2b0808081908ULL,
    0x192b2b0808190808ULL, 0x192b2b08192b1919ULL, 0x192b2b082b192b08ULL, 0x192b2b1908080808ULL,
    0x192b2b19082b2b2bULL, 0x192b2b2b1908082bULL, 0x192b2b2b2b2b0819ULL, 0x2b08080808080808ULL,
    0x2b0808080808082bULL, 0x2b08080808081919ULL, 0x2b08080808082b08ULL, 0x2b08080808190819ULL,
    0x2b08080808191908ULL, 0x2b08080808192b19ULL, 0x2b080808082b0808ULL, 0x2b080808082b1919ULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL, 0x2b0808081919082bULL,
    0x2b08080819191919ULL, 0x2b08080819192b08ULL, 0x2b080808192b0819ULL, 0x2b0808082b080808ULL,
    0x2b0808082b081919ULL, 0x2b0808082b190819ULL, 0x2b0808082b191908ULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b08081908082b19ULL, 0x2b08081908190808ULL, 0x2b0808190819082bULL,
    0x2b08081908191919ULL, 0x2b08081908192b08ULL, 0x2b080819082b0819ULL, 0x2b080819082b1908ULL,
    0x2b08081919080808ULL, 0x2b0808191908082bULL, 0x2b08081919081919ULL, 0x2b08081919082b08ULL,
    0x2b08081919190819ULL, 0x2b08081919191908ULL, 0x2b0808192b080819ULL, 0x2b0808192b081908ULL,
    0x2b0808192b190808ULL, 0x2b0808192b2b2b19ULL, 0x2b08082b08080808ULL, 0x2b08082b08081919ULL,
    0x2b08082b08082b2bULL, 0x2b08082b08190819ULL, 0x2b08082b08191908ULL, 0x2b08082b19080819ULL,
    0x2b08082b19081908ULL, 0x2b08082b19190808ULL, 0x2b08190808080819ULL, 0x2b08190808081908ULL,
    0x2b0819080808192bULL, 0x2b08190808082b19ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190808192b08ULL, 0x2b081908082b0819ULL, 0x2b08190819080808ULL,
    0x2b0819081908082bULL, 0x2b08190819081919ULL, 0x2b08190819082b08ULL, 0x2b08190819190819ULL,
    0x2b08190819191908ULL, 0x2b081908192b0808ULL, 0x2b0819082b080819ULL, 0x2b0819082b081908ULL,
    0x2b0819082b190808ULL, 0x2b08191908080808ULL, 0x2b0819190808082bULL, 0x2b08191908081919ULL,
    0x2b08191908082b08ULL, 0x2b08191908190819ULL, 0x2b08191908191908ULL, 0x2b081919082b0808ULL,
    0x2b08191919080819ULL, 0x2b08191919081908ULL, 0x2b08191919190808ULL, 0x2b0819192b080808ULL,
    0x2b0819192b082b2bULL, 0x2b08192b08080819ULL, 0x2b08192b08081908ULL, 0x2b08192b08190808ULL,
    0x2b08192b082b2b19ULL, 0x2b08192b19080808ULL, 0x2b082b0808080808ULL, 0x2b082b0808081919ULL,
    0x2b082b0808190819ULL, 0x2b082b0808191908ULL, 0x2b082b0819080819ULL, 0x2b082b0819081908ULL,
    0x2b082b0819190808ULL, 0x2b082b082b2b082bULL, 0x2b082b1908080819ULL, 0x2b082b1908081908ULL,
    0x2b082b1919080808ULL, 0x2b082b19192b1919ULL, 0x2b082b2b082b082bULL, 0x2b082b2b19192b08ULL,
    0x2b082b2b19192b2bULL, 0x2b082b2b2b08082bULL, 0x2b082b2b2b2b082bULL, 0x2b19080808080819ULL,
    0x2b19080808081908ULL, 0x2b19080808082b19ULL, 0x2b19080808190808ULL, 0x2b1908080819082bULL,
    0x2b19080808191919ULL, 0x2b19080808192b08ULL, 0x2b190808082b1908ULL, 0x2b19080819080808ULL,
    0x2b1908081908082bULL, 0x2b19080819081919ULL, 0x2b19080819082b08ULL, 0x2b19080819190819ULL,
    0x2b19080819191908ULL, 0x2b190808192b0808ULL, 0x2b1908082b080819ULL, 0x2b1908082b081908ULL,
    0x2b1908082b190808ULL, 0x2b19081908080808ULL, 0x2b19081908081919ULL, 0x2b19081908190819ULL,
    0x2b19081908191908ULL, 0x2b19081919080819ULL, 0x2b19081919081908ULL, 0x2b19081919190808ULL,
    0x2b19081919192b2bULL, 0x2b19082b08080819ULL, 0x2b19082b08081908ULL, 0x2b19082b08190808ULL,
    0x2b19082b19080808ULL, 0x2b19082b2b2b192bULL, 0x2b19190808080808ULL, 0x2b1919080808082bULL,
    0x2b19190808081919ULL, 0x2b19190808082b08ULL, 0x2b19190808190819ULL, 0x2b19190808191908ULL,
    0x2b191908082b0808ULL, 0x2b19190819080819ULL, 0x2b19190819081908ULL, 0x2b19190819190808ULL,
    0x2b1919082b080808ULL, 0x2b1919082b19192bULL, 0x2b19191908080819ULL, 0x2b19191908081908ULL,
    0x2b19191908190808ULL, 0x2b19191919080808ULL, 0x2b1919192b192b08ULL, 0x2b1919192b2b0819ULL,
    0x2b19192b08080808ULL, 0x2b19192b1908192bULL, 0x2b19192b192b1908ULL, 0x2b192b0808080819ULL,
    0x2b192b0808081908ULL, 0x2b192b0808190808ULL, 0x2b192b08082b192bULL, 0x2b192b0819080808ULL,
    0x2b192b082b2b2b19ULL, 0x2b192b1908080808ULL, 0x2b192b1919082b19ULL, 0x2b192b191919082bULL,
    0x2b192b2b2b190808ULL, 0x2b2b080808080808ULL, 0x2b2b080808081919ULL, 0x2b2b080808082b2bULL,
    0x2b2b080808191908ULL, 0x2b2b0808082b082bULL, 0x2b2b0808082b2b2bULL, 0x2b2b080819080819ULL,
    0x2b2b080819081908ULL, 0x2b2b080819190808ULL, 0x2b2b08082b2b082bULL, 0x2b2b08082b2b2b2bULL,
    0x2b2b081919080808ULL, 0x2b2b0819192b1919ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b2bULL,
    0x2b2b082b082b082bULL, 0x2b2b082b082b2b08ULL, 0x2b2b082b082b2b2bULL, 0x2b2b082b2b08082bULL,
    0x2b2b082b2b082b08ULL, 0x2b2b082b2b082b2bULL, 0x2b2b082b2b2b2b08ULL, 0x2b2b190808080819ULL,
    0x2b2b190808081908ULL, 0x2b2b190808190808ULL, 0x2b2b190819080808ULL, 0x2b2b19082b082b19ULL,
    0x2b2b19082b2b1908ULL, 0x2b2b191908080808ULL, 0x2b2b191908192b19ULL, 0x2b2b192b19190819ULL,
    0x2b2b2b0808082b2bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b082bULL, 0x2b2b2b1919191908ULL,
    0x2b2b2b192b08192bULL, 0x2b2b2b2b08082b08ULL, 0x2b2b2b2b08082b2bULL, 0x2b2b2b2b082b0808ULL,
    0x2b2b2b2b082b082bULL, 0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b2b082b08ULL, 0x2b2b2b2b2b2b2b2bULL,
};

__device__ inline constexpr std::uint32_t kDeviceIq3xxsGrid[256] = {
    0x04040404U, 0x04040414U, 0x04040424U, 0x04040c0cU, 0x04040c1cU,
    0x04040c3eU, 0x04041404U, 0x04041414U, 0x04041c0cU, 0x04042414U,
    0x04043e1cU, 0x04043e2cU, 0x040c040cU, 0x040c041cU, 0x040c0c04U,
    0x040c0c14U, 0x040c140cU, 0x040c142cU, 0x040c1c04U, 0x040c1c14U,
    0x040c240cU, 0x040c2c24U, 0x040c3e04U, 0x04140404U, 0x04140414U,
    0x04140424U, 0x04140c0cU, 0x04141404U, 0x04141414U, 0x04141c0cU,
    0x04141c1cU, 0x04141c3eU, 0x04142c0cU, 0x04142c3eU, 0x04143e2cU,
    0x041c040cU, 0x041c043eU, 0x041c0c04U, 0x041c0c14U, 0x041c142cU,
    0x041c3e04U, 0x04240c1cU, 0x04241c3eU, 0x04242424U, 0x04242c3eU,
    0x04243e1cU, 0x04243e2cU, 0x042c040cU, 0x042c043eU, 0x042c1c14U,
    0x042c2c14U, 0x04341c2cU, 0x04343424U, 0x043e0c04U, 0x043e0c24U,
    0x043e0c34U, 0x043e241cU, 0x043e340cU, 0x0c04040cU, 0x0c04041cU,
    0x0c040c04U, 0x0c040c14U, 0x0c04140cU, 0x0c04141cU, 0x0c041c04U,
    0x0c041c14U, 0x0c041c24U, 0x0c04243eU, 0x0c042c04U, 0x0c0c0404U,
    0x0c0c0414U, 0x0c0c0c0cU, 0x0c0c1404U, 0x0c0c1414U, 0x0c14040cU,
    0x0c14041cU, 0x0c140c04U, 0x0c140c14U, 0x0c14140cU, 0x0c141c04U,
    0x0c143e14U, 0x0c1c0404U, 0x0c1c0414U, 0x0c1c1404U, 0x0c1c1c0cU,
    0x0c1c2434U, 0x0c1c3434U, 0x0c24040cU, 0x0c24042cU, 0x0c242c04U,
    0x0c2c1404U, 0x0c2c1424U, 0x0c2c2434U, 0x0c2c3e0cU, 0x0c34042cU,
    0x0c3e1414U, 0x0c3e2404U, 0x14040404U, 0x14040414U, 0x14040c0cU,
    0x14040c1cU, 0x14041404U, 0x14041414U, 0x14041434U, 0x14041c0cU,
    0x14042414U, 0x140c040cU, 0x140c041cU, 0x140c042cU, 0x140c0c04U,
    0x140c0c14U, 0x140c140cU, 0x140c1c04U, 0x140c341cU, 0x140c343eU,
    0x140c3e04U, 0x14140404U, 0x14140414U, 0x14140c0cU, 0x14140c3eU,
    0x14141404U, 0x14141414U, 0x14141c3eU, 0x14142404U, 0x14142c2cU,
    0x141c040cU, 0x141c0c04U, 0x141c0c24U, 0x141c3e04U, 0x141c3e24U,
    0x14241c2cU, 0x14242c1cU, 0x142c041cU, 0x142c143eU, 0x142c240cU,
    0x142c3e24U, 0x143e040cU, 0x143e041cU, 0x143e0c34U, 0x143e242cU,
    0x1c04040cU, 0x1c040c04U, 0x1c040c14U, 0x1c04140cU, 0x1c04141cU,
    0x1c042c04U, 0x1c04342cU, 0x1c043e14U, 0x1c0c0404U, 0x1c0c0414U,
    0x1c0c1404U, 0x1c0c1c0cU, 0x1c0c2424U, 0x1c0c2434U, 0x1c14040cU,
    0x1c14041cU, 0x1c140c04U, 0x1c14142cU, 0x1c142c14U, 0x1c143e14U,
    0x1c1c0c0cU, 0x1c1c1c1cU, 0x1c241c04U, 0x1c24243eU, 0x1c243e14U,
    0x1c2c0404U, 0x1c2c0434U, 0x1c2c1414U, 0x1c2c2c2cU, 0x1c340c24U,
    0x1c341c34U, 0x1c34341cU, 0x1c3e1c1cU, 0x1c3e3404U, 0x24040424U,
    0x24040c3eU, 0x24041c2cU, 0x24041c3eU, 0x24042c1cU, 0x24042c3eU,
    0x240c3e24U, 0x24141404U, 0x24141c3eU, 0x24142404U, 0x24143404U,
    0x24143434U, 0x241c043eU, 0x241c242cU, 0x24240424U, 0x24242c0cU,
    0x24243424U, 0x242c142cU, 0x242c241cU, 0x242c3e04U, 0x243e042cU,
    0x243e0c04U, 0x243e0c14U, 0x243e1c04U, 0x2c040c14U, 0x2c04240cU,
    0x2c043e04U, 0x2c0c0404U, 0x2c0c0434U, 0x2c0c1434U, 0x2c0c2c2cU,
    0x2c140c24U, 0x2c141c14U, 0x2c143e14U, 0x2c1c0414U, 0x2c1c2c1cU,
    0x2c240c04U, 0x2c24141cU, 0x2c24143eU, 0x2c243e14U, 0x2c2c0414U,
    0x2c2c1c0cU, 0x2c342c04U, 0x2c3e1424U, 0x2c3e2414U, 0x34041424U,
    0x34042424U, 0x34042434U, 0x34043424U, 0x340c140cU, 0x340c340cU,
    0x34140c3eU, 0x34143424U, 0x341c1c04U, 0x341c1c34U, 0x34242424U,
    0x342c042cU, 0x342c2c14U, 0x34341c1cU, 0x343e041cU, 0x343e140cU,
    0x3e04041cU, 0x3e04042cU, 0x3e04043eU, 0x3e040c04U, 0x3e041c14U,
    0x3e042c14U, 0x3e0c1434U, 0x3e0c2404U, 0x3e140c14U, 0x3e14242cU,
    0x3e142c14U, 0x3e1c0404U, 0x3e1c0c2cU, 0x3e1c1c1cU, 0x3e1c3404U,
    0x3e24140cU, 0x3e24240cU, 0x3e2c0404U, 0x3e2c0414U, 0x3e2c1424U,
    0x3e341c04U,
};

// opt-q4kxl: unpack the sixteen 6-bit biased Q3_K scales from the packed
// 12-byte array. Mirrors CPU UnpackQ3Scales in ggml_dequant.cpp.
__device__ inline std::int8_t GetQ3KScale(std::size_t index,
                                          const std::uint8_t* packed) noexcept {
  const unsigned low =
      index < 8 ? (packed[index] & 0x0FU) : ((packed[index - 8] >> 4U) & 0x0FU);
  const unsigned high = (packed[8 + (index % 4)] >> (2U * (index / 4))) & 0x03U;
  return static_cast<std::int8_t>(static_cast<int>(low | (high << 4U)) - 32);
}

// opt-q4kxl: unpack one IQ4_XS sub-block scale (index 0..7).
__device__ inline int GetIQ4XSScale(std::size_t index,
                                    const IQ4XSBlock& block) noexcept {
  const int lo = static_cast<int>(
      (block.scales_l[index / 2] >> (4U * (index % 2))) & 0x0FU);
  const int hi = static_cast<int>((block.scales_h >> (2U * index)) & 0x03U);
  return (lo | (hi << 4)) - 32;
}

/// Byte-wise subtraction of a small constant from four packed bytes.
/// Setting bit 7 of every byte first stops a borrow from crossing into the next
/// byte, and the final XOR removes it again, so each byte independently becomes
/// its two's-complement value. Every use here feeds a value that is known to
/// fit in int8 after the subtraction.
__device__ inline std::uint32_t SubBytes(std::uint32_t v,
                                         std::uint32_t bias) noexcept {
  return ((v | 0x80808080U) - bias) ^ 0x80808080U;
}

/// Applies the 16-entry IQ4 codebook to four 4-bit indices at once.
///
/// The naive form indexes kDeviceValuesIq4Nl per element, which the compiler
/// cannot keep in registers under a divergent index -- it becomes four
/// dependent loads per word, and IQ4_XS is 22% of the shard. Two V_PERM_B32
/// cover the two halves of the table (each perm is an 8-entry byte gather over
/// the {high, low} dword pair) and a byte-wide mask built from bit 3 of each
/// index selects between them.
__device__ inline std::uint32_t Iq4NlLookup4(std::uint32_t nibbles) noexcept {
  constexpr std::uint32_t kTable0 = 0xBFAD9881U;  // entries 0..3
  constexpr std::uint32_t kTable1 = 0xF6EADDCFU;  // entries 4..7
  constexpr std::uint32_t kTable2 = 0x26190D01U;  // entries 8..11
  constexpr std::uint32_t kTable3 = 0x71594535U;  // entries 12..15
  const std::uint32_t low_index = nibbles & 0x07070707U;
  const std::uint32_t lower =
      __builtin_amdgcn_perm(kTable1, kTable0, low_index);
  const std::uint32_t upper =
      __builtin_amdgcn_perm(kTable3, kTable2, low_index);
  const std::uint32_t select = ((nibbles & 0x08080808U) >> 3U) * 0xFFU;
  return (lower & ~select) | (upper & select);
}

// opt-q4kxl: one 16-element sub-block decoded into int8 codes plus an affine
// pair, so that
//
//     w[j] = scale * code[j] - offset      for j in [0, 16)
//
// This is the single primitive the decode GEMV, the prefill WMMA GEMM and the
// embedding lookup all build on. Sixteen is the smallest scale group any of
// these formats uses (Q3_K and Q6_K carry one scale per sixteen elements, the
// rest per thirty-two or per super-block) AND it is exactly the K depth of one
// `wmma_16x16x16_iu8` fragment, so the GEMM never needs a scale that changes
// inside a fragment. `offset` is non-zero only for the two formats that encode
// an explicit minimum (Q4_K and Q5_K); everything else is symmetric.
//
// A 32-element variant was tried, sharing the super-block header (and the
// branchy scale/min extraction) between the two halves, which Q4_K, Q5_K and
// IQ4_XS decode identically. It left prefill unchanged and cost decode 13%
// (tg128 8.25 -> 7.18): holding thirty-two decoded bytes plus three scales
// pushed the GEMV kernels from 88 to 120-136 VGPRs, and those kernels are
// DRAM-bound, so the halved occupancy cost more memory-level parallelism than
// the saved header work returned. The decode path wants the small footprint
// more than it wants the shared header.
struct QuantSub16 {
  union {
    std::int8_t q[16];
    std::uint32_t w[4];
  };
  float scale;
  float offset;
};

/// Loads sixteen consecutive weight bytes as four 32-bit words. Quant blocks
/// are not word aligned (block_q4_K is 144 bytes, block_q6_K 210), so this must
/// go through memcpy rather than a reinterpreting load.
__device__ inline void LoadQuantWords16(const std::uint8_t* __restrict__ src,
                                        std::uint32_t out[4]) noexcept {
  __builtin_memcpy(out, src, 16);
}

// t1-iq1: device copy of the IQ1 grid (GPU packing), values verbatim
// from src/core/quant/ggml_iq_grids.inc kIq1sGridGpu (the CPU oracle
// table Iq1sGrid reads). Element j of entry `index` is nibble
// 2*(j%4)+j/4 of the word, minus one; entries hold only -1/0/+1.
__device__ inline constexpr std::uint32_t kDeviceIq1sGridGpu[2048] = {
    0x00000000U, 0x00000002U, 0x00000101U, 0x00000200U,
    0x00000202U, 0x00010001U, 0x00010101U, 0x00020000U,
    0x00020002U, 0x00020200U, 0x00020202U, 0x01000101U,
    0x01010001U, 0x01010100U, 0x01010102U, 0x01020101U,
    0x02000000U, 0x02000002U, 0x02000200U, 0x02000202U,
    0x02010101U, 0x02020000U, 0x02020002U, 0x02020200U,
    0x02020202U, 0x00000110U, 0x00000111U, 0x00010011U,
    0x00010110U, 0x00010112U, 0x00010211U, 0x00010212U,
    0x00020111U, 0x01000011U, 0x01000112U, 0x01000211U,
    0x01010012U, 0x01010111U, 0x01010212U, 0x01020011U,
    0x01020110U, 0x01020112U, 0x01020210U, 0x02000111U,
    0x02010011U, 0x02010110U, 0x02010112U, 0x02020111U,
    0x00000020U, 0x00000022U, 0x00000220U, 0x00000222U,
    0x00010121U, 0x00020020U, 0x00020022U, 0x00020220U,
    0x00020222U, 0x01000121U, 0x01010021U, 0x01010221U,
    0x01020120U, 0x01020221U, 0x02000020U, 0x02000022U,
    0x02000220U, 0x02000222U, 0x02010021U, 0x02010121U,
    0x02010221U, 0x02020020U, 0x02020022U, 0x02020220U,
    0x02020222U, 0x00011001U, 0x00011100U, 0x00011102U,
    0x00021101U, 0x01001001U, 0x01001201U, 0x01011101U,
    0x01011202U, 0x01021100U, 0x01021101U, 0x02011001U,
    0x02011201U, 0x02021101U, 0x00001011U, 0x00001110U,
    0x00001111U, 0x00001112U, 0x00011111U, 0x00011210U,
    0x00011212U, 0x00021211U, 0x01001010U, 0x01001111U,
    0x01001212U, 0x01011010U, 0x01011011U, 0x01011110U,
    0x01011111U, 0x01011112U, 0x01011211U, 0x01021010U,
    0x01021012U, 0x01021111U, 0x01021210U, 0x01021212U,
    0x02001011U, 0x02011011U, 0x02011111U, 0x02011210U,
    0x02011212U, 0x02021011U, 0x02021110U, 0x02021111U,
    0x02021112U, 0x02021211U, 0x00011120U, 0x00011221U,
    0x01001021U, 0x01001120U, 0x01011020U, 0x01011022U,
    0x01011121U, 0x01011220U, 0x01021020U, 0x01021021U,
    0x01021122U, 0x01021221U, 0x02001121U, 0x02011021U,
    0x02011120U, 0x02011221U, 0x00002000U, 0x00002002U,
    0x00002200U, 0x00002202U, 0x00012101U, 0x00022000U,
    0x00022002U, 0x00022200U, 0x00022202U, 0x01002101U,
    0x01012001U, 0x01012102U, 0x01022101U, 0x02002000U,
    0x02002002U, 0x02002200U, 0x02002202U, 0x02012101U,
    0x02022000U, 0x02022002U, 0x02022200U, 0x02022202U,
    0x00002111U, 0x00012011U, 0x00012110U, 0x00012211U,
    0x00022110U, 0x00022111U, 0x01002011U, 0x01012010U,
    0x01012011U, 0x01012111U, 0x01022011U, 0x01022110U,
    0x01022211U, 0x02012011U, 0x02012110U, 0x02012112U,
    0x02012211U, 0x02022111U, 0x00002020U, 0x00002022U,
    0x00002220U, 0x00002222U, 0x00012121U, 0x00022020U,
    0x00022022U, 0x00022220U, 0x00022222U, 0x01002121U,
    0x01012021U, 0x01012221U, 0x01022021U, 0x01022121U,
    0x02002020U, 0x02002022U, 0x02002121U, 0x02002220U,
    0x02002222U, 0x02012121U, 0x02022020U, 0x02022022U,
    0x02022220U, 0x02022222U, 0x00110000U, 0x00110001U,
    0x00110100U, 0x00110201U, 0x00120100U, 0x00120101U,
    0x01100001U, 0x01100100U, 0x01110000U, 0x01110101U,
    0x01110200U, 0x01120001U, 0x01120100U, 0x01120101U,
    0x01120201U, 0x02110001U, 0x02110100U, 0x02110102U,
    0x02120001U, 0x02120101U, 0x00100011U, 0x00100110U,
    0x00100112U, 0x00100211U, 0x00110010U, 0x00110012U,
    0x00110111U, 0x00110210U, 0x00120011U, 0x00120110U,
    0x00120211U, 0x01100111U, 0x01100212U, 0x01110010U,
    0x01110011U, 0x01110012U, 0x01110110U, 0x01110111U,
    0x01110112U, 0x01110211U, 0x01120010U, 0x01120111U,
    0x02100110U, 0x02110012U, 0x02110111U, 0x02120011U,
    0x02120110U, 0x00110021U, 0x00110120U, 0x00110122U,
    0x00120121U, 0x01100020U, 0x01100122U, 0x01100221U,
    0x01110022U, 0x01110121U, 0x01110220U, 0x01110222U,
    0x01120120U, 0x01120122U, 0x02100121U, 0x02110021U,
    0x02110120U, 0x02110122U, 0x02120121U, 0x00101001U,
    0x00101102U, 0x00101201U, 0x00111100U, 0x00111101U,
    0x00111200U, 0x00111201U, 0x00121001U, 0x00121102U,
    0x01101001U, 0x01101101U, 0x01101102U, 0x01101200U,
    0x01101202U, 0x01111001U, 0x01111100U, 0x01111101U,
    0x01111102U, 0x01111201U, 0x01121002U, 0x01121101U,
    0x01121200U, 0x02101100U, 0x02101201U, 0x02111000U,
    0x02111100U, 0x02111101U, 0x02111200U, 0x02111201U,
    0x02111202U, 0x02121001U, 0x02121100U, 0x02121101U,
    0x02121201U, 0x00101012U, 0x00101111U, 0x00101212U,
    0x00111011U, 0x00111110U, 0x00111111U, 0x00111112U,
    0x00111211U, 0x00121010U, 0x00121012U, 0x00121111U,
    0x00121210U, 0x00121212U, 0x01101011U, 0x01101110U,
    0x01101111U, 0x01101112U, 0x01111011U, 0x01111012U,
    0x01111110U, 0x01111111U, 0x01111112U, 0x01111211U,
    0x01111212U, 0x01121011U, 0x01121110U, 0x01121111U,
    0x01121112U, 0x01121211U, 0x02101010U, 0x02101012U,
    0x02101110U, 0x02101111U, 0x02101210U, 0x02101212U,
    0x02111010U, 0x02111011U, 0x02111110U, 0x02111111U,
    0x02111112U, 0x02111211U, 0x02111212U, 0x02121010U,
    0x02121012U, 0x02121111U, 0x00101021U, 0x00101120U,
    0x00101121U, 0x00101122U, 0x00111121U, 0x00111122U,
    0x00111220U, 0x00111222U, 0x00121021U, 0x00121122U,
    0x01101020U, 0x01101022U, 0x01101120U, 0x01101121U,
    0x01101220U, 0x01101222U, 0x01111021U, 0x01111121U,
    0x01111122U, 0x01111220U, 0x01111221U, 0x01121021U,
    0x01121120U, 0x01121121U, 0x01121220U, 0x01121221U,
    0x01121222U, 0x02101122U, 0x02101222U, 0x02111022U,
    0x02111121U, 0x02121120U, 0x02121221U, 0x00112001U,
    0x00112102U, 0x00122101U, 0x01102001U, 0x01102100U,
    0x01102102U, 0x01102201U, 0x01112000U, 0x01112101U,
    0x01112200U, 0x01112202U, 0x01122000U, 0x01122001U,
    0x01122100U, 0x01122102U, 0x01122201U, 0x02102101U,
    0x02112001U, 0x02112100U, 0x02122101U, 0x00112010U,
    0x00112012U, 0x00112111U, 0x00112212U, 0x00122011U,
    0x00122111U, 0x01102012U, 0x01102110U, 0x01102111U,
    0x01102210U, 0x01112011U, 0x01112110U, 0x01112111U,
    0x01112112U, 0x01112211U, 0x01112212U, 0x01122010U,
    0x01122111U, 0x01122212U, 0x02102211U, 0x02112011U,
    0x02112012U, 0x02112111U, 0x02112210U, 0x02122011U,
    0x02122112U, 0x02122211U, 0x00102221U, 0x00112122U,
    0x00122120U, 0x00122122U, 0x01102120U, 0x01102122U,
    0x01102221U, 0x01112020U, 0x01112022U, 0x01112121U,
    0x01112220U, 0x01122021U, 0x01122122U, 0x01122221U,
    0x02102121U, 0x02112021U, 0x02112122U, 0x02112222U,
    0x00200000U, 0x00200002U, 0x00200200U, 0x00200202U,
    0x00210101U, 0x00220000U, 0x00220002U, 0x00220101U,
    0x00220200U, 0x00220202U, 0x01200101U, 0x01210001U,
    0x01210201U, 0x01220001U, 0x01220101U, 0x02200000U,
    0x02200002U, 0x02200200U, 0x02200202U, 0x02210101U,
    0x02220000U, 0x02220002U, 0x02220101U, 0x02220200U,
    0x02220202U, 0x00200111U, 0x00210011U, 0x00210110U,
    0x00210211U, 0x00220111U, 0x01200012U, 0x01200110U,
    0x01200211U, 0x01210111U, 0x01210210U, 0x01210212U,
    0x01220011U, 0x01220110U, 0x01220111U, 0x01220112U,
    0x02200111U, 0x02210010U, 0x02210112U, 0x02210211U,
    0x02220111U, 0x00200021U, 0x00200220U, 0x00200222U,
    0x00210021U, 0x00210121U, 0x00220020U, 0x00220022U,
    0x00220220U, 0x00220222U, 0x01200121U, 0x01210021U,
    0x01210122U, 0x01210221U, 0x01220121U, 0x02200021U,
    0x02200220U, 0x02200222U, 0x02210021U, 0x02210121U,
    0x02220020U, 0x02220022U, 0x02220220U, 0x02220222U,
    0x00201101U, 0x00211100U, 0x00211102U, 0x00211201U,
    0x00221101U, 0x01201100U, 0x01201101U, 0x01201102U,
    0x01201201U, 0x01211002U, 0x01211101U, 0x01211200U,
    0x01211202U, 0x01221102U, 0x02201101U, 0x02211001U,
    0x02211100U, 0x02211201U, 0x02221001U, 0x02221101U,
    0x00201211U, 0x00211111U, 0x00221011U, 0x00221211U,
    0x01201010U, 0x01201111U, 0x01201210U, 0x01211011U,
    0x01211110U, 0x01211111U, 0x01211211U, 0x01221012U,
    0x01221111U, 0x01221210U, 0x02201211U, 0x02211010U,
    0x02211110U, 0x02211111U, 0x02211210U, 0x02211212U,
    0x02221011U, 0x02221110U, 0x02221112U, 0x02221211U,
    0x00201121U, 0x00211020U, 0x00211022U, 0x00211221U,
    0x00221121U, 0x01201021U, 0x01201221U, 0x01211121U,
    0x01221020U, 0x01221021U, 0x01221221U, 0x02201120U,
    0x02201122U, 0x02211020U, 0x02211222U, 0x00202000U,
    0x00202002U, 0x00202200U, 0x00202202U, 0x00212101U,
    0x00222000U, 0x00222002U, 0x00222200U, 0x00222202U,
    0x01202101U, 0x01212001U, 0x01212100U, 0x01222101U,
    0x02202000U, 0x02202002U, 0x02202200U, 0x02202202U,
    0x02222000U, 0x02222002U, 0x02222200U, 0x02222202U,
    0x00202211U, 0x00212011U, 0x00212110U, 0x00212211U,
    0x00222111U, 0x01202112U, 0x01202211U, 0x01212012U,
    0x01212111U, 0x01222011U, 0x01222110U, 0x01222112U,
    0x01222211U, 0x02202111U, 0x02212010U, 0x02212112U,
    0x02212211U, 0x02222110U, 0x02222111U, 0x00202020U,
    0x00202022U, 0x00202220U, 0x00202222U, 0x00222020U,
    0x00222022U, 0x00222220U, 0x00222222U, 0x01202121U,
    0x01212021U, 0x01212122U, 0x01212221U, 0x01222121U,
    0x02202020U, 0x02202022U, 0x02202220U, 0x02202222U,
    0x02212121U, 0x02222020U, 0x02222022U, 0x02222220U,
    0x02222222U, 0x10000101U, 0x10010001U, 0x10010102U,
    0x10020101U, 0x11000201U, 0x11010002U, 0x11010101U,
    0x11010200U, 0x11010202U, 0x11020001U, 0x11020100U,
    0x11020102U, 0x12010100U, 0x12010201U, 0x12020001U,
    0x12020102U, 0x10000010U, 0x10000011U, 0x10000110U,
    0x10000112U, 0x10000211U, 0x10010012U, 0x10010111U,
    0x10010112U, 0x10010210U, 0x10010212U, 0x10020011U,
    0x10020112U, 0x10020211U, 0x11000111U, 0x11000210U,
    0x11000212U, 0x11010011U, 0x11010110U, 0x11010111U,
    0x11010112U, 0x11010211U, 0x11010212U, 0x11020111U,
    0x11020210U, 0x11020212U, 0x12000011U, 0x12000110U,
    0x12000112U, 0x12010010U, 0x12010012U, 0x12010111U,
    0x12020010U, 0x12020011U, 0x12020012U, 0x10000121U,
    0x10010021U, 0x10010120U, 0x10010122U, 0x10020121U,
    0x11000021U, 0x11010022U, 0x11010121U, 0x11010222U,
    0x11020120U, 0x11020221U, 0x12000221U, 0x12010120U,
    0x12020121U, 0x10001001U, 0x10011101U, 0x10011201U,
    0x10021201U, 0x11001101U, 0x11001200U, 0x11001202U,
    0x11011001U, 0x11011100U, 0x11011101U, 0x11011102U,
    0x11021001U, 0x11021002U, 0x11021101U, 0x11021200U,
    0x11021202U, 0x12001001U, 0x12001102U, 0x12001201U,
    0x12011000U, 0x12011002U, 0x12011101U, 0x12021000U,
    0x12021001U, 0x12021201U, 0x10001011U, 0x10001012U,
    0x10001111U, 0x10001212U, 0x10011011U, 0x10011110U,
    0x10011111U, 0x10011112U, 0x10011211U, 0x10021010U,
    0x10021111U, 0x10021212U, 0x11001011U, 0x11001110U,
    0x11001111U, 0x11001112U, 0x11001211U, 0x11011010U,
    0x11011011U, 0x11011110U, 0x11011111U, 0x11011112U,
    0x11011210U, 0x11011211U, 0x11021011U, 0x11021110U,
    0x11021111U, 0x11021112U, 0x11021211U, 0x12001012U,
    0x12001110U, 0x12001111U, 0x12001210U, 0x12011011U,
    0x12011110U, 0x12011111U, 0x12011112U, 0x12011211U,
    0x12011212U, 0x12021111U, 0x12021210U, 0x12021212U,
    0x10001021U, 0x10001121U, 0x10001221U, 0x10011120U,
    0x10011121U, 0x10011220U, 0x10011222U, 0x10021021U,
    0x10021120U, 0x10021221U, 0x11001020U, 0x11001022U,
    0x11001121U, 0x11001220U, 0x11011020U, 0x11011021U,
    0x11011022U, 0x11011121U, 0x11011122U, 0x11011221U,
    0x11021022U, 0x11021121U, 0x11021220U, 0x12001021U,
    0x12001121U, 0x12001222U, 0x12011120U, 0x12011121U,
    0x12021021U, 0x12021120U, 0x12021122U, 0x10002101U,
    0x10012001U, 0x10012101U, 0x10012202U, 0x10022101U,
    0x11002002U, 0x11002201U, 0x11012000U, 0x11012101U,
    0x11012200U, 0x11022001U, 0x11022100U, 0x11022102U,
    0x11022201U, 0x12002101U, 0x12012001U, 0x12012100U,
    0x12012102U, 0x12012201U, 0x12022101U, 0x10002011U,
    0x10002111U, 0x10002112U, 0x10002212U, 0x10012010U,
    0x10012110U, 0x10012111U, 0x10012210U, 0x10022011U,
    0x10022110U, 0x10022112U, 0x11002010U, 0x11002111U,
    0x11002212U, 0x11012011U, 0x11012012U, 0x11012110U,
    0x11012111U, 0x11012112U, 0x11012211U, 0x11022010U,
    0x11022012U, 0x11022111U, 0x11022112U, 0x11022212U,
    0x12002112U, 0x12002211U, 0x12012012U, 0x12012111U,
    0x12012112U, 0x12012210U, 0x12022011U, 0x12022110U,
    0x12022112U, 0x12022211U, 0x10012122U, 0x11002120U,
    0x11002122U, 0x11002221U, 0x11012121U, 0x11012220U,
    0x11012222U, 0x11022120U, 0x11022221U, 0x12012120U,
    0x12022121U, 0x10100001U, 0x10100100U, 0x10100101U,
    0x10100102U, 0x10100201U, 0x10110002U, 0x10110101U,
    0x10110202U, 0x10120001U, 0x10120100U, 0x10120201U,
    0x11100000U, 0x11100101U, 0x11100200U, 0x11110001U,
    0x11110100U, 0x11110101U, 0x11110102U, 0x11110201U,
    0x11120101U, 0x11120200U, 0x12100102U, 0x12100201U,
    0x12110101U, 0x12110200U, 0x12120000U, 0x12120001U,
    0x12120102U, 0x12120201U, 0x10100111U, 0x10100210U,
    0x10100211U, 0x10100212U, 0x10110011U, 0x10110110U,
    0x10110111U, 0x10110112U, 0x10110210U, 0x10110211U,
    0x10120010U, 0x10120111U, 0x10120112U, 0x10120210U,
    0x10120212U, 0x11100011U, 0x11100110U, 0x11100111U,
    0x11100112U, 0x11100211U, 0x11110010U, 0x11110011U,
    0x11110012U, 0x11110110U, 0x11110111U, 0x11110112U,
    0x11110210U, 0x11110211U, 0x11110212U, 0x11120011U,
    0x11120110U, 0x11120111U, 0x11120112U, 0x11120211U,
    0x12100012U, 0x12100111U, 0x12110011U, 0x12110110U,
    0x12110111U, 0x12110112U, 0x12110211U, 0x12120010U,
    0x12120111U, 0x12120212U, 0x10100021U, 0x10100122U,
    0x10110022U, 0x10110121U, 0x10110222U, 0x10120021U,
    0x10120120U, 0x11100022U, 0x11100121U, 0x11100222U,
    0x11110021U, 0x11110120U, 0x11110121U, 0x11110122U,
    0x11110221U, 0x11120022U, 0x11120121U, 0x12100121U,
    0x12110020U, 0x12110022U, 0x12110121U, 0x12110221U,
    0x12110222U, 0x12120120U, 0x10101100U, 0x10101101U,
    0x10111001U, 0x10111100U, 0x10111101U, 0x10111102U,
    0x10111200U, 0x10111201U, 0x10121001U, 0x10121101U,
    0x10121200U, 0x10121202U, 0x11101001U, 0x11101100U,
    0x11101101U, 0x11101102U, 0x11101201U, 0x11101202U,
    0x11111000U, 0x11111001U, 0x11111100U, 0x11111101U,
    0x11111102U, 0x11111200U, 0x11111201U, 0x11111202U,
    0x11121001U, 0x11121002U, 0x11121100U, 0x11121101U,
    0x11121102U, 0x11121201U, 0x12101000U, 0x12101200U,
    0x12101202U, 0x12111001U, 0x12111100U, 0x12111101U,
    0x12111102U, 0x12111201U, 0x12121001U, 0x12121100U,
    0x12121101U, 0x12121202U, 0x10101011U, 0x10101012U,
    0x10101110U, 0x10101111U, 0x10101112U, 0x10101211U,
    0x10111010U, 0x10111011U, 0x10111012U, 0x10111110U,
    0x10111111U, 0x10111112U, 0x10111211U, 0x10111212U,
    0x10121011U, 0x10121110U, 0x10121111U, 0x10121112U,
    0x10121211U, 0x11101010U, 0x11101011U, 0x11101012U,
    0x11101110U, 0x11101111U, 0x11101112U, 0x11101210U,
    0x11101211U, 0x11111010U, 0x11111011U, 0x11111012U,
    0x11111110U, 0x11111111U, 0x11111112U, 0x11111210U,
    0x11111211U, 0x11111212U, 0x11121010U, 0x11121011U,
    0x11121110U, 0x11121111U, 0x11121112U, 0x11121210U,
    0x11121211U, 0x11121212U, 0x12101011U, 0x12101110U,
    0x12101111U, 0x12101211U, 0x12101212U, 0x12111010U,
    0x12111011U, 0x12111110U, 0x12111111U, 0x12111112U,
    0x12111210U, 0x12111211U, 0x12121011U, 0x12121110U,
    0x12121111U, 0x12121112U, 0x12121211U, 0x10101020U,
    0x10101021U, 0x10101022U, 0x10101120U, 0x10101122U,
    0x10101220U, 0x10101221U, 0x10111021U, 0x10111120U,
    0x10111121U, 0x10111220U, 0x10111221U, 0x10121020U,
    0x10121021U, 0x10121022U, 0x10121120U, 0x10121121U,
    0x10121122U, 0x10121220U, 0x10121221U, 0x11101021U,
    0x11101121U, 0x11101122U, 0x11101220U, 0x11101221U,
    0x11101222U, 0x11111020U, 0x11111021U, 0x11111022U,
    0x11111120U, 0x11111121U, 0x11111122U, 0x11111220U,
    0x11111221U, 0x11111222U, 0x11121021U, 0x11121120U,
    0x11121121U, 0x11121221U, 0x12101022U, 0x12101121U,
    0x12101122U, 0x12101220U, 0x12101221U, 0x12101222U,
    0x12111021U, 0x12111121U, 0x12111222U, 0x12121022U,
    0x12121121U, 0x12121122U, 0x12121220U, 0x12121221U,
    0x10102100U, 0x10102101U, 0x10102102U, 0x10102201U,
    0x10112000U, 0x10112101U, 0x10112200U, 0x10122001U,
    0x10122202U, 0x11102101U, 0x11102200U, 0x11102202U,
    0x11112001U, 0x11112100U, 0x11112101U, 0x11112102U,
    0x11112200U, 0x11112201U, 0x11122000U, 0x11122002U,
    0x11122100U, 0x11122101U, 0x12102002U, 0x12102201U,
    0x12112000U, 0x12112002U, 0x12112101U, 0x12112200U,
    0x12122001U, 0x12122201U, 0x10102011U, 0x10102012U,
    0x10102111U, 0x10102212U, 0x10112011U, 0x10112110U,
    0x10112111U, 0x10112112U, 0x10112211U, 0x10122111U,
    0x11102011U, 0x11102110U, 0x11102111U, 0x11102112U,
    0x11102211U, 0x11112010U, 0x11112011U, 0x11112012U,
    0x11112110U, 0x11112111U, 0x11112112U, 0x11112210U,
    0x11112211U, 0x11112212U, 0x11122011U, 0x11122110U,
    0x11122111U, 0x11122112U, 0x11122211U, 0x12102011U,
    0x12102111U, 0x12102211U, 0x12112011U, 0x12112110U,
    0x12112111U, 0x12112112U, 0x12112210U, 0x12112211U,
    0x12122111U, 0x10102120U, 0x10102220U, 0x10112121U,
    0x10112222U, 0x10122020U, 0x10122121U, 0x10122122U,
    0x10122221U, 0x11102121U, 0x11102220U, 0x11102221U,
    0x11112021U, 0x11112121U, 0x11112122U, 0x11112220U,
    0x11112221U, 0x11122022U, 0x11122121U, 0x11122220U,
    0x11122222U, 0x12102021U, 0x12102222U, 0x12112022U,
    0x12112121U, 0x12112122U, 0x12112220U, 0x12112222U,
    0x12122021U, 0x10200101U, 0x10210100U, 0x10210102U,
    0x10210201U, 0x10220101U, 0x11200100U, 0x11210000U,
    0x11210101U, 0x11210102U, 0x11210200U, 0x11210202U,
    0x11220001U, 0x11220100U, 0x11220102U, 0x11220201U,
    0x12200001U, 0x12210102U, 0x12220101U, 0x10200011U,
    0x10200110U, 0x10200112U, 0x10200211U, 0x10210012U,
    0x10210111U, 0x10220011U, 0x10220012U, 0x10220112U,
    0x10220211U, 0x11200111U, 0x11200211U, 0x11210011U,
    0x11210111U, 0x11210112U, 0x11210211U, 0x11220111U,
    0x11220112U, 0x11220212U, 0x12200110U, 0x12200212U,
    0x12210012U, 0x12210111U, 0x12220011U, 0x12220112U,
    0x12220211U, 0x10210021U, 0x10210122U, 0x10210221U,
    0x11200020U, 0x11200021U, 0x11200122U, 0x11210121U,
    0x11210122U, 0x11210220U, 0x11220020U, 0x12200121U,
    0x12210021U, 0x12210122U, 0x12220121U, 0x10211001U,
    0x10211002U, 0x10211101U, 0x10211102U, 0x10211202U,
    0x10221001U, 0x10221102U, 0x10221201U, 0x11201000U,
    0x11201002U, 0x11201101U, 0x11201200U, 0x11201202U,
    0x11211001U, 0x11211100U, 0x11211101U, 0x11211102U,
    0x11211201U, 0x11211202U, 0x11221000U, 0x11221002U,
    0x11221101U, 0x12201100U, 0x12201101U, 0x12201201U,
    0x12211000U, 0x12211002U, 0x12211100U, 0x12211101U,
    0x12211102U, 0x12211200U, 0x12211202U, 0x12221001U,
    0x12221100U, 0x12221201U, 0x10201111U, 0x10201210U,
    0x10201212U, 0x10211011U, 0x10211111U, 0x10211112U,
    0x10211211U, 0x11201110U, 0x11201111U, 0x11201112U,
    0x11201211U, 0x11211010U, 0x11211011U, 0x11211110U,
    0x11211111U, 0x11211112U, 0x11211211U, 0x11221011U,
    0x11221110U, 0x11221111U, 0x11221112U, 0x11221211U,
    0x12201112U, 0x12201211U, 0x12201212U, 0x12211011U,
    0x12211111U, 0x12211112U, 0x12211211U, 0x12211212U,
    0x12221012U, 0x12221111U, 0x12221112U, 0x12221210U,
    0x10201022U, 0x10201221U, 0x10211121U, 0x10221020U,
    0x10221122U, 0x10221220U, 0x10221221U, 0x11201020U,
    0x11201121U, 0x11201220U, 0x11201222U, 0x11211021U,
    0x11211120U, 0x11211121U, 0x11211122U, 0x11211220U,
    0x11211222U, 0x11221020U, 0x11221121U, 0x11221220U,
    0x12201020U, 0x12201022U, 0x12201121U, 0x12201222U,
    0x12211120U, 0x12211122U, 0x12211220U, 0x12211221U,
    0x12221020U, 0x12221120U, 0x12221122U, 0x12221222U,
    0x10212102U, 0x10212201U, 0x10222101U, 0x11202001U,
    0x11212002U, 0x11212101U, 0x11212202U, 0x11222001U,
    0x11222201U, 0x12202101U, 0x12212001U, 0x12212200U,
    0x12222102U, 0x10202011U, 0x10202110U, 0x10212010U,
    0x10212111U, 0x10222011U, 0x10222110U, 0x10222112U,
    0x10222211U, 0x11202010U, 0x11202011U, 0x11202111U,
    0x11202112U, 0x11202210U, 0x11212011U, 0x11212110U,
    0x11212111U, 0x11212112U, 0x11212211U, 0x11222010U,
    0x11222111U, 0x11222212U, 0x12202012U, 0x12202110U,
    0x12202212U, 0x12212111U, 0x12222011U, 0x12222110U,
    0x12222111U, 0x12222211U, 0x10212021U, 0x10212122U,
    0x10212220U, 0x11202021U, 0x11202120U, 0x11202221U,
    0x11212020U, 0x11212121U, 0x11212220U, 0x11212222U,
    0x11222120U, 0x11222121U, 0x11222221U, 0x12202122U,
    0x12212120U, 0x12212220U, 0x12212222U, 0x12222122U,
    0x20000000U, 0x20000002U, 0x20000200U, 0x20000202U,
    0x20020000U, 0x20020002U, 0x20020200U, 0x20020202U,
    0x21000101U, 0x21010000U, 0x21010001U, 0x21010100U,
    0x21010102U, 0x21010201U, 0x21020101U, 0x22000000U,
    0x22000002U, 0x22000200U, 0x22000202U, 0x22010101U,
    0x22020000U, 0x22020002U, 0x22020200U, 0x22020202U,
    0x20000111U, 0x20010011U, 0x20010110U, 0x20010112U,
    0x20010211U, 0x20020111U, 0x21000011U, 0x21000110U,
    0x21000211U, 0x21010010U, 0x21010012U, 0x21010111U,
    0x21010112U, 0x21010210U, 0x21010211U, 0x21020110U,
    0x21020112U, 0x21020211U, 0x22000111U, 0x22000211U,
    0x22010110U, 0x22010112U, 0x22010211U, 0x22020111U,
    0x20000020U, 0x20000022U, 0x20000220U, 0x20000222U,
    0x20010121U, 0x20020020U, 0x20020022U, 0x20020220U,
    0x20020222U, 0x21010021U, 0x21010120U, 0x21010221U,
    0x21020121U, 0x22000020U, 0x22000022U, 0x22000220U,
    0x22000222U, 0x22010121U, 0x22020020U, 0x22020022U,
    0x22020220U, 0x22020222U, 0x20011100U, 0x20011201U,
    0x21001001U, 0x21001100U, 0x21011001U, 0x21011101U,
    0x21011202U, 0x21021001U, 0x21021100U, 0x21021201U,
    0x22011100U, 0x22011201U, 0x20001011U, 0x20001211U,
    0x20011012U, 0x20011111U, 0x20011212U, 0x20021112U,
    0x20021211U, 0x21001010U, 0x21001011U, 0x21001111U,
    0x21001210U, 0x21011011U, 0x21011110U, 0x21011111U,
    0x21011112U, 0x21011211U, 0x21011212U, 0x21021111U,
    0x21021112U, 0x21021210U, 0x21021212U, 0x22001011U,
    0x22001110U, 0x22001112U, 0x22001211U, 0x22011010U,
    0x22011012U, 0x22011111U, 0x22011210U, 0x22021112U,
    0x20011021U, 0x20011122U, 0x20011221U, 0x20021121U,
    0x21001021U, 0x21001120U, 0x21001221U, 0x21001222U,
    0x21011020U, 0x21011121U, 0x21011221U, 0x21011222U,
    0x21021021U, 0x21021122U, 0x21021222U, 0x22001121U,
    0x22011021U, 0x22011222U, 0x22021120U, 0x20002000U,
    0x20002002U, 0x20002200U, 0x20002202U, 0x20012101U,
    0x20022000U, 0x20022002U, 0x20022200U, 0x20022202U,
    0x21002001U, 0x21002101U, 0x21012001U, 0x21012100U,
    0x21012201U, 0x21022101U, 0x21022201U, 0x22002000U,
    0x22002002U, 0x22002200U, 0x22002202U, 0x22012101U,
    0x22022000U, 0x22022002U, 0x22022200U, 0x22022202U,
    0x20002111U, 0x20002112U, 0x20012011U, 0x20012110U,
    0x20012112U, 0x20022111U, 0x21002011U, 0x21002110U,
    0x21002112U, 0x21002211U, 0x21012010U, 0x21012012U,
    0x21012111U, 0x21012212U, 0x21022011U, 0x21022110U,
    0x22002111U, 0x22012112U, 0x22012211U, 0x22022111U,
    0x20002020U, 0x20002022U, 0x20002220U, 0x20002222U,
    0x20012121U, 0x20022020U, 0x20022022U, 0x20022220U,
    0x20022222U, 0x21002121U, 0x21012021U, 0x21012120U,
    0x21012122U, 0x22002020U, 0x22002022U, 0x22002220U,
    0x22002222U, 0x22012121U, 0x22022020U, 0x22022022U,
    0x22022220U, 0x22022222U, 0x20100101U, 0x20110001U,
    0x20110102U, 0x20110200U, 0x20110201U, 0x20120101U,
    0x21100001U, 0x21100102U, 0x21100201U, 0x21110101U,
    0x21110200U, 0x21110202U, 0x21120201U, 0x21120202U,
    0x22100101U, 0x22110001U, 0x22110100U, 0x22110102U,
    0x22110201U, 0x22120101U, 0x20100011U, 0x20100110U,
    0x20100112U, 0x20100211U, 0x20110010U, 0x20110111U,
    0x20110210U, 0x20110212U, 0x20120011U, 0x20120110U,
    0x20120112U, 0x20120211U, 0x21100010U, 0x21100111U,
    0x21110010U, 0x21110011U, 0x21110110U, 0x21110111U,
    0x21110112U, 0x21110211U, 0x21120012U, 0x21120111U,
    0x22100110U, 0x22100112U, 0x22110012U, 0x22110111U,
    0x22110210U, 0x22120011U, 0x22120110U, 0x22120112U,
    0x22120211U, 0x20100121U, 0x20110021U, 0x20110120U,
    0x20110221U, 0x20120121U, 0x21100120U, 0x21100122U,
    0x21100221U, 0x21110020U, 0x21110022U, 0x21110121U,
    0x21110220U, 0x21120122U, 0x21120221U, 0x22100121U,
    0x22110120U, 0x22110122U, 0x22120221U, 0x20101001U,
    0x20101100U, 0x20101102U, 0x20111000U, 0x20111101U,
    0x20111200U, 0x20121102U, 0x21101000U, 0x21101202U,
    0x21111001U, 0x21111100U, 0x21111101U, 0x21111102U,
    0x21111200U, 0x21111201U, 0x21121000U, 0x21121001U,
    0x21121002U, 0x21121101U, 0x22101100U, 0x22101102U,
    0x22111002U, 0x22111100U, 0x22111101U, 0x22111200U,
    0x22121001U, 0x22121201U, 0x20101010U, 0x20101111U,
    0x20101210U, 0x20101212U, 0x20111010U, 0x20111011U,
    0x20111110U, 0x20111111U, 0x20111112U, 0x20111211U,
    0x20121011U, 0x20121111U, 0x20121211U, 0x20121212U,
    0x21101011U, 0x21101110U, 0x21101111U, 0x21101112U,
    0x21101211U, 0x21111010U, 0x21111011U, 0x21111012U,
    0x21111110U, 0x21111111U, 0x21111112U, 0x21111210U,
    0x21111211U, 0x21111212U, 0x21121011U, 0x21121110U,
    0x21121111U, 0x21121112U, 0x21121211U, 0x22101011U,
    0x22101111U, 0x22101210U, 0x22111011U, 0x22111012U,
    0x22111110U, 0x22111111U, 0x22111112U, 0x22111211U,
    0x22111212U, 0x22121010U, 0x22121012U, 0x22121111U,
    0x22121210U, 0x22121212U, 0x20101021U, 0x20101120U,
    0x20111020U, 0x20111121U, 0x20111221U, 0x20121020U,
    0x20121122U, 0x20121221U, 0x21101121U, 0x21101220U,
    0x21101221U, 0x21111021U, 0x21111022U, 0x21111121U,
    0x21111122U, 0x21111221U, 0x21121121U, 0x21121220U,
    0x22101022U, 0x22101120U, 0x22101221U, 0x22101222U,
    0x22111022U, 0x22111120U, 0x22111121U, 0x22121120U,
    0x22121122U, 0x22121221U, 0x20102101U, 0x20112102U,
    0x20112201U, 0x20122101U, 0x21102001U, 0x21102102U,
    0x21112000U, 0x21112002U, 0x21112101U, 0x21112102U,
    0x21112202U, 0x21122100U, 0x21122101U, 0x22102101U,
    0x22112001U, 0x22112102U, 0x22112201U, 0x22122101U,
    0x20102110U, 0x20102112U, 0x20102211U, 0x20112010U,
    0x20112012U, 0x20112111U, 0x20112210U, 0x20112212U,
    0x20122010U, 0x20122011U, 0x20122110U, 0x20122112U,
    0x21102010U, 0x21102012U, 0x21102111U, 0x21102210U,
    0x21102212U, 0x21112011U, 0x21112110U, 0x21112111U,
    0x21112112U, 0x21112211U, 0x21122012U, 0x21122111U,
    0x21122112U, 0x21122212U, 0x22102011U, 0x22102110U,
    0x22112010U, 0x22112012U, 0x22112111U, 0x22112212U,
    0x22122011U, 0x22122112U, 0x20102121U, 0x20112121U,
    0x20122121U, 0x21102120U, 0x21102122U, 0x21102221U,
    0x21112020U, 0x21112121U, 0x21112220U, 0x21122021U,
    0x22102121U, 0x22112021U, 0x22112120U, 0x22112121U,
    0x22112122U, 0x20200000U, 0x20200002U, 0x20200200U,
    0x20200202U, 0x20210101U, 0x20220000U, 0x20220002U,
    0x20220200U, 0x20220202U, 0x21200101U, 0x21210001U,
    0x21210100U, 0x21210102U, 0x21210201U, 0x22200000U,
    0x22200002U, 0x22200200U, 0x22200202U, 0x22210101U,
    0x22220000U, 0x22220002U, 0x22220200U, 0x22220202U,
    0x20200111U, 0x20200211U, 0x20210011U, 0x20210110U,
    0x20210112U, 0x20210211U, 0x20210212U, 0x21200112U,
    0x21200211U, 0x21210011U, 0x21210111U, 0x21210210U,
    0x21210212U, 0x21220011U, 0x21220110U, 0x22200111U,
    0x22210010U, 0x22210012U, 0x22210112U, 0x22210211U,
    0x20200022U, 0x20200220U, 0x20200222U, 0x20210020U,
    0x20210221U, 0x20220022U, 0x20220220U, 0x20220222U,
    0x21200121U, 0x21210021U, 0x21210122U, 0x21210221U,
    0x21220121U, 0x22200020U, 0x22200022U, 0x22200220U,
    0x22200222U, 0x22210121U, 0x22220020U, 0x22220022U,
    0x22220220U, 0x22220222U, 0x20211201U, 0x20221101U,
    0x21201001U, 0x21201100U, 0x21211000U, 0x21211100U,
    0x21211101U, 0x21211200U, 0x21211202U, 0x21221001U,
    0x21221101U, 0x21221102U, 0x21221200U, 0x21221201U,
    0x22201101U, 0x20201112U, 0x20201211U, 0x20211010U,
    0x20211012U, 0x20211111U, 0x20211210U, 0x20221112U,
    0x20221211U, 0x21201012U, 0x21201111U, 0x21211011U,
    0x21211110U, 0x21211111U, 0x21211112U, 0x21211211U,
    0x21221111U, 0x21221212U, 0x22201011U, 0x22201110U,
    0x22201111U, 0x22201112U, 0x22201211U, 0x22211012U,
    0x22211111U, 0x22211210U, 0x20201121U, 0x20211021U,
    0x20211122U, 0x20211222U, 0x20221021U, 0x20221121U,
    0x21201120U, 0x21201122U, 0x21201222U, 0x21211022U,
    0x21211121U, 0x21211122U, 0x21211220U, 0x21221020U,
    0x21221022U, 0x22201122U, 0x22211020U, 0x22211121U,
    0x22211122U, 0x22211221U, 0x22221021U, 0x22221120U,
    0x22221122U, 0x20202000U, 0x20202002U, 0x20202200U,
    0x20202202U, 0x20222000U, 0x20222002U, 0x20222200U,
    0x20222202U, 0x21212001U, 0x21212100U, 0x21212102U,
    0x21212201U, 0x22202000U, 0x22202002U, 0x22202200U,
    0x22202202U, 0x22212101U, 0x22222000U, 0x22222002U,
    0x22222200U, 0x22222202U, 0x20202111U, 0x20212110U,
    0x20212211U, 0x20222011U, 0x20222111U, 0x21202011U,
    0x21212010U, 0x21212111U, 0x21212212U, 0x21222011U,
    0x21222112U, 0x21222211U, 0x22212010U, 0x22212112U,
    0x20202020U, 0x20202022U, 0x20202220U, 0x20202222U,
    0x20222020U, 0x20222022U, 0x20222220U, 0x20222222U,
    0x21212021U, 0x21212120U, 0x21212122U, 0x22202020U,
    0x22202022U, 0x22202220U, 0x22202222U, 0x22212121U,
    0x22222020U, 0x22222022U, 0x22222220U, 0x22222222U,
};

// sr4-iq1-lane-unpack: byte-packed form of kDeviceIq1sGridGpu above.
// Byte j of entry `index` is the grid value (in {-1,0,+1}) for element
// j of the group, in element order -- a single 64-bit load replaces
// the eight scalar nibble extractions. Generated from the grid word
// by the same nibble permutation the scalar decoder used
// (nibble 2*(j%4)+j/4, minus one); verified bit-exact by the T1
// element-parity harness.
__device__ inline constexpr std::uint64_t kDeviceIq1sGridBytes[2048] = {
    0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFF01ULL, 0xFFFFFFFFFFFF0000ULL, 0xFFFFFFFFFFFF01FFULL,
    0xFFFFFFFFFFFF0101ULL, 0xFFFFFFFFFF00FF00ULL, 0xFFFFFFFFFF000000ULL, 0xFFFFFFFFFF01FFFFULL,
    0xFFFFFFFFFF01FF01ULL, 0xFFFFFFFFFF0101FFULL, 0xFFFFFFFFFF010101ULL, 0xFFFFFFFF00FF0000ULL,
    0xFFFFFFFF0000FF00ULL, 0xFFFFFFFF000000FFULL, 0xFFFFFFFF00000001ULL, 0xFFFFFFFF00010000ULL,
    0xFFFFFFFF01FFFFFFULL, 0xFFFFFFFF01FFFF01ULL, 0xFFFFFFFF01FF01FFULL, 0xFFFFFFFF01FF0101ULL,
    0xFFFFFFFF01000000ULL, 0xFFFFFFFF0101FFFFULL, 0xFFFFFFFF0101FF01ULL, 0xFFFFFFFF010101FFULL,
    0xFFFFFFFF01010101ULL, 0xFFFFFF00FFFF00FFULL, 0xFFFFFF00FFFF0000ULL, 0xFFFFFF00FF00FF00ULL,
    0xFFFFFF00FF0000FFULL, 0xFFFFFF00FF000001ULL, 0xFFFFFF00FF000100ULL, 0xFFFFFF00FF000101ULL,
    0xFFFFFF00FF010000ULL, 0xFFFFFF0000FFFF00ULL, 0xFFFFFF0000FF0001ULL, 0xFFFFFF0000FF0100ULL,
    0xFFFFFF000000FF01ULL, 0xFFFFFF0000000000ULL, 0xFFFFFF0000000101ULL, 0xFFFFFF000001FF00ULL,
    0xFFFFFF00000100FFULL, 0xFFFFFF0000010001ULL, 0xFFFFFF00000101FFULL, 0xFFFFFF0001FF0000ULL,
    0xFFFFFF000100FF00ULL, 0xFFFFFF00010000FFULL, 0xFFFFFF0001000001ULL, 0xFFFFFF0001010000ULL,
    0xFFFFFF01FFFFFFFFULL, 0xFFFFFF01FFFFFF01ULL, 0xFFFFFF01FFFF01FFULL, 0xFFFFFF01FFFF0101ULL,
    0xFFFFFF01FF000000ULL, 0xFFFFFF01FF01FFFFULL, 0xFFFFFF01FF01FF01ULL, 0xFFFFFF01FF0101FFULL,
    0xFFFFFF01FF010101ULL, 0xFFFFFF0100FF0000ULL, 0xFFFFFF010000FF00ULL, 0xFFFFFF0100000100ULL,
    0xFFFFFF01000100FFULL, 0xFFFFFF0100010100ULL, 0xFFFFFF0101FFFFFFULL, 0xFFFFFF0101FFFF01ULL,
    0xFFFFFF0101FF01FFULL, 0xFFFFFF0101FF0101ULL, 0xFFFFFF010100FF00ULL, 0xFFFFFF0101000000ULL,
    0xFFFFFF0101000100ULL, 0xFFFFFF010101FFFFULL, 0xFFFFFF010101FF01ULL, 0xFFFFFF01010101FFULL,
    0xFFFFFF0101010101ULL, 0xFFFF00FFFF00FF00ULL, 0xFFFF00FFFF0000FFULL, 0xFFFF00FFFF000001ULL,
    0xFFFF00FFFF010000ULL, 0xFFFF00FF00FFFF00ULL, 0xFFFF00FF00FF0100ULL, 0xFFFF00FF00000000ULL,
    0xFFFF00FF00000101ULL, 0xFFFF00FF000100FFULL, 0xFFFF00FF00010000ULL, 0xFFFF00FF0100FF00ULL,
    0xFFFF00FF01000100ULL, 0xFFFF00FF01010000ULL, 0xFFFF0000FFFFFF00ULL, 0xFFFF0000FFFF00FFULL,
    0xFFFF0000FFFF0000ULL, 0xFFFF0000FFFF0001ULL, 0xFFFF0000FF000000ULL, 0xFFFF0000FF0001FFULL,
    0xFFFF0000FF000101ULL, 0xFFFF0000FF010100ULL, 0xFFFF000000FFFFFFULL, 0xFFFF000000FF0000ULL,
    0xFFFF000000FF0101ULL, 0xFFFF00000000FFFFULL, 0xFFFF00000000FF00ULL, 0xFFFF0000000000FFULL,
    0xFFFF000000000000ULL, 0xFFFF000000000001ULL, 0xFFFF000000000100ULL, 0xFFFF00000001FFFFULL,
    0xFFFF00000001FF01ULL, 0xFFFF000000010000ULL, 0xFFFF0000000101FFULL, 0xFFFF000000010101ULL,
    0xFFFF000001FFFF00ULL, 0xFFFF00000100FF00ULL, 0xFFFF000001000000ULL, 0xFFFF0000010001FFULL,
    0xFFFF000001000101ULL, 0xFFFF00000101FF00ULL, 0xFFFF0000010100FFULL, 0xFFFF000001010000ULL,
    0xFFFF000001010001ULL, 0xFFFF000001010100ULL, 0xFFFF0001FF0000FFULL, 0xFFFF0001FF000100ULL,
    0xFFFF000100FFFF00ULL, 0xFFFF000100FF00FFULL, 0xFFFF00010000FFFFULL, 0xFFFF00010000FF01ULL,
    0xFFFF000100000000ULL, 0xFFFF0001000001FFULL, 0xFFFF00010001FFFFULL, 0xFFFF00010001FF00ULL,
    0xFFFF000100010001ULL, 0xFFFF000100010100ULL, 0xFFFF000101FF0000ULL, 0xFFFF00010100FF00ULL,
    0xFFFF0001010000FFULL, 0xFFFF000101000100ULL, 0xFFFF01FFFFFFFFFFULL, 0xFFFF01FFFFFFFF01ULL,
    0xFFFF01FFFFFF01FFULL, 0xFFFF01FFFFFF0101ULL, 0xFFFF01FFFF000000ULL, 0xFFFF01FFFF01FFFFULL,
    0xFFFF01FFFF01FF01ULL, 0xFFFF01FFFF0101FFULL, 0xFFFF01FFFF010101ULL, 0xFFFF01FF00FF0000ULL,
    0xFFFF01FF0000FF00ULL, 0xFFFF01FF00000001ULL, 0xFFFF01FF00010000ULL, 0xFFFF01FF01FFFFFFULL,
    0xFFFF01FF01FFFF01ULL, 0xFFFF01FF01FF01FFULL, 0xFFFF01FF01FF0101ULL, 0xFFFF01FF01000000ULL,
    0xFFFF01FF0101FFFFULL, 0xFFFF01FF0101FF01ULL, 0xFFFF01FF010101FFULL, 0xFFFF01FF01010101ULL,
    0xFFFF0100FFFF0000ULL, 0xFFFF0100FF00FF00ULL, 0xFFFF0100FF0000FFULL, 0xFFFF0100FF000100ULL,
    0xFFFF0100FF0100FFULL, 0xFFFF0100FF010000ULL, 0xFFFF010000FFFF00ULL, 0xFFFF01000000FFFFULL,
    0xFFFF01000000FF00ULL, 0xFFFF010000000000ULL, 0xFFFF01000001FF00ULL, 0xFFFF0100000100FFULL,
    0xFFFF010000010100ULL, 0xFFFF01000100FF00ULL, 0xFFFF0100010000FFULL, 0xFFFF010001000001ULL,
    0xFFFF010001000100ULL, 0xFFFF010001010000ULL, 0xFFFF0101FFFFFFFFULL, 0xFFFF0101FFFFFF01ULL,
    0xFFFF0101FFFF01FFULL, 0xFFFF0101FFFF0101ULL, 0xFFFF0101FF000000ULL, 0xFFFF0101FF01FFFFULL,
    0xFFFF0101FF01FF01ULL, 0xFFFF0101FF0101FFULL, 0xFFFF0101FF010101ULL, 0xFFFF010100FF0000ULL,
    0xFFFF01010000FF00ULL, 0xFFFF010100000100ULL, 0xFFFF01010001FF00ULL, 0xFFFF010100010000ULL,
    0xFFFF010101FFFFFFULL, 0xFFFF010101FFFF01ULL, 0xFFFF010101FF0000ULL, 0xFFFF010101FF01FFULL,
    0xFFFF010101FF0101ULL, 0xFFFF010101000000ULL, 0xFFFF01010101FFFFULL, 0xFFFF01010101FF01ULL,
    0xFFFF0101010101FFULL, 0xFFFF010101010101ULL, 0xFF00FFFFFF00FFFFULL, 0xFF00FFFFFF00FF00ULL,
    0xFF00FFFFFF0000FFULL, 0xFF00FFFFFF000100ULL, 0xFF00FFFFFF0100FFULL, 0xFF00FFFFFF010000ULL,
    0xFF00FFFF00FFFF00ULL, 0xFF00FFFF00FF00FFULL, 0xFF00FFFF0000FFFFULL, 0xFF00FFFF00000000ULL,
    0xFF00FFFF000001FFULL, 0xFF00FFFF0001FF00ULL, 0xFF00FFFF000100FFULL, 0xFF00FFFF00010000ULL,
    0xFF00FFFF00010100ULL, 0xFF00FFFF0100FF00ULL, 0xFF00FFFF010000FFULL, 0xFF00FFFF01000001ULL,
    0xFF00FFFF0101FF00ULL, 0xFF00FFFF01010000ULL, 0xFF00FF00FFFFFF00ULL, 0xFF00FF00FFFF00FFULL,
    0xFF00FF00FFFF0001ULL, 0xFF00FF00FFFF0100ULL, 0xFF00FF00FF00FFFFULL, 0xFF00FF00FF00FF01ULL,
    0xFF00FF00FF000000ULL, 0xFF00FF00FF0001FFULL, 0xFF00FF00FF01FF00ULL, 0xFF00FF00FF0100FFULL,
    0xFF00FF00FF010100ULL, 0xFF00FF0000FF0000ULL, 0xFF00FF0000FF0101ULL, 0xFF00FF000000FFFFULL,
    0xFF00FF000000FF00ULL, 0xFF00FF000000FF01ULL, 0xFF00FF00000000FFULL, 0xFF00FF0000000000ULL,
    0xFF00FF0000000001ULL, 0xFF00FF0000000100ULL, 0xFF00FF000001FFFFULL, 0xFF00FF0000010000ULL,
    0xFF00FF0001FF00FFULL, 0xFF00FF000100FF01ULL, 0xFF00FF0001000000ULL, 0xFF00FF000101FF00ULL,
    0xFF00FF00010100FFULL, 0xFF00FF01FF00FF00ULL, 0xFF00FF01FF0000FFULL, 0xFF00FF01FF000001ULL,
    0xFF00FF01FF010000ULL, 0xFF00FF0100FFFFFFULL, 0xFF00FF0100FF0001ULL, 0xFF00FF0100FF0100ULL,
    0xFF00FF010000FF01ULL, 0xFF00FF0100000000ULL, 0xFF00FF01000001FFULL, 0xFF00FF0100000101ULL,
    0xFF00FF01000100FFULL, 0xFF00FF0100010001ULL, 0xFF00FF0101FF0000ULL, 0xFF00FF010100FF00ULL,
    0xFF00FF01010000FFULL, 0xFF00FF0101000001ULL, 0xFF00FF0101010000ULL, 0xFF0000FFFFFFFF00ULL,
    0xFF0000FFFFFF0001ULL, 0xFF0000FFFFFF0100ULL, 0xFF0000FFFF0000FFULL, 0xFF0000FFFF000000ULL,
    0xFF0000FFFF0001FFULL, 0xFF0000FFFF000100ULL, 0xFF0000FFFF01FF00ULL, 0xFF0000FFFF010001ULL,
    0xFF0000FF00FFFF00ULL, 0xFF0000FF00FF0000ULL, 0xFF0000FF00FF0001ULL, 0xFF0000FF00FF01FFULL,
    0xFF0000FF00FF0101ULL, 0xFF0000FF0000FF00ULL, 0xFF0000FF000000FFULL, 0xFF0000FF00000000ULL,
    0xFF0000FF00000001ULL, 0xFF0000FF00000100ULL, 0xFF0000FF0001FF01ULL, 0xFF0000FF00010000ULL,
    0xFF0000FF000101FFULL, 0xFF0000FF01FF00FFULL, 0xFF0000FF01FF0100ULL, 0xFF0000FF0100FFFFULL,
    0xFF0000FF010000FFULL, 0xFF0000FF01000000ULL, 0xFF0000FF010001FFULL, 0xFF0000FF01000100ULL,
    0xFF0000FF01000101ULL, 0xFF0000FF0101FF00ULL, 0xFF0000FF010100FFULL, 0xFF0000FF01010000ULL,
    0xFF0000FF01010100ULL, 0xFF000000FFFFFF01ULL, 0xFF000000FFFF0000ULL, 0xFF000000FFFF0101ULL,
    0xFF000000FF00FF00ULL, 0xFF000000FF0000FFULL, 0xFF000000FF000000ULL, 0xFF000000FF000001ULL,
    0xFF000000FF000100ULL, 0xFF000000FF01FFFFULL, 0xFF000000FF01FF01ULL, 0xFF000000FF010000ULL,
    0xFF000000FF0101FFULL, 0xFF000000FF010101ULL, 0xFF00000000FFFF00ULL, 0xFF00000000FF00FFULL,
    0xFF00000000FF0000ULL, 0xFF00000000FF0001ULL, 0xFF0000000000FF00ULL, 0xFF0000000000FF01ULL,
    0xFF000000000000FFULL, 0xFF00000000000000ULL, 0xFF00000000000001ULL, 0xFF00000000000100ULL,
    0xFF00000000000101ULL, 0xFF0000000001FF00ULL, 0xFF000000000100FFULL, 0xFF00000000010000ULL,
    0xFF00000000010001ULL, 0xFF00000000010100ULL, 0xFF00000001FFFFFFULL, 0xFF00000001FFFF01ULL,
    0xFF00000001FF00FFULL, 0xFF00000001FF0000ULL, 0xFF00000001FF01FFULL, 0xFF00000001FF0101ULL,
    0xFF0000000100FFFFULL, 0xFF0000000100FF00ULL, 0xFF000000010000FFULL, 0xFF00000001000000ULL,
    0xFF00000001000001ULL, 0xFF00000001000100ULL, 0xFF00000001000101ULL, 0xFF0000000101FFFFULL,
    0xFF0000000101FF01ULL, 0xFF00000001010000ULL, 0xFF000001FFFFFF00ULL, 0xFF000001FFFF00FFULL,
    0xFF000001FFFF0000ULL, 0xFF000001FFFF0001ULL, 0xFF000001FF000000ULL, 0xFF000001FF000001ULL,
    0xFF000001FF0001FFULL, 0xFF000001FF000101ULL, 0xFF000001FF01FF00ULL, 0xFF000001FF010001ULL,
    0xFF00000100FFFFFFULL, 0xFF00000100FFFF01ULL, 0xFF00000100FF00FFULL, 0xFF00000100FF0000ULL,
    0xFF00000100FF01FFULL, 0xFF00000100FF0101ULL, 0xFF0000010000FF00ULL, 0xFF00000100000000ULL,
    0xFF00000100000001ULL, 0xFF000001000001FFULL, 0xFF00000100000100ULL, 0xFF0000010001FF00ULL,
    0xFF000001000100FFULL, 0xFF00000100010000ULL, 0xFF000001000101FFULL, 0xFF00000100010100ULL,
    0xFF00000100010101ULL, 0xFF00000101FF0001ULL, 0xFF00000101FF0101ULL, 0xFF0000010100FF01ULL,
    0xFF00000101000000ULL, 0xFF000001010100FFULL, 0xFF00000101010100ULL, 0xFF0001FFFF00FF00ULL,
    0xFF0001FFFF000001ULL, 0xFF0001FFFF010000ULL, 0xFF0001FF00FFFF00ULL, 0xFF0001FF00FF00FFULL,
    0xFF0001FF00FF0001ULL, 0xFF0001FF00FF0100ULL, 0xFF0001FF0000FFFFULL, 0xFF0001FF00000000ULL,
    0xFF0001FF000001FFULL, 0xFF0001FF00000101ULL, 0xFF0001FF0001FFFFULL, 0xFF0001FF0001FF00ULL,
    0xFF0001FF000100FFULL, 0xFF0001FF00010001ULL, 0xFF0001FF00010100ULL, 0xFF0001FF01FF0000ULL,
    0xFF0001FF0100FF00ULL, 0xFF0001FF010000FFULL, 0xFF0001FF01010000ULL, 0xFF000100FF00FFFFULL,
    0xFF000100FF00FF01ULL, 0xFF000100FF000000ULL, 0xFF000100FF000101ULL, 0xFF000100FF01FF00ULL,
    0xFF000100FF010000ULL, 0xFF00010000FFFF01ULL, 0xFF00010000FF00FFULL, 0xFF00010000FF0000ULL,
    0xFF00010000FF01FFULL, 0xFF0001000000FF00ULL, 0xFF000100000000FFULL, 0xFF00010000000000ULL,
    0xFF00010000000001ULL, 0xFF00010000000100ULL, 0xFF00010000000101ULL, 0xFF0001000001FFFFULL,
    0xFF00010000010000ULL, 0xFF00010000010101ULL, 0xFF00010001FF0100ULL, 0xFF0001000100FF00ULL,
    0xFF0001000100FF01ULL, 0xFF00010001000000ULL, 0xFF000100010001FFULL, 0xFF0001000101FF00ULL,
    0xFF00010001010001ULL, 0xFF00010001010100ULL, 0xFF000101FFFF0100ULL, 0xFF000101FF000001ULL,
    0xFF000101FF0100FFULL, 0xFF000101FF010001ULL, 0xFF00010100FF00FFULL, 0xFF00010100FF0001ULL,
    0xFF00010100FF0100ULL, 0xFF0001010000FFFFULL, 0xFF0001010000FF01ULL, 0xFF00010100000000ULL,
    0xFF000101000001FFULL, 0xFF0001010001FF00ULL, 0xFF00010100010001ULL, 0xFF00010100010100ULL,
    0xFF00010101FF0000ULL, 0xFF0001010100FF00ULL, 0xFF00010101000001ULL, 0xFF00010101000101ULL,
    0xFF01FFFFFFFFFFFFULL, 0xFF01FFFFFFFFFF01ULL, 0xFF01FFFFFFFF01FFULL, 0xFF01FFFFFFFF0101ULL,
    0xFF01FFFFFF000000ULL, 0xFF01FFFFFF01FFFFULL, 0xFF01FFFFFF01FF01ULL, 0xFF01FFFFFF010000ULL,
    0xFF01FFFFFF0101FFULL, 0xFF01FFFFFF010101ULL, 0xFF01FFFF00FF0000ULL, 0xFF01FFFF0000FF00ULL,
    0xFF01FFFF00000100ULL, 0xFF01FFFF0001FF00ULL, 0xFF01FFFF00010000ULL, 0xFF01FFFF01FFFFFFULL,
    0xFF01FFFF01FFFF01ULL, 0xFF01FFFF01FF01FFULL, 0xFF01FFFF01FF0101ULL, 0xFF01FFFF01000000ULL,
    0xFF01FFFF0101FFFFULL, 0xFF01FFFF0101FF01ULL, 0xFF01FFFF01010000ULL, 0xFF01FFFF010101FFULL,
    0xFF01FFFF01010101ULL, 0xFF01FF00FFFF0000ULL, 0xFF01FF00FF00FF00ULL, 0xFF01FF00FF0000FFULL,
    0xFF01FF00FF000100ULL, 0xFF01FF00FF010000ULL, 0xFF01FF0000FFFF01ULL, 0xFF01FF0000FF00FFULL,
    0xFF01FF0000FF0100ULL, 0xFF01FF0000000000ULL, 0xFF01FF00000001FFULL, 0xFF01FF0000000101ULL,
    0xFF01FF000001FF00ULL, 0xFF01FF00000100FFULL, 0xFF01FF0000010000ULL, 0xFF01FF0000010001ULL,
    0xFF01FF0001FF0000ULL, 0xFF01FF000100FFFFULL, 0xFF01FF0001000001ULL, 0xFF01FF0001000100ULL,
    0xFF01FF0001010000ULL, 0xFF01FF01FFFFFF00ULL, 0xFF01FF01FFFF01FFULL, 0xFF01FF01FFFF0101ULL,
    0xFF01FF01FF00FF00ULL, 0xFF01FF01FF000000ULL, 0xFF01FF01FF01FFFFULL, 0xFF01FF01FF01FF01ULL,
    0xFF01FF01FF0101FFULL, 0xFF01FF01FF010101ULL, 0xFF01FF0100FF0000ULL, 0xFF01FF010000FF00ULL,
    0xFF01FF0100000001ULL, 0xFF01FF0100000100ULL, 0xFF01FF0100010000ULL, 0xFF01FF0101FFFF00ULL,
    0xFF01FF0101FF01FFULL, 0xFF01FF0101FF0101ULL, 0xFF01FF010100FF00ULL, 0xFF01FF0101000000ULL,
    0xFF01FF010101FFFFULL, 0xFF01FF010101FF01ULL, 0xFF01FF01010101FFULL, 0xFF01FF0101010101ULL,
    0xFF0100FFFFFF0000ULL, 0xFF0100FFFF0000FFULL, 0xFF0100FFFF000001ULL, 0xFF0100FFFF000100ULL,
    0xFF0100FFFF010000ULL, 0xFF0100FF00FF00FFULL, 0xFF0100FF00FF0000ULL, 0xFF0100FF00FF0001ULL,
    0xFF0100FF00FF0100ULL, 0xFF0100FF0000FF01ULL, 0xFF0100FF00000000ULL, 0xFF0100FF000001FFULL,
    0xFF0100FF00000101ULL, 0xFF0100FF00010001ULL, 0xFF0100FF01FF0000ULL, 0xFF0100FF0100FF00ULL,
    0xFF0100FF010000FFULL, 0xFF0100FF01000100ULL, 0xFF0100FF0101FF00ULL, 0xFF0100FF01010000ULL,
    0xFF010000FFFF0100ULL, 0xFF010000FF000000ULL, 0xFF010000FF01FF00ULL, 0xFF010000FF010100ULL,
    0xFF01000000FFFFFFULL, 0xFF01000000FF0000ULL, 0xFF01000000FF01FFULL, 0xFF0100000000FF00ULL,
    0xFF010000000000FFULL, 0xFF01000000000000ULL, 0xFF01000000000100ULL, 0xFF0100000001FF01ULL,
    0xFF01000000010000ULL, 0xFF010000000101FFULL, 0xFF01000001FF0100ULL, 0xFF0100000100FFFFULL,
    0xFF010000010000FFULL, 0xFF01000001000000ULL, 0xFF010000010001FFULL, 0xFF01000001000101ULL,
    0xFF0100000101FF00ULL, 0xFF010000010100FFULL, 0xFF01000001010001ULL, 0xFF01000001010100ULL,
    0xFF010001FFFF0000ULL, 0xFF010001FF00FFFFULL, 0xFF010001FF00FF01ULL, 0xFF010001FF000100ULL,
    0xFF010001FF010000ULL, 0xFF01000100FFFF00ULL, 0xFF01000100FF0100ULL, 0xFF01000100000000ULL,
    0xFF0100010001FFFFULL, 0xFF0100010001FF00ULL, 0xFF01000100010100ULL, 0xFF01000101FF00FFULL,
    0xFF01000101FF0001ULL, 0xFF0100010100FFFFULL, 0xFF01000101000101ULL, 0xFF0101FFFFFFFFFFULL,
    0xFF0101FFFFFFFF01ULL, 0xFF0101FFFFFF01FFULL, 0xFF0101FFFFFF0101ULL, 0xFF0101FFFF000000ULL,
    0xFF0101FFFF01FFFFULL, 0xFF0101FFFF01FF01ULL, 0xFF0101FFFF0101FFULL, 0xFF0101FFFF010101ULL,
    0xFF0101FF00FF0000ULL, 0xFF0101FF0000FF00ULL, 0xFF0101FF000000FFULL, 0xFF0101FF00010000ULL,
    0xFF0101FF01FFFFFFULL, 0xFF0101FF01FFFF01ULL, 0xFF0101FF01FF01FFULL, 0xFF0101FF01FF0101ULL,
    0xFF0101FF0101FFFFULL, 0xFF0101FF0101FF01ULL, 0xFF0101FF010101FFULL, 0xFF0101FF01010101ULL,
    0xFF010100FFFF0100ULL, 0xFF010100FF00FF00ULL, 0xFF010100FF0000FFULL, 0xFF010100FF000100ULL,
    0xFF010100FF010000ULL, 0xFF01010000FF0001ULL, 0xFF01010000FF0100ULL, 0xFF0101000000FF01ULL,
    0xFF01010000000000ULL, 0xFF0101000001FF00ULL, 0xFF010100000100FFULL, 0xFF01010000010001ULL,
    0xFF01010000010100ULL, 0xFF01010001FF0000ULL, 0xFF0101000100FFFFULL, 0xFF01010001000001ULL,
    0xFF01010001000100ULL, 0xFF010100010100FFULL, 0xFF01010001010000ULL, 0xFF010101FFFFFFFFULL,
    0xFF010101FFFFFF01ULL, 0xFF010101FFFF01FFULL, 0xFF010101FFFF0101ULL, 0xFF010101FF01FFFFULL,
    0xFF010101FF01FF01ULL, 0xFF010101FF0101FFULL, 0xFF010101FF010101ULL, 0xFF01010100FF0000ULL,
    0xFF0101010000FF00ULL, 0xFF01010100000001ULL, 0xFF01010100000100ULL, 0xFF01010100010000ULL,
    0xFF01010101FFFFFFULL, 0xFF01010101FFFF01ULL, 0xFF01010101FF01FFULL, 0xFF01010101FF0101ULL,
    0xFF01010101000000ULL, 0xFF0101010101FFFFULL, 0xFF0101010101FF01ULL, 0xFF010101010101FFULL,
    0xFF01010101010101ULL, 0x00FFFFFFFFFF0000ULL, 0x00FFFFFFFF00FF00ULL, 0x00FFFFFFFF000001ULL,
    0x00FFFFFFFF010000ULL, 0x00FFFFFF00FF0100ULL, 0x00FFFFFF0000FF01ULL, 0x00FFFFFF00000000ULL,
    0x00FFFFFF000001FFULL, 0x00FFFFFF00000101ULL, 0x00FFFFFF0001FF00ULL, 0x00FFFFFF000100FFULL,
    0x00FFFFFF00010001ULL, 0x00FFFFFF010000FFULL, 0x00FFFFFF01000100ULL, 0x00FFFFFF0101FF00ULL,
    0x00FFFFFF01010001ULL, 0x00FFFF00FFFFFFFFULL, 0x00FFFF00FFFFFF00ULL, 0x00FFFF00FFFF00FFULL,
    0x00FFFF00FFFF0001ULL, 0x00FFFF00FFFF0100ULL, 0x00FFFF00FF00FF01ULL, 0x00FFFF00FF000000ULL,
    0x00FFFF00FF000001ULL, 0x00FFFF00FF0001FFULL, 0x00FFFF00FF000101ULL, 0x00FFFF00FF01FF00ULL,
    0x00FFFF00FF010001ULL, 0x00FFFF00FF010100ULL, 0x00FFFF0000FF0000ULL, 0x00FFFF0000FF01FFULL,
    0x00FFFF0000FF0101ULL, 0x00FFFF000000FF00ULL, 0x00FFFF00000000FFULL, 0x00FFFF0000000000ULL,
    0x00FFFF0000000001ULL, 0x00FFFF0000000100ULL, 0x00FFFF0000000101ULL, 0x00FFFF0000010000ULL,
    0x00FFFF00000101FFULL, 0x00FFFF0000010101ULL, 0x00FFFF0001FFFF00ULL, 0x00FFFF0001FF00FFULL,
    0x00FFFF0001FF0001ULL, 0x00FFFF000100FFFFULL, 0x00FFFF000100FF01ULL, 0x00FFFF0001000000ULL,
    0x00FFFF000101FFFFULL, 0x00FFFF000101FF00ULL, 0x00FFFF000101FF01ULL, 0x00FFFF01FFFF0000ULL,
    0x00FFFF01FF00FF00ULL, 0x00FFFF01FF0000FFULL, 0x00FFFF01FF000001ULL, 0x00FFFF01FF010000ULL,
    0x00FFFF0100FFFF00ULL, 0x00FFFF010000FF01ULL, 0x00FFFF0100000000ULL, 0x00FFFF0100000101ULL,
    0x00FFFF01000100FFULL, 0x00FFFF0100010100ULL, 0x00FFFF0101FF0100ULL, 0x00FFFF01010000FFULL,
    0x00FFFF0101010000ULL, 0x00FF00FFFFFFFF00ULL, 0x00FF00FFFF000000ULL, 0x00FF00FFFF000100ULL,
    0x00FF00FFFF010100ULL, 0x00FF00FF00FF0000ULL, 0x00FF00FF00FF01FFULL, 0x00FF00FF00FF0101ULL,
    0x00FF00FF0000FF00ULL, 0x00FF00FF000000FFULL, 0x00FF00FF00000000ULL, 0x00FF00FF00000001ULL,
    0x00FF00FF0001FF00ULL, 0x00FF00FF0001FF01ULL, 0x00FF00FF00010000ULL, 0x00FF00FF000101FFULL,
    0x00FF00FF00010101ULL, 0x00FF00FF01FFFF00ULL, 0x00FF00FF01FF0001ULL, 0x00FF00FF01FF0100ULL,
    0x00FF00FF0100FFFFULL, 0x00FF00FF0100FF01ULL, 0x00FF00FF01000000ULL, 0x00FF00FF0101FFFFULL,
    0x00FF00FF0101FF00ULL, 0x00FF00FF01010100ULL, 0x00FF0000FFFFFF00ULL, 0x00FF0000FFFFFF01ULL,
    0x00FF0000FFFF0000ULL, 0x00FF0000FFFF0101ULL, 0x00FF0000FF00FF00ULL, 0x00FF0000FF0000FFULL,
    0x00FF0000FF000000ULL, 0x00FF0000FF000001ULL, 0x00FF0000FF000100ULL, 0x00FF0000FF01FFFFULL,
    0x00FF0000FF010000ULL, 0x00FF0000FF010101ULL, 0x00FF000000FFFF00ULL, 0x00FF000000FF00FFULL,
    0x00FF000000FF0000ULL, 0x00FF000000FF0001ULL, 0x00FF000000FF0100ULL, 0x00FF00000000FFFFULL,
    0x00FF00000000FF00ULL, 0x00FF0000000000FFULL, 0x00FF000000000000ULL, 0x00FF000000000001ULL,
    0x00FF0000000001FFULL, 0x00FF000000000100ULL, 0x00FF00000001FF00ULL, 0x00FF0000000100FFULL,
    0x00FF000000010000ULL, 0x00FF000000010001ULL, 0x00FF000000010100ULL, 0x00FF000001FFFF01ULL,
    0x00FF000001FF00FFULL, 0x00FF000001FF0000ULL, 0x00FF000001FF01FFULL, 0x00FF00000100FF00ULL,
    0x00FF0000010000FFULL, 0x00FF000001000000ULL, 0x00FF000001000001ULL, 0x00FF000001000100ULL,
    0x00FF000001000101ULL, 0x00FF000001010000ULL, 0x00FF0000010101FFULL, 0x00FF000001010101ULL,
    0x00FF0001FFFFFF00ULL, 0x00FF0001FFFF0000ULL, 0x00FF0001FFFF0100ULL, 0x00FF0001FF0000FFULL,
    0x00FF0001FF000000ULL, 0x00FF0001FF0001FFULL, 0x00FF0001FF000101ULL, 0x00FF0001FF01FF00ULL,
    0x00FF0001FF0100FFULL, 0x00FF0001FF010100ULL, 0x00FF000100FFFFFFULL, 0x00FF000100FFFF01ULL,
    0x00FF000100FF0000ULL, 0x00FF000100FF01FFULL, 0x00FF00010000FFFFULL, 0x00FF00010000FF00ULL,
    0x00FF00010000FF01ULL, 0x00FF000100000000ULL, 0x00FF000100000001ULL, 0x00FF000100000100ULL,
    0x00FF00010001FF01ULL, 0x00FF000100010000ULL, 0x00FF0001000101FFULL, 0x00FF000101FFFF00ULL,
    0x00FF000101FF0000ULL, 0x00FF000101FF0101ULL, 0x00FF0001010000FFULL, 0x00FF000101000000ULL,
    0x00FF00010101FF00ULL, 0x00FF0001010100FFULL, 0x00FF000101010001ULL, 0x00FF01FFFFFF0000ULL,
    0x00FF01FFFF00FF00ULL, 0x00FF01FFFF000000ULL, 0x00FF01FFFF000101ULL, 0x00FF01FFFF010000ULL,
    0x00FF01FF00FFFF01ULL, 0x00FF01FF00FF0100ULL, 0x00FF01FF0000FFFFULL, 0x00FF01FF00000000ULL,
    0x00FF01FF000001FFULL, 0x00FF01FF0001FF00ULL, 0x00FF01FF000100FFULL, 0x00FF01FF00010001ULL,
    0x00FF01FF00010100ULL, 0x00FF01FF01FF0000ULL, 0x00FF01FF0100FF00ULL, 0x00FF01FF010000FFULL,
    0x00FF01FF01000001ULL, 0x00FF01FF01000100ULL, 0x00FF01FF01010000ULL, 0x00FF0100FFFFFF00ULL,
    0x00FF0100FFFF0000ULL, 0x00FF0100FFFF0001ULL, 0x00FF0100FFFF0101ULL, 0x00FF0100FF00FFFFULL,
    0x00FF0100FF0000FFULL, 0x00FF0100FF000000ULL, 0x00FF0100FF0001FFULL, 0x00FF0100FF01FF00ULL,
    0x00FF0100FF0100FFULL, 0x00FF0100FF010001ULL, 0x00FF010000FFFFFFULL, 0x00FF010000FF0000ULL,
    0x00FF010000FF0101ULL, 0x00FF01000000FF00ULL, 0x00FF01000000FF01ULL, 0x00FF0100000000FFULL,
    0x00FF010000000000ULL, 0x00FF010000000001ULL, 0x00FF010000000100ULL, 0x00FF01000001FFFFULL,
    0x00FF01000001FF01ULL, 0x00FF010000010000ULL, 0x00FF010000010001ULL, 0x00FF010000010101ULL,
    0x00FF010001FF0001ULL, 0x00FF010001FF0100ULL, 0x00FF01000100FF01ULL, 0x00FF010001000000ULL,
    0x00FF010001000001ULL, 0x00FF0100010001FFULL, 0x00FF01000101FF00ULL, 0x00FF0100010100FFULL,
    0x00FF010001010001ULL, 0x00FF010001010100ULL, 0x00FF0101FF000001ULL, 0x00FF010100FF00FFULL,
    0x00FF010100FF0001ULL, 0x00FF010100FF0100ULL, 0x00FF010100000000ULL, 0x00FF0101000001FFULL,
    0x00FF010100000101ULL, 0x00FF0101000100FFULL, 0x00FF010100010100ULL, 0x00FF0101010000FFULL,
    0x00FF010101010000ULL, 0x0000FFFFFFFFFF00ULL, 0x0000FFFFFFFF00FFULL, 0x0000FFFFFFFF0000ULL,
    0x0000FFFFFFFF0001ULL, 0x0000FFFFFFFF0100ULL, 0x0000FFFFFF00FF01ULL, 0x0000FFFFFF000000ULL,
    0x0000FFFFFF000101ULL, 0x0000FFFFFF01FF00ULL, 0x0000FFFFFF0100FFULL, 0x0000FFFFFF010100ULL,
    0x0000FFFF00FFFFFFULL, 0x0000FFFF00FF0000ULL, 0x0000FFFF00FF01FFULL, 0x0000FFFF0000FF00ULL,
    0x0000FFFF000000FFULL, 0x0000FFFF00000000ULL, 0x0000FFFF00000001ULL, 0x0000FFFF00000100ULL,
    0x0000FFFF00010000ULL, 0x0000FFFF000101FFULL, 0x0000FFFF01FF0001ULL, 0x0000FFFF01FF0100ULL,
    0x0000FFFF01000000ULL, 0x0000FFFF010001FFULL, 0x0000FFFF0101FFFFULL, 0x0000FFFF0101FF00ULL,
    0x0000FFFF01010001ULL, 0x0000FFFF01010100ULL, 0x0000FF00FFFF0000ULL, 0x0000FF00FFFF01FFULL,
    0x0000FF00FFFF0100ULL, 0x0000FF00FFFF0101ULL, 0x0000FF00FF00FF00ULL, 0x0000FF00FF0000FFULL,
    0x0000FF00FF000000ULL, 0x0000FF00FF000001ULL, 0x0000FF00FF0001FFULL, 0x0000FF00FF000100ULL,
    0x0000FF00FF01FFFFULL, 0x0000FF00FF010000ULL, 0x0000FF00FF010001ULL, 0x0000FF00FF0101FFULL,
    0x0000FF00FF010101ULL, 0x0000FF0000FFFF00ULL, 0x0000FF0000FF00FFULL, 0x0000FF0000FF0000ULL,
    0x0000FF0000FF0001ULL, 0x0000FF0000FF0100ULL, 0x0000FF000000FFFFULL, 0x0000FF000000FF00ULL,
    0x0000FF000000FF01ULL, 0x0000FF00000000FFULL, 0x0000FF0000000000ULL, 0x0000FF0000000001ULL,
    0x0000FF00000001FFULL, 0x0000FF0000000100ULL, 0x0000FF0000000101ULL, 0x0000FF000001FF00ULL,
    0x0000FF00000100FFULL, 0x0000FF0000010000ULL, 0x0000FF0000010001ULL, 0x0000FF0000010100ULL,
    0x0000FF0001FFFF01ULL, 0x0000FF0001FF0000ULL, 0x0000FF000100FF00ULL, 0x0000FF00010000FFULL,
    0x0000FF0001000000ULL, 0x0000FF0001000001ULL, 0x0000FF0001000100ULL, 0x0000FF000101FFFFULL,
    0x0000FF0001010000ULL, 0x0000FF0001010101ULL, 0x0000FF01FFFFFF00ULL, 0x0000FF01FFFF0001ULL,
    0x0000FF01FF00FF01ULL, 0x0000FF01FF000000ULL, 0x0000FF01FF000101ULL, 0x0000FF01FF01FF00ULL,
    0x0000FF01FF0100FFULL, 0x0000FF0100FFFF01ULL, 0x0000FF0100FF0000ULL, 0x0000FF0100FF0101ULL,
    0x0000FF010000FF00ULL, 0x0000FF01000000FFULL, 0x0000FF0100000000ULL, 0x0000FF0100000001ULL,
    0x0000FF0100000100ULL, 0x0000FF010001FF01ULL, 0x0000FF0100010000ULL, 0x0000FF0101FF0000ULL,
    0x0000FF010100FFFFULL, 0x0000FF010100FF01ULL, 0x0000FF0101000000ULL, 0x0000FF0101000100ULL,
    0x0000FF0101000101ULL, 0x0000FF01010100FFULL, 0x000000FFFFFF00FFULL, 0x000000FFFFFF0000ULL,
    0x000000FFFF00FF00ULL, 0x000000FFFF0000FFULL, 0x000000FFFF000000ULL, 0x000000FFFF000001ULL,
    0x000000FFFF0001FFULL, 0x000000FFFF000100ULL, 0x000000FFFF01FF00ULL, 0x000000FFFF010000ULL,
    0x000000FFFF0101FFULL, 0x000000FFFF010101ULL, 0x000000FF00FFFF00ULL, 0x000000FF00FF00FFULL,
    0x000000FF00FF0000ULL, 0x000000FF00FF0001ULL, 0x000000FF00FF0100ULL, 0x000000FF00FF0101ULL,
    0x000000FF0000FFFFULL, 0x000000FF0000FF00ULL, 0x000000FF000000FFULL, 0x000000FF00000000ULL,
    0x000000FF00000001ULL, 0x000000FF000001FFULL, 0x000000FF00000100ULL, 0x000000FF00000101ULL,
    0x000000FF0001FF00ULL, 0x000000FF0001FF01ULL, 0x000000FF000100FFULL, 0x000000FF00010000ULL,
    0x000000FF00010001ULL, 0x000000FF00010100ULL, 0x000000FF01FFFFFFULL, 0x000000FF01FF01FFULL,
    0x000000FF01FF0101ULL, 0x000000FF0100FF00ULL, 0x000000FF010000FFULL, 0x000000FF01000000ULL,
    0x000000FF01000001ULL, 0x000000FF01000100ULL, 0x000000FF0101FF00ULL, 0x000000FF010100FFULL,
    0x000000FF01010000ULL, 0x000000FF01010101ULL, 0x00000000FFFFFF00ULL, 0x00000000FFFFFF01ULL,
    0x00000000FFFF00FFULL, 0x00000000FFFF0000ULL, 0x00000000FFFF0001ULL, 0x00000000FFFF0100ULL,
    0x00000000FF00FFFFULL, 0x00000000FF00FF00ULL, 0x00000000FF00FF01ULL, 0x00000000FF0000FFULL,
    0x00000000FF000000ULL, 0x00000000FF000001ULL, 0x00000000FF000100ULL, 0x00000000FF000101ULL,
    0x00000000FF01FF00ULL, 0x00000000FF0100FFULL, 0x00000000FF010000ULL, 0x00000000FF010001ULL,
    0x00000000FF010100ULL, 0x0000000000FFFFFFULL, 0x0000000000FFFF00ULL, 0x0000000000FFFF01ULL,
    0x0000000000FF00FFULL, 0x0000000000FF0000ULL, 0x0000000000FF0001ULL, 0x0000000000FF01FFULL,
    0x0000000000FF0100ULL, 0x000000000000FFFFULL, 0x000000000000FF00ULL, 0x000000000000FF01ULL,
    0x00000000000000FFULL, 0x0000000000000000ULL, 0x0000000000000001ULL, 0x00000000000001FFULL,
    0x0000000000000100ULL, 0x0000000000000101ULL, 0x000000000001FFFFULL, 0x000000000001FF00ULL,
    0x00000000000100FFULL, 0x0000000000010000ULL, 0x0000000000010001ULL, 0x00000000000101FFULL,
    0x0000000000010100ULL, 0x0000000000010101ULL, 0x0000000001FFFF00ULL, 0x0000000001FF00FFULL,
    0x0000000001FF0000ULL, 0x0000000001FF0100ULL, 0x0000000001FF0101ULL, 0x000000000100FFFFULL,
    0x000000000100FF00ULL, 0x00000000010000FFULL, 0x0000000001000000ULL, 0x0000000001000001ULL,
    0x00000000010001FFULL, 0x0000000001000100ULL, 0x000000000101FF00ULL, 0x00000000010100FFULL,
    0x0000000001010000ULL, 0x0000000001010001ULL, 0x0000000001010100ULL, 0x00000001FFFFFFFFULL,
    0x00000001FFFFFF00ULL, 0x00000001FFFFFF01ULL, 0x00000001FFFF00FFULL, 0x00000001FFFF0001ULL,
    0x00000001FFFF01FFULL, 0x00000001FFFF0100ULL, 0x00000001FF00FF00ULL, 0x00000001FF0000FFULL,
    0x00000001FF000000ULL, 0x00000001FF0001FFULL, 0x00000001FF000100ULL, 0x00000001FF01FFFFULL,
    0x00000001FF01FF00ULL, 0x00000001FF01FF01ULL, 0x00000001FF0100FFULL, 0x00000001FF010000ULL,
    0x00000001FF010001ULL, 0x00000001FF0101FFULL, 0x00000001FF010100ULL, 0x0000000100FFFF00ULL,
    0x0000000100FF0000ULL, 0x0000000100FF0001ULL, 0x0000000100FF01FFULL, 0x0000000100FF0100ULL,
    0x0000000100FF0101ULL, 0x000000010000FFFFULL, 0x000000010000FF00ULL, 0x000000010000FF01ULL,
    0x00000001000000FFULL, 0x0000000100000000ULL, 0x0000000100000001ULL, 0x00000001000001FFULL,
    0x0000000100000100ULL, 0x0000000100000101ULL, 0x000000010001FF00ULL, 0x00000001000100FFULL,
    0x0000000100010000ULL, 0x0000000100010100ULL, 0x0000000101FFFF01ULL, 0x0000000101FF0000ULL,
    0x0000000101FF0001ULL, 0x0000000101FF01FFULL, 0x0000000101FF0100ULL, 0x0000000101FF0101ULL,
    0x000000010100FF00ULL, 0x0000000101000000ULL, 0x0000000101000101ULL, 0x000000010101FF01ULL,
    0x0000000101010000ULL, 0x0000000101010001ULL, 0x00000001010101FFULL, 0x0000000101010100ULL,
    0x000001FFFFFF00FFULL, 0x000001FFFFFF0000ULL, 0x000001FFFFFF0001ULL, 0x000001FFFFFF0100ULL,
    0x000001FFFF00FFFFULL, 0x000001FFFF000000ULL, 0x000001FFFF0001FFULL, 0x000001FFFF01FF00ULL,
    0x000001FFFF010101ULL, 0x000001FF00FF0000ULL, 0x000001FF00FF01FFULL, 0x000001FF00FF0101ULL,
    0x000001FF0000FF00ULL, 0x000001FF000000FFULL, 0x000001FF00000000ULL, 0x000001FF00000001ULL,
    0x000001FF000001FFULL, 0x000001FF00000100ULL, 0x000001FF0001FFFFULL, 0x000001FF0001FF01ULL,
    0x000001FF000100FFULL, 0x000001FF00010000ULL, 0x000001FF01FFFF01ULL, 0x000001FF01FF0100ULL,
    0x000001FF0100FFFFULL, 0x000001FF0100FF01ULL, 0x000001FF01000000ULL, 0x000001FF010001FFULL,
    0x000001FF0101FF00ULL, 0x000001FF01010100ULL, 0x00000100FFFFFF00ULL, 0x00000100FFFFFF01ULL,
    0x00000100FFFF0000ULL, 0x00000100FFFF0101ULL, 0x00000100FF00FF00ULL, 0x00000100FF0000FFULL,
    0x00000100FF000000ULL, 0x00000100FF000001ULL, 0x00000100FF000100ULL, 0x00000100FF010000ULL,
    0x0000010000FFFF00ULL, 0x0000010000FF00FFULL, 0x0000010000FF0000ULL, 0x0000010000FF0001ULL,
    0x0000010000FF0100ULL, 0x000001000000FFFFULL, 0x000001000000FF00ULL, 0x000001000000FF01ULL,
    0x00000100000000FFULL, 0x0000010000000000ULL, 0x0000010000000001ULL, 0x00000100000001FFULL,
    0x0000010000000100ULL, 0x0000010000000101ULL, 0x000001000001FF00ULL, 0x00000100000100FFULL,
    0x0000010000010000ULL, 0x0000010000010001ULL, 0x0000010000010100ULL, 0x0000010001FFFF00ULL,
    0x0000010001FF0000ULL, 0x0000010001FF0100ULL, 0x000001000100FF00ULL, 0x00000100010000FFULL,
    0x0000010001000000ULL, 0x0000010001000001ULL, 0x00000100010001FFULL, 0x0000010001000100ULL,
    0x0000010001010000ULL, 0x00000101FFFF00FFULL, 0x00000101FFFF01FFULL, 0x00000101FF000000ULL,
    0x00000101FF000101ULL, 0x00000101FF01FFFFULL, 0x00000101FF010000ULL, 0x00000101FF010001ULL,
    0x00000101FF010100ULL, 0x0000010100FF0000ULL, 0x0000010100FF01FFULL, 0x0000010100FF0100ULL,
    0x000001010000FF00ULL, 0x0000010100000000ULL, 0x0000010100000001ULL, 0x00000101000001FFULL,
    0x0000010100000100ULL, 0x000001010001FF01ULL, 0x0000010100010000ULL, 0x00000101000101FFULL,
    0x0000010100010101ULL, 0x0000010101FFFF00ULL, 0x0000010101FF0101ULL, 0x000001010100FF01ULL,
    0x0000010101000000ULL, 0x0000010101000001ULL, 0x00000101010001FFULL, 0x0000010101000101ULL,
    0x000001010101FF00ULL, 0x0001FFFFFFFF0000ULL, 0x0001FFFFFF0000FFULL, 0x0001FFFFFF000001ULL,
    0x0001FFFFFF000100ULL, 0x0001FFFFFF010000ULL, 0x0001FFFF00FF00FFULL, 0x0001FFFF0000FFFFULL,
    0x0001FFFF00000000ULL, 0x0001FFFF00000001ULL, 0x0001FFFF000001FFULL, 0x0001FFFF00000101ULL,
    0x0001FFFF0001FF00ULL, 0x0001FFFF000100FFULL, 0x0001FFFF00010001ULL, 0x0001FFFF00010100ULL,
    0x0001FFFF01FFFF00ULL, 0x0001FFFF01000001ULL, 0x0001FFFF01010000ULL, 0x0001FF00FFFFFF00ULL,
    0x0001FF00FFFF00FFULL, 0x0001FF00FFFF0001ULL, 0x0001FF00FFFF0100ULL, 0x0001FF00FF00FF01ULL,
    0x0001FF00FF000000ULL, 0x0001FF00FF01FF00ULL, 0x0001FF00FF01FF01ULL, 0x0001FF00FF010001ULL,
    0x0001FF00FF010100ULL, 0x0001FF0000FF0000ULL, 0x0001FF0000FF0100ULL, 0x0001FF000000FF00ULL,
    0x0001FF0000000000ULL, 0x0001FF0000000001ULL, 0x0001FF0000000100ULL, 0x0001FF0000010000ULL,
    0x0001FF0000010001ULL, 0x0001FF0000010101ULL, 0x0001FF0001FF00FFULL, 0x0001FF0001FF0101ULL,
    0x0001FF000100FF01ULL, 0x0001FF0001000000ULL, 0x0001FF000101FF00ULL, 0x0001FF0001010001ULL,
    0x0001FF0001010100ULL, 0x0001FF01FF00FF00ULL, 0x0001FF01FF000001ULL, 0x0001FF01FF000100ULL,
    0x0001FF0100FFFFFFULL, 0x0001FF0100FFFF00ULL, 0x0001FF0100FF0001ULL, 0x0001FF0100000000ULL,
    0x0001FF0100000001ULL, 0x0001FF01000001FFULL, 0x0001FF010001FFFFULL, 0x0001FF0101FF0000ULL,
    0x0001FF010100FF00ULL, 0x0001FF0101000001ULL, 0x0001FF0101010000ULL, 0x000100FFFF00FF00ULL,
    0x000100FFFF00FF01ULL, 0x000100FFFF000000ULL, 0x000100FFFF000001ULL, 0x000100FFFF000101ULL,
    0x000100FFFF01FF00ULL, 0x000100FFFF010001ULL, 0x000100FFFF010100ULL, 0x000100FF00FFFFFFULL,
    0x000100FF00FFFF01ULL, 0x000100FF00FF0000ULL, 0x000100FF00FF01FFULL, 0x000100FF00FF0101ULL,
    0x000100FF0000FF00ULL, 0x000100FF000000FFULL, 0x000100FF00000000ULL, 0x000100FF00000001ULL,
    0x000100FF00000100ULL, 0x000100FF00000101ULL, 0x000100FF0001FFFFULL, 0x000100FF0001FF01ULL,
    0x000100FF00010000ULL, 0x000100FF01FF00FFULL, 0x000100FF01FF0000ULL, 0x000100FF01FF0100ULL,
    0x000100FF0100FFFFULL, 0x000100FF0100FF01ULL, 0x000100FF010000FFULL, 0x000100FF01000000ULL,
    0x000100FF01000001ULL, 0x000100FF010001FFULL, 0x000100FF01000101ULL, 0x000100FF0101FF00ULL,
    0x000100FF010100FFULL, 0x000100FF01010100ULL, 0x00010000FFFF0000ULL, 0x00010000FFFF01FFULL,
    0x00010000FFFF0101ULL, 0x00010000FF00FF00ULL, 0x00010000FF000000ULL, 0x00010000FF000001ULL,
    0x00010000FF000100ULL, 0x0001000000FF00FFULL, 0x0001000000FF0000ULL, 0x0001000000FF0001ULL,
    0x0001000000FF0100ULL, 0x000100000000FFFFULL, 0x000100000000FF00ULL, 0x00010000000000FFULL,
    0x0001000000000000ULL, 0x0001000000000001ULL, 0x0001000000000100ULL, 0x000100000001FF00ULL,
    0x00010000000100FFULL, 0x0001000000010000ULL, 0x0001000000010001ULL, 0x0001000000010100ULL,
    0x0001000001FF0001ULL, 0x0001000001FF0100ULL, 0x0001000001FF0101ULL, 0x000100000100FF00ULL,
    0x0001000001000000ULL, 0x0001000001000001ULL, 0x0001000001000100ULL, 0x0001000001000101ULL,
    0x000100000101FF01ULL, 0x0001000001010000ULL, 0x0001000001010001ULL, 0x00010000010101FFULL,
    0x00010001FFFFFF01ULL, 0x00010001FFFF0100ULL, 0x00010001FF000000ULL, 0x00010001FF01FFFFULL,
    0x00010001FF010001ULL, 0x00010001FF0101FFULL, 0x00010001FF010100ULL, 0x0001000100FFFFFFULL,
    0x0001000100FF0000ULL, 0x0001000100FF01FFULL, 0x0001000100FF0101ULL, 0x000100010000FF00ULL,
    0x00010001000000FFULL, 0x0001000100000000ULL, 0x0001000100000001ULL, 0x00010001000001FFULL,
    0x0001000100000101ULL, 0x000100010001FFFFULL, 0x0001000100010000ULL, 0x00010001000101FFULL,
    0x0001000101FFFFFFULL, 0x0001000101FFFF01ULL, 0x0001000101FF0000ULL, 0x0001000101FF0101ULL,
    0x00010001010000FFULL, 0x0001000101000001ULL, 0x00010001010001FFULL, 0x0001000101000100ULL,
    0x000100010101FFFFULL, 0x00010001010100FFULL, 0x0001000101010001ULL, 0x0001000101010101ULL,
    0x000101FFFF000001ULL, 0x000101FFFF000100ULL, 0x000101FFFF010000ULL, 0x000101FF00FFFF00ULL,
    0x000101FF0000FF01ULL, 0x000101FF00000000ULL, 0x000101FF00000101ULL, 0x000101FF0001FF00ULL,
    0x000101FF00010100ULL, 0x000101FF01FF0000ULL, 0x000101FF0100FF00ULL, 0x000101FF010001FFULL,
    0x000101FF01010001ULL, 0x00010100FFFFFF00ULL, 0x00010100FFFF00FFULL, 0x00010100FF00FFFFULL,
    0x00010100FF000000ULL, 0x00010100FF01FF00ULL, 0x00010100FF0100FFULL, 0x00010100FF010001ULL,
    0x00010100FF010100ULL, 0x0001010000FFFFFFULL, 0x0001010000FFFF00ULL, 0x0001010000FF0000ULL,
    0x0001010000FF0001ULL, 0x0001010000FF01FFULL, 0x000101000000FF00ULL, 0x00010100000000FFULL,
    0x0001010000000000ULL, 0x0001010000000001ULL, 0x0001010000000100ULL, 0x000101000001FFFFULL,
    0x0001010000010000ULL, 0x0001010000010101ULL, 0x0001010001FFFF01ULL, 0x0001010001FF00FFULL,
    0x0001010001FF0101ULL, 0x0001010001000000ULL, 0x000101000101FF00ULL, 0x00010100010100FFULL,
    0x0001010001010000ULL, 0x0001010001010100ULL, 0x00010101FF00FF00ULL, 0x00010101FF000001ULL,
    0x00010101FF0001FFULL, 0x0001010100FFFF00ULL, 0x0001010100FF00FFULL, 0x0001010100FF0100ULL,
    0x000101010000FFFFULL, 0x0001010100000000ULL, 0x00010101000001FFULL, 0x0001010100000101ULL,
    0x00010101000100FFULL, 0x0001010100010000ULL, 0x0001010100010100ULL, 0x0001010101FF0001ULL,
    0x00010101010000FFULL, 0x00010101010001FFULL, 0x0001010101000101ULL, 0x0001010101010001ULL,
    0x01FFFFFFFFFFFFFFULL, 0x01FFFFFFFFFFFF01ULL, 0x01FFFFFFFFFF01FFULL, 0x01FFFFFFFFFF0101ULL,
    0x01FFFFFFFF01FFFFULL, 0x01FFFFFFFF01FF01ULL, 0x01FFFFFFFF0101FFULL, 0x01FFFFFFFF010101ULL,
    0x01FFFFFF00FF0000ULL, 0x01FFFFFF0000FFFFULL, 0x01FFFFFF0000FF00ULL, 0x01FFFFFF000000FFULL,
    0x01FFFFFF00000001ULL, 0x01FFFFFF00000100ULL, 0x01FFFFFF00010000ULL, 0x01FFFFFF01FFFFFFULL,
    0x01FFFFFF01FFFF01ULL, 0x01FFFFFF01FF01FFULL, 0x01FFFFFF01FF0101ULL, 0x01FFFFFF01000000ULL,
    0x01FFFFFF0101FFFFULL, 0x01FFFFFF0101FF01ULL, 0x01FFFFFF010101FFULL, 0x01FFFFFF01010101ULL,
    0x01FFFF00FFFF0000ULL, 0x01FFFF00FF00FF00ULL, 0x01FFFF00FF0000FFULL, 0x01FFFF00FF000001ULL,
    0x01FFFF00FF000100ULL, 0x01FFFF00FF010000ULL, 0x01FFFF0000FFFF00ULL, 0x01FFFF0000FF00FFULL,
    0x01FFFF0000FF0100ULL, 0x01FFFF000000FFFFULL, 0x01FFFF000000FF01ULL, 0x01FFFF0000000000ULL,
    0x01FFFF0000000001ULL, 0x01FFFF00000001FFULL, 0x01FFFF0000000100ULL, 0x01FFFF00000100FFULL,
    0x01FFFF0000010001ULL, 0x01FFFF0000010100ULL, 0x01FFFF0001FF0000ULL, 0x01FFFF0001FF0100ULL,
    0x01FFFF00010000FFULL, 0x01FFFF0001000001ULL, 0x01FFFF0001000100ULL, 0x01FFFF0001010000ULL,
    0x01FFFF01FFFFFFFFULL, 0x01FFFF01FFFFFF01ULL, 0x01FFFF01FFFF01FFULL, 0x01FFFF01FFFF0101ULL,
    0x01FFFF01FF000000ULL, 0x01FFFF01FF01FFFFULL, 0x01FFFF01FF01FF01ULL, 0x01FFFF01FF0101FFULL,
    0x01FFFF01FF010101ULL, 0x01FFFF010000FF00ULL, 0x01FFFF01000000FFULL, 0x01FFFF0100000100ULL,
    0x01FFFF0100010000ULL, 0x01FFFF0101FFFFFFULL, 0x01FFFF0101FFFF01ULL, 0x01FFFF0101FF01FFULL,
    0x01FFFF0101FF0101ULL, 0x01FFFF0101000000ULL, 0x01FFFF010101FFFFULL, 0x01FFFF010101FF01ULL,
    0x01FFFF01010101FFULL, 0x01FFFF0101010101ULL, 0x01FF00FFFF0000FFULL, 0x01FF00FFFF000100ULL,
    0x01FF00FF00FFFF00ULL, 0x01FF00FF00FF00FFULL, 0x01FF00FF0000FF00ULL, 0x01FF00FF00000000ULL,
    0x01FF00FF00000101ULL, 0x01FF00FF0001FF00ULL, 0x01FF00FF000100FFULL, 0x01FF00FF00010100ULL,
    0x01FF00FF010000FFULL, 0x01FF00FF01000100ULL, 0x01FF0000FFFFFF00ULL, 0x01FF0000FFFF0100ULL,
    0x01FF0000FF00FF01ULL, 0x01FF0000FF000000ULL, 0x01FF0000FF000101ULL, 0x01FF0000FF010001ULL,
    0x01FF0000FF010100ULL, 0x01FF000000FFFFFFULL, 0x01FF000000FFFF00ULL, 0x01FF000000FF0000ULL,
    0x01FF000000FF01FFULL, 0x01FF00000000FF00ULL, 0x01FF0000000000FFULL, 0x01FF000000000000ULL,
    0x01FF000000000001ULL, 0x01FF000000000100ULL, 0x01FF000000000101ULL, 0x01FF000000010000ULL,
    0x01FF000000010001ULL, 0x01FF0000000101FFULL, 0x01FF000000010101ULL, 0x01FF000001FFFF00ULL,
    0x01FF000001FF00FFULL, 0x01FF000001FF0001ULL, 0x01FF000001FF0100ULL, 0x01FF00000100FFFFULL,
    0x01FF00000100FF01ULL, 0x01FF000001000000ULL, 0x01FF0000010001FFULL, 0x01FF000001010001ULL,
    0x01FF0001FF00FF00ULL, 0x01FF0001FF000001ULL, 0x01FF0001FF000100ULL, 0x01FF0001FF010000ULL,
    0x01FF000100FFFF00ULL, 0x01FF000100FF00FFULL, 0x01FF000100FF0100ULL, 0x01FF000100FF0101ULL,
    0x01FF00010000FFFFULL, 0x01FF000100000000ULL, 0x01FF000100000100ULL, 0x01FF000100000101ULL,
    0x01FF00010001FF00ULL, 0x01FF000100010001ULL, 0x01FF000100010101ULL, 0x01FF000101FF0000ULL,
    0x01FF00010100FF00ULL, 0x01FF000101000101ULL, 0x01FF0001010100FFULL, 0x01FF01FFFFFFFFFFULL,
    0x01FF01FFFFFFFF01ULL, 0x01FF01FFFFFF01FFULL, 0x01FF01FFFFFF0101ULL, 0x01FF01FFFF000000ULL,
    0x01FF01FFFF01FFFFULL, 0x01FF01FFFF01FF01ULL, 0x01FF01FFFF0101FFULL, 0x01FF01FFFF010101ULL,
    0x01FF01FF00FFFF00ULL, 0x01FF01FF00FF0000ULL, 0x01FF01FF0000FF00ULL, 0x01FF01FF000000FFULL,
    0x01FF01FF00000100ULL, 0x01FF01FF00010000ULL, 0x01FF01FF00010100ULL, 0x01FF01FF01FFFFFFULL,
    0x01FF01FF01FFFF01ULL, 0x01FF01FF01FF01FFULL, 0x01FF01FF01FF0101ULL, 0x01FF01FF01000000ULL,
    0x01FF01FF0101FFFFULL, 0x01FF01FF0101FF01ULL, 0x01FF01FF010101FFULL, 0x01FF01FF01010101ULL,
    0x01FF0100FFFF0000ULL, 0x01FF0100FFFF0001ULL, 0x01FF0100FF00FF00ULL, 0x01FF0100FF0000FFULL,
    0x01FF0100FF000001ULL, 0x01FF0100FF010000ULL, 0x01FF010000FFFF00ULL, 0x01FF010000FF00FFULL,
    0x01FF010000FF0001ULL, 0x01FF010000FF0100ULL, 0x01FF01000000FFFFULL, 0x01FF01000000FF01ULL,
    0x01FF010000000000ULL, 0x01FF010000000101ULL, 0x01FF01000001FF00ULL, 0x01FF0100000100FFULL,
    0x01FF010001FF0000ULL, 0x01FF010001000001ULL, 0x01FF010001000100ULL, 0x01FF010001010000ULL,
    0x01FF0101FFFFFFFFULL, 0x01FF0101FFFFFF01ULL, 0x01FF0101FFFF01FFULL, 0x01FF0101FFFF0101ULL,
    0x01FF0101FF000000ULL, 0x01FF0101FF01FFFFULL, 0x01FF0101FF01FF01ULL, 0x01FF0101FF0101FFULL,
    0x01FF0101FF010101ULL, 0x01FF010100FF0000ULL, 0x01FF01010000FF00ULL, 0x01FF0101000000FFULL,
    0x01FF010100000001ULL, 0x01FF010101FFFFFFULL, 0x01FF010101FFFF01ULL, 0x01FF010101FF01FFULL,
    0x01FF010101FF0101ULL, 0x01FF010101000000ULL, 0x01FF01010101FFFFULL, 0x01FF01010101FF01ULL,
    0x01FF0101010101FFULL, 0x01FF010101010101ULL, 0x0100FFFFFFFF0000ULL, 0x0100FFFFFF00FF00ULL,
    0x0100FFFFFF000001ULL, 0x0100FFFFFF0001FFULL, 0x0100FFFFFF000100ULL, 0x0100FFFFFF010000ULL,
    0x0100FFFF00FFFF00ULL, 0x0100FFFF00FF0001ULL, 0x0100FFFF00FF0100ULL, 0x0100FFFF00000000ULL,
    0x0100FFFF000001FFULL, 0x0100FFFF00000101ULL, 0x0100FFFF00010100ULL, 0x0100FFFF00010101ULL,
    0x0100FFFF01FF0000ULL, 0x0100FFFF0100FF00ULL, 0x0100FFFF010000FFULL, 0x0100FFFF01000001ULL,
    0x0100FFFF01000100ULL, 0x0100FFFF01010000ULL, 0x0100FF00FFFFFF00ULL, 0x0100FF00FFFF00FFULL,
    0x0100FF00FFFF0001ULL, 0x0100FF00FFFF0100ULL, 0x0100FF00FF00FFFFULL, 0x0100FF00FF000000ULL,
    0x0100FF00FF0001FFULL, 0x0100FF00FF000101ULL, 0x0100FF00FF01FF00ULL, 0x0100FF00FF0100FFULL,
    0x0100FF00FF010001ULL, 0x0100FF00FF010100ULL, 0x0100FF0000FFFFFFULL, 0x0100FF0000FF0000ULL,
    0x0100FF000000FFFFULL, 0x0100FF000000FF00ULL, 0x0100FF00000000FFULL, 0x0100FF0000000000ULL,
    0x0100FF0000000001ULL, 0x0100FF0000000100ULL, 0x0100FF000001FF01ULL, 0x0100FF0000010000ULL,
    0x0100FF0001FF00FFULL, 0x0100FF0001FF0001ULL, 0x0100FF000100FF01ULL, 0x0100FF0001000000ULL,
    0x0100FF00010001FFULL, 0x0100FF000101FF00ULL, 0x0100FF00010100FFULL, 0x0100FF0001010001ULL,
    0x0100FF0001010100ULL, 0x0100FF01FFFF0000ULL, 0x0100FF01FF00FF00ULL, 0x0100FF01FF0000FFULL,
    0x0100FF01FF000100ULL, 0x0100FF01FF010000ULL, 0x0100FF0100FF00FFULL, 0x0100FF0100FF0001ULL,
    0x0100FF0100FF0100ULL, 0x0100FF010000FFFFULL, 0x0100FF010000FF01ULL, 0x0100FF0100000000ULL,
    0x0100FF01000001FFULL, 0x0100FF0100010001ULL, 0x0100FF0100010100ULL, 0x0100FF0101FF0000ULL,
    0x0100FF01010000FFULL, 0x0100FF0101000001ULL, 0x0100FF0101010100ULL, 0x010000FFFFFFFF00ULL,
    0x010000FFFFFF00FFULL, 0x010000FFFFFF0001ULL, 0x010000FFFF00FFFFULL, 0x010000FFFF000000ULL,
    0x010000FFFF0001FFULL, 0x010000FFFF010001ULL, 0x010000FF00FFFFFFULL, 0x010000FF00FF0101ULL,
    0x010000FF0000FF00ULL, 0x010000FF000000FFULL, 0x010000FF00000000ULL, 0x010000FF00000001ULL,
    0x010000FF000001FFULL, 0x010000FF00000100ULL, 0x010000FF0001FFFFULL, 0x010000FF0001FF00ULL,
    0x010000FF0001FF01ULL, 0x010000FF00010000ULL, 0x010000FF01FF00FFULL, 0x010000FF01FF0001ULL,
    0x010000FF0100FF01ULL, 0x010000FF010000FFULL, 0x010000FF01000000ULL, 0x010000FF010001FFULL,
    0x010000FF0101FF00ULL, 0x010000FF01010100ULL, 0x01000000FFFFFFFFULL, 0x01000000FFFF0000ULL,
    0x01000000FFFF01FFULL, 0x01000000FFFF0101ULL, 0x01000000FF00FFFFULL, 0x01000000FF00FF00ULL,
    0x01000000FF0000FFULL, 0x01000000FF000000ULL, 0x01000000FF000001ULL, 0x01000000FF000100ULL,
    0x01000000FF01FF00ULL, 0x01000000FF010000ULL, 0x01000000FF010100ULL, 0x01000000FF010101ULL,
    0x0100000000FFFF00ULL, 0x0100000000FF00FFULL, 0x0100000000FF0000ULL, 0x0100000000FF0001ULL,
    0x0100000000FF0100ULL, 0x010000000000FFFFULL, 0x010000000000FF00ULL, 0x010000000000FF01ULL,
    0x01000000000000FFULL, 0x0100000000000000ULL, 0x0100000000000001ULL, 0x01000000000001FFULL,
    0x0100000000000100ULL, 0x0100000000000101ULL, 0x010000000001FF00ULL, 0x01000000000100FFULL,
    0x0100000000010000ULL, 0x0100000000010001ULL, 0x0100000000010100ULL, 0x0100000001FFFF00ULL,
    0x0100000001FF0000ULL, 0x0100000001FF01FFULL, 0x010000000100FF00ULL, 0x010000000100FF01ULL,
    0x01000000010000FFULL, 0x0100000001000000ULL, 0x0100000001000001ULL, 0x0100000001000100ULL,
    0x0100000001000101ULL, 0x010000000101FFFFULL, 0x010000000101FF01ULL, 0x0100000001010000ULL,
    0x01000000010101FFULL, 0x0100000001010101ULL, 0x01000001FFFFFF00ULL, 0x01000001FFFF00FFULL,
    0x01000001FF00FFFFULL, 0x01000001FF000000ULL, 0x01000001FF000100ULL, 0x01000001FF01FFFFULL,
    0x01000001FF010001ULL, 0x01000001FF010100ULL, 0x0100000100FF0000ULL, 0x0100000100FF01FFULL,
    0x0100000100FF0100ULL, 0x010000010000FF00ULL, 0x010000010000FF01ULL, 0x0100000100000000ULL,
    0x0100000100000001ULL, 0x0100000100000100ULL, 0x0100000100010000ULL, 0x01000001000101FFULL,
    0x0100000101FFFF01ULL, 0x0100000101FF00FFULL, 0x0100000101FF0100ULL, 0x0100000101FF0101ULL,
    0x010000010100FF01ULL, 0x01000001010000FFULL, 0x0100000101000000ULL, 0x01000001010100FFULL,
    0x0100000101010001ULL, 0x0100000101010100ULL, 0x010001FFFFFF0000ULL, 0x010001FFFF000001ULL,
    0x010001FFFF000100ULL, 0x010001FFFF010000ULL, 0x010001FF00FFFF00ULL, 0x010001FF00FF0001ULL,
    0x010001FF0000FFFFULL, 0x010001FF0000FF01ULL, 0x010001FF00000000ULL, 0x010001FF00000001ULL,
    0x010001FF00000101ULL, 0x010001FF000100FFULL, 0x010001FF00010000ULL, 0x010001FF01FF0000ULL,
    0x010001FF0100FF00ULL, 0x010001FF01000001ULL, 0x010001FF01000100ULL, 0x010001FF01010000ULL,
    0x01000100FFFF00FFULL, 0x01000100FFFF0001ULL, 0x01000100FFFF0100ULL, 0x01000100FF00FFFFULL,
    0x01000100FF00FF01ULL, 0x01000100FF000000ULL, 0x01000100FF0001FFULL, 0x01000100FF000101ULL,
    0x01000100FF01FFFFULL, 0x01000100FF01FF00ULL, 0x01000100FF0100FFULL, 0x01000100FF010001ULL,
    0x0100010000FFFFFFULL, 0x0100010000FFFF01ULL, 0x0100010000FF0000ULL, 0x0100010000FF01FFULL,
    0x0100010000FF0101ULL, 0x010001000000FF00ULL, 0x01000100000000FFULL, 0x0100010000000000ULL,
    0x0100010000000001ULL, 0x0100010000000100ULL, 0x010001000001FF01ULL, 0x0100010000010000ULL,
    0x0100010000010001ULL, 0x0100010000010101ULL, 0x0100010001FFFF00ULL, 0x0100010001FF00FFULL,
    0x010001000100FFFFULL, 0x010001000100FF01ULL, 0x0100010001000000ULL, 0x0100010001000101ULL,
    0x010001000101FF00ULL, 0x0100010001010001ULL, 0x01000101FFFF0000ULL, 0x01000101FF000000ULL,
    0x01000101FF010000ULL, 0x0100010100FF00FFULL, 0x0100010100FF0001ULL, 0x0100010100FF0100ULL,
    0x010001010000FFFFULL, 0x0100010100000000ULL, 0x01000101000001FFULL, 0x010001010001FF00ULL,
    0x0100010101FF0000ULL, 0x010001010100FF00ULL, 0x01000101010000FFULL, 0x0100010101000000ULL,
    0x0100010101000001ULL, 0x0101FFFFFFFFFFFFULL, 0x0101FFFFFFFFFF01ULL, 0x0101FFFFFFFF01FFULL,
    0x0101FFFFFFFF0101ULL, 0x0101FFFFFF000000ULL, 0x0101FFFFFF01FFFFULL, 0x0101FFFFFF01FF01ULL,
    0x0101FFFFFF0101FFULL, 0x0101FFFFFF010101ULL, 0x0101FFFF00FF0000ULL, 0x0101FFFF0000FF00ULL,
    0x0101FFFF000000FFULL, 0x0101FFFF00000001ULL, 0x0101FFFF00000100ULL, 0x0101FFFF01FFFFFFULL,
    0x0101FFFF01FFFF01ULL, 0x0101FFFF01FF01FFULL, 0x0101FFFF01FF0101ULL, 0x0101FFFF01000000ULL,
    0x0101FFFF0101FFFFULL, 0x0101FFFF0101FF01ULL, 0x0101FFFF010101FFULL, 0x0101FFFF01010101ULL,
    0x0101FF00FFFF0000ULL, 0x0101FF00FFFF0100ULL, 0x0101FF00FF00FF00ULL, 0x0101FF00FF0000FFULL,
    0x0101FF00FF000001ULL, 0x0101FF00FF000100ULL, 0x0101FF00FF000101ULL, 0x0101FF0000FF0001ULL,
    0x0101FF0000FF0100ULL, 0x0101FF000000FF00ULL, 0x0101FF0000000000ULL, 0x0101FF00000001FFULL,
    0x0101FF0000000101ULL, 0x0101FF000001FF00ULL, 0x0101FF00000100FFULL, 0x0101FF0001FF0000ULL,
    0x0101FF000100FFFFULL, 0x0101FF000100FF01ULL, 0x0101FF0001000001ULL, 0x0101FF0001000100ULL,
    0x0101FF01FFFFFF01ULL, 0x0101FF01FFFF01FFULL, 0x0101FF01FFFF0101ULL, 0x0101FF01FF00FFFFULL,
    0x0101FF01FF000100ULL, 0x0101FF01FF01FF01ULL, 0x0101FF01FF0101FFULL, 0x0101FF01FF010101ULL,
    0x0101FF0100FF0000ULL, 0x0101FF010000FF00ULL, 0x0101FF0100000001ULL, 0x0101FF0100000100ULL,
    0x0101FF0100010000ULL, 0x0101FF0101FFFFFFULL, 0x0101FF0101FFFF01ULL, 0x0101FF0101FF01FFULL,
    0x0101FF0101FF0101ULL, 0x0101FF0101000000ULL, 0x0101FF010101FFFFULL, 0x0101FF010101FF01ULL,
    0x0101FF01010101FFULL, 0x0101FF0101010101ULL, 0x010100FFFF000100ULL, 0x010100FFFF010000ULL,
    0x010100FF00FFFF00ULL, 0x010100FF00FF00FFULL, 0x010100FF0000FFFFULL, 0x010100FF000000FFULL,
    0x010100FF00000000ULL, 0x010100FF000001FFULL, 0x010100FF00000101ULL, 0x010100FF0001FF00ULL,
    0x010100FF00010000ULL, 0x010100FF00010001ULL, 0x010100FF000101FFULL, 0x010100FF00010100ULL,
    0x010100FF01FF0000ULL, 0x01010000FFFF0001ULL, 0x01010000FFFF0100ULL, 0x01010000FF00FFFFULL,
    0x01010000FF00FF01ULL, 0x01010000FF000000ULL, 0x01010000FF0001FFULL, 0x01010000FF010001ULL,
    0x01010000FF010100ULL, 0x0101000000FFFF01ULL, 0x0101000000FF0000ULL, 0x010100000000FF00ULL,
    0x01010000000000FFULL, 0x0101000000000000ULL, 0x0101000000000001ULL, 0x0101000000000100ULL,
    0x0101000000010000ULL, 0x0101000000010101ULL, 0x0101000001FFFF00ULL, 0x0101000001FF00FFULL,
    0x0101000001FF0000ULL, 0x0101000001FF0001ULL, 0x0101000001FF0100ULL, 0x010100000100FF01ULL,
    0x0101000001000000ULL, 0x01010000010001FFULL, 0x01010001FFFF0000ULL, 0x01010001FF00FF00ULL,
    0x01010001FF000001ULL, 0x01010001FF000101ULL, 0x01010001FF01FF00ULL, 0x01010001FF010000ULL,
    0x0101000100FF00FFULL, 0x0101000100FF0001ULL, 0x0101000100FF0101ULL, 0x010100010000FF01ULL,
    0x0101000100000000ULL, 0x0101000100000001ULL, 0x01010001000001FFULL, 0x010100010001FFFFULL,
    0x010100010001FF01ULL, 0x0101000101FF0001ULL, 0x010100010100FFFFULL, 0x0101000101000000ULL,
    0x0101000101000001ULL, 0x0101000101000100ULL, 0x010100010101FF00ULL, 0x01010001010100FFULL,
    0x0101000101010001ULL, 0x010101FFFFFFFFFFULL, 0x010101FFFFFFFF01ULL, 0x010101FFFFFF01FFULL,
    0x010101FFFFFF0101ULL, 0x010101FFFF01FFFFULL, 0x010101FFFF01FF01ULL, 0x010101FFFF0101FFULL,
    0x010101FFFF010101ULL, 0x010101FF0000FF00ULL, 0x010101FF000000FFULL, 0x010101FF00000001ULL,
    0x010101FF00000100ULL, 0x010101FF01FFFFFFULL, 0x010101FF01FFFF01ULL, 0x010101FF01FF01FFULL,
    0x010101FF01FF0101ULL, 0x010101FF01000000ULL, 0x010101FF0101FFFFULL, 0x010101FF0101FF01ULL,
    0x010101FF010101FFULL, 0x010101FF01010101ULL, 0x01010100FFFF0000ULL, 0x01010100FF0000FFULL,
    0x01010100FF000100ULL, 0x01010100FF01FF00ULL, 0x01010100FF010000ULL, 0x0101010000FFFF00ULL,
    0x010101000000FFFFULL, 0x0101010000000000ULL, 0x0101010000000101ULL, 0x010101000001FF00ULL,
    0x0101010000010001ULL, 0x0101010000010100ULL, 0x010101000100FFFFULL, 0x0101010001000001ULL,
    0x01010101FFFFFFFFULL, 0x01010101FFFFFF01ULL, 0x01010101FFFF01FFULL, 0x01010101FFFF0101ULL,
    0x01010101FF01FFFFULL, 0x01010101FF01FF01ULL, 0x01010101FF0101FFULL, 0x01010101FF010101ULL,
    0x010101010000FF00ULL, 0x01010101000000FFULL, 0x0101010100000001ULL, 0x0101010101FFFFFFULL,
    0x0101010101FFFF01ULL, 0x0101010101FF01FFULL, 0x0101010101FF0101ULL, 0x0101010101000000ULL,
    0x010101010101FFFFULL, 0x010101010101FF01ULL, 0x01010101010101FFULL, 0x0101010101010101ULL,
};

// sr4-iq1-lane-unpack: IQ1_M variant with the per-group delta folded
// in: byte j is 8*grid_j + 1 (the delta8 = +1 case).
__device__ inline constexpr std::uint64_t kDeviceIq1mGridBytesPlus[2048] = {
    0xF9F9F9F9F9F9F9F9ULL, 0xF9F9F9F9F9F9F909ULL, 0xF9F9F9F9F9F90101ULL, 0xF9F9F9F9F9F909F9ULL,
    0xF9F9F9F9F9F90909ULL, 0xF9F9F9F9F901F901ULL, 0xF9F9F9F9F9010101ULL, 0xF9F9F9F9F909F9F9ULL,
    0xF9F9F9F9F909F909ULL, 0xF9F9F9F9F90909F9ULL, 0xF9F9F9F9F9090909ULL, 0xF9F9F9F901F90101ULL,
    0xF9F9F9F90101F901ULL, 0xF9F9F9F9010101F9ULL, 0xF9F9F9F901010109ULL, 0xF9F9F9F901090101ULL,
    0xF9F9F9F909F9F9F9ULL, 0xF9F9F9F909F9F909ULL, 0xF9F9F9F909F909F9ULL, 0xF9F9F9F909F90909ULL,
    0xF9F9F9F909010101ULL, 0xF9F9F9F90909F9F9ULL, 0xF9F9F9F90909F909ULL, 0xF9F9F9F9090909F9ULL,
    0xF9F9F9F909090909ULL, 0xF9F9F901F9F901F9ULL, 0xF9F9F901F9F90101ULL, 0xF9F9F901F901F901ULL,
    0xF9F9F901F90101F9ULL, 0xF9F9F901F9010109ULL, 0xF9F9F901F9010901ULL, 0xF9F9F901F9010909ULL,
    0xF9F9F901F9090101ULL, 0xF9F9F90101F9F901ULL, 0xF9F9F90101F90109ULL, 0xF9F9F90101F90901ULL,
    0xF9F9F9010101F909ULL, 0xF9F9F90101010101ULL, 0xF9F9F90101010909ULL, 0xF9F9F9010109F901ULL,
    0xF9F9F901010901F9ULL, 0xF9F9F90101090109ULL, 0xF9F9F901010909F9ULL, 0xF9F9F90109F90101ULL,
    0xF9F9F9010901F901ULL, 0xF9F9F901090101F9ULL, 0xF9F9F90109010109ULL, 0xF9F9F90109090101ULL,
    0xF9F9F909F9F9F9F9ULL, 0xF9F9F909F9F9F909ULL, 0xF9F9F909F9F909F9ULL, 0xF9F9F909F9F90909ULL,
    0xF9F9F909F9010101ULL, 0xF9F9F909F909F9F9ULL, 0xF9F9F909F909F909ULL, 0xF9F9F909F90909F9ULL,
    0xF9F9F909F9090909ULL, 0xF9F9F90901F90101ULL, 0xF9F9F9090101F901ULL, 0xF9F9F90901010901ULL,
    0xF9F9F909010901F9ULL, 0xF9F9F90901090901ULL, 0xF9F9F90909F9F9F9ULL, 0xF9F9F90909F9F909ULL,
    0xF9F9F90909F909F9ULL, 0xF9F9F90909F90909ULL, 0xF9F9F9090901F901ULL, 0xF9F9F90909010101ULL,
    0xF9F9F90909010901ULL, 0xF9F9F9090909F9F9ULL, 0xF9F9F9090909F909ULL, 0xF9F9F909090909F9ULL,
    0xF9F9F90909090909ULL, 0xF9F901F9F901F901ULL, 0xF9F901F9F90101F9ULL, 0xF9F901F9F9010109ULL,
    0xF9F901F9F9090101ULL, 0xF9F901F901F9F901ULL, 0xF9F901F901F90901ULL, 0xF9F901F901010101ULL,
    0xF9F901F901010909ULL, 0xF9F901F9010901F9ULL, 0xF9F901F901090101ULL, 0xF9F901F90901F901ULL,
    0xF9F901F909010901ULL, 0xF9F901F909090101ULL, 0xF9F90101F9F9F901ULL, 0xF9F90101F9F901F9ULL,
    0xF9F90101F9F90101ULL, 0xF9F90101F9F90109ULL, 0xF9F90101F9010101ULL, 0xF9F90101F90109F9ULL,
    0xF9F90101F9010909ULL, 0xF9F90101F9090901ULL, 0xF9F9010101F9F9F9ULL, 0xF9F9010101F90101ULL,
    0xF9F9010101F90909ULL, 0xF9F901010101F9F9ULL, 0xF9F901010101F901ULL, 0xF9F90101010101F9ULL,
    0xF9F9010101010101ULL, 0xF9F9010101010109ULL, 0xF9F9010101010901ULL, 0xF9F901010109F9F9ULL,
    0xF9F901010109F909ULL, 0xF9F9010101090101ULL, 0xF9F90101010909F9ULL, 0xF9F9010101090909ULL,
    0xF9F9010109F9F901ULL, 0xF9F901010901F901ULL, 0xF9F9010109010101ULL, 0xF9F90101090109F9ULL,
    0xF9F9010109010909ULL, 0xF9F901010909F901ULL, 0xF9F90101090901F9ULL, 0xF9F9010109090101ULL,
    0xF9F9010109090109ULL, 0xF9F9010109090901ULL, 0xF9F90109F90101F9ULL, 0xF9F90109F9010901ULL,
    0xF9F9010901F9F901ULL, 0xF9F9010901F901F9ULL, 0xF9F901090101F9F9ULL, 0xF9F901090101F909ULL,
    0xF9F9010901010101ULL, 0xF9F90109010109F9ULL, 0xF9F901090109F9F9ULL, 0xF9F901090109F901ULL,
    0xF9F9010901090109ULL, 0xF9F9010901090901ULL, 0xF9F9010909F90101ULL, 0xF9F901090901F901ULL,
    0xF9F90109090101F9ULL, 0xF9F9010909010901ULL, 0xF9F909F9F9F9F9F9ULL, 0xF9F909F9F9F9F909ULL,
    0xF9F909F9F9F909F9ULL, 0xF9F909F9F9F90909ULL, 0xF9F909F9F9010101ULL, 0xF9F909F9F909F9F9ULL,
    0xF9F909F9F909F909ULL, 0xF9F909F9F90909F9ULL, 0xF9F909F9F9090909ULL, 0xF9F909F901F90101ULL,
    0xF9F909F90101F901ULL, 0xF9F909F901010109ULL, 0xF9F909F901090101ULL, 0xF9F909F909F9F9F9ULL,
    0xF9F909F909F9F909ULL, 0xF9F909F909F909F9ULL, 0xF9F909F909F90909ULL, 0xF9F909F909010101ULL,
    0xF9F909F90909F9F9ULL, 0xF9F909F90909F909ULL, 0xF9F909F9090909F9ULL, 0xF9F909F909090909ULL,
    0xF9F90901F9F90101ULL, 0xF9F90901F901F901ULL, 0xF9F90901F90101F9ULL, 0xF9F90901F9010901ULL,
    0xF9F90901F90901F9ULL, 0xF9F90901F9090101ULL, 0xF9F9090101F9F901ULL, 0xF9F909010101F9F9ULL,
    0xF9F909010101F901ULL, 0xF9F9090101010101ULL, 0xF9F909010109F901ULL, 0xF9F90901010901F9ULL,
    0xF9F9090101090901ULL, 0xF9F909010901F901ULL, 0xF9F90901090101F9ULL, 0xF9F9090109010109ULL,
    0xF9F9090109010901ULL, 0xF9F9090109090101ULL, 0xF9F90909F9F9F9F9ULL, 0xF9F90909F9F9F909ULL,
    0xF9F90909F9F909F9ULL, 0xF9F90909F9F90909ULL, 0xF9F90909F9010101ULL, 0xF9F90909F909F9F9ULL,
    0xF9F90909F909F909ULL, 0xF9F90909F90909F9ULL, 0xF9F90909F9090909ULL, 0xF9F9090901F90101ULL,
    0xF9F909090101F901ULL, 0xF9F9090901010901ULL, 0xF9F909090109F901ULL, 0xF9F9090901090101ULL,
    0xF9F9090909F9F9F9ULL, 0xF9F9090909F9F909ULL, 0xF9F9090909F90101ULL, 0xF9F9090909F909F9ULL,
    0xF9F9090909F90909ULL, 0xF9F9090909010101ULL, 0xF9F909090909F9F9ULL, 0xF9F909090909F909ULL,
    0xF9F90909090909F9ULL, 0xF9F9090909090909ULL, 0xF901F9F9F901F9F9ULL, 0xF901F9F9F901F901ULL,
    0xF901F9F9F90101F9ULL, 0xF901F9F9F9010901ULL, 0xF901F9F9F90901F9ULL, 0xF901F9F9F9090101ULL,
    0xF901F9F901F9F901ULL, 0xF901F9F901F901F9ULL, 0xF901F9F90101F9F9ULL, 0xF901F9F901010101ULL,
    0xF901F9F9010109F9ULL, 0xF901F9F90109F901ULL, 0xF901F9F9010901F9ULL, 0xF901F9F901090101ULL,
    0xF901F9F901090901ULL, 0xF901F9F90901F901ULL, 0xF901F9F9090101F9ULL, 0xF901F9F909010109ULL,
    0xF901F9F90909F901ULL, 0xF901F9F909090101ULL, 0xF901F901F9F9F901ULL, 0xF901F901F9F901F9ULL,
    0xF901F901F9F90109ULL, 0xF901F901F9F90901ULL, 0xF901F901F901F9F9ULL, 0xF901F901F901F909ULL,
    0xF901F901F9010101ULL, 0xF901F901F90109F9ULL, 0xF901F901F909F901ULL, 0xF901F901F90901F9ULL,
    0xF901F901F9090901ULL, 0xF901F90101F90101ULL, 0xF901F90101F90909ULL, 0xF901F9010101F9F9ULL,
    0xF901F9010101F901ULL, 0xF901F9010101F909ULL, 0xF901F901010101F9ULL, 0xF901F90101010101ULL,
    0xF901F90101010109ULL, 0xF901F90101010901ULL, 0xF901F9010109F9F9ULL, 0xF901F90101090101ULL,
    0xF901F90109F901F9ULL, 0xF901F9010901F909ULL, 0xF901F90109010101ULL, 0xF901F9010909F901ULL,
    0xF901F901090901F9ULL, 0xF901F909F901F901ULL, 0xF901F909F90101F9ULL, 0xF901F909F9010109ULL,
    0xF901F909F9090101ULL, 0xF901F90901F9F9F9ULL, 0xF901F90901F90109ULL, 0xF901F90901F90901ULL,
    0xF901F9090101F909ULL, 0xF901F90901010101ULL, 0xF901F909010109F9ULL, 0xF901F90901010909ULL,
    0xF901F909010901F9ULL, 0xF901F90901090109ULL, 0xF901F90909F90101ULL, 0xF901F9090901F901ULL,
    0xF901F909090101F9ULL, 0xF901F90909010109ULL, 0xF901F90909090101ULL, 0xF90101F9F9F9F901ULL,
    0xF90101F9F9F90109ULL, 0xF90101F9F9F90901ULL, 0xF90101F9F90101F9ULL, 0xF90101F9F9010101ULL,
    0xF90101F9F90109F9ULL, 0xF90101F9F9010901ULL, 0xF90101F9F909F901ULL, 0xF90101F9F9090109ULL,
    0xF90101F901F9F901ULL, 0xF90101F901F90101ULL, 0xF90101F901F90109ULL, 0xF90101F901F909F9ULL,
    0xF90101F901F90909ULL, 0xF90101F90101F901ULL, 0xF90101F9010101F9ULL, 0xF90101F901010101ULL,
    0xF90101F901010109ULL, 0xF90101F901010901ULL, 0xF90101F90109F909ULL, 0xF90101F901090101ULL,
    0xF90101F9010909F9ULL, 0xF90101F909F901F9ULL, 0xF90101F909F90901ULL, 0xF90101F90901F9F9ULL,
    0xF90101F9090101F9ULL, 0xF90101F909010101ULL, 0xF90101F9090109F9ULL, 0xF90101F909010901ULL,
    0xF90101F909010909ULL, 0xF90101F90909F901ULL, 0xF90101F9090901F9ULL, 0xF90101F909090101ULL,
    0xF90101F909090901ULL, 0xF9010101F9F9F909ULL, 0xF9010101F9F90101ULL, 0xF9010101F9F90909ULL,
    0xF9010101F901F901ULL, 0xF9010101F90101F9ULL, 0xF9010101F9010101ULL, 0xF9010101F9010109ULL,
    0xF9010101F9010901ULL, 0xF9010101F909F9F9ULL, 0xF9010101F909F909ULL, 0xF9010101F9090101ULL,
    0xF9010101F90909F9ULL, 0xF9010101F9090909ULL, 0xF901010101F9F901ULL, 0xF901010101F901F9ULL,
    0xF901010101F90101ULL, 0xF901010101F90109ULL, 0xF90101010101F901ULL, 0xF90101010101F909ULL,
    0xF9010101010101F9ULL, 0xF901010101010101ULL, 0xF901010101010109ULL, 0xF901010101010901ULL,
    0xF901010101010909ULL, 0xF90101010109F901ULL, 0xF9010101010901F9ULL, 0xF901010101090101ULL,
    0xF901010101090109ULL, 0xF901010101090901ULL, 0xF901010109F9F9F9ULL, 0xF901010109F9F909ULL,
    0xF901010109F901F9ULL, 0xF901010109F90101ULL, 0xF901010109F909F9ULL, 0xF901010109F90909ULL,
    0xF90101010901F9F9ULL, 0xF90101010901F901ULL, 0xF9010101090101F9ULL, 0xF901010109010101ULL,
    0xF901010109010109ULL, 0xF901010109010901ULL, 0xF901010109010909ULL, 0xF90101010909F9F9ULL,
    0xF90101010909F909ULL, 0xF901010109090101ULL, 0xF9010109F9F9F901ULL, 0xF9010109F9F901F9ULL,
    0xF9010109F9F90101ULL, 0xF9010109F9F90109ULL, 0xF9010109F9010101ULL, 0xF9010109F9010109ULL,
    0xF9010109F90109F9ULL, 0xF9010109F9010909ULL, 0xF9010109F909F901ULL, 0xF9010109F9090109ULL,
    0xF901010901F9F9F9ULL, 0xF901010901F9F909ULL, 0xF901010901F901F9ULL, 0xF901010901F90101ULL,
    0xF901010901F909F9ULL, 0xF901010901F90909ULL, 0xF90101090101F901ULL, 0xF901010901010101ULL,
    0xF901010901010109ULL, 0xF9010109010109F9ULL, 0xF901010901010901ULL, 0xF90101090109F901ULL,
    0xF9010109010901F9ULL, 0xF901010901090101ULL, 0xF9010109010909F9ULL, 0xF901010901090901ULL,
    0xF901010901090909ULL, 0xF901010909F90109ULL, 0xF901010909F90909ULL, 0xF90101090901F909ULL,
    0xF901010909010101ULL, 0xF9010109090901F9ULL, 0xF901010909090901ULL, 0xF90109F9F901F901ULL,
    0xF90109F9F9010109ULL, 0xF90109F9F9090101ULL, 0xF90109F901F9F901ULL, 0xF90109F901F901F9ULL,
    0xF90109F901F90109ULL, 0xF90109F901F90901ULL, 0xF90109F90101F9F9ULL, 0xF90109F901010101ULL,
    0xF90109F9010109F9ULL, 0xF90109F901010909ULL, 0xF90109F90109F9F9ULL, 0xF90109F90109F901ULL,
    0xF90109F9010901F9ULL, 0xF90109F901090109ULL, 0xF90109F901090901ULL, 0xF90109F909F90101ULL,
    0xF90109F90901F901ULL, 0xF90109F9090101F9ULL, 0xF90109F909090101ULL, 0xF9010901F901F9F9ULL,
    0xF9010901F901F909ULL, 0xF9010901F9010101ULL, 0xF9010901F9010909ULL, 0xF9010901F909F901ULL,
    0xF9010901F9090101ULL, 0xF901090101F9F909ULL, 0xF901090101F901F9ULL, 0xF901090101F90101ULL,
    0xF901090101F909F9ULL, 0xF90109010101F901ULL, 0xF9010901010101F9ULL, 0xF901090101010101ULL,
    0xF901090101010109ULL, 0xF901090101010901ULL, 0xF901090101010909ULL, 0xF90109010109F9F9ULL,
    0xF901090101090101ULL, 0xF901090101090909ULL, 0xF901090109F90901ULL, 0xF90109010901F901ULL,
    0xF90109010901F909ULL, 0xF901090109010101ULL, 0xF9010901090109F9ULL, 0xF90109010909F901ULL,
    0xF901090109090109ULL, 0xF901090109090901ULL, 0xF9010909F9F90901ULL, 0xF9010909F9010109ULL,
    0xF9010909F90901F9ULL, 0xF9010909F9090109ULL, 0xF901090901F901F9ULL, 0xF901090901F90109ULL,
    0xF901090901F90901ULL, 0xF90109090101F9F9ULL, 0xF90109090101F909ULL, 0xF901090901010101ULL,
    0xF9010909010109F9ULL, 0xF90109090109F901ULL, 0xF901090901090109ULL, 0xF901090901090901ULL,
    0xF901090909F90101ULL, 0xF90109090901F901ULL, 0xF901090909010109ULL, 0xF901090909010909ULL,
    0xF909F9F9F9F9F9F9ULL, 0xF909F9F9F9F9F909ULL, 0xF909F9F9F9F909F9ULL, 0xF909F9F9F9F90909ULL,
    0xF909F9F9F9010101ULL, 0xF909F9F9F909F9F9ULL, 0xF909F9F9F909F909ULL, 0xF909F9F9F9090101ULL,
    0xF909F9F9F90909F9ULL, 0xF909F9F9F9090909ULL, 0xF909F9F901F90101ULL, 0xF909F9F90101F901ULL,
    0xF909F9F901010901ULL, 0xF909F9F90109F901ULL, 0xF909F9F901090101ULL, 0xF909F9F909F9F9F9ULL,
    0xF909F9F909F9F909ULL, 0xF909F9F909F909F9ULL, 0xF909F9F909F90909ULL, 0xF909F9F909010101ULL,
    0xF909F9F90909F9F9ULL, 0xF909F9F90909F909ULL, 0xF909F9F909090101ULL, 0xF909F9F9090909F9ULL,
    0xF909F9F909090909ULL, 0xF909F901F9F90101ULL, 0xF909F901F901F901ULL, 0xF909F901F90101F9ULL,
    0xF909F901F9010901ULL, 0xF909F901F9090101ULL, 0xF909F90101F9F909ULL, 0xF909F90101F901F9ULL,
    0xF909F90101F90901ULL, 0xF909F90101010101ULL, 0xF909F901010109F9ULL, 0xF909F90101010909ULL,
    0xF909F9010109F901ULL, 0xF909F901010901F9ULL, 0xF909F90101090101ULL, 0xF909F90101090109ULL,
    0xF909F90109F90101ULL, 0xF909F9010901F9F9ULL, 0xF909F90109010109ULL, 0xF909F90109010901ULL,
    0xF909F90109090101ULL, 0xF909F909F9F9F901ULL, 0xF909F909F9F909F9ULL, 0xF909F909F9F90909ULL,
    0xF909F909F901F901ULL, 0xF909F909F9010101ULL, 0xF909F909F909F9F9ULL, 0xF909F909F909F909ULL,
    0xF909F909F90909F9ULL, 0xF909F909F9090909ULL, 0xF909F90901F90101ULL, 0xF909F9090101F901ULL,
    0xF909F90901010109ULL, 0xF909F90901010901ULL, 0xF909F90901090101ULL, 0xF909F90909F9F901ULL,
    0xF909F90909F909F9ULL, 0xF909F90909F90909ULL, 0xF909F9090901F901ULL, 0xF909F90909010101ULL,
    0xF909F9090909F9F9ULL, 0xF909F9090909F909ULL, 0xF909F909090909F9ULL, 0xF909F90909090909ULL,
    0xF90901F9F9F90101ULL, 0xF90901F9F90101F9ULL, 0xF90901F9F9010109ULL, 0xF90901F9F9010901ULL,
    0xF90901F9F9090101ULL, 0xF90901F901F901F9ULL, 0xF90901F901F90101ULL, 0xF90901F901F90109ULL,
    0xF90901F901F90901ULL, 0xF90901F90101F909ULL, 0xF90901F901010101ULL, 0xF90901F9010109F9ULL,
    0xF90901F901010909ULL, 0xF90901F901090109ULL, 0xF90901F909F90101ULL, 0xF90901F90901F901ULL,
    0xF90901F9090101F9ULL, 0xF90901F909010901ULL, 0xF90901F90909F901ULL, 0xF90901F909090101ULL,
    0xF9090101F9F90901ULL, 0xF9090101F9010101ULL, 0xF9090101F909F901ULL, 0xF9090101F9090901ULL,
    0xF909010101F9F9F9ULL, 0xF909010101F90101ULL, 0xF909010101F909F9ULL, 0xF90901010101F901ULL,
    0xF9090101010101F9ULL, 0xF909010101010101ULL, 0xF909010101010901ULL, 0xF90901010109F909ULL,
    0xF909010101090101ULL, 0xF9090101010909F9ULL, 0xF909010109F90901ULL, 0xF90901010901F9F9ULL,
    0xF9090101090101F9ULL, 0xF909010109010101ULL, 0xF9090101090109F9ULL, 0xF909010109010909ULL,
    0xF90901010909F901ULL, 0xF9090101090901F9ULL, 0xF909010109090109ULL, 0xF909010109090901ULL,
    0xF9090109F9F90101ULL, 0xF9090109F901F9F9ULL, 0xF9090109F901F909ULL, 0xF9090109F9010901ULL,
    0xF9090109F9090101ULL, 0xF909010901F9F901ULL, 0xF909010901F90901ULL, 0xF909010901010101ULL,
    0xF90901090109F9F9ULL, 0xF90901090109F901ULL, 0xF909010901090901ULL, 0xF909010909F901F9ULL,
    0xF909010909F90109ULL, 0xF90901090901F9F9ULL, 0xF909010909010909ULL, 0xF90909F9F9F9F9F9ULL,
    0xF90909F9F9F9F909ULL, 0xF90909F9F9F909F9ULL, 0xF90909F9F9F90909ULL, 0xF90909F9F9010101ULL,
    0xF90909F9F909F9F9ULL, 0xF90909F9F909F909ULL, 0xF90909F9F90909F9ULL, 0xF90909F9F9090909ULL,
    0xF90909F901F90101ULL, 0xF90909F90101F901ULL, 0xF90909F9010101F9ULL, 0xF90909F901090101ULL,
    0xF90909F909F9F9F9ULL, 0xF90909F909F9F909ULL, 0xF90909F909F909F9ULL, 0xF90909F909F90909ULL,
    0xF90909F90909F9F9ULL, 0xF90909F90909F909ULL, 0xF90909F9090909F9ULL, 0xF90909F909090909ULL,
    0xF9090901F9F90901ULL, 0xF9090901F901F901ULL, 0xF9090901F90101F9ULL, 0xF9090901F9010901ULL,
    0xF9090901F9090101ULL, 0xF909090101F90109ULL, 0xF909090101F90901ULL, 0xF90909010101F909ULL,
    0xF909090101010101ULL, 0xF90909010109F901ULL, 0xF9090901010901F9ULL, 0xF909090101090109ULL,
    0xF909090101090901ULL, 0xF909090109F90101ULL, 0xF90909010901F9F9ULL, 0xF909090109010109ULL,
    0xF909090109010901ULL, 0xF9090901090901F9ULL, 0xF909090109090101ULL, 0xF9090909F9F9F9F9ULL,
    0xF9090909F9F9F909ULL, 0xF9090909F9F909F9ULL, 0xF9090909F9F90909ULL, 0xF9090909F909F9F9ULL,
    0xF9090909F909F909ULL, 0xF9090909F90909F9ULL, 0xF9090909F9090909ULL, 0xF909090901F90101ULL,
    0xF90909090101F901ULL, 0xF909090901010109ULL, 0xF909090901010901ULL, 0xF909090901090101ULL,
    0xF909090909F9F9F9ULL, 0xF909090909F9F909ULL, 0xF909090909F909F9ULL, 0xF909090909F90909ULL,
    0xF909090909010101ULL, 0xF90909090909F9F9ULL, 0xF90909090909F909ULL, 0xF9090909090909F9ULL,
    0xF909090909090909ULL, 0x01F9F9F9F9F90101ULL, 0x01F9F9F9F901F901ULL, 0x01F9F9F9F9010109ULL,
    0x01F9F9F9F9090101ULL, 0x01F9F9F901F90901ULL, 0x01F9F9F90101F909ULL, 0x01F9F9F901010101ULL,
    0x01F9F9F9010109F9ULL, 0x01F9F9F901010909ULL, 0x01F9F9F90109F901ULL, 0x01F9F9F9010901F9ULL,
    0x01F9F9F901090109ULL, 0x01F9F9F9090101F9ULL, 0x01F9F9F909010901ULL, 0x01F9F9F90909F901ULL,
    0x01F9F9F909090109ULL, 0x01F9F901F9F9F9F9ULL, 0x01F9F901F9F9F901ULL, 0x01F9F901F9F901F9ULL,
    0x01F9F901F9F90109ULL, 0x01F9F901F9F90901ULL, 0x01F9F901F901F909ULL, 0x01F9F901F9010101ULL,
    0x01F9F901F9010109ULL, 0x01F9F901F90109F9ULL, 0x01F9F901F9010909ULL, 0x01F9F901F909F901ULL,
    0x01F9F901F9090109ULL, 0x01F9F901F9090901ULL, 0x01F9F90101F90101ULL, 0x01F9F90101F909F9ULL,
    0x01F9F90101F90909ULL, 0x01F9F9010101F901ULL, 0x01F9F901010101F9ULL, 0x01F9F90101010101ULL,
    0x01F9F90101010109ULL, 0x01F9F90101010901ULL, 0x01F9F90101010909ULL, 0x01F9F90101090101ULL,
    0x01F9F901010909F9ULL, 0x01F9F90101090909ULL, 0x01F9F90109F9F901ULL, 0x01F9F90109F901F9ULL,
    0x01F9F90109F90109ULL, 0x01F9F9010901F9F9ULL, 0x01F9F9010901F909ULL, 0x01F9F90109010101ULL,
    0x01F9F9010909F9F9ULL, 0x01F9F9010909F901ULL, 0x01F9F9010909F909ULL, 0x01F9F909F9F90101ULL,
    0x01F9F909F901F901ULL, 0x01F9F909F90101F9ULL, 0x01F9F909F9010109ULL, 0x01F9F909F9090101ULL,
    0x01F9F90901F9F901ULL, 0x01F9F9090101F909ULL, 0x01F9F90901010101ULL, 0x01F9F90901010909ULL,
    0x01F9F909010901F9ULL, 0x01F9F90901090901ULL, 0x01F9F90909F90901ULL, 0x01F9F909090101F9ULL,
    0x01F9F90909090101ULL, 0x01F901F9F9F9F901ULL, 0x01F901F9F9010101ULL, 0x01F901F9F9010901ULL,
    0x01F901F9F9090901ULL, 0x01F901F901F90101ULL, 0x01F901F901F909F9ULL, 0x01F901F901F90909ULL,
    0x01F901F90101F901ULL, 0x01F901F9010101F9ULL, 0x01F901F901010101ULL, 0x01F901F901010109ULL,
    0x01F901F90109F901ULL, 0x01F901F90109F909ULL, 0x01F901F901090101ULL, 0x01F901F9010909F9ULL,
    0x01F901F901090909ULL, 0x01F901F909F9F901ULL, 0x01F901F909F90109ULL, 0x01F901F909F90901ULL,
    0x01F901F90901F9F9ULL, 0x01F901F90901F909ULL, 0x01F901F909010101ULL, 0x01F901F90909F9F9ULL,
    0x01F901F90909F901ULL, 0x01F901F909090901ULL, 0x01F90101F9F9F901ULL, 0x01F90101F9F9F909ULL,
    0x01F90101F9F90101ULL, 0x01F90101F9F90909ULL, 0x01F90101F901F901ULL, 0x01F90101F90101F9ULL,
    0x01F90101F9010101ULL, 0x01F90101F9010109ULL, 0x01F90101F9010901ULL, 0x01F90101F909F9F9ULL,
    0x01F90101F9090101ULL, 0x01F90101F9090909ULL, 0x01F9010101F9F901ULL, 0x01F9010101F901F9ULL,
    0x01F9010101F90101ULL, 0x01F9010101F90109ULL, 0x01F9010101F90901ULL, 0x01F901010101F9F9ULL,
    0x01F901010101F901ULL, 0x01F90101010101F9ULL, 0x01F9010101010101ULL, 0x01F9010101010109ULL,
    0x01F90101010109F9ULL, 0x01F9010101010901ULL, 0x01F901010109F901ULL, 0x01F90101010901F9ULL,
    0x01F9010101090101ULL, 0x01F9010101090109ULL, 0x01F9010101090901ULL, 0x01F9010109F9F909ULL,
    0x01F9010109F901F9ULL, 0x01F9010109F90101ULL, 0x01F9010109F909F9ULL, 0x01F901010901F901ULL,
    0x01F90101090101F9ULL, 0x01F9010109010101ULL, 0x01F9010109010109ULL, 0x01F9010109010901ULL,
    0x01F9010109010909ULL, 0x01F9010109090101ULL, 0x01F90101090909F9ULL, 0x01F9010109090909ULL,
    0x01F90109F9F9F901ULL, 0x01F90109F9F90101ULL, 0x01F90109F9F90901ULL, 0x01F90109F90101F9ULL,
    0x01F90109F9010101ULL, 0x01F90109F90109F9ULL, 0x01F90109F9010909ULL, 0x01F90109F909F901ULL,
    0x01F90109F90901F9ULL, 0x01F90109F9090901ULL, 0x01F9010901F9F9F9ULL, 0x01F9010901F9F909ULL,
    0x01F9010901F90101ULL, 0x01F9010901F909F9ULL, 0x01F901090101F9F9ULL, 0x01F901090101F901ULL,
    0x01F901090101F909ULL, 0x01F9010901010101ULL, 0x01F9010901010109ULL, 0x01F9010901010901ULL,
    0x01F901090109F909ULL, 0x01F9010901090101ULL, 0x01F90109010909F9ULL, 0x01F9010909F9F901ULL,
    0x01F9010909F90101ULL, 0x01F9010909F90909ULL, 0x01F90109090101F9ULL, 0x01F9010909010101ULL,
    0x01F901090909F901ULL, 0x01F90109090901F9ULL, 0x01F9010909090109ULL, 0x01F909F9F9F90101ULL,
    0x01F909F9F901F901ULL, 0x01F909F9F9010101ULL, 0x01F909F9F9010909ULL, 0x01F909F9F9090101ULL,
    0x01F909F901F9F909ULL, 0x01F909F901F90901ULL, 0x01F909F90101F9F9ULL, 0x01F909F901010101ULL,
    0x01F909F9010109F9ULL, 0x01F909F90109F901ULL, 0x01F909F9010901F9ULL, 0x01F909F901090109ULL,
    0x01F909F901090901ULL, 0x01F909F909F90101ULL, 0x01F909F90901F901ULL, 0x01F909F9090101F9ULL,
    0x01F909F909010109ULL, 0x01F909F909010901ULL, 0x01F909F909090101ULL, 0x01F90901F9F9F901ULL,
    0x01F90901F9F90101ULL, 0x01F90901F9F90109ULL, 0x01F90901F9F90909ULL, 0x01F90901F901F9F9ULL,
    0x01F90901F90101F9ULL, 0x01F90901F9010101ULL, 0x01F90901F90109F9ULL, 0x01F90901F909F901ULL,
    0x01F90901F90901F9ULL, 0x01F90901F9090109ULL, 0x01F9090101F9F9F9ULL, 0x01F9090101F90101ULL,
    0x01F9090101F90909ULL, 0x01F909010101F901ULL, 0x01F909010101F909ULL, 0x01F90901010101F9ULL,
    0x01F9090101010101ULL, 0x01F9090101010109ULL, 0x01F9090101010901ULL, 0x01F909010109F9F9ULL,
    0x01F909010109F909ULL, 0x01F9090101090101ULL, 0x01F9090101090109ULL, 0x01F9090101090909ULL,
    0x01F9090109F90109ULL, 0x01F9090109F90901ULL, 0x01F909010901F909ULL, 0x01F9090109010101ULL,
    0x01F9090109010109ULL, 0x01F90901090109F9ULL, 0x01F909010909F901ULL, 0x01F90901090901F9ULL,
    0x01F9090109090109ULL, 0x01F9090109090901ULL, 0x01F90909F9010109ULL, 0x01F9090901F901F9ULL,
    0x01F9090901F90109ULL, 0x01F9090901F90901ULL, 0x01F9090901010101ULL, 0x01F90909010109F9ULL,
    0x01F9090901010909ULL, 0x01F90909010901F9ULL, 0x01F9090901090901ULL, 0x01F90909090101F9ULL,
    0x01F9090909090101ULL, 0x0101F9F9F9F9F901ULL, 0x0101F9F9F9F901F9ULL, 0x0101F9F9F9F90101ULL,
    0x0101F9F9F9F90109ULL, 0x0101F9F9F9F90901ULL, 0x0101F9F9F901F909ULL, 0x0101F9F9F9010101ULL,
    0x0101F9F9F9010909ULL, 0x0101F9F9F909F901ULL, 0x0101F9F9F90901F9ULL, 0x0101F9F9F9090901ULL,
    0x0101F9F901F9F9F9ULL, 0x0101F9F901F90101ULL, 0x0101F9F901F909F9ULL, 0x0101F9F90101F901ULL,
    0x0101F9F9010101F9ULL, 0x0101F9F901010101ULL, 0x0101F9F901010109ULL, 0x0101F9F901010901ULL,
    0x0101F9F901090101ULL, 0x0101F9F9010909F9ULL, 0x0101F9F909F90109ULL, 0x0101F9F909F90901ULL,
    0x0101F9F909010101ULL, 0x0101F9F9090109F9ULL, 0x0101F9F90909F9F9ULL, 0x0101F9F90909F901ULL,
    0x0101F9F909090109ULL, 0x0101F9F909090901ULL, 0x0101F901F9F90101ULL, 0x0101F901F9F909F9ULL,
    0x0101F901F9F90901ULL, 0x0101F901F9F90909ULL, 0x0101F901F901F901ULL, 0x0101F901F90101F9ULL,
    0x0101F901F9010101ULL, 0x0101F901F9010109ULL, 0x0101F901F90109F9ULL, 0x0101F901F9010901ULL,
    0x0101F901F909F9F9ULL, 0x0101F901F9090101ULL, 0x0101F901F9090109ULL, 0x0101F901F90909F9ULL,
    0x0101F901F9090909ULL, 0x0101F90101F9F901ULL, 0x0101F90101F901F9ULL, 0x0101F90101F90101ULL,
    0x0101F90101F90109ULL, 0x0101F90101F90901ULL, 0x0101F9010101F9F9ULL, 0x0101F9010101F901ULL,
    0x0101F9010101F909ULL, 0x0101F901010101F9ULL, 0x0101F90101010101ULL, 0x0101F90101010109ULL,
    0x0101F901010109F9ULL, 0x0101F90101010901ULL, 0x0101F90101010909ULL, 0x0101F9010109F901ULL,
    0x0101F901010901F9ULL, 0x0101F90101090101ULL, 0x0101F90101090109ULL, 0x0101F90101090901ULL,
    0x0101F90109F9F909ULL, 0x0101F90109F90101ULL, 0x0101F9010901F901ULL, 0x0101F901090101F9ULL,
    0x0101F90109010101ULL, 0x0101F90109010109ULL, 0x0101F90109010901ULL, 0x0101F9010909F9F9ULL,
    0x0101F90109090101ULL, 0x0101F90109090909ULL, 0x0101F909F9F9F901ULL, 0x0101F909F9F90109ULL,
    0x0101F909F901F909ULL, 0x0101F909F9010101ULL, 0x0101F909F9010909ULL, 0x0101F909F909F901ULL,
    0x0101F909F90901F9ULL, 0x0101F90901F9F909ULL, 0x0101F90901F90101ULL, 0x0101F90901F90909ULL,
    0x0101F9090101F901ULL, 0x0101F909010101F9ULL, 0x0101F90901010101ULL, 0x0101F90901010109ULL,
    0x0101F90901010901ULL, 0x0101F9090109F909ULL, 0x0101F90901090101ULL, 0x0101F90909F90101ULL,
    0x0101F9090901F9F9ULL, 0x0101F9090901F909ULL, 0x0101F90909010101ULL, 0x0101F90909010901ULL,
    0x0101F90909010909ULL, 0x0101F909090901F9ULL, 0x010101F9F9F901F9ULL, 0x010101F9F9F90101ULL,
    0x010101F9F901F901ULL, 0x010101F9F90101F9ULL, 0x010101F9F9010101ULL, 0x010101F9F9010109ULL,
    0x010101F9F90109F9ULL, 0x010101F9F9010901ULL, 0x010101F9F909F901ULL, 0x010101F9F9090101ULL,
    0x010101F9F90909F9ULL, 0x010101F9F9090909ULL, 0x010101F901F9F901ULL, 0x010101F901F901F9ULL,
    0x010101F901F90101ULL, 0x010101F901F90109ULL, 0x010101F901F90901ULL, 0x010101F901F90909ULL,
    0x010101F90101F9F9ULL, 0x010101F90101F901ULL, 0x010101F9010101F9ULL, 0x010101F901010101ULL,
    0x010101F901010109ULL, 0x010101F9010109F9ULL, 0x010101F901010901ULL, 0x010101F901010909ULL,
    0x010101F90109F901ULL, 0x010101F90109F909ULL, 0x010101F9010901F9ULL, 0x010101F901090101ULL,
    0x010101F901090109ULL, 0x010101F901090901ULL, 0x010101F909F9F9F9ULL, 0x010101F909F909F9ULL,
    0x010101F909F90909ULL, 0x010101F90901F901ULL, 0x010101F9090101F9ULL, 0x010101F909010101ULL,
    0x010101F909010109ULL, 0x010101F909010901ULL, 0x010101F90909F901ULL, 0x010101F9090901F9ULL,
    0x010101F909090101ULL, 0x010101F909090909ULL, 0x01010101F9F9F901ULL, 0x01010101F9F9F909ULL,
    0x01010101F9F901F9ULL, 0x01010101F9F90101ULL, 0x01010101F9F90109ULL, 0x01010101F9F90901ULL,
    0x01010101F901F9F9ULL, 0x01010101F901F901ULL, 0x01010101F901F909ULL, 0x01010101F90101F9ULL,
    0x01010101F9010101ULL, 0x01010101F9010109ULL, 0x01010101F9010901ULL, 0x01010101F9010909ULL,
    0x01010101F909F901ULL, 0x01010101F90901F9ULL, 0x01010101F9090101ULL, 0x01010101F9090109ULL,
    0x01010101F9090901ULL, 0x0101010101F9F9F9ULL, 0x0101010101F9F901ULL, 0x0101010101F9F909ULL,
    0x0101010101F901F9ULL, 0x0101010101F90101ULL, 0x0101010101F90109ULL, 0x0101010101F909F9ULL,
    0x0101010101F90901ULL, 0x010101010101F9F9ULL, 0x010101010101F901ULL, 0x010101010101F909ULL,
    0x01010101010101F9ULL, 0x0101010101010101ULL, 0x0101010101010109ULL, 0x01010101010109F9ULL,
    0x0101010101010901ULL, 0x0101010101010909ULL, 0x010101010109F9F9ULL, 0x010101010109F901ULL,
    0x01010101010901F9ULL, 0x0101010101090101ULL, 0x0101010101090109ULL, 0x01010101010909F9ULL,
    0x0101010101090901ULL, 0x0101010101090909ULL, 0x0101010109F9F901ULL, 0x0101010109F901F9ULL,
    0x0101010109F90101ULL, 0x0101010109F90901ULL, 0x0101010109F90909ULL, 0x010101010901F9F9ULL,
    0x010101010901F901ULL, 0x01010101090101F9ULL, 0x0101010109010101ULL, 0x0101010109010109ULL,
    0x01010101090109F9ULL, 0x0101010109010901ULL, 0x010101010909F901ULL, 0x01010101090901F9ULL,
    0x0101010109090101ULL, 0x0101010109090109ULL, 0x0101010109090901ULL, 0x01010109F9F9F9F9ULL,
    0x01010109F9F9F901ULL, 0x01010109F9F9F909ULL, 0x01010109F9F901F9ULL, 0x01010109F9F90109ULL,
    0x01010109F9F909F9ULL, 0x01010109F9F90901ULL, 0x01010109F901F901ULL, 0x01010109F90101F9ULL,
    0x01010109F9010101ULL, 0x01010109F90109F9ULL, 0x01010109F9010901ULL, 0x01010109F909F9F9ULL,
    0x01010109F909F901ULL, 0x01010109F909F909ULL, 0x01010109F90901F9ULL, 0x01010109F9090101ULL,
    0x01010109F9090109ULL, 0x01010109F90909F9ULL, 0x01010109F9090901ULL, 0x0101010901F9F901ULL,
    0x0101010901F90101ULL, 0x0101010901F90109ULL, 0x0101010901F909F9ULL, 0x0101010901F90901ULL,
    0x0101010901F90909ULL, 0x010101090101F9F9ULL, 0x010101090101F901ULL, 0x010101090101F909ULL,
    0x01010109010101F9ULL, 0x0101010901010101ULL, 0x0101010901010109ULL, 0x01010109010109F9ULL,
    0x0101010901010901ULL, 0x0101010901010909ULL, 0x010101090109F901ULL, 0x01010109010901F9ULL,
    0x0101010901090101ULL, 0x0101010901090901ULL, 0x0101010909F9F909ULL, 0x0101010909F90101ULL,
    0x0101010909F90109ULL, 0x0101010909F909F9ULL, 0x0101010909F90901ULL, 0x0101010909F90909ULL,
    0x010101090901F901ULL, 0x0101010909010101ULL, 0x0101010909010909ULL, 0x010101090909F909ULL,
    0x0101010909090101ULL, 0x0101010909090109ULL, 0x01010109090909F9ULL, 0x0101010909090901ULL,
    0x010109F9F9F901F9ULL, 0x010109F9F9F90101ULL, 0x010109F9F9F90109ULL, 0x010109F9F9F90901ULL,
    0x010109F9F901F9F9ULL, 0x010109F9F9010101ULL, 0x010109F9F90109F9ULL, 0x010109F9F909F901ULL,
    0x010109F9F9090909ULL, 0x010109F901F90101ULL, 0x010109F901F909F9ULL, 0x010109F901F90909ULL,
    0x010109F90101F901ULL, 0x010109F9010101F9ULL, 0x010109F901010101ULL, 0x010109F901010109ULL,
    0x010109F9010109F9ULL, 0x010109F901010901ULL, 0x010109F90109F9F9ULL, 0x010109F90109F909ULL,
    0x010109F9010901F9ULL, 0x010109F901090101ULL, 0x010109F909F9F909ULL, 0x010109F909F90901ULL,
    0x010109F90901F9F9ULL, 0x010109F90901F909ULL, 0x010109F909010101ULL, 0x010109F9090109F9ULL,
    0x010109F90909F901ULL, 0x010109F909090901ULL, 0x01010901F9F9F901ULL, 0x01010901F9F9F909ULL,
    0x01010901F9F90101ULL, 0x01010901F9F90909ULL, 0x01010901F901F901ULL, 0x01010901F90101F9ULL,
    0x01010901F9010101ULL, 0x01010901F9010109ULL, 0x01010901F9010901ULL, 0x01010901F9090101ULL,
    0x0101090101F9F901ULL, 0x0101090101F901F9ULL, 0x0101090101F90101ULL, 0x0101090101F90109ULL,
    0x0101090101F90901ULL, 0x010109010101F9F9ULL, 0x010109010101F901ULL, 0x010109010101F909ULL,
    0x01010901010101F9ULL, 0x0101090101010101ULL, 0x0101090101010109ULL, 0x01010901010109F9ULL,
    0x0101090101010901ULL, 0x0101090101010909ULL, 0x010109010109F901ULL, 0x01010901010901F9ULL,
    0x0101090101090101ULL, 0x0101090101090109ULL, 0x0101090101090901ULL, 0x0101090109F9F901ULL,
    0x0101090109F90101ULL, 0x0101090109F90901ULL, 0x010109010901F901ULL, 0x01010901090101F9ULL,
    0x0101090109010101ULL, 0x0101090109010109ULL, 0x01010901090109F9ULL, 0x0101090109010901ULL,
    0x0101090109090101ULL, 0x01010909F9F901F9ULL, 0x01010909F9F909F9ULL, 0x01010909F9010101ULL,
    0x01010909F9010909ULL, 0x01010909F909F9F9ULL, 0x01010909F9090101ULL, 0x01010909F9090109ULL,
    0x01010909F9090901ULL, 0x0101090901F90101ULL, 0x0101090901F909F9ULL, 0x0101090901F90901ULL,
    0x010109090101F901ULL, 0x0101090901010101ULL, 0x0101090901010109ULL, 0x01010909010109F9ULL,
    0x0101090901010901ULL, 0x010109090109F909ULL, 0x0101090901090101ULL, 0x01010909010909F9ULL,
    0x0101090901090909ULL, 0x0101090909F9F901ULL, 0x0101090909F90909ULL, 0x010109090901F909ULL,
    0x0101090909010101ULL, 0x0101090909010109ULL, 0x01010909090109F9ULL, 0x0101090909010909ULL,
    0x010109090909F901ULL, 0x0109F9F9F9F90101ULL, 0x0109F9F9F90101F9ULL, 0x0109F9F9F9010109ULL,
    0x0109F9F9F9010901ULL, 0x0109F9F9F9090101ULL, 0x0109F9F901F901F9ULL, 0x0109F9F90101F9F9ULL,
    0x0109F9F901010101ULL, 0x0109F9F901010109ULL, 0x0109F9F9010109F9ULL, 0x0109F9F901010909ULL,
    0x0109F9F90109F901ULL, 0x0109F9F9010901F9ULL, 0x0109F9F901090109ULL, 0x0109F9F901090901ULL,
    0x0109F9F909F9F901ULL, 0x0109F9F909010109ULL, 0x0109F9F909090101ULL, 0x0109F901F9F9F901ULL,
    0x0109F901F9F901F9ULL, 0x0109F901F9F90109ULL, 0x0109F901F9F90901ULL, 0x0109F901F901F909ULL,
    0x0109F901F9010101ULL, 0x0109F901F909F901ULL, 0x0109F901F909F909ULL, 0x0109F901F9090109ULL,
    0x0109F901F9090901ULL, 0x0109F90101F90101ULL, 0x0109F90101F90901ULL, 0x0109F9010101F901ULL,
    0x0109F90101010101ULL, 0x0109F90101010109ULL, 0x0109F90101010901ULL, 0x0109F90101090101ULL,
    0x0109F90101090109ULL, 0x0109F90101090909ULL, 0x0109F90109F901F9ULL, 0x0109F90109F90909ULL,
    0x0109F9010901F909ULL, 0x0109F90109010101ULL, 0x0109F9010909F901ULL, 0x0109F90109090109ULL,
    0x0109F90109090901ULL, 0x0109F909F901F901ULL, 0x0109F909F9010109ULL, 0x0109F909F9010901ULL,
    0x0109F90901F9F9F9ULL, 0x0109F90901F9F901ULL, 0x0109F90901F90109ULL, 0x0109F90901010101ULL,
    0x0109F90901010109ULL, 0x0109F909010109F9ULL, 0x0109F9090109F9F9ULL, 0x0109F90909F90101ULL,
    0x0109F9090901F901ULL, 0x0109F90909010109ULL, 0x0109F90909090101ULL, 0x010901F9F901F901ULL,
    0x010901F9F901F909ULL, 0x010901F9F9010101ULL, 0x010901F9F9010109ULL, 0x010901F9F9010909ULL,
    0x010901F9F909F901ULL, 0x010901F9F9090109ULL, 0x010901F9F9090901ULL, 0x010901F901F9F9F9ULL,
    0x010901F901F9F909ULL, 0x010901F901F90101ULL, 0x010901F901F909F9ULL, 0x010901F901F90909ULL,
    0x010901F90101F901ULL, 0x010901F9010101F9ULL, 0x010901F901010101ULL, 0x010901F901010109ULL,
    0x010901F901010901ULL, 0x010901F901010909ULL, 0x010901F90109F9F9ULL, 0x010901F90109F909ULL,
    0x010901F901090101ULL, 0x010901F909F901F9ULL, 0x010901F909F90101ULL, 0x010901F909F90901ULL,
    0x010901F90901F9F9ULL, 0x010901F90901F909ULL, 0x010901F9090101F9ULL, 0x010901F909010101ULL,
    0x010901F909010109ULL, 0x010901F9090109F9ULL, 0x010901F909010909ULL, 0x010901F90909F901ULL,
    0x010901F9090901F9ULL, 0x010901F909090901ULL, 0x01090101F9F90101ULL, 0x01090101F9F909F9ULL,
    0x01090101F9F90909ULL, 0x01090101F901F901ULL, 0x01090101F9010101ULL, 0x01090101F9010109ULL,
    0x01090101F9010901ULL, 0x0109010101F901F9ULL, 0x0109010101F90101ULL, 0x0109010101F90109ULL,
    0x0109010101F90901ULL, 0x010901010101F9F9ULL, 0x010901010101F901ULL, 0x01090101010101F9ULL,
    0x0109010101010101ULL, 0x0109010101010109ULL, 0x0109010101010901ULL, 0x010901010109F901ULL,
    0x01090101010901F9ULL, 0x0109010101090101ULL, 0x0109010101090109ULL, 0x0109010101090901ULL,
    0x0109010109F90109ULL, 0x0109010109F90901ULL, 0x0109010109F90909ULL, 0x010901010901F901ULL,
    0x0109010109010101ULL, 0x0109010109010109ULL, 0x0109010109010901ULL, 0x0109010109010909ULL,
    0x010901010909F909ULL, 0x0109010109090101ULL, 0x0109010109090109ULL, 0x01090101090909F9ULL,
    0x01090109F9F9F909ULL, 0x01090109F9F90901ULL, 0x01090109F9010101ULL, 0x01090109F909F9F9ULL,
    0x01090109F9090109ULL, 0x01090109F90909F9ULL, 0x01090109F9090901ULL, 0x0109010901F9F9F9ULL,
    0x0109010901F90101ULL, 0x0109010901F909F9ULL, 0x0109010901F90909ULL, 0x010901090101F901ULL,
    0x01090109010101F9ULL, 0x0109010901010101ULL, 0x0109010901010109ULL, 0x01090109010109F9ULL,
    0x0109010901010909ULL, 0x010901090109F9F9ULL, 0x0109010901090101ULL, 0x01090109010909F9ULL,
    0x0109010909F9F9F9ULL, 0x0109010909F9F909ULL, 0x0109010909F90101ULL, 0x0109010909F90909ULL,
    0x01090109090101F9ULL, 0x0109010909010109ULL, 0x01090109090109F9ULL, 0x0109010909010901ULL,
    0x010901090909F9F9ULL, 0x01090109090901F9ULL, 0x0109010909090109ULL, 0x0109010909090909ULL,
    0x010909F9F9010109ULL, 0x010909F9F9010901ULL, 0x010909F9F9090101ULL, 0x010909F901F9F901ULL,
    0x010909F90101F909ULL, 0x010909F901010101ULL, 0x010909F901010909ULL, 0x010909F90109F901ULL,
    0x010909F901090901ULL, 0x010909F909F90101ULL, 0x010909F90901F901ULL, 0x010909F9090109F9ULL,
    0x010909F909090109ULL, 0x01090901F9F9F901ULL, 0x01090901F9F901F9ULL, 0x01090901F901F9F9ULL,
    0x01090901F9010101ULL, 0x01090901F909F901ULL, 0x01090901F90901F9ULL, 0x01090901F9090109ULL,
    0x01090901F9090901ULL, 0x0109090101F9F9F9ULL, 0x0109090101F9F901ULL, 0x0109090101F90101ULL,
    0x0109090101F90109ULL, 0x0109090101F909F9ULL, 0x010909010101F901ULL, 0x01090901010101F9ULL,
    0x0109090101010101ULL, 0x0109090101010109ULL, 0x0109090101010901ULL, 0x010909010109F9F9ULL,
    0x0109090101090101ULL, 0x0109090101090909ULL, 0x0109090109F9F909ULL, 0x0109090109F901F9ULL,
    0x0109090109F90909ULL, 0x0109090109010101ULL, 0x010909010909F901ULL, 0x01090901090901F9ULL,
    0x0109090109090101ULL, 0x0109090109090901ULL, 0x01090909F901F901ULL, 0x01090909F9010109ULL,
    0x01090909F90109F9ULL, 0x0109090901F9F901ULL, 0x0109090901F901F9ULL, 0x0109090901F90901ULL,
    0x010909090101F9F9ULL, 0x0109090901010101ULL, 0x01090909010109F9ULL, 0x0109090901010909ULL,
    0x01090909010901F9ULL, 0x0109090901090101ULL, 0x0109090901090901ULL, 0x0109090909F90109ULL,
    0x01090909090101F9ULL, 0x01090909090109F9ULL, 0x0109090909010909ULL, 0x0109090909090109ULL,
    0x09F9F9F9F9F9F9F9ULL, 0x09F9F9F9F9F9F909ULL, 0x09F9F9F9F9F909F9ULL, 0x09F9F9F9F9F90909ULL,
    0x09F9F9F9F909F9F9ULL, 0x09F9F9F9F909F909ULL, 0x09F9F9F9F90909F9ULL, 0x09F9F9F9F9090909ULL,
    0x09F9F9F901F90101ULL, 0x09F9F9F90101F9F9ULL, 0x09F9F9F90101F901ULL, 0x09F9F9F9010101F9ULL,
    0x09F9F9F901010109ULL, 0x09F9F9F901010901ULL, 0x09F9F9F901090101ULL, 0x09F9F9F909F9F9F9ULL,
    0x09F9F9F909F9F909ULL, 0x09F9F9F909F909F9ULL, 0x09F9F9F909F90909ULL, 0x09F9F9F909010101ULL,
    0x09F9F9F90909F9F9ULL, 0x09F9F9F90909F909ULL, 0x09F9F9F9090909F9ULL, 0x09F9F9F909090909ULL,
    0x09F9F901F9F90101ULL, 0x09F9F901F901F901ULL, 0x09F9F901F90101F9ULL, 0x09F9F901F9010109ULL,
    0x09F9F901F9010901ULL, 0x09F9F901F9090101ULL, 0x09F9F90101F9F901ULL, 0x09F9F90101F901F9ULL,
    0x09F9F90101F90901ULL, 0x09F9F9010101F9F9ULL, 0x09F9F9010101F909ULL, 0x09F9F90101010101ULL,
    0x09F9F90101010109ULL, 0x09F9F901010109F9ULL, 0x09F9F90101010901ULL, 0x09F9F901010901F9ULL,
    0x09F9F90101090109ULL, 0x09F9F90101090901ULL, 0x09F9F90109F90101ULL, 0x09F9F90109F90901ULL,
    0x09F9F901090101F9ULL, 0x09F9F90109010109ULL, 0x09F9F90109010901ULL, 0x09F9F90109090101ULL,
    0x09F9F909F9F9F9F9ULL, 0x09F9F909F9F9F909ULL, 0x09F9F909F9F909F9ULL, 0x09F9F909F9F90909ULL,
    0x09F9F909F9010101ULL, 0x09F9F909F909F9F9ULL, 0x09F9F909F909F909ULL, 0x09F9F909F90909F9ULL,
    0x09F9F909F9090909ULL, 0x09F9F9090101F901ULL, 0x09F9F909010101F9ULL, 0x09F9F90901010901ULL,
    0x09F9F90901090101ULL, 0x09F9F90909F9F9F9ULL, 0x09F9F90909F9F909ULL, 0x09F9F90909F909F9ULL,
    0x09F9F90909F90909ULL, 0x09F9F90909010101ULL, 0x09F9F9090909F9F9ULL, 0x09F9F9090909F909ULL,
    0x09F9F909090909F9ULL, 0x09F9F90909090909ULL, 0x09F901F9F90101F9ULL, 0x09F901F9F9010901ULL,
    0x09F901F901F9F901ULL, 0x09F901F901F901F9ULL, 0x09F901F90101F901ULL, 0x09F901F901010101ULL,
    0x09F901F901010909ULL, 0x09F901F90109F901ULL, 0x09F901F9010901F9ULL, 0x09F901F901090901ULL,
    0x09F901F9090101F9ULL, 0x09F901F909010901ULL, 0x09F90101F9F9F901ULL, 0x09F90101F9F90901ULL,
    0x09F90101F901F909ULL, 0x09F90101F9010101ULL, 0x09F90101F9010909ULL, 0x09F90101F9090109ULL,
    0x09F90101F9090901ULL, 0x09F9010101F9F9F9ULL, 0x09F9010101F9F901ULL, 0x09F9010101F90101ULL,
    0x09F9010101F909F9ULL, 0x09F901010101F901ULL, 0x09F90101010101F9ULL, 0x09F9010101010101ULL,
    0x09F9010101010109ULL, 0x09F9010101010901ULL, 0x09F9010101010909ULL, 0x09F9010101090101ULL,
    0x09F9010101090109ULL, 0x09F90101010909F9ULL, 0x09F9010101090909ULL, 0x09F9010109F9F901ULL,
    0x09F9010109F901F9ULL, 0x09F9010109F90109ULL, 0x09F9010109F90901ULL, 0x09F901010901F9F9ULL,
    0x09F901010901F909ULL, 0x09F9010109010101ULL, 0x09F90101090109F9ULL, 0x09F9010109090109ULL,
    0x09F90109F901F901ULL, 0x09F90109F9010109ULL, 0x09F90109F9010901ULL, 0x09F90109F9090101ULL,
    0x09F9010901F9F901ULL, 0x09F9010901F901F9ULL, 0x09F9010901F90901ULL, 0x09F9010901F90909ULL,
    0x09F901090101F9F9ULL, 0x09F9010901010101ULL, 0x09F9010901010901ULL, 0x09F9010901010909ULL,
    0x09F901090109F901ULL, 0x09F9010901090109ULL, 0x09F9010901090909ULL, 0x09F9010909F90101ULL,
    0x09F901090901F901ULL, 0x09F9010909010909ULL, 0x09F90109090901F9ULL, 0x09F909F9F9F9F9F9ULL,
    0x09F909F9F9F9F909ULL, 0x09F909F9F9F909F9ULL, 0x09F909F9F9F90909ULL, 0x09F909F9F9010101ULL,
    0x09F909F9F909F9F9ULL, 0x09F909F9F909F909ULL, 0x09F909F9F90909F9ULL, 0x09F909F9F9090909ULL,
    0x09F909F901F9F901ULL, 0x09F909F901F90101ULL, 0x09F909F90101F901ULL, 0x09F909F9010101F9ULL,
    0x09F909F901010901ULL, 0x09F909F901090101ULL, 0x09F909F901090901ULL, 0x09F909F909F9F9F9ULL,
    0x09F909F909F9F909ULL, 0x09F909F909F909F9ULL, 0x09F909F909F90909ULL, 0x09F909F909010101ULL,
    0x09F909F90909F9F9ULL, 0x09F909F90909F909ULL, 0x09F909F9090909F9ULL, 0x09F909F909090909ULL,
    0x09F90901F9F90101ULL, 0x09F90901F9F90109ULL, 0x09F90901F901F901ULL, 0x09F90901F90101F9ULL,
    0x09F90901F9010109ULL, 0x09F90901F9090101ULL, 0x09F9090101F9F901ULL, 0x09F9090101F901F9ULL,
    0x09F9090101F90109ULL, 0x09F9090101F90901ULL, 0x09F909010101F9F9ULL, 0x09F909010101F909ULL,
    0x09F9090101010101ULL, 0x09F9090101010909ULL, 0x09F909010109F901ULL, 0x09F90901010901F9ULL,
    0x09F9090109F90101ULL, 0x09F9090109010109ULL, 0x09F9090109010901ULL, 0x09F9090109090101ULL,
    0x09F90909F9F9F9F9ULL, 0x09F90909F9F9F909ULL, 0x09F90909F9F909F9ULL, 0x09F90909F9F90909ULL,
    0x09F90909F9010101ULL, 0x09F90909F909F9F9ULL, 0x09F90909F909F909ULL, 0x09F90909F90909F9ULL,
    0x09F90909F9090909ULL, 0x09F9090901F90101ULL, 0x09F909090101F901ULL, 0x09F90909010101F9ULL,
    0x09F9090901010109ULL, 0x09F9090909F9F9F9ULL, 0x09F9090909F9F909ULL, 0x09F9090909F909F9ULL,
    0x09F9090909F90909ULL, 0x09F9090909010101ULL, 0x09F909090909F9F9ULL, 0x09F909090909F909ULL,
    0x09F90909090909F9ULL, 0x09F9090909090909ULL, 0x0901F9F9F9F90101ULL, 0x0901F9F9F901F901ULL,
    0x0901F9F9F9010109ULL, 0x0901F9F9F90109F9ULL, 0x0901F9F9F9010901ULL, 0x0901F9F9F9090101ULL,
    0x0901F9F901F9F901ULL, 0x0901F9F901F90109ULL, 0x0901F9F901F90901ULL, 0x0901F9F901010101ULL,
    0x0901F9F9010109F9ULL, 0x0901F9F901010909ULL, 0x0901F9F901090901ULL, 0x0901F9F901090909ULL,
    0x0901F9F909F90101ULL, 0x0901F9F90901F901ULL, 0x0901F9F9090101F9ULL, 0x0901F9F909010109ULL,
    0x0901F9F909010901ULL, 0x0901F9F909090101ULL, 0x0901F901F9F9F901ULL, 0x0901F901F9F901F9ULL,
    0x0901F901F9F90109ULL, 0x0901F901F9F90901ULL, 0x0901F901F901F9F9ULL, 0x0901F901F9010101ULL,
    0x0901F901F90109F9ULL, 0x0901F901F9010909ULL, 0x0901F901F909F901ULL, 0x0901F901F90901F9ULL,
    0x0901F901F9090109ULL, 0x0901F901F9090901ULL, 0x0901F90101F9F9F9ULL, 0x0901F90101F90101ULL,
    0x0901F9010101F9F9ULL, 0x0901F9010101F901ULL, 0x0901F901010101F9ULL, 0x0901F90101010101ULL,
    0x0901F90101010109ULL, 0x0901F90101010901ULL, 0x0901F9010109F909ULL, 0x0901F90101090101ULL,
    0x0901F90109F901F9ULL, 0x0901F90109F90109ULL, 0x0901F9010901F909ULL, 0x0901F90109010101ULL,
    0x0901F901090109F9ULL, 0x0901F9010909F901ULL, 0x0901F901090901F9ULL, 0x0901F90109090109ULL,
    0x0901F90109090901ULL, 0x0901F909F9F90101ULL, 0x0901F909F901F901ULL, 0x0901F909F90101F9ULL,
    0x0901F909F9010901ULL, 0x0901F909F9090101ULL, 0x0901F90901F901F9ULL, 0x0901F90901F90109ULL,
    0x0901F90901F90901ULL, 0x0901F9090101F9F9ULL, 0x0901F9090101F909ULL, 0x0901F90901010101ULL,
    0x0901F909010109F9ULL, 0x0901F90901090109ULL, 0x0901F90901090901ULL, 0x0901F90909F90101ULL,
    0x0901F909090101F9ULL, 0x0901F90909010109ULL, 0x0901F90909090901ULL, 0x090101F9F9F9F901ULL,
    0x090101F9F9F901F9ULL, 0x090101F9F9F90109ULL, 0x090101F9F901F9F9ULL, 0x090101F9F9010101ULL,
    0x090101F9F90109F9ULL, 0x090101F9F9090109ULL, 0x090101F901F9F9F9ULL, 0x090101F901F90909ULL,
    0x090101F90101F901ULL, 0x090101F9010101F9ULL, 0x090101F901010101ULL, 0x090101F901010109ULL,
    0x090101F9010109F9ULL, 0x090101F901010901ULL, 0x090101F90109F9F9ULL, 0x090101F90109F901ULL,
    0x090101F90109F909ULL, 0x090101F901090101ULL, 0x090101F909F901F9ULL, 0x090101F909F90109ULL,
    0x090101F90901F909ULL, 0x090101F9090101F9ULL, 0x090101F909010101ULL, 0x090101F9090109F9ULL,
    0x090101F90909F901ULL, 0x090101F909090901ULL, 0x09010101F9F9F9F9ULL, 0x09010101F9F90101ULL,
    0x09010101F9F909F9ULL, 0x09010101F9F90909ULL, 0x09010101F901F9F9ULL, 0x09010101F901F901ULL,
    0x09010101F90101F9ULL, 0x09010101F9010101ULL, 0x09010101F9010109ULL, 0x09010101F9010901ULL,
    0x09010101F909F901ULL, 0x09010101F9090101ULL, 0x09010101F9090901ULL, 0x09010101F9090909ULL,
    0x0901010101F9F901ULL, 0x0901010101F901F9ULL, 0x0901010101F90101ULL, 0x0901010101F90109ULL,
    0x0901010101F90901ULL, 0x090101010101F9F9ULL, 0x090101010101F901ULL, 0x090101010101F909ULL,
    0x09010101010101F9ULL, 0x0901010101010101ULL, 0x0901010101010109ULL, 0x09010101010109F9ULL,
    0x0901010101010901ULL, 0x0901010101010909ULL, 0x090101010109F901ULL, 0x09010101010901F9ULL,
    0x0901010101090101ULL, 0x0901010101090109ULL, 0x0901010101090901ULL, 0x0901010109F9F901ULL,
    0x0901010109F90101ULL, 0x0901010109F909F9ULL, 0x090101010901F901ULL, 0x090101010901F909ULL,
    0x09010101090101F9ULL, 0x0901010109010101ULL, 0x0901010109010109ULL, 0x0901010109010901ULL,
    0x0901010109010909ULL, 0x090101010909F9F9ULL, 0x090101010909F909ULL, 0x0901010109090101ULL,
    0x09010101090909F9ULL, 0x0901010109090909ULL, 0x09010109F9F9F901ULL, 0x09010109F9F901F9ULL,
    0x09010109F901F9F9ULL, 0x09010109F9010101ULL, 0x09010109F9010901ULL, 0x09010109F909F9F9ULL,
    0x09010109F9090109ULL, 0x09010109F9090901ULL, 0x0901010901F90101ULL, 0x0901010901F909F9ULL,
    0x0901010901F90901ULL, 0x090101090101F901ULL, 0x090101090101F909ULL, 0x0901010901010101ULL,
    0x0901010901010109ULL, 0x0901010901010901ULL, 0x0901010901090101ULL, 0x09010109010909F9ULL,
    0x0901010909F9F909ULL, 0x0901010909F901F9ULL, 0x0901010909F90901ULL, 0x0901010909F90909ULL,
    0x090101090901F909ULL, 0x09010109090101F9ULL, 0x0901010909010101ULL, 0x09010109090901F9ULL,
    0x0901010909090109ULL, 0x0901010909090901ULL, 0x090109F9F9F90101ULL, 0x090109F9F9010109ULL,
    0x090109F9F9010901ULL, 0x090109F9F9090101ULL, 0x090109F901F9F901ULL, 0x090109F901F90109ULL,
    0x090109F90101F9F9ULL, 0x090109F90101F909ULL, 0x090109F901010101ULL, 0x090109F901010109ULL,
    0x090109F901010909ULL, 0x090109F9010901F9ULL, 0x090109F901090101ULL, 0x090109F909F90101ULL,
    0x090109F90901F901ULL, 0x090109F909010109ULL, 0x090109F909010901ULL, 0x090109F909090101ULL,
    0x09010901F9F901F9ULL, 0x09010901F9F90109ULL, 0x09010901F9F90901ULL, 0x09010901F901F9F9ULL,
    0x09010901F901F909ULL, 0x09010901F9010101ULL, 0x09010901F90109F9ULL, 0x09010901F9010909ULL,
    0x09010901F909F9F9ULL, 0x09010901F909F901ULL, 0x09010901F90901F9ULL, 0x09010901F9090109ULL,
    0x0901090101F9F9F9ULL, 0x0901090101F9F909ULL, 0x0901090101F90101ULL, 0x0901090101F909F9ULL,
    0x0901090101F90909ULL, 0x090109010101F901ULL, 0x09010901010101F9ULL, 0x0901090101010101ULL,
    0x0901090101010109ULL, 0x0901090101010901ULL, 0x090109010109F909ULL, 0x0901090101090101ULL,
    0x0901090101090109ULL, 0x0901090101090909ULL, 0x0901090109F9F901ULL, 0x0901090109F901F9ULL,
    0x090109010901F9F9ULL, 0x090109010901F909ULL, 0x0901090109010101ULL, 0x0901090109010909ULL,
    0x090109010909F901ULL, 0x0901090109090109ULL, 0x09010909F9F90101ULL, 0x09010909F9010101ULL,
    0x09010909F9090101ULL, 0x0901090901F901F9ULL, 0x0901090901F90109ULL, 0x0901090901F90901ULL,
    0x090109090101F9F9ULL, 0x0901090901010101ULL, 0x09010909010109F9ULL, 0x090109090109F901ULL,
    0x0901090909F90101ULL, 0x090109090901F901ULL, 0x09010909090101F9ULL, 0x0901090909010101ULL,
    0x0901090909010109ULL, 0x0909F9F9F9F9F9F9ULL, 0x0909F9F9F9F9F909ULL, 0x0909F9F9F9F909F9ULL,
    0x0909F9F9F9F90909ULL, 0x0909F9F9F9010101ULL, 0x0909F9F9F909F9F9ULL, 0x0909F9F9F909F909ULL,
    0x0909F9F9F90909F9ULL, 0x0909F9F9F9090909ULL, 0x0909F9F901F90101ULL, 0x0909F9F90101F901ULL,
    0x0909F9F9010101F9ULL, 0x0909F9F901010109ULL, 0x0909F9F901010901ULL, 0x0909F9F909F9F9F9ULL,
    0x0909F9F909F9F909ULL, 0x0909F9F909F909F9ULL, 0x0909F9F909F90909ULL, 0x0909F9F909010101ULL,
    0x0909F9F90909F9F9ULL, 0x0909F9F90909F909ULL, 0x0909F9F9090909F9ULL, 0x0909F9F909090909ULL,
    0x0909F901F9F90101ULL, 0x0909F901F9F90901ULL, 0x0909F901F901F901ULL, 0x0909F901F90101F9ULL,
    0x0909F901F9010109ULL, 0x0909F901F9010901ULL, 0x0909F901F9010909ULL, 0x0909F90101F90109ULL,
    0x0909F90101F90901ULL, 0x0909F9010101F901ULL, 0x0909F90101010101ULL, 0x0909F901010109F9ULL,
    0x0909F90101010909ULL, 0x0909F9010109F901ULL, 0x0909F901010901F9ULL, 0x0909F90109F90101ULL,
    0x0909F9010901F9F9ULL, 0x0909F9010901F909ULL, 0x0909F90109010109ULL, 0x0909F90109010901ULL,
    0x0909F909F9F9F909ULL, 0x0909F909F9F909F9ULL, 0x0909F909F9F90909ULL, 0x0909F909F901F9F9ULL,
    0x0909F909F9010901ULL, 0x0909F909F909F909ULL, 0x0909F909F90909F9ULL, 0x0909F909F9090909ULL,
    0x0909F90901F90101ULL, 0x0909F9090101F901ULL, 0x0909F90901010109ULL, 0x0909F90901010901ULL,
    0x0909F90901090101ULL, 0x0909F90909F9F9F9ULL, 0x0909F90909F9F909ULL, 0x0909F90909F909F9ULL,
    0x0909F90909F90909ULL, 0x0909F90909010101ULL, 0x0909F9090909F9F9ULL, 0x0909F9090909F909ULL,
    0x0909F909090909F9ULL, 0x0909F90909090909ULL, 0x090901F9F9010901ULL, 0x090901F9F9090101ULL,
    0x090901F901F9F901ULL, 0x090901F901F901F9ULL, 0x090901F90101F9F9ULL, 0x090901F9010101F9ULL,
    0x090901F901010101ULL, 0x090901F9010109F9ULL, 0x090901F901010909ULL, 0x090901F90109F901ULL,
    0x090901F901090101ULL, 0x090901F901090109ULL, 0x090901F9010909F9ULL, 0x090901F901090901ULL,
    0x090901F909F90101ULL, 0x09090101F9F90109ULL, 0x09090101F9F90901ULL, 0x09090101F901F9F9ULL,
    0x09090101F901F909ULL, 0x09090101F9010101ULL, 0x09090101F90109F9ULL, 0x09090101F9090109ULL,
    0x09090101F9090901ULL, 0x0909010101F9F909ULL, 0x0909010101F90101ULL, 0x090901010101F901ULL,
    0x09090101010101F9ULL, 0x0909010101010101ULL, 0x0909010101010109ULL, 0x0909010101010901ULL,
    0x0909010101090101ULL, 0x0909010101090909ULL, 0x0909010109F9F901ULL, 0x0909010109F901F9ULL,
    0x0909010109F90101ULL, 0x0909010109F90109ULL, 0x0909010109F90901ULL, 0x090901010901F909ULL,
    0x0909010109010101ULL, 0x09090101090109F9ULL, 0x09090109F9F90101ULL, 0x09090109F901F901ULL,
    0x09090109F9010109ULL, 0x09090109F9010909ULL, 0x09090109F909F901ULL, 0x09090109F9090101ULL,
    0x0909010901F901F9ULL, 0x0909010901F90109ULL, 0x0909010901F90909ULL, 0x090901090101F909ULL,
    0x0909010901010101ULL, 0x0909010901010109ULL, 0x09090109010109F9ULL, 0x090901090109F9F9ULL,
    0x090901090109F909ULL, 0x0909010909F90109ULL, 0x090901090901F9F9ULL, 0x0909010909010101ULL,
    0x0909010909010109ULL, 0x0909010909010901ULL, 0x090901090909F901ULL, 0x09090109090901F9ULL,
    0x0909010909090109ULL, 0x090909F9F9F9F9F9ULL, 0x090909F9F9F9F909ULL, 0x090909F9F9F909F9ULL,
    0x090909F9F9F90909ULL, 0x090909F9F909F9F9ULL, 0x090909F9F909F909ULL, 0x090909F9F90909F9ULL,
    0x090909F9F9090909ULL, 0x090909F90101F901ULL, 0x090909F9010101F9ULL, 0x090909F901010109ULL,
    0x090909F901010901ULL, 0x090909F909F9F9F9ULL, 0x090909F909F9F909ULL, 0x090909F909F909F9ULL,
    0x090909F909F90909ULL, 0x090909F909010101ULL, 0x090909F90909F9F9ULL, 0x090909F90909F909ULL,
    0x090909F9090909F9ULL, 0x090909F909090909ULL, 0x09090901F9F90101ULL, 0x09090901F90101F9ULL,
    0x09090901F9010901ULL, 0x09090901F909F901ULL, 0x09090901F9090101ULL, 0x0909090101F9F901ULL,
    0x090909010101F9F9ULL, 0x0909090101010101ULL, 0x0909090101010909ULL, 0x090909010109F901ULL,
    0x0909090101090109ULL, 0x0909090101090901ULL, 0x090909010901F9F9ULL, 0x0909090109010109ULL,
    0x09090909F9F9F9F9ULL, 0x09090909F9F9F909ULL, 0x09090909F9F909F9ULL, 0x09090909F9F90909ULL,
    0x09090909F909F9F9ULL, 0x09090909F909F909ULL, 0x09090909F90909F9ULL, 0x09090909F9090909ULL,
    0x090909090101F901ULL, 0x09090909010101F9ULL, 0x0909090901010109ULL, 0x0909090909F9F9F9ULL,
    0x0909090909F9F909ULL, 0x0909090909F909F9ULL, 0x0909090909F90909ULL, 0x0909090909010101ULL,
    0x090909090909F9F9ULL, 0x090909090909F909ULL, 0x09090909090909F9ULL, 0x0909090909090909ULL,
};

// sr4-iq1-lane-unpack: IQ1_M variant, byte j is 8*grid_j - 1
// (the delta8 = -1 case).
__device__ inline constexpr std::uint64_t kDeviceIq1mGridBytesMinus[2048] = {
    0xF7F7F7F7F7F7F7F7ULL, 0xF7F7F7F7F7F7F707ULL, 0xF7F7F7F7F7F7FFFFULL, 0xF7F7F7F7F7F707F7ULL,
    0xF7F7F7F7F7F70707ULL, 0xF7F7F7F7F7FFF7FFULL, 0xF7F7F7F7F7FFFFFFULL, 0xF7F7F7F7F707F7F7ULL,
    0xF7F7F7F7F707F707ULL, 0xF7F7F7F7F70707F7ULL, 0xF7F7F7F7F7070707ULL, 0xF7F7F7F7FFF7FFFFULL,
    0xF7F7F7F7FFFFF7FFULL, 0xF7F7F7F7FFFFFFF7ULL, 0xF7F7F7F7FFFFFF07ULL, 0xF7F7F7F7FF07FFFFULL,
    0xF7F7F7F707F7F7F7ULL, 0xF7F7F7F707F7F707ULL, 0xF7F7F7F707F707F7ULL, 0xF7F7F7F707F70707ULL,
    0xF7F7F7F707FFFFFFULL, 0xF7F7F7F70707F7F7ULL, 0xF7F7F7F70707F707ULL, 0xF7F7F7F7070707F7ULL,
    0xF7F7F7F707070707ULL, 0xF7F7F7FFF7F7FFF7ULL, 0xF7F7F7FFF7F7FFFFULL, 0xF7F7F7FFF7FFF7FFULL,
    0xF7F7F7FFF7FFFFF7ULL, 0xF7F7F7FFF7FFFF07ULL, 0xF7F7F7FFF7FF07FFULL, 0xF7F7F7FFF7FF0707ULL,
    0xF7F7F7FFF707FFFFULL, 0xF7F7F7FFFFF7F7FFULL, 0xF7F7F7FFFFF7FF07ULL, 0xF7F7F7FFFFF707FFULL,
    0xF7F7F7FFFFFFF707ULL, 0xF7F7F7FFFFFFFFFFULL, 0xF7F7F7FFFFFF0707ULL, 0xF7F7F7FFFF07F7FFULL,
    0xF7F7F7FFFF07FFF7ULL, 0xF7F7F7FFFF07FF07ULL, 0xF7F7F7FFFF0707F7ULL, 0xF7F7F7FF07F7FFFFULL,
    0xF7F7F7FF07FFF7FFULL, 0xF7F7F7FF07FFFFF7ULL, 0xF7F7F7FF07FFFF07ULL, 0xF7F7F7FF0707FFFFULL,
    0xF7F7F707F7F7F7F7ULL, 0xF7F7F707F7F7F707ULL, 0xF7F7F707F7F707F7ULL, 0xF7F7F707F7F70707ULL,
    0xF7F7F707F7FFFFFFULL, 0xF7F7F707F707F7F7ULL, 0xF7F7F707F707F707ULL, 0xF7F7F707F70707F7ULL,
    0xF7F7F707F7070707ULL, 0xF7F7F707FFF7FFFFULL, 0xF7F7F707FFFFF7FFULL, 0xF7F7F707FFFF07FFULL,
    0xF7F7F707FF07FFF7ULL, 0xF7F7F707FF0707FFULL, 0xF7F7F70707F7F7F7ULL, 0xF7F7F70707F7F707ULL,
    0xF7F7F70707F707F7ULL, 0xF7F7F70707F70707ULL, 0xF7F7F70707FFF7FFULL, 0xF7F7F70707FFFFFFULL,
    0xF7F7F70707FF07FFULL, 0xF7F7F7070707F7F7ULL, 0xF7F7F7070707F707ULL, 0xF7F7F707070707F7ULL,
    0xF7F7F70707070707ULL, 0xF7F7FFF7F7FFF7FFULL, 0xF7F7FFF7F7FFFFF7ULL, 0xF7F7FFF7F7FFFF07ULL,
    0xF7F7FFF7F707FFFFULL, 0xF7F7FFF7FFF7F7FFULL, 0xF7F7FFF7FFF707FFULL, 0xF7F7FFF7FFFFFFFFULL,
    0xF7F7FFF7FFFF0707ULL, 0xF7F7FFF7FF07FFF7ULL, 0xF7F7FFF7FF07FFFFULL, 0xF7F7FFF707FFF7FFULL,
    0xF7F7FFF707FF07FFULL, 0xF7F7FFF70707FFFFULL, 0xF7F7FFFFF7F7F7FFULL, 0xF7F7FFFFF7F7FFF7ULL,
    0xF7F7FFFFF7F7FFFFULL, 0xF7F7FFFFF7F7FF07ULL, 0xF7F7FFFFF7FFFFFFULL, 0xF7F7FFFFF7FF07F7ULL,
    0xF7F7FFFFF7FF0707ULL, 0xF7F7FFFFF70707FFULL, 0xF7F7FFFFFFF7F7F7ULL, 0xF7F7FFFFFFF7FFFFULL,
    0xF7F7FFFFFFF70707ULL, 0xF7F7FFFFFFFFF7F7ULL, 0xF7F7FFFFFFFFF7FFULL, 0xF7F7FFFFFFFFFFF7ULL,
    0xF7F7FFFFFFFFFFFFULL, 0xF7F7FFFFFFFFFF07ULL, 0xF7F7FFFFFFFF07FFULL, 0xF7F7FFFFFF07F7F7ULL,
    0xF7F7FFFFFF07F707ULL, 0xF7F7FFFFFF07FFFFULL, 0xF7F7FFFFFF0707F7ULL, 0xF7F7FFFFFF070707ULL,
    0xF7F7FFFF07F7F7FFULL, 0xF7F7FFFF07FFF7FFULL, 0xF7F7FFFF07FFFFFFULL, 0xF7F7FFFF07FF07F7ULL,
    0xF7F7FFFF07FF0707ULL, 0xF7F7FFFF0707F7FFULL, 0xF7F7FFFF0707FFF7ULL, 0xF7F7FFFF0707FFFFULL,
    0xF7F7FFFF0707FF07ULL, 0xF7F7FFFF070707FFULL, 0xF7F7FF07F7FFFFF7ULL, 0xF7F7FF07F7FF07FFULL,
    0xF7F7FF07FFF7F7FFULL, 0xF7F7FF07FFF7FFF7ULL, 0xF7F7FF07FFFFF7F7ULL, 0xF7F7FF07FFFFF707ULL,
    0xF7F7FF07FFFFFFFFULL, 0xF7F7FF07FFFF07F7ULL, 0xF7F7FF07FF07F7F7ULL, 0xF7F7FF07FF07F7FFULL,
    0xF7F7FF07FF07FF07ULL, 0xF7F7FF07FF0707FFULL, 0xF7F7FF0707F7FFFFULL, 0xF7F7FF0707FFF7FFULL,
    0xF7F7FF0707FFFFF7ULL, 0xF7F7FF0707FF07FFULL, 0xF7F707F7F7F7F7F7ULL, 0xF7F707F7F7F7F707ULL,
    0xF7F707F7F7F707F7ULL, 0xF7F707F7F7F70707ULL, 0xF7F707F7F7FFFFFFULL, 0xF7F707F7F707F7F7ULL,
    0xF7F707F7F707F707ULL, 0xF7F707F7F70707F7ULL, 0xF7F707F7F7070707ULL, 0xF7F707F7FFF7FFFFULL,
    0xF7F707F7FFFFF7FFULL, 0xF7F707F7FFFFFF07ULL, 0xF7F707F7FF07FFFFULL, 0xF7F707F707F7F7F7ULL,
    0xF7F707F707F7F707ULL, 0xF7F707F707F707F7ULL, 0xF7F707F707F70707ULL, 0xF7F707F707FFFFFFULL,
    0xF7F707F70707F7F7ULL, 0xF7F707F70707F707ULL, 0xF7F707F7070707F7ULL, 0xF7F707F707070707ULL,
    0xF7F707FFF7F7FFFFULL, 0xF7F707FFF7FFF7FFULL, 0xF7F707FFF7FFFFF7ULL, 0xF7F707FFF7FF07FFULL,
    0xF7F707FFF707FFF7ULL, 0xF7F707FFF707FFFFULL, 0xF7F707FFFFF7F7FFULL, 0xF7F707FFFFFFF7F7ULL,
    0xF7F707FFFFFFF7FFULL, 0xF7F707FFFFFFFFFFULL, 0xF7F707FFFF07F7FFULL, 0xF7F707FFFF07FFF7ULL,
    0xF7F707FFFF0707FFULL, 0xF7F707FF07FFF7FFULL, 0xF7F707FF07FFFFF7ULL, 0xF7F707FF07FFFF07ULL,
    0xF7F707FF07FF07FFULL, 0xF7F707FF0707FFFFULL, 0xF7F70707F7F7F7F7ULL, 0xF7F70707F7F7F707ULL,
    0xF7F70707F7F707F7ULL, 0xF7F70707F7F70707ULL, 0xF7F70707F7FFFFFFULL, 0xF7F70707F707F7F7ULL,
    0xF7F70707F707F707ULL, 0xF7F70707F70707F7ULL, 0xF7F70707F7070707ULL, 0xF7F70707FFF7FFFFULL,
    0xF7F70707FFFFF7FFULL, 0xF7F70707FFFF07FFULL, 0xF7F70707FF07F7FFULL, 0xF7F70707FF07FFFFULL,
    0xF7F7070707F7F7F7ULL, 0xF7F7070707F7F707ULL, 0xF7F7070707F7FFFFULL, 0xF7F7070707F707F7ULL,
    0xF7F7070707F70707ULL, 0xF7F7070707FFFFFFULL, 0xF7F707070707F7F7ULL, 0xF7F707070707F707ULL,
    0xF7F70707070707F7ULL, 0xF7F7070707070707ULL, 0xF7FFF7F7F7FFF7F7ULL, 0xF7FFF7F7F7FFF7FFULL,
    0xF7FFF7F7F7FFFFF7ULL, 0xF7FFF7F7F7FF07FFULL, 0xF7FFF7F7F707FFF7ULL, 0xF7FFF7F7F707FFFFULL,
    0xF7FFF7F7FFF7F7FFULL, 0xF7FFF7F7FFF7FFF7ULL, 0xF7FFF7F7FFFFF7F7ULL, 0xF7FFF7F7FFFFFFFFULL,
    0xF7FFF7F7FFFF07F7ULL, 0xF7FFF7F7FF07F7FFULL, 0xF7FFF7F7FF07FFF7ULL, 0xF7FFF7F7FF07FFFFULL,
    0xF7FFF7F7FF0707FFULL, 0xF7FFF7F707FFF7FFULL, 0xF7FFF7F707FFFFF7ULL, 0xF7FFF7F707FFFF07ULL,
    0xF7FFF7F70707F7FFULL, 0xF7FFF7F70707FFFFULL, 0xF7FFF7FFF7F7F7FFULL, 0xF7FFF7FFF7F7FFF7ULL,
    0xF7FFF7FFF7F7FF07ULL, 0xF7FFF7FFF7F707FFULL, 0xF7FFF7FFF7FFF7F7ULL, 0xF7FFF7FFF7FFF707ULL,
    0xF7FFF7FFF7FFFFFFULL, 0xF7FFF7FFF7FF07F7ULL, 0xF7FFF7FFF707F7FFULL, 0xF7FFF7FFF707FFF7ULL,
    0xF7FFF7FFF70707FFULL, 0xF7FFF7FFFFF7FFFFULL, 0xF7FFF7FFFFF70707ULL, 0xF7FFF7FFFFFFF7F7ULL,
    0xF7FFF7FFFFFFF7FFULL, 0xF7FFF7FFFFFFF707ULL, 0xF7FFF7FFFFFFFFF7ULL, 0xF7FFF7FFFFFFFFFFULL,
    0xF7FFF7FFFFFFFF07ULL, 0xF7FFF7FFFFFF07FFULL, 0xF7FFF7FFFF07F7F7ULL, 0xF7FFF7FFFF07FFFFULL,
    0xF7FFF7FF07F7FFF7ULL, 0xF7FFF7FF07FFF707ULL, 0xF7FFF7FF07FFFFFFULL, 0xF7FFF7FF0707F7FFULL,
    0xF7FFF7FF0707FFF7ULL, 0xF7FFF707F7FFF7FFULL, 0xF7FFF707F7FFFFF7ULL, 0xF7FFF707F7FFFF07ULL,
    0xF7FFF707F707FFFFULL, 0xF7FFF707FFF7F7F7ULL, 0xF7FFF707FFF7FF07ULL, 0xF7FFF707FFF707FFULL,
    0xF7FFF707FFFFF707ULL, 0xF7FFF707FFFFFFFFULL, 0xF7FFF707FFFF07F7ULL, 0xF7FFF707FFFF0707ULL,
    0xF7FFF707FF07FFF7ULL, 0xF7FFF707FF07FF07ULL, 0xF7FFF70707F7FFFFULL, 0xF7FFF70707FFF7FFULL,
    0xF7FFF70707FFFFF7ULL, 0xF7FFF70707FFFF07ULL, 0xF7FFF7070707FFFFULL, 0xF7FFFFF7F7F7F7FFULL,
    0xF7FFFFF7F7F7FF07ULL, 0xF7FFFFF7F7F707FFULL, 0xF7FFFFF7F7FFFFF7ULL, 0xF7FFFFF7F7FFFFFFULL,
    0xF7FFFFF7F7FF07F7ULL, 0xF7FFFFF7F7FF07FFULL, 0xF7FFFFF7F707F7FFULL, 0xF7FFFFF7F707FF07ULL,
    0xF7FFFFF7FFF7F7FFULL, 0xF7FFFFF7FFF7FFFFULL, 0xF7FFFFF7FFF7FF07ULL, 0xF7FFFFF7FFF707F7ULL,
    0xF7FFFFF7FFF70707ULL, 0xF7FFFFF7FFFFF7FFULL, 0xF7FFFFF7FFFFFFF7ULL, 0xF7FFFFF7FFFFFFFFULL,
    0xF7FFFFF7FFFFFF07ULL, 0xF7FFFFF7FFFF07FFULL, 0xF7FFFFF7FF07F707ULL, 0xF7FFFFF7FF07FFFFULL,
    0xF7FFFFF7FF0707F7ULL, 0xF7FFFFF707F7FFF7ULL, 0xF7FFFFF707F707FFULL, 0xF7FFFFF707FFF7F7ULL,
    0xF7FFFFF707FFFFF7ULL, 0xF7FFFFF707FFFFFFULL, 0xF7FFFFF707FF07F7ULL, 0xF7FFFFF707FF07FFULL,
    0xF7FFFFF707FF0707ULL, 0xF7FFFFF70707F7FFULL, 0xF7FFFFF70707FFF7ULL, 0xF7FFFFF70707FFFFULL,
    0xF7FFFFF7070707FFULL, 0xF7FFFFFFF7F7F707ULL, 0xF7FFFFFFF7F7FFFFULL, 0xF7FFFFFFF7F70707ULL,
    0xF7FFFFFFF7FFF7FFULL, 0xF7FFFFFFF7FFFFF7ULL, 0xF7FFFFFFF7FFFFFFULL, 0xF7FFFFFFF7FFFF07ULL,
    0xF7FFFFFFF7FF07FFULL, 0xF7FFFFFFF707F7F7ULL, 0xF7FFFFFFF707F707ULL, 0xF7FFFFFFF707FFFFULL,
    0xF7FFFFFFF70707F7ULL, 0xF7FFFFFFF7070707ULL, 0xF7FFFFFFFFF7F7FFULL, 0xF7FFFFFFFFF7FFF7ULL,
    0xF7FFFFFFFFF7FFFFULL, 0xF7FFFFFFFFF7FF07ULL, 0xF7FFFFFFFFFFF7FFULL, 0xF7FFFFFFFFFFF707ULL,
    0xF7FFFFFFFFFFFFF7ULL, 0xF7FFFFFFFFFFFFFFULL, 0xF7FFFFFFFFFFFF07ULL, 0xF7FFFFFFFFFF07FFULL,
    0xF7FFFFFFFFFF0707ULL, 0xF7FFFFFFFF07F7FFULL, 0xF7FFFFFFFF07FFF7ULL, 0xF7FFFFFFFF07FFFFULL,
    0xF7FFFFFFFF07FF07ULL, 0xF7FFFFFFFF0707FFULL, 0xF7FFFFFF07F7F7F7ULL, 0xF7FFFFFF07F7F707ULL,
    0xF7FFFFFF07F7FFF7ULL, 0xF7FFFFFF07F7FFFFULL, 0xF7FFFFFF07F707F7ULL, 0xF7FFFFFF07F70707ULL,
    0xF7FFFFFF07FFF7F7ULL, 0xF7FFFFFF07FFF7FFULL, 0xF7FFFFFF07FFFFF7ULL, 0xF7FFFFFF07FFFFFFULL,
    0xF7FFFFFF07FFFF07ULL, 0xF7FFFFFF07FF07FFULL, 0xF7FFFFFF07FF0707ULL, 0xF7FFFFFF0707F7F7ULL,
    0xF7FFFFFF0707F707ULL, 0xF7FFFFFF0707FFFFULL, 0xF7FFFF07F7F7F7FFULL, 0xF7FFFF07F7F7FFF7ULL,
    0xF7FFFF07F7F7FFFFULL, 0xF7FFFF07F7F7FF07ULL, 0xF7FFFF07F7FFFFFFULL, 0xF7FFFF07F7FFFF07ULL,
    0xF7FFFF07F7FF07F7ULL, 0xF7FFFF07F7FF0707ULL, 0xF7FFFF07F707F7FFULL, 0xF7FFFF07F707FF07ULL,
    0xF7FFFF07FFF7F7F7ULL, 0xF7FFFF07FFF7F707ULL, 0xF7FFFF07FFF7FFF7ULL, 0xF7FFFF07FFF7FFFFULL,
    0xF7FFFF07FFF707F7ULL, 0xF7FFFF07FFF70707ULL, 0xF7FFFF07FFFFF7FFULL, 0xF7FFFF07FFFFFFFFULL,
    0xF7FFFF07FFFFFF07ULL, 0xF7FFFF07FFFF07F7ULL, 0xF7FFFF07FFFF07FFULL, 0xF7FFFF07FF07F7FFULL,
    0xF7FFFF07FF07FFF7ULL, 0xF7FFFF07FF07FFFFULL, 0xF7FFFF07FF0707F7ULL, 0xF7FFFF07FF0707FFULL,
    0xF7FFFF07FF070707ULL, 0xF7FFFF0707F7FF07ULL, 0xF7FFFF0707F70707ULL, 0xF7FFFF0707FFF707ULL,
    0xF7FFFF0707FFFFFFULL, 0xF7FFFF070707FFF7ULL, 0xF7FFFF07070707FFULL, 0xF7FF07F7F7FFF7FFULL,
    0xF7FF07F7F7FFFF07ULL, 0xF7FF07F7F707FFFFULL, 0xF7FF07F7FFF7F7FFULL, 0xF7FF07F7FFF7FFF7ULL,
    0xF7FF07F7FFF7FF07ULL, 0xF7FF07F7FFF707FFULL, 0xF7FF07F7FFFFF7F7ULL, 0xF7FF07F7FFFFFFFFULL,
    0xF7FF07F7FFFF07F7ULL, 0xF7FF07F7FFFF0707ULL, 0xF7FF07F7FF07F7F7ULL, 0xF7FF07F7FF07F7FFULL,
    0xF7FF07F7FF07FFF7ULL, 0xF7FF07F7FF07FF07ULL, 0xF7FF07F7FF0707FFULL, 0xF7FF07F707F7FFFFULL,
    0xF7FF07F707FFF7FFULL, 0xF7FF07F707FFFFF7ULL, 0xF7FF07F70707FFFFULL, 0xF7FF07FFF7FFF7F7ULL,
    0xF7FF07FFF7FFF707ULL, 0xF7FF07FFF7FFFFFFULL, 0xF7FF07FFF7FF0707ULL, 0xF7FF07FFF707F7FFULL,
    0xF7FF07FFF707FFFFULL, 0xF7FF07FFFFF7F707ULL, 0xF7FF07FFFFF7FFF7ULL, 0xF7FF07FFFFF7FFFFULL,
    0xF7FF07FFFFF707F7ULL, 0xF7FF07FFFFFFF7FFULL, 0xF7FF07FFFFFFFFF7ULL, 0xF7FF07FFFFFFFFFFULL,
    0xF7FF07FFFFFFFF07ULL, 0xF7FF07FFFFFF07FFULL, 0xF7FF07FFFFFF0707ULL, 0xF7FF07FFFF07F7F7ULL,
    0xF7FF07FFFF07FFFFULL, 0xF7FF07FFFF070707ULL, 0xF7FF07FF07F707FFULL, 0xF7FF07FF07FFF7FFULL,
    0xF7FF07FF07FFF707ULL, 0xF7FF07FF07FFFFFFULL, 0xF7FF07FF07FF07F7ULL, 0xF7FF07FF0707F7FFULL,
    0xF7FF07FF0707FF07ULL, 0xF7FF07FF070707FFULL, 0xF7FF0707F7F707FFULL, 0xF7FF0707F7FFFF07ULL,
    0xF7FF0707F707FFF7ULL, 0xF7FF0707F707FF07ULL, 0xF7FF0707FFF7FFF7ULL, 0xF7FF0707FFF7FF07ULL,
    0xF7FF0707FFF707FFULL, 0xF7FF0707FFFFF7F7ULL, 0xF7FF0707FFFFF707ULL, 0xF7FF0707FFFFFFFFULL,
    0xF7FF0707FFFF07F7ULL, 0xF7FF0707FF07F7FFULL, 0xF7FF0707FF07FF07ULL, 0xF7FF0707FF0707FFULL,
    0xF7FF070707F7FFFFULL, 0xF7FF070707FFF7FFULL, 0xF7FF070707FFFF07ULL, 0xF7FF070707FF0707ULL,
    0xF707F7F7F7F7F7F7ULL, 0xF707F7F7F7F7F707ULL, 0xF707F7F7F7F707F7ULL, 0xF707F7F7F7F70707ULL,
    0xF707F7F7F7FFFFFFULL, 0xF707F7F7F707F7F7ULL, 0xF707F7F7F707F707ULL, 0xF707F7F7F707FFFFULL,
    0xF707F7F7F70707F7ULL, 0xF707F7F7F7070707ULL, 0xF707F7F7FFF7FFFFULL, 0xF707F7F7FFFFF7FFULL,
    0xF707F7F7FFFF07FFULL, 0xF707F7F7FF07F7FFULL, 0xF707F7F7FF07FFFFULL, 0xF707F7F707F7F7F7ULL,
    0xF707F7F707F7F707ULL, 0xF707F7F707F707F7ULL, 0xF707F7F707F70707ULL, 0xF707F7F707FFFFFFULL,
    0xF707F7F70707F7F7ULL, 0xF707F7F70707F707ULL, 0xF707F7F70707FFFFULL, 0xF707F7F7070707F7ULL,
    0xF707F7F707070707ULL, 0xF707F7FFF7F7FFFFULL, 0xF707F7FFF7FFF7FFULL, 0xF707F7FFF7FFFFF7ULL,
    0xF707F7FFF7FF07FFULL, 0xF707F7FFF707FFFFULL, 0xF707F7FFFFF7F707ULL, 0xF707F7FFFFF7FFF7ULL,
    0xF707F7FFFFF707FFULL, 0xF707F7FFFFFFFFFFULL, 0xF707F7FFFFFF07F7ULL, 0xF707F7FFFFFF0707ULL,
    0xF707F7FFFF07F7FFULL, 0xF707F7FFFF07FFF7ULL, 0xF707F7FFFF07FFFFULL, 0xF707F7FFFF07FF07ULL,
    0xF707F7FF07F7FFFFULL, 0xF707F7FF07FFF7F7ULL, 0xF707F7FF07FFFF07ULL, 0xF707F7FF07FF07FFULL,
    0xF707F7FF0707FFFFULL, 0xF707F707F7F7F7FFULL, 0xF707F707F7F707F7ULL, 0xF707F707F7F70707ULL,
    0xF707F707F7FFF7FFULL, 0xF707F707F7FFFFFFULL, 0xF707F707F707F7F7ULL, 0xF707F707F707F707ULL,
    0xF707F707F70707F7ULL, 0xF707F707F7070707ULL, 0xF707F707FFF7FFFFULL, 0xF707F707FFFFF7FFULL,
    0xF707F707FFFFFF07ULL, 0xF707F707FFFF07FFULL, 0xF707F707FF07FFFFULL, 0xF707F70707F7F7FFULL,
    0xF707F70707F707F7ULL, 0xF707F70707F70707ULL, 0xF707F70707FFF7FFULL, 0xF707F70707FFFFFFULL,
    0xF707F7070707F7F7ULL, 0xF707F7070707F707ULL, 0xF707F707070707F7ULL, 0xF707F70707070707ULL,
    0xF707FFF7F7F7FFFFULL, 0xF707FFF7F7FFFFF7ULL, 0xF707FFF7F7FFFF07ULL, 0xF707FFF7F7FF07FFULL,
    0xF707FFF7F707FFFFULL, 0xF707FFF7FFF7FFF7ULL, 0xF707FFF7FFF7FFFFULL, 0xF707FFF7FFF7FF07ULL,
    0xF707FFF7FFF707FFULL, 0xF707FFF7FFFFF707ULL, 0xF707FFF7FFFFFFFFULL, 0xF707FFF7FFFF07F7ULL,
    0xF707FFF7FFFF0707ULL, 0xF707FFF7FF07FF07ULL, 0xF707FFF707F7FFFFULL, 0xF707FFF707FFF7FFULL,
    0xF707FFF707FFFFF7ULL, 0xF707FFF707FF07FFULL, 0xF707FFF70707F7FFULL, 0xF707FFF70707FFFFULL,
    0xF707FFFFF7F707FFULL, 0xF707FFFFF7FFFFFFULL, 0xF707FFFFF707F7FFULL, 0xF707FFFFF70707FFULL,
    0xF707FFFFFFF7F7F7ULL, 0xF707FFFFFFF7FFFFULL, 0xF707FFFFFFF707F7ULL, 0xF707FFFFFFFFF7FFULL,
    0xF707FFFFFFFFFFF7ULL, 0xF707FFFFFFFFFFFFULL, 0xF707FFFFFFFF07FFULL, 0xF707FFFFFF07F707ULL,
    0xF707FFFFFF07FFFFULL, 0xF707FFFFFF0707F7ULL, 0xF707FFFF07F707FFULL, 0xF707FFFF07FFF7F7ULL,
    0xF707FFFF07FFFFF7ULL, 0xF707FFFF07FFFFFFULL, 0xF707FFFF07FF07F7ULL, 0xF707FFFF07FF0707ULL,
    0xF707FFFF0707F7FFULL, 0xF707FFFF0707FFF7ULL, 0xF707FFFF0707FF07ULL, 0xF707FFFF070707FFULL,
    0xF707FF07F7F7FFFFULL, 0xF707FF07F7FFF7F7ULL, 0xF707FF07F7FFF707ULL, 0xF707FF07F7FF07FFULL,
    0xF707FF07F707FFFFULL, 0xF707FF07FFF7F7FFULL, 0xF707FF07FFF707FFULL, 0xF707FF07FFFFFFFFULL,
    0xF707FF07FF07F7F7ULL, 0xF707FF07FF07F7FFULL, 0xF707FF07FF0707FFULL, 0xF707FF0707F7FFF7ULL,
    0xF707FF0707F7FF07ULL, 0xF707FF0707FFF7F7ULL, 0xF707FF0707FF0707ULL, 0xF70707F7F7F7F7F7ULL,
    0xF70707F7F7F7F707ULL, 0xF70707F7F7F707F7ULL, 0xF70707F7F7F70707ULL, 0xF70707F7F7FFFFFFULL,
    0xF70707F7F707F7F7ULL, 0xF70707F7F707F707ULL, 0xF70707F7F70707F7ULL, 0xF70707F7F7070707ULL,
    0xF70707F7FFF7FFFFULL, 0xF70707F7FFFFF7FFULL, 0xF70707F7FFFFFFF7ULL, 0xF70707F7FF07FFFFULL,
    0xF70707F707F7F7F7ULL, 0xF70707F707F7F707ULL, 0xF70707F707F707F7ULL, 0xF70707F707F70707ULL,
    0xF70707F70707F7F7ULL, 0xF70707F70707F707ULL, 0xF70707F7070707F7ULL, 0xF70707F707070707ULL,
    0xF70707FFF7F707FFULL, 0xF70707FFF7FFF7FFULL, 0xF70707FFF7FFFFF7ULL, 0xF70707FFF7FF07FFULL,
    0xF70707FFF707FFFFULL, 0xF70707FFFFF7FF07ULL, 0xF70707FFFFF707FFULL, 0xF70707FFFFFFF707ULL,
    0xF70707FFFFFFFFFFULL, 0xF70707FFFF07F7FFULL, 0xF70707FFFF07FFF7ULL, 0xF70707FFFF07FF07ULL,
    0xF70707FFFF0707FFULL, 0xF70707FF07F7FFFFULL, 0xF70707FF07FFF7F7ULL, 0xF70707FF07FFFF07ULL,
    0xF70707FF07FF07FFULL, 0xF70707FF0707FFF7ULL, 0xF70707FF0707FFFFULL, 0xF7070707F7F7F7F7ULL,
    0xF7070707F7F7F707ULL, 0xF7070707F7F707F7ULL, 0xF7070707F7F70707ULL, 0xF7070707F707F7F7ULL,
    0xF7070707F707F707ULL, 0xF7070707F70707F7ULL, 0xF7070707F7070707ULL, 0xF7070707FFF7FFFFULL,
    0xF7070707FFFFF7FFULL, 0xF7070707FFFFFF07ULL, 0xF7070707FFFF07FFULL, 0xF7070707FF07FFFFULL,
    0xF707070707F7F7F7ULL, 0xF707070707F7F707ULL, 0xF707070707F707F7ULL, 0xF707070707F70707ULL,
    0xF707070707FFFFFFULL, 0xF70707070707F7F7ULL, 0xF70707070707F707ULL, 0xF7070707070707F7ULL,
    0xF707070707070707ULL, 0xFFF7F7F7F7F7FFFFULL, 0xFFF7F7F7F7FFF7FFULL, 0xFFF7F7F7F7FFFF07ULL,
    0xFFF7F7F7F707FFFFULL, 0xFFF7F7F7FFF707FFULL, 0xFFF7F7F7FFFFF707ULL, 0xFFF7F7F7FFFFFFFFULL,
    0xFFF7F7F7FFFF07F7ULL, 0xFFF7F7F7FFFF0707ULL, 0xFFF7F7F7FF07F7FFULL, 0xFFF7F7F7FF07FFF7ULL,
    0xFFF7F7F7FF07FF07ULL, 0xFFF7F7F707FFFFF7ULL, 0xFFF7F7F707FF07FFULL, 0xFFF7F7F70707F7FFULL,
    0xFFF7F7F70707FF07ULL, 0xFFF7F7FFF7F7F7F7ULL, 0xFFF7F7FFF7F7F7FFULL, 0xFFF7F7FFF7F7FFF7ULL,
    0xFFF7F7FFF7F7FF07ULL, 0xFFF7F7FFF7F707FFULL, 0xFFF7F7FFF7FFF707ULL, 0xFFF7F7FFF7FFFFFFULL,
    0xFFF7F7FFF7FFFF07ULL, 0xFFF7F7FFF7FF07F7ULL, 0xFFF7F7FFF7FF0707ULL, 0xFFF7F7FFF707F7FFULL,
    0xFFF7F7FFF707FF07ULL, 0xFFF7F7FFF70707FFULL, 0xFFF7F7FFFFF7FFFFULL, 0xFFF7F7FFFFF707F7ULL,
    0xFFF7F7FFFFF70707ULL, 0xFFF7F7FFFFFFF7FFULL, 0xFFF7F7FFFFFFFFF7ULL, 0xFFF7F7FFFFFFFFFFULL,
    0xFFF7F7FFFFFFFF07ULL, 0xFFF7F7FFFFFF07FFULL, 0xFFF7F7FFFFFF0707ULL, 0xFFF7F7FFFF07FFFFULL,
    0xFFF7F7FFFF0707F7ULL, 0xFFF7F7FFFF070707ULL, 0xFFF7F7FF07F7F7FFULL, 0xFFF7F7FF07F7FFF7ULL,
    0xFFF7F7FF07F7FF07ULL, 0xFFF7F7FF07FFF7F7ULL, 0xFFF7F7FF07FFF707ULL, 0xFFF7F7FF07FFFFFFULL,
    0xFFF7F7FF0707F7F7ULL, 0xFFF7F7FF0707F7FFULL, 0xFFF7F7FF0707F707ULL, 0xFFF7F707F7F7FFFFULL,
    0xFFF7F707F7FFF7FFULL, 0xFFF7F707F7FFFFF7ULL, 0xFFF7F707F7FFFF07ULL, 0xFFF7F707F707FFFFULL,
    0xFFF7F707FFF7F7FFULL, 0xFFF7F707FFFFF707ULL, 0xFFF7F707FFFFFFFFULL, 0xFFF7F707FFFF0707ULL,
    0xFFF7F707FF07FFF7ULL, 0xFFF7F707FF0707FFULL, 0xFFF7F70707F707FFULL, 0xFFF7F70707FFFFF7ULL,
    0xFFF7F7070707FFFFULL, 0xFFF7FFF7F7F7F7FFULL, 0xFFF7FFF7F7FFFFFFULL, 0xFFF7FFF7F7FF07FFULL,
    0xFFF7FFF7F70707FFULL, 0xFFF7FFF7FFF7FFFFULL, 0xFFF7FFF7FFF707F7ULL, 0xFFF7FFF7FFF70707ULL,
    0xFFF7FFF7FFFFF7FFULL, 0xFFF7FFF7FFFFFFF7ULL, 0xFFF7FFF7FFFFFFFFULL, 0xFFF7FFF7FFFFFF07ULL,
    0xFFF7FFF7FF07F7FFULL, 0xFFF7FFF7FF07F707ULL, 0xFFF7FFF7FF07FFFFULL, 0xFFF7FFF7FF0707F7ULL,
    0xFFF7FFF7FF070707ULL, 0xFFF7FFF707F7F7FFULL, 0xFFF7FFF707F7FF07ULL, 0xFFF7FFF707F707FFULL,
    0xFFF7FFF707FFF7F7ULL, 0xFFF7FFF707FFF707ULL, 0xFFF7FFF707FFFFFFULL, 0xFFF7FFF70707F7F7ULL,
    0xFFF7FFF70707F7FFULL, 0xFFF7FFF7070707FFULL, 0xFFF7FFFFF7F7F7FFULL, 0xFFF7FFFFF7F7F707ULL,
    0xFFF7FFFFF7F7FFFFULL, 0xFFF7FFFFF7F70707ULL, 0xFFF7FFFFF7FFF7FFULL, 0xFFF7FFFFF7FFFFF7ULL,
    0xFFF7FFFFF7FFFFFFULL, 0xFFF7FFFFF7FFFF07ULL, 0xFFF7FFFFF7FF07FFULL, 0xFFF7FFFFF707F7F7ULL,
    0xFFF7FFFFF707FFFFULL, 0xFFF7FFFFF7070707ULL, 0xFFF7FFFFFFF7F7FFULL, 0xFFF7FFFFFFF7FFF7ULL,
    0xFFF7FFFFFFF7FFFFULL, 0xFFF7FFFFFFF7FF07ULL, 0xFFF7FFFFFFF707FFULL, 0xFFF7FFFFFFFFF7F7ULL,
    0xFFF7FFFFFFFFF7FFULL, 0xFFF7FFFFFFFFFFF7ULL, 0xFFF7FFFFFFFFFFFFULL, 0xFFF7FFFFFFFFFF07ULL,
    0xFFF7FFFFFFFF07F7ULL, 0xFFF7FFFFFFFF07FFULL, 0xFFF7FFFFFF07F7FFULL, 0xFFF7FFFFFF07FFF7ULL,
    0xFFF7FFFFFF07FFFFULL, 0xFFF7FFFFFF07FF07ULL, 0xFFF7FFFFFF0707FFULL, 0xFFF7FFFF07F7F707ULL,
    0xFFF7FFFF07F7FFF7ULL, 0xFFF7FFFF07F7FFFFULL, 0xFFF7FFFF07F707F7ULL, 0xFFF7FFFF07FFF7FFULL,
    0xFFF7FFFF07FFFFF7ULL, 0xFFF7FFFF07FFFFFFULL, 0xFFF7FFFF07FFFF07ULL, 0xFFF7FFFF07FF07FFULL,
    0xFFF7FFFF07FF0707ULL, 0xFFF7FFFF0707FFFFULL, 0xFFF7FFFF070707F7ULL, 0xFFF7FFFF07070707ULL,
    0xFFF7FF07F7F7F7FFULL, 0xFFF7FF07F7F7FFFFULL, 0xFFF7FF07F7F707FFULL, 0xFFF7FF07F7FFFFF7ULL,
    0xFFF7FF07F7FFFFFFULL, 0xFFF7FF07F7FF07F7ULL, 0xFFF7FF07F7FF0707ULL, 0xFFF7FF07F707F7FFULL,
    0xFFF7FF07F707FFF7ULL, 0xFFF7FF07F70707FFULL, 0xFFF7FF07FFF7F7F7ULL, 0xFFF7FF07FFF7F707ULL,
    0xFFF7FF07FFF7FFFFULL, 0xFFF7FF07FFF707F7ULL, 0xFFF7FF07FFFFF7F7ULL, 0xFFF7FF07FFFFF7FFULL,
    0xFFF7FF07FFFFF707ULL, 0xFFF7FF07FFFFFFFFULL, 0xFFF7FF07FFFFFF07ULL, 0xFFF7FF07FFFF07FFULL,
    0xFFF7FF07FF07F707ULL, 0xFFF7FF07FF07FFFFULL, 0xFFF7FF07FF0707F7ULL, 0xFFF7FF0707F7F7FFULL,
    0xFFF7FF0707F7FFFFULL, 0xFFF7FF0707F70707ULL, 0xFFF7FF0707FFFFF7ULL, 0xFFF7FF0707FFFFFFULL,
    0xFFF7FF070707F7FFULL, 0xFFF7FF070707FFF7ULL, 0xFFF7FF070707FF07ULL, 0xFFF707F7F7F7FFFFULL,
    0xFFF707F7F7FFF7FFULL, 0xFFF707F7F7FFFFFFULL, 0xFFF707F7F7FF0707ULL, 0xFFF707F7F707FFFFULL,
    0xFFF707F7FFF7F707ULL, 0xFFF707F7FFF707FFULL, 0xFFF707F7FFFFF7F7ULL, 0xFFF707F7FFFFFFFFULL,
    0xFFF707F7FFFF07F7ULL, 0xFFF707F7FF07F7FFULL, 0xFFF707F7FF07FFF7ULL, 0xFFF707F7FF07FF07ULL,
    0xFFF707F7FF0707FFULL, 0xFFF707F707F7FFFFULL, 0xFFF707F707FFF7FFULL, 0xFFF707F707FFFFF7ULL,
    0xFFF707F707FFFF07ULL, 0xFFF707F707FF07FFULL, 0xFFF707F70707FFFFULL, 0xFFF707FFF7F7F7FFULL,
    0xFFF707FFF7F7FFFFULL, 0xFFF707FFF7F7FF07ULL, 0xFFF707FFF7F70707ULL, 0xFFF707FFF7FFF7F7ULL,
    0xFFF707FFF7FFFFF7ULL, 0xFFF707FFF7FFFFFFULL, 0xFFF707FFF7FF07F7ULL, 0xFFF707FFF707F7FFULL,
    0xFFF707FFF707FFF7ULL, 0xFFF707FFF707FF07ULL, 0xFFF707FFFFF7F7F7ULL, 0xFFF707FFFFF7FFFFULL,
    0xFFF707FFFFF70707ULL, 0xFFF707FFFFFFF7FFULL, 0xFFF707FFFFFFF707ULL, 0xFFF707FFFFFFFFF7ULL,
    0xFFF707FFFFFFFFFFULL, 0xFFF707FFFFFFFF07ULL, 0xFFF707FFFFFF07FFULL, 0xFFF707FFFF07F7F7ULL,
    0xFFF707FFFF07F707ULL, 0xFFF707FFFF07FFFFULL, 0xFFF707FFFF07FF07ULL, 0xFFF707FFFF070707ULL,
    0xFFF707FF07F7FF07ULL, 0xFFF707FF07F707FFULL, 0xFFF707FF07FFF707ULL, 0xFFF707FF07FFFFFFULL,
    0xFFF707FF07FFFF07ULL, 0xFFF707FF07FF07F7ULL, 0xFFF707FF0707F7FFULL, 0xFFF707FF0707FFF7ULL,
    0xFFF707FF0707FF07ULL, 0xFFF707FF070707FFULL, 0xFFF70707F7FFFF07ULL, 0xFFF70707FFF7FFF7ULL,
    0xFFF70707FFF7FF07ULL, 0xFFF70707FFF707FFULL, 0xFFF70707FFFFFFFFULL, 0xFFF70707FFFF07F7ULL,
    0xFFF70707FFFF0707ULL, 0xFFF70707FF07FFF7ULL, 0xFFF70707FF0707FFULL, 0xFFF7070707FFFFF7ULL,
    0xFFF707070707FFFFULL, 0xFFFFF7F7F7F7F7FFULL, 0xFFFFF7F7F7F7FFF7ULL, 0xFFFFF7F7F7F7FFFFULL,
    0xFFFFF7F7F7F7FF07ULL, 0xFFFFF7F7F7F707FFULL, 0xFFFFF7F7F7FFF707ULL, 0xFFFFF7F7F7FFFFFFULL,
    0xFFFFF7F7F7FF0707ULL, 0xFFFFF7F7F707F7FFULL, 0xFFFFF7F7F707FFF7ULL, 0xFFFFF7F7F70707FFULL,
    0xFFFFF7F7FFF7F7F7ULL, 0xFFFFF7F7FFF7FFFFULL, 0xFFFFF7F7FFF707F7ULL, 0xFFFFF7F7FFFFF7FFULL,
    0xFFFFF7F7FFFFFFF7ULL, 0xFFFFF7F7FFFFFFFFULL, 0xFFFFF7F7FFFFFF07ULL, 0xFFFFF7F7FFFF07FFULL,
    0xFFFFF7F7FF07FFFFULL, 0xFFFFF7F7FF0707F7ULL, 0xFFFFF7F707F7FF07ULL, 0xFFFFF7F707F707FFULL,
    0xFFFFF7F707FFFFFFULL, 0xFFFFF7F707FF07F7ULL, 0xFFFFF7F70707F7F7ULL, 0xFFFFF7F70707F7FFULL,
    0xFFFFF7F70707FF07ULL, 0xFFFFF7F7070707FFULL, 0xFFFFF7FFF7F7FFFFULL, 0xFFFFF7FFF7F707F7ULL,
    0xFFFFF7FFF7F707FFULL, 0xFFFFF7FFF7F70707ULL, 0xFFFFF7FFF7FFF7FFULL, 0xFFFFF7FFF7FFFFF7ULL,
    0xFFFFF7FFF7FFFFFFULL, 0xFFFFF7FFF7FFFF07ULL, 0xFFFFF7FFF7FF07F7ULL, 0xFFFFF7FFF7FF07FFULL,
    0xFFFFF7FFF707F7F7ULL, 0xFFFFF7FFF707FFFFULL, 0xFFFFF7FFF707FF07ULL, 0xFFFFF7FFF70707F7ULL,
    0xFFFFF7FFF7070707ULL, 0xFFFFF7FFFFF7F7FFULL, 0xFFFFF7FFFFF7FFF7ULL, 0xFFFFF7FFFFF7FFFFULL,
    0xFFFFF7FFFFF7FF07ULL, 0xFFFFF7FFFFF707FFULL, 0xFFFFF7FFFFFFF7F7ULL, 0xFFFFF7FFFFFFF7FFULL,
    0xFFFFF7FFFFFFF707ULL, 0xFFFFF7FFFFFFFFF7ULL, 0xFFFFF7FFFFFFFFFFULL, 0xFFFFF7FFFFFFFF07ULL,
    0xFFFFF7FFFFFF07F7ULL, 0xFFFFF7FFFFFF07FFULL, 0xFFFFF7FFFFFF0707ULL, 0xFFFFF7FFFF07F7FFULL,
    0xFFFFF7FFFF07FFF7ULL, 0xFFFFF7FFFF07FFFFULL, 0xFFFFF7FFFF07FF07ULL, 0xFFFFF7FFFF0707FFULL,
    0xFFFFF7FF07F7F707ULL, 0xFFFFF7FF07F7FFFFULL, 0xFFFFF7FF07FFF7FFULL, 0xFFFFF7FF07FFFFF7ULL,
    0xFFFFF7FF07FFFFFFULL, 0xFFFFF7FF07FFFF07ULL, 0xFFFFF7FF07FF07FFULL, 0xFFFFF7FF0707F7F7ULL,
    0xFFFFF7FF0707FFFFULL, 0xFFFFF7FF07070707ULL, 0xFFFFF707F7F7F7FFULL, 0xFFFFF707F7F7FF07ULL,
    0xFFFFF707F7FFF707ULL, 0xFFFFF707F7FFFFFFULL, 0xFFFFF707F7FF0707ULL, 0xFFFFF707F707F7FFULL,
    0xFFFFF707F707FFF7ULL, 0xFFFFF707FFF7F707ULL, 0xFFFFF707FFF7FFFFULL, 0xFFFFF707FFF70707ULL,
    0xFFFFF707FFFFF7FFULL, 0xFFFFF707FFFFFFF7ULL, 0xFFFFF707FFFFFFFFULL, 0xFFFFF707FFFFFF07ULL,
    0xFFFFF707FFFF07FFULL, 0xFFFFF707FF07F707ULL, 0xFFFFF707FF07FFFFULL, 0xFFFFF70707F7FFFFULL,
    0xFFFFF70707FFF7F7ULL, 0xFFFFF70707FFF707ULL, 0xFFFFF70707FFFFFFULL, 0xFFFFF70707FF07FFULL,
    0xFFFFF70707FF0707ULL, 0xFFFFF7070707FFF7ULL, 0xFFFFFFF7F7F7FFF7ULL, 0xFFFFFFF7F7F7FFFFULL,
    0xFFFFFFF7F7FFF7FFULL, 0xFFFFFFF7F7FFFFF7ULL, 0xFFFFFFF7F7FFFFFFULL, 0xFFFFFFF7F7FFFF07ULL,
    0xFFFFFFF7F7FF07F7ULL, 0xFFFFFFF7F7FF07FFULL, 0xFFFFFFF7F707F7FFULL, 0xFFFFFFF7F707FFFFULL,
    0xFFFFFFF7F70707F7ULL, 0xFFFFFFF7F7070707ULL, 0xFFFFFFF7FFF7F7FFULL, 0xFFFFFFF7FFF7FFF7ULL,
    0xFFFFFFF7FFF7FFFFULL, 0xFFFFFFF7FFF7FF07ULL, 0xFFFFFFF7FFF707FFULL, 0xFFFFFFF7FFF70707ULL,
    0xFFFFFFF7FFFFF7F7ULL, 0xFFFFFFF7FFFFF7FFULL, 0xFFFFFFF7FFFFFFF7ULL, 0xFFFFFFF7FFFFFFFFULL,
    0xFFFFFFF7FFFFFF07ULL, 0xFFFFFFF7FFFF07F7ULL, 0xFFFFFFF7FFFF07FFULL, 0xFFFFFFF7FFFF0707ULL,
    0xFFFFFFF7FF07F7FFULL, 0xFFFFFFF7FF07F707ULL, 0xFFFFFFF7FF07FFF7ULL, 0xFFFFFFF7FF07FFFFULL,
    0xFFFFFFF7FF07FF07ULL, 0xFFFFFFF7FF0707FFULL, 0xFFFFFFF707F7F7F7ULL, 0xFFFFFFF707F707F7ULL,
    0xFFFFFFF707F70707ULL, 0xFFFFFFF707FFF7FFULL, 0xFFFFFFF707FFFFF7ULL, 0xFFFFFFF707FFFFFFULL,
    0xFFFFFFF707FFFF07ULL, 0xFFFFFFF707FF07FFULL, 0xFFFFFFF70707F7FFULL, 0xFFFFFFF70707FFF7ULL,
    0xFFFFFFF70707FFFFULL, 0xFFFFFFF707070707ULL, 0xFFFFFFFFF7F7F7FFULL, 0xFFFFFFFFF7F7F707ULL,
    0xFFFFFFFFF7F7FFF7ULL, 0xFFFFFFFFF7F7FFFFULL, 0xFFFFFFFFF7F7FF07ULL, 0xFFFFFFFFF7F707FFULL,
    0xFFFFFFFFF7FFF7F7ULL, 0xFFFFFFFFF7FFF7FFULL, 0xFFFFFFFFF7FFF707ULL, 0xFFFFFFFFF7FFFFF7ULL,
    0xFFFFFFFFF7FFFFFFULL, 0xFFFFFFFFF7FFFF07ULL, 0xFFFFFFFFF7FF07FFULL, 0xFFFFFFFFF7FF0707ULL,
    0xFFFFFFFFF707F7FFULL, 0xFFFFFFFFF707FFF7ULL, 0xFFFFFFFFF707FFFFULL, 0xFFFFFFFFF707FF07ULL,
    0xFFFFFFFFF70707FFULL, 0xFFFFFFFFFFF7F7F7ULL, 0xFFFFFFFFFFF7F7FFULL, 0xFFFFFFFFFFF7F707ULL,
    0xFFFFFFFFFFF7FFF7ULL, 0xFFFFFFFFFFF7FFFFULL, 0xFFFFFFFFFFF7FF07ULL, 0xFFFFFFFFFFF707F7ULL,
    0xFFFFFFFFFFF707FFULL, 0xFFFFFFFFFFFFF7F7ULL, 0xFFFFFFFFFFFFF7FFULL, 0xFFFFFFFFFFFFF707ULL,
    0xFFFFFFFFFFFFFFF7ULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFF07ULL, 0xFFFFFFFFFFFF07F7ULL,
    0xFFFFFFFFFFFF07FFULL, 0xFFFFFFFFFFFF0707ULL, 0xFFFFFFFFFF07F7F7ULL, 0xFFFFFFFFFF07F7FFULL,
    0xFFFFFFFFFF07FFF7ULL, 0xFFFFFFFFFF07FFFFULL, 0xFFFFFFFFFF07FF07ULL, 0xFFFFFFFFFF0707F7ULL,
    0xFFFFFFFFFF0707FFULL, 0xFFFFFFFFFF070707ULL, 0xFFFFFFFF07F7F7FFULL, 0xFFFFFFFF07F7FFF7ULL,
    0xFFFFFFFF07F7FFFFULL, 0xFFFFFFFF07F707FFULL, 0xFFFFFFFF07F70707ULL, 0xFFFFFFFF07FFF7F7ULL,
    0xFFFFFFFF07FFF7FFULL, 0xFFFFFFFF07FFFFF7ULL, 0xFFFFFFFF07FFFFFFULL, 0xFFFFFFFF07FFFF07ULL,
    0xFFFFFFFF07FF07F7ULL, 0xFFFFFFFF07FF07FFULL, 0xFFFFFFFF0707F7FFULL, 0xFFFFFFFF0707FFF7ULL,
    0xFFFFFFFF0707FFFFULL, 0xFFFFFFFF0707FF07ULL, 0xFFFFFFFF070707FFULL, 0xFFFFFF07F7F7F7F7ULL,
    0xFFFFFF07F7F7F7FFULL, 0xFFFFFF07F7F7F707ULL, 0xFFFFFF07F7F7FFF7ULL, 0xFFFFFF07F7F7FF07ULL,
    0xFFFFFF07F7F707F7ULL, 0xFFFFFF07F7F707FFULL, 0xFFFFFF07F7FFF7FFULL, 0xFFFFFF07F7FFFFF7ULL,
    0xFFFFFF07F7FFFFFFULL, 0xFFFFFF07F7FF07F7ULL, 0xFFFFFF07F7FF07FFULL, 0xFFFFFF07F707F7F7ULL,
    0xFFFFFF07F707F7FFULL, 0xFFFFFF07F707F707ULL, 0xFFFFFF07F707FFF7ULL, 0xFFFFFF07F707FFFFULL,
    0xFFFFFF07F707FF07ULL, 0xFFFFFF07F70707F7ULL, 0xFFFFFF07F70707FFULL, 0xFFFFFF07FFF7F7FFULL,
    0xFFFFFF07FFF7FFFFULL, 0xFFFFFF07FFF7FF07ULL, 0xFFFFFF07FFF707F7ULL, 0xFFFFFF07FFF707FFULL,
    0xFFFFFF07FFF70707ULL, 0xFFFFFF07FFFFF7F7ULL, 0xFFFFFF07FFFFF7FFULL, 0xFFFFFF07FFFFF707ULL,
    0xFFFFFF07FFFFFFF7ULL, 0xFFFFFF07FFFFFFFFULL, 0xFFFFFF07FFFFFF07ULL, 0xFFFFFF07FFFF07F7ULL,
    0xFFFFFF07FFFF07FFULL, 0xFFFFFF07FFFF0707ULL, 0xFFFFFF07FF07F7FFULL, 0xFFFFFF07FF07FFF7ULL,
    0xFFFFFF07FF07FFFFULL, 0xFFFFFF07FF0707FFULL, 0xFFFFFF0707F7F707ULL, 0xFFFFFF0707F7FFFFULL,
    0xFFFFFF0707F7FF07ULL, 0xFFFFFF0707F707F7ULL, 0xFFFFFF0707F707FFULL, 0xFFFFFF0707F70707ULL,
    0xFFFFFF0707FFF7FFULL, 0xFFFFFF0707FFFFFFULL, 0xFFFFFF0707FF0707ULL, 0xFFFFFF070707F707ULL,
    0xFFFFFF070707FFFFULL, 0xFFFFFF070707FF07ULL, 0xFFFFFF07070707F7ULL, 0xFFFFFF07070707FFULL,
    0xFFFF07F7F7F7FFF7ULL, 0xFFFF07F7F7F7FFFFULL, 0xFFFF07F7F7F7FF07ULL, 0xFFFF07F7F7F707FFULL,
    0xFFFF07F7F7FFF7F7ULL, 0xFFFF07F7F7FFFFFFULL, 0xFFFF07F7F7FF07F7ULL, 0xFFFF07F7F707F7FFULL,
    0xFFFF07F7F7070707ULL, 0xFFFF07F7FFF7FFFFULL, 0xFFFF07F7FFF707F7ULL, 0xFFFF07F7FFF70707ULL,
    0xFFFF07F7FFFFF7FFULL, 0xFFFF07F7FFFFFFF7ULL, 0xFFFF07F7FFFFFFFFULL, 0xFFFF07F7FFFFFF07ULL,
    0xFFFF07F7FFFF07F7ULL, 0xFFFF07F7FFFF07FFULL, 0xFFFF07F7FF07F7F7ULL, 0xFFFF07F7FF07F707ULL,
    0xFFFF07F7FF07FFF7ULL, 0xFFFF07F7FF07FFFFULL, 0xFFFF07F707F7F707ULL, 0xFFFF07F707F707FFULL,
    0xFFFF07F707FFF7F7ULL, 0xFFFF07F707FFF707ULL, 0xFFFF07F707FFFFFFULL, 0xFFFF07F707FF07F7ULL,
    0xFFFF07F70707F7FFULL, 0xFFFF07F7070707FFULL, 0xFFFF07FFF7F7F7FFULL, 0xFFFF07FFF7F7F707ULL,
    0xFFFF07FFF7F7FFFFULL, 0xFFFF07FFF7F70707ULL, 0xFFFF07FFF7FFF7FFULL, 0xFFFF07FFF7FFFFF7ULL,
    0xFFFF07FFF7FFFFFFULL, 0xFFFF07FFF7FFFF07ULL, 0xFFFF07FFF7FF07FFULL, 0xFFFF07FFF707FFFFULL,
    0xFFFF07FFFFF7F7FFULL, 0xFFFF07FFFFF7FFF7ULL, 0xFFFF07FFFFF7FFFFULL, 0xFFFF07FFFFF7FF07ULL,
    0xFFFF07FFFFF707FFULL, 0xFFFF07FFFFFFF7F7ULL, 0xFFFF07FFFFFFF7FFULL, 0xFFFF07FFFFFFF707ULL,
    0xFFFF07FFFFFFFFF7ULL, 0xFFFF07FFFFFFFFFFULL, 0xFFFF07FFFFFFFF07ULL, 0xFFFF07FFFFFF07F7ULL,
    0xFFFF07FFFFFF07FFULL, 0xFFFF07FFFFFF0707ULL, 0xFFFF07FFFF07F7FFULL, 0xFFFF07FFFF07FFF7ULL,
    0xFFFF07FFFF07FFFFULL, 0xFFFF07FFFF07FF07ULL, 0xFFFF07FFFF0707FFULL, 0xFFFF07FF07F7F7FFULL,
    0xFFFF07FF07F7FFFFULL, 0xFFFF07FF07F707FFULL, 0xFFFF07FF07FFF7FFULL, 0xFFFF07FF07FFFFF7ULL,
    0xFFFF07FF07FFFFFFULL, 0xFFFF07FF07FFFF07ULL, 0xFFFF07FF07FF07F7ULL, 0xFFFF07FF07FF07FFULL,
    0xFFFF07FF0707FFFFULL, 0xFFFF0707F7F7FFF7ULL, 0xFFFF0707F7F707F7ULL, 0xFFFF0707F7FFFFFFULL,
    0xFFFF0707F7FF0707ULL, 0xFFFF0707F707F7F7ULL, 0xFFFF0707F707FFFFULL, 0xFFFF0707F707FF07ULL,
    0xFFFF0707F70707FFULL, 0xFFFF0707FFF7FFFFULL, 0xFFFF0707FFF707F7ULL, 0xFFFF0707FFF707FFULL,
    0xFFFF0707FFFFF7FFULL, 0xFFFF0707FFFFFFFFULL, 0xFFFF0707FFFFFF07ULL, 0xFFFF0707FFFF07F7ULL,
    0xFFFF0707FFFF07FFULL, 0xFFFF0707FF07F707ULL, 0xFFFF0707FF07FFFFULL, 0xFFFF0707FF0707F7ULL,
    0xFFFF0707FF070707ULL, 0xFFFF070707F7F7FFULL, 0xFFFF070707F70707ULL, 0xFFFF070707FFF707ULL,
    0xFFFF070707FFFFFFULL, 0xFFFF070707FFFF07ULL, 0xFFFF070707FF07F7ULL, 0xFFFF070707FF0707ULL,
    0xFFFF07070707F7FFULL, 0xFF07F7F7F7F7FFFFULL, 0xFF07F7F7F7FFFFF7ULL, 0xFF07F7F7F7FFFF07ULL,
    0xFF07F7F7F7FF07FFULL, 0xFF07F7F7F707FFFFULL, 0xFF07F7F7FFF7FFF7ULL, 0xFF07F7F7FFFFF7F7ULL,
    0xFF07F7F7FFFFFFFFULL, 0xFF07F7F7FFFFFF07ULL, 0xFF07F7F7FFFF07F7ULL, 0xFF07F7F7FFFF0707ULL,
    0xFF07F7F7FF07F7FFULL, 0xFF07F7F7FF07FFF7ULL, 0xFF07F7F7FF07FF07ULL, 0xFF07F7F7FF0707FFULL,
    0xFF07F7F707F7F7FFULL, 0xFF07F7F707FFFF07ULL, 0xFF07F7F70707FFFFULL, 0xFF07F7FFF7F7F7FFULL,
    0xFF07F7FFF7F7FFF7ULL, 0xFF07F7FFF7F7FF07ULL, 0xFF07F7FFF7F707FFULL, 0xFF07F7FFF7FFF707ULL,
    0xFF07F7FFF7FFFFFFULL, 0xFF07F7FFF707F7FFULL, 0xFF07F7FFF707F707ULL, 0xFF07F7FFF707FF07ULL,
    0xFF07F7FFF70707FFULL, 0xFF07F7FFFFF7FFFFULL, 0xFF07F7FFFFF707FFULL, 0xFF07F7FFFFFFF7FFULL,
    0xFF07F7FFFFFFFFFFULL, 0xFF07F7FFFFFFFF07ULL, 0xFF07F7FFFFFF07FFULL, 0xFF07F7FFFF07FFFFULL,
    0xFF07F7FFFF07FF07ULL, 0xFF07F7FFFF070707ULL, 0xFF07F7FF07F7FFF7ULL, 0xFF07F7FF07F70707ULL,
    0xFF07F7FF07FFF707ULL, 0xFF07F7FF07FFFFFFULL, 0xFF07F7FF0707F7FFULL, 0xFF07F7FF0707FF07ULL,
    0xFF07F7FF070707FFULL, 0xFF07F707F7FFF7FFULL, 0xFF07F707F7FFFF07ULL, 0xFF07F707F7FF07FFULL,
    0xFF07F707FFF7F7F7ULL, 0xFF07F707FFF7F7FFULL, 0xFF07F707FFF7FF07ULL, 0xFF07F707FFFFFFFFULL,
    0xFF07F707FFFFFF07ULL, 0xFF07F707FFFF07F7ULL, 0xFF07F707FF07F7F7ULL, 0xFF07F70707F7FFFFULL,
    0xFF07F70707FFF7FFULL, 0xFF07F70707FFFF07ULL, 0xFF07F7070707FFFFULL, 0xFF07FFF7F7FFF7FFULL,
    0xFF07FFF7F7FFF707ULL, 0xFF07FFF7F7FFFFFFULL, 0xFF07FFF7F7FFFF07ULL, 0xFF07FFF7F7FF0707ULL,
    0xFF07FFF7F707F7FFULL, 0xFF07FFF7F707FF07ULL, 0xFF07FFF7F70707FFULL, 0xFF07FFF7FFF7F7F7ULL,
    0xFF07FFF7FFF7F707ULL, 0xFF07FFF7FFF7FFFFULL, 0xFF07FFF7FFF707F7ULL, 0xFF07FFF7FFF70707ULL,
    0xFF07FFF7FFFFF7FFULL, 0xFF07FFF7FFFFFFF7ULL, 0xFF07FFF7FFFFFFFFULL, 0xFF07FFF7FFFFFF07ULL,
    0xFF07FFF7FFFF07FFULL, 0xFF07FFF7FFFF0707ULL, 0xFF07FFF7FF07F7F7ULL, 0xFF07FFF7FF07F707ULL,
    0xFF07FFF7FF07FFFFULL, 0xFF07FFF707F7FFF7ULL, 0xFF07FFF707F7FFFFULL, 0xFF07FFF707F707FFULL,
    0xFF07FFF707FFF7F7ULL, 0xFF07FFF707FFF707ULL, 0xFF07FFF707FFFFF7ULL, 0xFF07FFF707FFFFFFULL,
    0xFF07FFF707FFFF07ULL, 0xFF07FFF707FF07F7ULL, 0xFF07FFF707FF0707ULL, 0xFF07FFF70707F7FFULL,
    0xFF07FFF70707FFF7ULL, 0xFF07FFF7070707FFULL, 0xFF07FFFFF7F7FFFFULL, 0xFF07FFFFF7F707F7ULL,
    0xFF07FFFFF7F70707ULL, 0xFF07FFFFF7FFF7FFULL, 0xFF07FFFFF7FFFFFFULL, 0xFF07FFFFF7FFFF07ULL,
    0xFF07FFFFF7FF07FFULL, 0xFF07FFFFFFF7FFF7ULL, 0xFF07FFFFFFF7FFFFULL, 0xFF07FFFFFFF7FF07ULL,
    0xFF07FFFFFFF707FFULL, 0xFF07FFFFFFFFF7F7ULL, 0xFF07FFFFFFFFF7FFULL, 0xFF07FFFFFFFFFFF7ULL,
    0xFF07FFFFFFFFFFFFULL, 0xFF07FFFFFFFFFF07ULL, 0xFF07FFFFFFFF07FFULL, 0xFF07FFFFFF07F7FFULL,
    0xFF07FFFFFF07FFF7ULL, 0xFF07FFFFFF07FFFFULL, 0xFF07FFFFFF07FF07ULL, 0xFF07FFFFFF0707FFULL,
    0xFF07FFFF07F7FF07ULL, 0xFF07FFFF07F707FFULL, 0xFF07FFFF07F70707ULL, 0xFF07FFFF07FFF7FFULL,
    0xFF07FFFF07FFFFFFULL, 0xFF07FFFF07FFFF07ULL, 0xFF07FFFF07FF07FFULL, 0xFF07FFFF07FF0707ULL,
    0xFF07FFFF0707F707ULL, 0xFF07FFFF0707FFFFULL, 0xFF07FFFF0707FF07ULL, 0xFF07FFFF070707F7ULL,
    0xFF07FF07F7F7F707ULL, 0xFF07FF07F7F707FFULL, 0xFF07FF07F7FFFFFFULL, 0xFF07FF07F707F7F7ULL,
    0xFF07FF07F707FF07ULL, 0xFF07FF07F70707F7ULL, 0xFF07FF07F70707FFULL, 0xFF07FF07FFF7F7F7ULL,
    0xFF07FF07FFF7FFFFULL, 0xFF07FF07FFF707F7ULL, 0xFF07FF07FFF70707ULL, 0xFF07FF07FFFFF7FFULL,
    0xFF07FF07FFFFFFF7ULL, 0xFF07FF07FFFFFFFFULL, 0xFF07FF07FFFFFF07ULL, 0xFF07FF07FFFF07F7ULL,
    0xFF07FF07FFFF0707ULL, 0xFF07FF07FF07F7F7ULL, 0xFF07FF07FF07FFFFULL, 0xFF07FF07FF0707F7ULL,
    0xFF07FF0707F7F7F7ULL, 0xFF07FF0707F7F707ULL, 0xFF07FF0707F7FFFFULL, 0xFF07FF0707F70707ULL,
    0xFF07FF0707FFFFF7ULL, 0xFF07FF0707FFFF07ULL, 0xFF07FF0707FF07F7ULL, 0xFF07FF0707FF07FFULL,
    0xFF07FF070707F7F7ULL, 0xFF07FF070707FFF7ULL, 0xFF07FF070707FF07ULL, 0xFF07FF0707070707ULL,
    0xFF0707F7F7FFFF07ULL, 0xFF0707F7F7FF07FFULL, 0xFF0707F7F707FFFFULL, 0xFF0707F7FFF7F7FFULL,
    0xFF0707F7FFFFF707ULL, 0xFF0707F7FFFFFFFFULL, 0xFF0707F7FFFF0707ULL, 0xFF0707F7FF07F7FFULL,
    0xFF0707F7FF0707FFULL, 0xFF0707F707F7FFFFULL, 0xFF0707F707FFF7FFULL, 0xFF0707F707FF07F7ULL,
    0xFF0707F70707FF07ULL, 0xFF0707FFF7F7F7FFULL, 0xFF0707FFF7F7FFF7ULL, 0xFF0707FFF7FFF7F7ULL,
    0xFF0707FFF7FFFFFFULL, 0xFF0707FFF707F7FFULL, 0xFF0707FFF707FFF7ULL, 0xFF0707FFF707FF07ULL,
    0xFF0707FFF70707FFULL, 0xFF0707FFFFF7F7F7ULL, 0xFF0707FFFFF7F7FFULL, 0xFF0707FFFFF7FFFFULL,
    0xFF0707FFFFF7FF07ULL, 0xFF0707FFFFF707F7ULL, 0xFF0707FFFFFFF7FFULL, 0xFF0707FFFFFFFFF7ULL,
    0xFF0707FFFFFFFFFFULL, 0xFF0707FFFFFFFF07ULL, 0xFF0707FFFFFF07FFULL, 0xFF0707FFFF07F7F7ULL,
    0xFF0707FFFF07FFFFULL, 0xFF0707FFFF070707ULL, 0xFF0707FF07F7F707ULL, 0xFF0707FF07F7FFF7ULL,
    0xFF0707FF07F70707ULL, 0xFF0707FF07FFFFFFULL, 0xFF0707FF0707F7FFULL, 0xFF0707FF0707FFF7ULL,
    0xFF0707FF0707FFFFULL, 0xFF0707FF070707FFULL, 0xFF070707F7FFF7FFULL, 0xFF070707F7FFFF07ULL,
    0xFF070707F7FF07F7ULL, 0xFF070707FFF7F7FFULL, 0xFF070707FFF7FFF7ULL, 0xFF070707FFF707FFULL,
    0xFF070707FFFFF7F7ULL, 0xFF070707FFFFFFFFULL, 0xFF070707FFFF07F7ULL, 0xFF070707FFFF0707ULL,
    0xFF070707FF07FFF7ULL, 0xFF070707FF07FFFFULL, 0xFF070707FF0707FFULL, 0xFF07070707F7FF07ULL,
    0xFF07070707FFFFF7ULL, 0xFF07070707FF07F7ULL, 0xFF07070707FF0707ULL, 0xFF0707070707FF07ULL,
    0x07F7F7F7F7F7F7F7ULL, 0x07F7F7F7F7F7F707ULL, 0x07F7F7F7F7F707F7ULL, 0x07F7F7F7F7F70707ULL,
    0x07F7F7F7F707F7F7ULL, 0x07F7F7F7F707F707ULL, 0x07F7F7F7F70707F7ULL, 0x07F7F7F7F7070707ULL,
    0x07F7F7F7FFF7FFFFULL, 0x07F7F7F7FFFFF7F7ULL, 0x07F7F7F7FFFFF7FFULL, 0x07F7F7F7FFFFFFF7ULL,
    0x07F7F7F7FFFFFF07ULL, 0x07F7F7F7FFFF07FFULL, 0x07F7F7F7FF07FFFFULL, 0x07F7F7F707F7F7F7ULL,
    0x07F7F7F707F7F707ULL, 0x07F7F7F707F707F7ULL, 0x07F7F7F707F70707ULL, 0x07F7F7F707FFFFFFULL,
    0x07F7F7F70707F7F7ULL, 0x07F7F7F70707F707ULL, 0x07F7F7F7070707F7ULL, 0x07F7F7F707070707ULL,
    0x07F7F7FFF7F7FFFFULL, 0x07F7F7FFF7FFF7FFULL, 0x07F7F7FFF7FFFFF7ULL, 0x07F7F7FFF7FFFF07ULL,
    0x07F7F7FFF7FF07FFULL, 0x07F7F7FFF707FFFFULL, 0x07F7F7FFFFF7F7FFULL, 0x07F7F7FFFFF7FFF7ULL,
    0x07F7F7FFFFF707FFULL, 0x07F7F7FFFFFFF7F7ULL, 0x07F7F7FFFFFFF707ULL, 0x07F7F7FFFFFFFFFFULL,
    0x07F7F7FFFFFFFF07ULL, 0x07F7F7FFFFFF07F7ULL, 0x07F7F7FFFFFF07FFULL, 0x07F7F7FFFF07FFF7ULL,
    0x07F7F7FFFF07FF07ULL, 0x07F7F7FFFF0707FFULL, 0x07F7F7FF07F7FFFFULL, 0x07F7F7FF07F707FFULL,
    0x07F7F7FF07FFFFF7ULL, 0x07F7F7FF07FFFF07ULL, 0x07F7F7FF07FF07FFULL, 0x07F7F7FF0707FFFFULL,
    0x07F7F707F7F7F7F7ULL, 0x07F7F707F7F7F707ULL, 0x07F7F707F7F707F7ULL, 0x07F7F707F7F70707ULL,
    0x07F7F707F7FFFFFFULL, 0x07F7F707F707F7F7ULL, 0x07F7F707F707F707ULL, 0x07F7F707F70707F7ULL,
    0x07F7F707F7070707ULL, 0x07F7F707FFFFF7FFULL, 0x07F7F707FFFFFFF7ULL, 0x07F7F707FFFF07FFULL,
    0x07F7F707FF07FFFFULL, 0x07F7F70707F7F7F7ULL, 0x07F7F70707F7F707ULL, 0x07F7F70707F707F7ULL,
    0x07F7F70707F70707ULL, 0x07F7F70707FFFFFFULL, 0x07F7F7070707F7F7ULL, 0x07F7F7070707F707ULL,
    0x07F7F707070707F7ULL, 0x07F7F70707070707ULL, 0x07F7FFF7F7FFFFF7ULL, 0x07F7FFF7F7FF07FFULL,
    0x07F7FFF7FFF7F7FFULL, 0x07F7FFF7FFF7FFF7ULL, 0x07F7FFF7FFFFF7FFULL, 0x07F7FFF7FFFFFFFFULL,
    0x07F7FFF7FFFF0707ULL, 0x07F7FFF7FF07F7FFULL, 0x07F7FFF7FF07FFF7ULL, 0x07F7FFF7FF0707FFULL,
    0x07F7FFF707FFFFF7ULL, 0x07F7FFF707FF07FFULL, 0x07F7FFFFF7F7F7FFULL, 0x07F7FFFFF7F707FFULL,
    0x07F7FFFFF7FFF707ULL, 0x07F7FFFFF7FFFFFFULL, 0x07F7FFFFF7FF0707ULL, 0x07F7FFFFF707FF07ULL,
    0x07F7FFFFF70707FFULL, 0x07F7FFFFFFF7F7F7ULL, 0x07F7FFFFFFF7F7FFULL, 0x07F7FFFFFFF7FFFFULL,
    0x07F7FFFFFFF707F7ULL, 0x07F7FFFFFFFFF7FFULL, 0x07F7FFFFFFFFFFF7ULL, 0x07F7FFFFFFFFFFFFULL,
    0x07F7FFFFFFFFFF07ULL, 0x07F7FFFFFFFF07FFULL, 0x07F7FFFFFFFF0707ULL, 0x07F7FFFFFF07FFFFULL,
    0x07F7FFFFFF07FF07ULL, 0x07F7FFFFFF0707F7ULL, 0x07F7FFFFFF070707ULL, 0x07F7FFFF07F7F7FFULL,
    0x07F7FFFF07F7FFF7ULL, 0x07F7FFFF07F7FF07ULL, 0x07F7FFFF07F707FFULL, 0x07F7FFFF07FFF7F7ULL,
    0x07F7FFFF07FFF707ULL, 0x07F7FFFF07FFFFFFULL, 0x07F7FFFF07FF07F7ULL, 0x07F7FFFF0707FF07ULL,
    0x07F7FF07F7FFF7FFULL, 0x07F7FF07F7FFFF07ULL, 0x07F7FF07F7FF07FFULL, 0x07F7FF07F707FFFFULL,
    0x07F7FF07FFF7F7FFULL, 0x07F7FF07FFF7FFF7ULL, 0x07F7FF07FFF707FFULL, 0x07F7FF07FFF70707ULL,
    0x07F7FF07FFFFF7F7ULL, 0x07F7FF07FFFFFFFFULL, 0x07F7FF07FFFF07FFULL, 0x07F7FF07FFFF0707ULL,
    0x07F7FF07FF07F7FFULL, 0x07F7FF07FF07FF07ULL, 0x07F7FF07FF070707ULL, 0x07F7FF0707F7FFFFULL,
    0x07F7FF0707FFF7FFULL, 0x07F7FF0707FF0707ULL, 0x07F7FF070707FFF7ULL, 0x07F707F7F7F7F7F7ULL,
    0x07F707F7F7F7F707ULL, 0x07F707F7F7F707F7ULL, 0x07F707F7F7F70707ULL, 0x07F707F7F7FFFFFFULL,
    0x07F707F7F707F7F7ULL, 0x07F707F7F707F707ULL, 0x07F707F7F70707F7ULL, 0x07F707F7F7070707ULL,
    0x07F707F7FFF7F7FFULL, 0x07F707F7FFF7FFFFULL, 0x07F707F7FFFFF7FFULL, 0x07F707F7FFFFFFF7ULL,
    0x07F707F7FFFF07FFULL, 0x07F707F7FF07FFFFULL, 0x07F707F7FF0707FFULL, 0x07F707F707F7F7F7ULL,
    0x07F707F707F7F707ULL, 0x07F707F707F707F7ULL, 0x07F707F707F70707ULL, 0x07F707F707FFFFFFULL,
    0x07F707F70707F7F7ULL, 0x07F707F70707F707ULL, 0x07F707F7070707F7ULL, 0x07F707F707070707ULL,
    0x07F707FFF7F7FFFFULL, 0x07F707FFF7F7FF07ULL, 0x07F707FFF7FFF7FFULL, 0x07F707FFF7FFFFF7ULL,
    0x07F707FFF7FFFF07ULL, 0x07F707FFF707FFFFULL, 0x07F707FFFFF7F7FFULL, 0x07F707FFFFF7FFF7ULL,
    0x07F707FFFFF7FF07ULL, 0x07F707FFFFF707FFULL, 0x07F707FFFFFFF7F7ULL, 0x07F707FFFFFFF707ULL,
    0x07F707FFFFFFFFFFULL, 0x07F707FFFFFF0707ULL, 0x07F707FFFF07F7FFULL, 0x07F707FFFF07FFF7ULL,
    0x07F707FF07F7FFFFULL, 0x07F707FF07FFFF07ULL, 0x07F707FF07FF07FFULL, 0x07F707FF0707FFFFULL,
    0x07F70707F7F7F7F7ULL, 0x07F70707F7F7F707ULL, 0x07F70707F7F707F7ULL, 0x07F70707F7F70707ULL,
    0x07F70707F7FFFFFFULL, 0x07F70707F707F7F7ULL, 0x07F70707F707F707ULL, 0x07F70707F70707F7ULL,
    0x07F70707F7070707ULL, 0x07F70707FFF7FFFFULL, 0x07F70707FFFFF7FFULL, 0x07F70707FFFFFFF7ULL,
    0x07F70707FFFFFF07ULL, 0x07F7070707F7F7F7ULL, 0x07F7070707F7F707ULL, 0x07F7070707F707F7ULL,
    0x07F7070707F70707ULL, 0x07F7070707FFFFFFULL, 0x07F707070707F7F7ULL, 0x07F707070707F707ULL,
    0x07F70707070707F7ULL, 0x07F7070707070707ULL, 0x07FFF7F7F7F7FFFFULL, 0x07FFF7F7F7FFF7FFULL,
    0x07FFF7F7F7FFFF07ULL, 0x07FFF7F7F7FF07F7ULL, 0x07FFF7F7F7FF07FFULL, 0x07FFF7F7F707FFFFULL,
    0x07FFF7F7FFF7F7FFULL, 0x07FFF7F7FFF7FF07ULL, 0x07FFF7F7FFF707FFULL, 0x07FFF7F7FFFFFFFFULL,
    0x07FFF7F7FFFF07F7ULL, 0x07FFF7F7FFFF0707ULL, 0x07FFF7F7FF0707FFULL, 0x07FFF7F7FF070707ULL,
    0x07FFF7F707F7FFFFULL, 0x07FFF7F707FFF7FFULL, 0x07FFF7F707FFFFF7ULL, 0x07FFF7F707FFFF07ULL,
    0x07FFF7F707FF07FFULL, 0x07FFF7F70707FFFFULL, 0x07FFF7FFF7F7F7FFULL, 0x07FFF7FFF7F7FFF7ULL,
    0x07FFF7FFF7F7FF07ULL, 0x07FFF7FFF7F707FFULL, 0x07FFF7FFF7FFF7F7ULL, 0x07FFF7FFF7FFFFFFULL,
    0x07FFF7FFF7FF07F7ULL, 0x07FFF7FFF7FF0707ULL, 0x07FFF7FFF707F7FFULL, 0x07FFF7FFF707FFF7ULL,
    0x07FFF7FFF707FF07ULL, 0x07FFF7FFF70707FFULL, 0x07FFF7FFFFF7F7F7ULL, 0x07FFF7FFFFF7FFFFULL,
    0x07FFF7FFFFFFF7F7ULL, 0x07FFF7FFFFFFF7FFULL, 0x07FFF7FFFFFFFFF7ULL, 0x07FFF7FFFFFFFFFFULL,
    0x07FFF7FFFFFFFF07ULL, 0x07FFF7FFFFFF07FFULL, 0x07FFF7FFFF07F707ULL, 0x07FFF7FFFF07FFFFULL,
    0x07FFF7FF07F7FFF7ULL, 0x07FFF7FF07F7FF07ULL, 0x07FFF7FF07FFF707ULL, 0x07FFF7FF07FFFFFFULL,
    0x07FFF7FF07FF07F7ULL, 0x07FFF7FF0707F7FFULL, 0x07FFF7FF0707FFF7ULL, 0x07FFF7FF0707FF07ULL,
    0x07FFF7FF070707FFULL, 0x07FFF707F7F7FFFFULL, 0x07FFF707F7FFF7FFULL, 0x07FFF707F7FFFFF7ULL,
    0x07FFF707F7FF07FFULL, 0x07FFF707F707FFFFULL, 0x07FFF707FFF7FFF7ULL, 0x07FFF707FFF7FF07ULL,
    0x07FFF707FFF707FFULL, 0x07FFF707FFFFF7F7ULL, 0x07FFF707FFFFF707ULL, 0x07FFF707FFFFFFFFULL,
    0x07FFF707FFFF07F7ULL, 0x07FFF707FF07FF07ULL, 0x07FFF707FF0707FFULL, 0x07FFF70707F7FFFFULL,
    0x07FFF70707FFFFF7ULL, 0x07FFF70707FFFF07ULL, 0x07FFF707070707FFULL, 0x07FFFFF7F7F7F7FFULL,
    0x07FFFFF7F7F7FFF7ULL, 0x07FFFFF7F7F7FF07ULL, 0x07FFFFF7F7FFF7F7ULL, 0x07FFFFF7F7FFFFFFULL,
    0x07FFFFF7F7FF07F7ULL, 0x07FFFFF7F707FF07ULL, 0x07FFFFF7FFF7F7F7ULL, 0x07FFFFF7FFF70707ULL,
    0x07FFFFF7FFFFF7FFULL, 0x07FFFFF7FFFFFFF7ULL, 0x07FFFFF7FFFFFFFFULL, 0x07FFFFF7FFFFFF07ULL,
    0x07FFFFF7FFFF07F7ULL, 0x07FFFFF7FFFF07FFULL, 0x07FFFFF7FF07F7F7ULL, 0x07FFFFF7FF07F7FFULL,
    0x07FFFFF7FF07F707ULL, 0x07FFFFF7FF07FFFFULL, 0x07FFFFF707F7FFF7ULL, 0x07FFFFF707F7FF07ULL,
    0x07FFFFF707FFF707ULL, 0x07FFFFF707FFFFF7ULL, 0x07FFFFF707FFFFFFULL, 0x07FFFFF707FF07F7ULL,
    0x07FFFFF70707F7FFULL, 0x07FFFFF7070707FFULL, 0x07FFFFFFF7F7F7F7ULL, 0x07FFFFFFF7F7FFFFULL,
    0x07FFFFFFF7F707F7ULL, 0x07FFFFFFF7F70707ULL, 0x07FFFFFFF7FFF7F7ULL, 0x07FFFFFFF7FFF7FFULL,
    0x07FFFFFFF7FFFFF7ULL, 0x07FFFFFFF7FFFFFFULL, 0x07FFFFFFF7FFFF07ULL, 0x07FFFFFFF7FF07FFULL,
    0x07FFFFFFF707F7FFULL, 0x07FFFFFFF707FFFFULL, 0x07FFFFFFF70707FFULL, 0x07FFFFFFF7070707ULL,
    0x07FFFFFFFFF7F7FFULL, 0x07FFFFFFFFF7FFF7ULL, 0x07FFFFFFFFF7FFFFULL, 0x07FFFFFFFFF7FF07ULL,
    0x07FFFFFFFFF707FFULL, 0x07FFFFFFFFFFF7F7ULL, 0x07FFFFFFFFFFF7FFULL, 0x07FFFFFFFFFFF707ULL,
    0x07FFFFFFFFFFFFF7ULL, 0x07FFFFFFFFFFFFFFULL, 0x07FFFFFFFFFFFF07ULL, 0x07FFFFFFFFFF07F7ULL,
    0x07FFFFFFFFFF07FFULL, 0x07FFFFFFFFFF0707ULL, 0x07FFFFFFFF07F7FFULL, 0x07FFFFFFFF07FFF7ULL,
    0x07FFFFFFFF07FFFFULL, 0x07FFFFFFFF07FF07ULL, 0x07FFFFFFFF0707FFULL, 0x07FFFFFF07F7F7FFULL,
    0x07FFFFFF07F7FFFFULL, 0x07FFFFFF07F707F7ULL, 0x07FFFFFF07FFF7FFULL, 0x07FFFFFF07FFF707ULL,
    0x07FFFFFF07FFFFF7ULL, 0x07FFFFFF07FFFFFFULL, 0x07FFFFFF07FFFF07ULL, 0x07FFFFFF07FF07FFULL,
    0x07FFFFFF07FF0707ULL, 0x07FFFFFF0707F7F7ULL, 0x07FFFFFF0707F707ULL, 0x07FFFFFF0707FFFFULL,
    0x07FFFFFF070707F7ULL, 0x07FFFFFF07070707ULL, 0x07FFFF07F7F7F7FFULL, 0x07FFFF07F7F7FFF7ULL,
    0x07FFFF07F7FFF7F7ULL, 0x07FFFF07F7FFFFFFULL, 0x07FFFF07F7FF07FFULL, 0x07FFFF07F707F7F7ULL,
    0x07FFFF07F707FF07ULL, 0x07FFFF07F70707FFULL, 0x07FFFF07FFF7FFFFULL, 0x07FFFF07FFF707F7ULL,
    0x07FFFF07FFF707FFULL, 0x07FFFF07FFFFF7FFULL, 0x07FFFF07FFFFF707ULL, 0x07FFFF07FFFFFFFFULL,
    0x07FFFF07FFFFFF07ULL, 0x07FFFF07FFFF07FFULL, 0x07FFFF07FF07FFFFULL, 0x07FFFF07FF0707F7ULL,
    0x07FFFF0707F7F707ULL, 0x07FFFF0707F7FFF7ULL, 0x07FFFF0707F707FFULL, 0x07FFFF0707F70707ULL,
    0x07FFFF0707FFF707ULL, 0x07FFFF0707FFFFF7ULL, 0x07FFFF0707FFFFFFULL, 0x07FFFF070707FFF7ULL,
    0x07FFFF070707FF07ULL, 0x07FFFF07070707FFULL, 0x07FF07F7F7F7FFFFULL, 0x07FF07F7F7FFFF07ULL,
    0x07FF07F7F7FF07FFULL, 0x07FF07F7F707FFFFULL, 0x07FF07F7FFF7F7FFULL, 0x07FF07F7FFF7FF07ULL,
    0x07FF07F7FFFFF7F7ULL, 0x07FF07F7FFFFF707ULL, 0x07FF07F7FFFFFFFFULL, 0x07FF07F7FFFFFF07ULL,
    0x07FF07F7FFFF0707ULL, 0x07FF07F7FF07FFF7ULL, 0x07FF07F7FF07FFFFULL, 0x07FF07F707F7FFFFULL,
    0x07FF07F707FFF7FFULL, 0x07FF07F707FFFF07ULL, 0x07FF07F707FF07FFULL, 0x07FF07F70707FFFFULL,
    0x07FF07FFF7F7FFF7ULL, 0x07FF07FFF7F7FF07ULL, 0x07FF07FFF7F707FFULL, 0x07FF07FFF7FFF7F7ULL,
    0x07FF07FFF7FFF707ULL, 0x07FF07FFF7FFFFFFULL, 0x07FF07FFF7FF07F7ULL, 0x07FF07FFF7FF0707ULL,
    0x07FF07FFF707F7F7ULL, 0x07FF07FFF707F7FFULL, 0x07FF07FFF707FFF7ULL, 0x07FF07FFF707FF07ULL,
    0x07FF07FFFFF7F7F7ULL, 0x07FF07FFFFF7F707ULL, 0x07FF07FFFFF7FFFFULL, 0x07FF07FFFFF707F7ULL,
    0x07FF07FFFFF70707ULL, 0x07FF07FFFFFFF7FFULL, 0x07FF07FFFFFFFFF7ULL, 0x07FF07FFFFFFFFFFULL,
    0x07FF07FFFFFFFF07ULL, 0x07FF07FFFFFF07FFULL, 0x07FF07FFFF07F707ULL, 0x07FF07FFFF07FFFFULL,
    0x07FF07FFFF07FF07ULL, 0x07FF07FFFF070707ULL, 0x07FF07FF07F7F7FFULL, 0x07FF07FF07F7FFF7ULL,
    0x07FF07FF07FFF7F7ULL, 0x07FF07FF07FFF707ULL, 0x07FF07FF07FFFFFFULL, 0x07FF07FF07FF0707ULL,
    0x07FF07FF0707F7FFULL, 0x07FF07FF0707FF07ULL, 0x07FF0707F7F7FFFFULL, 0x07FF0707F7FFFFFFULL,
    0x07FF0707F707FFFFULL, 0x07FF0707FFF7FFF7ULL, 0x07FF0707FFF7FF07ULL, 0x07FF0707FFF707FFULL,
    0x07FF0707FFFFF7F7ULL, 0x07FF0707FFFFFFFFULL, 0x07FF0707FFFF07F7ULL, 0x07FF0707FF07F7FFULL,
    0x07FF070707F7FFFFULL, 0x07FF070707FFF7FFULL, 0x07FF070707FFFFF7ULL, 0x07FF070707FFFFFFULL,
    0x07FF070707FFFF07ULL, 0x0707F7F7F7F7F7F7ULL, 0x0707F7F7F7F7F707ULL, 0x0707F7F7F7F707F7ULL,
    0x0707F7F7F7F70707ULL, 0x0707F7F7F7FFFFFFULL, 0x0707F7F7F707F7F7ULL, 0x0707F7F7F707F707ULL,
    0x0707F7F7F70707F7ULL, 0x0707F7F7F7070707ULL, 0x0707F7F7FFF7FFFFULL, 0x0707F7F7FFFFF7FFULL,
    0x0707F7F7FFFFFFF7ULL, 0x0707F7F7FFFFFF07ULL, 0x0707F7F7FFFF07FFULL, 0x0707F7F707F7F7F7ULL,
    0x0707F7F707F7F707ULL, 0x0707F7F707F707F7ULL, 0x0707F7F707F70707ULL, 0x0707F7F707FFFFFFULL,
    0x0707F7F70707F7F7ULL, 0x0707F7F70707F707ULL, 0x0707F7F7070707F7ULL, 0x0707F7F707070707ULL,
    0x0707F7FFF7F7FFFFULL, 0x0707F7FFF7F707FFULL, 0x0707F7FFF7FFF7FFULL, 0x0707F7FFF7FFFFF7ULL,
    0x0707F7FFF7FFFF07ULL, 0x0707F7FFF7FF07FFULL, 0x0707F7FFF7FF0707ULL, 0x0707F7FFFFF7FF07ULL,
    0x0707F7FFFFF707FFULL, 0x0707F7FFFFFFF7FFULL, 0x0707F7FFFFFFFFFFULL, 0x0707F7FFFFFF07F7ULL,
    0x0707F7FFFFFF0707ULL, 0x0707F7FFFF07F7FFULL, 0x0707F7FFFF07FFF7ULL, 0x0707F7FF07F7FFFFULL,
    0x0707F7FF07FFF7F7ULL, 0x0707F7FF07FFF707ULL, 0x0707F7FF07FFFF07ULL, 0x0707F7FF07FF07FFULL,
    0x0707F707F7F7F707ULL, 0x0707F707F7F707F7ULL, 0x0707F707F7F70707ULL, 0x0707F707F7FFF7F7ULL,
    0x0707F707F7FF07FFULL, 0x0707F707F707F707ULL, 0x0707F707F70707F7ULL, 0x0707F707F7070707ULL,
    0x0707F707FFF7FFFFULL, 0x0707F707FFFFF7FFULL, 0x0707F707FFFFFF07ULL, 0x0707F707FFFF07FFULL,
    0x0707F707FF07FFFFULL, 0x0707F70707F7F7F7ULL, 0x0707F70707F7F707ULL, 0x0707F70707F707F7ULL,
    0x0707F70707F70707ULL, 0x0707F70707FFFFFFULL, 0x0707F7070707F7F7ULL, 0x0707F7070707F707ULL,
    0x0707F707070707F7ULL, 0x0707F70707070707ULL, 0x0707FFF7F7FF07FFULL, 0x0707FFF7F707FFFFULL,
    0x0707FFF7FFF7F7FFULL, 0x0707FFF7FFF7FFF7ULL, 0x0707FFF7FFFFF7F7ULL, 0x0707FFF7FFFFFFF7ULL,
    0x0707FFF7FFFFFFFFULL, 0x0707FFF7FFFF07F7ULL, 0x0707FFF7FFFF0707ULL, 0x0707FFF7FF07F7FFULL,
    0x0707FFF7FF07FFFFULL, 0x0707FFF7FF07FF07ULL, 0x0707FFF7FF0707F7ULL, 0x0707FFF7FF0707FFULL,
    0x0707FFF707F7FFFFULL, 0x0707FFFFF7F7FF07ULL, 0x0707FFFFF7F707FFULL, 0x0707FFFFF7FFF7F7ULL,
    0x0707FFFFF7FFF707ULL, 0x0707FFFFF7FFFFFFULL, 0x0707FFFFF7FF07F7ULL, 0x0707FFFFF707FF07ULL,
    0x0707FFFFF70707FFULL, 0x0707FFFFFFF7F707ULL, 0x0707FFFFFFF7FFFFULL, 0x0707FFFFFFFFF7FFULL,
    0x0707FFFFFFFFFFF7ULL, 0x0707FFFFFFFFFFFFULL, 0x0707FFFFFFFFFF07ULL, 0x0707FFFFFFFF07FFULL,
    0x0707FFFFFF07FFFFULL, 0x0707FFFFFF070707ULL, 0x0707FFFF07F7F7FFULL, 0x0707FFFF07F7FFF7ULL,
    0x0707FFFF07F7FFFFULL, 0x0707FFFF07F7FF07ULL, 0x0707FFFF07F707FFULL, 0x0707FFFF07FFF707ULL,
    0x0707FFFF07FFFFFFULL, 0x0707FFFF07FF07F7ULL, 0x0707FF07F7F7FFFFULL, 0x0707FF07F7FFF7FFULL,
    0x0707FF07F7FFFF07ULL, 0x0707FF07F7FF0707ULL, 0x0707FF07F707F7FFULL, 0x0707FF07F707FFFFULL,
    0x0707FF07FFF7FFF7ULL, 0x0707FF07FFF7FF07ULL, 0x0707FF07FFF70707ULL, 0x0707FF07FFFFF707ULL,
    0x0707FF07FFFFFFFFULL, 0x0707FF07FFFFFF07ULL, 0x0707FF07FFFF07F7ULL, 0x0707FF07FF07F7F7ULL,
    0x0707FF07FF07F707ULL, 0x0707FF0707F7FF07ULL, 0x0707FF0707FFF7F7ULL, 0x0707FF0707FFFFFFULL,
    0x0707FF0707FFFF07ULL, 0x0707FF0707FF07FFULL, 0x0707FF070707F7FFULL, 0x0707FF070707FFF7ULL,
    0x0707FF070707FF07ULL, 0x070707F7F7F7F7F7ULL, 0x070707F7F7F7F707ULL, 0x070707F7F7F707F7ULL,
    0x070707F7F7F70707ULL, 0x070707F7F707F7F7ULL, 0x070707F7F707F707ULL, 0x070707F7F70707F7ULL,
    0x070707F7F7070707ULL, 0x070707F7FFFFF7FFULL, 0x070707F7FFFFFFF7ULL, 0x070707F7FFFFFF07ULL,
    0x070707F7FFFF07FFULL, 0x070707F707F7F7F7ULL, 0x070707F707F7F707ULL, 0x070707F707F707F7ULL,
    0x070707F707F70707ULL, 0x070707F707FFFFFFULL, 0x070707F70707F7F7ULL, 0x070707F70707F707ULL,
    0x070707F7070707F7ULL, 0x070707F707070707ULL, 0x070707FFF7F7FFFFULL, 0x070707FFF7FFFFF7ULL,
    0x070707FFF7FF07FFULL, 0x070707FFF707F7FFULL, 0x070707FFF707FFFFULL, 0x070707FFFFF7F7FFULL,
    0x070707FFFFFFF7F7ULL, 0x070707FFFFFFFFFFULL, 0x070707FFFFFF0707ULL, 0x070707FFFF07F7FFULL,
    0x070707FFFF07FF07ULL, 0x070707FFFF0707FFULL, 0x070707FF07FFF7F7ULL, 0x070707FF07FFFF07ULL,
    0x07070707F7F7F7F7ULL, 0x07070707F7F7F707ULL, 0x07070707F7F707F7ULL, 0x07070707F7F70707ULL,
    0x07070707F707F7F7ULL, 0x07070707F707F707ULL, 0x07070707F70707F7ULL, 0x07070707F7070707ULL,
    0x07070707FFFFF7FFULL, 0x07070707FFFFFFF7ULL, 0x07070707FFFFFF07ULL, 0x0707070707F7F7F7ULL,
    0x0707070707F7F707ULL, 0x0707070707F707F7ULL, 0x0707070707F70707ULL, 0x0707070707FFFFFFULL,
    0x070707070707F7F7ULL, 0x070707070707F707ULL, 0x07070707070707F7ULL, 0x0707070707070707ULL,
};


// t1-iq1: device copy of the IQ2_XXS grid, values verbatim from
// src/core/quant/ggml_iq_grids.inc kIq2xxsGrid.
__device__ inline constexpr std::uint64_t kDeviceIq2xxsGrid[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL,
    0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL,
    0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL,
    0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL,
    0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL,
    0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL,
    0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL,
    0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL,
    0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL,
    0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL,
    0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL,
    0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL,
    0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL,
    0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL,
    0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL,
    0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL,
    0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL,
    0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL,
    0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL,
    0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL,
    0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL,
    0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL,
    0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL,
    0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL,
    0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL,
    0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL,
    0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL,
    0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL,
    0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL,
    0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL,
    0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL,
    0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL,
    0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL,
    0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL,
    0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL,
    0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL,
    0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL,
    0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL,
    0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL,
    0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL,
    0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL,
    0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL,
    0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL,
    0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL,
    0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL,
    0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL,
    0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL,
    0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL,
    0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL,
    0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL,
    0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL,
    0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL,
    0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL,
    0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL,
    0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL,
    0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL,
    0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL,
    0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL,
    0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL,
    0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL,
    0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL,
    0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL,
    0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL,
    0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL,
};

/// Decodes the `sub16`-th 16-element sub-block of the row starting at `row`.
/// `row` must point at the first block of the row for `type`.
template<bool SharedScales = false>
__device__ inline void DecodeQuantSub16(core::GgmlType type,
                                        const void* __restrict__ row,
                                        std::size_t sub16,
                                        QuantSub16& out) noexcept {
  out.offset = 0.0F;
  switch (type) {
    case core::GgmlType::kQ8_0: {
      const auto& blk = static_cast<const Q8_0Block*>(row)[sub16 / 2];
      const std::size_t base = (sub16 % 2) * 16;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        out.q[j] = blk.qs[base + j];
      }
      out.scale = __half2float(blk.d);
      return;
    }
    case core::GgmlType::kQ4_K: {
      const auto& blk = static_cast<const Q4KBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t base = ((sb32 / 2) * 32) + ((sub16 % 2) * 16);
      const unsigned shift = 4U * static_cast<unsigned>(sb32 & 1U);
      std::uint32_t packed[4];
      LoadQuantWords16(blk.qs + base, packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out.w[i] = (packed[i] >> shift) & 0x0F0F0F0FU;
      }
      std::uint8_t sc = 0;
      std::uint8_t m = 0;
      GetQKScaleMin<SharedScales>(sb32, blk.scales, sc, m);
      out.scale = __half2float(blk.d) * static_cast<float>(sc);
      out.offset = __half2float(blk.dmin) * static_cast<float>(m);
      return;
    }
    case core::GgmlType::kQ5_K: {
      const auto& blk = static_cast<const Q5KBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t lane0 = (sub16 % 2) * 16;
      const std::size_t base = ((sb32 / 2) * 32) + lane0;
      const unsigned shift = ((sb32 % 2) == 0) ? 0U : 4U;
      std::uint32_t packed[4];
      std::uint32_t high[4];
      LoadQuantWords16(blk.qs + base, packed);
      LoadQuantWords16(blk.qh + lane0, high);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t low = (packed[i] >> shift) & 0x0F0F0F0FU;
        const std::uint32_t bit =
            (high[i] >> static_cast<unsigned>(sb32)) & 0x01010101U;
        out.w[i] = low | (bit << 4U);
      }
      std::uint8_t sc = 0;
      std::uint8_t m = 0;
      GetQKScaleMin<SharedScales>(sb32, blk.scales, sc, m);
      out.scale = __half2float(blk.d) * static_cast<float>(sc);
      out.offset = __half2float(blk.dmin) * static_cast<float>(m);
      return;
    }
    case core::GgmlType::kQ6_K: {
      const auto& blk = static_cast<const Q6KBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t half = sb32 / 4;
      const std::size_t segment = sb32 % 4;
      const std::size_t lane0 = (sub16 % 2) * 16;
      const std::size_t ql_base =
          (half * 64) + (((segment & 1U) != 0U) ? 32 : 0);
      const unsigned ql_shift = (segment >= 2) ? 4U : 0U;
      const unsigned qh_shift = 2U * static_cast<unsigned>(segment);
      std::uint32_t low_bits[4];
      std::uint32_t high_bits[4];
      LoadQuantWords16(blk.ql + ql_base + lane0, low_bits);
      LoadQuantWords16(blk.qh + (half * 32) + lane0, high_bits);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t low = (low_bits[i] >> ql_shift) & 0x0F0F0F0FU;
        const std::uint32_t high = (high_bits[i] >> qh_shift) & 0x03030303U;
        // Each byte is 0..63 here, so the biased subtract lands in [-32, 31].
        out.w[i] = SubBytes(low | (high << 4U), 0x20202020U);
      }
      const std::size_t scale_index = (half * 8) + (segment * 2) + (sub16 % 2);
      out.scale =
          __half2float(blk.d) * static_cast<float>(blk.scales[scale_index]);
      return;
    }
    case core::GgmlType::kQ3_K: {
      const auto& blk = static_cast<const Q3KBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t half = sb32 / 4;
      const std::size_t scale_pair = sb32 % 4;
      const std::size_t lane0 = (sub16 % 2) * 16;
      const unsigned shift = 2U * static_cast<unsigned>(scale_pair);
      const unsigned high_shift =
          static_cast<unsigned>((half * 4) + scale_pair);
      std::uint32_t low_bits[4];
      std::uint32_t mask_bits[4];
      LoadQuantWords16(blk.qs + (half * 32) + lane0, low_bits);
      LoadQuantWords16(blk.hmask + lane0, mask_bits);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t low = (low_bits[i] >> shift) & 0x03030303U;
        const std::uint32_t bit = (mask_bits[i] >> high_shift) & 0x01010101U;
        // low is 0..3 and (bit << 2) is 0 or 4, so the sum stays inside its
        // byte and the biased subtract lands in [-4, 3].
        out.w[i] = SubBytes(low + (bit << 2U), 0x04040404U);
      }
      const std::size_t scale_index =
          (half * 8) + (scale_pair * 2) + (sub16 % 2);
      out.scale = __half2float(blk.d) *
                  static_cast<float>(GetQ3KScale(scale_index, blk.scales));
      return;
    }
    case core::GgmlType::kIQ4_NL: {
      const auto& blk = static_cast<const IQ4NLBlock*>(row)[sub16 / 2];
      const unsigned shift = 4U * static_cast<unsigned>(sub16 % 2);
      std::uint32_t packed[4];
      LoadQuantWords16(blk.qs, packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out.w[i] = Iq4NlLookup4((packed[i] >> shift) & 0x0F0F0F0FU);
      }
      out.scale = __half2float(blk.d);
      return;
    }
    case core::GgmlType::kIQ4_XS: {
      const auto& blk = static_cast<const IQ4XSBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t base = sb32 * 16;
      const unsigned shift = 4U * static_cast<unsigned>(sub16 % 2);
      std::uint32_t packed[4];
      LoadQuantWords16(blk.qs + base, packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out.w[i] = Iq4NlLookup4((packed[i] >> shift) & 0x0F0F0F0FU);
      }
      out.scale =
          __half2float(blk.d) * static_cast<float>(GetIQ4XSScale(sb32, blk));
      return;
    }
    case core::GgmlType::kIQ3_S: {
      const auto& blk = static_cast<const IQ3SBlock*>(row)[sub16 / 16];
      const std::size_t sb32 = (sub16 / 2) % 8;
      const std::size_t within0 = (sub16 % 2) * 16;
      const std::uint8_t qh_byte = blk.qh[sb32];
      // Irregular by construction: every group of four elements is a separate
      // 512-entry grid lookup, so this one stays element-wise. IQ3_S is a
      // single tensor in the shard.
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const std::size_t within = within0 + static_cast<std::size_t>(j);
        const std::size_t l = within / 8;
        const std::size_t jj = within % 8;
        const std::size_t grid_half = jj / 4;
        const int shift = static_cast<int>(8 - (2 * l) - grid_half);
        const std::uint32_t grid_index =
            static_cast<std::uint32_t>(
                blk.qs[(sb32 * 8) + (2 * l) + grid_half]) |
            ((static_cast<std::uint32_t>(qh_byte) << shift) & 256U);
        const auto* grid =
            reinterpret_cast<const std::uint8_t*>(&kDeviceIq3sGrid[grid_index]);
        const int magnitude = static_cast<int>(grid[jj % 4]);
        const bool negate = (blk.signs[(sb32 * 4) + l] & (1U << jj)) != 0U;
        out.q[j] = static_cast<std::int8_t>(negate ? -magnitude : magnitude);
      }
      const std::uint8_t scale_byte = blk.scales[sb32 / 2];
      const int nibble =
          (sb32 % 2 == 0) ? (scale_byte & 0x0FU) : (scale_byte >> 4U);
      out.scale = __half2float(blk.d) * static_cast<float>(1 + (2 * nibble));
      return;
    }
    case core::GgmlType::kIQ2_XS: {
      // t1-iq: mirrors CPU DequantizeIQ2_XS. sub16 covers two grid groups
      // (l, l+1) inside one 32-element group ib32; both share one scale
      // nibble, so a sub-block has exactly one scale, as Sub16 requires.
      const auto& blk = static_cast<const IQ2XSBlock*>(row)[sub16 / 16];
      const std::size_t ib32 = (sub16 % 16) / 2;
      const std::size_t half16 = sub16 % 2;
      const std::uint8_t sc = blk.scales[ib32];
      const float nibble = static_cast<float>(
          half16 == 0 ? (sc & 0x0FU) : (sc >> 4U));
      out.scale = (__half2float(blk.d) * (0.5F + nibble)) * 0.25F;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const std::size_t l = (half16 * 2) + static_cast<std::size_t>(g);
        const std::uint16_t qs = blk.qs[(ib32 * 4) + l];
        const std::uint64_t grid = kDeviceIq2xsGrid[qs & 511U];
        const std::uint8_t signs = kDeviceKsignsIq2xs[qs >> 9];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int magnitude =
              static_cast<int>((grid >> (8 * j)) & 0xFFU);
          const bool negate = (signs & (1U << j)) != 0U;
          out.q[(g * 8) + j] =
              static_cast<std::int8_t>(negate ? -magnitude : magnitude);
        }
      }
      return;
    }
    case core::GgmlType::kIQ2_S: {
      // t1-iq: mirrors CPU DequantizeIQ2_S; same one-scale-per-sub16 shape
      // as IQ2_XS, with per-group sign bytes and a ten-bit grid index.
      const auto& blk = static_cast<const IQ2SBlock*>(row)[sub16 / 16];
      const std::size_t ib32 = (sub16 % 16) / 2;
      const std::size_t half16 = sub16 % 2;
      const std::uint8_t sc = blk.scales[ib32];
      const float nibble = static_cast<float>(
          half16 == 0 ? (sc & 0x0FU) : (sc >> 4U));
      out.scale = (__half2float(blk.d) * (0.5F + nibble)) * 0.25F;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const std::size_t l = (half16 * 2) + static_cast<std::size_t>(g);
        const std::uint32_t index =
            static_cast<std::uint32_t>(blk.qs[(ib32 * 4) + l]) |
            ((static_cast<std::uint32_t>(blk.qh[ib32]) << (8 - 2 * l)) &
             0x300U);
        const std::uint64_t grid = kDeviceIq2sGrid[index];
        const std::uint8_t signs = blk.signs[(ib32 * 4) + l];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int magnitude =
              static_cast<int>((grid >> (8 * j)) & 0xFFU);
          const bool negate = (signs & (1U << j)) != 0U;
          out.q[(g * 8) + j] =
              static_cast<std::int8_t>(negate ? -magnitude : magnitude);
        }
      }
      return;
    }
    case core::GgmlType::kIQ3_XXS: {
      // t1-iq: mirrors CPU DequantizeIQ3_XXS. The aux word's scale covers
      // the whole 32-element group, so both sub16 halves share it; each
      // group of eight interleaves two four-element grid entries.
      const auto& blk = static_cast<const IQ3XXSBlock*>(row)[sub16 / 16];
      const std::size_t ib32 = (sub16 % 16) / 2;
      const std::size_t half16 = sub16 % 2;
      std::uint32_t aux = 0;
      __builtin_memcpy(&aux, blk.scales_and_signs + (4 * ib32),
                       sizeof(aux));
      out.scale = (__half2float(blk.d) *
                   (0.5F + static_cast<float>(aux >> 28))) *
                  0.5F;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const std::size_t l = (half16 * 2) + static_cast<std::size_t>(g);
        const std::uint8_t signs =
            kDeviceKsignsIq2xs[(aux >> (7 * l)) & 127U];
        const std::uint32_t grid1 =
            kDeviceIq3xxsGrid[blk.qs[(ib32 * 8) + (2 * l)]];
        const std::uint32_t grid2 =
            kDeviceIq3xxsGrid[blk.qs[(ib32 * 8) + (2 * l) + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int m1 = static_cast<int>((grid1 >> (8 * j)) & 0xFFU);
          const int m2 = static_cast<int>((grid2 >> (8 * j)) & 0xFFU);
          const bool n1 = (signs & (1U << j)) != 0U;
          const bool n2 = (signs & (1U << (j + 4))) != 0U;
          out.q[(g * 8) + j] =
              static_cast<std::int8_t>(n1 ? -m1 : m1);
          out.q[(g * 8) + 4 + j] =
              static_cast<std::int8_t>(n2 ? -m2 : m2);
        }
      }
      return;
    }
    case core::GgmlType::kQ2_K: {
      // t1-dense: mirrors CPU DequantizeQ2_K. One sub16 spans half of a
      // 32-element group; the group's scale byte index runs sequentially
      // over (128-half, 32-group, 16-half) in the CPU loop, and the 2-bit
      // shift grows with the 32-group.
      const auto& blk = static_cast<const Q2KBlock*>(row)[sub16 / 16];
      const std::size_t sb = sub16 % 16;
      const std::size_t half128 = sb / 8;
      const std::size_t group32 = (sb % 8) / 2;
      const std::size_t half16 = sb % 2;
      const std::uint8_t sc =
          blk.scales[(half128 * 8) + (group32 * 2) + half16];
      out.scale = __half2float(blk.d) * static_cast<float>(sc & 0x0F);
      out.offset = __half2float(blk.dmin) * static_cast<float>(sc >> 4);
      const std::uint8_t* qs = blk.qs + (half128 * 32) + (half16 * 16);
      const unsigned shift = static_cast<unsigned>(2 * group32);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        out.q[j] = static_cast<std::int8_t>((qs[j] >> shift) & 3);
      }
      return;
    }
    case core::GgmlType::kIQ2_XXS: {
      // t1-iq1: mirrors CPU DequantizeIQ2_XXS. The aux word's scale
      // covers the whole 32-element group, so both sub16 halves share
      // it (same shape as IQ3_XXS).
      const auto& blk = static_cast<const IQ2XXSBlock*>(row)[sub16 / 16];
      const std::size_t ib32 = (sub16 % 16) / 2;
      const std::size_t half16 = sub16 % 2;
      std::uint32_t aux = 0;
      __builtin_memcpy(&aux, blk.qs + (8 * ib32) + 4, sizeof(aux));
      out.scale = (__half2float(blk.d) *
                   (0.5F + static_cast<float>(aux >> 28))) *
                  0.25F;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const std::size_t l = (half16 * 2) + static_cast<std::size_t>(g);
        const std::uint64_t grid =
            kDeviceIq2xxsGrid[blk.qs[(ib32 * 8) + l]];
        const std::uint8_t signs =
            kDeviceKsignsIq2xs[(aux >> (7 * l)) & 127U];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int magnitude =
              static_cast<int>((grid >> (8 * j)) & 0xFFU);
          const bool negate = (signs & (1U << j)) != 0U;
          out.q[(g * 8) + j] =
              static_cast<std::int8_t>(negate ? -magnitude : magnitude);
        }
      }
      return;
    }
    case core::GgmlType::kIQ1_S: {
      // t1-iq1: mirrors CPU DequantizeIQ1_S. One scale (dl) and one delta
      // cover a whole 32-element group, so both sub16 halves share them.
      // The Sub16 form scale*q - offset reproduces dl * (grid + delta)
      // bit-exactly: grid is in {-1, 0, +1} so dl*grid is exact, delta is
      // +/-0.125 (a power of two) so dl*delta is exact, and the single
      // remaining addition rounds once, exactly as the CPU product does.
      const auto& blk = static_cast<const IQ1SBlock*>(row)[sub16 / 16];
      const std::size_t ib32 = (sub16 % 16) / 2;
      const std::size_t half16 = sub16 % 2;
      const std::uint16_t qh = blk.qh[ib32];
      const float dl = __half2float(blk.d) *
                       static_cast<float>(2 * ((qh >> 12) & 7) + 1);
      const float delta = (qh & 0x8000U) != 0 ? -0.125F : 0.125F;
      out.scale = dl;
      out.offset = -(dl * delta);
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const std::size_t l = (half16 * 2) + static_cast<std::size_t>(g);
        const std::uint32_t index =
            static_cast<std::uint32_t>(blk.qs[(ib32 * 4) + l]) |
            (((qh >> (3 * l)) & 7U) << 8);
        // sr4-iq1-lane-unpack: one 64-bit lane-vector load unpacks the
        // whole grid entry (bytes are the grid values in element order).
        const std::uint64_t packed = kDeviceIq1sGridBytes[index];
        __builtin_memcpy(out.q + (g * 8), &packed, sizeof(packed));
      }
      return;
    }
    case core::GgmlType::kIQ1_M: {
      // t1-iq1: mirrors CPU DequantizeIQ1_M. The two 16-element halves of
      // a 32-element group carry separate three-bit scales (dl1/dl2), so
      // a sub16 has exactly one dl -- but the delta sign is per group of
      // eight, and Sub16 carries a single offset. The delta therefore
      // folds into the integer channel: value = dl * (grid + delta) with
      // delta = +/-0.125 is exactly (dl/8) * (8*grid +/- 1), an integer
      // in [-9, 9]. dl/8 is exact (power-of-two scaling) and the product
      // is the same exact value the CPU forms, rounding once identically
      // -- bit-exact, with offset 0.
      const auto& blk = static_cast<const IQ1MBlock*>(row)[sub16 / 16];
      const std::size_t ib32 = (sub16 % 16) / 2;
      const std::size_t half16 = sub16 % 2;
      const std::uint16_t packed_bits = static_cast<std::uint16_t>(
          (blk.scales[0] >> 12) | ((blk.scales[1] >> 8) & 0x00F0) |
          ((blk.scales[2] >> 4) & 0x0F00) | (blk.scales[3] & 0xF000));
      __half d_half;
      __builtin_memcpy(&d_half, &packed_bits, sizeof(d_half));
      const float d = __half2float(d_half);
      const std::uint16_t scw = blk.scales[ib32 / 2];
      const unsigned shift = static_cast<unsigned>(6 * (ib32 % 2)) +
                             static_cast<unsigned>(half16 == 0 ? 0 : 3);
      const float dl =
          d * static_cast<float>(2 * ((scw >> shift) & 7) + 1);
      const std::uint8_t qh0 = blk.qh[ib32 * 2];
      const std::uint8_t qh1 = blk.qh[ib32 * 2 + 1];
      out.scale = dl * 0.125F;
      out.offset = 0.0F;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const std::size_t l = (half16 * 2) + static_cast<std::size_t>(g);
        const std::uint8_t qhb = (l < 2) ? qh0 : qh1;
        const unsigned gshift = (l % 2 == 0) ? 8U : 4U;
        const std::uint32_t index =
            static_cast<std::uint32_t>(blk.qs[(ib32 * 4) + l]) |
            ((static_cast<std::uint32_t>(qhb) << gshift) & 0x700U);
        const int delta8 =
            (qhb & ((l % 2 == 0) ? 0x08U : 0x80U)) != 0 ? -1 : 1;
        // sr4-iq1-lane-unpack: the delta folds into the table choice
        // (plus table holds 8*grid+1, minus table 8*grid-1 per byte), so
        // one 64-bit lane-vector load unpacks the whole grid entry.
        const std::uint64_t packed = (delta8 > 0)
                                         ? kDeviceIq1mGridBytesPlus[index]
                                         : kDeviceIq1mGridBytesMinus[index];
        __builtin_memcpy(out.q + (g * 8), &packed, sizeof(packed));
      }
      return;
    }
    default:
      break;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out.w[i] = 0;
  }
  out.scale = 0.0F;
}

/// Bytes occupied by one logical row of `k` elements in `type`.
__device__ inline std::size_t QuantRowBytes(core::GgmlType type,
                                            std::size_t k) noexcept {
  const std::size_t qk = QuantBlockQK(type);
  return (qk == 0) ? 0 : ((k / qk) * QuantBlockBytes(type));
}

/// Single-element dequantization for any DecodeQuantSub16-backed format.
/// `row` points at the first block of the row that contains `index`.
__device__ inline float QuantBlockElement(core::GgmlType type,
                                          const void* __restrict__ row,
                                          std::size_t index) noexcept {
  QuantSub16 sub;
  DecodeQuantSub16(type, row, index / 16, sub);
  return (sub.scale * static_cast<float>(sub.q[index % 16])) - sub.offset;
}

/// True when `type` is decoded through DecodeQuantSub16 rather than one of the
/// hand-rolled per-type branches in QuantWarpBlockDot.
__device__ inline bool IsSub16DecodedQuant(core::GgmlType t) noexcept {
  return t == core::GgmlType::kQ4_K || t == core::GgmlType::kQ5_K ||
         t == core::GgmlType::kQ6_K || t == core::GgmlType::kQ3_K ||
         t == core::GgmlType::kIQ4_NL || t == core::GgmlType::kIQ4_XS ||
         t == core::GgmlType::kIQ3_S || t == core::GgmlType::kIQ2_XS ||
         t == core::GgmlType::kIQ2_S || t == core::GgmlType::kIQ3_XXS ||
         t == core::GgmlType::kQ2_K || t == core::GgmlType::kIQ1_S ||
         t == core::GgmlType::kIQ1_M || t == core::GgmlType::kIQ2_XXS;
}

/// Template argument of QuantWarpSub16Dot meaning "decode the runtime type".
inline constexpr core::GgmlType kRuntimeSub16Type = core::GgmlType::kF32;

/// The sub16 route of QuantWarpBlockDot: each lane owns the sub-blocks
/// lane_id, lane_id + 32, ... of [s0, s1), then the warp reduces. Type fixes
/// the format at compile time, or is kRuntimeSub16Type to decode `type`.
template<core::GgmlType Type, typename TX>
__device__ inline float QuantWarpSub16Dot(core::GgmlType type,
                                          const char* __restrict__ row,
                                          const TX* __restrict__ x,
                                          std::size_t s0, std::size_t s1,
                                          std::size_t lane_id) {
  const core::GgmlType decode_type = (Type == kRuntimeSub16Type) ? type : Type;
  float sumf = 0.0F;
  QuantSub16 sub;
  for (std::size_t sb = s0 + lane_id; sb < s1; sb += 32) {
    DecodeQuantSub16(decode_type, row, sb, sub);
    const TX* xb = x + (sb * 16);
    float dot = 0.0F;
    float xsum = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float xv = static_cast<float>(xb[j]);
      dot += static_cast<float>(sub.q[j]) * xv;
      xsum += xv;
    }
    sumf += (sub.scale * dot) - (sub.offset * xsum);
  }
  for (int off = 16; off > 0; off >>= 1) {
    sumf += __shfl_xor(sumf, off);
  }
  return sumf;
}

// opt-r7-decode-parallel: warp-parallel quant row-dot, templated on the input
// element type TX (float in decode, hip_bfloat16 for the prefill bf16 path).
// ONE warp cooperates: all 32 lanes process a slice of the row's quant blocks
// (b in [b0,b1)), each lane owning 8 elements per 256-wide block
// (8_K/5_K/6_K) or 1 element per 32-wide block (Q8_0), then reduce within each
// block via __shfl_xor. Returns this warp's partial row-dot ONLY IN LANE 0
// (other lanes return 0), so it is a drop-in for both the one-warp-per-row
// kernels (a) and the one-block-per-row kernels (b) whose existing __shfl_xor
// / shared-memory reductions then broadcast/combine it correctly. With
// num_warps == 1 the warp processes the entire row. Mirrors Q8KBlockGEMVKernel
// exactly. The only TX-dependent code is the x reads, wrapped in
// static_cast<float> so TX=float is identity and TX=hip_bfloat16 converts.
template<typename TX>
__device__ __forceinline__ float QuantWarpBlockDot(
    core::GgmlType type, const void* __restrict__ base, std::size_t row_idx,
    const TX* __restrict__ x, std::size_t K, std::size_t lane_id,
    std::size_t warp_id, std::size_t num_warps) {
  const std::size_t qk = QuantBlockQK(type);
  const std::size_t block_bytes = QuantBlockBytes(type);
  const char* row =
      static_cast<const char*>(base) + (row_idx * (K / qk * block_bytes));
  const std::size_t num_blocks = K / qk;
  const std::size_t chunk = (num_blocks + num_warps - 1) / num_warps;
  const std::size_t b0 = warp_id * chunk;
  const std::size_t b1 = (b0 + chunk < num_blocks) ? (b0 + chunk) : num_blocks;
  float sumf = 0.0F;
  switch (type) {
    case core::GgmlType::kQ8_0: {
      const auto* row_blocks = reinterpret_cast<const Q8_0Block*>(row);
      for (std::size_t b = b0; b < b1; ++b) {
        const Q8_0Block& wblk = row_blocks[b];
        const float d_w = __half2float(wblk.d);
        const TX* xb = x + (b * kQ8_0BlockSize);
        float dot = static_cast<float>(wblk.qs[lane_id]) *
                    static_cast<float>(xb[lane_id]);
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor(dot, off);
        }
        sumf += d_w * dot;
      }
      break;
    }
    case core::GgmlType::kQ8_K: {
      const auto* row_blocks = reinterpret_cast<const Q8KBlock*>(row);
      for (std::size_t b = b0; b < b1; ++b) {
        const Q8KBlock& wblk = row_blocks[b];
        const float d_w = wblk.d;
        const TX* xb = x + (b * kQ8KBlockSize);
        float dot = 0.0F;
#pragma unroll
        for (std::size_t k = 0; k < 8; ++k) {
          const std::size_t idx = lane_id + (32 * k);
          dot += static_cast<float>(wblk.qs[idx]) * static_cast<float>(xb[idx]);
        }
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor(dot, off);
        }
        sumf += d_w * dot;
      }
      break;
    }
    // opt-q4kxl: Q5_K and Q6_K used to have hand-rolled branches here that
    // dequantized one element at a time (eight per lane per 256-wide block) via
    // Q5KValue / Q6KValue. They now take the sub16 route below, which unpacks a
    // whole 16-element group with word-wide bit operations instead of per
    // element. Together they are 15.0G of the UD-Q4_K_XL shard's 27.2G
    // elements, so this is the dominant decode path for that model. The Q8_K_XL
    // model is unaffected: its Q5_K/Q6_K tensors are pre-dequantized to BF16 at
    // load time and never reach this kernel.
    default: {
      // opt-q4kxl: generic route for every format decoded through
      // DecodeQuantSub16 (Q4_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S). Instead of
      // splitting one 256-wide block across all 32 lanes eight elements at a
      // time, each lane owns whole 16-element sub-blocks. A sub-block is the
      // unit the decoder produces, so this pays the scale/nibble unpacking once
      // per sixteen values rather than once per value, and every lane's sixteen
      // weight bytes are contiguous.
      //
      // Sixteen and not thirty-two: these kernels are DRAM-bound, and the wider
      // decode raised them from 88 to 120-136 VGPRs, which cut occupancy and
      // measured 13% slower end to end.
      //
      // The K-quants get a copy of the loop specialized on the format, which
      // drops the per-sub-block type switch: the Q4_K_M GDN projections go
      // from 98 to 93 us per layer, with the same arithmetic.
      const std::size_t s0 = b0 * (qk / 16);
      const std::size_t s1 = b1 * (qk / 16);
      switch (type) {
        case core::GgmlType::kQ4_K:
          sumf = QuantWarpSub16Dot<core::GgmlType::kQ4_K>(type, row, x, s0, s1,
                                                          lane_id);
          break;
        case core::GgmlType::kQ5_K:
          sumf = QuantWarpSub16Dot<core::GgmlType::kQ5_K>(type, row, x, s0, s1,
                                                          lane_id);
          break;
        case core::GgmlType::kQ6_K:
          sumf = QuantWarpSub16Dot<core::GgmlType::kQ6_K>(type, row, x, s0, s1,
                                                          lane_id);
          break;
        case core::GgmlType::kIQ2_XS:
          sumf = QuantWarpSub16Dot<core::GgmlType::kIQ2_XS>(
              type, row, x, s0, s1, lane_id);
          break;
        case core::GgmlType::kIQ2_S:
          sumf = QuantWarpSub16Dot<core::GgmlType::kIQ2_S>(type, row, x, s0, s1,
                                                           lane_id);
          break;
        case core::GgmlType::kIQ3_XXS:
          sumf = QuantWarpSub16Dot<core::GgmlType::kIQ3_XXS>(
              type, row, x, s0, s1, lane_id);
          break;
        case core::GgmlType::kIQ2_XXS:
          sumf = QuantWarpSub16Dot<core::GgmlType::kIQ2_XXS>(
              type, row, x, s0, s1, lane_id);
          break;
        case core::GgmlType::kIQ1_S:
          sumf = QuantWarpSub16Dot<core::GgmlType::kIQ1_S>(
              type, row, x, s0, s1, lane_id);
          break;
        case core::GgmlType::kIQ1_M:
          sumf = QuantWarpSub16Dot<core::GgmlType::kIQ1_M>(
              type, row, x, s0, s1, lane_id);
          break;
        default:
          if (IsSub16DecodedQuant(type)) {
            sumf = QuantWarpSub16Dot<kRuntimeSub16Type>(type, row, x, s0, s1,
                                                        lane_id);
          }
          break;
      }
      break;
    }
  }
  if (lane_id != 0)
    return 0.0F;
  return sumf;
}

}  // namespace gufo::llama_hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_FAMILIES_LLAMA_HIP_QUANT_OPS_HPP_
