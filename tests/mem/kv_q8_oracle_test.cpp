// KQ-3 CPU oracle battery (roadmap s2 KQ-3; Veyrunn s7 Gate 1 case
// list as the spine). The oracle is the F-VE3 reference quantizer:
// this battery proves the KQ-1 frozen contract, case class by case
// class, and freezes golden vectors that KQ-6/KQ-8/KQ-9 parity work
// must reproduce. Clauses under test:
//  CONTRACT: scale = amax/127 (fp32), stored fp16; code =
//    clamp(round(x/scale), -127, 127), round half away from zero;
//    dequant = code * stored scale. 127, never 128.
//  ZERO GROUP: amax == 0 -> scale 0, codes 0, dequant 0; no division.
//  NONFINITE: NaN/+-Inf anywhere -> kNonfiniteInput, output
//    untouched; never silently converted to plausible integers.
//  GEOMETRY: whole rows only; size 0 or % 32 != 0 ->
//    kRefusedGeometry; Q8RowBytes == KvRowBytes (the ledger's road).
//  LAYOUT: split-plane v2 offsets (KQ-1 s3.2); block-API writes at
//    descriptor offsets are byte-identical to the row API.
//  CODEC: pack->unpack->repack is byte-stable; error within the
//    KQ-1 bound |x-x_hat| <= d/2 + 127*|d - d_stored| per block
//    (fp16-underflow blocks: bound is amax, dequant yields zeros).
//  STATS: per-class max-abs-error / SNR table printed; the uniform
//    [-1.27, 1.27] class must meet November KV-05's bar (max abs err
//    0.010000) and the gaussian class must clear 40 dB SNR.
// Deterministic: fixed-seed splitmix64 populations; the battery is
// rerun-stable by construction. Pass = every Check passes, exit 0.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "src/mem/kv_q8_oracle.hpp"

namespace {
using namespace gufo::mem;
int g_checks = 0;
int g_failures = 0;
void Check(bool ok, const char* what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("FAIL: %s\n", what);
  }
}
bool Near(float a, float b, float eps) { return std::fabs(a - b) <= eps; }

std::uint64_t g_rng = 0x243F6A8885A308D3ULL;
std::uint64_t NextU64() {  // splitmix64, fixed seed = deterministic
  g_rng += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = g_rng;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
float NextUniform(float lo, float hi) {  // [lo, hi)
  const double u = static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>(lo + (hi - lo) * u);
}
float NextGaussian() {  // Box-Muller, sigma = 1
  double u1 = static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
  if (u1 < 1e-12) u1 = 1e-12;
  const double u2 = static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                            std::cos(6.283185307179586 * u2));
}

struct ClassStats {
  double max_abs_err = 0.0;
  double sum_sq_err = 0.0;
  double sum_sq_ref = 0.0;
  std::size_t n = 0;
};
// Round-trips one row through the oracle, accumulating stats and
// asserting the per-block KQ-1 bound elementwise.
void RoundTripClass(const std::vector<float>& row, ClassStats* stats,
                    const char* name) {
  std::vector<std::uint8_t> packed(Q8RowBytes(row.size()), 0xAB);
  Check(QuantizeQ8Row(row, packed.data()) == Q8Status::kOk, name);
  std::vector<float> back(row.size(), 0.0F);
  Check(DequantizeQ8Row(packed.data(), back) == Q8Status::kOk, name);
  const std::size_t blocks = Q8BlockCount(row.size());
  bool any_underflow = false;
  for (std::size_t b = 0; b < blocks; ++b) {
    float amax = 0.0F;
    for (std::size_t i = 0; i < kQ8BlockValues; ++i)
      amax = std::max(amax, std::fabs(row[b * kQ8BlockValues + i]));
    const std::size_t so = Q8ScaleOffset(row.size(), b);
    const auto sbits = static_cast<std::uint16_t>(
        packed[so] | (static_cast<std::uint16_t>(packed[so + 1]) << 8));
    const float d_stored = Q8FloatFromFp16Bits(sbits);
    const float d = amax / 127.0F;
    // Underflow: fp16 store rounded d to 0 -> dequant is all zeros
    // and the honest bound is amax. Otherwise the KQ-1 bound holds
    // (plus one fp32 product rounding, 1e-6 relative slack).
    if (d_stored == 0.0F && d != 0.0F) any_underflow = true;
    const float bound = (d_stored == 0.0F && d != 0.0F)
                            ? amax
                            : Q8ErrorBound(d, d_stored) * 1.000001F + 1e-12F;
    for (std::size_t i = 0; i < kQ8BlockValues; ++i) {
      const std::size_t at = b * kQ8BlockValues + i;
      const double err = std::fabs(static_cast<double>(row[at] - back[at]));
      Check(err <= bound, "per-element error within KQ-1 bound");
      stats->max_abs_err = std::max(stats->max_abs_err, err);
      stats->sum_sq_err += err * err;
      stats->sum_sq_ref += static_cast<double>(row[at]) * row[at];
      ++stats->n;
    }
  }
  // Repack stability: dequantized values requantize to the same bytes.
  std::vector<std::uint8_t> repacked(packed.size(), 0);
  Check(QuantizeQ8Row(back, repacked.data()) == Q8Status::kOk, name);
  if (!any_underflow)
    Check(repacked == packed, "unpack->repack byte stability");
}
void PrintStats(const char* name, const ClassStats& s) {
  const double snr = s.sum_sq_err > 0.0
                         ? 10.0 * std::log10(s.sum_sq_ref / s.sum_sq_err)
                         : 999.0;
  std::printf("class %-22s n=%zu max_abs_err=%.6f snr=%.2f dB\n", name, s.n,
              s.max_abs_err, snr);
}
}  // namespace

int main() {
  // ---- Golden vectors (FROZEN for KQ-6/KQ-8/KQ-9 parity) --------
  // Block 0: amax 127 -> scale 1.0 (fp16 0x3C00). Block 1: amax 63.5
  // -> scale 0.5 (fp16 0x3800). All inputs are exact dyadic values,
  // so every code below is exact under the contract, ties included
  // (round half away from zero: 63.5->64, 0.5->1, 126.5->127).
  const float kGoldenRow[64] = {
      0, 1, -1, 63.5F, -63.5F, 127, -127, 0.5F, -0.5F, 2.5F, -2.5F,
      0.4F, -0.4F, 100, -100, 126.5F, -126.5F, 31.25F, -31.75F,
      0.4999F, 64, -64, 3.14159F, -2.71828F, 10.5F, -10.5F, 0, 85,
      -85, 1.5F, -1.5F, 42,
      0, 0.25F, -0.25F, 31.75F, -31.75F, 63.5F, -63.5F, 1.25F, -1.25F,
      5, -5, 0.125F, -0.125F, 63.25F, -63.25F, 12.5F, -12.5F, 0.75F,
      -0.75F, 33, -33, 2, -2, 0.375F, -0.375F, 21.25F, -21.25F, 7.5F,
      -7.5F, 0, 48, -48};
  const std::uint8_t kGoldenBytes[68] = {
      0, 1, 255, 64, 192, 127, 129, 1, 255, 3, 253, 0, 0, 100, 156, 127,
      129, 31, 224, 0, 64, 192, 3, 253, 11, 245, 0, 85, 171, 2, 254, 42,
      0, 1, 255, 64, 192, 127, 129, 3, 253, 10, 246, 0, 0, 127, 129, 25,
      231, 2, 254, 66, 190, 4, 252, 1, 255, 43, 213, 15, 241, 0, 96, 160,
      0x00, 0x3C, 0x00, 0x38};  // scale plane: fp16 1.0, fp16 0.5 (LE)
  Check(Q8RowBytes(64) == 68, "golden row bytes = 68");
  std::uint8_t golden_out[68] = {};
  Check(QuantizeQ8Row(kGoldenRow, golden_out) == Q8Status::kOk,
        "golden row quantizes");
  Check(std::memcmp(golden_out, kGoldenBytes, 68) == 0,
        "golden row bytes match the frozen vector");
  float golden_back[64] = {};
  Check(DequantizeQ8Row(golden_out, golden_back) == Q8Status::kOk,
        "golden row dequantizes");
  for (int i = 0; i < 64; ++i) {
    // Scales 1.0 and 0.5 are exact in fp16: dequant is exact wherever
    // the code was exact, and within scale/2 everywhere.
    const float d = i < 32 ? 1.0F : 0.5F;
    Check(Near(golden_back[i], kGoldenRow[i], d * 0.5F + 1e-6F),
          "golden dequant within scale/2");
  }
  // Determinism: same input, byte-identical output, every time.
  std::uint8_t golden_out2[68] = {};
  Check(QuantizeQ8Row(kGoldenRow, golden_out2) == Q8Status::kOk &&
            std::memcmp(golden_out, golden_out2, 68) == 0,
        "quantize is deterministic");

  // ---- Zero group -------------------------------------------------
  {
    const std::vector<float> zeros(512, 0.0F);
    std::vector<std::uint8_t> packed(Q8RowBytes(512), 0xAB);
    Check(QuantizeQ8Row(zeros, packed.data()) == Q8Status::kOk, "zero row");
    bool all_zero = true;
    for (const std::uint8_t byte : packed) all_zero &= byte == 0;
    Check(all_zero, "zero group stores scale 0 and payload 0");
    std::vector<float> back(512, 1.0F);
    Check(DequantizeQ8Row(packed.data(), back) == Q8Status::kOk, "zero back");
    bool back_zero = true;
    for (const float v : back) back_zero &= v == 0.0F;
    Check(back_zero, "zero group dequantizes to zeros");
  }

  // ---- Geometry refusal + ledger agreement ------------------------
  Check(Q8RowBytes(512) == 544 && Q8RowBytes(1024) == 1088,
        "governor geometries price 544 / 1088");
  Check(Q8RowBytes(512) == KvRowBytes(KvDtype::kQ8_0, 512) &&
            Q8RowBytes(100) == 0 && Q8RowBytes(0) == 0,
        "Q8RowBytes is KvRowBytes, refusal = 0");
  for (const std::size_t bad : {0UL, 33UL, 100UL, 528UL}) {
    std::vector<float> row(bad, 1.0F);
    std::uint8_t out[1088];
    std::memset(out, 0xAB, sizeof(out));
    Check(QuantizeQ8Row(row, out) == Q8Status::kRefusedGeometry,
          "kv_dim % 32 != 0 refused at quantize");
    Check(out[0] == 0xAB, "refused quantize writes nothing");
    std::vector<float> back(bad, 0.0F);
    Check(DequantizeQ8Row(out, back) == Q8Status::kRefusedGeometry,
          "kv_dim % 32 != 0 refused at dequantize");
  }

  // ---- Nonfinite refusal ------------------------------------------
  for (const float bad_value : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
    std::vector<float> row(512, 0.25F);
    row[257] = bad_value;  // middle of a middle block
    std::vector<std::uint8_t> packed(Q8RowBytes(512), 0xAB);
    Check(QuantizeQ8Row(row, packed.data()) == Q8Status::kNonfiniteInput,
          "nonfinite row refused");
    bool untouched = true;
    for (const std::uint8_t byte : packed) untouched &= byte == 0xAB;
    Check(untouched, "nonfinite refusal writes nothing");
    float block[32];
    for (float& v : block) v = 0.5F;
    block[3] = bad_value;
    std::uint8_t codes[32];
    std::memset(codes, 0xAB, sizeof(codes));
    std::uint16_t sbits = 0xBEEF;
    Check(QuantizeQ8Block(block, codes, &sbits) == Q8Status::kNonfiniteInput,
          "nonfinite block refused");
    Check(codes[0] == 0xAB && sbits == 0xBEEF,
          "nonfinite block refusal writes nothing");
  }

  // ---- Clamp: 127, never 128, across an adversarial sweep ----------
  {
    std::vector<float> row(512);
    for (int trial = 0; trial < 200; ++trial) {
      for (float& v : row) v = NextUniform(-1.0F, 1.0F) * 300.0F;
      row[0] = 300.0F;  // amax element: ratio exactly 127
      std::vector<std::uint8_t> packed(Q8RowBytes(512));
      Check(QuantizeQ8Row(row, packed.data()) == Q8Status::kOk, "sweep");
      bool in_range = true;
      for (std::size_t i = 0; i < 512; ++i) {
        const auto code = static_cast<std::int8_t>(packed[Q8PayloadOffset(i / 32) + i % 32]);
        in_range &= code != -128;  // the 127-not-128 trap, exactly
      }
      Check(in_range, "no code ever leaves [-127, 127]");
    }
  }

  // ---- Descriptor offset agreement on randomized geometries -------
  for (const std::size_t dim : {32UL, 64UL, 128UL, 512UL, 1024UL, 2048UL}) {
    std::vector<float> row(dim);
    for (float& v : row) v = NextGaussian() * 2.0F;
    std::vector<std::uint8_t> via_row(Q8RowBytes(dim), 0);
    Check(QuantizeQ8Row(row, via_row.data()) == Q8Status::kOk, "geom row");
    std::vector<std::uint8_t> via_blocks(Q8RowBytes(dim), 0);
    for (std::size_t b = 0; b < Q8BlockCount(dim); ++b) {
      std::uint16_t sbits = 0;
      Check(QuantizeQ8Block(row.data() + b * kQ8BlockValues,
                            via_blocks.data() + Q8PayloadOffset(b),
                            &sbits) == Q8Status::kOk,
            "geom block");
      const std::size_t so = Q8ScaleOffset(dim, b);
      via_blocks[so] = static_cast<std::uint8_t>(sbits & 0xFFU);
      via_blocks[so + 1] = static_cast<std::uint8_t>(sbits >> 8);
    }
    Check(via_row == via_blocks,
          "block API at descriptor offsets == row API bytes");
    Check(Q8ScaleOffset(dim, 0) == dim, "scale plane follows payload plane");
  }

  // ---- Case classes: stats + bound (Veyrunn Gate 1 list) ----------
  {
    ClassStats s;
    std::vector<float> row(512);
    for (int r = 0; r < 8; ++r) {
      for (float& v : row) v = NextUniform(-1.27F, 1.27F);
      RoundTripClass(row, &s, "uniform");
    }
    PrintStats("uniform [-1.27,1.27]", s);
    Check(s.max_abs_err <= 0.010000, "KV-05 bar: max abs err <= 0.010000");
  }
  {
    ClassStats s;
    std::vector<float> row(512);
    for (int r = 0; r < 8; ++r) {
      for (float& v : row) v = NextGaussian();
      RoundTripClass(row, &s, "gaussian");
    }
    PrintStats("gaussian sigma=1", s);
    const double snr = 10.0 * std::log10(s.sum_sq_ref / s.sum_sq_err);
    Check(snr >= 40.0, "gaussian SNR >= 40 dB");
  }
  {
    ClassStats s;  // one outlier poisons its block's scale only
    std::vector<float> row(512, 0.001F);
    row[37] = 100.0F;
    row[400] = -100.0F;
    RoundTripClass(row, &s, "outliers");
    PrintStats("outliers in near-zero", s);
  }
  {
    ClassStats s;  // very small magnitudes: fp16 subnormal scales
    std::vector<float> row(512);
    for (float& v : row) v = NextUniform(-1e-4F, 1e-4F);
    RoundTripClass(row, &s, "tiny");
    PrintStats("tiny magnitudes 1e-4", s);
  }
  {
    ClassStats s;  // scale underflows fp16 to 0: dequant zeros,
    // error bounded by amax (asserted inside RoundTripClass)
    std::vector<float> row(512);
    for (float& v : row) v = NextUniform(-1e-9F, 1e-9F);
    RoundTripClass(row, &s, "underflow");
    PrintStats("scale-underflow 1e-9", s);
    Check(s.max_abs_err <= 1e-9, "underflow class error <= amax");
  }
  {
    ClassStats s;  // large magnitudes: no reconstruction overflow
    std::vector<float> row(512);
    for (float& v : row) v = NextUniform(-60000.0F, 60000.0F);
    RoundTripClass(row, &s, "large");
    PrintStats("large magnitudes 6e4", s);
    std::vector<float> back(512);
    std::vector<std::uint8_t> packed(Q8RowBytes(512));
    Check(QuantizeQ8Row(row, packed.data()) == Q8Status::kOk, "large q");
    Check(DequantizeQ8Row(packed.data(), back) == Q8Status::kOk, "large dq");
    bool finite = true;
    for (const float v : back) finite &= std::isfinite(v);
    Check(finite, "large-magnitude dequant stays finite");
  }
  {
    ClassStats s;  // mixed signs, exact halves everywhere (ties)
    std::vector<float> row(512);
    for (std::size_t i = 0; i < row.size(); ++i)
      row[i] = (i % 2 == 0 ? 1.0F : -1.0F) * static_cast<float>(i % 97) * 0.5F;
    RoundTripClass(row, &s, "ties");
    PrintStats("mixed signs / ties", s);
  }

  std::printf("kv_q8_oracle_test: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
