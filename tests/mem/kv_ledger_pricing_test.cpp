// KQ-2 assertion harness: ledger pricing for quantized KV dtypes.
//
// The claim under test: a reservation priced through
// kv_ledger_pricing.hpp (KvPairReservationBytes) and a live fp16
// account re-priced through StateAccount::BytesForKvDtype both equal,
// byte for byte, the BytesFor of an account built DIRECTLY from the
// target dtypes' shapes (allocator truth). Any mismatch is a hard
// failure: the process exits nonzero and prints the failing count.
//
// Sweep: tokens 1..2050 (every value) plus block boundaries +/-1
// around multiples of 1024/4096 and the large counts 32768, 131072,
// 262144, 524288, 999999, 1000000 (and 0); geometries kv_dim in
// {512, 512, 1024} (two distinct 512-wide models in the KQ-1 table),
// layers {1, 4, 28}, segments {1, 2}, margin_tokens {0, 256}; all 9
// (k_dtype, v_dtype) pairs. Each geometry also carries non-KV regions
// (a wide context region, a compressed region at tokens_per_row=4 and
// a fixed-size region) that pricing must leave untouched.
#include "src/mem/kv_ledger_pricing.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "src/mem/account.hpp"
#include "src/mem/kv_dtype_policy.hpp"

namespace {
using namespace gufo::mem;
constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
std::size_t checks = 0;
std::size_t failures = 0;
void Check(bool ok, const std::string& name) {
  ++checks;
  if (!ok) {
    ++failures;
    if (failures <= 20)
      std::cout << "FAIL " << name << "\n";
  }
}
void CheckEq(std::size_t got, std::size_t want, const std::string& name) {
  ++checks;
  if (got != want) {
    ++failures;
    if (failures <= 20)
      std::cout << "FAIL " << name << ": got " << got << " want " << want
                << "\n";
  }
}

constexpr std::size_t kRows = 1100000;  // > max tokens + margin below

// Region templates for one geometry. K and V are single regions whose
// segments span layers*segments (the DeclareState collapsed layout);
// their fp16 row is kv_dim*2 by construction.
struct Geometry {
  std::size_t kv_dim;
  std::size_t layers;
  std::size_t segments;
  std::size_t margin;
};
PricedRegion KTemplate(const Geometry& g) {
  return {{.row_bytes = g.kv_dim * 2,
           .rows = kRows,
           .segments = g.layers * g.segments,
           .segment_stride = 0},
          1};
}
PricedRegion VTemplate(const Geometry& g) {
  return KTemplate(g);
}
std::vector<PricedRegion> OtherRegions(const Geometry& g) {
  (void)g;
  return {
      // Wide non-KV context region (row != kv_dim*2 for every swept
      // kv_dim: 8192 vs 1024/2048).
      {{.row_bytes = 8192, .rows = kRows, .segments = 1, .segment_stride = 0},
       1},
      // Compressed region: 4 tokens per row, narrow row.
      {{.row_bytes = 96, .rows = kRows, .segments = 2, .segment_stride = 0}, 4},
      // Fixed-size region: one row regardless of tokens (tokens_per_row
      // far above the sweep), priced unchanged like any other region.
      {{.row_bytes = 12345, .rows = 1, .segments = 1, .segment_stride = 0},
       std::size_t{1000000000}},
  };
}

// Allocator truth: regions built directly from dtype shapes, added
// to `account` (StateAccount is immovable: build in place).
void BuildAccount(StateAccount& account, const Geometry& g, KvDtype k_dtype,
                  KvDtype v_dtype) {
  const auto add = [&account](const PricedRegion& r) {
    account.AddRegion(r.shape, r.tokens_per_row, [](std::size_t) {});
  };
  PricedRegion k = KTemplate(g);
  k.shape.row_bytes = KvRowBytes(k_dtype, g.kv_dim);
  add(k);
  PricedRegion v = VTemplate(g);
  v.shape.row_bytes = KvRowBytes(v_dtype, g.kv_dim);
  add(v);
  for (const auto& r : OtherRegions(g))
    add(r);
}

std::vector<std::size_t> TokenSweep() {
  std::set<std::size_t> tokens;
  tokens.insert(0);
  for (std::size_t t = 1; t <= 2050; ++t)
    tokens.insert(t);
  for (std::size_t base : {1024, 2048, 4096, 8192, 16384})
    for (long d = -1; d <= 1; ++d)
      tokens.insert(base + d);
  for (std::size_t t :
       {32767, 32768, 32769, 131072, 262144, 524288, 999999, 1000000})
    tokens.insert(t);
  return {tokens.begin(), tokens.end()};
}

std::string Ctx(const Geometry& g, KvDtype k, KvDtype v, std::size_t t) {
  return "kv_dim=" + std::to_string(g.kv_dim) +
         " layers=" + std::to_string(g.layers) +
         " seg=" + std::to_string(g.segments) +
         " margin=" + std::to_string(g.margin) +
         " k=" + std::string(KvDtypeLogName(k)) +
         " v=" + std::string(KvDtypeLogName(v)) +
         " tokens=" + std::to_string(t);
}

void RawTable() {
  // GGML block figures (W07 1.3), kv_dim 512: q8_0 row 544 B.
  CheckEq(KvRowBytes(KvDtype::kQ8_0, 512), 544, "q8_0 row 512");
  CheckEq(KvRowBytes(KvDtype::kQ4_0, 512), 288, "q4_0 row 512");
  CheckEq(KvRowBytes(KvDtype::kFp16, 512), 1024, "fp16 row 512");
  // K+V raw per token per layer at q8_0/q8_0, kv_dim 512: 1088 B.
  CheckEq(KvPairRawBytes(1, 1, 512, KvDtype::kQ8_0, KvDtype::kQ8_0), 1088,
          "q8 pair raw 1x1x512");
  CheckEq(KvPairRawBytes(1000, 28, 512, KvDtype::kQ8_0, KvDtype::kQ8_0),
          1000 * 28 * 1088, "q8 pair raw scales");
  CheckEq(KvPairRawBytes(7, 3, 512, KvDtype::kQ8_0, KvDtype::kQ4_0),
          7 * 3 * (544 + 288), "mixed pair raw");
  // Refusal is SIZE_MAX, never 0/free; overflow saturates to SIZE_MAX.
  CheckEq(KvRowBytes(KvDtype::kQ8_0, 100), 0, "q8 row refused kv_dim=100");
  CheckEq(KvPairRawBytes(10, 2, 100, KvDtype::kQ8_0, KvDtype::kQ8_0), kMax,
          "raw refused -> SIZE_MAX");
  CheckEq(KvPairRawBytes(kMax, 28, 512, KvDtype::kQ8_0, KvDtype::kQ8_0), kMax,
          "raw overflow saturates");
  CheckEq(CheckedAddSat(kMax - 1, 2), kMax, "CheckedAddSat");
  CheckEq(CheckedMulSat(kMax / 2 + 1, 2), kMax, "CheckedMulSat");
  // PriceKvRegion substitutes exactly KvRowBytes and nothing else.
  const RegionShape in{
      .row_bytes = 999, .rows = 5, .segments = 3, .segment_stride = 7};
  const RegionShape out = PriceKvRegion(in, KvDtype::kQ8_0, 512);
  Check(out.row_bytes == 544 && out.rows == 5 && out.segments == 3 &&
            out.segment_stride == 7,
        "PriceKvRegion substitution");
}

void Refusals() {
  const Geometry g{.kv_dim = 100, .layers = 2, .segments = 1, .margin = 0};
  StateAccount account(0);
  account.AddRegion(
      {.row_bytes = 200, .rows = 4096, .segments = 2, .segment_stride = 0}, 1,
      [](std::size_t) {});
  CheckEq(account.BytesForKvDtype(100, KvDtype::kQ8_0, 100), kMax,
          "BytesForKvDtype refused -> SIZE_MAX");
  CheckEq(KvPairReservationBytes({KTemplate(g)}, {VTemplate(g)}, {}, 0, 100,
                                 KvDtype::kQ8_0, KvDtype::kQ8_0, 100),
          kMax, "KvPairReservationBytes refused -> SIZE_MAX");
  // fp16 represents kv_dim=100, so the same geometry prices normally.
  Check(account.BytesForKvDtype(100, KvDtype::kFp16, 100) != kMax,
        "fp16 kv_dim=100 priceable");
}

}  // namespace

int main() {
  RawTable();
  Refusals();
  const std::vector<std::size_t> tokens = TokenSweep();
  const std::vector<KvDtype> dtypes = {KvDtype::kFp16, KvDtype::kQ8_0,
                                       KvDtype::kQ4_0};
  std::size_t geometries = 0;
  for (std::size_t kv_dim : {512, 512, 1024})
    for (std::size_t layers : {1, 4, 28})
      for (std::size_t segments : {1, 2})
        for (std::size_t margin : {0, 256}) {
          const Geometry g{.kv_dim = kv_dim,
                           .layers = layers,
                           .segments = segments,
                           .margin = margin};
          ++geometries;
          StateAccount fp16(g.margin);
          BuildAccount(fp16, g, KvDtype::kFp16, KvDtype::kFp16);
          const std::vector<PricedRegion> k_regions = {KTemplate(g)};
          const std::vector<PricedRegion> v_regions = {VTemplate(g)};
          const std::vector<PricedRegion> others = OtherRegions(g);
          for (KvDtype k_dtype : dtypes) {
            // Diagonal truth is built once per (geometry, k_dtype) and
            // reused for the BytesForKvDtype diagonal checks.
            StateAccount diag(g.margin);
            BuildAccount(diag, g, k_dtype, k_dtype);
            for (KvDtype v_dtype : dtypes) {
              StateAccount truth(g.margin);
              BuildAccount(truth, g, k_dtype, v_dtype);
              for (std::size_t t : tokens) {
                CheckEq(KvPairReservationBytes(k_regions, v_regions, others,
                                               g.margin, t, k_dtype, v_dtype,
                                               g.kv_dim),
                        truth.BytesFor(t),
                        "pair reservation " + Ctx(g, k_dtype, v_dtype, t));
              }
            }
            for (std::size_t t : tokens)
              CheckEq(
                  fp16.BytesForKvDtype(t, k_dtype, g.kv_dim), diag.BytesFor(t),
                  "BytesForKvDtype diagonal " + Ctx(g, k_dtype, k_dtype, t));
          }
          // fp16 re-pricing is the identity on the live account.
          for (std::size_t t : tokens)
            CheckEq(fp16.BytesForKvDtype(t, KvDtype::kFp16, g.kv_dim),
                    fp16.BytesFor(t),
                    "fp16 identity tokens=" + std::to_string(t));
        }
  std::cout << "kv_ledger_pricing: " << checks << " checks, " << failures
            << " failures, " << geometries << " geometries, " << tokens.size()
            << " token values\n";
  if (failures != 0) {
    std::cout << "RESULT FAIL\n";
    return 1;
  }
  std::cout << "RESULT PASS\n";
  return 0;
}
