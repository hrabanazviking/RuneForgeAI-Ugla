// KQ-5 focused harness: StateAccount::BytesForKvDtype (the KQ-2
// account re-pricing primitive, carried forward from
// yrsa/m4-kv-kq-ledger @ 70c07037) priced against hand-computed,
// page-rounded figures and against accounts built directly from the
// target dtype's shapes (allocator truth). Pricing only: this test
// touches no admission, probe or kernel capability.
//
// Page = mem::kPageBytes = 2 MiB = 2097152. RegionPageBytes rounds
// each segment's written span up to whole pages; every figure below
// is that arithmetic done by hand.
#include <cstddef>
#include <iostream>
#include <limits>
#include <string>

#include "src/mem/account.hpp"
#include "src/mem/kv_dtype_policy.hpp"
#include "src/mem/ledger.hpp"

namespace {
using namespace gufo::mem;
constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kPage = kPageBytes;  // 2097152
std::size_t checks = 0;
std::size_t failures = 0;
void Check(bool ok, const std::string& name) {
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL " << name << "\n";
  }
}
void CheckEq(std::size_t got, std::size_t want, const std::string& name) {
  ++checks;
  if (got != want) {
    ++failures;
    std::cout << "FAIL " << name << ": got " << got << " want " << want
              << "\n";
  }
}
void Add(StateAccount& account, const RegionShape& shape,
         std::size_t tokens_per_row = 1) {
  account.AddRegion(shape, tokens_per_row, [](std::size_t) {});
}
}  // namespace

int main() {
  // Raw row figures the hand computation rests on.
  CheckEq(KvRowBytes(KvDtype::kFp16, 512), 1024, "fp16 row 512");
  CheckEq(KvRowBytes(KvDtype::kQ8_0, 512), 544, "q8_0 row 512");
  CheckEq(KvRowBytes(KvDtype::kQ4_0, 512), 288, "q4_0 row 512");
  CheckEq(KvRowBytes(KvDtype::kFp16, 1024), 2048, "fp16 row 1024");
  CheckEq(KvRowBytes(KvDtype::kQ8_0, 1024), 1088, "q8_0 row 1024");
  CheckEq(KvRowBytes(KvDtype::kQ4_0, 1024), 576, "q4_0 row 1024");

  // Account A, kv_dim 512: one KV region (fp16 row 1024) plus one
  // non-KV region (row 8192) that re-pricing must leave untouched.
  StateAccount a(0);
  Add(a, {.row_bytes = 1024, .rows = 8192, .segments = 1});
  Add(a, {.row_bytes = 8192, .rows = 8192, .segments = 1});
  CheckEq(a.BytesFor(0), 0, "A fp16 t=0");
  CheckEq(a.BytesForKvDtype(0, KvDtype::kQ8_0, 512), 0, "A q8 t=0");
  // t=100: KV 100*1024 -> 1 page; other 100*8192 -> 1 page.
  CheckEq(a.BytesFor(100), 2 * kPage, "A fp16 t=100");
  // t=100 at q8_0: KV 100*544 -> still 1 page; total unchanged.
  CheckEq(a.BytesForKvDtype(100, KvDtype::kQ8_0, 512), 2 * kPage,
          "A q8 t=100");
  // t=8192: KV fp16 8192*1024 = 4 pages; other 8192*8192 = 32 pages.
  CheckEq(a.BytesFor(8192), 36 * kPage, "A fp16 t=8192");
  // q8_0: 8192*544 = 4456448 -> 3 pages; total 35 pages.
  CheckEq(a.BytesForKvDtype(8192, KvDtype::kQ8_0, 512), 35 * kPage,
          "A q8 t=8192 hand-computed");
  // q4_0: 8192*288 = 2359296 -> 2 pages; total 34 pages.
  CheckEq(a.BytesForKvDtype(8192, KvDtype::kQ4_0, 512), 34 * kPage,
          "A q4 t=8192 hand-computed");

  // Account B, kv_dim 1024: KV region only (fp16 row 2048).
  StateAccount b(0);
  Add(b, {.row_bytes = 2048, .rows = 8192, .segments = 1});
  CheckEq(b.BytesFor(8192), 8 * kPage, "B fp16 t=8192");
  // q8_0: 8192*1088 = 8912896 -> 5 pages.
  CheckEq(b.BytesForKvDtype(8192, KvDtype::kQ8_0, 1024), 5 * kPage,
          "B q8 t=8192 hand-computed");
  // q4_0: 8192*576 = 4718592 -> 3 pages.
  CheckEq(b.BytesForKvDtype(8192, KvDtype::kQ4_0, 1024), 3 * kPage,
          "B q4 t=8192 hand-computed");
  CheckEq(b.BytesForKvDtype(1, KvDtype::kQ8_0, 1024), kPage, "B q8 t=1");

  // fp16 re-pricing is the identity on the live account, both
  // geometries, across the sweep (the KQ-5 byte-identical guarantee
  // at the account level).
  for (std::size_t t : {0, 1, 2, 100, 1023, 1024, 2048, 4095, 4096, 8192}) {
    CheckEq(a.BytesForKvDtype(t, KvDtype::kFp16, 512), a.BytesFor(t),
            "A fp16 identity t=" + std::to_string(t));
    CheckEq(b.BytesForKvDtype(t, KvDtype::kFp16, 1024), b.BytesFor(t),
            "B fp16 identity t=" + std::to_string(t));
  }

  // Diagonal truth: an account built directly from q8_0/q4_0 shapes
  // prices exactly what BytesForKvDtype re-prices the fp16 account
  // to -- including a segmented KV region (segments=4) and a margin.
  for (KvDtype dtype : {KvDtype::kQ8_0, KvDtype::kQ4_0}) {
    StateAccount fp16(256);
    Add(fp16, {.row_bytes = 1024, .rows = 8192, .segments = 4});
    Add(fp16, {.row_bytes = 8192, .rows = 8192, .segments = 1});
    StateAccount direct(256);
    Add(direct, {.row_bytes = KvRowBytes(dtype, 512),
                 .rows = 8192,
                 .segments = 4});
    Add(direct, {.row_bytes = 8192, .rows = 8192, .segments = 1});
    for (std::size_t t : {0, 1, 100, 1024, 4096, 8192})
      CheckEq(fp16.BytesForKvDtype(t, dtype, 512), direct.BytesFor(t),
              "diagonal t=" + std::to_string(t));
  }

  // A non-KV-only account is untouched by re-pricing at any dtype.
  StateAccount other(0);
  Add(other, {.row_bytes = 8192, .rows = 8192, .segments = 1});
  for (std::size_t t : {0, 100, 8192})
    CheckEq(other.BytesForKvDtype(t, KvDtype::kQ8_0, 512),
            other.BytesFor(t), "non-KV untouched t=" + std::to_string(t));

  // Refusal is SIZE_MAX, never 0/free: kv_dim 100 is not divisible by
  // 32, so neither quantized dtype can represent it -- at any token
  // count, including zero (KQ-2 semantics: the row refusal precedes
  // the token arithmetic). fp16 represents kv_dim 100 (row 200) and
  // prices the matching region normally.
  StateAccount d(0);
  Add(d, {.row_bytes = 200, .rows = 4096, .segments = 2});
  CheckEq(d.BytesForKvDtype(100, KvDtype::kQ8_0, 100), kMax,
          "q8 kv_dim=100 refused");
  CheckEq(d.BytesForKvDtype(100, KvDtype::kQ4_0, 100), kMax,
          "q4 kv_dim=100 refused");
  CheckEq(d.BytesForKvDtype(0, KvDtype::kQ8_0, 100), kMax,
          "q8 kv_dim=100 refused at t=0");
  CheckEq(d.BytesForKvDtype(100, KvDtype::kFp16, 100), d.BytesFor(100),
          "fp16 kv_dim=100 prices");
  Check(d.BytesForKvDtype(100, KvDtype::kFp16, 100) != kMax,
        "fp16 kv_dim=100 not refused");

  std::cout << "kv_dtype_pricing: " << checks << " checks, " << failures
            << " failures\n";
  if (failures != 0) {
    std::cout << "RESULT FAIL\n";
    return 1;
  }
  std::cout << "RESULT PASS\n";
  return 0;
}
