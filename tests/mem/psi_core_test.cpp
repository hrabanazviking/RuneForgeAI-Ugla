// psi_core_test.cpp — MC4-W15 core battery, PSI seam (W10's parser and
// rate derivation in src/mem/ledger.{hpp,cpp}, types from the shared
// contract src/mem/pressure_contract.hpp).
//
// Design under test: MC4-W5 PSI design + W8 joint design section 2.
// The load-bearing rule: missing or malformed data degrades to
// PsiAvailability::kUnavailable (or leaves that line's fields zero) —
// it NEVER fabricates a zero measurement in place of "no data". The
// contract type carries no per-line validity flag; availability is
// kOk when at least one line parsed, and rate_valid covers both rates
// jointly (W10's converged form).
//
// House style (W7): standalone executable, plain checks, -UNDEBUG.

#include "src/mem/ledger.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string_view>

namespace {

using namespace gufo::mem;

int g_checks = 0;
int g_failures = 0;

void Expect(bool ok, const char* what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
  }
}

// The live fixture captured on purpleraider at idle boot (W5 design
// section 7, kernel 7.3.0-15-generic, CONFIG_PSI=y).
constexpr std::string_view kLiveMemory =
    "some avg10=0.00 avg60=0.04 avg300=1.17 total=12362699\n"
    "full avg10=0.00 avg60=0.04 avg300=1.17 total=12359066\n";

void PsiWellFormed() {
  const PsiSnapshot s = ParsePressure(kLiveMemory, PsiResource::kMemory);
  Expect(s.availability == PsiAvailability::kOk, "live fixture parses");
  Expect(s.resource == PsiResource::kMemory, "resource recorded");
  Expect(s.some_avg10_cpc == 0 && s.some_avg60_cpc == 4 &&
             s.some_avg300_cpc == 117,
         "some averages in hundredths of a percent");
  Expect(s.some_total_us == 12362699, "some total in microseconds");
  Expect(s.full_avg10_cpc == 0 && s.full_avg60_cpc == 4 &&
             s.full_avg300_cpc == 117 && s.full_total_us == 12359066,
         "full line parsed independently");
  Expect(!s.rate_valid, "no rate before a second sample");

  // Keys are matched by name, never by position (W5 rule 2).
  const PsiSnapshot shuffled = ParsePressure(
      "some total=42 avg300=3.00 avg10=1.00 avg60=2.00\n",
      PsiResource::kCpu);
  Expect(shuffled.availability == PsiAvailability::kOk &&
             shuffled.some_avg10_cpc == 100 &&
             shuffled.some_avg60_cpc == 200 &&
             shuffled.some_avg300_cpc == 300 &&
             shuffled.some_total_us == 42,
         "key order inside a line does not matter");

  // Unknown keys and unrecognised lines are ignored (W5 rule 3).
  const PsiSnapshot noisy = ParsePressure(
      "some avg10=0.50 avg60=0.50 avg300=0.50 total=7 future=1\n"
      "bogus line here\n",
      PsiResource::kIo);
  Expect(noisy.availability == PsiAvailability::kOk &&
             noisy.some_avg10_cpc == 50 && noisy.some_total_us == 7,
         "unknown keys and lines ignored");

  // Boundary averages: exactly 100.00 is representable; a single
  // fraction digit is accepted ("0.5" == 50 cpc).
  const PsiSnapshot edge = ParsePressure(
      "some avg10=100.00 avg60=0.5 avg300=0.05 total=1\n",
      PsiResource::kMemory);
  Expect(edge.availability == PsiAvailability::kOk &&
             edge.some_avg10_cpc == 10000 && edge.some_avg60_cpc == 50 &&
             edge.some_avg300_cpc == 5,
         "avg 100.00 and short fractions parse exactly");

  // A parsed zero is a REAL zero: availability is kOk and the rate
  // machinery may use it. Zero must never be confused with missing.
  const PsiSnapshot zero = ParsePressure(
      "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
      PsiResource::kMemory);
  Expect(zero.availability == PsiAvailability::kOk &&
             zero.some_total_us == 0,
         "parsed zero is data, not absence");
}

void PsiMissingAndMalformed() {
  // Missing file / empty text: Unavailable, never a fabricated zero.
  const PsiSnapshot empty = ParsePressure("", PsiResource::kMemory);
  Expect(empty.availability == PsiAvailability::kUnavailable,
         "empty text is Unavailable");
  const PsiSnapshot garbage =
      ParsePressure("not psi at all\n", PsiResource::kMemory);
  Expect(garbage.availability == PsiAvailability::kUnavailable,
         "garbage text is Unavailable");

  // A malformed line invalidates only itself (W5 rule 5): here `full`
  // lacks total=, so the full fields stay zero while `some` is used.
  const PsiSnapshot partial = ParsePressure(
      "some avg10=0.10 avg60=0.10 avg300=0.10 total=100\n"
      "full avg10=0.10 avg60=0.10 avg300=0.10\n",
      PsiResource::kMemory);
  Expect(partial.availability == PsiAvailability::kOk &&
             partial.some_total_us == 100,
         "one good line still yields a sample");
  Expect(partial.full_total_us == 0 && partial.full_avg10_cpc == 0,
         "malformed line contributes no values");

  // Both lines bad: the whole sample is Unavailable.
  const PsiSnapshot both_bad = ParsePressure(
      "some avg10=x avg60=0.10 avg300=0.10 total=100\n"
      "full avg10=0.10 avg60=0.10 avg300=0.10 total=-5\n",
      PsiResource::kMemory);
  Expect(both_bad.availability == PsiAvailability::kUnavailable,
         "no valid line means Unavailable");

  // avg above 100.00 is not a percentage: the line is rejected.
  const PsiSnapshot over = ParsePressure(
      "some avg10=100.01 avg60=0.00 avg300=0.00 total=1\n",
      PsiResource::kMemory);
  Expect(over.availability == PsiAvailability::kUnavailable,
         "avg10 above 100.00 rejected");

  // A total that overflows u64 is rejected, not wrapped.
  const PsiSnapshot overflow = ParsePressure(
      "some avg10=0.00 avg60=0.00 avg300=0.00 "
      "total=99999999999999999999999999\n",
      PsiResource::kMemory);
  Expect(overflow.availability == PsiAvailability::kUnavailable,
         "overflowing total rejected");
}

PsiSnapshot Sample(std::uint64_t some_total, std::uint64_t full_total,
                   std::uint64_t at_us) {
  PsiSnapshot s;
  s.availability = PsiAvailability::kOk;
  s.resource = PsiResource::kMemory;
  s.some_total_us = some_total;
  s.full_total_us = full_total;
  s.sampled_at_mono_us = at_us;
  return s;
}

void PsiRateDerivation() {
  // First sample: no previous sample, no rate — the sample RE-BASES
  // (W5 section 4.2). An unavailable previous sample behaves the same.
  {
    PsiSnapshot cur = Sample(1000000, 500000, 1000000);
    const PsiSnapshot prev;  // default: kUnavailable
    DerivePsiRate(&cur, prev);
    Expect(!cur.rate_valid, "first sample re-bases: no rate");
  }
  // Ordinary derivation: 100 ms of stall over a 1 s interval is 10%
  // == 1000 cpc; 50 ms full stall is 500 cpc.
  {
    const PsiSnapshot prev = Sample(1000000, 500000, 1000000);
    PsiSnapshot cur = Sample(1100000, 550000, 2000000);
    DerivePsiRate(&cur, prev);
    Expect(cur.rate_valid && cur.some_rate_cpc == 1000 &&
               cur.full_rate_cpc == 500,
           "rate is total-delta over wall interval");
    Expect(cur.interval_us == 1000000, "interval recorded");
  }
  // Counter wrap: totals are u64 microseconds since boot and the
  // delta is unsigned wrap-safe (W5 section 4.2). Previous total sits
  // 250 ms before the wrap; current is 250 ms past it; over a 1 s
  // interval that is a 500 ms delta == 5000 cpc.
  {
    const std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    const PsiSnapshot prev = Sample(kMax - 250000 + 1, 7000, 1000000);
    PsiSnapshot cur = Sample(250000, 7000, 2000000);
    DerivePsiRate(&cur, prev);
    Expect(cur.rate_valid && cur.some_rate_cpc == 5000,
           "counter wrap: unsigned delta survives the wrap");
    Expect(cur.full_rate_cpc == 0, "unchanged full total rates zero");
  }
  // A gap wider than 5 s re-bases instead of averaging blind.
  {
    const PsiSnapshot prev = Sample(0, 0, 1000000);
    PsiSnapshot cur = Sample(100000, 100000, 1000000 + 5000001);
    DerivePsiRate(&cur, prev);
    Expect(!cur.rate_valid, "gap over 5 s re-bases: no rate");
  }
  // Non-advancing clock: no rate (and no divide by zero).
  {
    const PsiSnapshot prev = Sample(0, 0, 2000000);
    PsiSnapshot cur = Sample(100000, 100000, 2000000);
    DerivePsiRate(&cur, prev);
    Expect(!cur.rate_valid, "same-timestamp pair yields no rate");
  }
  // Resource change re-bases: a memory total never rates against cpu.
  {
    PsiSnapshot prev = Sample(0, 0, 1000000);
    prev.resource = PsiResource::kCpu;
    PsiSnapshot cur = Sample(100000, 100000, 2000000);
    DerivePsiRate(&cur, prev);
    Expect(!cur.rate_valid, "resource change re-bases");
  }
  // Accounting anomaly: a stall delta beyond the wall interval clamps
  // to 100% (10000 cpc) and is still a rate (W5 section 4.3).
  {
    const PsiSnapshot prev = Sample(0, 0, 1000000);
    PsiSnapshot cur = Sample(2000000, 0, 2000000);
    DerivePsiRate(&cur, prev);
    Expect(cur.rate_valid && cur.some_rate_cpc == 10000,
           "delta beyond interval clamps to 100 percent");
    Expect(cur.full_rate_cpc == 0, "zero full delta rates zero");
  }
  // An unavailable CURRENT sample never gains a rate either.
  {
    const PsiSnapshot prev = Sample(0, 0, 1000000);
    PsiSnapshot cur = Sample(100000, 100000, 2000000);
    cur.availability = PsiAvailability::kUnavailable;
    DerivePsiRate(&cur, prev);
    Expect(!cur.rate_valid, "unavailable current sample: no rate");
  }
}

}  // namespace

int main() {
  PsiWellFormed();
  PsiMissingAndMalformed();
  PsiRateDerivation();
  std::fprintf(stderr, "psi_core_test: %d checks, %d failures\n", g_checks,
               g_failures);
  return g_failures == 0 ? 0 : 1;
}
