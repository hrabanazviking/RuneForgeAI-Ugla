// CPU checks of the PSI parser and stall-rate derivation (src/mem,
// types in src/mem/pressure_contract.hpp). The parser takes text, the
// rate deriver takes two snapshots: both are pure, so every W5 failure
// rule is exercised here without procfs. The live reader is checked
// only where /proc/pressure/memory really exists.
#include "src/mem/ledger.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>

namespace {

using gufo::mem::DerivePsiRate;
using gufo::mem::ParsePressure;
using gufo::mem::PsiAvailability;
using gufo::mem::PsiResource;
using gufo::mem::PsiSnapshot;
using gufo::mem::ReadPressureMemory;

// The idle-boot capture from purpleraider (MC4-W5 design, section 1).
constexpr const char* kIdleCapture =
    "some avg10=0.00 avg60=0.04 avg300=1.17 total=12362699\n"
    "full avg10=0.00 avg60=0.04 avg300=1.17 total=12359066\n";

void ParseLiveFormat() {
  const PsiSnapshot snap = ParsePressure(kIdleCapture, PsiResource::kMemory);
  assert(snap.availability == PsiAvailability::kOk);
  assert(snap.resource == PsiResource::kMemory);
  assert(snap.some_avg10_cpc == 0);
  assert(snap.some_avg60_cpc == 4);
  assert(snap.some_avg300_cpc == 117);
  assert(snap.some_total_us == 12362699);
  assert(snap.full_avg300_cpc == 117);
  assert(snap.full_total_us == 12359066);
  assert(!snap.rate_valid);
}

void ParseMatchesKeysByName() {
  // Shuffled key order, an unknown extra key, and an unrecognised third
  // line must not change the result (W5 parsing rules 2 and 6).
  const PsiSnapshot snap = ParsePressure(
      "full total=200 avg300=3.00 avg10=1.00 avg60=2.00 future=9\n"
      "some total=300 avg10=4.00 avg60=5.00 avg300=6.00\n"
      "other avg10=9.99 avg60=9.99 avg300=9.99 total=999\n",
      PsiResource::kCpu);
  assert(snap.availability == PsiAvailability::kOk);
  assert(snap.resource == PsiResource::kCpu);
  assert(snap.full_avg10_cpc == 100 && snap.full_avg60_cpc == 200);
  assert(snap.full_avg300_cpc == 300 && snap.full_total_us == 200);
  assert(snap.some_avg10_cpc == 400 && snap.some_total_us == 300);
}

void ParseDegradesPerLine() {
  // A missing key invalidates only its own line: its fields stay zero
  // (never fabricated from the other line) and the sample is still Ok.
  const PsiSnapshot snap = ParsePressure(
      "some avg10=0.00 avg60=0.04 total=123\n"
      "full avg10=0.00 avg60=0.04 avg300=1.17 total=456\n",
      PsiResource::kMemory);
  assert(snap.availability == PsiAvailability::kOk);
  assert(snap.some_avg10_cpc == 0 && snap.some_total_us == 0);
  assert(snap.full_avg300_cpc == 117 && snap.full_total_us == 456);
  // An out-of-range average invalidates its line the same way.
  const PsiSnapshot over = ParsePressure(
      "some avg10=100.01 avg60=0.00 avg300=0.00 total=1\n"
      "full avg10=0.00 avg60=0.00 avg300=0.00 total=1\n",
      PsiResource::kMemory);
  assert(over.availability == PsiAvailability::kOk);
  assert(over.some_total_us == 0 && over.full_total_us == 1);
  // A negative or garbled total is rejected, never read as zero data:
  // with no other line, the whole sample is unavailable.
  const PsiSnapshot bad_total = ParsePressure(
      "some avg10=0.00 avg60=0.00 avg300=0.00 total=-5\n",
      PsiResource::kMemory);
  assert(bad_total.availability == PsiAvailability::kUnavailable);
}

void ParseUnavailable() {
  const PsiSnapshot empty = ParsePressure("", PsiResource::kIo);
  assert(empty.availability == PsiAvailability::kUnavailable);
  const PsiSnapshot garbage =
      ParsePressure("not psi at all\n", PsiResource::kMemory);
  assert(garbage.availability == PsiAvailability::kUnavailable);
}

PsiSnapshot OkSnapshot(std::uint64_t at_us, std::uint64_t some_total,
                       std::uint64_t full_total) {
  PsiSnapshot snap;
  snap.availability = PsiAvailability::kOk;
  snap.sampled_at_mono_us = at_us;
  snap.some_total_us = some_total;
  snap.full_total_us = full_total;
  return snap;
}

void RateDerivation() {
  // 100 ms of stall over a 1 s interval is a 10% (1000 cpc) rate.
  const PsiSnapshot prev = OkSnapshot(1'000'000, 1'000'000, 500'000);
  PsiSnapshot cur = OkSnapshot(2'000'000, 1'100'000, 500'000);
  DerivePsiRate(&cur, prev);
  assert(cur.rate_valid);
  assert(cur.interval_us == 1'000'000);
  assert(cur.some_rate_cpc == 1000);
  assert(cur.full_rate_cpc == 0);
}

void RateRebases() {
  const PsiSnapshot prev = OkSnapshot(1'000'000, 0, 0);
  // A gap wider than kPsiRateMaxGapUs (5 s) produces no rate.
  PsiSnapshot wide = OkSnapshot(7'000'000, 100'000, 100'000);
  DerivePsiRate(&wide, prev);
  assert(!wide.rate_valid && wide.interval_us == 0);
  // A non-advancing clock produces no rate.
  PsiSnapshot same = OkSnapshot(1'000'000, 100'000, 100'000);
  DerivePsiRate(&same, prev);
  assert(!same.rate_valid);
  // An unavailable previous sample produces no rate.
  PsiSnapshot cur = OkSnapshot(2'000'000, 100'000, 100'000);
  const PsiSnapshot down;
  DerivePsiRate(&cur, down);
  assert(!cur.rate_valid);
  // A resource change produces no rate.
  PsiSnapshot cpu = OkSnapshot(2'000'000, 100'000, 100'000);
  cpu.resource = PsiResource::kCpu;
  DerivePsiRate(&cpu, prev);
  assert(!cpu.rate_valid);
}

void RateClampsAndWraps() {
  // Wrap-safe: the counter crossing 2^64 still yields the true delta.
  const std::uint64_t near_max =
      std::numeric_limits<std::uint64_t>::max() - 400'000;
  const PsiSnapshot prev = OkSnapshot(1'000'000, near_max, near_max);
  PsiSnapshot cur = OkSnapshot(2'000'000, 100'000, 100'000);
  DerivePsiRate(&cur, prev);
  assert(cur.rate_valid && cur.some_rate_cpc == 5000);
  // A delta beyond the interval (accounting anomaly) clamps to 100%.
  const PsiSnapshot low = OkSnapshot(1'000'000, 0, 0);
  PsiSnapshot over = OkSnapshot(2'000'000, 5'000'000, 5'000'000);
  DerivePsiRate(&over, low);
  assert(over.rate_valid && over.some_rate_cpc == 10000);
}

void LiveReader() {
  std::ifstream probe("/proc/pressure/memory");
  if (!probe)
    return;  // No PSI on this host: unavailability is the design, skip.
  const PsiSnapshot snap = ReadPressureMemory();
  assert(snap.availability == PsiAvailability::kOk);
  assert(snap.resource == PsiResource::kMemory);
  assert(snap.sampled_at_mono_us > 0);
}

}  // namespace

int main() {
  ParseLiveFormat();
  ParseMatchesKeysByName();
  ParseDegradesPerLine();
  ParseUnavailable();
  RateDerivation();
  RateRebases();
  RateClampsAndWraps();
  LiveReader();
  std::printf("mem_psi_test: all checks passed\n");
  return 0;
}
