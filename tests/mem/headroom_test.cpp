// GPU checks of the headroom sampler (src/core/hip/headroom.hpp) on the
// current device: real MemGetInfo / meminfo / PSI readings, the refresh
// throttle, the separate 1 s PSI cadence, the governing-usage formula,
// the budget fraction, and PSI degradation. The readings are the real
// machine's - relationships are asserted, not exact values.
#include <hip/hip_runtime.h>

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>

#include "src/core/hip/headroom.hpp"
#include "src/core/hip/state_memory.hpp"
#include "src/mem/ledger.hpp"
#include "src/mem/pressure_contract.hpp"

namespace {

using gufo::hip::HeadroomBudget;
using gufo::hip::HeadroomSampler;
using gufo::hip::HeadroomSamplerConfig;
using gufo::mem::PsiAvailability;
using gufo::mem::PsiSnapshot;

using Clock = std::chrono::steady_clock;

std::uint64_t MonoUs(Clock::time_point at) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          at.time_since_epoch())
          .count());
}

bool PsiFileExists() {
  std::ifstream probe("/proc/pressure/memory");
  return probe.good();
}

void ThrottleAndLiveReadings() {
  HeadroomSampler sampler;
  assert(!sampler.HasSample());
  assert(sampler.Latest().sequence == 0);
  assert(sampler.RefreshInterval() ==
         gufo::hip::kDefaultHeadroomRefreshInterval);

  const auto t0 = Clock::now();
  assert(sampler.RefreshIfDue(t0));
  assert(sampler.HasSample());
  const auto first = sampler.Latest();
  assert(first.sequence == 1);
  assert(first.sampled_at == t0);
  // Real device readings.
  assert(first.heap_free_bytes.has_value());
  assert(*first.heap_free_bytes > 0);
  // Governing usage (W8 section 1): GTT used + promises not yet resident.
  // With MemGetInfo's promise-adjusted free this is the identity
  // usage + free == heap total; check it against an independent reading
  // with slack for other activity on the box.
  std::size_t free2 = 0, total2 = 0;
  assert(gufo::mem::MemGetInfo(&free2, &total2) == hipSuccess);
  const std::int64_t drift = static_cast<std::int64_t>(first.usage_bytes) +
                             static_cast<std::int64_t>(*first.heap_free_bytes) -
                             static_cast<std::int64_t>(total2);
  assert(drift > -(std::int64_t{512} << 20) &&
         drift < (std::int64_t{512} << 20));
  assert(first.usage_bytes >=
         gufo::mem::StateLedger::Process().OutstandingBytes());
  // Real host readings; MemFree never exceeds MemAvailable.
  assert(first.host_free_bytes.has_value());
  assert(first.mem_available_bytes.has_value());
  assert(*first.mem_available_bytes > 0);
  assert(*first.host_free_bytes <= *first.mem_available_bytes);
  // First PSI sample: live where the file exists, stamped at t0, no rate.
  if (PsiFileExists()) {
    assert(first.psi_memory.availability == PsiAvailability::kOk);
  }
  assert(first.psi_memory.sampled_at_mono_us == MonoUs(t0));
  assert(!first.psi_memory.rate_valid);
  // No budget issued: fraction stays meaningless at zero.
  assert(first.target_t_bytes == 0 && first.usage_fraction_of_t == 0.0);
  // Tripwire feeds are the governor's; the sampler leaves them empty.
  assert(!first.restore_rate_per_s.has_value());
  assert(!first.evict_fault_events_10s.has_value());

  // Inside the 250 ms window the latch holds: no refresh, same sequence.
  assert(!sampler.RefreshIfDue(t0 + std::chrono::milliseconds(50)));
  assert(sampler.Latest().sequence == 1);
}

void PsiCadenceIsOneSecond() {
  HeadroomSampler sampler;
  const auto t0 = Clock::now();
  assert(sampler.RefreshIfDue(t0));
  const auto first = sampler.Latest();
  // A refresh 300 ms later is past the refresh cadence but inside the
  // PSI cadence: the PSI sample is carried forward untouched.
  assert(sampler.RefreshIfDue(t0 + std::chrono::milliseconds(300)));
  const auto carried = sampler.Latest();
  assert(carried.sequence == 2);
  assert(carried.psi_memory.sampled_at_mono_us ==
         first.psi_memory.sampled_at_mono_us);
  assert(carried.psi_memory.some_total_us == first.psi_memory.some_total_us);
  assert(!carried.psi_memory.rate_valid);
  // Past 1 s the PSI source is re-read and the rate derives over the
  // full PSI interval, not the 250 ms refresh interval.
  assert(sampler.RefreshIfDue(t0 + std::chrono::milliseconds(1100)));
  const auto third = sampler.Latest();
  assert(third.psi_memory.sampled_at_mono_us ==
         MonoUs(t0 + std::chrono::milliseconds(1100)));
  if (PsiFileExists()) {
    assert(third.psi_memory.rate_valid);
    assert(third.psi_memory.interval_us == 1'100'000);
    assert(third.psi_memory.some_rate_cpc <= 10000);
  }
}

void BudgetFraction() {
  HeadroomSampler sampler;
  const auto t0 = Clock::now();
  assert(sampler.RefreshIfDue(t0));
  std::size_t free_b = 0, total_b = 0;
  assert(gufo::mem::MemGetInfo(&free_b, &total_b) == hipSuccess);
  const auto total = static_cast<std::uint64_t>(total_b);
  const HeadroomBudget budget{.budget_c_bytes = total,
                              .reserve_r_bytes = total / 10,
                              .target_t_bytes = total / 2,
                              .hard_stop_s_bytes = total - total / 25};
  sampler.SetBudget(budget);
  assert(sampler.Budget().target_t_bytes == total / 2);
  assert(sampler.RefreshIfDue(t0 + std::chrono::milliseconds(300)));
  const auto snap = sampler.Latest();
  assert(snap.budget_c_bytes == total);
  assert(snap.target_t_bytes == total / 2);
  assert(snap.hard_stop_s_bytes == budget.hard_stop_s_bytes);
  // The fraction is governing usage over T, unclamped (W8 section 1).
  const double expected = static_cast<double>(snap.usage_bytes) /
                          static_cast<double>(total / 2);
  assert(snap.usage_fraction_of_t == expected);
  assert(snap.usage_fraction_of_t >= 0.0);
}

void IntervalClampedToBand() {
  HeadroomSamplerConfig fast;
  fast.refresh_interval = std::chrono::milliseconds(5);
  HeadroomSampler sampler(fast);
  assert(sampler.RefreshInterval() ==
         gufo::hip::kMinHeadroomRefreshInterval);
  const auto t0 = Clock::now();
  assert(sampler.RefreshIfDue(t0));
  assert(!sampler.RefreshIfDue(t0 + std::chrono::milliseconds(50)));
  assert(sampler.RefreshIfDue(t0 + std::chrono::milliseconds(150)));

  HeadroomSamplerConfig slow;
  slow.refresh_interval = std::chrono::seconds(60);
  HeadroomSampler slow_sampler(slow);
  assert(slow_sampler.RefreshInterval() ==
         gufo::hip::kMaxHeadroomRefreshInterval);
  assert(slow_sampler.RefreshIfDue(t0));
  assert(!slow_sampler.RefreshIfDue(t0 + std::chrono::milliseconds(500)));
  assert(slow_sampler.RefreshIfDue(t0 + std::chrono::milliseconds(1500)));
}

void PsiDegradesNeverAborts() {
  HeadroomSampler sampler;
  sampler.SetPressureReaderForTesting([] {
    PsiSnapshot snap;  // availability defaults to kUnavailable
    return snap;
  });
  const auto t0 = Clock::now();
  assert(sampler.RefreshIfDue(t0));
  const auto snap = sampler.Latest();
  // The snapshot is still produced, heap and host readings intact, and
  // the absence reaches the consumer as the availability field itself -
  // never as a zeroed Ok sample.
  assert(snap.heap_free_bytes.has_value());
  assert(snap.mem_available_bytes.has_value());
  assert(snap.psi_memory.availability == PsiAvailability::kUnavailable);
  assert(!snap.psi_memory.rate_valid);
  // Past the PSI cadence the reader is consulted again; still
  // unavailable, still no rate, still no abort.
  assert(sampler.RefreshIfDue(t0 + std::chrono::milliseconds(1200)));
  const auto later = sampler.Latest();
  assert(later.psi_memory.availability == PsiAvailability::kUnavailable);
  assert(!later.psi_memory.rate_valid);
}

}  // namespace

int main() {
  ThrottleAndLiveReadings();
  PsiCadenceIsOneSecond();
  BudgetFraction();
  IntervalClampedToBand();
  PsiDegradesNeverAborts();
  std::printf("mem_headroom_test: all checks passed\n");
  return 0;
}
