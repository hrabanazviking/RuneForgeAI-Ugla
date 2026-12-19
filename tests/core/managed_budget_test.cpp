#include "src/core/hip/detail/managed_budget.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

namespace {

void Expect(bool condition, const char* message) {
  if (condition)
    return;
  std::cerr << message << '\n';
  std::abort();
}

}  // namespace

int main() {
  using gufo::hip::detail::ChargeManagedPlacement;
  using gufo::hip::detail::ManagedFallbackCounter;
  using gufo::hip::detail::ManagedPlacementCounter;
  using gufo::hip::detail::ParseManagedFallbackCeilingMb;
  using gufo::hip::detail::RollbackManagedFallbackReservation;
  using gufo::hip::detail::TryReserveManagedFallback;
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();

  Expect(&ManagedFallbackCounter() == &ManagedFallbackCounter(),
         "fallback counter is a single function-local static");
  Expect(&ManagedPlacementCounter() == &ManagedPlacementCounter(),
         "placement counter is a single function-local static");
  Expect(&ManagedFallbackCounter() != &ManagedPlacementCounter(),
         "fallback and placement counters are distinct");

  // Exact fit is allowed; one byte over is denied and changes nothing.
  {
    std::atomic<std::uint64_t> counter{0};
    const auto exact = TryReserveManagedFallback(counter, 100, 100);
    Expect(exact.allowed, "exact fit at the ceiling is allowed");
    Expect(exact.total_after == 100, "exact fit reports the new total");
    Expect(counter.load() == 100, "exact fit charges the counter");
    const auto over = TryReserveManagedFallback(counter, 1, 100);
    Expect(!over.allowed, "one byte over the ceiling is denied");
    Expect(over.total_after == 100, "denial reports the current total");
    Expect(counter.load() == 100, "denial leaves the counter unchanged");
    const auto zero = TryReserveManagedFallback(counter, 0, 100);
    Expect(zero.allowed, "zero bytes at a full ceiling is allowed");
    Expect(zero.total_after == 100, "zero bytes reports the current total");
    Expect(counter.load() == 100, "zero bytes charges nothing");
    RollbackManagedFallbackReservation(counter, 40);
    Expect(counter.load() == 60, "rollback subtracts the reservation");
    const auto refit = TryReserveManagedFallback(counter, 40, 100);
    Expect(refit.allowed && refit.total_after == 100,
           "rolled-back room can be reserved again");
  }

  // Ceiling 0 is unlimited, saturating at UINT64_MAX.
  {
    std::atomic<std::uint64_t> counter{0};
    const auto big = TryReserveManagedFallback(counter, 1ull << 40, 0);
    Expect(big.allowed && big.total_after == (1ull << 40),
           "ceiling 0 allows an arbitrarily large reservation");
    std::atomic<std::uint64_t> near_max{kMax - 10};
    const auto saturated = TryReserveManagedFallback(near_max, 20, 0);
    Expect(saturated.allowed, "unlimited overflow saturates, not denies");
    Expect(saturated.total_after == kMax, "unlimited total saturates");
    Expect(near_max.load() == kMax, "unlimited counter saturates");
  }

  // A capped reservation that would overflow is denied, counter unchanged.
  {
    std::atomic<std::uint64_t> counter{kMax - 10};
    const auto denied = TryReserveManagedFallback(counter, 20, kMax);
    Expect(!denied.allowed, "capped overflow is denied");
    Expect(denied.total_after == kMax - 10,
           "capped overflow denial reports the current total");
    Expect(counter.load() == kMax - 10,
           "capped overflow denial leaves the counter unchanged");
  }

  // Placement charging saturates and otherwise adds plainly.
  {
    std::atomic<std::uint64_t> counter{7};
    ChargeManagedPlacement(counter, 5);
    Expect(counter.load() == 12, "placement charge adds bytes");
    std::atomic<std::uint64_t> near_max{kMax - 5};
    ChargeManagedPlacement(near_max, 10);
    Expect(near_max.load() == kMax, "placement charge saturates");
  }

  // Strict ceiling parsing: value is bytes, 0 means unlimited to callers.
  {
    const auto parsed = ParseManagedFallbackCeilingMb("1024");
    Expect(parsed.has_value() && *parsed == (1024ull << 20),
           "1024 MiB parses to bytes");
    const auto zero = ParseManagedFallbackCeilingMb("0");
    Expect(zero.has_value() && *zero == 0, "0 parses to 0 bytes");
    Expect(!ParseManagedFallbackCeilingMb("").has_value(),
           "empty string is invalid");
    Expect(!ParseManagedFallbackCeilingMb("abc").has_value(),
           "non-digit first character is invalid");
    Expect(!ParseManagedFallbackCeilingMb("12abc").has_value(),
           "trailing characters are invalid");
    Expect(!ParseManagedFallbackCeilingMb("-1").has_value(),
           "a sign is invalid");
    Expect(!ParseManagedFallbackCeilingMb(" 12").has_value(),
           "leading space is invalid");
    Expect(!ParseManagedFallbackCeilingMb("99999999999999999999999999999999")
                .has_value(),
           "an ERANGE-scale value is invalid");
    const auto max_mb = ParseManagedFallbackCeilingMb("17592186044415");
    Expect(max_mb.has_value() && *max_mb == ((kMax >> 20) << 20),
           "the largest non-overflowing MiB value parses");
    Expect(!ParseManagedFallbackCeilingMb("17592186044416").has_value(),
           "a MiB value whose bytes would overflow is invalid");
    Expect(!ParseManagedFallbackCeilingMb(nullptr).has_value(),
           "null is invalid");
  }

  // Eight threads racing one capped counter never exceed the ceiling, and
  // the final total is exactly the sum of what was granted.
  {
    std::atomic<std::uint64_t> counter{0};
    constexpr std::uint64_t kCeiling = 1000;
    constexpr int kThreads = 8;
    std::vector<std::uint64_t> granted(kThreads, 0);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&counter, &granted, t] {
        std::uint64_t mine = 0;
        for (int i = 0; i < 200; ++i) {
          if (TryReserveManagedFallback(counter, 10, kCeiling).allowed)
            mine += 10;
        }
        granted[t] = mine;
      });
    }
    for (auto& thread : threads)
      thread.join();
    std::uint64_t sum = 0;
    for (const std::uint64_t value : granted)
      sum += value;
    Expect(counter.load() <= kCeiling, "race never exceeds the ceiling");
    Expect(counter.load() == sum, "race total equals the sum granted");
    Expect(sum > 0, "race granted something");
  }

  std::cout << "Managed budget checks passed.\n";
}
