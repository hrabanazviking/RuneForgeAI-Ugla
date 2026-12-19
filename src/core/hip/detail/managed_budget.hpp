#ifndef GUFO_CORE_HIP_DETAIL_MANAGED_BUDGET_HPP_
#define GUFO_CORE_HIP_DETAIL_MANAGED_BUDGET_HPP_

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>

namespace gufo::hip::detail {

/// Process-wide cumulative counters for granted managed bytes. They are
/// function-local statics so this pure header needs no HIP, logging or
/// environment access, and so tests can exercise the budget arithmetic
/// against a local atomic instead.
[[nodiscard]] inline std::atomic<std::uint64_t>& ManagedFallbackCounter() {
  static std::atomic<std::uint64_t> counter{0};
  return counter;
}

[[nodiscard]] inline std::atomic<std::uint64_t>& ManagedPlacementCounter() {
  static std::atomic<std::uint64_t> counter{0};
  return counter;
}

struct ManagedFallbackReservation {
  bool allowed{false};
  std::uint64_t total_after{0};
};

/// Atomically reserves `bytes` against `counter` under `ceiling`
/// (0 == unlimited). On denial the counter is unchanged and `total_after`
/// is the current total. The capped path denies a reservation that would
/// overflow; the unlimited path saturates at UINT64_MAX.
[[nodiscard]] inline ManagedFallbackReservation TryReserveManagedFallback(
    std::atomic<std::uint64_t>& counter, std::uint64_t bytes,
    std::uint64_t ceiling) {
  std::uint64_t current = counter.load(std::memory_order_relaxed);
  for (;;) {
    std::uint64_t total_after = 0;
    if (ceiling == 0) {
      const std::uint64_t room =
          std::numeric_limits<std::uint64_t>::max() - current;
      total_after = bytes > room ? std::numeric_limits<std::uint64_t>::max()
                                 : current + bytes;
    } else {
      if (bytes > std::numeric_limits<std::uint64_t>::max() - current)
        return ManagedFallbackReservation{false, current};
      total_after = current + bytes;
      if (total_after > ceiling)
        return ManagedFallbackReservation{false, current};
    }
    if (counter.compare_exchange_weak(current, total_after,
                                      std::memory_order_relaxed))
      return ManagedFallbackReservation{true, total_after};
  }
}

/// Undoes a reservation whose managed allocation then failed.
inline void RollbackManagedFallbackReservation(
    std::atomic<std::uint64_t>& counter, std::uint64_t bytes) {
  counter.fetch_sub(bytes, std::memory_order_relaxed);
}

/// Adds `bytes` to a placement counter, saturating at UINT64_MAX.
inline void ChargeManagedPlacement(std::atomic<std::uint64_t>& counter,
                                   std::uint64_t bytes) {
  std::uint64_t current = counter.load(std::memory_order_relaxed);
  for (;;) {
    const std::uint64_t room =
        std::numeric_limits<std::uint64_t>::max() - current;
    const std::uint64_t total_after =
        bytes > room ? std::numeric_limits<std::uint64_t>::max()
                     : current + bytes;
    if (counter.compare_exchange_weak(current, total_after,
                                      std::memory_order_relaxed))
      return;
  }
}

/// Strictly parses a managed-fallback ceiling in MiB into bytes. Returns
/// nullopt for anything invalid: null or empty, a non-digit first
/// character, trailing characters, an out-of-range value, or a MiB value
/// whose byte total would overflow. "0" parses to 0 bytes; the caller
/// treats 0 as unlimited.
[[nodiscard]] inline std::optional<std::uint64_t> ParseManagedFallbackCeilingMb(
    const char* text) {
  if (text == nullptr || text[0] < '0' || text[0] > '9')
    return std::nullopt;
  errno = 0;
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (errno == ERANGE || end == nullptr || *end != '\0')
    return std::nullopt;
  const std::uint64_t mb = static_cast<std::uint64_t>(value);
  if (mb > (std::numeric_limits<std::uint64_t>::max() >> 20))
    return std::nullopt;
  return mb << 20;
}

}  // namespace gufo::hip::detail

#endif  // GUFO_CORE_HIP_DETAIL_MANAGED_BUDGET_HPP_
