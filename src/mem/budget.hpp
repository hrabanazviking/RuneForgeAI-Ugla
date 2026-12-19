#ifndef GUFO_MEM_BUDGET_HPP_
#define GUFO_MEM_BUDGET_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "src/mem/memory_governor_config.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::mem {

/// The ONE memory-budget model for the runtime pressure governor (M4).
///
/// The operator configures a single capacity C (the --memory-budget-bytes
/// knob: bytes, or a percent of the GTT total resolved to bytes at
/// startup). Everything the governor, the ladder and the promise cap use
/// is derived here, in this one place, from Vince's budget model, with
/// every number taken from MemoryGovernorConfig
/// (src/mem/pressure_contract.hpp, W8 section 7 -- the one config home):
///
///   R = max(config.reserve_fraction * C, config.reserve_floor_bytes)
///   T = C - R          (the governing budget; thresholds are fractions
///                       of T)
///   S = C - config.hard_stop_headroom_fraction * C   (the hard stop)
///
/// At the current machine limit C = 80 GiB with the default config:
/// R = 9.6 GiB, T = 70.4 GiB, S = 76.8 GiB (integer arithmetic floors
/// the fractional byte). The config fractions are whole percents by
/// contract (0.12, 0.04), converted to integer percents once, here.
///
/// A configured budget and everything derived from it. `configured` is
/// false when the knob is unset (capacity 0): the governor then imposes
/// no budget and serve behaves exactly as it did before the knob existed.
struct MemoryBudget {
  std::uint64_t capacity_bytes{0};   // C, as configured.
  std::uint64_t reserve_bytes{0};    // R.
  std::uint64_t target_bytes{0};     // T = C - R.
  std::uint64_t hard_stop_bytes{0};  // S = C - 0.04 * C.
  bool configured{false};
};

namespace detail {
// floor(fraction_percent * value / 100) without overflow for any uint64
// value: split off the whole hundreds first.
[[nodiscard]] constexpr std::uint64_t PercentOf(std::uint64_t value,
                                                std::uint64_t percent) noexcept {
  return (value / 100) * percent + ((value % 100) * percent) / 100;
}
}  // namespace detail

namespace detail {
// The config fractions are whole percents by contract (0.12, 0.04);
// convert once, rounding to the nearest percent.
[[nodiscard]] constexpr std::uint64_t PercentFromFraction(double fraction) noexcept {
  return static_cast<std::uint64_t>(fraction * 100.0 + 0.5);
}
}  // namespace detail

/// Derives R, T and S from a configured capacity and the governor
/// config. Capacity 0 is the unset knob and yields an unconfigured
/// budget (all zeros).
[[nodiscard]] constexpr MemoryBudget ComputeMemoryBudget(
    std::uint64_t capacity_bytes,
    const MemoryGovernorConfig& config = {}) noexcept {
  if (capacity_bytes == 0)
    return {};
  MemoryBudget budget;
  budget.capacity_bytes = capacity_bytes;
  budget.reserve_bytes = std::max(
      detail::PercentOf(capacity_bytes,
                        detail::PercentFromFraction(config.reserve_fraction)),
      config.reserve_floor_bytes);
  budget.target_bytes =
      capacity_bytes - std::min(budget.reserve_bytes, capacity_bytes);
  budget.hard_stop_bytes =
      capacity_bytes -
      detail::PercentOf(capacity_bytes, detail::PercentFromFraction(
                                            config.hard_stop_headroom_fraction));
  budget.configured = true;
  return budget;
}

/// The promise cap the ledger should carry right now, recomputed from the
/// configured budget and live headroom (P2: live promise-cap refresh).
///
/// The cap is the governing target T bounded by what the device can still
/// promise: the bytes already charged against the ledger plus the live
/// free bytes the caller just sampled (a MemGetInfo-style reading, already
/// net of outstanding promises). When headroom shrinks -- another consumer
/// took device memory -- the result drops below T, so a cap is installed
/// (or lowered) even where the startup fit needed none (the kFits case).
/// When headroom recovers, the result rises again, but never past T.
///
/// Returns std::nullopt when no cap should be written:
/// - the knob is unset (unconfigured budget): today's behaviour, the
///   governor never touches the cap;
/// - the budget leaves no target (reserve >= capacity);
/// - the computed cap would be 0: zero REMOVES the cap in the ledger
///   (StateLedger::SetPromiseCap), so it must never be issued as a
///   refreshed value; the caller keeps the previous cap instead.
///
/// Lowering the cap below the bytes already charged is safe by
/// construction: StateLedger::SetPromiseCap only stores the new bound and
/// TryCharge then refuses NEW charges past it; existing charges are never
/// revoked, uncharged or evicted by the cap (verified in ledger.hpp and
/// tests/mem/ledger_test.cpp's cap scenario).
[[nodiscard]] inline std::optional<std::size_t> RefreshedPromiseCap(
    const MemoryBudget& budget, std::uint64_t live_free_bytes,
    std::uint64_t charged_bytes) noexcept {
  if (!budget.configured || budget.target_bytes == 0)
    return std::nullopt;
  const std::uint64_t pool =
      charged_bytes >
              std::numeric_limits<std::uint64_t>::max() - live_free_bytes
          ? std::numeric_limits<std::uint64_t>::max()
          : charged_bytes + live_free_bytes;
  const std::uint64_t cap = std::min(budget.target_bytes, pool);
  if (cap == 0)
    return std::nullopt;
  return static_cast<std::size_t>(cap);
}

}  // namespace gufo::mem

#endif  // GUFO_MEM_BUDGET_HPP_
