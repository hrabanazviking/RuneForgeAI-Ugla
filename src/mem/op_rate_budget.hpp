#ifndef GUFO_MEM_OP_RATE_BUDGET_HPP_
#define GUFO_MEM_OP_RATE_BUDGET_HPP_
// Operation-rate budget (Strix memory stability study, slice D5,
// 2026-12-21). PURE token-bucket rate limiter for memory operations,
// deterministic under an injected clock: time enters only through
// the explicit `now` argument, so the proof needs no sleeping.
//
// THE STUDY REQUIREMENT (Ugla dossier): "set an operation-rate
// budget for migration, registration and map/unmap bursts." The
// platform chapter's churn failure class (bursts of userptr
// invalidations, KFD evict/restore, refaults, long fences and high
// mapping churn) is what an unbounded burst feeds: the budget makes
// the burst itself a governed quantity, per operation class.
//
// SHAPE. One token bucket per op class (migration, registration,
// map/unmap). Each class has its OWN capacity and refill rate from
// MemoryGovernorConfig -- classes are fully isolated: exhausting the
// migration budget never touches registration tokens. A bucket
// starts full. TryConsume refills first (elapsed x refill rate,
// capped at capacity; a backwards clock refills nothing and rewinds
// nothing), then either consumes the whole burst (admitted) or
// consumes NOTHING and defers the whole burst with the explicit
// reason "op_rate_budget_exceeded" plus the exact retry delay until
// enough tokens refill -- a burst is never partially admitted, so a
// caller never starts a migration it cannot finish at budget.
// Counters expose consumed / deferred per class (ops and calls).
// Arithmetic is integer milli-tokens (1 op = 1000), so refill math
// is exact: refill_per_sec tokens/s is exactly refill_per_sec
// milli-tokens per millisecond. Every number comes from config; no
// literals live here. Refusal-only layering as in D1-D4: this budget
// can defer what the rung and the guard would allow, never admit
// what they refuse; the allocation guard stays the last word.
#include <chrono>
#include <cstdint>
#include <limits>
#include <string_view>

#include "src/mem/memory_governor_config.hpp"

namespace gufo::mem {

enum class OpClass : std::uint32_t {
  kMigration = 0,
  kRegistration = 1,
  kMapUnmap = 2
};
inline constexpr std::size_t kOpClassCount = 3;
[[nodiscard]] constexpr std::string_view OpClassName(OpClass c) noexcept {
  switch (c) {
    case OpClass::kMigration:
      return "migration";
    case OpClass::kRegistration:
      return "registration";
    case OpClass::kMapUnmap:
      return "map_unmap";
  }
  return "unknown";
}
inline constexpr std::string_view kOpRateBudgetExceeded =
    "op_rate_budget_exceeded";

struct OpRateDecision {
  bool admitted = false;
  OpClass op_class = OpClass::kMigration;
  std::uint32_t requested = 0;
  std::uint64_t available_milli_tokens = 0;  // after the attempt
  std::uint64_t retry_after_ms = 0;          // 0 when admitted
  std::string_view reason = "";              // "admitted" or the refusal
  [[nodiscard]] bool ok() const noexcept { return admitted; }
};

struct OpRateCounters {
  std::uint64_t consumed_ops = 0;
  std::uint64_t deferred_ops = 0;
  std::uint64_t deferred_calls = 0;
};

class OpRateBudget {
public:
  using Clock = std::chrono::steady_clock;
  explicit OpRateBudget(const MemoryGovernorConfig& cfg) noexcept {
    buckets_[0].capacity_tokens = cfg.op_rate_migration_capacity;
    buckets_[0].refill_per_sec = cfg.op_rate_migration_refill_per_s;
    buckets_[1].capacity_tokens = cfg.op_rate_registration_capacity;
    buckets_[1].refill_per_sec = cfg.op_rate_registration_refill_per_s;
    buckets_[2].capacity_tokens = cfg.op_rate_map_unmap_capacity;
    buckets_[2].refill_per_sec = cfg.op_rate_map_unmap_refill_per_s;
    for (auto& b : buckets_)
      b.milli_tokens = static_cast<std::uint64_t>(b.capacity_tokens) * 1000;
  }

  // Attempt one burst of `count` operations of class `cls` at `now`.
  // Admitted: tokens consumed. Deferred: nothing consumed, reason
  // and exact retry delay returned.
  OpRateDecision TryConsume(OpClass cls, std::uint32_t count,
                            Clock::time_point now) noexcept {
    Bucket& b = buckets_[Index(cls)];
    Refill(b, now);
    OpRateDecision d;
    d.op_class = cls;
    d.requested = count;
    const std::uint64_t cost = static_cast<std::uint64_t>(count) * 1000;
    if (cost <= b.milli_tokens) {
      b.milli_tokens -= cost;
      b.counters.consumed_ops += count;
      d.admitted = true;
      d.reason = "admitted";
    } else {
      b.counters.deferred_ops += count;
      b.counters.deferred_calls += 1;
      d.admitted = false;
      d.reason = kOpRateBudgetExceeded;
      const std::uint64_t deficit = cost - b.milli_tokens;
      // Milli-tokens refill at refill_per_sec per millisecond, so the
      // wait for `deficit` milli-tokens is deficit / refill_per_sec
      // ms, rounded up. A zero refill (config validation forbids it;
      // guarded here) never refills: report the maximal delay.
      d.retry_after_ms =
          b.refill_per_sec == 0
              ? std::numeric_limits<std::uint64_t>::max()
              : (deficit + b.refill_per_sec - 1) / b.refill_per_sec;
    }
    d.available_milli_tokens = b.milli_tokens;
    return d;
  }

  [[nodiscard]] OpRateCounters CountersFor(OpClass cls) const noexcept {
    return buckets_[Index(cls)].counters;
  }
  // Tokens available at `now` WITHOUT mutating: the refill a consume
  // at `now` would see.
  [[nodiscard]] std::uint64_t AvailableMilliTokens(
      OpClass cls, Clock::time_point now) const noexcept {
    const Bucket& b = buckets_[Index(cls)];
    if (!b.started)
      return static_cast<std::uint64_t>(b.capacity_tokens) * 1000;
    if (now <= b.last_refill)
      return b.milli_tokens;
    const std::uint64_t elapsed_ms = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                              b.last_refill)
            .count());
    const std::uint64_t cap =
        static_cast<std::uint64_t>(b.capacity_tokens) * 1000;
    const std::uint64_t add = elapsed_ms * b.refill_per_sec;
    const std::uint64_t total = b.milli_tokens + add;
    return total > cap ? cap : total;
  }

private:
  struct Bucket {
    std::uint32_t capacity_tokens = 0;
    std::uint32_t refill_per_sec = 0;
    std::uint64_t milli_tokens = 0;
    bool started = false;
    Clock::time_point last_refill{};
    OpRateCounters counters;
  };
  static constexpr std::size_t Index(OpClass c) noexcept {
    return static_cast<std::size_t>(c);
  }
  static void Refill(Bucket& b, Clock::time_point now) noexcept {
    if (!b.started) {
      b.started = true;
      b.last_refill = now;
      return;  // bucket starts full; nothing to refill yet
    }
    if (now <= b.last_refill)
      return;  // no elapsed time / backwards clock
    const std::uint64_t elapsed_ms = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                              b.last_refill)
            .count());
    const std::uint64_t cap =
        static_cast<std::uint64_t>(b.capacity_tokens) * 1000;
    const std::uint64_t add = elapsed_ms * b.refill_per_sec;
    b.milli_tokens =
        (add >= cap - (b.milli_tokens < cap ? b.milli_tokens : cap))
            ? cap
            : b.milli_tokens + add;
    if (b.milli_tokens > cap)
      b.milli_tokens = cap;
    b.last_refill = now;
  }
  Bucket buckets_[kOpClassCount];
};
}  // namespace gufo::mem
#endif  // GUFO_MEM_OP_RATE_BUDGET_HPP_
