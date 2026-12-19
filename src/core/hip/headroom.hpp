#ifndef GUFO_CORE_HIP_HEADROOM_HPP_
#define GUFO_CORE_HIP_HEADROOM_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>

#include "src/core/hip/state_memory.hpp"
#include "src/mem/ledger.hpp"
#include "src/mem/pressure_contract.hpp"

namespace gufo::hip {

/// The sampler's cadences, in one named place. The snapshot refresh is
/// the governor's: default 250 ms, clamped into the contract band
/// 100 ms - 1 s (MC4 contract; MC4-W8 design section 0 C3), so no caller
/// can turn the sampler into a hot-path reader or let it go stale past a
/// second. PSI has its own slower cadence: 1 s (W5 design section 4.1 -
/// the kernel's avg10 window makes faster PSI reads buy nothing), taken
/// on the refresh tick when due.
inline constexpr std::chrono::milliseconds kMinHeadroomRefreshInterval{100};
inline constexpr std::chrono::milliseconds kMaxHeadroomRefreshInterval{1000};
inline constexpr std::chrono::milliseconds kDefaultHeadroomRefreshInterval{
    250};
inline constexpr std::chrono::milliseconds kDefaultPsiSampleInterval{1000};

/// The governing budget, precomputed by the governor from the one
/// configured cap C (Vince's model, MC4 contract): R = max(0.12*C, 6 GiB)
/// driver reserve, T = C - R the target every threshold is a fraction of,
/// S = C - 0.04*C the hard stop. The sampler publishes these verbatim in
/// every snapshot and never re-derives them; all-zero means no budget has
/// been issued.
struct HeadroomBudget {
  std::uint64_t budget_c_bytes{0};
  std::uint64_t reserve_r_bytes{0};
  std::uint64_t target_t_bytes{0};
  std::uint64_t hard_stop_s_bytes{0};
};

struct HeadroomSamplerConfig {
  std::chrono::milliseconds refresh_interval{kDefaultHeadroomRefreshInterval};
  std::chrono::milliseconds psi_interval{kDefaultPsiSampleInterval};
  HeadroomBudget budget{};
};

/// Throttled producer of the contract's one snapshot type,
/// mem::HeadroomSnapshot (src/mem/pressure_contract.hpp, contract v1).
/// Field provenance, per sample:
///   heap_free_bytes     - mem::MemGetInfo: hipMemGetInfo free less the
///                         state sessions were promised but have not
///                         mapped yet (LessOutstanding). Empty when the
///                         HIP query fails; never a fabricated zero.
///   host_free_bytes     - mem::HostFreeBytes: MemFree - CmaFree from
///                         /proc/meminfo BY DESIGN - free pages without
///                         the page cache MemAvailable also counts (a
///                         2 MiB page beyond MemFree needs reclaim and
///                         compaction). It is not the MemAvailable
///                         figure; that is mem_available_bytes.
///   mem_available_bytes - mem::HostAvailableBytes (MemAvailable-CmaFree).
///   psi_memory          - mem::ReadPressureMemory at the PSI cadence,
///                         carried forward unchanged between PSI ticks
///                         (its sampled_at_mono_us is the PSI tick's, so
///                         PSI freshness is always visible). Absence is
///                         carried by psi_memory.availability ==
///                         mem::PsiAvailability::kUnavailable - a first-
///                         class field of the snapshot that reaches every
///                         consumer as-is; the sampler never substitutes
///                         a zeroed "Ok" sample for a missing one.
///   usage_bytes         - THE governing usage (W8 section 1, MC6-W10
///                         section 2.1): GTT used plus ledger promises
///                         not yet resident, computed term by term in
///                         TakeSample. usage_fraction_of_t = usage / T,
///                         unclamped; ledger_charged_bytes rides along
///                         as the StateLedger cross-check.
///   restore_rate_per_s / evict_fault_events_10s - tripwire feeds owned
///                         by the governor (ObserveRestoreRate /
///                         ObserveEvictFaults); the sampler leaves them
///                         empty.
///
/// Shape: the component cache's refusal latch
/// (component_cache_resources.cpp) - a mutex, a steady_clock stamp, and a
/// reuse window inside which RefreshIfDue returns the latched snapshot
/// without touching HIP or /proc. Threading: the governor surface is
/// scheduler-thread by design (W8 section 2); the mutex is held across
/// one sample's reads (one HIP call plus two small /proc slurps, keeping
/// the PSI previous-sample pairing exact), so a cross-thread Latest()
/// reader can block for at most one sample's duration. The caller (the
/// scheduler loop, through the governor) drives the sampler - it owns no
/// thread, timer, or service, and is never called on the decode hot path.
/// Nothing here throws or aborts on a bad reading: every source degrades
/// independently into its absence representation.
class HeadroomSampler {
 public:
  explicit HeadroomSampler(HeadroomSamplerConfig config = {})
      : config_(config) {
    config_.refresh_interval =
        std::clamp(config_.refresh_interval, kMinHeadroomRefreshInterval,
                   kMaxHeadroomRefreshInterval);
  }

  /// Issues (or replaces) the governing budget. Lowering T below the
  /// current usage is safe: snapshots simply report a fraction past 1.0
  /// until the governor acts.
  void SetBudget(HeadroomBudget budget) {
    const std::lock_guard lock(mutex_);
    config_.budget = budget;
  }
  [[nodiscard]] HeadroomBudget Budget() const {
    const std::lock_guard lock(mutex_);
    return config_.budget;
  }
  [[nodiscard]] std::chrono::milliseconds RefreshInterval() const {
    return config_.refresh_interval;
  }

  /// Takes a fresh sample when the last one is at least the configured
  /// interval old (or none exists yet) and returns true; inside the
  /// window it returns false and Latest() keeps the previous sample.
  bool RefreshIfDue(std::chrono::steady_clock::time_point now) {
    const std::lock_guard lock(mutex_);
    if (has_sample_ && now - latest_.sampled_at < config_.refresh_interval)
      return false;
    latest_ = TakeSample(now);
    has_sample_ = true;
    return true;
  }

  /// The most recent sample; a default snapshot (sequence == 0) before
  /// the first refresh. Staleness is the consumer's call, from
  /// sampled_at against its snapshot_stale_ms bound (W8 section 3).
  [[nodiscard]] mem::HeadroomSnapshot Latest() const {
    const std::lock_guard lock(mutex_);
    return latest_;
  }
  [[nodiscard]] bool HasSample() const {
    const std::lock_guard lock(mutex_);
    return has_sample_;
  }

  /// Replaces the live PSI reader, for tests - the same seam shape as
  /// TextRunnerPool::SetHostSampler. Pass an empty function to restore
  /// the live reader (mem::ReadPressureMemory).
  void SetPressureReaderForTesting(std::function<mem::PsiSnapshot()> reader) {
    const std::lock_guard lock(mutex_);
    pressure_reader_ = std::move(reader);
  }

 private:
  // Called with mutex_ held.
  mem::HeadroomSnapshot TakeSample(std::chrono::steady_clock::time_point now) {
    mem::HeadroomSnapshot snapshot;
    snapshot.sequence = sequence_ + 1;
    sequence_ = snapshot.sequence;
    snapshot.sampled_at = now;
    const std::uint64_t now_us = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            now.time_since_epoch())
            .count());
    std::size_t heap_free = 0;
    std::size_t heap_total = 0;
    const bool heap_ok =
        mem::MemGetInfo(&heap_free, &heap_total) == hipSuccess;
    if (!heap_ok)
      (void)hipGetLastError();  // Clear the sticky error, as callers do.
    const std::uint64_t outstanding =
        mem::StateLedger::Process().OutstandingBytes();
    if (heap_ok) {
      snapshot.heap_free_bytes = heap_free;
      // Governing usage, term by term (W8 section 1): heap_total is the
      // GTT total (ledger.hpp, HeapCoversHost) and heap_free is net of
      // promises, so the device's own GTT used is heap_total less the
      // RAW free - the net free with LessOutstanding's subtraction
      // undone. Adding the ledger's promises-not-yet-resident
      // (OutstandingBytes: promised, not mapped/pooled/borrowed) back
      // gives the contract formula exactly, and states both terms.
      const std::uint64_t raw_free =
          static_cast<std::uint64_t>(heap_free) + outstanding;
      const std::uint64_t gtt_used =
          static_cast<std::uint64_t>(heap_total) > raw_free
              ? static_cast<std::uint64_t>(heap_total) - raw_free
              : 0;
      snapshot.usage_bytes = gtt_used + outstanding;
    }
    snapshot.ledger_charged_bytes =
        mem::StateLedger::Process().ChargedBytes();
    snapshot.host_free_bytes = mem::HostFreeBytes();
    snapshot.mem_available_bytes = mem::HostAvailableBytes();
    // PSI at its own cadence: re-read only when due, derive the rate
    // against the previous PSI sample, and carry the sample forward
    // untouched between PSI ticks.
    if (!has_sample_ || !psi_sampled_ ||
        now - psi_sampled_at_ >= config_.psi_interval) {
      mem::PsiSnapshot psi = pressure_reader_ ? pressure_reader_()
                                              : mem::ReadPressureMemory();
      // Stamp with the sampler's own clock so the rate pairs with the
      // previous PSI sample's stamp, whatever the reader did.
      psi.sampled_at_mono_us = now_us;
      if (psi_sampled_)
        mem::DerivePsiRate(&psi, latest_.psi_memory);
      snapshot.psi_memory = psi;
      psi_sampled_ = true;
      psi_sampled_at_ = now;
    } else {
      snapshot.psi_memory = latest_.psi_memory;
    }
    snapshot.budget_c_bytes = config_.budget.budget_c_bytes;
    snapshot.reserve_r_bytes = config_.budget.reserve_r_bytes;
    snapshot.target_t_bytes = config_.budget.target_t_bytes;
    snapshot.hard_stop_s_bytes = config_.budget.hard_stop_s_bytes;
    if (heap_ok && config_.budget.target_t_bytes != 0) {
      snapshot.usage_fraction_of_t =
          static_cast<double>(snapshot.usage_bytes) /
          static_cast<double>(config_.budget.target_t_bytes);
    }
    return snapshot;
  }

  HeadroomSamplerConfig config_;
  mutable std::mutex mutex_;
  mem::HeadroomSnapshot latest_{};
  std::uint64_t sequence_{0};
  bool has_sample_{false};
  bool psi_sampled_{false};
  std::chrono::steady_clock::time_point psi_sampled_at_{};
  std::function<mem::PsiSnapshot()> pressure_reader_;
};

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_CORE_HIP_HEADROOM_HPP_
