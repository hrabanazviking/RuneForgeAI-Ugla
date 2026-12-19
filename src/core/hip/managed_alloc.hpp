#ifndef GUFO_CORE_HIP_MANAGED_ALLOC_HPP_
#define GUFO_CORE_HIP_MANAGED_ALLOC_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

#include "src/core/hip/detail/managed_budget.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/state_memory.hpp"
#include "src/core/logging/logging.hpp"

namespace gufo::hip {

namespace detail {

/// Why a managed allocation was taken. Fallback routes are taken because
/// device memory could not serve the request, so they are capped by
/// ManagedFallbackCeilingBytes() and charged to the fallback counter.
/// Placement routes are a deliberate choice of managed memory, so they are
/// never capped and are charged to the separate placement counter.
enum class ManagedRoute {
  kFallbackOom,
  kFallbackReserve,
  kFallbackInfoUnavailable,
  kWeightPlacement,
  kDirect,
};

[[nodiscard]] inline bool IsManagedFallbackRoute(ManagedRoute route) {
  return route == ManagedRoute::kFallbackOom ||
         route == ManagedRoute::kFallbackReserve ||
         route == ManagedRoute::kFallbackInfoUnavailable;
}

[[nodiscard]] inline std::string_view ManagedRouteReason(ManagedRoute route) {
  switch (route) {
    case ManagedRoute::kFallbackOom:
      return "oom";
    case ManagedRoute::kFallbackReserve:
      return "reserve";
    case ManagedRoute::kFallbackInfoUnavailable:
      return "info_unavailable";
    case ManagedRoute::kWeightPlacement:
    case ManagedRoute::kDirect:
      return "";
  }
  return "";
}

}  // namespace detail

/// Cumulative granted managed bytes taken on fallback routes.
[[nodiscard]] inline std::uint64_t ManagedFallbackBytes() noexcept {
  return detail::ManagedFallbackCounter().load(std::memory_order_relaxed);
}

/// Cumulative granted managed bytes taken on deliberate placement routes.
[[nodiscard]] inline std::uint64_t ManagedPlacementBytes() noexcept {
  return detail::ManagedPlacementCounter().load(std::memory_order_relaxed);
}

/// The managed-fallback ceiling in bytes, from
/// GUFO_MANAGED_FALLBACK_MAX_MB (MiB). 0 == unlimited: the variable is
/// unset, 0, or invalid. An invalid value also logs exactly one Warn; the
/// function-local static keeps the getenv, parse and warning to once.
[[nodiscard]] inline std::uint64_t ManagedFallbackCeilingBytes() noexcept {
  static const std::uint64_t ceiling_bytes = [] {
    const char* raw = std::getenv("GUFO_MANAGED_FALLBACK_MAX_MB");
    if (raw == nullptr)
      return std::uint64_t{0};
    const auto parsed = detail::ParseManagedFallbackCeilingMb(raw);
    if (!parsed.has_value()) {
      server::Logger::Warn(
          "hip",
          "event=managed_fallback_ceiling_invalid value=" + std::string(raw));
      return std::uint64_t{0};
    }
    return *parsed;
  }();
  return ceiling_bytes;
}

namespace detail {

/// Managed memory is fine-grain by default, so the GPU keeps it coherent
/// with the CPU during a kernel. Weights and state are filled with hipMemcpy
/// or by kernels, so coarse-grain is enough and lets the GPU cache the pages
/// the way hipMalloc memory is cached.
[[nodiscard]] inline hipError_t AllocateManagedRouted(void** pointer,
                                                      std::size_t bytes,
                                                      ManagedRoute route) {
  if (bytes == 0) {
    // Existing semantics, no charge and no log.
    return hipMallocManaged(pointer, bytes, hipMemAttachGlobal);
  }
  const bool fallback = IsManagedFallbackRoute(route);
  std::uint64_t ceiling_bytes = 0;
  ManagedFallbackReservation reservation;
  if (fallback) {
    ceiling_bytes = ManagedFallbackCeilingBytes();
    reservation = TryReserveManagedFallback(ManagedFallbackCounter(), bytes,
                                            ceiling_bytes);
    if (!reservation.allowed) {
      if (server::Logger::Enabled(server::LogLevel::kWarn)) {
        server::Logger::Warn(
            "hip",
            "event=managed_fallback_denied bytes=" + std::to_string(bytes) +
                " total=" + std::to_string(reservation.total_after) +
                " ceiling_bytes=" + std::to_string(ceiling_bytes) +
                " reason=" + std::string(ManagedRouteReason(route)));
      }
      // The return value IS the error: HIP has no API here to set a sticky
      // error for a denial that never reached hipMallocManaged.
      return hipErrorOutOfMemory;
    }
  }
  const hipError_t status =
      hipMallocManaged(pointer, bytes, hipMemAttachGlobal);
  if (status != hipSuccess || pointer == nullptr || *pointer == nullptr) {
    if (fallback)
      RollbackManagedFallbackReservation(ManagedFallbackCounter(), bytes);
    return status;
  }
  if (!fallback)
    ChargeManagedPlacement(ManagedPlacementCounter(), bytes);
  if (hipMemAdvise(*pointer, bytes, hipMemAdviseSetCoarseGrain, 0) !=
      hipSuccess) {
    // The error is sticky; clear it so later calls do not see it. The
    // charge and (for fallback routes) the log below stand even when
    // advise fails: the memory was granted.
    (void)hipGetLastError();
  }
  if (fallback && server::Logger::Enabled(server::LogLevel::kWarn)) {
    server::Logger::Warn(
        "hip", "event=managed_fallback bytes=" + std::to_string(bytes) +
                   " total=" + std::to_string(reservation.total_after) +
                   " ceiling_bytes=" + std::to_string(ceiling_bytes) +
                   " reason=" + std::string(ManagedRouteReason(route)));
  }
  return hipSuccess;
}

}  // namespace detail

[[nodiscard]] inline hipError_t AllocateManaged(void** pointer,
                                                std::size_t bytes) {
  return detail::AllocateManagedRouted(pointer, bytes,
                                       detail::ManagedRoute::kDirect);
}

[[nodiscard]] inline hipError_t AllocateDeviceOrManaged(void** pointer,
                                                        std::size_t bytes) {
  hipError_t status = hipMalloc(pointer, bytes);
  if (status == hipErrorOutOfMemory) {
    // Clear the error as it remains sticky
    (void)hipGetLastError();
    status = detail::AllocateManagedRouted(pointer, bytes,
                                           detail::ManagedRoute::kFallbackOom);
  }
  return status;
}

/// Session state and scratch. On the gfx1151 APU the device heap is a cap
/// below physical unified memory (ttm.pages_limit, half of RAM by default)
/// while managed allocations draw on the whole system pool. Both are the
/// same DRAM, so kernels see identical memory either way.
[[nodiscard]] inline hipError_t AllocateDevice(void** pointer,
                                               std::size_t bytes) {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
    return detail::AllocateManagedRouted(
        pointer, bytes, detail::ManagedRoute::kFallbackInfoUnavailable);
  }
  if (!HeapFitsAboveReserve(free_bytes, bytes)) {
    return detail::AllocateManagedRouted(
        pointer, bytes, detail::ManagedRoute::kFallbackReserve);
  }
  return AllocateDeviceOrManaged(pointer, bytes);
}

/// Typed-pointer overloads; hipMalloc itself accepts T**, so match it.
template<typename T>
[[nodiscard]] inline hipError_t AllocateDevice(T** pointer, std::size_t bytes) {
  return AllocateDevice(reinterpret_cast<void**>(pointer), bytes);
}

/// Allocates the weights of one model load with a placement decided once,
/// from the bytes about to be uploaded and the heap free at construction.
class WeightAllocator {
public:
  explicit WeightAllocator(std::uint64_t total_weight_bytes)
      : placement_(Decide(total_weight_bytes)) {}

  [[nodiscard]] Placement placement() const noexcept { return placement_; }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t bytes) const {
    if (placement_ == Placement::kMalloc)
      return AllocateDeviceOrManaged(pointer, bytes);
    return detail::AllocateManagedRouted(
        pointer, bytes, detail::ManagedRoute::kWeightPlacement);
  }

  template<typename T>
  [[nodiscard]] hipError_t Allocate(T** pointer, std::size_t bytes) const {
    return Allocate(reinterpret_cast<void**>(pointer), bytes);
  }

private:
  static Placement Decide(std::uint64_t total_weight_bytes) {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    // A MemGetInfo failure here is a placement decision, not a managed
    // fallback: Decide chooses kManaged deliberately for the whole load,
    // so its allocations are charged as placement, never as fallback.
    if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess)
      return Placement::kManaged;
    return ChooseWeightPlacement(free_bytes, total_weight_bytes);
  }

  Placement placement_;
};

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_CORE_HIP_MANAGED_ALLOC_HPP_
