#ifndef GUFO_CORE_HIP_KV_PLACEMENT_HPP_
#define GUFO_CORE_HIP_KV_PLACEMENT_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdlib>
#include <cstring>

#include "src/core/hip/managed_alloc.hpp"

namespace gufo::hip {

/// F16-118: KV cache placement. The KV cache is the depth-growing
/// allocation; on the gfx1151 APU every placement below is the same
/// physical LPDDR5X, but the allocation kind decides which allocator
/// and page flavour the scan reads through:
///   kDevice  -- hip::AllocateDevice (hipMalloc, managed fallback when
///               the device heap cannot hold it above the reserve).
///               This is the pre-F16-118 behaviour of every KV path.
///   kManaged -- hipMallocManaged, coarse-grain advised (the fallback
///               flavour of kDevice, taken unconditionally).
///   kPinned  -- system-visible pinned host memory (hipHostMalloc);
///               kernels address it through its device pointer.
/// The choice is placement only: the bytes, layout and numerics of a
/// cache are identical under every placement, so outputs are
/// byte-identical by construction (gate-proven in F16-118_RECORD).
/// Selection is by GUFO_KV_PLACEMENT (device|managed|pinned);
/// the default is kDevice -- the F16-118 measured winner on every
/// loadable family (docs/internal/KV_PLACEMENT.md).
enum class KvPlacement { kDevice, kManaged, kPinned };

[[nodiscard]] inline KvPlacement KvPlacementFromEnv() {
  const char* env = std::getenv("GUFO_KV_PLACEMENT");
  if (env == nullptr) return KvPlacement::kDevice;
  if (std::strcmp(env, "managed") == 0) return KvPlacement::kManaged;
  if (std::strcmp(env, "pinned") == 0) return KvPlacement::kPinned;
  return KvPlacement::kDevice;
}

[[nodiscard]] inline const char* KvPlacementName(KvPlacement p) noexcept {
  switch (p) {
    case KvPlacement::kManaged: return "managed";
    case KvPlacement::kPinned: return "pinned";
    case KvPlacement::kDevice: return "device";
  }
  return "device";
}

/// One KV allocation. `device` is the pointer kernels use; `host` is
/// the hipHostMalloc pointer to free under kPinned (null otherwise,
/// where `device` itself is freed with hipFree).
struct KvAllocation {
  void* device{nullptr};
  void* host{nullptr};
  KvPlacement placement{KvPlacement::kDevice};
};

[[nodiscard]] inline hipError_t AllocateKv(std::size_t bytes,
                                           KvPlacement placement,
                                           KvAllocation* out) {
  out->device = nullptr;
  out->host = nullptr;
  out->placement = placement;
  switch (placement) {
    case KvPlacement::kManaged:
      return AllocateManaged(&out->device, bytes);
    case KvPlacement::kPinned: {
      hipError_t status = hipHostMalloc(&out->host, bytes);
      if (status != hipSuccess) return status;
      void* dev = nullptr;
      status = hipHostGetDevicePointer(&dev, out->host, 0);
      if (status != hipSuccess || dev == nullptr) {
        (void)hipHostFree(out->host);
        out->host = nullptr;
        return status == hipSuccess ? hipErrorInvalidValue : status;
      }
      out->device = dev;
      return hipSuccess;
    }
    case KvPlacement::kDevice:
      return AllocateDevice(&out->device, bytes);
  }
  return hipErrorInvalidValue;
}

inline hipError_t FreeKv(const KvAllocation& alloc) noexcept {
  if (alloc.placement == KvPlacement::kPinned) {
    return alloc.host != nullptr ? hipHostFree(alloc.host) : hipSuccess;
  }
  return alloc.device != nullptr ? hipFree(alloc.device) : hipSuccess;
}

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_CORE_HIP_KV_PLACEMENT_HPP_
