#ifndef GUFO_MEM_BYTE_CLASSES_HPP_
#define GUFO_MEM_BYTE_CLASSES_HPP_
// Byte classes by class/backend/device, distinct from physical
// residency (Strix memory stability study, slice D4, 2026-12-21).
//
// THE STUDY REQUIREMENT. Track byte classes by class/backend and
// device GUID, distinguishing HIP device/pinned/managed plus Vulkan
// heap and GTT from actual physical residency; carry the driver
// budget and the system-available constraints SEPARATELY even though
// both see the same UMA pages; compare GTT numbers with ongoing host
// pressure rather than treating spare GTT as permission. The platform
// chapter adds: distinguish physical unique residency, logical
// reservations, memory mapped but untouched, reclaimable file cache,
// pinned pages, committed asynchronous operations, and backend heap
// occupancy -- the same unique memory can appear in multiple views.
// Do not double-add the same GTT backing to a host resident total.
//
// CLASSES GROUNDED IN THIS TREE (not abstractions): device weights,
// KV and scratch are the GTT admission terms of
// docs/internal/GTT_BUDGET.md / extensions/gemma4/gtt_budget.hpp and
// the D2 phase-forecast components; staging is the forecast's
// transient staging term; host pinned is the HIP pinned-host
// allocation class behind the KV pinned stamp (src/mem/account.hpp);
// managed is src/core/hip/detail/managed_budget.hpp's managed
// placement/fallback accounting; GTT-mapped is the amdgpu GTT view
// itself. kVulkanHeap exists because the study names the Vulkan heap
// as a distinct class: this tree has NO Vulkan backend today (grep
// src/ for vulkan is empty), so the class is carried for accounting
// completeness and normally reads zero -- it is never fabricated.
//
// VIEWS ARE NEVER SUMMED. Every charge is recorded under exactly one
// view (driver-budget view, host-resident view, or logical-
// reservation view). The same underlying bytes may legitimately be
// charged once in EACH view (e.g. a GTT-mapped allocation is in the
// driver view and, on UMA, in the host-resident view). This surface
// offers per-view totals ONLY: there is deliberately no accessor
// that adds views together, so the double-count the study warns
// about cannot be performed silently through this API.
//
// CONSERVATION. Charge is checked-add (overflow refused, nothing
// recorded); Refund refuses underflow (a refund larger than the
// recorded charge for that exact key changes nothing). Charges and
// refunds under a key conserve exactly. Retirement interaction: a
// byte-class charge for a retiring generation is refunded only on
// the D3 acknowledgement discipline -- callers refund after
// RetirementAckLedger credits (free/fence success), never on
// eviction intent/TTL/timeout/cancellation.
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <tuple>

namespace gufo::mem {

enum class ByteClass {
  kDeviceWeights,
  kKv,
  kScratch,
  kStaging,
  kHostPinned,
  kManaged,
  kVulkanHeap,
  kGttMapped
};
[[nodiscard]] constexpr std::string_view ByteClassName(ByteClass c) noexcept {
  switch (c) {
    case ByteClass::kDeviceWeights:
      return "device_weights";
    case ByteClass::kKv:
      return "kv";
    case ByteClass::kScratch:
      return "scratch";
    case ByteClass::kStaging:
      return "staging";
    case ByteClass::kHostPinned:
      return "host_pinned";
    case ByteClass::kManaged:
      return "managed";
    case ByteClass::kVulkanHeap:
      return "vulkan_heap";
    case ByteClass::kGttMapped:
      return "gtt_mapped";
  }
  return "unknown";
}
enum class ByteBackend { kHip, kVulkan, kHost };
[[nodiscard]] constexpr std::string_view ByteBackendName(
    ByteBackend b) noexcept {
  switch (b) {
    case ByteBackend::kHip:
      return "hip";
    case ByteBackend::kVulkan:
      return "vulkan";
    case ByteBackend::kHost:
      return "host";
  }
  return "unknown";
}
// A VIEW is one way of looking at memory. Views overlap by design on
// UMA; each view's total is meaningful only inside that view.
enum class ByteView { kDriverBudget, kHostResident, kLogicalReservation };
[[nodiscard]] constexpr std::string_view ByteViewName(ByteView v) noexcept {
  switch (v) {
    case ByteView::kDriverBudget:
      return "driver_budget";
    case ByteView::kHostResident:
      return "host_resident";
    case ByteView::kLogicalReservation:
      return "logical_reservation";
  }
  return "unknown";
}
struct ByteClassKey {
  ByteClass byte_class = ByteClass::kDeviceWeights;
  ByteBackend backend = ByteBackend::kHip;
  ByteView view = ByteView::kDriverBudget;
  std::string device_guid;  // empty = host / no device
  [[nodiscard]] bool operator<(const ByteClassKey& o) const noexcept {
    return std::tie(byte_class, backend, view, device_guid) <
           std::tie(o.byte_class, o.backend, o.view, o.device_guid);
  }
  [[nodiscard]] bool operator==(const ByteClassKey& o) const noexcept {
    return byte_class == o.byte_class && backend == o.backend &&
           view == o.view && device_guid == o.device_guid;
  }
};
enum class ByteClassOpStatus { kOk, kRefusedOverflow, kRefusedUnderflow };
class ByteClassLedger {
public:
  // Checked-add charge under one key (one view). Overflow records
  // nothing and refuses.
  [[nodiscard]] ByteClassOpStatus Charge(const ByteClassKey& key,
                                         std::uint64_t bytes) noexcept {
    if (bytes == 0)
      return ByteClassOpStatus::kOk;
    auto it = entries_.find(key);
    const std::uint64_t cur = it == entries_.end() ? 0 : it->second;
    if (bytes > std::numeric_limits<std::uint64_t>::max() - cur)
      return ByteClassOpStatus::kRefusedOverflow;
    entries_[key] = cur + bytes;
    return ByteClassOpStatus::kOk;
  }
  // Exact refund under one key. Underflow refuses and changes nothing.
  [[nodiscard]] ByteClassOpStatus Refund(const ByteClassKey& key,
                                         std::uint64_t bytes) noexcept {
    if (bytes == 0)
      return ByteClassOpStatus::kOk;
    auto it = entries_.find(key);
    if (it == entries_.end() || bytes > it->second)
      return ByteClassOpStatus::kRefusedUnderflow;
    it->second -= bytes;
    if (it->second == 0)
      entries_.erase(it);
    return ByteClassOpStatus::kOk;
  }
  [[nodiscard]] std::uint64_t BytesFor(const ByteClassKey& key) const noexcept {
    auto it = entries_.find(key);
    return it == entries_.end() ? 0 : it->second;
  }
  // Per-view totals ONLY. There is intentionally no cross-view total.
  [[nodiscard]] std::uint64_t TotalForView(ByteView view) const noexcept {
    std::uint64_t t = 0;
    for (const auto& [k, v] : entries_)
      if (k.view == view)
        t += v;
    return t;
  }
  [[nodiscard]] std::uint64_t TotalForViewClass(ByteView view,
                                                ByteClass c) const noexcept {
    std::uint64_t t = 0;
    for (const auto& [k, v] : entries_)
      if (k.view == view && k.byte_class == c)
        t += v;
    return t;
  }
  [[nodiscard]] std::uint64_t TotalForViewDevice(
      ByteView view, const std::string& guid) const noexcept {
    std::uint64_t t = 0;
    for (const auto& [k, v] : entries_)
      if (k.view == view && k.device_guid == guid)
        t += v;
    return t;
  }
  [[nodiscard]] std::size_t KeyCount() const noexcept {
    return entries_.size();
  }

private:
  std::map<ByteClassKey, std::uint64_t> entries_;
};
// ---- Two constraints, carried separately ---------------------------
// The driver-budget constraint (per backend/device: e.g. the amdgpu
// GTT ceiling, 100 GiB on the Z13 per GTT_BUDGET.md) and the system-
// available constraint (host view) are evaluated as SEPARATE
// inequalities and BOTH must pass. They see the same UMA pages, so
// neither implies the other: a driver may refuse with ample system
// RAM, and spare GTT is not permission while host pressure is high.
// The system test charges the demand PLUS ongoing host pressure
// (bytes the host has already committed beyond the available figure's
// baseline, e.g. the governor snapshot governing usage) against
// system-available. Boundary equality admits in both tests (the
// demand exactly fills the constraint), matching D2's headroom rule.
// A zero budget/available means that constraint is unknown and inert
// (no fabricated verdict), matching D1/D2's T==0 rule.
struct DualConstraintRequest {
  std::uint64_t driver_demand_bytes = 0;
  std::uint64_t driver_used_bytes = 0;    // already in the driver view
  std::uint64_t driver_budget_bytes = 0;  // 0 = unknown, inert
  std::uint64_t host_demand_bytes = 0;
  std::uint64_t host_pressure_bytes = 0;     // ongoing host commitments
  std::uint64_t system_available_bytes = 0;  // 0 = unknown, inert
};
struct DualConstraintDecision {
  bool admitted = false;
  bool driver_pass = false;
  bool system_pass = false;
  std::uint64_t driver_headroom_bytes = 0;
  std::uint64_t system_headroom_bytes = 0;
  std::string_view reason = "";  // empty when admitted
  [[nodiscard]] bool ok() const noexcept { return admitted; }
};
inline constexpr std::string_view kByteClassDriverBudgetExceeded =
    "byte_class_driver_budget_exceeded";
inline constexpr std::string_view kByteClassSystemAvailableExceeded =
    "byte_class_system_available_exceeded";
[[nodiscard]] inline DualConstraintDecision CheckDualConstraint(
    const DualConstraintRequest& r) noexcept {
  DualConstraintDecision d;
  // Driver inequality: used + demand <= budget (checked, saturating).
  if (r.driver_budget_bytes == 0) {
    d.driver_pass = true;
    d.driver_headroom_bytes = 0;
  } else {
    const std::uint64_t room = r.driver_budget_bytes > r.driver_used_bytes
                                   ? r.driver_budget_bytes - r.driver_used_bytes
                                   : 0;
    d.driver_headroom_bytes = room;
    d.driver_pass = r.driver_demand_bytes <= room;
  }
  // System inequality: pressure + demand <= available (checked).
  if (r.system_available_bytes == 0) {
    d.system_pass = true;
    d.system_headroom_bytes = 0;
  } else {
    const std::uint64_t room =
        r.system_available_bytes > r.host_pressure_bytes
            ? r.system_available_bytes - r.host_pressure_bytes
            : 0;
    d.system_headroom_bytes = room;
    d.system_pass = r.host_demand_bytes <= room;
  }
  d.admitted = d.driver_pass && d.system_pass;
  if (!d.admitted)
    d.reason = !d.driver_pass ? kByteClassDriverBudgetExceeded
                              : kByteClassSystemAvailableExceeded;
  return d;
}
}  // namespace gufo::mem
#endif  // GUFO_MEM_BYTE_CLASSES_HPP_
