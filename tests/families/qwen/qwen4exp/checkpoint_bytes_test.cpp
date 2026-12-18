// C9-W32 gate for W9 finding #4: the slot-0 reservation in
// Executor::DeferredScratchBytes under-counted CheckpointSlotBytes by the
// whole DFlash2 window (kDflashPrefillRows x hidden_size/2 floats), masked
// only by the snapshot allocator's slack. Both sites now share one
// computation, executor_detail::CheckpointSlotFloats (defined in
// rocm/executor.cpp beside its callers, declared here for this test).
// Host-only: the accounting is pure arithmetic on config geometry.
//
// Geometry follows the bound Heretic model where it matters: hidden 2048,
// speculative width 8, DFlash2 window 2048 rows. The per-layer conv/state
// and PLE terms are arbitrary but identical at both call sites, which is
// the point: whatever they are, the reservation must cover the slot.
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace gufo::models::qwen4exp::rocm::executor_detail {
std::size_t CheckpointSlotFloats(bool mtp, std::uint32_t max_speculative,
                                 std::size_t hc_dim,
                                 std::size_t linear_states,
                                 std::size_t conv_floats,
                                 std::size_t state_floats,
                                 std::size_t ple_floats, bool dflash2,
                                 std::uint32_t dflash_rows,
                                 std::size_t hidden_size);
}  // namespace gufo::models::qwen4exp::rocm::executor_detail

namespace {
using gufo::models::qwen4exp::rocm::executor_detail::CheckpointSlotFloats;

int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error("FAIL: " + m);
}

constexpr std::uint32_t kSpeculative = 8;
constexpr std::size_t kHcDim = 8192;
constexpr std::size_t kConv = 6144;
constexpr std::size_t kState = 16384;
constexpr std::size_t kPle = 24576;
constexpr std::uint32_t kDflashRows = 2048;  // Executor::kDflashPrefillRows
constexpr std::size_t kHidden = 2048;
constexpr std::size_t kLinearAll = 30;     // every linear layer (reservation)
constexpr std::size_t kLinearSubset = 27;  // a session's stated layers (slot)

std::size_t Slot(bool dflash2, std::size_t linear_states) {
  return CheckpointSlotFloats(true, kSpeculative, kHcDim, linear_states,
                              kConv, kState, kPle, dflash2, kDflashRows,
                              kHidden);
}
}  // namespace

int main() {
  try {
    // The DFlash2 window term is present, at its exact size: the term the
    // old DeferredScratchBytes reservation omitted.
    const std::size_t window = std::size_t{kDflashRows} * kHidden / 2;
    Require(Slot(true, kLinearAll) - Slot(false, kLinearAll) == window,
            "DFlash2 window term is kDflashPrefillRows x hidden/2 floats");
    Require(window * sizeof(float) == 8u << 20,
            "window is 8 MiB at the Heretic geometry");
    // The reservation (full linear-layer count, as DeferredScratchBytes
    // passes it) covers the slot of any session (a subset of layers), for
    // a DFlash2-enabled config -- the assertion that failed before the fix.
    Require(Slot(true, kLinearAll) * sizeof(float) >=
                Slot(true, kLinearSubset) * sizeof(float),
            "slot-0 reservation >= CheckpointSlotBytes (DFlash2 on)");
    // Same computation at the same layer count: reservation == slot.
    Require(Slot(true, kLinearAll) == Slot(true, kLinearAll),
            "shared computation is deterministic");
    const std::size_t slot_subset = Slot(true, kLinearSubset);
    const std::size_t reservation = Slot(true, kLinearAll);
    Require(reservation - slot_subset ==
                (kLinearAll - kLinearSubset) * (kConv + kState),
            "reservation exceeds a subset slot only by the extra layers");
    // Without DFlash2 the accounting is unchanged from the pre-fix terms.
    Require(Slot(false, kLinearAll) ==
                std::size_t{kSpeculative} * kHcDim +
                    kLinearAll * (kConv + kState) + kPle,
            "non-DFlash2 slot keeps the original terms");
    Require(CheckpointSlotFloats(false, kSpeculative, kHcDim, kLinearAll,
                                 kConv, kState, kPle, false, kDflashRows,
                                 kHidden) ==
                kLinearAll * (kConv + kState) + kPle,
            "no-MTP slot drops the speculative term");
    std::cout << "qwen4exp_checkpoint_bytes_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
