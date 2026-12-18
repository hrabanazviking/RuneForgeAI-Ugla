#pragma once

// Host-side helpers for the qwen4exp CLI/chat drivers (drivers.cpp).
// Header-only, in the idiom of mtp_policy.hpp, so the drivers' turn
// bookkeeping can be unit-tested without a GPU or a model.

#include <cstddef>

namespace gufo::models::qwen4exp {

/// Images attach to the last chat message (AttachImages takes
/// messages.back()). A prompt run builds that message only under the
/// chat template, so images with no message have no attach target:
/// calling back() on the empty vector would be undefined behaviour.
/// The driver turns a false result into a checked error.
[[nodiscard]] inline bool ImagesHaveAttachTarget(
    std::size_t image_count, std::size_t message_count) noexcept {
  return image_count == 0 || message_count > 0;
}

}  // namespace gufo::models::qwen4exp
