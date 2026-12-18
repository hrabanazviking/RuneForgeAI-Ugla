#pragma once

// Host-side helpers for the qwen4exp CLI/chat drivers (drivers.cpp).
// Header-only, in the idiom of mtp_policy.hpp, so the drivers' turn
// bookkeeping can be unit-tested without a GPU or a model.

#include <cstddef>
#include <string>
#include <string_view>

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

/// One assistant turn split at the thinking boundary, for the chat
/// driver's history. A reply that closes its think block splits into
/// thought (before </think>) and content (after it). A reply with no
/// </think> never closed a think block: the whole reply is the visible
/// answer, so it is all content and the thought is empty -- the same
/// rule eval's VisibleText applies. (Before this split existed inline,
/// substr(0, npos) copied the entire reply into thought and left the
/// history entry's content empty.)
struct ThinkReplySplit {
  std::string thought;
  std::string content;
};

[[nodiscard]] inline ThinkReplySplit SplitThinkReply(
    std::string_view reply) {
  constexpr std::string_view end = "</think>";
  const auto boundary = reply.find(end);
  if (boundary == std::string_view::npos)
    return {"", std::string(reply)};
  return {std::string(reply.substr(0, boundary)),
          std::string(reply.substr(boundary + end.size()))};
}

}  // namespace gufo::models::qwen4exp
