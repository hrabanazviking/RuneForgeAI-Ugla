#include <cstddef>
#include <iostream>
#include <string_view>

#include "src/families/qwen/qwen4exp_engine/chat_turn.hpp"

namespace {
using gufo::models::qwen4exp::ImagesHaveAttachTarget;
void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}
}  // namespace

int main() {
  // No images: nothing to attach, always fine (the plain prompt path).
  Expect(ImagesHaveAttachTarget(0, 0), "no images, no messages");
  Expect(ImagesHaveAttachTarget(0, 2), "no images, with messages");
  // Images with a chat message (chat template on): attach to its back().
  Expect(ImagesHaveAttachTarget(1, 1), "one image, one message");
  Expect(ImagesHaveAttachTarget(3, 2), "images, system+user messages");
  // Images without any chat message (chat template off): no target.
  // Before the fix the driver called messages.back() here regardless,
  // which is undefined behaviour on an empty vector.
  Expect(!ImagesHaveAttachTarget(1, 0), "one image, no messages");
  Expect(!ImagesHaveAttachTarget(4, 0), "many images, no messages");
  std::cout << "qwen4exp_image_attach_test: all checks passed\n";
  return 0;
}
