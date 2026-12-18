#include <iostream>
#include <string_view>

#include "src/families/qwen/qwen4exp_engine/chat_turn.hpp"

namespace {
using gufo::models::qwen4exp::SplitThinkReply;
void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}
}  // namespace

int main() {
  // Closed think block: thought before </think>, content after it.
  const auto closed = SplitThinkReply("plan the route</think>The answer.");
  Expect(closed.thought == "plan the route", "closed: thought");
  Expect(closed.content == "The answer.", "closed: content");
  // No </think>: the whole reply is the visible answer. Before the fix
  // the chat driver stored it all as thought and left content empty,
  // corrupting the next turn's history.
  const auto open = SplitThinkReply("Just a plain answer.");
  Expect(open.thought.empty(), "unclosed: thought stays empty");
  Expect(open.content == "Just a plain answer.", "unclosed: all content");
  // An unterminated think block is likewise all visible text.
  const auto unterm = SplitThinkReply("<think>still reasoning, cut off");
  Expect(unterm.thought.empty(), "unterminated: thought stays empty");
  Expect(unterm.content == "<think>still reasoning, cut off",
         "unterminated: all content");
  // Edge cases: empty reply, boundary at the very start, empty content.
  const auto empty = SplitThinkReply("");
  Expect(empty.thought.empty() && empty.content.empty(), "empty reply");
  const auto at_start = SplitThinkReply("</think>answer only");
  Expect(at_start.thought.empty() && at_start.content == "answer only",
         "boundary at start");
  const auto no_content = SplitThinkReply("only thought</think>");
  Expect(no_content.thought == "only thought" && no_content.content.empty(),
         "empty content after boundary");
  std::cout << "qwen4exp_chat_split_test: all checks passed\n";
  return 0;
}
