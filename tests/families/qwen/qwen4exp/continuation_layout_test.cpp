// Boundary contract of the qwen4exp continuation layout (C9-W17): the
// canonical pooled frontier the executor produces (blocks lag at zero until
// the position passes indexer_top_k, then blocks = position / compress_ratio)
// must be accepted at every position, the un-pooled tail must fit the raw
// ring exactly at raw_capacity and be rejected one block past it, and
// RowBytes must equal the sum over the component positions.
#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

#include <iostream>
#include <stdexcept>

namespace qwen4 = gufo::models::qwen4exp;
namespace {
void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
template <class F>
void Reject(F&& fn) {
  bool rejected = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "invalid frontier was accepted");
}
qwen4::Config Geometry() {
  qwen4::Config c;
  c.num_layers = 4;
  c.hidden_size = 64;
  c.vocab_size = 100;
  c.context_length = 4096;
  c.hc_count = 2;
  c.full_attention_interval = 2;
  c.num_heads = 4;
  c.num_kv_heads = 2;
  c.head_dim = 32;
  c.indexer_head_dim = 16;
  c.indexer_top_k = 64;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 16;
  c.ssm_num_k_heads = 2;
  c.ssm_num_v_heads = 4;
  return c;
}
}  // namespace
int main() {
  try {
    const auto c = Geometry();
    const qwen4::ContinuationLayout layout(c, false, 1024, 0);
    Require(layout.RawCapacity() == 64, "raw capacity is not indexer_top_k");
    for (std::uint32_t target = 0; target <= 1024; ++target) {
      const std::uint32_t blocks =
          target > c.indexer_top_k ? target / c.compress_ratio : 0;
      const auto positions = layout.Positions(target, 0, blocks, 0);
      Require(positions.size() == layout.Components().size(),
              "incomplete positions");
      for (std::size_t i = 0; i < positions.size(); ++i) {
        const auto part = layout.Components()[i].part;
        if (part == qwen4::ContinuationPart::kPooledKeys)
          Require(positions[i].valid_rows == blocks, "pooled rows differ");
        if (part == qwen4::ContinuationPart::kTokens)
          Require(positions[i].valid_rows == target, "token rows differ");
      }
    }
    (void)layout.Positions(64, 0, 0, 0);  // tail == raw capacity
    Reject([&] { (void)layout.Positions(68, 0, 0, 0); });
    Reject([&] { (void)layout.Positions(1025, 0, 0, 0); });
    Reject([&] { (void)layout.Positions(10, 1, 0, 0); });  // draft w/o MTP
    const auto positions = layout.Positions(100, 0, 25, 0);
    std::size_t manual = 0;
    for (std::size_t i = 0; i < positions.size(); ++i)
      manual += layout.Components()[i].descriptor.row_bytes *
                positions[i].valid_rows;
    Require(layout.RowBytes(100, 0, 25, 0) == manual, "row bytes differ");
    const qwen4::ContinuationLayout mtp(c, true, 1024, 3);
    const auto draft_positions = mtp.Positions(100, 99, 25, 24);
    bool saw_draft = false;
    for (std::size_t i = 0; i < draft_positions.size(); ++i)
      if (mtp.Components()[i].part == qwen4::ContinuationPart::kDraftKey) {
        Require(draft_positions[i].valid_rows == 99, "draft rows differ");
        saw_draft = true;
      }
    Require(saw_draft, "no draft key component");
    Reject([&] { (void)mtp.Positions(100, 101, 25, 24); });
    std::cout << "qwen4exp continuation layout: PASS\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
