#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>

#include "src/families/qwen/qwen4exp_engine/batch_logits_size.hpp"

namespace q4 = gufo::models::qwen4exp;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

namespace {

// The pre-fix AllocateBatch expression, kept here only to pin that it was
// too small for the configurations below (kBatchSessions=8, kDecodeRows=8
// in rocm/batch.cpp).
std::size_t OldAllocatorRows(std::uint32_t max_speculative) {
  return std::size_t{8} * std::min<std::uint32_t>(8, max_speculative);
}

void CheckRows(std::uint32_t spec, std::uint32_t logit_rows,
               std::uint32_t copy_rows, std::size_t expected,
               const char* message) {
  Require(q4::BatchLogitsVocabRows(8, 8, spec, logit_rows, copy_rows) ==
              expected,
          message);
}

}  // namespace

int main() {
  // spec=4, logit_rows=16: MtpHeads addresses 8 * min(8, 16) = 64 rows;
  // the old allocator reserved 8 * min(8, 4) = 32, so the heads staged
  // past the allocation.
  Require(OldAllocatorRows(4) == 32, "old formula pin (spec=4)");
  CheckRows(4, 16, 0, 64, "logit rows above speculative must size the buffer");
  // spec=1 with a 64-row wide copy verification: ForwardWide writes up to
  // max_copy_rows rows; the old allocator reserved 8.
  Require(OldAllocatorRows(1) == 8, "old formula pin (spec=1)");
  CheckRows(1, 1, 64, 64, "wide copy rows must size the buffer");
  // Both pressures at once, and the ordinary configurations stay exact.
  CheckRows(4, 16, 64, 64, "logit and wide rows together");
  CheckRows(8, 8, 64, 64, "full-width configuration");
  CheckRows(2, 4, 16, 32, "batched term dominates smaller wide rows");
  CheckRows(1, 1, 0, 8, "minimum configuration");
  std::cout << "qwen4exp_batch_logits_test: ok\n";
  return 0;
}
