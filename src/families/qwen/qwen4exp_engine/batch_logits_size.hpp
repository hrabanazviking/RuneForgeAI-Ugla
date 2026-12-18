#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_BATCH_LOGITS_SIZE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_BATCH_LOGITS_SIZE_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp {

/// Vocabulary rows the shared batch_logits_ buffer must hold, in units of
/// one vocabulary row. Three consumers share the buffer:
///  - MtpHeads stages draft-prefix rows at its tail and addresses
///    `sessions * min(decode_rows, max_logit_rows)` rows;
///  - a wide copy verification (ForwardWide) writes up to max_copy_rows
///    rows for its single session;
///  - an ordinary batched decode writes at most
///    `sessions * min(decode_rows, max_speculative)` rows, and
///    max_speculative is clamped to at most max_logit_rows at creation,
///    so the MtpHeads term already covers it; taking the max of the two
///    row counts keeps the helper right even if that clamp ever changes.
/// The allocator and every consumer must size from this one helper: sizing
/// from max_speculative alone under-allocates whenever
/// max_logit_rows > max_speculative or a wide verification runs.
[[nodiscard]] inline std::size_t BatchLogitsVocabRows(
    std::uint32_t sessions, std::uint32_t decode_rows,
    std::uint32_t max_speculative, std::uint32_t max_logit_rows,
    std::uint32_t max_copy_rows) noexcept {
  const auto batched =
      std::size_t{sessions} *
      std::min(decode_rows, std::max(max_speculative, max_logit_rows));
  return std::max(batched, std::size_t{max_copy_rows});
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_BATCH_LOGITS_SIZE_HPP_
