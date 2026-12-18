#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>

namespace gufo::models::qwen4exp {
namespace {
bool IsDraft(ContinuationPart part) {
  return part == ContinuationPart::kDraftKey ||
         part == ContinuationPart::kDraftValue ||
         part == ContinuationPart::kDraftPooledKeys ||
         part == ContinuationPart::kDraftRawKeys ||
         part == ContinuationPart::kDraftResidual;
}
// Component sizes are products of hand-built config fields; an unchecked
// product wraps size_t and sizes a tiny component for an absurd geometry.
std::size_t CheckedMul(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::invalid_argument("qwen4exp continuation size overflow");
  return a * b;
}
std::size_t CheckedAdd(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a)
    throw std::invalid_argument("qwen4exp continuation size overflow");
  return a + b;
}
bool IsPool(ContinuationPart part) {
  return part == ContinuationPart::kPooledKeys ||
         part == ContinuationPart::kDraftPooledKeys;
}
}  // namespace

ContinuationLayout::ContinuationLayout(const Config& c, bool mtp,
                                       std::uint32_t context,
                                       std::uint32_t kept_rows,
                                       std::size_t draft_window_bytes)
    : context_(context), ratio_(c.compress_ratio), mtp_(mtp) {
  if (!context || context > c.MaxContextLength() || !ratio_ ||
      !c.full_attention_interval || !c.num_layers || !c.AttentionKvDim() ||
      !c.indexer_head_dim || !c.indexer_top_k || !c.ssm_conv_kernel ||
      !c.ssm_head_dim || !c.ssm_num_v_heads || !c.HcDim() || !c.vocab_size ||
      (mtp && !kept_rows))
    throw std::invalid_argument("invalid qwen4exp continuation geometry");
  // The load path stores the window header inside this component and the
  // rows after it (bytes - header); a nonzero window smaller than the
  // header would underflow that subtraction to ~2^64 bytes.
  if (draft_window_bytes &&
      draft_window_bytes < sizeof(Dflash2::WindowHeader))
    throw std::invalid_argument(
        "qwen4exp draft window smaller than its header");
  // Config::Validate rejects these on GGUF paths, but a hand-built
  // Config reaches PleConvHistory() here first: ple_conv_kernel == 0
  // underflows (kernel - 1) * ngram in uint32_t, and a PLE layer outside
  // the trunk or a zero-width n-gram geometry sizes a bogus component.
  if (c.ple_layer >= 0 &&
      (static_cast<std::uint32_t>(c.ple_layer) >= c.num_layers ||
       !c.ple_conv_kernel || c.ple_ngram_size < 2 || !c.ple_head_dim))
    throw std::invalid_argument("invalid qwen4exp continuation geometry");
  raw_capacity_ = std::min(context, std::max(c.indexer_top_k, ratio_ - 1));
  const auto add = [&](ContinuationPart part, std::size_t row,
                       std::size_t state, std::uint32_t layer = 0) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    components_.push_back({{{id},
                            1,
                            row ? cache::ComponentKind::kAppendRows
                                : cache::ComponentKind::kPrivateState,
                            row,
                            row ? cache::Rows{256} : 0,
                            state},
                           part,
                           layer});
  };
  add(ContinuationPart::kTokens, sizeof(std::int32_t), 0);
  add(ContinuationPart::kLogits, 0,
      CheckedMul(c.vocab_size, sizeof(float)));
  add(ContinuationPart::kMetadata, 0, kContinuationMetadataBytes);
  for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
    if (c.IsLinearLayer(layer)) {
      add(ContinuationPart::kConvolution, 0,
          CheckedMul(
              CheckedMul(c.ssm_conv_kernel - 1, c.SsmConvChannels()),
              sizeof(float)),
          layer);
      add(ContinuationPart::kRecurrent, 0,
          CheckedMul(CheckedMul(CheckedMul(c.ssm_num_v_heads,
                                           c.ssm_head_dim),
                                c.ssm_head_dim),
                     sizeof(float)),
          layer);
    } else {
      add(ContinuationPart::kKey, std::size_t{c.AttentionKvDim()} * 2, 0,
          layer);
      add(ContinuationPart::kValue, std::size_t{c.AttentionKvDim()} * 2, 0,
          layer);
      add(ContinuationPart::kPooledKeys, std::size_t{c.indexer_head_dim} * 2, 0,
          layer);
      add(ContinuationPart::kRawKeys, 0,
          CheckedMul(CheckedMul(raw_capacity_, c.indexer_head_dim),
                     sizeof(float)),
          layer);
    }
  }
  if (c.ple_layer >= 0)
    add(ContinuationPart::kPleHistory, 0,
        CheckedMul(CheckedMul(c.PleConvHistory(), c.HcDim()),
                   sizeof(float)));
  if (mtp) {
    add(ContinuationPart::kDraftKey, std::size_t{c.AttentionKvDim()} * 2, 0);
    add(ContinuationPart::kDraftValue, std::size_t{c.AttentionKvDim()} * 2, 0);
    add(ContinuationPart::kDraftPooledKeys, std::size_t{c.indexer_head_dim} * 2,
        0);
    add(ContinuationPart::kDraftRawKeys, 0,
        CheckedMul(CheckedMul(raw_capacity_, c.indexer_head_dim),
                   sizeof(float)));
    add(ContinuationPart::kDraftResidual, 0,
        CheckedMul(c.HcDim(), sizeof(float)));
    add(ContinuationPart::kKeptHidden, 0,
        CheckedMul(CheckedMul(kept_rows, c.HcDim()), sizeof(float)));
  }
  if (draft_window_bytes)
    add(ContinuationPart::kDraftWindow, 0, draft_window_bytes);
}

std::vector<cache::ComponentPosition> ContinuationLayout::Positions(
    std::uint32_t target, std::uint32_t draft, std::uint32_t blocks,
    std::uint32_t draft_blocks) const {
  if (target > context_ || draft > target || blocks > target / ratio_ ||
      draft_blocks > draft / ratio_ ||
      target - blocks * ratio_ > raw_capacity_ ||
      draft - draft_blocks * ratio_ > raw_capacity_ ||
      (!mtp_ && (draft || draft_blocks)))
    throw std::invalid_argument("invalid qwen4exp continuation frontier");
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& component : components_) {
    const bool draft_part = IsDraft(component.part);
    // Private state belongs to this target checkpoint, including the lagging
    // predictor's residual and raw ring. Its execution frontier is recorded
    // by the draft row components and private metadata.
    positions.push_back(
        {component.descriptor.id,
         component.descriptor.kind == cache::ComponentKind::kPrivateState
             ? target
         : IsPool(component.part) ? (draft_part ? draft_blocks : blocks)
                                  : (draft_part ? draft : target)});
  }
  return positions;
}

std::size_t ContinuationLayout::PrivateBytes() const noexcept {
  // noexcept: saturate instead of throwing. The ctor's checked arithmetic
  // bounds every component, so saturation is unreachable for layouts that
  // exist; it only keeps the sum defined for any future component source.
  std::size_t bytes = 0;
  for (const auto& component : components_) {
    const auto state = component.descriptor.state_bytes;
    bytes = state > std::numeric_limits<std::size_t>::max() - bytes
                ? std::numeric_limits<std::size_t>::max()
                : bytes + state;
  }
  return bytes;
}
std::vector<ContinuationBackingClass> ContinuationLayout::BackingPlan(
    std::size_t ram, std::uint32_t concurrency) const {
  if (!concurrency || concurrency > 8)
    throw std::invalid_argument("invalid continuation backing concurrency");
  // Private frontiers, rows and tails share the same committed pages. Fixed
  // per-component classes can exhaust private backing while rows remain free.
  // Contiguous page groups retain one payload owner and charge all slack.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

std::size_t ContinuationLayout::RowBytes(std::uint32_t target,
                                         std::uint32_t draft,
                                         std::uint32_t blocks,
                                         std::uint32_t draft_blocks) const {
  const auto positions = Positions(target, draft, blocks, draft_blocks);
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < components_.size(); ++i)
    bytes = CheckedAdd(bytes, CheckedMul(components_[i].descriptor.row_bytes,
                                         positions[i].valid_rows));
  return bytes;
}
}  // namespace gufo::models::qwen4exp
