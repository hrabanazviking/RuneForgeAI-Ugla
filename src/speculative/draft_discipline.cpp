#include "src/speculative/draft_discipline.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gufo::draft {

std::string_view HeadPrecisionName(HeadPrecision p) noexcept {
  switch (p) {
    case HeadPrecision::kF32: return "F32";
    case HeadPrecision::kF16: return "F16";
    case HeadPrecision::kBF16: return "BF16";
    case HeadPrecision::kQ8_0: return "Q8_0";
    case HeadPrecision::kQ4_0: return "Q4_0";
    case HeadPrecision::kQ5_0: return "Q5_0";
    case HeadPrecision::kQ5_1: return "Q5_1";
    case HeadPrecision::kQ4_K: return "Q4_K";
    case HeadPrecision::kQ5_K: return "Q5_K";
    case HeadPrecision::kQ6_K: return "Q6_K";
    case HeadPrecision::kOther: return "other";
  }
  return "other";
}

bool AdmittedMtpHeadPrecision(HeadPrecision p) noexcept {
  switch (p) {
    case HeadPrecision::kF16:
    case HeadPrecision::kBF16:
    case HeadPrecision::kQ8_0:
    case HeadPrecision::kQ4_0:
    case HeadPrecision::kQ4_K:
    case HeadPrecision::kQ5_K:
    case HeadPrecision::kQ6_K:
      return true;
    default:
      return false;
  }
}

std::optional<std::string> CheckMtpHeadPrecision(HeadPrecision filed,
                                                 HeadPrecision resident) {
  if (!AdmittedMtpHeadPrecision(filed)) {
    return "MTP head precision assertion failed: the draft LM head "
           "'token_embd.weight' is filed as " +
           std::string(HeadPrecisionName(filed)) +
           ", a precision the draft path cannot execute at its filed "
           "precision (the MTP head must be filed as one of F16, BF16, "
           "Q8_0, Q4_0, Q4_K, Q5_K, Q6_K); refusing to skip, repack or "
           "rebind the MTP head silently";
  }
  if (resident != filed) {
    return "MTP head precision assertion failed: the draft LM head "
           "'token_embd.weight' is filed as " +
           std::string(HeadPrecisionName(filed)) + " but resident as " +
           std::string(HeadPrecisionName(resident)) +
           "; refusing to serve a silently repacked MTP head";
  }
  return std::nullopt;
}

float CycleCosts::VerifyMs(std::size_t rows) const noexcept {
  if (rows == 0) rows = 1;
  if (rows > verify_ms.size()) rows = verify_ms.size();
  return verify_ms[rows - 1];
}

ChainOutcome EvaluateChain(std::span<const double> depth_acceptance,
                           std::uint32_t cap, const CycleCosts& costs) {
  ChainOutcome out;
  out.cap = cap;
  double survival = 1.0;
  double accepted = 0.0;
  const std::size_t n =
      std::min<std::size_t>(cap, depth_acceptance.size());
  for (std::size_t i = 0; i < n; ++i) {
    survival *= depth_acceptance[i];
    accepted += survival;
  }
  out.expected_accepted = accepted;
  out.expected_emitted = 1.0 + accepted;
  out.cycle_ms = static_cast<double>(cap) * costs.draft_step_ms +
                 costs.VerifyMs(static_cast<std::size_t>(cap) + 1);
  out.tokens_per_second = out.expected_emitted / out.cycle_ms * 1000.0;
  return out;
}

ChainOutcome BestChainCap(std::span<const double> depth_acceptance,
                          std::uint32_t max_cap, const CycleCosts& costs) {
  ChainOutcome best = EvaluateChain(depth_acceptance, 1, costs);
  for (std::uint32_t cap = 2; cap <= max_cap; ++cap) {
    const ChainOutcome o = EvaluateChain(depth_acceptance, cap, costs);
    if (o.tokens_per_second > best.tokens_per_second) best = o;
  }
  return best;
}

TreeOutcome EvaluateTree(std::span<const double> depth_acceptance,
                         std::uint32_t depth, std::size_t node_budget,
                         double sibling_acceptance,
                         const CycleCosts& costs) {
  TreeOutcome out;
  out.depth = depth;
  out.node_budget = node_budget;
  // Sibling slots per depth: the budget beyond the chain's own nodes,
  // spread evenly over the depths (EAGLE-2's trees are not uniform; the
  // even spread is the neutral assumption, stated in the record).
  const double siblings_per_depth =
      depth == 0 ? 0.0
                 : static_cast<double>(node_budget > depth ? node_budget - depth
                                                          : 0) /
                       static_cast<double>(depth);
  const double rescue =
      1.0 - std::pow(1.0 - sibling_acceptance, siblings_per_depth);
  double survival = 1.0;
  double accepted = 0.0;
  const std::size_t n =
      std::min<std::size_t>(depth, depth_acceptance.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double p = depth_acceptance[i];
    const double q = p + (1.0 - p) * rescue;
    survival *= q;
    accepted += survival;
  }
  out.expected_emitted = 1.0 + accepted;
  out.cycle_ms = static_cast<double>(depth) * costs.draft_step_ms +
                 costs.VerifyMs(node_budget);
  out.tokens_per_second = out.expected_emitted / out.cycle_ms * 1000.0;
  return out;
}

double RequiredSiblingAcceptance(std::span<const double> depth_acceptance,
                                 std::uint32_t depth,
                                 std::size_t node_budget,
                                 const CycleCosts& costs) {
  const double chain_tps =
      EvaluateChain(depth_acceptance, depth, costs).tokens_per_second;
  const auto tree_tps = [&](double s) {
    return EvaluateTree(depth_acceptance, depth, node_budget, s, costs)
        .tokens_per_second;
  };
  if (tree_tps(1.0) <= chain_tps) return 1.0;
  double lo = 0.0, hi = 1.0;
  for (int it = 0; it < 60; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (tree_tps(mid) > chain_tps) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return hi;
}

DeltaCharacterisation CharacteriseDelta(std::span<const float> ar_logits) {
  DeltaCharacterisation out;
  if (ar_logits.size() < 2) return out;
  float top1 = std::numeric_limits<float>::lowest();
  float top2 = std::numeric_limits<float>::lowest();
  for (const float v : ar_logits) {
    if (v > top1) {
      top2 = top1;
      top1 = v;
    } else if (v > top2) {
      top2 = v;
    }
  }
  out.margin_nats = static_cast<double>(top1) - static_cast<double>(top2);
  out.near_tie = out.margin_nats <= kNearTieBandNats;
  return out;
}

}  // namespace gufo::draft
