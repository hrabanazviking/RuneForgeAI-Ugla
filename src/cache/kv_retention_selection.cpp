#include "src/cache/kv_retention_selection.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace gufo::cache {
namespace {

// Max-pool the score stream with a centred window (SnapKV's pooling:
// importance is clustered, so a position inherits the strongest score
// in its neighbourhood and whole clusters are selected together).
std::vector<double> PooledScores(std::span<const double> scores,
                                 std::size_t kernel) {
  const std::size_t n = scores.size();
  std::vector<double> pooled(n, 0.0);
  if (kernel <= 1 || n == 0) {
    std::copy(scores.begin(), scores.end(), pooled.begin());
    return pooled;
  }
  const std::size_t half = kernel / 2;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t lo = (i >= half) ? i - half : 0;
    const std::size_t hi = std::min(n - 1, i + half);
    double best = scores[lo];
    for (std::size_t j = lo + 1; j <= hi; ++j) best = std::max(best, scores[j]);
    pooled[i] = best;
  }
  return pooled;
}

}  // namespace

KvRetentionSelection SelectKvRetention(std::span<const double> scores,
                                       const KvRetentionConfig& config,
                                       KvRetentionStrategy strategy) {
  const std::size_t n = scores.size();
  KvRetentionSelection out;
  if (n == 0 || config.budget == 0) return out;
  const std::size_t budget = std::min(config.budget, n);

  std::vector<char> mandatory(n, 0);
  std::vector<std::size_t> mandatory_order;
  const std::size_t sinks = std::min(config.sink_tokens, n);
  for (std::size_t i = 0; i < sinks; ++i) {
    mandatory[i] = 1;
    mandatory_order.push_back(i);
  }
  const std::size_t recent = std::min(config.recent_tokens, n);
  for (std::size_t i = n - recent; i < n; ++i) {
    if (!mandatory[i]) {
      mandatory[i] = 1;
      mandatory_order.push_back(i);
    }
  }

  std::vector<char> chosen(n, 0);
  std::size_t picked = 0;
  for (std::size_t idx : mandatory_order) {
    if (picked >= budget) break;
    chosen[idx] = 1;
    ++picked;
  }

  if (picked < budget) {
    std::vector<std::size_t> rest;
    rest.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
      if (!chosen[i]) rest.push_back(i);
    const std::size_t want = budget - picked;
    switch (strategy) {
      case KvRetentionStrategy::kSnapKvPooled:
      case KvRetentionStrategy::kH2oCumulative: {
        const std::vector<double> rank_scores =
            (strategy == KvRetentionStrategy::kSnapKvPooled)
                ? PooledScores(scores, config.pool_kernel)
                : std::vector<double>(scores.begin(), scores.end());
        std::sort(rest.begin(), rest.end(), [&](std::size_t a, std::size_t b) {
          if (rank_scores[a] != rank_scores[b])
            return rank_scores[a] > rank_scores[b];
          return a < b;
        });
        for (std::size_t k = 0; k < want && k < rest.size(); ++k)
          chosen[rest[k]] = 1;
        break;
      }
      case KvRetentionStrategy::kUniformStride: {
        // Evenly spaced picks over the non-mandatory positions, in
        // order -- the position-blind control.
        const double step =
            static_cast<double>(rest.size()) / static_cast<double>(want);
        for (std::size_t k = 0; k < want; ++k) {
          const std::size_t at =
              static_cast<std::size_t>(static_cast<double>(k) * step);
          chosen[rest[std::min(at, rest.size() - 1)]] = 1;
        }
        break;
      }
      case KvRetentionStrategy::kRecentOnly: {
        // The sliding-window control: the largest indices win.
        for (std::size_t k = 0; k < want && k < rest.size(); ++k)
          chosen[rest[rest.size() - 1 - k]] = 1;
        break;
      }
    }
  }

  double total = 0.0;
  double kept = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    total += scores[i];
    if (chosen[i]) {
      out.retained.push_back(i);
      kept += scores[i];
    }
  }
  out.retained_score_mass = (total > 0.0) ? kept / total : 0.0;
  return out;
}

KvFidelity GradeKvRetention(std::span<const double> oracle_weights,
                              std::span<const double> values,
                              std::size_t value_dim,
                              std::span<const std::size_t> retained) {
  const std::size_t n = oracle_weights.size();
  KvFidelity out;
  std::vector<char> in(n, 0);
  double mass = 0.0;
  for (std::size_t idx : retained) {
    in[idx] = 1;
    mass += oracle_weights[idx];
  }
  out.retained_mass = mass;
  std::vector<double> oracle(value_dim, 0.0);
  std::vector<double> kept(value_dim, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double w = oracle_weights[i];
    if (w == 0.0) continue;
    for (std::size_t d = 0; d < value_dim; ++d) {
      oracle[d] += w * values[i * value_dim + d];
      if (in[i]) kept[d] += w * values[i * value_dim + d];
    }
  }
  double diff_sq = 0.0;
  double oracle_sq = 0.0;
  const double renorm = (mass > 0.0) ? 1.0 / mass : 0.0;
  for (std::size_t d = 0; d < value_dim; ++d) {
    const double r = kept[d] * renorm;
    diff_sq += (r - oracle[d]) * (r - oracle[d]);
    oracle_sq += oracle[d] * oracle[d];
  }
  out.relative_output_error =
      (oracle_sq > 0.0) ? std::sqrt(diff_sq) / std::sqrt(oracle_sq) : 0.0;
  return out;
}

double KvBytesForRetained(std::size_t retained, double bytes_per_token) {
  return static_cast<double>(retained) * bytes_per_token;
}

double ModelledDecodeSpeedup(double retained_fraction,
                               double attention_share) {
  const double denom =
      (1.0 - attention_share) + attention_share * retained_fraction;
  return (denom > 0.0) ? 1.0 / denom : 0.0;
}

}  // namespace gufo::cache
