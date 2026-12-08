// F16-134 adversarial softmax range tests: logits at +-30 and +-100
// through the production host softmax paths (LogitRow exact + approx
// sums and the SamplerState distribution built on them). Every path
// subtracts the row maximum before exp, so no case may produce an
// inf or NaN and the sums must match the double reference exactly.
#include "src/core/sampling.hpp"
#include "src/core/sampling_logit_row.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <string_view>
#include <vector>

namespace {
using gufo::sampling::LogitRow;
using gufo::sampling::LogitRowScratch;
using gufo::sampling::SamplerState;
using gufo::sampling::SamplingConfig;
using gufo::sampling::TokenId;
using gufo::sampling::TokenPenalty;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(1);
  }
}

bool NearRel(double a, double b, double tol) {
  return std::isfinite(a) && std::isfinite(b) &&
         std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}

double ReferenceSum(const std::vector<float>& row, double temperature) {
  double maximum = -std::numeric_limits<double>::infinity();
  for (float v : row)
    if (std::isfinite(v)) maximum = std::max(maximum, static_cast<double>(v));
  double sum = 0.0;
  for (float v : row)
    if (std::isfinite(v))
      sum += std::exp((static_cast<double>(v) - maximum) / temperature);
  return sum;
}

void CheckRow(const std::vector<float>& row, std::string_view name) {
  for (const float temperature : {0.5F, 1.0F, 2.0F}) {
    SamplingConfig config;
    config.temperature = temperature;
    LogitRowScratch scratch;
    LogitRow lr(row, config, std::span<const TokenPenalty>{}, &scratch);
    const double exact = lr.ExactSoftmaxSum();
    Expect(std::isfinite(exact) && exact > 0.0, name);
    Expect(NearRel(exact, ReferenceSum(row, temperature), 1e-12), name);
    if (const auto approx = lr.ApproxSoftmaxSum()) {
      Expect(std::isfinite(approx->low) && std::isfinite(approx->high), name);
      Expect(approx->low <= exact && exact <= approx->high, name);
    }
  }
}

void CheckDistribution(const std::vector<float>& row, TokenId argmax,
                       std::string_view name) {
  SamplingConfig config;
  config.temperature = 1.0F;
  config.seed = 42;
  SamplerState sampler(config);
  const auto dist = sampler.Distribution(row);
  double total = 0.0;
  for (const auto& entry : dist.entries()) {
    Expect(std::isfinite(entry.value) && entry.value >= 0.0 &&
               entry.value <= 1.0,
           name);
    total += entry.value;
  }
  Expect(NearRel(total, 1.0, 1e-6), name);
  Expect(dist.best_token() == argmax, name);
  Expect(std::isfinite(dist.probability(argmax)), name);
}
}  // namespace

int main() {
  // Uniform rows at the adversarial extremes: exp(0) per element, the
  // sum is exactly the row length at any temperature.
  CheckRow(std::vector<float>(257, 100.0F), "uniform +100");
  CheckRow(std::vector<float>(257, -100.0F), "uniform -100");
  CheckRow(std::vector<float>(257, 30.0F), "uniform +30");
  // Full spread in one row.
  CheckRow({100.0F, 30.0F, -30.0F, -100.0F}, "mixed +-100/+-30");
  CheckRow({-100.0F, -30.0F, 30.0F, 100.0F}, "mixed reversed");
  // Ramp across the whole adversarial band.
  std::vector<float> ramp;
  for (int v = -100; v <= 100; v += 4) ramp.push_back(static_cast<float>(v));
  CheckRow(ramp, "ramp -100..100");
  std::vector<float> ramp30;
  for (int v = -30; v <= 30; ++v) ramp30.push_back(static_cast<float>(v));
  CheckRow(ramp30, "ramp -30..30");
  // Non-finite neighbours are skipped, never propagated.
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  CheckRow({100.0F, nan, -100.0F}, "nan neighbour");
  CheckRow({-inf, 100.0F, -inf}, "single finite +100");
  CheckRow({100.0F}, "single element +100");
  // Distributions over the same rows: finite, normalised, argmax true.
  CheckDistribution({100.0F, 30.0F, -30.0F, -100.0F}, 0, "dist mixed");
  CheckDistribution({-100.0F, -30.0F, 30.0F, 100.0F}, 3, "dist reversed");
  CheckDistribution(std::vector<float>(64, 100.0F), 0, "dist uniform +100");
  CheckDistribution(std::vector<float>(64, -100.0F), 0, "dist uniform -100");
  // Greedy and sampled draws on the peaked row land on the argmax.
  {
    SamplingConfig greedy;
    SamplerState sampler(greedy);
    Expect(sampler.Sample(std::vector<float>{100.0F, -100.0F, 0.0F}) == 0,
           "greedy +100 argmax");
  }
  {
    SamplingConfig sampled;
    sampled.temperature = 1.0F;
    sampled.seed = 7;
    SamplerState sampler(sampled);
    Expect(sampler.Sample(std::vector<float>{100.0F, 30.0F, -100.0F}) == 0,
           "sampled +100 argmax");
  }
  std::cout << "softmax_range_test: all adversarial cases finite and exact\n";
  return 0;
}
