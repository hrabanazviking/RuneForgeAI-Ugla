// F16-137 sampling numerics: chi-square-class distribution tests for
// the production sampler vs an independent F64 reference sampler on
// fixed logits, at production settings. Bands PRE-REGISTERED in
// docs/internal/SAMPLING_NUMERICS.md before this test was run:
// kept-set exact, per-token prob abs 1e-9, chi-square p >= 1e-3 per
// case (N=120000, bins expected>=10, rarer pooled), tail bin within
// 4 sigma, greedy == argmax.
#include "src/core/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace {
using gufo::sampling::SamplerState;
using gufo::sampling::SamplingConfig;
using gufo::sampling::TokenId;

int g_failures = 0;
void Expect(bool ok, const std::string& msg) {
  if (!ok) { std::cerr << "FAILED: " << msg << '\n'; ++g_failures; }
}

// Independent F64 reference: widen, max-subtract, exp in double,
// sort desc by logit (token asc tie-break), apply top-k, top-p
// (double cumulative), renormalize. Returns token -> probability.
std::map<TokenId, double> Reference(const std::vector<float>& row,
                                    const SamplingConfig& cfg) {
  struct E { TokenId t; double v; };
  std::vector<E> es;
  double mx = -1e300;
  for (size_t i = 0; i < row.size(); ++i)
    if (std::isfinite(row[i])) mx = std::max(mx, (double)row[i]);
  for (size_t i = 0; i < row.size(); ++i)
    if (std::isfinite(row[i])) es.push_back({(TokenId)i, (double)row[i]});
  std::sort(es.begin(), es.end(), [](const E& a, const E& b) {
    return a.v != b.v ? a.v > b.v : a.t < b.t; });
  if (cfg.top_k > 0 && es.size() > (size_t)cfg.top_k)
    es.resize((size_t)cfg.top_k);
  std::vector<double> w(es.size());
  double sum = 0;
  for (size_t i = 0; i < es.size(); ++i) {
    w[i] = std::exp((es[i].v - mx) / (double)cfg.temperature); sum += w[i]; }
  if (cfg.top_p < 1.0F) {
    double cum = 0; size_t keep = es.size();
    for (size_t i = 0; i < es.size(); ++i) {
      cum += w[i] / sum;
      if (cum >= (double)cfg.top_p) { keep = i + 1; break; } }
    es.resize(keep); w.resize(keep);
    sum = 0; for (double x : w) sum += x;
  }
  std::map<TokenId, double> out;
  for (size_t i = 0; i < es.size(); ++i) out[es[i].t] = w[i] / sum;
  return out;
}

// Regularized upper incomplete gamma Q(a,x) (Numerical Recipes
// series / continued fraction), for the chi-square p-value.
double GammaQ(double a, double x) {
  if (x < 0 || a <= 0) return 1.0;
  if (x == 0) return 1.0;
  const double gln = std::lgamma(a);
  if (x < a + 1.0) {
    double ap = a, s = 1.0 / a, d = s;
    for (int n = 0; n < 1000; ++n) {
      d *= x / ++ap; s += d; if (std::abs(d) < std::abs(s) * 1e-15) break; }
    return 1.0 - s * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (int i = 1; i < 1000; ++i) {
    double an = -i * (i - a);
    b += 2; d = an * d + b; if (std::abs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (std::abs(c) < 1e-300) c = 1e-300;
    d = 1 / d; double del = d * c; h *= del;
    if (std::abs(del - 1) < 1e-15) break; }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

float RoundF16(float f) {  // round-to-nearest-even float -> half -> float
  std::uint32_t x = std::bit_cast<std::uint32_t>(f);
  std::uint32_t sign = (x >> 16) & 0x8000;
  int exp = (int)((x >> 23) & 0xff) - 112;
  std::uint32_t mant = x & 0x7fffff;
  if (exp <= 0) return std::bit_cast<float>(sign << 16);  // rows stay > 1 in exp range used; subnormal not exercised
  std::uint32_t half = sign | ((std::uint32_t)exp << 10) | (mant >> 13);
  std::uint32_t rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) ++half;
  std::uint32_t out = ((half & 0x8000) << 16) |
      (((half >> 10) & 0x1f) + 112) << 23 | ((half & 0x3ff) << 13);
  return std::bit_cast<float>(out);
}

struct Cfg { const char* name; float t; float p; std::int32_t k; };

void RunCase(const std::vector<float>& row, const char* rname, Cfg c,
             std::int64_t seed) {
  SamplingConfig cfg; cfg.temperature = c.t; cfg.top_p = c.p;
  cfg.top_k = c.k; cfg.seed = seed;
  const auto ref = Reference(row, cfg);
  SamplerState probe(cfg);
  const auto dist = probe.Distribution(row);
  std::map<TokenId, double> prod;
  for (const auto& e : dist.entries()) prod[e.token] = e.value;
  Expect(prod.size() == ref.size(), std::string(rname) + "/" + c.name + " kept-set size");
  double maxdiff = 0;
  for (const auto& [tok, pv] : ref) {
    auto it = prod.find(tok);
    Expect(it != prod.end(), std::string(rname) + "/" + c.name + " kept token present");
    if (it != prod.end()) maxdiff = std::max(maxdiff, std::abs(it->second - pv));
  }
  Expect(maxdiff <= 1e-9, std::string(rname) + "/" + c.name + " prob abs 1e-9");
  // Empirical draws.
  constexpr int kN = 120000;
  SamplerState sampler(cfg);
  std::map<TokenId, long long> counts;
  for (int i = 0; i < kN; ++i) counts[sampler.Sample(row)]++;
  double chi2 = 0, tail_exp = 0, tail_obs = 0; long long bins = 0;
  for (const auto& [tok, pv] : ref) {
    double e = kN * pv; long long o = counts[tok];
    if (e >= 10) { chi2 += (o - e) * (o - e) / e; ++bins; }
    else { tail_exp += e; tail_obs += o; }
  }
  long long nbins = bins + (tail_exp > 0 ? 1 : 0);
  if (tail_exp > 0) chi2 += (tail_obs - tail_exp) * (tail_obs - tail_exp) / tail_exp;
  double df = (double)nbins - 1;
  double pval = df > 0 ? GammaQ(df / 2, chi2 / 2) : 1.0;
  double tail_sigma = tail_exp > 0 ? std::sqrt(tail_exp) : 1;
  double tail_z = tail_exp > 0 ? std::abs(tail_obs - tail_exp) / tail_sigma : 0;
  std::cout << rname << "/" << c.name << " kept=" << ref.size()
            << " maxdiff=" << maxdiff << " chi2=" << chi2 << " df=" << df
            << " p=" << pval << " tail_exp=" << tail_exp
            << " tail_obs=" << tail_obs << " tail_z=" << tail_z << '\n';
  Expect(pval >= 1e-3, std::string(rname) + "/" + c.name + " chi2 p>=1e-3");
  Expect(tail_exp == 0 || tail_z <= 4.0, std::string(rname) + "/" + c.name + " tail 4 sigma");
}
}  // namespace

int main() {
  std::vector<float> a = {2, 1, 0.5f, 0, -0.5f, -1, -2, -4};
  std::vector<float> b = {3, 2, 1};
  for (int i = 0; i < 61; ++i) b.push_back(-1.0f - 0.12f * i);  // long tail to ~-8.3
  std::vector<float> cu;
  for (int i = 0; i < 32; ++i) cu.push_back(0.05f * ((i * 7) % 5) - 0.1f);
  const Cfg cfgs[] = {{"P1", 1.0f, 0.95f, 0}, {"P2", 0.7f, 0.8f, 20}, {"P3", 1.0f, 1.0f, 0}};
  std::int64_t seed = 137001;
  for (const auto& c : cfgs) { RunCase(a, "A8", c, seed); RunCase(b, "B64tail", c, seed + 1); RunCase(cu, "C32uni", c, seed + 2); seed += 10; }
  // Greedy untouched: argmax on every row.
  for (const auto& row : {a, b, cu}) {
    SamplingConfig g; SamplerState s(g);
    TokenId want = (TokenId)(std::max_element(row.begin(), row.end()) - row.begin());
    for (int i = 0; i < 100; ++i) Expect(s.Sample(row) == want, "greedy argmax");
  }
  // Annex: F16-rounded input logits, distribution shift (measurement).
  for (float t : {1.0f, 0.7f}) {
    SamplingConfig cfg; cfg.temperature = t; cfg.top_p = 1.0f;
    auto base = Reference(b, cfg);
    std::vector<float> rounded; for (float v : b) rounded.push_back(RoundF16(v));
    auto rr = Reference(rounded, cfg);
    double maxabs = 0, maxrel = 0;
    for (const auto& [tok, pv] : base) if (pv >= 1e-3) {
      maxabs = std::max(maxabs, std::abs(rr[tok] - pv));
      maxrel = std::max(maxrel, std::abs(rr[tok] - pv) / pv); }
    std::cout << "ANNEX F16-logit-rounding T=" << t << " maxabs=" << maxabs << " maxrel(p>=1e-3)=" << maxrel << '\n';
    Expect(maxrel <= 0.01, "annex F16 rounding rel <= 1%");
  }
  if (g_failures) { std::cerr << g_failures << " failures\n"; return 1; }
  std::cout << "sampling_numerics_test: all pre-registered bands pass\n";
  return 0;
}
