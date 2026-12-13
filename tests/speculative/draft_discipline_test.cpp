// Divya R5 gate — draft discipline for speculative decoding.
//
// > The speculative-decoding variants evaluated in this slice were selected from the Speculative pillar of Divya Chukkapalli's (@divya0795) *Distributed LLM Serving* taxonomy (distributed-llm-serving-companion), which catalogues the draft-target, tree, and dynamic-draft designs compared here.
//
// The gate is deterministic and CPU-only, in the R1-R4 pattern. It pins:
//  (1) the MTP head precision assertion (the F16-102 admitted set, the
//      exercised Q5_0 packed-head refusal, and the silent-repack refusal);
//  (2) draft-length discipline: the chain evaluator, priced with the
//      production DraftCosts tables (extensions/gemma4/draft_policy.cpp,
//      26B-A4B experts family at depth 0) over the measured F16-104
//      per-position acceptance curves, reproduces the F16-103 sweep's
//      verdicts — creative plateaus at caps 2-3, code is still rising at
//      cap 5, factual caps 4 and 5 are tied;
//  (3) the dynamic-tree verdict in break-even form: at the 16-row graph
//      staging ceiling (F16-109) an EAGLE-2-style tree of depth 4 with a
//      15-node budget cannot pay for code or factual at ANY sibling
//      acceptance, and pays for creative only if per-sibling acceptance
//      reaches ~0.30 — a quantity no Ugla fixture measures and that, in
//      EAGLE-2's design, is supplied by a trained feature-level draft
//      head that does not exist for any Ugla rung;
//  (4) near-tie characterisation of speculative-vs-AR deltas in the WS3
//      shape: the 0.0292-nat precedent margin is inside the band, a wide
//      margin is an unexplained delta.
//
// Depth curves (F16-104, DEPTH_CURVE.md, pooled over two bit-identical
// runs; positions 0-4):
//   creative 62.3 / 62.0 / 73.5 / 72.2 / 100 (n=12 at position 4)
//   code     93.6 / 87.2 / 88.9 / 85.0 / 91.7
//   factual 100 / 80.0 / 70.0 / 90.0 / 75.0 (small n, EOS-limited)
#include "src/speculative/draft_discipline.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace gufo::draft;

namespace {

int g_failures = 0;

void Require(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

bool Near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

constexpr std::array<double, 5> kCreative{0.623, 0.620, 0.735, 0.722, 1.0};
constexpr std::array<double, 5> kCode{0.936, 0.872, 0.889, 0.850, 0.917};
constexpr std::array<double, 5> kFactual{1.0, 0.80, 0.70, 0.90, 0.75};

void CheckPrecision() {
  // The admitted set, exactly as the production binder's kEmbedding.
  for (const auto p : {HeadPrecision::kF16, HeadPrecision::kBF16,
                       HeadPrecision::kQ8_0, HeadPrecision::kQ4_0,
                       HeadPrecision::kQ4_K, HeadPrecision::kQ5_K,
                       HeadPrecision::kQ6_K}) {
    Require(AdmittedMtpHeadPrecision(p),
            std::string("admitted precision refused: ") +
                std::string(HeadPrecisionName(p)));
    Require(!CheckMtpHeadPrecision(p, p).has_value(),
            "filed == resident admitted precision failed the assertion");
  }
  for (const auto p : {HeadPrecision::kF32, HeadPrecision::kQ5_0,
                       HeadPrecision::kQ5_1, HeadPrecision::kOther}) {
    Require(!AdmittedMtpHeadPrecision(p),
            std::string("unadmitted precision admitted: ") +
                std::string(HeadPrecisionName(p)));
  }
  // The F16-102 exercised artifact: a Q5_0-filed head fails loudly, naming
  // the filed precision and the admitted set.
  const auto packed = CheckMtpHeadPrecision(HeadPrecision::kQ5_0,
                                            HeadPrecision::kQ5_0);
  Require(packed.has_value(), "Q5_0-filed head passed the assertion");
  if (packed) {
    Require(packed->find("Q5_0") != std::string::npos,
            "packed-head refusal does not name Q5_0");
    Require(packed->find("Q8_0") != std::string::npos,
            "packed-head refusal does not name the admitted set");
  }
  // The silent repack F16-102 removed (Q8_0 filed, Q4_K resident) is the
  // resident != filed case and must fail loudly.
  const auto repack = CheckMtpHeadPrecision(HeadPrecision::kQ8_0,
                                            HeadPrecision::kQ4_K);
  Require(repack.has_value(), "silently repacked head passed");
  if (repack) {
    Require(repack->find("Q8_0") != std::string::npos &&
                repack->find("Q4_K") != std::string::npos,
            "repack refusal does not name both precisions");
  }
}

void CheckChain(const char* name, const std::array<double, 5>& curve) {
  const CycleCosts costs;
  std::vector<double> tps;
  for (std::uint32_t cap = 1; cap <= 5; ++cap) {
    const ChainOutcome o = EvaluateChain(curve, cap, costs);
    tps.push_back(o.tokens_per_second);
    std::printf("%s cap=%u accepted=%.3f emitted=%.3f cycle=%.2fms tps=%.2f\n",
                name, cap, o.expected_accepted, o.expected_emitted,
                o.cycle_ms, o.tokens_per_second);
  }
  if (std::string(name) == "creative") {
    // Hand-derived: cap1 72.62, cap2 78.49, cap3 78.67, cap4 77.34.
    Require(Near(tps[1], 78.49, 0.6), "creative cap2 tps off hand derivation");
    Require(tps[1] > tps[0] + 3.0, "creative cap2 does not beat cap1");
    // F16-103: plateau at N>=2 (spread <=1.3% across the plateau).
    Require(Near(tps[2], tps[1], 0.015 * tps[1]),
            "creative caps 2-3 are not the F16-103 plateau");
    const ChainOutcome best = BestChainCap(curve, 5, costs);
    Require(best.cap >= 2 && best.cap <= 3,
            "creative best cap outside the plateau");
  }
  if (std::string(name) == "code") {
    Require(Near(tps[3], 126.77, 1.2), "code cap4 tps off hand derivation");
    // F16-103: still rising at N=5; the incumbent cap 15 is better.
    for (std::size_t i = 1; i < tps.size(); ++i) {
      Require(tps[i] > tps[i - 1], "code tps not rising with cap");
    }
  }
  if (std::string(name) == "factual") {
    Require(Near(tps[3], 119.63, 1.2), "factual cap4 tps off hand derivation");
    // F16-103: optimal N=4, cap 5 / incumbent statistically tied.
    Require(Near(tps[4], tps[3], 0.02 * tps[3]),
            "factual caps 4-5 are not the F16-103 tie");
  }
}

void CheckTree(const char* name, const std::array<double, 5>& curve) {
  const CycleCosts costs;
  const double required = RequiredSiblingAcceptance(curve, 4, 15, costs);
  const TreeOutcome perfect = EvaluateTree(curve, 4, 15, 1.0, costs);
  const ChainOutcome chain = EvaluateChain(curve, 4, costs);
  std::printf("%s tree depth=4 budget=15: required_sibling=%.3f "
              "perfect_sibling_tps=%.2f chain_tps=%.2f\n",
              name, required, perfect.tokens_per_second,
              chain.tokens_per_second);
  if (std::string(name) == "creative") {
    // The one class where a tree could pay at all — only with sibling
    // acceptance in the ~0.30 band, which no fixture measures.
    Require(required > 0.20 && required < 0.40,
            "creative required sibling acceptance outside the ~0.30 band");
    Require(perfect.tokens_per_second > chain.tokens_per_second,
            "creative perfect-sibling tree does not beat the chain");
  } else {
    // Code and factual: the verify price of the full 15-node budget
    // exceeds what rescued tokens can repay — no sibling quality pays.
    Require(required == 1.0,
            std::string(name) + " tree pays below perfect siblings");
    Require(perfect.tokens_per_second < chain.tokens_per_second,
            std::string(name) + " perfect-sibling tree beats the chain");
  }
  // A tree with sibling acceptance 0 is the chain's expectation priced at
  // the wider forward: never faster than the chain at the same depth.
  const TreeOutcome zero = EvaluateTree(curve, 4, 15, 0.0, costs);
  Require(Near(zero.expected_emitted, chain.expected_emitted, 1e-9),
          "zero-sibling tree expectation differs from the chain");
  Require(zero.tokens_per_second < chain.tokens_per_second,
          "zero-sibling tree is not slower than the chain");
}

void CheckNearTie() {
  // The WS3 precedent shape: top-2 margin 0.0292 nats at the fork token.
  const std::vector<float> precedent{2.0F, 2.0F - 0.0292F, 0.5F, -1.0F};
  const DeltaCharacterisation a = CharacteriseDelta(precedent);
  Require(Near(a.margin_nats, 0.0292, 1e-4), "precedent margin misread");
  Require(a.near_tie, "0.0292-nat precedent is not a near-tie");
  // A wide margin is an unexplained delta, not a near-tie.
  const std::vector<float> wide{3.0F, 1.0F, 0.0F};
  const DeltaCharacterisation b = CharacteriseDelta(wide);
  Require(Near(b.margin_nats, 2.0, 1e-6), "wide margin misread");
  Require(!b.near_tie, "2.0-nat delta waved through as a near-tie");
  // Top token not first: the scan must still find the true top-2.
  const std::vector<float> shuffled{0.0F, 5.0F, 5.0F - 0.01F, 2.0F};
  const DeltaCharacterisation c = CharacteriseDelta(shuffled);
  Require(Near(c.margin_nats, 0.01, 1e-4) && c.near_tie,
          "top-2 scan failed on a shuffled row");
}

}  // namespace

int main() {
  CheckPrecision();
  CheckChain("creative", kCreative);
  CheckChain("code", kCode);
  CheckChain("factual", kFactual);
  CheckTree("creative", kCreative);
  CheckTree("code", kCode);
  CheckTree("factual", kFactual);
  CheckNearTie();
  if (g_failures == 0) {
    std::printf("ALL CHECKS PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "%d check(s) failed\n", g_failures);
  return 1;
}
