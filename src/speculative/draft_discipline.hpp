#ifndef GUFO_SPECULATIVE_DRAFT_DISCIPLINE_HPP_
#define GUFO_SPECULATIVE_DRAFT_DISCIPLINE_HPP_

// Divya R5 — MTP draft discipline: the standing CPU gate for speculative
// decoding discipline (draft-length/depth decisions, the MTP head precision
// assertion, near-tie delta characterisation, and the dynamic-tree
// break-even evaluation). Pure host code: no serving, model or HIP code, so
// the gate runs in the cpu-test preset (the R1-R4 pattern).
//
// > The speculative-decoding variants evaluated in this slice were selected from the Speculative pillar of Divya Chukkapalli's (@divya0795) *Distributed LLM Serving* taxonomy (distributed-llm-serving-companion), which catalogues the draft-target, tree, and dynamic-draft designs compared here.
//
// Original inventors credited where applicable: MTP is the target model's
// own multi-token-prediction drafting; dynamic draft trees are EAGLE-2's
// design (Li et al.), building on EAGLE's feature-level drafting; Medusa
// (Cai et al.) is the multi-head alternative; tree speculation in general
// follows SpecInfer (Miao et al.). The Divya credit above covers the
// research synthesis the variants were selected from; it does not replace
// inventor credit and never claims Divya wrote or endorsed Ugla code.
//
// What already existed when this slice was built (verified from disk at
// base main 6ee815ad; this slice builds only the uncovered part):
//  - Draft-length tuning: F16-103 swept caps 1..5 vs the incumbent cap 15
//    with the production calibrated policy and filed the per-class
//    optimal-N table (DRAFT_LENGTH.md); no default change was warranted.
//  - Depth discipline: F16-104 measured the per-position acceptance curve
//    to depth 4 per class and refuted the position-2 collapse
//    (DEPTH_CURVE.md).
//  - The MTP precision assertion exists in production, in the gemma4
//    extension (F16-102: weights.cpp filed-side check against the admitted
//    embedding set, engine.cpp resident-side equality, the silent
//    Q8_0 -> Q4_K repack removed; exercised by the GPU-labelled
//    gemma4.mtp_precision test). It has no CPU-preset form and no form
//    outside that extension; section 1 below is that assertion as a
//    standalone gate over the same admitted set.
//  - Draft policies: gemma4 CalibratedChain (extensions/gemma4/
//    draft_policy.hpp, CPU-tested by gemma4_draft_policy_test in the
//    extension battery) and the core verifier's rolling-acceptance
//    adaptation (src/core/speculative, HIP-gated). Neither is a standing
//    cross-class gate over the measured depth curves; section 2 is.
//  - Dynamic draft trees: no EAGLE/EAGLE-2/Medusa draft head exists for
//    any Ugla rung (the model trees hold only the models' own MTP GGUFs),
//    and no tree verification exists in the engine; the sampled sibling
//    mechanism (extensions/gemma4/sibling_verification.hpp) verifies one
//    rank-2 alternative per step, which is not a tree. Section 3 evaluates
//    the tree question in break-even form instead of inventing a head.

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::draft {

// ---------------------------------------------------------------------------
// 1. MTP head precision assertion (CPU form of the F16-102 gate)
// ---------------------------------------------------------------------------

/// A GGUF tensor precision, named as the GGUF type names it. Only the
/// values the assertion distinguishes are enumerated; anything else is
/// kOther and is never admitted for the MTP head.
enum class HeadPrecision : std::uint8_t {
  kF32,
  kF16,
  kBF16,
  kQ8_0,
  kQ4_0,
  kQ5_0,
  kQ5_1,
  kQ4_K,
  kQ5_K,
  kQ6_K,
  kOther,
};

[[nodiscard]] std::string_view HeadPrecisionName(HeadPrecision p) noexcept;

/// The admitted set for the MTP head's tied embedding / LM head: exactly
/// the kEmbedding set the production binder admits in
/// extensions/gemma4/weights.cpp (F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K)
/// — every listed format has the one-token decode GEMV the head needs.
/// Packed precisions such as Q5_0 are NOT admitted for this role even
/// though other roles admit them (F16-102's exercised failure artifact was
/// a Q5_0-filed head).
[[nodiscard]] bool AdmittedMtpHeadPrecision(HeadPrecision p) noexcept;

/// The standing assertion, in the F16-102 shape: the filed precision must
/// be admitted, and the resident precision must equal the filed one (a
/// silent repack at upload — the Q8_0 -> Q4_K repack F16-102 removed — is
/// exactly the resident != filed case). Returns std::nullopt on pass, or
/// the loud failure message on refusal.
[[nodiscard]] std::optional<std::string> CheckMtpHeadPrecision(
    HeadPrecision filed, HeadPrecision resident);

// ---------------------------------------------------------------------------
// 2. Draft-length / depth discipline over measured depth curves
// ---------------------------------------------------------------------------

/// Cycle costs in milliseconds on gfx1151 for the 26B-A4B (experts) family
/// at context depth 0, from the production cost tables in
/// extensions/gemma4/draft_policy.cpp (kExpertDraftStepMs[0] = 1.25 ms per
/// drafter step, measured in place 2026-10-20; kExpertVerifyMs[0] = the
/// verify-forward price for 1..16 rows, remeasured 2026-10-05 and lowered
/// 2026-10-19 by the measured split-attention saving). Only cost ratios
/// steer decisions, as in the production policy.
struct CycleCosts {
  float draft_step_ms{1.25F};
  std::array<float, 16> verify_ms{18.3F, 21.1F, 23.1F, 25.4F, 27.3F, 29.1F,
                                  30.8F, 31.8F, 33.2F, 34.4F, 37.1F, 40.6F,
                                  42.3F, 44.8F, 44.6F, 46.0F};
  /// Price of one forward verifying `rows` rows (1..16); rows above the
  /// table are priced at the last entry (the graph-staging ceiling is 16
  /// staged tokens, F16-109's kMaxGraphStagedTokens).
  [[nodiscard]] float VerifyMs(std::size_t rows) const noexcept;
};

/// Expected outcome of a linear draft chain capped at `cap` drafts, given
/// the conditional per-position acceptance rates p[0..] (the F16-104
/// instrument semantics: acceptance of the token drafted at position i,
/// given it was drafted). The verify forward prices all cap+1 rows (the
/// drafts plus the target's own position) whether or not the tail is
/// accepted, and the drafter runs cap steps; the cycle emits
/// 1 + accepted tokens (the target's correction/bonus token included).
struct ChainOutcome {
  std::uint32_t cap{0};
  double expected_accepted{0.0};
  double expected_emitted{1.0};
  double cycle_ms{0.0};
  double tokens_per_second{0.0};
};

[[nodiscard]] ChainOutcome EvaluateChain(
    std::span<const double> depth_acceptance, std::uint32_t cap,
    const CycleCosts& costs);

/// The cap in [1, max_cap] with the highest modelled tokens/second.
[[nodiscard]] ChainOutcome BestChainCap(
    std::span<const double> depth_acceptance, std::uint32_t max_cap,
    const CycleCosts& costs);

// ---------------------------------------------------------------------------
// 3. Dynamic draft trees (EAGLE-2 form), evaluated as a break-even question
// ---------------------------------------------------------------------------

/// An EAGLE-2-style dynamic tree of the same depth as a chain cap: the
/// tree verifies `node_budget` nodes in one forward (priced at that many
/// rows) and runs one drafter pass per depth level (priced as `depth`
/// draft steps, the batched-expansion form). Its expected emitted tokens
/// are the chain's expectation plus, at each depth i, the survival-weighted
/// sibling contribution: each of the (branching-1) sibling slots at that
/// depth adds a token only if the chain draft at that depth is rejected
/// and the sibling is accepted instead, with per-sibling acceptance
/// `sibling_acceptance` — a quantity no Ugla fixture has measured, which
/// is why the gate solves for the value a tree would NEED (below) instead
/// of asserting a gain at an assumed value.
struct TreeOutcome {
  std::uint32_t depth{0};
  std::size_t node_budget{0};
  double expected_emitted{1.0};
  double cycle_ms{0.0};
  double tokens_per_second{0.0};
};

[[nodiscard]] TreeOutcome EvaluateTree(
    std::span<const double> depth_acceptance, std::uint32_t depth,
    std::size_t node_budget, double sibling_acceptance,
    const CycleCosts& costs);

/// The per-sibling acceptance at which the tree's modelled tokens/second
/// first exceeds the chain's at the same depth (binary search on the
/// monotone gain; sibling_acceptance is in [0, 1]). Returns 1.0 when even
/// a perfect sibling cannot make the tree pay at this budget — the
/// honest "not justified at any sibling quality" answer.
[[nodiscard]] double RequiredSiblingAcceptance(
    std::span<const double> depth_acceptance, std::uint32_t depth,
    std::size_t node_budget, const CycleCosts& costs);

// ---------------------------------------------------------------------------
// 4. Near-tie delta characterisation (the WS3 discipline, as a gate)
// ---------------------------------------------------------------------------

/// Band, in nats, inside which a speculative-vs-autoregressive argmax
/// difference at one generated token is characterised as a near-tie flip
/// rather than an unexplained delta. The campaign's precedent (F16-045-C
/// WS3 leg C1) characterised a 0.0292-nat top-2 margin at the fork token;
/// the band is set at 0.05 nats so that class of flip is inside it and
/// anything wider is a defect the gate refuses to wave through.
inline constexpr double kNearTieBandNats = 0.05;

struct DeltaCharacterisation {
  double margin_nats{0.0};  ///< top1 - top2 of the AR logits at the fork.
  bool near_tie{false};     ///< margin within kNearTieBandNats.
};

/// Characterise a token where the speculative run's greedy token differs
/// from the autoregressive run's, from the AR logits at that position
/// (log-probabilities or logits; only differences are read). The delta is
/// a characterised near-tie flip iff the AR top-2 margin is within the
/// band; otherwise the gate treats the delta as unexplained.
[[nodiscard]] DeltaCharacterisation CharacteriseDelta(
    std::span<const float> ar_logits);

}  // namespace gufo::draft

#endif  // GUFO_SPECULATIVE_DRAFT_DISCIPLINE_HPP_
