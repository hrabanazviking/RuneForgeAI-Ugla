// F16-110: speculative state rollback audit (Aesir law: on hybrid state,
// rollback must cover ALL mutable state types).
//
// This header is the audit as code. kRollbackAudit is the per-family x
// per-state-type coverage table, verified against the tree at the F16-110
// base (yrsa/f16-109-spec-graph @ 0e9a829e); the F16-110 record carries the
// file:line evidence for every cell. SpeculationRefusal() is the audit's
// gate: a family whose row marks an applicable state type kMissing is
// refused speculation, and the refusal names the family and the state
// type. Families that never engage speculation refuse at their own load
// surface instead (llama: runner refusal; loom: refusal when the package
// carries no drafter) and carry kRefused rows.
//
// AuditLookupIndex() is the audit's runtime check for the one speculative
// state type that is host-side and rebuildable in this family: the
// prompt-lookup sparse index. The index is sound only if it was built
// from committed tokens exactly; a rollback that let an uncommitted
// (rejected) token into the index is caught by rebuilding the index from
// the committed tokens and comparing what it proposes.
#ifndef GUFO_MODELS_GEMMA4_ROLLBACK_AUDIT_HPP_
#define GUFO_MODELS_GEMMA4_ROLLBACK_AUDIT_HPP_

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string>

#include "prompt_lookup.hpp"

namespace gufo::models::gemma4::rollback_audit {

/// Mutable state types a speculative verify step can touch.
enum class StateType : std::size_t {
  kKvCache = 0,       ///< per-layer K/V rows of the verified drafts
  kRecurrentState,    ///< GDN/SSM recurrent state + convolution history
  kSparseIndex,       ///< lookup/ngram/indexer state proposing or scoring
  kPleHistory,        ///< PLE convolution history (hybrid PLE families)
  kFrontierHidden,    ///< committed hidden/logits frontier for drafting
  kSamplerRng,        ///< sampler RNG draws consumed by verification
  kDraftModelState,   ///< the drafter's own KV/context state
  kCount
};

inline constexpr std::array<const char*, static_cast<std::size_t>(
                                             StateType::kCount)>
    kStateTypeNames = {"KV cache", "recurrent state", "sparse index",
                       "PLE history", "frontier hidden/logits",
                       "sampler RNG", "draft-model state"};

enum class Coverage {
  kCovered,       ///< rollback provably covers this state type
  kNotApplicable, ///< the family has no such mutable state under speculation
  kRefused,       ///< the family refuses speculation (loudly) instead
  kDelegated,     ///< handled by code outside this tree (a closed package
                  ///< embed): not auditable here; filed as a named gap,
                  ///< never silently counted as covered
  kMissing        ///< engages speculation, state type NOT covered: refuse
};

struct FamilyCoverage {
  const char* family;
  const char* mechanism;  ///< how rollback is achieved, in one line
  std::array<Coverage, static_cast<std::size_t>(StateType::kCount)> states;
};

namespace detail {
inline constexpr std::array<Coverage, static_cast<std::size_t>(
                                          StateType::kCount)>
Row(Coverage kv, Coverage recurrent, Coverage sparse, Coverage ple,
    Coverage frontier, Coverage rng, Coverage draft) {
  return {kv, recurrent, sparse, ple, frontier, rng, draft};
}
}  // namespace detail

/// The audit table. Order of states: KV, recurrent, sparse index, PLE
/// history, frontier hidden/logits, sampler RNG, draft-model state.
/// Evidence for every cell: F16-110_RECORD.md (campaign folder).
inline constexpr std::array<FamilyCoverage, 7> kRollbackAudit = {{
    {.family = "gemma4",
     .mechanism = "position-frontier truncation: only the accepted prefix "
                  "commits (tokens_/CommitHidden/CommitLogits); rejected "
                  "rows are never read past the frontier and are "
                  "overwritten by the next forward; accepted siblings are "
                  "committed by MoveKey",
     .states = detail::Row(Coverage::kCovered, Coverage::kNotApplicable,
                           Coverage::kCovered, Coverage::kNotApplicable,
                           Coverage::kCovered, Coverage::kCovered,
                           Coverage::kNotApplicable)},
    {.family = "qwen38_flash_next",
     .mechanism = "explicit Executor::Rollback(keep): per-prefix snapshot "
                  "rows restore GDN state, convolution state and PLE "
                  "history; the ngram history is restored from its "
                  "per-row snapshots; position and pooled-block counts "
                  "rewind; the draft block is rewound by MtpRewind",
     .states = detail::Row(Coverage::kCovered, Coverage::kCovered,
                           Coverage::kCovered, Coverage::kCovered,
                           Coverage::kCovered, Coverage::kCovered,
                           Coverage::kCovered)},
    {.family = "qwen",
     .mechanism = "draft backends rewind to the proposal checkpoint and "
                  "replay only accepted rows (MTP); DFlash pending target "
                  "features are appended for committed rows only; the "
                  "lookup index observes kept copies only",
     .states = detail::Row(Coverage::kCovered, Coverage::kNotApplicable,
                           Coverage::kCovered, Coverage::kNotApplicable,
                           Coverage::kCovered, Coverage::kCovered,
                           Coverage::kCovered)},
    {.family = "deepseek_v4_flash",
     .mechanism = "DSpark frontier save/restore: compressed-attention and "
                  "indexer state (KV + scores + counts) snapshot before "
                  "verification and restored on a short commit, with the "
                  "context truncated to the kept prefix",
     .states = detail::Row(Coverage::kCovered, Coverage::kNotApplicable,
                           Coverage::kCovered, Coverage::kNotApplicable,
                           Coverage::kCovered, Coverage::kCovered,
                           Coverage::kCovered)},
    {.family = "inkling2",
     .mechanism = "CommitVerify(keep): the convolution state is restored "
                  "to the kept prefix (CommitVerifyConv), the position "
                  "advances by keep only, and the DSpark drafter is fed "
                  "the kept rows only (InjectRows)",
     .states = detail::Row(Coverage::kCovered, Coverage::kCovered,
                           Coverage::kCovered, Coverage::kNotApplicable,
                           Coverage::kCovered, Coverage::kCovered,
                           Coverage::kCovered)},
    {.family = "llama",
     .mechanism = "no speculative backend can engage (the artifacts carry "
                  "no MTP/nextn or draft tensors); the runner refuses "
                  "any speculative backend at load, by name",
     .states = detail::Row(Coverage::kRefused, Coverage::kRefused,
                           Coverage::kRefused, Coverage::kRefused,
                           Coverage::kRefused, Coverage::kRefused,
                           Coverage::kRefused)},
    {.family = "loom",
     .mechanism = "speculation is delegated to the package embed's own "
                  "drafter; its rollback is package-internal and cannot "
                  "be audited from this tree (named gap, F16-110 record); "
                  "a package without a drafter is refused at load",
     .states = detail::Row(Coverage::kDelegated, Coverage::kDelegated,
                           Coverage::kDelegated, Coverage::kDelegated,
                           Coverage::kDelegated, Coverage::kDelegated,
                           Coverage::kDelegated)},
}};

/// The audit gate: the loud refusal for a family whose coverage row marks
/// any state type kMissing, naming the family and the first missing state
/// type. std::nullopt when speculation may proceed under the audit.
[[nodiscard]] inline std::optional<std::string> SpeculationRefusal(
    const FamilyCoverage& row) {
  for (std::size_t i = 0; i < row.states.size(); ++i) {
    if (row.states[i] == Coverage::kMissing) {
      return std::string("speculative decoding refused for ") + row.family +
             ": rollback does not cover " + kStateTypeNames[i] +
             " (F16-110 rollback audit)";
    }
  }
  return std::nullopt;
}

/// Audit check for this family's sparse index (prompt lookup): the live
/// index must propose exactly what an index rebuilt from the committed
/// tokens alone proposes. A rollback that indexed an uncommitted token
/// (or lost a committed one) diverges and is reported. `probe_tail` is a
/// hypothetical uncommitted continuation used to interrogate both indexes
/// the same way. Returns std::nullopt when the index is sound.
template<typename TokenId>
[[nodiscard]] std::optional<std::string> AuditLookupIndex(
    const lookup::PromptLookup<TokenId>& live,
    std::span<const TokenId> committed, std::span<const TokenId> probe_tail) {
  if (live.IndexedTokens() != committed.size()) {
    return "prompt-lookup index holds " +
           std::to_string(live.IndexedTokens()) + " tokens for " +
           std::to_string(committed.size()) +
           " committed tokens: an uncommitted token was indexed or a "
           "committed token was lost (F16-110 rollback audit)";
  }
  lookup::PromptLookup<TokenId> rebuilt;
  rebuilt.Restore(live.Save());
  rebuilt.Extend(committed);
  std::size_t live_agreed = 0;
  std::size_t rebuilt_agreed = 0;
  const auto live_match = live.Find(committed, probe_tail,
                                    lookup::PromptLookup<TokenId>::kMinMatch,
                                    false, &live_agreed);
  const auto rebuilt_match =
      rebuilt.Find(committed, probe_tail,
                   lookup::PromptLookup<TokenId>::kMinMatch, false,
                   &rebuilt_agreed);
  if (live_match.start != rebuilt_match.start ||
      live_match.length != rebuilt_match.length ||
      live_agreed != rebuilt_agreed) {
    return "prompt-lookup index proposals diverge from an index rebuilt "
           "from the committed tokens: speculative rollback leaked "
           "uncommitted state into the sparse index (F16-110 rollback "
           "audit)";
  }
  return std::nullopt;
}

}  // namespace gufo::models::gemma4::rollback_audit

#endif  // GUFO_MODELS_GEMMA4_ROLLBACK_AUDIT_HPP_
