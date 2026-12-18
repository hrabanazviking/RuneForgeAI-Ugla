// Q4-049 gate: multi-session batching on the real Heretic GGUF
// (env GUFO_QWEN4_GGUF). On the fixed set (the Q4-032 prompt):
//  * one serving runner (CreateQwen4expTextRunner, session_count = 8,
//    prompt-lookup serving default per Q4-044) hosts cohorts of
//    1 / 2 / 4 / 8 independent sessions,
//  * each session prefills the fixed prompt and greedily generates
//    64 tokens -- cohorts >= 2 driven through TextModelRunner::
//    DecodeBatch in lockstep, cohort 1 through DecodeStep,
//  * every session's 64 tokens must be byte-identical to the Q4-032
//    baseline (batching must not change per-session greedy output),
//  * decode wall time per cohort is measured and reported as
//    aggregate and per-session tokens/second (the Phase 6 batching
//    measurement; no speed bar is gated here -- Q4-052/Q4-054 judge).
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/cache/adapter.hpp"
#include "src/cache/ledger.hpp"
#include "src/families/qwen/qwen4exp_engine/runner.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {
int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error("FAIL: " + m);
}
class NullGuard final : public gufo::cache::MutationGuard {
 public:
  void BeforeOverwrite(gufo::cache::ComponentId, gufo::cache::Rows,
                       gufo::cache::Rows) override {}
  void BeforeRelease(gufo::cache::ComponentId, gufo::cache::Rows,
                     gufo::cache::Rows) noexcept override {}
};
constexpr std::uint32_t kBaseline[] = {
    11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898,
    369, 21047, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314,
    32208, 369, 77916, 13, 561, 6511, 314, 279, 24844, 369, 36492, 13, 561,
    6511, 314, 31868, 369, 35938, 13, 561, 6511, 314, 28169, 369, 13762, 13,
    561, 6511, 314, 33741, 369, 44745, 13, 561, 6511, 314, 23655, 369};
constexpr std::size_t kGenerate = 64;
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_multi_session_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo;
    ext::TextRunnerOptions options;
    options.model_path = path;
    options.max_context = 4096;
    options.session_count = 8;  // DecodeConcurrencyForSessions(8) == 8.
    options.speculative.backend = ext::TextSpeculativeBackend::kLookup;
    options.speculative.max_draft_tokens = 7;
    options.speculative.min_draft_tokens = 1;
    std::string err;
    auto runner = models::qwen4exp::CreateQwen4expTextRunner(
        models::qwen4_35b_a3b::Traits(),
        models::qwen4exp::rocm::testing::OpsForHidden(2048), options, &err);
    Require(runner != nullptr, "CreateQwen4expTextRunner: " + err);
    Require(models::qwen4exp::DecodeConcurrencyForSessions(0) == 1 &&
                models::qwen4exp::DecodeConcurrencyForSessions(1) == 1 &&
                models::qwen4exp::DecodeConcurrencyForSessions(2) == 2 &&
                models::qwen4exp::DecodeConcurrencyForSessions(4) == 4 &&
                models::qwen4exp::DecodeConcurrencyForSessions(8) == 8 &&
                models::qwen4exp::DecodeConcurrencyForSessions(64) == 8,
            "DecodeConcurrencyForSessions clamps session_count to [1, 8]");
    const auto prompt = runner->Tokenize("The capital of France is");
    Require(prompt.size() == 5, "prompt tokenizes to 5 tokens");

    cache::ResourceLedger ledger(cache::ResourceLimits{
        .total_bytes = std::size_t{1} << 32,
        .ram_bytes = std::size_t{1} << 32,
        .staging_bytes = std::size_t{1} << 30,
        .persistence_pinned_bytes = 0});
    auto resources = runner->CreateComponentCacheResources(ledger, 0);
    Require(resources && resources->adapter, "cache resources built");
    NullGuard guard;

    for (const std::size_t cohort : {1, 2, 4, 8}) {
      struct Member {
        std::unique_ptr<cache::Slot> slot;
        std::unique_ptr<ext::TextRunnerState> state;
        std::unique_ptr<sampling::SamplerState> sampler;
        std::vector<ext::TextRunnerToken> out;
      };
      std::vector<Member> members;
      members.reserve(cohort);
      for (std::size_t i = 0; i < cohort; ++i) {
        Member m;
        m.slot = resources->adapter->CreateSlot(guard);
        m.state = runner->BindComponentState(*resources->adapter, *m.slot);
        Require(m.state != nullptr, "state bound for cohort member");
        const auto pre =
            runner->Prefill(*m.state, prompt, 0, prompt.size());
        Require(pre.consumed_tokens == prompt.size() && pre.decode_ready,
                "prefill consumes the prompt and is decode-ready");
        sampling::SamplingConfig greedy;
        m.sampler =
            std::make_unique<sampling::SamplerState>(greedy, prompt);
        members.push_back(std::move(m));
      }
      bool saw_batched_plan = false;
      const auto t0 = std::chrono::steady_clock::now();
      if (cohort == 1) {
        auto& m = members[0];
        while (m.out.size() < kGenerate) {
          auto step = runner->DecodeStep(*m.state, 1, *m.sampler);
          Require(!step.failure, "single decode step has no failure");
          Require(!step.selections.empty(), "decode step selects a token");
          for (const auto& sel : step.selections)
            if (m.out.size() < kGenerate) m.out.push_back(sel.token);
        }
      } else {
        std::size_t remaining = cohort * kGenerate;
        while (remaining > 0) {
          std::vector<ext::TextRunnerDecode> decodes;
          decodes.reserve(cohort);
          for (auto& m : members)
            if (m.out.size() < kGenerate)
              decodes.push_back(
                  {*m.state, std::size_t{1}, *m.sampler});
          auto steps = runner->DecodeBatch(decodes);
          Require(steps.size() == decodes.size(),
                  "DecodeBatch returns one step per active session");
          std::size_t di = 0;
          for (auto& m : members) {
            if (m.out.size() >= kGenerate) continue;
            const auto& step = steps[di++];
            Require(!step.failure, "batched step has no failure");
            Require(!step.selections.empty(),
                    "batched step selects a token");
            if (step.execution_plan.kind ==
                ext::TextExecutionPlanKind::kBatched)
              saw_batched_plan = true;
            for (const auto& sel : step.selections)
              if (m.out.size() < kGenerate) {
                m.out.push_back(sel.token);
                --remaining;
              }
          }
        }
        Require(saw_batched_plan,
                "cohort decode reports a batched execution plan");
      }
      const auto t1 = std::chrono::steady_clock::now();
      const double seconds =
          std::chrono::duration<double>(t1 - t0).count();
      for (std::size_t i = 0; i < cohort; ++i) {
        const auto& out = members[i].out;
        Require(out.size() == kGenerate, "session generated 64 tokens");
        for (std::size_t j = 0; j < kGenerate; ++j)
          Require(out[j] == kBaseline[j],
                  "cohort " + std::to_string(cohort) + " session " +
                      std::to_string(i) + " token " + std::to_string(j) +
                      " byte-identical to the Q4-032 baseline");
        Require(runner->CheckpointPosition(*members[i].state) ==
                    5 + kGenerate,
                "checkpoint position is prompt + generated");
      }
      const double total = static_cast<double>(cohort * kGenerate);
      std::cout << "cohort=" << cohort << " decode_seconds=" << seconds
                << " aggregate_tps=" << (total / seconds)
                << " per_session_tps=" << (total / seconds / cohort)
                << "\n";
    }
    std::cout << "qwen4exp_multi_session_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
