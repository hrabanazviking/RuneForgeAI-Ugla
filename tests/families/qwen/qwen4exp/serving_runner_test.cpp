// Q4-047 gate: the serving runner (TextModelRunner) ported for qwen4exp,
// exercised end-to-end on the real Heretic GGUF (env GUFO_QWEN4_GGUF):
//  * single session, created through CreateQwen4expTextRunner with the
//    Q4-044 decision as the serving speculation default (prompt-lookup;
//    no neural drafter),
//  * the chat path renders through the Q4-005-audited Qwen4 chat template
//    (RenderPrompt / RenderAndTokenize / CountPromptTokens agree),
//  * greedy served output for the Q4-032 fixed prompt is byte-identical
//    to the Q4-032 engine baseline (the 64 token IDs in
//    q4-032/run/generated.csv and their decoded text).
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
// Q4-032 engine baseline: prompt token IDs and the 64 generated IDs
// (~/src/gufo-f16-bench/qwen4/q4-032/run/generated.csv, Q4-032_RECORD.md).
constexpr std::uint32_t kPrompt[] = {760, 6511, 314, 9338, 369};
constexpr std::uint32_t kBaseline[] = {
    11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898,
    369, 21047, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314,
    32208, 369, 77916, 13, 561, 6511, 314, 279, 24844, 369, 36492, 13, 561,
    6511, 314, 31868, 369, 35938, 13, 561, 6511, 314, 28169, 369, 13762, 13,
    561, 6511, 314, 33741, 369, 44745, 13, 561, 6511, 314, 23655, 369};
constexpr const char* kBaselineText =
    " Paris. The capital of Germany is Berlin. The capital of Italy is "
    "Rome. The capital of Spain is Madrid. The capital of Portugal is "
    "Lisbon. The capital of the Netherlands is Amsterdam. The capital of "
    "Belgium is Brussels. The capital of Switzerland is Bern. The capital "
    "of Austria is Vienna. The capital of Greece is";
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_serving_runner_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo;
    ext::TextRunnerOptions options;
    options.model_path = path;
    options.max_context = 4096;
    options.session_count = 1;
    // Q4-044 decision, binding on Phase 6: prompt-lookup is the serving
    // speculation default; no neural drafter is default.
    options.speculative.backend = ext::TextSpeculativeBackend::kLookup;
    options.speculative.max_draft_tokens = 7;
    options.speculative.min_draft_tokens = 1;
    std::string err;
    auto runner = models::qwen4exp::CreateQwen4expTextRunner(
        models::qwen4_35b_a3b::Traits(),
        models::qwen4exp::rocm::testing::OpsForHidden(2048), options, &err);
    Require(runner != nullptr, "CreateQwen4expTextRunner: " + err);
    const auto descriptor = runner->Descriptor();
    Require(descriptor.max_context == 4096, "descriptor max_context 4096");
    Require(runner->VocabularySize() == 248320, "vocab 248320");
    std::cout << "model_id=" << descriptor.model_id << "\n";

    // Chat path (Q4-005 template verdict): render + tokenize agree.
    ext::ChatRequest chat;
    tokenization::ChatMessage user;
    user.role = tokenization::ChatRole::kUser;
    user.content = "What is the capital of France?";
    chat.messages.push_back(user);
    const auto rendered = runner->RenderPrompt(chat);
    Require(rendered.has_value(), "RenderPrompt returns text");
    Require(rendered->find("<|im_start|>") != std::string::npos,
            "rendered prompt carries the Qwen4 im_start framing");
    Require(rendered->find("What is the capital of France?") !=
                std::string::npos,
            "rendered prompt carries the user content");
    const auto chat_tokens = runner->RenderAndTokenize(chat);
    Require(chat_tokens.has_value() && !chat_tokens->empty(),
            "RenderAndTokenize returns tokens");
    const auto counted = runner->CountPromptTokens(chat);
    Require(counted.has_value() && *counted == chat_tokens->size(),
            "CountPromptTokens agrees with RenderAndTokenize");
    std::cout << "chat_prompt_tokens=" << chat_tokens->size() << "\n";

    // Single serving session through the component cache (llama pattern).
    cache::ResourceLedger ledger(cache::ResourceLimits{
        .total_bytes = std::size_t{1} << 32,
        .ram_bytes = std::size_t{1} << 32,
        .staging_bytes = std::size_t{1} << 30,
        .persistence_pinned_bytes = 0});
    auto resources = runner->CreateComponentCacheResources(ledger, 0);
    Require(resources && resources->adapter, "cache resources built");
    NullGuard guard;
    auto slot = resources->adapter->CreateSlot(guard);
    auto state = runner->BindComponentState(*resources->adapter, *slot);
    Require(state != nullptr, "state bound");

    // The Q4-032 fixed prompt, tokenized by the runner itself.
    const auto prompt = runner->Tokenize("The capital of France is");
    Require(prompt.size() == 5, "prompt tokenizes to 5 tokens");
    for (std::size_t i = 0; i < 5; ++i)
      Require(prompt[i] == kPrompt[i], "prompt token matches Q4-032");
    const auto pre = runner->Prefill(*state, prompt, 0, prompt.size());
    Require(pre.consumed_tokens == prompt.size() && pre.decode_ready,
            "prefill consumes the prompt and is decode-ready");
    Require(runner->HasDecodeFrontier(*state), "frontier after prefill");

    // Greedy serving: collect exactly the baseline's 64 tokens.
    sampling::SamplingConfig greedy;
    sampling::SamplerState sampler(greedy, prompt);
    std::vector<ext::TextRunnerToken> out;
    while (out.size() < 64) {
      auto step = runner->DecodeStep(*state, 1, sampler);
      Require(!step.selections.empty(), "decode step selects a token");
      for (const auto& sel : step.selections) {
        if (out.size() < 64) out.push_back(sel.token);
      }
    }
    Require(out.size() == 64, "64 tokens generated");
    for (std::size_t i = 0; i < 64; ++i)
      Require(out[i] == kBaseline[i],
              "generated token " + std::to_string(i) +
                  " byte-identical to the Q4-032 baseline");
    const std::string text = runner->Decode(out);
    Require(text == kBaselineText,
            "decoded text byte-identical to the Q4-032 baseline: '" + text +
                "'");
    Require(runner->CheckpointPosition(*state) == 5 + 64,
            "checkpoint position is prompt + generated");
    std::cout << "served_text=" << text << "\n";
    std::cout << "qwen4exp_serving_runner_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
