// Q4-053 gate: Q4_K_M artifact derivation fidelity, on the derived
// Heretic Q4_K_M GGUF (env GUFO_QWEN4_Q4KM_GGUF). The artifact is
// derived EXTERNALLY (llama.cpp llama-quantize, --allow-requantize
// from the Q8_0 master; the fork has no quantizer/GGUF writer).
// Legs:
//  (a) LOAD/ADMISSION: CreateQwen4expTextRunner on the derived file
//      -- answers whether qwen4exp routes admit the Q4_K/Q6_K mixture
//      on the 35B file. A load failure is a legitimate verdict-slice
//      finding: it is reported verbatim and the test fails naming it.
//  (b) GENERATION: Q4-032 fixed prompt, 64 greedy tokens.
//  (c) FIDELITY: agreement vs the Q8_0 parent Q4-032 baseline tokens
//      -- exact agreement count /64, first-divergence index, shared-
//      prefix length are MEASURED and reported; byte-identity is NOT
//      gated (a requantized model legitimately diverges).
//  (d) COHERENCE (optional leg, always run when load succeeds):
//      128 greedy tokens on a second prompt, loop check reported.
// Skip cleanly (0 checks, exit 0) when the env var is unset.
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
// Q4-032 baseline: Q8_0 parent, prompt "The capital of France is",
// 64 greedy tokens (hardcoded in the predecessor gates).
constexpr std::uint32_t kBaseline[] = {
    11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898,
    369, 21047, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314,
    32208, 369, 77916, 13, 561, 6511, 314, 279, 24844, 369, 36492, 13, 561,
    6511, 314, 31868, 369, 35938, 13, 561, 6511, 314, 28169, 369, 13762, 13,
    561, 6511, 314, 33741, 369, 44745, 13, 561, 6511, 314, 23655, 369};
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_Q4KM_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_Q4KM_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_q4_artifact_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo;
    ext::TextRunnerOptions options;
    options.model_path = path;
    options.max_context = 8192;
    options.session_count = 1;
    options.speculative.backend = ext::TextSpeculativeBackend::kLookup;
    options.speculative.max_draft_tokens = 7;
    options.speculative.min_draft_tokens = 1;
    std::string err;
    auto runner = models::qwen4exp::CreateQwen4expTextRunner(
        models::qwen4_35b_a3b::Traits(),
        models::qwen4exp::rocm::testing::OpsForHidden(2048), options, &err);
    Require(runner != nullptr,
            "LOAD_ADMISSION CreateQwen4expTextRunner on derived Q4_K_M: " + err);
    std::cout << "load_admission=PASS path=" << path << "\n";
    cache::ResourceLedger ledger(cache::ResourceLimits{
        .total_bytes = std::size_t{1} << 32,
        .ram_bytes = std::size_t{1} << 32,
        .staging_bytes = std::size_t{1} << 30,
        .persistence_pinned_bytes = 0});
    auto resources = runner->CreateComponentCacheResources(ledger, 0);
    Require(resources && resources->adapter, "cache resources built");
    NullGuard guard;
    auto generate = [&](const std::vector<ext::TextRunnerToken>& p,
                        std::size_t n) {
      auto slot = resources->adapter->CreateSlot(guard);
      auto state = runner->BindComponentState(*resources->adapter, *slot);
      Require(state != nullptr, "state bound");
      const auto pre = runner->Prefill(*state, p, 0, p.size());
      Require(pre.consumed_tokens == p.size() && pre.decode_ready,
              "prefill consumes the prompt and is decode-ready");
      sampling::SamplingConfig greedy;
      sampling::SamplerState sampler(greedy, p);
      std::vector<ext::TextRunnerToken> out;
      while (out.size() < n) {
        auto step = runner->DecodeStep(*state, 1, sampler);
        Require(!step.failure, "decode step has no failure");
        Require(!step.selections.empty(), "decode step selects a token");
        for (const auto& sel : step.selections)
          if (out.size() < n) out.push_back(sel.token);
      }
      return out;
    };
    // Legs (b)+(c): fixed prompt, 64 greedy tokens, fidelity measured.
    const auto prompt = runner->Tokenize("The capital of France is");
    Require(prompt.size() == 5, "prompt tokenizes to 5 tokens");
    const auto out = generate(prompt, 64);
    Require(out.size() == 64, "generated 64 tokens");
    std::size_t agree = 0;
    long first_div = -1;
    for (std::size_t j = 0; j < 64; ++j) {
      if (out[j] == kBaseline[j]) ++agree;
      else if (first_div < 0) first_div = static_cast<long>(j);
    }
    const std::size_t prefix = first_div < 0 ? 64 : static_cast<std::size_t>(first_div);
    std::cout << "fidelity agreement=" << agree << "/64 first_divergence="
              << first_div << " shared_prefix=" << prefix << "\n";
    std::cout << "q4_tokens=";
    for (std::size_t j = 0; j < 64; ++j) std::cout << (j ? "," : "") << out[j];
    std::cout << "\n";
    // Leg (d): coherence, 128 tokens, second prompt, loop check.
    const auto p2 = runner->Tokenize("Water is made of");
    Require(!p2.empty(), "coherence prompt tokenizes");
    const auto out2 = generate(p2, 128);
    Require(out2.size() == 128, "coherence leg generated 128 tokens");
    std::size_t max_run = 1, run = 1;
    for (std::size_t j = 1; j < out2.size(); ++j) {
      run = (out2[j] == out2[j-1]) ? run + 1 : 1;
      if (run > max_run) max_run = run;
    }
    std::cout << "coherence tokens=128 max_same_token_run=" << max_run << "\n";
    std::cout << "coherence_tokens=";
    for (std::size_t j = 0; j < out2.size(); ++j) std::cout << (j ? "," : "") << out2[j];
    std::cout << "\n";
    std::cout << "qwen4exp_q4_artifact_test: " << g_checks << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cout << "q4_artifact FAILURE: " << e.what() << "\n";
    return 1;
  }
}
