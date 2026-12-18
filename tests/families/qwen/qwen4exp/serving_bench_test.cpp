// Q4-052 gate: Q8 serving bench vs the bar, on the real Heretic
// GGUF (env GUFO_QWEN4_GGUF). The bar (staging, from upstream Q8
// serving numbers): MTP 59.0 t/s, DFlash2 77.0 t/s, single stream.
// Through the serving runner (CreateQwen4expTextRunner,
// session_count = 8, prompt-lookup default per Q4-044):
//  * bench A (the bar leg): one session, fixed prompt, 256 greedy
//    tokens via DecodeStep; the first 64 tokens must equal the
//    Q4-032 baseline; single-stream decode t/s reported vs the bar.
//  * bench B: cohort of 8 sessions in lockstep via DecodeBatch,
//    256 tokens each, every session byte-identical on its first 64;
//    aggregate and per-session t/s reported.
//  * bench C: one end-to-end serving request -- 1024-token prompt
//    prefill + 128 greedy tokens -- total latency and decode t/s
//    reported.
// The measurements and the identity legs are the gate; the verdict
// vs the bar is stated in Q4-052_RECORD.md (Q4-054 is the phase
// gate that judges the full table).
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
double Seconds(std::chrono::steady_clock::time_point a,
               std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_serving_bench_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo;
    ext::TextRunnerOptions options;
    options.model_path = path;
    options.max_context = 8192;
    options.session_count = 8;
    options.speculative.backend = ext::TextSpeculativeBackend::kLookup;
    options.speculative.max_draft_tokens = 7;
    options.speculative.min_draft_tokens = 1;
    std::string err;
    auto runner = models::qwen4exp::CreateQwen4expTextRunner(
        models::qwen4_35b_a3b::Traits(),
        models::qwen4exp::rocm::testing::OpsForHidden(2048), options, &err);
    Require(runner != nullptr, "CreateQwen4expTextRunner: " + err);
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
    struct Member {
      std::unique_ptr<cache::Slot> slot;
      std::unique_ptr<ext::TextRunnerState> state;
      std::unique_ptr<sampling::SamplerState> sampler;
      std::vector<ext::TextRunnerToken> out;
    };
    auto make_member = [&](const std::vector<ext::TextRunnerToken>& p) {
      Member m;
      m.slot = resources->adapter->CreateSlot(guard);
      m.state = runner->BindComponentState(*resources->adapter, *m.slot);
      Require(m.state != nullptr, "state bound");
      const auto pre = runner->Prefill(*m.state, p, 0, p.size());
      Require(pre.consumed_tokens == p.size() && pre.decode_ready,
              "prefill consumes the prompt and is decode-ready");
      sampling::SamplingConfig greedy;
      m.sampler = std::make_unique<sampling::SamplerState>(greedy, p);
      return m;
    };
    auto check_baseline = [&](const Member& m, const std::string& tag) {
      Require(m.out.size() >= 64, tag + " generated at least 64 tokens");
      for (std::size_t j = 0; j < 64; ++j)
        Require(m.out[j] == kBaseline[j],
                tag + " token " + std::to_string(j) +
                    " byte-identical to the Q4-032 baseline");
    };
    // Bench A: single stream, 256 tokens, vs the bar.
    {
      auto m = make_member(prompt);
      const auto t0 = std::chrono::steady_clock::now();
      while (m.out.size() < 256) {
        auto step = runner->DecodeStep(*m.state, 1, *m.sampler);
        Require(!step.failure, "bench A decode step has no failure");
        Require(!step.selections.empty(), "bench A step selects a token");
        for (const auto& sel : step.selections)
          if (m.out.size() < 256) m.out.push_back(sel.token);
      }
      const auto t1 = std::chrono::steady_clock::now();
      const double sec = Seconds(t0, t1);
      check_baseline(m, "bench A");
      std::cout << "bench_a_single_stream tokens=256 seconds=" << sec
                << " decode_tps=" << (256.0 / sec)
                << " bar_mtp_tps=59.0 bar_dflash2_tps=77.0\n";
    }
    // Bench B: cohort of 8 in lockstep, 256 tokens each.
    {
      std::vector<Member> members;
      for (int i = 0; i < 8; ++i) members.push_back(make_member(prompt));
      const auto t0 = std::chrono::steady_clock::now();
      std::size_t remaining = 8 * 256;
      while (remaining > 0) {
        std::vector<ext::TextRunnerDecode> decodes;
        for (auto& m : members)
          if (m.out.size() < 256)
            decodes.push_back({*m.state, std::size_t{1}, *m.sampler});
        auto steps = runner->DecodeBatch(decodes);
        Require(steps.size() == decodes.size(),
                "DecodeBatch returns one step per active session");
        std::size_t di = 0;
        for (auto& m : members) {
          if (m.out.size() >= 256) continue;
          const auto& step = steps[di++];
          Require(!step.failure, "bench B step has no failure");
          Require(!step.selections.empty(), "bench B step selects");
          for (const auto& sel : step.selections)
            if (m.out.size() < 256) {
              m.out.push_back(sel.token);
              --remaining;
            }
        }
      }
      const auto t1 = std::chrono::steady_clock::now();
      const double sec = Seconds(t0, t1);
      for (const auto& m : members) check_baseline(m, "bench B");
      std::cout << "bench_b_cohort8 tokens=2048 seconds=" << sec
                << " aggregate_tps=" << (2048.0 / sec)
                << " per_session_tps=" << (2048.0 / sec / 8) << "\n";
    }
    // Bench C: end-to-end request, 1024-token prompt + 128 tokens.
    {
      const auto unit = runner->Tokenize(
          "The capital of France is Paris. The capital of Germany is "
          "Berlin. The capital of Italy is Rome. ");
      Require(!unit.empty(), "bench C unit tokenizes");
      std::vector<ext::TextRunnerToken> big;
      while (big.size() < 1024) big.insert(big.end(), unit.begin(), unit.end());
      big.resize(1024);
      Member m;
      m.slot = resources->adapter->CreateSlot(guard);
      m.state = runner->BindComponentState(*resources->adapter, *m.slot);
      Require(m.state != nullptr, "bench C state bound");
      sampling::SamplingConfig greedy;
      m.sampler = std::make_unique<sampling::SamplerState>(greedy, big);
      const auto t0 = std::chrono::steady_clock::now();
      const auto pre = runner->Prefill(*m.state, big, 0, big.size());
      Require(pre.consumed_tokens == big.size() && pre.decode_ready,
              "bench C prefill consumes 1024 tokens");
      const auto t1 = std::chrono::steady_clock::now();
      while (m.out.size() < 128) {
        auto step = runner->DecodeStep(*m.state, 1, *m.sampler);
        Require(!step.failure, "bench C decode step has no failure");
        Require(!step.selections.empty(), "bench C step selects");
        for (const auto& sel : step.selections)
          if (m.out.size() < 128) m.out.push_back(sel.token);
      }
      const auto t2 = std::chrono::steady_clock::now();
      std::cout << "bench_c_request prompt=1024 prefill_seconds="
                << Seconds(t0, t1) << " decode_seconds=" << Seconds(t1, t2)
                << " total_seconds=" << Seconds(t0, t2)
                << " decode_tps=" << (128.0 / Seconds(t1, t2)) << "\n";
    }
    std::cout << "qwen4exp_serving_bench_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
