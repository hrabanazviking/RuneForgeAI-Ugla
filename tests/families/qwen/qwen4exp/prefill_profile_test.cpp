// Q4-050 gate: prefill optimisation, profile-first, on the real
// Heretic GGUF (env GUFO_QWEN4_GGUF):
//  * profile: engine Session::Sync prefill throughput at prompt
//    lengths 256 / 1024 / 2048 / 4096 on the fixed token stream
//    (best of 2 runs), reported as tokens/second per length,
//  * byte-identity: at every profiled length, a whole-prompt Sync
//    and a split Sync (first half, then the full prompt -- the
//    extension path feeds only the tail) must produce identical
//    next-16 greedy tokens; the fixed 5-token prompt must reproduce
//    the Q4-032 baseline's 64 tokens,
//  * comparison: the serving runner's Prefill (scheduler budget =
//    the whole prompt, wide passes available to a lone prompt) is
//    timed at 4096 tokens against the engine Sync time.
// No speed bar is gated here (Q4-052/Q4-054 judge the bars); the
// profile numbers and the identity legs are the gate.
#include <algorithm>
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
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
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
using Session = gufo::models::qwen4exp::Session;
std::int32_t GreedyStep(Session& s) {
  const auto row = s.Logits();
  Require(row.size() == 248320, "logits row is the full vocabulary");
  return static_cast<std::int32_t>(
      std::distance(row.begin(), std::max_element(row.begin(), row.end())));
}
std::vector<std::int32_t> Generate(Session& s, std::size_t count) {
  std::vector<std::int32_t> out;
  std::string err;
  for (std::size_t i = 0; i < count; ++i) {
    const auto token = GreedyStep(s);
    out.push_back(token);
    Require(s.Evaluate(token, &err), "evaluate: " + err);
  }
  return out;
}
double Seconds(std::chrono::steady_clock::time_point a,
               std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_prefill_profile_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = 8192;
    options.prompt_lookup = true;  // Q4-044 serving default.
    std::string err;
    auto model = qwen4exp::Model::Load(path, options, &err);
    Require(model != nullptr, "Model::Load: " + err);
    auto fresh_session = [&]() {
      std::string serr;
      auto s = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                    8192, gufo::mem::KvDtype::kFp16, &serr);
      Require(s != nullptr, "CreateSession: " + serr);
      return s;
    };
    // Fixed set leg: the Q4-032 prompt and its 64-token baseline.
    const std::vector<std::int32_t> fixed = {760, 6511, 314, 9338, 369};
    {
      auto s = fresh_session();
      Require(s->Sync(fixed, &err), "Sync fixed prompt: " + err);
      const auto out = Generate(*s, 64);
      for (std::size_t i = 0; i < 64; ++i)
        Require(out[i] == static_cast<std::int32_t>(kBaseline[i]),
                "fixed-set token " + std::to_string(i) +
                    " matches the Q4-032 baseline");
    }
    // The profiled token stream: the fixed sentence tiled to 4096.
    const auto unit = model->Tokenize(
        "The capital of France is Paris. The capital of Germany is "
        "Berlin. The capital of Italy is Rome. ");
    Require(!unit.empty(), "profile unit tokenizes");
    std::vector<std::int32_t> stream;
    while (stream.size() < 4096) stream.insert(stream.end(), unit.begin(), unit.end());
    stream.resize(4096);
    double engine_4096_s = 0;
    for (const std::size_t len : {256, 1024, 2048, 4096}) {
      const std::span<const std::int32_t> prompt(stream.data(), len);
      double best = 1e30;
      std::vector<std::int32_t> whole_out;
      for (int rep = 0; rep < 2; ++rep) {
        auto s = fresh_session();
        const auto t0 = std::chrono::steady_clock::now();
        Require(s->Sync(prompt, &err), "Sync whole prompt: " + err);
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, Seconds(t0, t1));
        if (rep == 0) whole_out = Generate(*s, 16);
      }
      if (len == 4096) engine_4096_s = best;
      std::cout << "prefill_len=" << len << " sync_seconds=" << best
                << " prefill_tps=" << (len / best) << "\n";
      // Split leg: first half, then the full prompt (extension path).
      auto s = fresh_session();
      Require(s->Sync(prompt.subspan(0, len / 2), &err),
              "Sync first half: " + err);
      Require(s->Sync(prompt, &err), "Sync extension: " + err);
      const auto split_out = Generate(*s, 16);
      Require(split_out == whole_out,
              "split prefill at len " + std::to_string(len) +
                  " is byte-identical to whole prefill");
    }
    // Runner comparison at 4096: scheduler budget = the whole prompt.
    {
      using namespace gufo;
      ext::TextRunnerOptions roptions;
      roptions.model_path = path;
      roptions.max_context = 8192;
      roptions.session_count = 1;
      roptions.speculative.backend = ext::TextSpeculativeBackend::kLookup;
      roptions.speculative.max_draft_tokens = 7;
      roptions.speculative.min_draft_tokens = 1;
      std::string rerr;
      auto runner = qwen4exp::CreateQwen4expTextRunner(
          qwen4_35b_a3b::Traits(),
          qwen4exp::rocm::testing::OpsForHidden(2048), roptions, &rerr);
      Require(runner != nullptr, "CreateQwen4expTextRunner: " + rerr);
      std::vector<ext::TextRunnerToken> rprompt;
      for (const auto t : stream)
        rprompt.push_back(static_cast<ext::TextRunnerToken>(t));
      cache::ResourceLedger ledger(cache::ResourceLimits{
          .total_bytes = std::size_t{1} << 32,
          .ram_bytes = std::size_t{1} << 32,
          .staging_bytes = std::size_t{1} << 30,
          .persistence_pinned_bytes = 0});
      auto resources = runner->CreateComponentCacheResources(ledger, 0);
      Require(resources && resources->adapter, "cache resources built");
      NullGuard guard;
      double best = 1e30;
      for (int rep = 0; rep < 2; ++rep) {
        auto slot = resources->adapter->CreateSlot(guard);
        auto state = runner->BindComponentState(*resources->adapter, *slot);
        Require(state != nullptr, "runner state bound");
        const auto t0 = std::chrono::steady_clock::now();
        const auto pre = runner->Prefill(*state, rprompt, 0, rprompt.size());
        const auto t1 = std::chrono::steady_clock::now();
        Require(pre.consumed_tokens == rprompt.size() && pre.decode_ready,
                "runner prefill consumes the 4096-token prompt");
        best = std::min(best, Seconds(t0, t1));
      }
      std::cout << "prefill_len=4096 runner_seconds=" << best
                << " runner_prefill_tps=" << (4096 / best)
                << " engine_sync_seconds=" << engine_4096_s << "\n";
    }
    std::cout << "qwen4exp_prefill_profile_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
