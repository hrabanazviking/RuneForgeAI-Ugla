// F16-054: HIP graph-captured F16 decode step. Loads the real GGUF
// named by GUFO_GEMMA4_MODEL and proves the roadmap gate on the
// probe set:
//   (a) graph path byte-identical to eager -- greedy token sequences
//       equal AND the final logits memcmp-equal (the graph runs the
//       same kernels with the same arguments; anything less fails);
//   (b) the graph actually engaged -- one capture per decode
//       position on the first pass, zero fallbacks;
//   (c) replay: after restoring the post-prefill snapshot, the same
//       positions re-decode through graph REPLAYS (no recapture) and
//       reproduce the first pass byte-identically.
// No MTP drafter is loaded and lookup speculation defaults off, so
// every decode cycle is exactly one single-token Forward -- the
// shape the graph path captures. DecodeStep(2) is used because a
// max_tokens=1 call can complete from cached logits without any
// forward at all. The graph path is opt-in per Executor
// construction (GUFO_GRAPH_DECODE=1), so the eager and graph
// models coexist in this one process. Exits 77 without the model.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

namespace {

constexpr std::size_t kSteps = 16;

struct Run {
  std::vector<std::int32_t> tokens;
  std::vector<float> logits;
};

// Collects `count` greedy tokens from the session's current state
// (post-Sync or post-restore), then reads the frontier logits.
Run Collect(g4::Session& session, std::size_t count) {
  std::string error;
  gufo::sampling::SamplingConfig config;  // temperature 0 = greedy
  gufo::sampling::SamplerState sampler(config, {});
  Run run;
  while (run.tokens.size() < count) {
    g4::Session::DecodeResult step;
    Require(session.DecodeStep(2, sampler, &step, &error, false) &&
                !step.tokens.empty(),
            error);
    for (const auto token : step.tokens) {
      run.tokens.push_back(static_cast<std::int32_t>(token));
    }
  }
  run.tokens.resize(count);
  const std::span<const float> logits = session.Logits();
  Require(!logits.empty(), "no logits after decode");
  run.logits.assign(logits.begin(), logits.end());
  return run;
}

std::shared_ptr<g4::Model> Load(const char* path) {
  std::string error;
  g4::ModelOptions options;
  options.max_context = 4096;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  auto model = g4::Model::Load(path, options, &error);
  Require(model != nullptr, error);
  return model;
}

void PrintStats(const char* tag, const g4::Session& session) {
  const auto& st = session.Statistics();
  std::printf(
      "GRAPH_DECODE %s attempts=%llu captures=%llu replays=%llu "
      "recaptures=%llu fallbacks=%llu\n",
      tag, (unsigned long long)st.graph_attempts,
      (unsigned long long)st.graph_captures,
      (unsigned long long)st.graph_replays,
      (unsigned long long)st.graph_recaptures,
      (unsigned long long)st.graph_fallbacks);
}

}  // namespace

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  if (!path || !*path) return 77;
  const std::vector<g4::TokenId> prompt = {2,    651,  6037, 235248,
                                           108,  10747, 5646, 2134};
  std::string error;

  // (a) eager reference run.
  unsetenv("GUFO_GRAPH_DECODE");
  auto eager_model = Load(path);
  auto eager_session = eager_model->CreateSession(0, &error);
  Require(eager_session != nullptr, error);
  Require(eager_session->Sync(prompt, &error), error);
  const Run eager = Collect(*eager_session, kSteps);
  Require(eager_session->Statistics().graph_attempts == 0,
          "eager executor unexpectedly offered graph forwards");

  // (b) graph run, first pass: captures per position.
  setenv("GUFO_GRAPH_DECODE", "1", 1);
  auto graph_model = Load(path);
  auto graph_session = graph_model->CreateSession(0, &error);
  Require(graph_session != nullptr, error);
  Require(graph_session->Sync(prompt, &error), error);
  auto snapshot = graph_session->SaveSnapshot(&error);
  Require(snapshot != nullptr, error);
  const Run first = Collect(*graph_session, kSteps);
  Require(first.tokens == eager.tokens,
          "graph greedy tokens differ from eager");
  Require(first.logits.size() == eager.logits.size() &&
              std::memcmp(first.logits.data(), eager.logits.data(),
                          first.logits.size() * sizeof(float)) == 0,
          "graph logits differ from eager (memcmp)");
  PrintStats("pass1", *graph_session);
  const auto& stats1 = graph_session->Statistics();
  Require(stats1.graph_attempts >= 8, "graph path not offered");
  Require(stats1.graph_captures >= 8,
          "expected captures across the decode positions of pass 1");
  Require(stats1.graph_fallbacks == 0,
          "graph path fell back during pass 1 (see stderr reason)");
  const std::uint64_t captures1 = stats1.graph_captures;
  const std::uint64_t replays1 = stats1.graph_replays;

  // (c) restored pass: same positions, served by replays.
  Require(graph_session->RestoreSnapshot(*snapshot, &error), error);
  const Run replay = Collect(*graph_session, kSteps);
  Require(replay.tokens == first.tokens,
          "replay greedy tokens differ from first graph pass");
  Require(replay.logits.size() == first.logits.size() &&
              std::memcmp(replay.logits.data(), first.logits.data(),
                          first.logits.size() * sizeof(float)) == 0,
          "replay logits differ from first graph pass (memcmp)");
  PrintStats("pass2", *graph_session);
  const auto& stats2 = graph_session->Statistics();
  Require(stats2.graph_replays >= replays1 + 8,
          "restored pass did not replay the captured graphs");
  Require(stats2.graph_captures <= captures1 + 1,
          "restored pass recaptured instead of replaying");
  Require(stats2.graph_fallbacks == 0,
          "graph path fell back during replay pass");
  std::printf("GRAPH_DECODE GATE PASS\n");
  return 0;
}
