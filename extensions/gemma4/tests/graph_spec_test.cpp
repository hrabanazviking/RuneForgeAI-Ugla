// F16-109: speculative verify step under HIP graph capture. Loads the
// target named by GUFO_GEMMA4_MODEL with the drafter named by
// GUFO_GEMMA4_MTP_MODEL and proves the roadmap gate:
//   (a) graph+spec byte-identical to eager spec -- greedy token
//       sequences equal AND the final logits memcmp-equal;
//   (b) the verify step is captured in fixed-shape buckets per draft
//       length -- verify_attempts > 0, verify_captures > 0, zero
//       verify fallbacks on the happy path; the capture hit rate
//       (verify_replays / (verify_captures + verify_replays)) is
//       printed per pass and filed;
//   (c) replay: after restoring the post-prefill snapshot, the same
//       verify positions re-run through graph REPLAYS and reproduce
//       the first pass byte-identically;
//   (d) loud fallback: with a layer tap installed, verify-shaped
//       forwards are refused by the graph path, counted in
//       verify_fallbacks, printed to stderr by NoteFallback, and
//       still produce byte-identical tokens via the eager path.
// The graph path is opt-in per Executor construction
// (GUFO_GRAPH_DECODE=1), so eager and graph models coexist in one
// process. Exits 77 without the models.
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

constexpr std::size_t kTokens = 48;
const std::vector<g4::TokenId> kPrompt = {2,    651,  6037, 235248,
                                          108,  10747, 5646, 2134};

struct Run {
  std::vector<std::int32_t> tokens;
  std::vector<float> logits;
};

Run Collect(g4::Session& session, std::size_t count) {
  std::string error;
  gufo::sampling::SamplingConfig config;  // temperature 0 = greedy
  std::vector<gufo::sampling::TokenId> history(kPrompt.begin(),
                                               kPrompt.end());
  gufo::sampling::SamplerState sampler(config, history);
  Run run;
  while (run.tokens.size() < count) {
    g4::Session::DecodeResult step;
    Require(session.DecodeStep(8, sampler, &step, &error, false) &&
                !step.tokens.empty(),
            error);
    for (const auto token : step.tokens) {
      run.tokens.push_back(static_cast<std::int32_t>(token));
    }
    if (step.stop) break;
  }
  run.tokens.resize(count);
  const std::span<const float> logits = session.Logits();
  Require(!logits.empty(), "no logits after decode");
  run.logits.assign(logits.begin(), logits.end());
  return run;
}

std::shared_ptr<g4::Model> Load(const char* path, const char* mtp) {
  std::string error;
  g4::ModelOptions options;
  options.max_context = 4096;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  options.mtp_model_path = mtp;
  auto model = g4::Model::Load(path, options, &error);
  Require(model != nullptr, error);
  Require(model->HasMtp(), "drafter not bound");
  return model;
}

void PrintStats(const char* tag, const g4::Session& session) {
  const auto& st = session.Statistics();
  const std::uint64_t denom = st.graph_verify_captures + st.graph_verify_replays;
  std::printf(
      "GRAPH_SPEC %s attempts=%llu captures=%llu replays=%llu "
      "fallbacks=%llu vattempts=%llu vcaptures=%llu vreplays=%llu "
      "vfallbacks=%llu hit_rate=%.4f drafted=%llu accepted=%llu\n",
      tag, (unsigned long long)st.graph_attempts,
      (unsigned long long)st.graph_captures,
      (unsigned long long)st.graph_replays,
      (unsigned long long)st.graph_fallbacks,
      (unsigned long long)st.graph_verify_attempts,
      (unsigned long long)st.graph_verify_captures,
      (unsigned long long)st.graph_verify_replays,
      (unsigned long long)st.graph_verify_fallbacks,
      denom ? (double)st.graph_verify_replays / (double)denom : 0.0,
      (unsigned long long)st.drafted, (unsigned long long)st.accepted);
  std::printf("GRAPH_SPEC %s vattempts_by_rows:", tag);
  for (std::size_t r = 0; r < std::size(st.graph_verify_attempts_by_rows);
       ++r) {
    if (st.graph_verify_attempts_by_rows[r] > 0) {
      std::printf(" rows%zu=%llu", r,
                  (unsigned long long)st.graph_verify_attempts_by_rows[r]);
    }
  }
  std::printf("\n");
}

bool SameRun(const Run& a, const Run& b) {
  return a.tokens == b.tokens && a.logits.size() == b.logits.size() &&
         std::memcmp(a.logits.data(), b.logits.data(),
                     a.logits.size() * sizeof(float)) == 0;
}

}  // namespace

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  const char* mtp = std::getenv("GUFO_GEMMA4_MTP_MODEL");
  if (!path || !*path || !mtp || !*mtp) return 77;
  std::string error;

  // (a) eager speculative reference run.
  unsetenv("GUFO_GRAPH_DECODE");
  auto eager_model = Load(path, mtp);
  auto eager_session = eager_model->CreateSession(0, &error);
  Require(eager_session != nullptr, error);
  Require(eager_session->Sync(kPrompt, &error), error);
  const Run eager = Collect(*eager_session, kTokens);
  Require(eager_session->Statistics().graph_attempts == 0,
          "eager executor unexpectedly offered graph forwards");
  Require(eager_session->Statistics().drafted > 0,
          "eager run engaged no drafting");

  // (b) graph speculative run, first pass: verify captures per bucket.
  setenv("GUFO_GRAPH_DECODE", "1", 1);
  auto graph_model = Load(path, mtp);
  auto graph_session = graph_model->CreateSession(0, &error);
  Require(graph_session != nullptr, error);
  Require(graph_session->Sync(kPrompt, &error), error);
  auto snapshot = graph_session->SaveSnapshot(&error);
  Require(snapshot != nullptr, error);
  const Run first = Collect(*graph_session, kTokens);
  Require(SameRun(first, eager),
          "graph+spec output differs from eager spec (tokens/logits)");
  PrintStats("pass1", *graph_session);
  const auto& stats1 = graph_session->Statistics();
  Require(stats1.graph_verify_attempts > 0,
          "no verify forward was offered to the graph path");
  Require(stats1.graph_verify_captures > 0,
          "no verify forward was captured");
  Require(stats1.graph_verify_fallbacks == 0,
          "verify path fell back during pass 1 (see stderr reason)");
  Require(stats1.graph_fallbacks == 0,
          "graph path fell back during pass 1 (see stderr reason)");
  const std::uint64_t vcaptures1 = stats1.graph_verify_captures;
  const std::uint64_t vreplays1 = stats1.graph_verify_replays;
  const std::uint64_t vfallbacks1 = stats1.graph_verify_fallbacks;

  // (c) restored pass: same verify positions, served by replays.
  Require(graph_session->RestoreSnapshot(*snapshot, &error), error);
  const Run replay = Collect(*graph_session, kTokens);
  Require(SameRun(replay, first),
          "replay pass differs from first graph pass");
  PrintStats("pass2", *graph_session);
  const auto& stats2 = graph_session->Statistics();
  Require(stats2.graph_verify_replays > vreplays1,
          "restored pass produced no verify replays");
  Require(stats2.graph_verify_captures <= vcaptures1 + 1,
          "restored pass recaptured verify graphs instead of replaying");
  Require(stats2.graph_verify_fallbacks == vfallbacks1,
          "verify path fell back during replay pass");

  // (d) loud fallback: a layer tap makes verify forwards ineligible;
  // they must be counted, printed, and still byte-identical (eager).
  Require(graph_session->RestoreSnapshot(*snapshot, &error), error);
  graph_model->SetTapSink(
      [](std::uint32_t, const float*, std::uint32_t) {});
  const Run tapped = Collect(*graph_session, 16);
  graph_model->SetTapSink({});
  const auto& stats3 = graph_session->Statistics();
  PrintStats("tapped", *graph_session);
  Require(stats3.graph_verify_fallbacks > vfallbacks1,
          "tapped verify forwards were not counted as fallbacks");
  Require(tapped.tokens.size() == 16 &&
              std::equal(tapped.tokens.begin(), tapped.tokens.end(),
                         first.tokens.begin()),
          "tapped (eager fallback) tokens differ from graph pass");
  std::printf("GRAPH_SPEC GATE PASS\n");
  return 0;
}
