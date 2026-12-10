// F16-157: telemetry completeness audit gate. The serve-shaped
// roads are: single-token Evaluate (the runner Advance op behind
// non-speculative serve decode) and DecodeStep (the speculative
// road). This test proves the counter families the serve log
// surfaces print actually move on those roads, with the graph path
// offered (GUFO_GRAPH_DECODE=1, as the audit's live serve ran):
//   (a) PLE: gathers == token_rows and injections == layers x
//       token_rows after Sync + Evaluate steps + DecodeSteps;
//   (b) attention path proof: AttentionPathTelemetry counted
//       launches (split / wmma_prefill / single_pass roads);
//   (c) graph: attempts or fallbacks counted (never silent zero
//       when the path was offered).
// The fprintf serve surfaces themselves (PLE / ATTENTION_PATH /
// GRAPH_SPEC / ACCEPTANCE lines in runner.cpp) are proven by the
// slice's live serve probe, filed in the bench tree; this test
// guards the counters those surfaces print. Exits 77 without the
// model (GUFO_GEMMA4_MODEL) or on a non-PLE model.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "engine.hpp"
#include "hip/kernels.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  if (!path || !*path) return 77;
  setenv("GUFO_GRAPH_DECODE", "1", 1);
  std::string error;
  g4::ModelOptions options;
  options.max_context = 4096;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  auto model = g4::Model::Load(path, options, &error);
  Require(model != nullptr, error);
  auto session = model->CreateSession(0, &error);
  Require(session != nullptr, error);
  const std::vector<g4::TokenId> prompt = {2, 651, 6037, 235248,
                                           108, 10747, 5646, 2134};
  Require(session->Sync(prompt, &error), error);
  // Non-speculative serve road: Advance == Evaluate per token.
  for (int i = 0; i < 4; ++i) {
    Require(session->Evaluate(prompt[1], &error), error);
  }
  // Speculative-shaped road: DecodeStep cycles.
  gufo::sampling::SamplingConfig config;  // greedy
  gufo::sampling::SamplerState sampler(config, {});
  for (int i = 0; i < 4; ++i) {
    g4::Session::DecodeResult step;
    Require(session->DecodeStep(2, sampler, &step, &error, false) &&
                !step.tokens.empty(),
            error);
  }
  const auto& st = session->Statistics();
  std::printf(
      "PLE token_rows=%llu gathers=%llu injections=%llu layers=%llu "
      "proj_batched=%llu proj_chunked=%llu\n",
      (unsigned long long)st.ple_token_rows,
      (unsigned long long)st.ple_gathers,
      (unsigned long long)st.ple_injections,
      (unsigned long long)st.ple_layers,
      (unsigned long long)st.ple_projections_batched,
      (unsigned long long)st.ple_projections_chunked);
  Require(st.ple_layers > 0, "non-PLE model: audit surface inapplicable");
  Require(st.ple_token_rows > 0, "PLE token_rows never moved");
  Require(st.ple_gathers == st.ple_token_rows,
          "PLE gathers != token_rows on serve-shaped roads");
  Require(st.ple_injections == st.ple_layers * st.ple_token_rows,
          "PLE injections != layers x token_rows on serve-shaped roads");
  const auto attn = g4::rocm::SnapshotAttentionPathTelemetry();
  std::printf(
      "ATTENTION_PATH split=%llu wmma_prefill=%llu single_pass=%llu "
      "last_head_dim=%u last_rows=%u fallback_head_dim=%u "
      "fallback_rows=%u\n",
      (unsigned long long)attn.split_launches,
      (unsigned long long)attn.wmma_prefill_launches,
      (unsigned long long)attn.single_pass_launches, attn.last_head_dim,
      attn.last_rows, attn.fallback_head_dim, attn.fallback_rows);
  Require(attn.TotalLaunches() > 0,
          "attention path telemetry counted no launches");
  std::printf(
      "GRAPH_SPEC attempts=%llu captures=%llu replays=%llu "
      "fallbacks=%llu\n",
      (unsigned long long)st.graph_attempts,
      (unsigned long long)st.graph_captures,
      (unsigned long long)st.graph_replays,
      (unsigned long long)st.graph_fallbacks);
  Require(st.graph_attempts + st.graph_fallbacks > 0,
          "graph path offered nothing and counted no fallback");
  std::printf("TELEMETRY_SERVE_SURFACE OK\n");
  return 0;
}
