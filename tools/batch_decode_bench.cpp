// F16-061: end-to-end batched-decode scaling bench. Drives
// Session::DecodeBatch over B independent sessions of one model
// (one shared verification forward per step, projections at rows=B)
// and reports aggregate tok/s + per-token cost at B = 1/2/4/8, plus
// the A-111 fidelity check: every session's batched greedy sequence
// must equal its own solo (DecodeStep) sequence token for token.
// Model from GUFO_GEMMA4_MODEL. Args: [prompt_len] [gen] [reps].
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine.hpp"

namespace g4 = gufo::models::gemma4;

namespace {

[[noreturn]] void Fail(const std::string& what) {
  std::fprintf(stderr, "BATCH61 FAIL: %s\n", what.c_str());
  std::exit(1);
}

std::vector<g4::TokenId> Prompt(std::size_t session, std::size_t len) {
  std::vector<g4::TokenId> p(len);
  p[0] = 2;
  for (std::size_t i = 1; i < len; ++i) {
    p[i] = static_cast<g4::TokenId>(
        1000 + ((i * 131 + session * 7919) % 50000));
  }
  return p;
}

using Clock = std::chrono::steady_clock;

// One batched run: B fresh sessions, Sync, `warm` discarded steps,
// then timed DecodeBatch steps until every session emitted `gen`
// tokens. Returns seconds; fills seqs (per-session token ids).
double BatchedRun(g4::Model& model, std::size_t batch, std::size_t plen,
                  std::size_t gen, std::size_t warm,
                  std::vector<std::vector<g4::TokenId>>* seqs) {
  std::string error;
  std::vector<std::unique_ptr<g4::Session>> sessions;
  std::vector<gufo::sampling::SamplerState> samplers;
  std::vector<g4::Session::DecodeResult> results(batch);
  std::vector<std::vector<g4::TokenId>> got(batch);
  for (std::size_t s = 0; s < batch; ++s) {
    auto session = model.CreateSession(0, &error);
    if (!session) Fail(error);
    if (!session->Sync(Prompt(s, plen), &error)) Fail(error);
    sessions.push_back(std::move(session));
    samplers.emplace_back(gufo::sampling::SamplingConfig{},
                          std::span<const gufo::sampling::TokenId>{});
  }
  // One DecodeBatch call per step with max_tokens=2 -- the
  // graph_decode_test shape: a 1-token call can complete from cached
  // logits with no forward, and a large budget enables prompt-lookup
  // drafting, whose verification rows round differently. At budget 2
  // with no MTP drafter every call is exactly one shared forward.
  auto step = [&]() {
    std::vector<g4::Session::BatchDecode> bd;
    for (std::size_t s = 0; s < batch; ++s) {
      bd.push_back({.session = sessions[s].get(),
                    .max_tokens = 2,
                    .sampler = &samplers[s],
                    .result = &results[s],
                    .stop_at_eos = false,
                    .error = {}});
    }
    if (!g4::Session::DecodeBatch(bd)) {
      for (auto& d : bd) if (!d.error.empty()) Fail(d.error);
      Fail("DecodeBatch returned false");
    }
    for (std::size_t s = 0; s < batch; ++s) {
      got[s].insert(got[s].end(), results[s].tokens.begin(),
                    results[s].tokens.end());
    }
  };
  for (std::size_t w = 0; w < warm; ++w) step();
  const std::size_t base = got[0].size();
  const auto t0 = Clock::now();
  while (got[0].size() - base < gen) step();
  const auto t1 = Clock::now();
  if (seqs) {
    seqs->resize(batch);
    for (std::size_t s = 0; s < batch; ++s) {
      (*seqs)[s].assign(got[s].begin() + base, got[s].begin() + base + gen);
    }
  }
  return std::chrono::duration<double>(t1 - t0).count();
}

std::vector<g4::TokenId> SoloRun(g4::Model& model, std::size_t session,
                                 std::size_t plen, std::size_t gen) {
  std::string error;
  auto s = model.CreateSession(0, &error);
  if (!s) Fail(error);
  if (!s->Sync(Prompt(session, plen), &error)) Fail(error);
  gufo::sampling::SamplerState sampler(
      gufo::sampling::SamplingConfig{},
      std::span<const gufo::sampling::TokenId>{});
  std::vector<g4::TokenId> got;
  while (got.size() < gen) {
    g4::Session::DecodeResult step;
    if (!s->DecodeStep(2, sampler, &step, &error, false))
      Fail(error);
    if (step.tokens.empty()) Fail("solo DecodeStep emitted nothing");
    got.insert(got.end(), step.tokens.begin(), step.tokens.end());
  }
  got.resize(gen);
  return got;
}

}  // namespace

int main(int argc, char** argv) {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  if (!path || !*path) return 77;
  const std::size_t plen = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 128;
  const std::size_t gen = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 128;
  const std::size_t reps = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 3;
  std::string error;
  g4::ModelOptions options;
  options.max_context = 8192;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  auto model = g4::Model::Load(path, options, &error);
  if (!model) Fail(error);
  std::printf("BATCH61 plen=%zu gen=%zu reps=%zu\n", plen, gen, reps);
  // Fidelity first (untimed): solo sequences for sessions 0..7.
  const bool no_solo = std::getenv("BATCH61_NO_SOLO") != nullptr;
  std::vector<std::vector<g4::TokenId>> solo(8);
  if (!no_solo)
    for (std::size_t s = 0; s < 8; ++s) solo[s] = SoloRun(*model, s, plen, gen);
  std::printf("BATCH61 solo done\n");
  std::fflush(stdout);
  const std::size_t only =
      argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 0;
  for (const std::size_t batch : {1, 2, 4, 8}) {
    if (only != 0 && batch != only) continue;
    // Fidelity pass: no warm-up, sequences align with the solo runs
    // from token 0.
    std::vector<std::vector<g4::TokenId>> seqs;
    if (!no_solo) BatchedRun(*model, batch, plen, gen, 0, &seqs);
    std::vector<double> times;
    for (std::size_t r = 0; r < reps; ++r) {
      std::vector<std::vector<g4::TokenId>> run_seqs;
      const double t = BatchedRun(*model, batch, plen, gen, 8, &run_seqs);
      times.push_back(t);
      std::printf("BATCH61 batch=%zu rep=%zu seconds=%.3f agg_tok_s=%.2f "
                  "per_token_ms=%.3f\n",
                  batch, r, t, batch * gen / t,
                  1000.0 * t / (batch * gen));
      std::fflush(stdout);
    }
    std::sort(times.begin(), times.end());
    const double med = times[times.size() / 2];
    bool faithful = true;
    if (no_solo) faithful = seqs.empty();
    for (std::size_t s = 0; s < batch && !no_solo; ++s) {
      if (seqs[s] != solo[s]) {
        faithful = false;
        std::size_t at = 0;
        while (at < gen && seqs[s][at] == solo[s][at]) ++at;
        std::printf("BATCH61 DIFF batch=%zu session=%zu first_diff=%zu "
                    "batch_tok=%d solo_tok=%d\n",
                    batch, s, at, at < gen ? seqs[s][at] : -1,
                    at < gen ? solo[s][at] : -1);
      }
    }
    std::printf("BATCH61 SUMMARY batch=%zu median_s=%.3f agg_tok_s=%.2f "
                "per_token_ms=%.3f fidelity=%s\n",
                batch, med, batch * gen / med, 1000.0 * med / (batch * gen),
                faithful ? "MATCH" : "DIFF");
    std::fflush(stdout);
  }
  return 0;
}
