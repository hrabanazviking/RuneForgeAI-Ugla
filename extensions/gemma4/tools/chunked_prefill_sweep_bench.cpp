// F16-095: chunked-prefill scheduling sweep. Mixed load on one model:
// session D decodes continuously while session P prefills a long prompt
// in steps of C tokens -- the serve loop's shape (one prefill pass of C
// beside decoders, then a decode round, repeat; see src/sched/policy.cpp
// and GemmaSchedulingProfile). The model's prefill_chunk is set to C so
// one Sync step is one forward pass of at most C rows, as a runner step
// capped by both knobs would be. Per C this prints:
//   BASE   decode-alone ITL (mean/p95/max per token)
//   SOLO   P's prefill of the whole prompt in C-steps with no decoder
//          (chunking's pure prefill-throughput cost)
//   MIX    per rep: TTFT wall (prefill start -> last chunk done, decode
//          rounds interleaved), prefill compute sum, and D's experienced
//          ITL during the window: one sample per round =
//          (chunk compute + the decode step that follows it) / tokens the
//          step emitted. Plus P's 16 greedy continuation tokens, which
//          must be identical at every C (scheduling only, no numerics).
// Model from GUFO_GEMMA4_MODEL. Args: [chunk] [prompt_len] [reps].
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "engine.hpp"

namespace g4 = gufo::models::gemma4;
using Clock = std::chrono::steady_clock;

namespace {

[[noreturn]] void Fail(const std::string& what) {
  std::fprintf(stderr, "CHUNK95 FAIL: %s\n", what.c_str());
  std::exit(1);
}

std::vector<g4::TokenId> Prompt(std::size_t session, std::size_t len) {
  std::vector<g4::TokenId> p(len);
  p[0] = 2;
  for (std::size_t i = 1; i < len; ++i) {
    p[i] = static_cast<g4::TokenId>(1000 + ((i * 131 + session * 7919) % 50000));
  }
  return p;
}

double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Summary {
  double mean;
  double p95;
  double max;
};

Summary Summarize(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  double sum = 0.0;
  for (const double x : v) sum += x;
  const std::size_t idx =
      static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(v.size())));
  return {.mean = sum / static_cast<double>(v.size()),
          .p95 = v[std::min(v.size(), idx == 0 ? 1 : idx) - 1],
          .max = v.back()};
}

using Sampler = gufo::sampling::SamplerState;

Sampler Greedy() {
  return Sampler(gufo::sampling::SamplingConfig{},
                 std::span<const gufo::sampling::TokenId>{});
}

// One DecodeStep(2) call; returns its wall ms and token count.
double DecodeOnce(g4::Session& s, Sampler& sampler, std::size_t* tokens) {
  std::string error;
  g4::Session::DecodeResult step;
  const auto t0 = Clock::now();
  if (!s.DecodeStep(2, sampler, &step, &error, false)) Fail(error);
  const double ms = Ms(t0, Clock::now());
  if (step.tokens.empty()) Fail("DecodeStep emitted nothing");
  *tokens = step.tokens.size();
  return ms;
}

std::unique_ptr<g4::Session> FreshSession(g4::Model& model,
                                          std::size_t seed,
                                          std::size_t prompt_len) {
  std::string error;
  auto s = model.CreateSession(0, &error);
  if (!s) Fail(error);
  if (!s->Sync(Prompt(seed, prompt_len), &error)) Fail(error);
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  if (!path || !*path) return 77;
  const std::size_t chunk =
      argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 512;
  const std::size_t plen =
      argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 4096;
  const std::size_t reps =
      argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 2;
  if (chunk == 0 || plen == 0) Fail("chunk and prompt_len must be >= 1");
  std::string error;
  g4::ModelOptions options;
  options.max_context = 8192;
  options.prefill_chunk = static_cast<std::uint32_t>(chunk);
  options.max_logit_rows = 64;
  auto model = g4::Model::Load(path, options, &error);
  if (!model) Fail(error);
  std::printf("CHUNK95 chunk=%zu plen=%zu reps=%zu\n", chunk, plen, reps);
  std::fflush(stdout);

  // BASE: D alone, 8 warmup steps then 64 timed steps.
  {
    auto d = FreshSession(*model, 7, 128);
    auto sampler = Greedy();
    std::size_t tokens = 0;
    for (int i = 0; i < 8; ++i) DecodeOnce(*d, sampler, &tokens);
    std::vector<double> itl;
    for (int i = 0; i < 64; ++i) {
      const double ms = DecodeOnce(*d, sampler, &tokens);
      itl.push_back(ms / static_cast<double>(tokens));
    }
    const Summary s = Summarize(itl);
    std::printf("CHUNK95_BASE chunk=%zu itl_mean_ms=%.3f itl_p95_ms=%.3f "
                "itl_max_ms=%.3f steps=%zu\n",
                chunk, s.mean, s.p95, s.max, itl.size());
    std::fflush(stdout);
  }

  const std::vector<g4::TokenId> pprompt = Prompt(3, plen);

  // SOLO: P prefills in C-steps back to back, no decoder between.
  {
    std::string err2;
    auto p = model->CreateSession(0, &err2);
    if (!p) Fail(err2);
    const auto t0 = Clock::now();
    for (std::size_t end = chunk; ; end += chunk) {
      end = std::min(end, plen);
      if (!p->Sync(std::span<const g4::TokenId>(pprompt).first(end), &err2))
        Fail(err2);
      if (end == plen) break;
    }
    const double total = Ms(t0, Clock::now());
    std::printf("CHUNK95_SOLO chunk=%zu prefill_ms=%.3f prefill_tps=%.1f\n",
                chunk, total,
                static_cast<double>(plen) * 1000.0 / total);
    std::fflush(stdout);
  }

  // MIX: per rep, fresh D (short prompt, 4 warmup steps) + fresh P;
  // alternate one C-step of P with one decode step of D until P is done.
  for (std::size_t rep = 0; rep < reps; ++rep) {
    auto d = FreshSession(*model, 7, 128);
    auto d_sampler = Greedy();
    std::size_t tokens = 0;
    for (int i = 0; i < 4; ++i) DecodeOnce(*d, d_sampler, &tokens);
    std::string err2;
    auto p = model->CreateSession(0, &err2);
    if (!p) Fail(err2);
    std::vector<double> round_itl;
    std::vector<double> step_itl;
    double prefill_compute = 0.0;
    const auto t0 = Clock::now();
    for (std::size_t end = chunk; ; end += chunk) {
      end = std::min(end, plen);
      const auto c0 = Clock::now();
      if (!p->Sync(std::span<const g4::TokenId>(pprompt).first(end), &err2))
        Fail(err2);
      const double chunk_ms = Ms(c0, Clock::now());
      prefill_compute += chunk_ms;
      const double step_ms = DecodeOnce(*d, d_sampler, &tokens);
      round_itl.push_back((chunk_ms + step_ms) /
                          static_cast<double>(tokens));
      step_itl.push_back(step_ms / static_cast<double>(tokens));
      if (end == plen) break;
    }
    const double ttft_wall = Ms(t0, Clock::now());
    // P's greedy continuation: fidelity across chunk sizes.
    auto p_sampler = Greedy();
    std::vector<g4::TokenId> seq;
    while (seq.size() < 16) {
      g4::Session::DecodeResult step;
      if (!p->DecodeStep(2, p_sampler, &step, &err2, false)) Fail(err2);
      if (step.tokens.empty()) Fail("P DecodeStep emitted nothing");
      seq.insert(seq.end(), step.tokens.begin(), step.tokens.end());
    }
    seq.resize(16);
    const Summary r = Summarize(round_itl);
    const Summary st = Summarize(step_itl);
    std::printf("CHUNK95_MIX chunk=%zu rep=%zu ttft_wall_ms=%.3f "
                "prefill_compute_ms=%.3f prefill_tps=%.1f rounds=%zu "
                "round_itl_mean_ms=%.3f round_itl_p95_ms=%.3f "
                "round_itl_max_ms=%.3f step_itl_mean_ms=%.3f p_seq=",
                chunk, rep, ttft_wall, prefill_compute,
                static_cast<double>(plen) * 1000.0 / prefill_compute,
                round_itl.size(), r.mean, r.p95, r.max, st.mean);
    for (std::size_t i = 0; i < seq.size(); ++i)
      std::printf("%s%u", i == 0 ? "" : ",",
                  static_cast<unsigned>(seq[i]));
    std::printf("\n");
    std::fflush(stdout);
  }
  std::printf("CHUNK95_DONE chunk=%zu\n", chunk);
  return 0;
}
