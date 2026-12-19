// Q4-051 gate: decode optimisation, profile-first, on the real
// Heretic GGUF (env GUFO_QWEN4_GGUF):
//  * fixed-set leg: the Q4-032 prompt reproduces its 64-token baseline.
//  * decode profile: greedy decode throughput (96 tokens, best of 2)
//    at context depths 256 / 1024 / 2048 / 3072 / 4096 / 6144 on the
//    fixed token stream, prompt-lookup serving default (Q4-044).
//  * pass-width trace (the Q4-050 follow-up): PlannedChunk /
//    PlannedThrough / PrefillCapacity / PrefillThroughCapacity and
//    StepCapacity / StepThrough at remaining 3072 / 4096 / 6144 with
//    an unbounded scheduler budget, printed before any chunk change
//    is proposed.
//  * identity legs: decode after a split prefill at depth 4096 is
//    byte-identical to decode after a whole prefill; decode with
//    prompt-lookup OFF at depth 1024 is byte-identical to decode
//    with it ON (speculation is lossless for greedy output).
// No speed bar is gated here (Q4-052/Q4-054 judge the bars); the
// profile numbers and the identity legs are the gate.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {
int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error("FAIL: " + m);
}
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
    std::cout << "qwen4exp_decode_profile_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    auto load_model = [&](bool prompt_lookup) {
      qwen4exp::ModelOptions options;
      options.traits = &qwen4_35b_a3b::Traits();
      options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
      options.max_context = 8192;
      options.prompt_lookup = prompt_lookup;
      std::string err;
      auto m = qwen4exp::Model::Load(path, options, &err);
      Require(m != nullptr, "Model::Load: " + err);
      return m;
    };
    auto model = load_model(true);  // Q4-044 serving default.
    auto fresh_session = [&](qwen4exp::Model& m) {
      std::string serr;
      auto s = m.CreateSession(gufo::core::SessionMode::kSpeculative, 8192, gufo::mem::KvDtype::kFp16,
                               &serr);
      if (s == nullptr)  // No drafter loaded (prompt-lookup off): plain mode.
        s = m.CreateSession(gufo::core::SessionMode::kAutoregressive, 8192, gufo::mem::KvDtype::kFp16,
                            &serr);
      Require(s != nullptr, "CreateSession: " + serr);
      return s;
    };
    std::string err;
    // Fixed-set leg.
    const std::vector<std::int32_t> fixed = {760, 6511, 314, 9338, 369};
    {
      auto s = fresh_session(*model);
      Require(s->Sync(fixed, &err), "Sync fixed prompt: " + err);
      const auto out = Generate(*s, 64);
      for (std::size_t i = 0; i < 64; ++i)
        Require(out[i] == static_cast<std::int32_t>(kBaseline[i]),
                "fixed-set token " + std::to_string(i) +
                    " matches the Q4-032 baseline");
    }
    // Pass-width trace (Q4-050 follow-up, before any chunk proposal).
    std::cout << "pass_width planned_chunk=" << model->PlannedChunk()
              << " planned_through=" << model->PlannedThrough()
              << " prefill_capacity=" << model->PrefillCapacity()
              << " prefill_through_capacity="
              << model->PrefillThroughCapacity() << "\n";
    for (const std::size_t rem : {3072, 4096, 6144}) {
      const auto cap = model->StepCapacity(
          rem, std::numeric_limits<std::size_t>::max());
      const auto thr = model->StepThrough(
          rem, std::numeric_limits<std::size_t>::max());
      std::cout << "pass_width remaining=" << rem << " step_capacity=" << cap
                << " step_through=" << thr << "\n";
      Require(cap > 0 && thr >= cap - 128, "step widths are coherent");
    }
    model->ReleaseWidePasses();
    // The profiled token stream: the fixed sentence tiled to 6144.
    const auto unit = model->Tokenize(
        "The capital of France is Paris. The capital of Germany is "
        "Berlin. The capital of Italy is Rome. ");
    Require(!unit.empty(), "profile unit tokenizes");
    std::vector<std::int32_t> stream;
    while (stream.size() < 6144)
      stream.insert(stream.end(), unit.begin(), unit.end());
    stream.resize(6144);
    constexpr std::size_t kDecodeTokens = 96;
    std::vector<std::int32_t> out_1024_lookup;
    std::vector<std::int32_t> out_4096_whole;
    for (const std::size_t depth : {256, 1024, 2048, 3072, 4096, 6144}) {
      const std::span<const std::int32_t> prompt(stream.data(), depth);
      double best = 1e30;
      for (int rep = 0; rep < 2; ++rep) {
        auto s = fresh_session(*model);
        Require(s->Sync(prompt, &err), "Sync profile prompt: " + err);
        const auto t0 = std::chrono::steady_clock::now();
        const auto out = Generate(*s, kDecodeTokens);
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, Seconds(t0, t1));
        if (rep == 0 && depth == 1024) out_1024_lookup = out;
        if (rep == 0 && depth == 4096) out_4096_whole = out;
      }
      std::cout << "decode_depth=" << depth << " decode_seconds=" << best
                << " decode_tps=" << (kDecodeTokens / best)
                << " ms_per_token=" << (1000.0 * best / kDecodeTokens)
                << "\n";
    }
    // Identity: split prefill at depth 4096 decodes identically.
    {
      const std::span<const std::int32_t> prompt(stream.data(), 4096);
      auto s = fresh_session(*model);
      Require(s->Sync(prompt.subspan(0, 2048), &err), "Sync first half");
      Require(s->Sync(prompt, &err), "Sync extension");
      const auto split_out = Generate(*s, kDecodeTokens);
      Require(split_out == out_4096_whole,
              "decode after split prefill at 4096 is byte-identical");
    }
    // Identity: prompt-lookup OFF decodes identically at depth 1024.
    {
      auto plain = load_model(false);
      auto s = fresh_session(*plain);
      const std::span<const std::int32_t> prompt(stream.data(), 1024);
      Require(s->Sync(prompt, &err), "Sync plain prompt: " + err);
      const auto t0 = std::chrono::steady_clock::now();
      const auto plain_out = Generate(*s, kDecodeTokens);
      const auto t1 = std::chrono::steady_clock::now();
      std::cout << "decode_depth=1024 lookup_off_seconds="
                << Seconds(t0, t1) << " decode_tps="
                << (kDecodeTokens / Seconds(t0, t1)) << "\n";
      Require(plain_out == out_1024_lookup,
              "prompt-lookup off decode is byte-identical to lookup on");
    }
    std::cout << "qwen4exp_decode_profile_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
