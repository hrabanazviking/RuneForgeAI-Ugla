// Q4-056 gate: 73,728 waypoint -- YaRN verification at 73,728 -- on the real Heretic
// GGUF (env GUFO_QWEN4_GGUF). The model's native context is 262,144
// (config context_length), so a 73,728 depth sits INSIDE the native
// window: RopeScalingForContext(73728, 262144) returns nullopt and
// YaRN correctly stays OFF at this depth. The verification is
// therefore (a) that the YaRN machinery resolves OFF at 73728 and
// would engage only past native, (b) fidelity at depth ~73,728
// graded by BYTE-IDENTITY (the Q4-031/048 standard) because the
// rope path is unchanged at this depth: the Q4-032 fixed set at
// short context under an 81,920 max_context, and split-vs-whole
// prefill identity of the 64-token greedy continuation generated
// at depth 73,664, and (c) decode t/s + memory footprint at depth
// recorded for Q4-057/Q4-058 accounting. Depth is reached by
// Sync-ing a repeated tokenized unit stream (house pattern, as in
// Q4-054) of exactly 73,664 tokens, then greedy-generating 64.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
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
long MemAvailableKb() {
  std::ifstream f("/proc/meminfo");
  std::string k;
  long v = -1;
  while (f >> k) {
    if (k == "MemAvailable:") { f >> v; break; }
    std::string rest; std::getline(f, rest);
  }
  return v;
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_yarn_73728_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    std::string err;
    // (a) YaRN resolution evidence at 73,728 vs native 262,144.
    constexpr std::uint32_t kNative = 262144;
    constexpr std::uint32_t kDepth = 73664;  // +64 generated = 73728
    constexpr std::uint32_t kCtx = 81920;    // 73728 + 8192 margin
    Require(!qwen4exp::RopeScalingForContext(73728, kNative).has_value(),
            "YaRN stays off at 73728 inside native 262144");
    Require(qwen4exp::RopeScalingForContext(409600, kNative).has_value(),
            "YaRN engages past native context");
    {
      std::optional<qwen4exp::RopeScaling> sc;
      std::string rerr;
      Require(!qwen4exp::ResolveRopeScaling(73728, kNative, true, &sc, &rerr),
              "enable-yarn flag rejected at/below native");
      Require(qwen4exp::ResolveRopeScaling(73728, kNative, false, &sc, &rerr) &&
                  !sc.has_value(),
              "no-flag resolution at 73728 leaves YaRN off");
    }
    std::cout << "yarn native=262144 depth_target=73728 yarn_at_73728=off "
                 "(inside native window; rope path unchanged, byte-identity "
                 "grading applies)\n";
    std::cout << "mem_available_kb_before_load=" << MemAvailableKb() << "\n";
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = kCtx;
    options.prompt_lookup = true;
    auto model = qwen4exp::Model::Load(path, options, &err);
    Require(model != nullptr, "Model::Load: " + err);
    std::cout << "mem_available_kb_after_load=" << MemAvailableKb() << "\n";
    auto fresh = [&](std::uint32_t ctx) {
      std::string serr;
      auto s = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                    ctx, gufo::mem::KvDtype::kFp16, &serr);
      if (s == nullptr)
        s = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                 ctx, gufo::mem::KvDtype::kFp16, &serr);
      Require(s != nullptr, "CreateSession: " + serr);
      return s;
    };
    // (b1) fixed set at short context under the 81,920 window.
    {
      const std::vector<std::int32_t> fixed = {760, 6511, 314, 9338, 369};
      auto s = fresh(kCtx);
      Require(s->Sync(fixed, &err), "Sync fixed prompt: " + err);
      const auto out = Generate(*s, 64);
      for (std::size_t i = 0; i < 64; ++i)
        Require(out[i] == static_cast<std::int32_t>(kBaseline[i]),
                "fixed-set token " + std::to_string(i) +
                    " matches the Q4-032 baseline at max_context 81920");
    }
    // Depth stream: repeated tokenized unit (house pattern).
    const auto unit = model->Tokenize(
        "The capital of France is Paris. The capital of Germany is "
        "Berlin. The capital of Italy is Rome. ");
    Require(!unit.empty(), "depth unit tokenizes");
    std::vector<std::int32_t> stream;
    while (stream.size() < kDepth)
      stream.insert(stream.end(), unit.begin(), unit.end());
    stream.resize(kDepth);
    // (b2)+(c) whole prefill at depth, timed decode of 64 tokens.
    std::vector<std::int32_t> whole_out;
    {
      auto s = fresh(kCtx);
      const auto p0 = std::chrono::steady_clock::now();
      Require(s->Sync(stream, &err), "Sync depth stream (whole): " + err);
      const auto p1 = std::chrono::steady_clock::now();
      const double prefill_s =
          std::chrono::duration<double>(p1 - p0).count();
      std::cout << "depth_prefill tokens=" << kDepth
                << " sync_seconds=" << prefill_s
                << " prefill_tps=" << (kDepth / prefill_s) << "\n";
      std::cout << "mem_available_kb_at_depth=" << MemAvailableKb() << "\n";
      const auto t0 = std::chrono::steady_clock::now();
      whole_out = Generate(*s, 64);
      const auto t1 = std::chrono::steady_clock::now();
      const double dec_s = std::chrono::duration<double>(t1 - t0).count();
      std::cout << "depth_decode tokens=64 depth=" << kDepth
                << " decode_seconds=" << dec_s
                << " decode_tps=" << (64.0 / dec_s) << "\n";
      std::cout << "depth_continuation_first8=";
      for (int i = 0; i < 8; ++i) std::cout << whole_out[i] << " ";
      std::cout << "\n";
    }
    // (b3) split-vs-whole prefill identity at depth.
    {
      auto s = fresh(kCtx);
      const std::span<const std::int32_t> prompt(stream.data(), kDepth);
      Require(s->Sync(prompt.subspan(0, kDepth / 2), &err),
              "Sync depth first half");
      Require(s->Sync(prompt, &err), "Sync depth extension");
      const auto split_out = Generate(*s, 64);
      Require(split_out == whole_out,
              "split prefill at depth 73664 is byte-identical to whole "
              "prefill (64 greedy tokens)");
    }
    std::cout << "qwen4exp_yarn_73728_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
