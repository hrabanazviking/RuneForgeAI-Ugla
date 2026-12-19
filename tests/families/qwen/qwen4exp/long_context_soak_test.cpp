// Q4-060 gate: long-context soak at full 1M depth -- Phase 7 closer.
// Retires or confirms Q4-059's FEASIBLE-WITH-CONDITIONS conditions
// (staging P7C7_PHASE7_STAGING_Q4060.md), measurements only, on the
// real Heretic Q8_0 GGUF:
// (a) full-depth Sync AT 1,048,576 window (1,048,512 synced), with
//     MemAvailable sampled before load / after load / after create /
//     at depth; the at-depth resident step must stay pass-width-sized
//     (< 24 GiB, the Q4-059 bound), never depth-sized;
// (b) sustained decode at past-native depth: 512 greedy tokens in
//     8 blocks of 64, MemAvailable + tok/s sampled per block -- the
//     resident slope over TIME at depth is the soak's question
//     (leak/creep check: final sample within 4 GiB of the first
//     at-depth sample);
// (c) long-depth fidelity: split-vs-whole prefill byte-identity of
//     the first 64 greedy tokens at depth 1,048,512 (YaRN gate
//     pattern, as in Q4-055/056/059), plus the structured probe:
//     the 512-token continuation on the house repeated-unit stream
//     stays on the capitals pattern at 1M depth.
// Ledger cross-checks pin Q4-059's exact prints (SessionBytes at
// native 6,363,853,864 B and at 1M 24,634,242,088 B). The Phase 7
// close-out verdict is stated in Q4-060_RECORD.md from these numbers.
#include <algorithm>
#include <chrono>
#include <cmath>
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
bool Near(double measured, double expected, double frac) {
  return std::fabs(measured - expected) <= frac * expected;
}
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
std::size_t CountOccurrences(const std::string& hay, const std::string& needle) {
  std::size_t n = 0, pos = 0;
  while ((pos = hay.find(needle, pos)) != std::string::npos) { ++n; pos += needle.size(); }
  return n;
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_long_context_soak_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    std::string err;
    constexpr std::uint32_t kNative = 262144;
    constexpr std::uint32_t k1M = 1048576;
    constexpr std::uint32_t kSync = 1048512;  // +512 generated < window
    constexpr int kBlocks = 8;
    constexpr int kBlockTokens = 64;
    // YaRN engagement at 1M (Q4-059 verdict basis, re-asserted).
    const auto sc_1m = qwen4exp::RopeScalingForContext(k1M, kNative);
    Require(sc_1m.has_value() && Near(double(sc_1m->factor), 4.0, 0.001),
            "YaRN factor at 1M is 4.0");
    // Load at the full 1M context with the 1M scaling engaged.
    const long mem_before = MemAvailableKb();
    std::cout << "mem_available_kb_before_load=" << mem_before << "\n";
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = k1M;
    options.rope_scaling = sc_1m;
    options.prompt_lookup = true;
    auto model = qwen4exp::Model::Load(path, options, &err);
    Require(model != nullptr, "Model::Load at 1M context: " + err);
    const long mem_loaded = MemAvailableKb();
    std::cout << "mem_available_kb_after_load=" << mem_loaded << "\n";
    const std::size_t resident = model->ResidentBytes();
    std::cout << "ledger_resident_bytes=" << resident
              << " load_delta_kb=" << double(mem_before - mem_loaded) << "\n";
    Require(resident > (30ull << 30), "resident bytes > 30 GiB");
    Require(Near(double(mem_before - mem_loaded) * 1024.0, double(resident), 0.20),
            "measured load delta within 20% of ledger ResidentBytes");
    auto fresh = [&](std::uint32_t ctx, gufo::core::SessionMode* used) {
      std::string serr;
      auto s = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                    ctx, &serr);
      if (s != nullptr) { *used = gufo::core::SessionMode::kSpeculative; return s; }
      s = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                               ctx, &serr);
      Require(s != nullptr, "CreateSession: " + serr);
      *used = gufo::core::SessionMode::kAutoregressive;
      return s;
    };
    gufo::core::SessionMode mode = gufo::core::SessionMode::kSpeculative;
    auto session = fresh(k1M, &mode);
    const long mem_create = MemAvailableKb();
    std::cout << "mem_available_kb_after_create_1m=" << mem_create << "\n";
    const double create_kb = double(mem_loaded - mem_create);
    std::cout << "accounting create_1m_delta_kb=" << create_kb << "\n";
    Require(create_kb > 0 && create_kb < 4.0 * 1024 * 1024,
            "session creation at 1048576 window < 4 GiB (demand mapping)");
    // Ledger at 1M, pinned to Q4-059's exact prints.
    const std::size_t sess_native = model->SessionBytes(mode, kNative);
    const std::size_t sess_1m = model->SessionBytes(mode, k1M);
    std::cout << "ledger_session_bytes native262144=" << sess_native
              << " at1048576=" << sess_1m << "\n";
    Require(sess_native == std::size_t{6363853864ull},
            "SessionBytes at native matches Q4-057/058/059 ledger print");
    Require(sess_1m == std::size_t{24634242088ull},
            "SessionBytes at 1M matches Q4-059's direct read exactly");
    // Depth stream: repeated tokenized unit (house pattern).
    const auto unit = model->Tokenize(
        "The capital of France is Paris. The capital of Germany is "
        "Berlin. The capital of Italy is Rome. ");
    Require(!unit.empty(), "depth unit tokenizes");
    std::vector<std::int32_t> stream;
    while (stream.size() < kSync)
      stream.insert(stream.end(), unit.begin(), unit.end());
    stream.resize(kSync);
    // (a) full-depth Sync AT the 1M window.
    const auto p0 = std::chrono::steady_clock::now();
    Require(session->Sync(stream, &err), "Sync full-depth stream: " + err);
    const auto p1 = std::chrono::steady_clock::now();
    const double prefill_s = std::chrono::duration<double>(p1 - p0).count();
    const long mem_depth = MemAvailableKb();
    std::cout << "soak_prefill tokens=" << kSync
              << " sync_seconds=" << prefill_s
              << " prefill_tps=" << (kSync / prefill_s)
              << " mem_available_kb_at_depth1048512=" << mem_depth << "\n";
    const double at_depth_kb = double(mem_loaded - mem_depth);
    std::cout << "accounting at_depth1048576_delta_kb=" << at_depth_kb << "\n";
    Require(prefill_s > 0 && (kSync / prefill_s) > 400.0,
            "full-depth prefill rate sane (> 400 tok/s)");
    Require(at_depth_kb < 24.0 * 1024 * 1024,
            "resident step at full 1M depth is pass-width-sized "
            "(< 24 GiB), not depth-sized");
    Require(mem_depth > 30L * 1024 * 1024,
            "headroom at full 1M depth > 30 GiB");
    // (b) sustained decode at depth: time series of MemAvailable.
    std::vector<std::int32_t> whole_out;
    std::vector<long> series;
    series.push_back(mem_depth);
    for (int b = 0; b < kBlocks; ++b) {
      const auto t0 = std::chrono::steady_clock::now();
      const auto block = Generate(*session, kBlockTokens);
      const auto t1 = std::chrono::steady_clock::now();
      const double dec_s = std::chrono::duration<double>(t1 - t0).count();
      whole_out.insert(whole_out.end(), block.begin(), block.end());
      const long m = MemAvailableKb();
      series.push_back(m);
      std::cout << "soak_decode block=" << b
                << " tokens_done=" << whole_out.size()
                << " depth=" << (kSync + whole_out.size())
                << " decode_tps=" << (kBlockTokens / dec_s)
                << " mem_available_kb=" << m << "\n";
      Require(dec_s > 0 && (kBlockTokens / dec_s) > 5.0,
              "sustained decode rate at 1M depth sane (> 5 tok/s)");
    }
    const long creep_kb = series.front() - series.back();
    std::cout << "soak_series mem_available_kb_first=" << series.front()
              << " mem_available_kb_last=" << series.back()
              << " creep_kb_over_soak=" << creep_kb << "\n";
    Require(creep_kb < 4L * 1024 * 1024,
            "no leak/creep over the soak: MemAvailable drift < 4 GiB "
            "across 512 sustained decode tokens at 1M depth");
    Require(series.back() > 30L * 1024 * 1024,
            "headroom still > 30 GiB at the end of the soak");
    // (c) structured probe: continuation stays on the capitals pattern.
    const std::string text = model->Decode(whole_out);
    const std::size_t capitals = CountOccurrences(text, "capital");
    std::cout << "soak_continuation_capitals_count=" << capitals
              << " soak_continuation_first120=" << text.substr(0, 120) << "\n";
    Require(capitals >= 10,
            "structured probe at 1M depth: continuation stays on the "
            "capitals pattern (>= 10 pattern units in 512 tokens)");
    // (c) split-vs-whole prefill identity at full 1M depth.
    {
      gufo::core::SessionMode used2;
      auto s = fresh(k1M, &used2);
      const std::span<const std::int32_t> prompt(stream.data(), kSync);
      Require(s->Sync(prompt.subspan(0, kSync / 2), &err),
              "Sync 1M first half");
      Require(s->Sync(prompt, &err), "Sync 1M extension");
      const auto split_out = Generate(*s, 64);
      const std::vector<std::int32_t> whole_first64(whole_out.begin(),
                                                    whole_out.begin() + 64);
      Require(split_out == whole_first64,
              "split prefill at full 1M depth is byte-identical to whole "
              "prefill (64 greedy tokens)");
      std::cout << "soak_split_vs_whole=byte-identical tokens=64 depth=1048512\n";
    }
    std::cout << "qwen4exp_long_context_soak_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
