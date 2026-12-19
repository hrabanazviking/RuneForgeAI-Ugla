// Q4-059 gate: 1M feasibility verdict -- measurements only, on the
// real Heretic Q8_0 GGUF. Answers the four in-gate questions left
// open by Q4-057/Q4-058 (staging P7C5_PHASE7_STAGING_Q4059.md):
// (a) RopeScalingForContext engagement past native 262,144 --
//     factor 4.0 at 1,048,576, ResolveRopeScaling flag rules, and
//     the loaded model carries the scaling for a 1M context;
// (b) SessionBytes / DemandMappedBytes read at 1,048,576 from the
//     engine ledger directly (not extrapolated), cross-checked at
//     native 262,144 against Q4-058's exact print 6,363,853,864 B;
// (c) a real Sync at intermediate past-native depth 409,600
//     (409,536 synced + 64 greedy generated) with MemAvailable
//     sampled before/after load, after create, and at depth;
// (d) fidelity at past-native depth per the YaRN gate pattern:
//     split-vs-whole prefill byte-identity of the 64-token greedy
//     continuation at depth 409,536 (no native baseline exists past
//     native -- the rope path itself changes -- so identity of the
//     two prefill roads is the fidelity evidence, as in Q4-055/056).
// The verdict (FEASIBLE / FEASIBLE-WITH-CONDITIONS / NOT-FEASIBLE)
// is stated in Q4-059_RECORD.md from these numbers.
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
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_feasibility_1m_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    std::string err;
    constexpr std::uint32_t kNative = 262144;
    constexpr std::uint32_t k1M = 1048576;
    constexpr std::uint32_t kMid = 409600;    // intermediate past-native
    constexpr std::uint32_t kMidSync = 409536;  // +64 generated = 409600
    constexpr std::uint32_t kMidCtx = 524288;   // session window for mid
    // (a) YaRN engagement past native, from the scaling API itself.
    const auto sc_1m = qwen4exp::RopeScalingForContext(k1M, kNative);
    Require(sc_1m.has_value(), "YaRN engages at 1048576 past native");
    Require(Near(double(sc_1m->factor), 4.0, 0.001),
            "YaRN factor at 1M is 4.0 (1048576/262144)");
    Require(sc_1m->original_context == kNative,
            "YaRN original_context is the native 262144");
    Require(qwen4exp::ScaledContextLength(*sc_1m, kNative) >= k1M,
            "scaled context length covers 1048576");
    {
      std::string verr;
      Require(qwen4exp::ValidateRopeScaling(*sc_1m, kNative, &verr),
              "YaRN scaling for 1M validates: " + verr);
    }
    const auto sc_mid = qwen4exp::RopeScalingForContext(kMid, kNative);
    Require(sc_mid.has_value() && Near(double(sc_mid->factor), 1.5625, 0.001),
            "YaRN factor at 409600 is 1.5625");
    {
      std::optional<qwen4exp::RopeScaling> sc;
      std::string rerr;
      Require(!qwen4exp::ResolveRopeScaling(k1M, kNative, false, &sc, &rerr),
              "past-native context without the yarn flag is rejected");
      Require(qwen4exp::ResolveRopeScaling(k1M, kNative, true, &sc, &rerr) &&
                  sc.has_value() && Near(double(sc->factor), 4.0, 0.001),
              "past-native context with the yarn flag resolves factor 4.0");
    }
    std::cout << "yarn native=262144 at_1048576=factor4.0 "
                 "at_409600=factor1.5625 flag_required=true\n";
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
    const double load_delta_kb = double(mem_before - mem_loaded);
    const std::size_t resident = model->ResidentBytes();
    std::cout << "ledger_resident_bytes=" << resident
              << " load_delta_kb=" << load_delta_kb << "\n";
    Require(resident > (30ull << 30), "resident bytes > 30 GiB");
    Require(Near(load_delta_kb * 1024.0, double(resident), 0.20),
            "measured load delta within 20% of ledger ResidentBytes");
    const auto& cfg = model->config();
    const std::uint32_t full_layers =
        cfg.num_layers / cfg.full_attention_interval;
    const std::size_t kv_theory =
        std::size_t{full_layers} * 2 * cfg.AttentionKvDim() * 2;
    Require(full_layers == 10 && kv_theory == 20480,
            "config theory unchanged: 10 full layers, 20480 B/token");
    auto fresh = [&](std::uint32_t ctx, gufo::core::SessionMode* used) {
      std::string serr;
      auto s = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                    ctx, gufo::mem::KvDtype::kFp16, &serr);
      if (s != nullptr) { *used = gufo::core::SessionMode::kSpeculative; return s; }
      s = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                               ctx, gufo::mem::KvDtype::kFp16, &serr);
      Require(s != nullptr, "CreateSession: " + serr);
      *used = gufo::core::SessionMode::kAutoregressive;
      return s;
    };
    // (c) session at the intermediate window first (fixes the mode
    // the ledger reads below are taken in).
    gufo::core::SessionMode mode = gufo::core::SessionMode::kSpeculative;
    auto session = fresh(kMidCtx, &mode);
    const long mem_create = MemAvailableKb();
    std::cout << "mem_available_kb_after_create_mid=" << mem_create << "\n";
    // (b) ledger reads at 1,048,576 directly from the engine.
    const std::size_t sess_native = model->SessionBytes(mode, kNative);
    const std::size_t sess_1m = model->SessionBytes(mode, k1M);
    const std::size_t demand_1m = model->DemandMappedBytes(mode, k1M);
    const std::size_t demand_native = model->DemandMappedBytes(mode, kNative);
    const double marginal_1m =
        double(sess_1m - sess_native) / double(k1M - kNative);
    const double fixed_1m = double(sess_1m) - marginal_1m * double(k1M);
    std::cout << "ledger_session_bytes native262144=" << sess_native
              << " at1048576=" << sess_1m
              << " demand_mapped_native=" << demand_native
              << " demand_mapped_1048576=" << demand_1m
              << " ledger_marginal_262k_to_1m_bytes_per_token=" << marginal_1m
              << " ledger_fixed_from_1m_fit_bytes=" << fixed_1m
              << " deferred_scratch_bytes=" << model->DeferredScratchBytes()
              << "\n";
    Require(sess_native == std::size_t{6363853864ull},
            "SessionBytes at native matches Q4-057/Q4-058 ledger print");
    Require(sess_1m > sess_native, "ledger session bytes grow to 1M");
    Require(Near(marginal_1m, double(kv_theory), 0.35),
            "1M ledger marginal within 35% of theoretical KV B/token");
    Require(Near(marginal_1m, 23232.0, 0.05),
            "1M ledger marginal matches Q4-058 slope within 5%");
    Require(demand_1m <= sess_1m && demand_native <= sess_native,
            "demand-mapped bytes are a part of ledger session bytes");
    Require(sess_1m < (32ull << 30),
            "ledger session at 1M < 32 GiB (not the binding constraint "
            "on this 128 GB box)");
    // Depth stream: repeated tokenized unit (house pattern).
    const auto unit = model->Tokenize(
        "The capital of France is Paris. The capital of Germany is "
        "Berlin. The capital of Italy is Rome. ");
    Require(!unit.empty(), "depth unit tokenizes");
    std::vector<std::int32_t> stream;
    while (stream.size() < kMidSync)
      stream.insert(stream.end(), unit.begin(), unit.end());
    stream.resize(kMidSync);
    // (c)+(d-whole) whole prefill Sync at past-native depth.
    std::vector<std::int32_t> whole_out;
    long mem_mid = -1;
    {
      auto& s = session;
      const auto p0 = std::chrono::steady_clock::now();
      Require(s->Sync(stream, &err), "Sync mid stream (whole): " + err);
      const auto p1 = std::chrono::steady_clock::now();
      const double prefill_s = std::chrono::duration<double>(p1 - p0).count();
      mem_mid = MemAvailableKb();
      std::cout << "mid_prefill tokens=" << kMidSync
                << " sync_seconds=" << prefill_s
                << " prefill_tps=" << (kMidSync / prefill_s)
                << " mem_available_kb_at_depth409536=" << mem_mid << "\n";
      const auto t0 = std::chrono::steady_clock::now();
      whole_out = Generate(*s, 64);
      const auto t1 = std::chrono::steady_clock::now();
      const double dec_s = std::chrono::duration<double>(t1 - t0).count();
      std::cout << "mid_decode tokens=64 depth=409536 decode_seconds=" << dec_s
                << " decode_tps=" << (64.0 / dec_s) << "\n";
      std::cout << "mid_continuation_first8=";
      for (int i = 0; i < 8; ++i) std::cout << whole_out[i] << " ";
      std::cout << "\nmid_continuation_text=" << model->Decode(whole_out)
                << "\n";
    }
    const double at_mid_kb = double(mem_loaded - mem_mid);
    const double create_mid_kb = double(mem_loaded - mem_create);
    std::cout << "accounting create_mid_delta_kb=" << create_mid_kb
              << " at_depth409600_delta_kb=" << at_mid_kb << "\n";
    Require(create_mid_kb > 0 && create_mid_kb < 4.0 * 1024 * 1024,
            "session creation at 524288 window < 4 GiB (demand mapping)");
    Require(at_mid_kb < 24.0 * 1024 * 1024,
            "resident step at 409600 is pass-width-sized (< 24 GiB), "
            "not depth-sized (ledger session at 409600 would be ~10 GB "
            "committed on top of the step if fully mapped)");
    Require(mem_mid > 30L * 1024 * 1024,
            "headroom at past-native depth 409600 > 30 GiB");
    // (d-split) split-vs-whole prefill identity at past-native depth.
    {
      gufo::core::SessionMode used2;
      auto s = fresh(kMidCtx, &used2);
      const std::span<const std::int32_t> prompt(stream.data(), kMidSync);
      Require(s->Sync(prompt.subspan(0, kMidSync / 2), &err),
              "Sync mid first half");
      Require(s->Sync(prompt, &err), "Sync mid extension");
      const auto split_out = Generate(*s, 64);
      Require(split_out == whole_out,
              "split prefill at past-native depth 409536 is byte-identical "
              "to whole prefill (64 greedy tokens)");
    }
    std::cout << "qwen4exp_feasibility_1m_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
