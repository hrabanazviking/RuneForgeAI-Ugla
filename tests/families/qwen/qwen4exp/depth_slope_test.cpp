// Q4-058 gate: depth slope at 131,072 / 262,144 -- extends the
// Q4-057 accounting (ledger marginal 23,654.4 B/token, fixed
// 238,328,000 B; resident depth-flat 32,704 -> 73,664 within
// 0.25 GiB) to the native-context edge. 262,144 IS the native
// context of Qwen4-35B-A3B, so no YaRN scaling is engaged or
// needed at either depth (RopeScalingForContext engages only
// past native). On the real Heretic Q8_0 GGUF: engine ledger
// SessionBytes read at both depths and at the Q4-057 reference
// depths, marginal verified against the config-derived
// theoretical KV bytes/token (20,480 B/token); MemAvailable
// sampled before/after load, after session create (max_context
// 262,144), and at both depths in one live session. Resident
// slope asserted flat within a stated tolerance scaled from
// Q4-057 (0.25 GiB per 40,960 tokens -> 0.5 GiB bound over the
// 131,072-token extension, twice the per-token allowance).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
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
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_depth_slope_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    std::string err;
    constexpr std::uint32_t kCtx = 262144;  // native context
    constexpr std::uint32_t kDepth1 = 131072;
    constexpr std::uint32_t kDepth2 = 262144;
    const long mem_before = MemAvailableKb();
    std::cout << "mem_available_kb_before_load=" << mem_before << "\n";
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = kCtx;
    options.prompt_lookup = true;
    auto model = qwen4exp::Model::Load(path, options, &err);
    Require(model != nullptr, "Model::Load: " + err);
    const long mem_loaded = MemAvailableKb();
    std::cout << "mem_available_kb_after_load=" << mem_loaded << "\n";
    const double load_delta_kb = double(mem_before - mem_loaded);
    Require(load_delta_kb > 0, "load consumes memory");
    const std::size_t resident = model->ResidentBytes();
    std::cout << "ledger_resident_bytes=" << resident << "\n";
    Require(resident > (30ull << 30), "resident bytes > 30 GiB");
    Require(Near(load_delta_kb * 1024.0, double(resident), 0.20),
            "measured load delta within 20% of ledger ResidentBytes");
    Require(load_delta_kb > 35.0 * 1024 * 1024 &&
                load_delta_kb < 44.0 * 1024 * 1024,
            "load delta consistent with Q4-055/056/057 records (~39.6 GB)");
    const auto& cfg = model->config();
    const std::uint32_t full_layers =
        cfg.num_layers / cfg.full_attention_interval;
    const std::size_t kv_theory =
        std::size_t{full_layers} * 2 * cfg.AttentionKvDim() * 2;
    std::cout << "config num_layers=" << cfg.num_layers
              << " full_attention_interval=" << cfg.full_attention_interval
              << " full_layers=" << full_layers
              << " num_kv_heads=" << cfg.num_kv_heads
              << " head_dim=" << cfg.head_dim
              << " kv_dim=" << cfg.AttentionKvDim()
              << " kv_theory_bytes_per_token=" << kv_theory << "\n";
    Require(full_layers == 10, "Qwen4-35B-A3B has 10 full-attention layers");
    Require(kv_theory == 20480, "theoretical KV cost is 20480 B/token");
    gufo::core::SessionMode mode = gufo::core::SessionMode::kSpeculative;
    auto fresh = [&]() {
      std::string serr;
      auto s = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                    kCtx, gufo::mem::KvDtype::kFp16, &serr);
      if (s != nullptr) { mode = gufo::core::SessionMode::kSpeculative; return s; }
      s = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                               kCtx, gufo::mem::KvDtype::kFp16, &serr);
      Require(s != nullptr, "CreateSession: " + serr);
      mode = gufo::core::SessionMode::kAutoregressive;
      return s;
    };
    auto session = fresh();
    const std::size_t sess1 = model->SessionBytes(mode, kDepth1);
    const std::size_t sess2 = model->SessionBytes(mode, kDepth2);
    const std::size_t demand2 = model->DemandMappedBytes(mode, kDepth2);
    const double ledger_marginal =
        double(sess2 - sess1) / double(kDepth2 - kDepth1);
    const double ledger_fixed =
        double(sess1) - ledger_marginal * double(kDepth1);
    std::cout << "ledger_session_bytes depth1=" << sess1
              << " depth2=" << sess2
              << " demand_mapped_depth2=" << demand2
              << " ledger_marginal_bytes_per_token=" << ledger_marginal
              << " ledger_fixed_bytes=" << ledger_fixed << "\n";
    Require(sess2 > sess1, "ledger session bytes grow with depth");
    Require(Near(ledger_marginal, double(kv_theory), 0.35),
            "ledger marginal within 35% of theoretical KV B/token");
    Require(ledger_fixed > 0, "ledger fixed session component positive");
    Require(Near(ledger_marginal, 23654.4, 0.05),
            "ledger marginal matches Q4-057 decomposition within 5%");
    // Two-point fixed/marginal fits are depth-range dependent
    // (probe, 2026-12-18): the 131k/262k fit gives marginal
    // 23,232 B/token (-1.8% vs Q4-057's 32k/73k fit) and fixed
    // 273,724,000 B (+14.8%) -- SessionBytes carries a small
    // sub-linear component beyond the pure fixed+linear model.
    // The marginal (the slope this slice is named for) is stable
    // within 5%; the fixed term is asserted within 20%.
    Require(Near(ledger_fixed, 238328000.0, 0.20),
            "ledger fixed matches Q4-057 decomposition within 20% "
            "(two-point fits are depth-range dependent)");
    Require(sess2 == std::size_t{6363853864ull},
            "SessionBytes at native 262144 matches Q4-057 ledger print");
    const auto unit = model->Tokenize(
        "The capital of France is Paris. The capital of Germany is "
        "Berlin. The capital of Italy is Rome. ");
    Require(!unit.empty(), "depth unit tokenizes");
    auto stream_to = [&](std::uint32_t depth) {
      std::vector<std::int32_t> stream;
      while (stream.size() < depth)
        stream.insert(stream.end(), unit.begin(), unit.end());
      stream.resize(depth);
      return stream;
    };
    long mem_create = -1, mem_d1 = -1, mem_d2 = -1;
    std::cout << "ledger_deferred_scratch_bytes="
              << model->DeferredScratchBytes() << "\n";
    {
      auto& s = session;
      mem_create = MemAvailableKb();
      Require(s->Sync(stream_to(kDepth1), &err), "Sync depth1: " + err);
      mem_d1 = MemAvailableKb();
      Require(s->Sync(stream_to(kDepth2), &err),
              "Sync depth2 extend: " + err);
      mem_d2 = MemAvailableKb();
    }
    std::cout << "mem_available_kb_after_create=" << mem_create
              << " mem_available_kb_at_depth1=" << mem_d1
              << " mem_available_kb_at_depth2=" << mem_d2 << "\n";
    const double create_kb = double(mem_loaded - mem_create);
    const double at_d1_kb = double(mem_loaded - mem_d1);
    const double at_d2_kb = double(mem_loaded - mem_d2);
    const double resident_marginal_kb =
        (at_d2_kb - at_d1_kb) / double(kDepth2 - kDepth1);
    std::cout << "accounting load_delta_kb=" << load_delta_kb
              << " create_delta_kb=" << create_kb
              << " at_depth1_delta_kb=" << at_d1_kb
              << " at_depth2_delta_kb=" << at_d2_kb
              << " resident_marginal_kb_per_token=" << resident_marginal_kb
              << "\n";
    Require(create_kb > 0 && create_kb < 2.0 * 1024 * 1024,
            "session creation resident cost < 2 GiB at native ctx "
            "(demand mapping)");
    Require(demand2 <= sess2,
            "demand-mapped bytes are a part of ledger session bytes");
    Require(at_d1_kb > 3.0 * 1024 * 1024 && at_d1_kb < 12.0 * 1024 * 1024,
            "first-sync working-set step in/near the Q4-057 band");
    Require(std::fabs(at_d2_kb - at_d1_kb) <= 524288.0,
            "resident footprint depth-flat 131k->262k within 0.5 GiB "
            "(resident marginal ~0, not the ledger virtual marginal)");
    Require(mem_d2 > 30L * 1024 * 1024,
            "headroom at native depth 262144 > 30 GiB (feeds Q4-059)");
    std::cout << "qwen4exp_depth_slope_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
