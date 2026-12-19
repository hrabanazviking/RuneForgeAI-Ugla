// Q4-057 gate: recurrent-state + KV accounting -- on the real Heretic
// Q8_0 GGUF (env GUFO_QWEN4_GGUF). Separates the FIXED per-session
// cost (model residency + GDN/DeltaNet recurrent state, which does
// not grow with depth) from the per-token KV cost, and verifies both
// against the engine's own ledger numbers in-gate:
// Model::ResidentBytes(), Model::SessionBytes(mode, ctx) and
// Model::DemandMappedBytes(mode, ctx), plus the theoretical KV
// bytes/token derived from the engine Config (full-attention layers
// x K+V rows of AttentionKvDim() half elements). MemAvailable (/proc/meminfo)
// is sampled before load / after load / at depths 32,704 and 73,664
// for direct comparability with the Q4-055/Q4-056 records
// (load delta ~39.6 GB both slices; at-depth deltas 5,321,004 kB at
// 32,704 and 6,257,344 kB at 73,664; marginal ~22.9 kB/token).
// Stated tolerances: measured load delta within 20% of
// ResidentBytes(); ledger marginal within 35% of the config-derived
// theoretical KV bytes/token. RESIDENT finding (probe-verified
// 2026-12-18): the resident (MemAvailable) footprint does NOT follow
// the ledger's linear marginal -- session creation costs only
// ~0.36 GB resident against 2.17 GB of ledger session bytes at
// max_context 81,920 (demand mapping), the first Sync pays a single
// ~5.8 GB working-set step (wide-pass prefill scratch + faulted
// state pages, sized by the pass, not by depth), and extending
// 32,704 -> 73,664 in the same live session moves MemAvailable by
// ~0 (within +/-0.25 GB noise). The Q4-055/056 cross-process
// "marginal" of ~22.9 kB/token was process-to-process variance of
// that one-time step (5.32 GB and 6.26 GB at the two depths), not a
// per-token resident cost. So the accounting has two honest halves:
// the LEDGER (committed/virtual) decomposition -- fixed 238 MB +
// 23,654 B/token -- verified against config theory in-gate, and the
// RESIDENT decomposition -- fixed-dominated, depth-flat within
// noise -- asserted below. The full table is printed for
// Q4-058/Q4-059.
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
    std::cout << "qwen4exp_kv_accounting_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    std::string err;
    constexpr std::uint32_t kCtx = 81920;  // Q4-055/056 window
    constexpr std::uint32_t kDepth1 = 32704;
    constexpr std::uint32_t kDepth2 = 73664;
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
    // Engine ledger: residency.
    const std::size_t resident = model->ResidentBytes();
    std::cout << "ledger_resident_bytes=" << resident << "\n";
    Require(resident > (30ull << 30), "resident bytes > 30 GiB");
    Require(Near(load_delta_kb * 1024.0, double(resident), 0.20),
            "measured load delta within 20% of ledger ResidentBytes");
    Require(load_delta_kb > 35.0 * 1024 * 1024 &&
                load_delta_kb < 44.0 * 1024 * 1024,
            "load delta consistent with Q4-055/056 records (~39.6 GB)");
    // Config-derived theoretical KV bytes/token (full-attention layers
    // only; linear/GDN layers carry fixed state, no per-token KV).
    const auto& cfg = model->config();
    const std::uint32_t full_layers =
        cfg.num_layers / cfg.full_attention_interval;
    const std::size_t kv_theory =
        std::size_t{full_layers} * 2 /*K+V*/ * cfg.AttentionKvDim() * 2 /*half*/;
    std::cout << "config num_layers=" << cfg.num_layers
              << " full_attention_interval=" << cfg.full_attention_interval
              << " full_layers=" << full_layers
              << " num_kv_heads=" << cfg.num_kv_heads
              << " head_dim=" << cfg.head_dim
              << " kv_dim=" << cfg.AttentionKvDim()
              << " kv_theory_bytes_per_token=" << kv_theory << "\n";
    Require(full_layers == 10, "Qwen4-35B-A3B has 10 full-attention layers");
    Require(kv_theory == 20480, "theoretical KV cost is 20480 B/token");
    // Session creation in the house pattern; remember the mode so the
    // ledger is read for the same mode.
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
    // Engine ledger: session decomposition (actual session mode).
    const std::size_t sess1 = model->SessionBytes(mode, kDepth1);
    const std::size_t sess2 = model->SessionBytes(mode, kDepth2);
    const std::size_t sess_max = model->SessionBytes(mode, kCtx);
    const std::size_t demand2 = model->DemandMappedBytes(mode, kDepth2);
    const double ledger_marginal =
        double(sess2 - sess1) / double(kDepth2 - kDepth1);  // B/token
    const double ledger_fixed =
        double(sess1) - ledger_marginal * double(kDepth1);  // bytes
    std::cout << "ledger_session_bytes depth1=" << sess1
              << " depth2=" << sess2 << " max_ctx=" << sess_max
              << " demand_mapped_depth2=" << demand2
              << " ledger_marginal_bytes_per_token=" << ledger_marginal
              << " ledger_fixed_bytes=" << ledger_fixed << "\n";
    Require(sess2 > sess1, "ledger session bytes grow with depth");
    Require(Near(ledger_marginal, double(kv_theory), 0.35),
            "ledger marginal within 35% of theoretical KV B/token");
    Require(ledger_fixed > 0, "ledger fixed session component positive");
    // Depth stream: repeated tokenized unit (house pattern).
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
    std::cout << "ledger_session_bytes_native_262144="
              << model->SessionBytes(mode, 262144) << "\n";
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
    Require(create_kb > 0 && create_kb < 1024.0 * 1024,
            "session creation resident cost < 1 GiB (demand mapping: "
            "2.17 GB ledger session at max_context costs ~0.36 GB "
            "resident at create)");
    Require(demand2 <= sess2,
            "demand-mapped bytes are a part of ledger session bytes");
    Require(at_d1_kb > 3.0 * 1024 * 1024 && at_d1_kb < 9.0 * 1024 * 1024,
            "first-sync working-set step in the Q4-055/056 band "
            "(5.32/6.26 GB recorded at the two depths)");
    Require(std::fabs(at_d2_kb - at_d1_kb) <= 262144.0,
            "resident footprint depth-flat 32k->73k within 0.25 GiB "
            "(resident marginal ~0, not the ledger virtual marginal)");
    Require(mem_d2 > 40L * 1024 * 1024,
            "headroom at depth2 > 40 GiB (feeds Q4-058/059 verdicts)");
    std::cout << "qwen4exp_kv_accounting_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
