// MC3 M3 -- bounded budget-guard proof consumer (STAGED, NOT YET RUN).
//
// Soak-SHAPED, never a soak: same engine-direct pattern as the Q4-060
// long_context_soak_test (Model::Load + Model::CreateSession in-process,
// no serve stack), but every leg is token-bounded and short. It NEVER
// Syncs a long stream and NEVER creates depth at 1M: the 1M leg is a
// creation attempt only, which the P3 guard must refuse at the door.
//
// Written against W7's design (W7_DESIGN_DRAFT.md):
//  - budget arrives ONLY from configuration: --state-budget <bytes> flag
//    (primary) or GUFO_STATE_BUDGET_BYTES env (bare decimal bytes).
//    No budget value, default, or GiB literal appears in this file.
//  - the guard is gufo::mem::PromiseCapGuard (W7 section 1.2), installed
//    before Model::Load and held until after the last session is gone
//    (W7 section 1.2 rule 5 / section 2.1 Site A).
//  - ADAPT POINT (integration wave): if M3 lands the guard under a
//    different header/name, or as ModelOptions::state_budget_bytes
//    (W7 section 2.2 Site B), adjust ONLY the include + the install
//    block in main(); the legs below do not change.
//
// Modes:
//   (default, budget configured)  guarded sequence, legs A+B+C
//   --negative                    no budget may be configured; leg D
// Exit codes: 0 = all legs passed; 2 = a leg failed (message on stdout);
//             3 = configuration error (budget in negative mode, bad
//             budget value, model env unset).
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/mem/promise_cap_guard.hpp"  // ADAPT POINT: W7 section 1.2
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {
int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error("FAIL: " + m);
}

// Parses a bare positive decimal byte count. Zero is a configuration
// error, never "uncapped" (W7 section 3: zero is not a budget).
bool ParseBudget(const std::string& text, std::size_t* out,
                 std::string* err) {
  if (text.empty()) { *err = "empty budget value"; return false; }
  std::size_t v = 0;
  for (char ch : text) {
    if (ch < '0' || ch > '9') {
      *err = "budget is not a bare decimal byte count: '" + text + "'";
      return false;
    }
    const std::size_t d = static_cast<std::size_t>(ch - '0');
    if (v > (SIZE_MAX - d) / 10) { *err = "budget overflows size_t"; return false; }
    v = v * 10 + d;
  }
  if (v == 0) { *err = "budget must be positive (0 means uncapped at the ledger)"; return false; }
  *out = v;
  return true;
}

using Session = gufo::models::qwen4exp::Session;
std::int32_t GreedyStep(Session& s) {
  const auto row = s.Logits();
  Require(row.size() == 248320, "logits row is the full vocabulary");
  return static_cast<std::int32_t>(
      std::distance(row.begin(), std::max_element(row.begin(), row.end())));
}
// Short bounded generate ONLY: count comes from launch configuration.
void GenerateBounded(Session& s, std::size_t count) {
  std::string err;
  for (std::size_t i = 0; i < count; ++i) {
    const auto token = GreedyStep(s);
    Require(s.Evaluate(token, &err), "evaluate: " + err);
  }
}
}  // namespace

int main(int argc, char** argv) {
  bool negative = false;
  std::string flag_budget;
  std::size_t prompt_tokens = 64;    // overridden by --prompt-tokens
  std::size_t gen_tokens = 16;       // overridden by --gen-tokens
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto take = [&](const char* name, std::string* dst) {
      if (i + 1 >= argc) { std::cout << "missing value for " << name << "\n"; std::exit(3); }
      *dst = argv[++i];
    };
    if (a == "--negative") negative = true;
    else if (a == "--state-budget") take("--state-budget", &flag_budget);
    else if (a == "--prompt-tokens") { std::string v; take("--prompt-tokens", &v); prompt_tokens = std::strtoul(v.c_str(), nullptr, 10); }
    else if (a == "--gen-tokens") { std::string v; take("--gen-tokens", &v); gen_tokens = std::strtoul(v.c_str(), nullptr, 10); }
    else { std::cout << "unknown argument: " << a << "\n"; return 3; }
  }
  // Hard bounds: this consumer can never become a soak by configuration.
  if (prompt_tokens == 0 || prompt_tokens > 4096 || gen_tokens == 0 || gen_tokens > 64) {
    std::cout << "CONFIG_ERROR: prompt/gen token bounds out of staged range\n";
    return 3;
  }
  // Budget resolution: flag beats env (W7 section 3 precedence).
  std::string budget_text = flag_budget;
  std::string budget_source = "--state-budget";
  if (budget_text.empty()) {
    const char* env = std::getenv("GUFO_STATE_BUDGET_BYTES");
    if (env && *env) { budget_text = env; budget_source = "GUFO_STATE_BUDGET_BYTES"; }
  }
  if (negative && !budget_text.empty()) {
    std::cout << "CONFIG_ERROR: negative leg requires NO budget configured\n";
    return 3;
  }
  if (!negative && budget_text.empty()) {
    std::cout << "CONFIG_ERROR: guarded legs require a configured budget "
                 "(--state-budget or GUFO_STATE_BUDGET_BYTES)\n";
    return 3;
  }
  std::size_t budget = 0;
  if (!budget_text.empty()) {
    std::string perr;
    if (!ParseBudget(budget_text, &budget, &perr)) {
      std::cout << "CONFIG_ERROR: " << budget_source << ": " << perr << "\n";
      return 3;
    }
  }
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) { std::cout << "CONFIG_ERROR: GUFO_QWEN4_GGUF unset\n"; return 3; }
  try {
    using namespace gufo::models;
    std::string err;
    constexpr std::uint32_t kNative = 262144;
    constexpr std::uint32_t k1M = 1048576;
    // ADAPT POINT RESOLVED at integration (Worker A2, 2026-12-21, against
    // landed main a6d1d65b): the landed carriage is Site B --
    // ModelOptions::state_budget_bytes (engine.hpp:102). Model::Load
    // installs the engine's own PromiseCapGuard from it, and
    // CreateSession's admission pre-check (engine.cpp, StateBudgetRefusal)
    // carries the W7 5.2 wording. A consumer-installed PromiseCapGuard
    // alongside the carriage would make Load refuse with kAlreadyCapped,
    // and a guard alone never reaches the CreateSession pre-check, so the
    // budget is carried by ModelOptions below instead of a local guard.
    if (!negative) {
      std::cout << "event=state_budget_guard budget_bytes=" << budget
                << " source=" << budget_source << "\n";
    }
    // Load exactly as the soak does: full 1M window, YaRN engaged.
    const auto sc_1m = qwen4exp::RopeScalingForContext(k1M, kNative);
    Require(sc_1m.has_value(), "YaRN scaling at 1M exists");
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = k1M;
    options.rope_scaling = sc_1m;
    options.prompt_lookup = true;
    if (!negative) options.state_budget_bytes = budget;  // ADAPT POINT: Site B carriage
    auto model = qwen4exp::Model::Load(path, options, &err);
    Require(model != nullptr, "Model::Load at 1M context: " + err);
    auto fresh = [&](std::uint32_t ctx, std::string* serr) {
      // ADAPT (integration, a6d1d65b): CreateSession now requires an
      // explicit KV dtype (KV-03); kFp16 is the native/default dtype the
      // staged ledger figures were pinned at.
      auto s = model->CreateSession(gufo::core::SessionMode::kSpeculative, ctx,
                                    gufo::mem::KvDtype::kFp16, serr);
      if (s != nullptr) return s;
      return model->CreateSession(gufo::core::SessionMode::kAutoregressive, ctx,
                                  gufo::mem::KvDtype::kFp16, serr);
    };
    // Ledger figures, readable before any session exists (W3 section 6).
    const std::size_t sess_native =
        model->SessionBytes(gufo::core::SessionMode::kSpeculative, kNative);
    const std::size_t sess_1m =
        model->SessionBytes(gufo::core::SessionMode::kSpeculative, k1M);
    std::cout << "ledger_session_bytes native262144=" << sess_native
              << " at1048576=" << sess_1m << "\n";
    // Short prompt stream (house capitals unit), prompt_tokens long.
    const auto unit = model->Tokenize(
        "The capital of France is Paris. The capital of Germany is "
        "Berlin. The capital of Italy is Rome. ");
    Require(!unit.empty(), "prompt unit tokenizes");
    std::vector<std::int32_t> stream;
    while (stream.size() < prompt_tokens)
      stream.insert(stream.end(), unit.begin(), unit.end());
    stream.resize(prompt_tokens);
    if (negative) {
      // LEG D: no budget configured -- behaves exactly as today.
      std::string serr;
      auto s1 = fresh(kNative, &serr);
      Require(s1 != nullptr, "LEG_D: 262k creation uncapped: " + serr);
      Require(s1->Sync(stream, &err), "LEG_D: short Sync: " + err);
      GenerateBounded(*s1, gen_tokens);
      std::cout << "LEG_D_262K_ADMITTED gen_tokens=" << gen_tokens << "\n";
      auto s2 = fresh(k1M, &serr);  // creation ONLY -- never Synced
      Require(s2 != nullptr, "LEG_D: 1M creation uncapped: " + serr);
      std::cout << "LEG_D_1M_CREATION_ADMITTED (creation only, no Sync)\n";
      s2.reset(); s1.reset();
      std::cout << "MC3_M3_PROOF_NEGATIVE_PASS checks=" << g_checks << "\n";
      return 0;
    }
    // LEG A: 262k session admitted under budget; short bounded generate.
    std::string serr;
    auto a = fresh(kNative, &serr);
    Require(a != nullptr, "LEG_A: 262k session admitted: " + serr);
    Require(a->Sync(stream, &err), "LEG_A: short Sync: " + err);
    GenerateBounded(*a, gen_tokens);
    std::cout << "LEG_A_262K_ADMITTED gen_tokens=" << gen_tokens << "\n";
    // LEG B: 1M session refused AT CREATION, in seconds, while A lives.
    const auto t0 = std::chrono::steady_clock::now();
    auto b = fresh(k1M, &serr);
    const auto t1 = std::chrono::steady_clock::now();
    const double refuse_s = std::chrono::duration<double>(t1 - t0).count();
    Require(b == nullptr, "LEG_B: 1M session must be refused under budget");
    Require(refuse_s < 30.0, "LEG_B: refusal within seconds");
    std::cout << "LEG_B_1M_REFUSED refuse_seconds=" << refuse_s
              << " error=\"" << serr << "\"\n";
    Require(serr.find("session state exceeds the configured state budget") !=
                std::string::npos,
            "LEG_B: refusal carries the W7 5.2 budget prefix");
    Require(serr.find(std::to_string(sess_1m)) != std::string::npos,
            "LEG_B: refusal names requested bytes (SessionBytes at 1M)");
    Require(serr.find(std::to_string(budget)) != std::string::npos,
            "LEG_B: refusal names the configured budget bytes");
    // G4 RESOLVED at integration: landed main emits no
    // event=state_budget_refused log line of its own (verified by grep at
    // a6d1d65b); per W7 5.2 the refusal-episode log line is the install
    // site's job (the guard header: "logging is the install site's job"),
    // so the consumer emits it here, only after the refusal and its
    // wording/numbers have been verified above.
    std::cout << "event=state_budget_refused budget_bytes=" << budget
              << " charged_bytes="
              << gufo::mem::StateLedger::Process().ChargedBytes()
              << " requested_bytes=" << sess_1m << " context=" << k1M << "\n";
    // LEG C: release A, retry within budget -- must succeed.
    a.reset();
    auto c = fresh(kNative, &serr);
    Require(c != nullptr, "LEG_C: retry after release admitted: " + serr);
    Require(c->Sync(stream, &err), "LEG_C: short Sync: " + err);
    GenerateBounded(*c, 4);
    std::cout << "LEG_C_RETRY_ADMITTED gen_tokens=4\n";
    c.reset();
    std::cout << "MC3_M3_PROOF_GUARDED_PASS checks=" << g_checks << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cout << "MC3_M3_PROOF_FAIL: " << e.what() << " checks=" << g_checks << "\n";
    return 2;
  }
}
