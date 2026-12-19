// Q4-023 gate: the ported qwen4exp_engine constructs a session on the
// bound real model. Env GUFO_QWEN4_GGUF names the REAL Heretic GGUF;
// the engine Model::Load uploads the bound weights to the device and
// CreateSession must hand back a valid session. No generation is
// claimed here: in-engine kernel gates are Q4-024..Q4-028 and the
// first graded generation is Q4-032 (see Q4-023_RECORD.md).
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {
int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error("FAIL: " + m);
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_engine_session_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = 4096;
    std::string err;
    auto model = qwen4exp::Model::Load(path, options, &err);
    Require(model != nullptr, "Model::Load: " + err);
    Require(model->VocabSize() == 248320, "vocab 248320");
    Require(model->config().hidden_size == 2048, "config hidden 2048");
    Require(model->ResidentBytes() > 30ull << 30, "resident bytes > 30 GiB");
    Require(!model->HasMtp(), "no MTP sidecar bound");
    Require(!model->HasDflash2(), "no DFlash2 drafter bound");
    const auto tokens = model->Tokenize("The capital of France is");
    Require(tokens.size() == 5, "tokenize fixed string to 5 tokens");
    Require(model->Decode(tokens) == "The capital of France is",
            "tokenize/decode round-trip");
    std::cout << "resident_bytes=" << model->ResidentBytes() << "\n";
    std::string serr;
    auto session = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                         4096, gufo::mem::KvDtype::kFp16, &serr);
    Require(session != nullptr, "CreateSession: " + serr);
    Require(session->IsValid(), "session IsValid");
    Require(session->Position() == 0, "session position 0");
    Require(session->AllocatedBytes() > 0, "session allocated bytes > 0");
    std::cout << "session_allocated_bytes=" << session->AllocatedBytes() << "\n";
    session.reset();
    std::cout << "qwen4exp_engine_session_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
