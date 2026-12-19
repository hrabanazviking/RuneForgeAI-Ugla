// Q4-048 gate: continuation / checkpointing on the real Heretic GGUF
// (env GUFO_QWEN4_GGUF). On the fixed set (the Q4-032 prompt):
//  * an uninterrupted greedy run with prompt-lookup serving (the
//    Q4-044 default) reproduces the Q4-032 baseline's 64 tokens,
//  * a checkpointed run generates 32 tokens, saves a materialized
//    session snapshot, destroys the session, restores the snapshot
//    payload into a fresh session and generates the remaining 32 --
//    the resumed token stream must be bit-identical to the
//    uninterrupted run (and therefore to the Q4-032 baseline).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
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
// Generates `count` greedy tokens from the session's current frontier,
// appending each through Evaluate (the Q4-032 loop).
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
    std::cout << "qwen4exp_continuation_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = 4096;
    options.prompt_lookup = true;  // Q4-044 serving default.
    std::string err;
    auto model = qwen4exp::Model::Load(path, options, &err);
    Require(model != nullptr, "Model::Load: " + err);
    const std::vector<std::int32_t> prompt = {760, 6511, 314, 9338, 369};
    Require(model->Tokenize("The capital of France is") == prompt,
            "prompt tokenizes to the Q4-032 IDs");
    auto fresh_session = [&]() {
      std::string serr;
      auto s = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                    4096, gufo::mem::KvDtype::kFp16, &serr);
      Require(s != nullptr, "CreateSession: " + serr);
      Require(s->Sync(prompt, &serr), "Sync prompt: " + serr);
      return s;
    };
    // Leg 1: uninterrupted, 64 greedy tokens.
    std::vector<std::int32_t> uninterrupted;
    {
      auto s = fresh_session();
      uninterrupted = Generate(*s, 64);
    }
    for (std::size_t i = 0; i < 64; ++i)
      Require(uninterrupted[i] ==
                  static_cast<std::int32_t>(kBaseline[i]),
              "uninterrupted token " + std::to_string(i) +
                  " matches the Q4-032 baseline");
    // Leg 2: checkpoint at 32, restore into a fresh session, resume.
    std::vector<std::uint8_t> payload;
    std::vector<std::int32_t> head;
    {
      auto s = fresh_session();
      head = Generate(*s, 32);
      auto snap = s->SaveSnapshot(&err,
                                  qwen4exp::Session::SnapshotMode::kMaterialized);
      Require(snap != nullptr, "SaveSnapshot: " + err);
      const auto bytes = snap->bytes();
      Require(!bytes.empty(), "snapshot payload is non-empty");
      payload.assign(bytes.begin(), bytes.end());
      std::cout << "snapshot_bytes=" << payload.size() << "\n";
    }  // session and snapshot destroyed; only the payload survives.
    std::vector<std::int32_t> tail;
    {
      std::string serr;
      auto s = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                    4096, gufo::mem::KvDtype::kFp16, &serr);
      Require(s != nullptr, "CreateSession (resume): " + serr);
      Require(s->RestoreSnapshot(payload, &serr),
              "RestoreSnapshot: " + serr);
      Require(s->Position() == 5 + 32, "resumed position is prompt + 32");
      tail = Generate(*s, 32);
    }
    std::vector<std::int32_t> resumed = head;
    resumed.insert(resumed.end(), tail.begin(), tail.end());
    Require(resumed.size() == 64, "resumed stream has 64 tokens");
    Require(resumed == uninterrupted,
            "resumed stream is bit-identical to the uninterrupted run");
    for (std::size_t i = 0; i < 64; ++i)
      Require(resumed[i] == static_cast<std::int32_t>(kBaseline[i]),
              "resumed token " + std::to_string(i) +
                  " matches the Q4-032 baseline");
    std::cout << "qwen4exp_continuation_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
