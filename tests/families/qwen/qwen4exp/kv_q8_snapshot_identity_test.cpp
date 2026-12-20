// KQ-11 gate battery: snapshot dtype identity -- a session snapshot
// attests the (K, V) KV dtype pair its rows are stored at, in BOTH
// snapshot headers (the engine SessionSnapshotHeader and the executor
// SnapshotHeader), and a restore into a session stamped with a
// different pair is REFUSED BY NAME (the error spells both pairs).
//
// The hole this closes: before KQ-11 neither header carried a dtype,
// and the only restore checks were geometry and total payload size.
// A mixed-pair swap -- a (k=q8_0, v=fp16) snapshot restored into a
// (k=fp16, v=q8_0) session -- has IDENTICAL total bytes and identical
// geometry, so it passed every check and silently reinterpreted the
// rows at the wrong format. Pure-pair mismatches were caught only
// anonymously by byte size, never by name.
//
// Fixture: like KQ-7/KQ-8/KQ-10, q8 sessions are obtained with the
// test-only restamp fixture (the probe is dark: CreateSession
// (q8_0, q8_0) stays REFUSED, no light-up). The restamp moves the
// per-layer storage stamps, which is the pair snapshot identity
// attests (Session::storage_dtype_pair): on an admitted session the
// layer stamps equal the admission pair by construction.
//
// Cases (one live load, env GUFO_QWEN4_GGUF):
//  1. q8_0-pair snapshot -> fp16 session: REFUSED BY NAME.
//  2. fp16 snapshot -> q8_0 session: REFUSED BY NAME.
//  3. (k=q8_0, v=fp16) snapshot -> (k=fp16, v=q8_0) session: REFUSED
//     BY NAME -- and the two mixed snapshots have identical total
//     bytes, the exact geometry of the silent hole.
//  4. q8_0 snapshot -> fresh q8_0 session: restore SUCCEEDS, and a
//     re-save is byte-identical to the original payload (byte-exact
//     round-trip over q8_0 rows on the governor snapshot path).
//  5. fp16 snapshot -> fp16 session: restore succeeds, byte-exact
//     re-save (regression).
// Cases 1 and 3 are additionally proven at the executor level
// (direct Executor::RestoreSnapshot on the executor payload), so both
// headers' refusal paths are exercised, not only the engine's -- the
// engine check fires first on engine-mediated restores.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {
int g_failures = 0;
long g_checks = 0;
void Check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}
bool Contains(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}
}  // namespace
namespace gufo::models::qwen4exp {
struct LoraTestAccess {
  static rocm::Session* Native(Session& s) { return s.session_.get(); }
  static rocm::Executor* ExecutorOf(Model& m) { return m.executor_.get(); }
};
}  // namespace gufo::models::qwen4exp
namespace gufo::models::qwen4exp::rocm {
struct ExecutorTestAccess {
  static void Stamp(Session& s, gufo::mem::KvDtype k, gufo::mem::KvDtype v) {
    for (auto& at : s.attention_) {
      at.kv_dtype = k;
      at.v_dtype = v;
    }
    s.mtp_.kv_dtype = k;
    s.mtp_.v_dtype = v;
  }
  static bool AllPair(const Session& s, gufo::mem::KvDtype k,
                      gufo::mem::KvDtype v) {
    for (const auto& at : s.attention_)
      if (at.kv_dtype != k || at.v_dtype != v) return false;
    return s.mtp_.kv_dtype == k && s.mtp_.v_dtype == v;
  }
};
}  // namespace gufo::models::qwen4exp::rocm
namespace {
using namespace gufo::models;
using gufo::mem::KvDtype;
using SessionPtr = std::unique_ptr<qwen4exp::Session>;

std::vector<std::uint8_t> SnapshotPayload(qwen4exp::Session& s,
                                          const char* what) {
  std::string err;
  auto snap = s.SaveSnapshot(
      &err, qwen4exp::Session::SnapshotMode::kMaterialized);
  Check(snap != nullptr, std::string(what) + ": " + err);
  if (!snap) return {};
  const auto bytes = snap->bytes();
  Check(!bytes.empty(), std::string(what) + ": payload non-empty");
  return {bytes.begin(), bytes.end()};
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: live leg skipped\n";
    return 0;
  }
  try {
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = 32768;
    std::string err;
    auto model = qwen4exp::Model::Load(path, options, &err);
    Check(model != nullptr, "Model::Load: " + err);
    if (!model) return 1;
    const auto mode = gufo::core::SessionMode::kAutoregressive;
    constexpr std::uint32_t kCtx = 4096;
    std::string serr;
    // No light-up: the pair stays refused at CreateSession.
    auto refused = model->CreateSession(mode, kCtx, KvDtype::kQ8_0,
                                        KvDtype::kQ8_0, &serr);
    Check(refused == nullptr,
          "CreateSession (q8_0, q8_0) refused while probe is dark "
          "(no light-up)");
    Check(model->ProbeKvDtypeSupport().q8_0 == false,
          "probe still reports q8_0 unsupported (no light-up)");
    auto fresh = [&](KvDtype k, KvDtype v, bool restamp,
                     const char* what) -> SessionPtr {
      auto s = model->CreateSession(mode, kCtx, KvDtype::kFp16, &serr);
      Check(s != nullptr, std::string(what) + ": " + serr);
      if (!s) return nullptr;
      if (restamp) {
        auto* native = qwen4exp::LoraTestAccess::Native(*s);
        Check(native != nullptr, std::string(what) + ": native session");
        qwen4exp::rocm::ExecutorTestAccess::Stamp(*native, k, v);
        Check(qwen4exp::rocm::ExecutorTestAccess::AllPair(*native, k, v),
              std::string(what) + ": restamped on every layer");
      }
      return s;
    };
    const auto prompt = model->Tokenize("The capital of France is");
    auto synced = [&](KvDtype k, KvDtype v, bool restamp,
                      const char* what) -> SessionPtr {
      auto s = fresh(k, v, restamp, what);
      if (!s) return nullptr;
      std::string ferr;
      Check(s->Sync(prompt, &ferr), std::string(what) + " Sync: " + ferr);
      return s;
    };
    // ---- Sources: one synced session per pair, one snapshot each.
    auto fp16_src = synced(KvDtype::kFp16, KvDtype::kFp16, false, "fp16 src");
    auto q8_src = synced(KvDtype::kQ8_0, KvDtype::kQ8_0, true, "q8 src");
    auto kq8_src = synced(KvDtype::kQ8_0, KvDtype::kFp16, true, "kq8 src");
    auto vq8_src = synced(KvDtype::kFp16, KvDtype::kQ8_0, true, "vq8 src");
    if (!fp16_src || !q8_src || !kq8_src || !vq8_src) return 1;
    const auto p_fp16 = SnapshotPayload(*fp16_src, "fp16 snapshot");
    const auto p_q8 = SnapshotPayload(*q8_src, "q8 snapshot");
    const auto p_kq8 = SnapshotPayload(*kq8_src, "kq8 snapshot");
    const auto p_vq8 = SnapshotPayload(*vq8_src, "vq8 snapshot");
    if (p_fp16.empty() || p_q8.empty() || p_kq8.empty() || p_vq8.empty())
      return 1;
    std::cout << "snapshot bytes: fp16=" << p_fp16.size()
              << " q8=" << p_q8.size() << " kq8=" << p_kq8.size()
              << " vq8=" << p_vq8.size() << '\n';
    Check(p_q8.size() < p_fp16.size(),
          "q8_0 snapshot is smaller than the fp16 snapshot (rows priced "
          "at the storage pair)");
    Check(p_kq8.size() == p_vq8.size(),
          "mixed-pair snapshots have IDENTICAL total bytes (the silent "
          "hole's geometry)");
    // ---- Case 1: q8_0 snapshot -> fp16 session, refused by name.
    {
      auto target = fresh(KvDtype::kFp16, KvDtype::kFp16, false, "case1 tgt");
      std::string rerr;
      Check(!target->RestoreSnapshot(p_q8, &rerr),
            "case 1: q8_0 snapshot into fp16 session is REFUSED");
      std::cout << "case 1 refusal: " << rerr << '\n';
      Check(Contains(rerr, "(k=q8_0, v=q8_0)"),
            "case 1: refusal names the stored pair");
      Check(Contains(rerr, "(k=fp16, v=fp16)"),
            "case 1: refusal names the target pair");
      Check(Contains(rerr, "cross-format snapshot restore refused"),
            "case 1: refusal is the cross-format refusal");
    }
    // ---- Case 2: fp16 snapshot -> q8_0 session, refused by name.
    {
      auto target = fresh(KvDtype::kQ8_0, KvDtype::kQ8_0, true, "case2 tgt");
      std::string rerr;
      Check(!target->RestoreSnapshot(p_fp16, &rerr),
            "case 2: fp16 snapshot into q8_0 session is REFUSED");
      std::cout << "case 2 refusal: " << rerr << '\n';
      Check(Contains(rerr, "(k=fp16, v=fp16)"),
            "case 2: refusal names the stored pair");
      Check(Contains(rerr, "(k=q8_0, v=q8_0)"),
            "case 2: refusal names the target pair");
    }
    // ---- Case 3: the mixed-pair swap, refused by name.
    {
      auto target = fresh(KvDtype::kFp16, KvDtype::kQ8_0, true, "case3 tgt");
      std::string rerr;
      Check(!target->RestoreSnapshot(p_kq8, &rerr),
            "case 3: (q8_0, fp16) snapshot into (fp16, q8_0) session is "
            "REFUSED");
      std::cout << "case 3 refusal: " << rerr << '\n';
      Check(Contains(rerr, "(k=q8_0, v=fp16)"),
            "case 3: refusal names the stored pair");
      Check(Contains(rerr, "(k=fp16, v=q8_0)"),
            "case 3: refusal names the target pair");
    }
    // ---- Executor level: the same refusals on the executor payload.
    {
      auto* executor = qwen4exp::LoraTestAccess::ExecutorOf(*model);
      Check(executor != nullptr, "executor reachable for direct leg");
      auto exec_payload = [&](qwen4exp::Session& s,
                              const char* what) -> std::vector<std::uint8_t> {
        auto* native = qwen4exp::LoraTestAccess::Native(s);
        const auto bytes = executor->SnapshotBytes(*native, 0);
        std::vector<std::uint8_t> payload(bytes);
        std::string eerr;
        Check(executor->SaveSnapshot(*native, 0, payload, &eerr),
              std::string(what) + ": " + eerr);
        return payload;
      };
      const auto e_q8 = exec_payload(*q8_src, "executor q8 snapshot");
      const auto e_kq8 = exec_payload(*kq8_src, "executor kq8 snapshot");
      qwen4exp::rocm::Executor::SnapshotInfo info;
      {
        auto target =
            fresh(KvDtype::kFp16, KvDtype::kFp16, false, "exec case1 tgt");
        auto* native = qwen4exp::LoraTestAccess::Native(*target);
        std::string rerr;
        Check(!executor->RestoreSnapshot(*native, e_q8, &info, &rerr),
              "executor case 1: q8_0 payload into fp16 session REFUSED");
        std::cout << "executor case 1 refusal: " << rerr << '\n';
        Check(Contains(rerr, "(k=q8_0, v=q8_0)") &&
                  Contains(rerr, "(k=fp16, v=fp16)"),
              "executor case 1: refusal names both pairs");
      }
      {
        auto target = fresh(KvDtype::kFp16, KvDtype::kQ8_0, true,
                            "exec case3 tgt");
        auto* native = qwen4exp::LoraTestAccess::Native(*target);
        std::string rerr;
        Check(!executor->RestoreSnapshot(*native, e_kq8, &info, &rerr),
              "executor case 3: (q8_0, fp16) payload into (fp16, q8_0) "
              "session REFUSED");
        std::cout << "executor case 3 refusal: " << rerr << '\n';
        Check(Contains(rerr, "(k=q8_0, v=fp16)") &&
                  Contains(rerr, "(k=fp16, v=q8_0)"),
              "executor case 3: refusal names both pairs");
      }
    }
    // ---- Case 4: q8_0 -> fresh q8_0 succeeds, byte-exact round-trip.
    {
      auto target = fresh(KvDtype::kQ8_0, KvDtype::kQ8_0, true, "case4 tgt");
      std::string rerr;
      Check(target->RestoreSnapshot(p_q8, &rerr),
            "case 4: q8_0 snapshot into fresh q8_0 session restores: " +
                rerr);
      Check(target->Position() == prompt.size(),
            "case 4: restored position is the prompt length");
      const auto again = SnapshotPayload(*target, "case 4 re-save");
      Check(again == p_q8,
            "case 4: re-saved payload is byte-identical to the original "
            "(byte-exact round-trip over q8_0 rows)");
      const auto logits = target->Logits();
      Check(!logits.empty(), "case 4: restored session has logits");
      const std::int32_t next = static_cast<std::int32_t>(
          std::max_element(logits.begin(), logits.end()) - logits.begin());
      std::string ferr;
      Check(target->Evaluate(next, &ferr),
            "case 4: restored q8_0 session decodes a step: " + ferr);
    }
    // ---- Case 5: fp16 -> fp16 succeeds (regression), byte-exact.
    {
      auto target = fresh(KvDtype::kFp16, KvDtype::kFp16, false, "case5 tgt");
      std::string rerr;
      Check(target->RestoreSnapshot(p_fp16, &rerr),
            "case 5: fp16 snapshot into fp16 session restores: " + rerr);
      const auto again = SnapshotPayload(*target, "case 5 re-save");
      Check(again == p_fp16,
            "case 5: re-saved payload is byte-identical (regression)");
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL(exception): " << e.what() << '\n';
    return 1;
  }
  std::cout << "qwen4exp_kv_q8_snapshot_identity_test: " << g_checks
            << " checks, " << g_failures << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
