// F16-167: continuation across the F16 stack -- the continuation test
// matrix over {PLE, non-PLE} x {spec on, off} x {graph, eager}.
//
// One process is one cell, selected entirely by environment:
//   GUFO_GEMMA4_MODEL      target GGUF (PLE or non-PLE; printed, not gated)
//   GUFO_GEMMA4_MTP_MODEL  when set, speculative decoding (MTP) is on
//   GUFO_GRAPH_DECODE=1    when set at process start, graph decode is on
//
// Per cell: a session is checkpointed mid-stream through the
// component-cache ContinuationAdapter; the uninterrupted continuation
// is the reference. The checkpoint is restored into a slot poisoned by
// a different token stream, and into the original slot after it too is
// poisoned (private state arriving in pieces, as disk restores send
// it). Both restored continuations must equal the reference EXACTLY:
// greedy tokens and full per-step logits (spec off), or speculative
// cycle tokens plus drafted/accepted counts per cycle (spec on).
// Recaptured state must also equal the checkpoint byte for byte.
//
// Graph cells: the graph axis interacts with continuation BY DESIGN
// REFUSAL, and the cell proves the refusal is the designed one, loud
// and counted, with the continuation still byte-identical:
//   - Expert (MoE) targets: graph decode is construction-gated to
//     dense models (hip/executor.cpp, GraphDecodeRequested() &&
//     !HasExperts()), so no graph forward is ever offered: attempts,
//     verify attempts and fallbacks all stay zero.
//   - Dense targets: adapter sessions always carry continuation
//     hooks and fences, and Executor::Forward refuses graph capture
//     for any decode/verify step carrying hooks/fences (NoteFallback
//     "decode/verify step carries images/siblings/hooks/fences/tap",
//     printed to stderr, telemetry-counted). TryGraphForward is never
//     entered (attempts stay zero) and every decode-shaped step on
//     the restored session counts a fallback (verify steps also count
//     verify fallbacks in spec cells).
// Eager cells require zero graph attempts and zero fallbacks. A cell
// that cannot run refuses loudly: exit 77 when an env pin is absent,
// FAIL with the reason otherwise.
//
// Exits 77 without GUFO_GEMMA4_MODEL.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "continuation_adapter.hpp"
#include "engine.hpp"
#include "hip/executor.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
namespace cache = gufo::cache;
using gemma4_test::Require;

namespace {
class NullGuard final : public cache::MutationGuard {
public:
  void BeforeOverwrite(cache::ComponentId, cache::Rows,
                       cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

struct Fixture {
  cache::ResourceLedger ledger{
      cache::ResourceLimits{1ULL << 36, 1ULL << 36, 1ULL << 36, 1ULL << 36}};
  g4::ContinuationAdapter& adapter;
  gufo::hip::TransferPool& pool;

  void Settle(const std::function<cache::Completion(cache::Stream&)>& submit) {
    auto stream = pool.TryAcquire();
    Require(stream != nullptr, "no transfer stream");
    Require(submit(*stream).Wait() == cache::TransferResult::kSucceeded,
            "transfer failed");
  }

  cache::Payload Save(cache::Slot& slot, const cache::PayloadRequest& request) {
    auto pool =
        ledger.Reserve(cache::ResourceCategory::kBackingFree, request.bytes)
            .Convert();
    auto assigned = pool.ReserveBacking(request.category);
    std::shared_ptr<std::vector<std::byte>> buffer(
        new std::vector<std::byte>(request.bytes), [](auto* bytes) {
          if (hipHostUnregister(bytes->data()) != hipSuccess) {
          }
          delete bytes;
        });
    if (!buffer->empty())
      Require(hipHostRegister(buffer->data(), buffer->size(),
                              hipHostRegisterDefault) == hipSuccess,
              "host registration failed");
    Settle([&](cache::Stream& stream) {
      return request.category == cache::ResourceCategory::kPrivateState
                 ? adapter.CapturePrivate(slot, request.component, *buffer,
                                          stream)
                 : adapter.CopyRowsOut(slot, request.component, request.first,
                                       request.end, *buffer, stream);
    });
    return cache::Payload::Committed(assigned.Convert(), buffer);
  }

  void Restore(cache::Slot& slot, const cache::Checkpoint& checkpoint,
               bool pieces) {
    std::vector<cache::ComponentPosition> positions;
    for (const auto& c : checkpoint.Components())
      positions.push_back(c.position);
    adapter.BeginRestore(slot, positions);
    const auto bytes = [](const auto& payload) {
      return std::span<const std::byte>(
          *std::static_pointer_cast<const std::vector<std::byte>>(
              payload.Owner()));
    };
    for (const auto& c : checkpoint.Components()) {
      const auto id = c.descriptor.id;
      for (const auto& chunk : c.chunks)
        Settle([&](cache::Stream& stream) {
          return adapter.CopyRowsIn(slot, id, chunk.First(), chunk.End(),
                                    bytes(chunk.Storage()), stream);
        });
      if (c.tail) {
        const auto end = c.position.valid_rows;
        Settle([&](cache::Stream& stream) {
          return adapter.CopyRowsIn(slot, id,
                                    end - end % c.descriptor.rows_per_chunk,
                                    end, bytes(*c.tail), stream);
        });
      }
      if (c.private_state) {
        const auto all = bytes(*c.private_state);
        const auto half = pieces ? all.size() / 2 : 0;
        if (half)
          Settle([&](cache::Stream& stream) {
            return adapter.LoadPrivatePiece(slot, id, half, all.subspan(half),
                                            stream);
          });
        Settle([&](cache::Stream& stream) {
          return pieces ? adapter.LoadPrivatePiece(slot, id, 0, all.first(half),
                                                   stream)
                        : adapter.LoadPrivate(slot, id, all, stream);
        });
      }
    }
    Require(adapter.Validate(slot, positions), "restore did not validate");
  }

  void RequireSameState(cache::Slot& slot, const cache::Checkpoint& original,
                        const std::vector<cache::Token>& tokens) {
    auto history = cache::ExecutionHistory::Cold(
        ledger, adapter.Components(), adapter.CompatibilityIdentity());
    const auto again = history.Capture(
        {tokens, cache::InputIdentity(tokens.size()), adapter.Positions(slot),
         cache::CheckpointPurpose::kPrompt, 1},
        [&](const cache::PayloadRequest& request) {
          return Save(slot, request);
        });
    const auto bytes = [](const cache::Payload& payload) {
      return *std::static_pointer_cast<const std::vector<std::byte>>(
          payload.Owner());
    };
    const auto a = original.Components(), b = again->Components();
    Require(a.size() == b.size(), "recaptured component count differs");
    for (std::size_t i = 0; i < a.size(); ++i) {
      Require(a[i].chunks.size() == b[i].chunks.size() &&
                  bool(a[i].tail) == bool(b[i].tail) &&
                  bool(a[i].private_state) == bool(b[i].private_state),
              "recaptured component layout differs");
      for (std::size_t k = 0; k < a[i].chunks.size(); ++k)
        Require(a[i].chunks[k].First() == b[i].chunks[k].First() &&
                    bytes(a[i].chunks[k].Storage()) ==
                        bytes(b[i].chunks[k].Storage()),
                "recaptured rows differ in component " + std::to_string(i));
      if (a[i].tail)
        Require(bytes(*a[i].tail) == bytes(*b[i].tail),
                "recaptured tail differs in component " + std::to_string(i));
      if (a[i].private_state)
        Require(bytes(*a[i].private_state) == bytes(*b[i].private_state),
                "recaptured private state differs in component " +
                    std::to_string(i));
    }
  }
};

struct Continuation {
  std::vector<g4::TokenId> tokens;
  std::vector<std::vector<float>> logits;
  bool operator==(const Continuation&) const = default;
};
Continuation Greedy(g4::Session& session, int steps) {
  Continuation result;
  std::string error;
  for (int i = 0; i < steps; ++i) {
    const auto logits = session.Logits();
    result.logits.emplace_back(logits.begin(), logits.end());
    const auto token = static_cast<g4::TokenId>(
        std::ranges::max_element(logits) - logits.begin());
    result.tokens.push_back(token);
    Require(session.Evaluate(token, &error), error);
  }
  return result;
}

struct Cycles {
  std::vector<std::vector<g4::TokenId>> tokens;
  std::vector<std::uint64_t> drafted, accepted;
  bool operator==(const Cycles&) const = default;
};
Cycles Speculate(g4::Session& session, int cycles) {
  Cycles result;
  gufo::sampling::SamplerState sampler({}, {});
  std::string error;
  for (int i = 0; i < cycles; ++i) {
    const auto before = session.Statistics();
    g4::Session::DecodeResult decoded;
    Require(session.DecodeStep(16, sampler, &decoded, &error), error);
    result.tokens.push_back(decoded.tokens);
    result.drafted.push_back(session.Statistics().drafted - before.drafted);
    result.accepted.push_back(session.Statistics().accepted - before.accepted);
  }
  return result;
}

void PrintGraphStats(const char* tag, const g4::Session& session) {
  const auto& st = session.Statistics();
  std::printf(
      "MATRIX_GRAPH %s attempts=%llu captures=%llu replays=%llu "
      "fallbacks=%llu vattempts=%llu vcaptures=%llu vreplays=%llu "
      "vfallbacks=%llu\n",
      tag, (unsigned long long)st.graph_attempts,
      (unsigned long long)st.graph_captures,
      (unsigned long long)st.graph_replays,
      (unsigned long long)st.graph_fallbacks,
      (unsigned long long)st.graph_verify_attempts,
      (unsigned long long)st.graph_verify_captures,
      (unsigned long long)st.graph_verify_replays,
      (unsigned long long)st.graph_verify_fallbacks);
  std::fflush(stdout);
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  if (path == nullptr || *path == '\0') {
    std::cout << "SKIP: GUFO_GEMMA4_MODEL is not set\n";
    return 77;
  }
  const char* draft = std::getenv("GUFO_GEMMA4_MTP_MODEL");
  const bool spec = draft != nullptr && *draft != '\0';
  const char* graph_env = std::getenv("GUFO_GRAPH_DECODE");
  const bool graph = graph_env != nullptr && graph_env[0] == '1' &&
                     graph_env[1] == '\0';
  std::string error;
  g4::ModelOptions options;
  options.max_context = 4096;
  if (spec) {
    options.mtp_model_path = draft;
    options.draft_tokens = g4::rocm::kMaxDraftTokens;
    // Fixed-length chains make every draft depend on the drafter's first
    // input, the restored hidden state (continuation_test pattern).
    options.draft_policy = g4::DraftPolicy::kFixed;
  }
  auto model = g4::Model::Load(path, options, &error);
  if (model == nullptr) {
    std::cerr << "FAIL: " << error << '\n';
    return 1;
  }
  const bool ple = model->config().HasPerLayerEmbeddings();
  std::printf("MATRIX_CELL ple=%d spec=%d graph=%d model=%s\n", ple ? 1 : 0,
              spec ? 1 : 0, graph ? 1 : 0, path);
  std::fflush(stdout);
  if (spec)
    Require(model->HasMtp(), "spec cell: drafter not bound");
  return gemma4_test::Run([&] {
    g4::ContinuationAdapter adapter(model, options.max_context, {'x'});
    gufo::hip::TransferPool pool(2);
    Fixture f{.adapter = adapter, .pool = pool};
    NullGuard guard_a, guard_b;
    auto slot_a = adapter.CreateSlot(guard_a);
    auto slot_b = adapter.CreateSlot(guard_b);
    auto& a = adapter.GetSession(*slot_a);
    auto& b = adapter.GetSession(*slot_b);

    const auto prompt = model->Tokenize(
        "<bos><|turn>user\nDescribe how a lighthouse lens concentrates "
        "light, in three short sentences.<turn|>\n<|turn>model\n");
    const auto other = model->Tokenize(
        "<bos><|turn>user\nList the ingredients of a beef stew and the "
        "order they go into the pot, then explain why the onions are "
        "browned first and how long the whole dish simmers on a low "
        "heat before serving.<turn|>\n<|turn>model\n");
    Require(prompt != other, "poison prompt tokenizes identically");

    // Mid-stream capture: prompt plus the first 3 generated tokens.
    Require(a.Sync(prompt, &error), error);
    const auto prefix = Greedy(a, 3);
    std::vector<cache::Token> captured_tokens(prompt.begin(), prompt.end());
    captured_tokens.insert(captured_tokens.end(), prefix.tokens.begin(),
                           prefix.tokens.end());
    auto history = cache::ExecutionHistory::Cold(
        f.ledger, adapter.Components(), adapter.CompatibilityIdentity());
    const auto checkpoint = history.Capture(
        {captured_tokens, cache::InputIdentity(captured_tokens.size()),
         adapter.Positions(*slot_a), cache::CheckpointPurpose::kPrompt, 1},
        [&](const cache::PayloadRequest& request) {
          return f.Save(*slot_a, request);
        });

    // The uninterrupted reference continuation, then both restores must
    // reproduce it exactly.
    if (!spec) {
      const auto reference = Greedy(a, 6);
      Require(b.Sync(other, &error), error);
      (void)Greedy(b, 2);
      f.Restore(*slot_b, *checkpoint, false);
      f.RequireSameState(*slot_b, *checkpoint, captured_tokens);
      Require(b.Position() == captured_tokens.size(),
              "restored position differs (slot B)");
      Require(Greedy(b, 6) == reference,
              "continuation after restore into poisoned slot B diverges");
      Require(a.Sync(other, &error), error);
      (void)Greedy(a, 2);
      f.Restore(*slot_a, *checkpoint, true);
      f.RequireSameState(*slot_a, *checkpoint, captured_tokens);
      Require(a.Position() == captured_tokens.size(),
              "restored position differs (slot A)");
      Require(Greedy(a, 6) == reference,
              "continuation after restore into poisoned slot A diverges");
    } else {
      const auto reference = Speculate(a, 4);
      Require(reference.drafted.front() > 0,
              "spec cell: first reference cycle drafted nothing");
      Require(b.Sync(other, &error), error);
      (void)Greedy(b, 2);
      f.Restore(*slot_b, *checkpoint, false);
      f.RequireSameState(*slot_b, *checkpoint, captured_tokens);
      Require(b.Position() == captured_tokens.size(),
              "restored position differs (slot B)");
      b.BeginRequest();
      Require(Speculate(b, 4) == reference,
              "spec continuation after restore into poisoned slot B "
              "diverges");
      Require(a.Sync(other, &error), error);
      (void)Greedy(a, 2);
      f.Restore(*slot_a, *checkpoint, true);
      f.RequireSameState(*slot_a, *checkpoint, captured_tokens);
      Require(a.Position() == captured_tokens.size(),
              "restored position differs (slot A)");
      a.BeginRequest();
      Require(Speculate(a, 4) == reference,
              "spec continuation after restore into poisoned slot A "
              "diverges");
      std::cout << "spec cycles (accepted/drafted):";
      for (std::size_t i = 0; i < reference.drafted.size(); ++i)
        std::cout << ' ' << reference.accepted[i] << '/'
                  << reference.drafted[i];
      std::cout << ", identical after both restores\n";
    }

    PrintGraphStats("a", a);
    PrintGraphStats("b", b);
    const auto& sa = a.Statistics();
    const auto& sb = b.Statistics();
    if (graph) {
      // The designed graph refusal for continuation sessions (see the
      // file header): equality above already held on the eager path
      // the refusal selects; here the refusal's exact shape is gated.
      Require(sa.graph_attempts == 0 && sa.graph_verify_attempts == 0 &&
                  sb.graph_attempts == 0 && sb.graph_verify_attempts == 0,
              "graph cell: TryGraphForward was entered on a continuation "
              "session (hooks/fences must refuse it before capture)");
      if (model->config().HasExperts()) {
        Require(sa.graph_fallbacks == 0 && sa.graph_verify_fallbacks == 0 &&
                    sb.graph_fallbacks == 0 &&
                    sb.graph_verify_fallbacks == 0,
                "graph cell (expert target): construction-gated graph "
                "must offer and refuse nothing per-forward");
        std::printf("MATRIX_GRAPH_REFUSAL construction-gate experts\n");
      } else {
        Require(sb.graph_fallbacks > 0,
                "graph cell (dense target): restored session's decode "
                "steps were not loudly refused by the hooks/fences gate");
        Require(sa.graph_fallbacks > 0,
                "graph cell (dense target): reference session's decode "
                "steps were not loudly refused by the hooks/fences gate");
        if (spec)
          Require(sb.graph_verify_fallbacks > 0,
                  "graph+spec cell (dense target): verify steps were "
                  "not loudly refused by the hooks/fences gate");
        std::printf(
            "MATRIX_GRAPH_REFUSAL hooks-fences note-fallback counted\n");
      }
      std::fflush(stdout);
    } else {
      Require(sa.graph_attempts == 0 && sa.graph_verify_attempts == 0 &&
                  sb.graph_attempts == 0 && sb.graph_verify_attempts == 0 &&
                  sa.graph_fallbacks == 0 && sa.graph_verify_fallbacks == 0 &&
                  sb.graph_fallbacks == 0 && sb.graph_verify_fallbacks == 0,
              "eager cell: graph path unexpectedly engaged");
    }
    std::printf("MATRIX PASS ple=%d spec=%d graph=%d\n", ple ? 1 : 0,
                spec ? 1 : 0, graph ? 1 : 0);
    std::fflush(stdout);
  });
}
