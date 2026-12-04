// F16-026: PLE + continuation/snapshot. A checkpoint of a PLE (per-layer
// embedding) session, captured mid-stream through the component-cache
// adapter and restored into a slot whose executor and session state were
// poisoned by a different token stream, continues byte-identically to the
// uninterrupted run.
//
// Per PLE_SPEC.md sections 7-8, ple_in is a pure function of the current
// forward's token ids and is never part of the KV cache or of any
// continuation component. This test proves no stale PLE state survives a
// restore: the target slot first syncs and generates from a different
// prompt (different token ids, different length), so any PLE scratch or
// session state it holds belongs to that other stream; after the restore
// its greedy continuation -- tokens and full logits -- must equal the
// uninterrupted reference exactly. The same poison/restore cycle is then
// run on the original slot itself, with the private state arriving in
// pieces, as disk restores send it.
//
// Requires GUFO_GEMMA4_MODEL (a PLE model; the E4B ladder rung for the
// gate); exits 77 without it, or when the model carries no PLE.
#include <algorithm>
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
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  if (path == nullptr || *path == '\0') {
    std::cout << "SKIP: GUFO_GEMMA4_MODEL is not set\n";
    return 77;
  }
  std::string error;
  g4::ModelOptions options;
  options.max_context = 4096;
  auto model = g4::Model::Load(path, options, &error);
  if (model == nullptr) {
    std::cerr << "FAIL: " << error << '\n';
    return 1;
  }
  if (!model->config().HasPerLayerEmbeddings()) {
    std::cout << "SKIP: model carries no per-layer embeddings\n";
    return 77;
  }
  return gemma4_test::Run([&] {
    g4::ContinuationAdapter adapter(model, options.max_context, {'p'});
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
    // The uninterrupted reference continuation.
    const auto reference = Greedy(a, 6);

    // Poison slot B with a different token stream, then restore into it.
    Require(b.Sync(other, &error), error);
    (void)Greedy(b, 2);
    f.Restore(*slot_b, *checkpoint, false);
    f.RequireSameState(*slot_b, *checkpoint, captured_tokens);
    Require(b.Position() == captured_tokens.size(),
            "restored position differs");
    Require(Greedy(b, 6) == reference,
            "continuation after restore into a poisoned slot diverges: "
            "stale PLE state survived the restore");

    // Poison the original slot the same way and restore into it, with the
    // private state arriving in pieces.
    Require(a.Sync(other, &error), error);
    (void)Greedy(a, 2);
    f.Restore(*slot_a, *checkpoint, true);
    f.RequireSameState(*slot_a, *checkpoint, captured_tokens);
    Require(Greedy(a, 6) == reference,
            "continuation after restore into the poisoned original slot "
            "diverges: stale PLE state survived the restore");

    std::cout << "ple_continuation: " << captured_tokens.size()
              << "-token mid-stream checkpoint of a PLE session; 6-token "
                 "continuation byte-identical after restore into a "
                 "differently-poisoned slot and into the poisoned "
                 "original\n";
  });
}
