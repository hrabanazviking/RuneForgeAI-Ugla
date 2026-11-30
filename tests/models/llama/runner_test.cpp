// Llama TextModelRunner (slice F5): the serve-path contract over the
// real pinned IQ2_M file.
//  * Descriptor truthfulness (per-token forward: no multi-token
//    decode claimed; prefix reuse claimed and proven below).
//  * Speculative refusal by name at load (gate part (e) verdict).
//  * Greedy generation through Prefill/SelectNext/Advance
//    reproduces F3's filed token-exact P3 row + EOS.
//  * Component-cache roundtrip: KV rows captured from one slot,
//    restored into a second slot at a shallower boundary, and the
//    continuation generates the identical row -- prefix reuse is
//    real, not just claimed.
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/cache/adapter.hpp"
#include "src/cache/ledger.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/llama/runner.hpp"

namespace {
int failures = 0;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  } else {
    std::printf("ok: %s\n", what.c_str());
  }
}
class NullGuard final : public gufo::cache::MutationGuard {
public:
  void BeforeOverwrite(gufo::cache::ComponentId, gufo::cache::Rows,
                       gufo::cache::Rows) override {}
  void BeforeRelease(gufo::cache::ComponentId, gufo::cache::Rows,
                     gufo::cache::Rows) noexcept override {}
};
}  // namespace

int main() {
  using namespace gufo;
  const char* dir = std::getenv("GUFO_LLAMA_FIXTURE_DIR");
  const std::string base = dir ? dir : "/home/volmarr/src/gufo-fixtures-models";
  const std::string path =
      base + "/SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf";
  std::string err;
  auto reader_owner = core::GgufReader::OpenFile(path, &err);
  if (!reader_owner) {
    std::printf("skip: %s\n", err.c_str());
    return 77;
  }
  std::shared_ptr<const core::GgufReader> reader(std::move(reader_owner));

  ext::TextRunnerOptions options;
  options.model_path = path;
  options.reader = reader;
  auto runner = models::llama::CreateLlamaTextRunner(options, &err);
  Expect(runner != nullptr, "runner created: " + err);
  if (!runner) return 1;

  const auto descriptor = runner->Descriptor();
  Expect(descriptor.max_context == 8192, "descriptor max_context is the file's");
  Expect(!descriptor.capabilities.multi_token_decode,
         "descriptor does not claim multi-token decode");
  Expect(!descriptor.capabilities.batched_multi_token_decode,
         "descriptor does not claim batched decode");
  Expect(descriptor.capabilities.prefix_reuse,
         "descriptor claims prefix reuse");
  Expect(descriptor.capabilities.incremental_prefill,
         "descriptor claims incremental prefill");

  // Speculative: refused by name (gate part (e)).
  {
    ext::TextRunnerOptions spec = options;
    spec.speculative.backend = ext::TextSpeculativeBackend::kMtp;
    std::string spec_err;
    auto refused = models::llama::CreateLlamaTextRunner(spec, &spec_err);
    Expect(refused == nullptr, "mtp runner refused");
    Expect(spec_err.find("unavailable") != std::string::npos &&
               spec_err.find("mtp") != std::string::npos,
           "refusal names the backend: " + spec_err);
  }

  // Component cache resources + one slot + state.
  cache::ResourceLedger ledger(cache::ResourceLimits{
      .total_bytes = std::size_t{1} << 32,
      .ram_bytes = std::size_t{1} << 32,
      .staging_bytes = std::size_t{1} << 30,
      .persistence_pinned_bytes = 0});
  auto resources = runner->CreateComponentCacheResources(ledger, 0);
  Expect(resources && resources->adapter, "cache resources built");
  if (!resources || !resources->adapter) return 1;
  NullGuard guard;
  auto slot = resources->adapter->CreateSlot(guard);
  auto state = runner->BindComponentState(*resources->adapter, *slot);
  Expect(state != nullptr, "state bound");

  // P3 (F3's filed prompt, RAW -- rule L-7).
  const std::string p3 =
      "Output a JSON object with keys \"city\" and \"country\" for the "
      "location of the Eiffel Tower. JSON:";
  const auto prompt = runner->Tokenize(p3);
  Expect(!prompt.empty(), "P3 tokenized");
  sampling::SamplingConfig greedy;
  sampling::SamplerState sampler(greedy, prompt);

  auto generate = [&](ext::TextRunnerState& st) {
    std::vector<ext::TextRunnerToken> out;
    bool stopped = false;
    for (int i = 0; i < 24 && !stopped; ++i) {
      auto step = runner->DecodeStep(st, 1, sampler);
      for (const auto& sel : step.selections) out.push_back(sel.token);
      stopped = step.stop;
    }
    return std::pair{out, stopped};
  };

  // Prefill in two chunks (incremental prefill is claimed).
  const std::size_t half = prompt.size() / 2;
  auto step1 = runner->Prefill(*state, prompt, 0, half);
  Expect(step1.consumed_tokens == half && !step1.decode_ready,
         "prefill chunk 1");
  auto step2 = runner->Prefill(*state, prompt, half, prompt.size() - half);
  Expect(step2.decode_ready, "prefill chunk 2 decode-ready");
  Expect(runner->HasDecodeFrontier(*state), "frontier after prefill");

  const auto [generated, stopped] = generate(*state);
  const std::string text = runner->Decode(generated);
  Expect(stopped, "generation stops at EOS");
  Expect(text == " {\"city\": \"Paris\", \"country\": \"France\"}",
         "P3 token-exact through the runner: '" + text + "'");

  // KV capture/restore roundtrip at a shallower boundary.
  const auto positions = resources->adapter->Positions(*slot);
  Expect(positions.size() == 1 &&
             positions[0].valid_rows == prompt.size() + generated.size(),
         "adapter positions track the frontier");
  // Capture only the prompt's rows (the boundary a later identical
  // prompt would restore).
  const std::size_t row_bytes =
      runner->ResourceClaim().per_request_state_bytes.value_or(0) / 8192;
  Expect(row_bytes > 0, "row bytes from the claim");
  std::vector<std::byte> rows(prompt.size() * row_bytes);
  auto stream = resources->stream();
  auto captured = resources->adapter->CopyRowsOut(
      *slot, positions[0].id, 0, prompt.size(), rows, *stream);
  Expect(captured.Wait() == cache::TransferResult::kSucceeded,
         "KV rows captured");

  auto slot2 = resources->adapter->CreateSlot(guard);
  auto state2 = runner->BindComponentState(*resources->adapter, *slot2);
  const std::size_t boundary = prompt.size() - 1;
  std::vector<cache::ComponentPosition> restore_positions = {
      {.id = positions[0].id, .valid_rows = boundary}};
  resources->adapter->BeginRestore(*slot2, restore_positions);
  std::vector<std::byte> head_rows(rows.begin(),
                                   rows.begin() + boundary * row_bytes);
  auto loaded = resources->adapter->CopyRowsIn(*slot2, positions[0].id, 0,
                                               boundary, head_rows, *stream);
  Expect(loaded.Wait() == cache::TransferResult::kSucceeded, "KV rows loaded");
  Expect(resources->adapter->Validate(*slot2, restore_positions),
         "restore validates");
  runner->ReconcileComponentState(*state2, boundary);
  Expect(!runner->HasDecodeFrontier(*state2),
         "restored frontier has no logits (named, not faked)");
  auto step3 = runner->Prefill(*state2, prompt, boundary, 1);
  Expect(step3.decode_ready, "continuation prefill recreates the frontier");
  sampling::SamplerState sampler2(greedy, prompt);
  std::vector<ext::TextRunnerToken> out2;
  bool stopped2 = false;
  for (int i = 0; i < 24 && !stopped2; ++i) {
    auto step = runner->DecodeStep(*state2, 1, sampler2);
    for (const auto& sel : step.selections) out2.push_back(sel.token);
    stopped2 = step.stop;
  }
  Expect(stopped2 && runner->Decode(out2) == text,
         "restored continuation generates the identical row");

  std::printf(failures ? "RUNNER TEST FAILED (%d)\n" : "RUNNER TEST PASSED\n",
              failures);
  return failures ? 1 : 0;
}
