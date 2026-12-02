#include "src/models/llama/runner.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <optional>
#include <vector>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <utility>

#include "gufo/ext/component_cache_resources.hpp"
#include "gufo/ext/gguf_identity.hpp"
#include "gufo/ext/host_budget.hpp"
#include "gufo/ext/adapter.hpp"
#include "src/families/llama/text/tokenizer.hpp"
#include "src/models/llama/forward.hpp"
#include "src/models/llama/gpu_forward.hpp"
#include "src/models/llama/weights.hpp"

namespace gufo::models::llama {
namespace {

using namespace gufo::ext;

// One execution surface over the two forwards, the drivers' pattern
// (extension.cpp): GPU preferred, CPU as the named fallback. Both
// forwards expose the same Prefill/DecodeStep/KV-transfer surface.
struct SlotForward {
  std::unique_ptr<LlamaGpuForward> gpu;
  std::unique_ptr<LlamaForward> cpu;
  bool on_gpu = false;

  bool Prefill(std::span<const std::uint32_t> t, std::span<float> l,
               std::string* e) {
    return on_gpu ? gpu->Prefill(t, l, e) : cpu->Prefill(t, l, e);
  }
  bool DecodeStep(std::uint32_t t, std::span<float> l, std::string* e) {
    return on_gpu ? gpu->DecodeStep(t, l, e) : cpu->DecodeStep(t, l, e);
  }
  [[nodiscard]] std::uint32_t Length() const noexcept {
    return on_gpu ? gpu->Length() : cpu->Length();
  }
  void Reset() noexcept {
    if (on_gpu) gpu->Reset(); else cpu->Reset();
  }
  void SetLength(std::uint32_t n) noexcept {
    if (on_gpu) gpu->SetLength(n); else cpu->SetLength(n);
  }
  [[nodiscard]] std::size_t KvRowBytes() const noexcept {
    return on_gpu ? gpu->KvRowBytes() : cpu->KvRowBytes();
  }
  bool CopyKvRowsOut(std::uint32_t f, std::uint32_t e, std::byte* d) const {
    return on_gpu ? gpu->CopyKvRowsOut(f, e, d) : cpu->CopyKvRowsOut(f, e, d);
  }
  bool CopyKvRowsIn(std::uint32_t f, std::uint32_t e, const std::byte* s) {
    return on_gpu ? gpu->CopyKvRowsIn(f, e, s) : cpu->CopyKvRowsIn(f, e, s);
  }
};

std::unique_ptr<SlotForward> MakeSlotForward(const LlamaModelWeights& w,
                                             std::uint32_t max_context) {
  auto s = std::make_unique<SlotForward>();
  std::string gerr;
  auto gpu = std::make_unique<LlamaGpuForward>(w, max_context, &gerr);
  if (gpu->Valid()) {
    s->gpu = std::move(gpu);
    s->on_gpu = true;
    return s;
  }
  static std::once_flag once;
  std::call_once(once, [&] {
    std::fprintf(stderr,
                 "llama runner: GPU forward unavailable (%s); serve slots "
                 "use the CPU forward.\n",
                 gerr.c_str());
  });
  s->cpu = std::make_unique<LlamaForward>(w, max_context);
  return s;
}

// --- Component cache: one append-rows component, the plain KV cache ---
// Row = one token position; bytes are the family's KV transfer layout
// (per layer: K block then V block, fp32). Portable bytes: a payload
// is meaningful for exactly the artifact + geometry the adapter's
// compatibility identity names.
inline constexpr cache::ComponentId kKvRows{1};
inline constexpr cache::Rows kRowsPerChunk = 64;

class DoneSignal final : public cache::CompletionSignal {
public:
  explicit DoneSignal(cache::TransferResult r) : result_(r) {}
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return result_;
  }
private:
  cache::TransferResult result_;
};
inline cache::Completion Done(bool ok) {
  return cache::Completion(std::make_unique<DoneSignal>(
      ok ? cache::TransferResult::kSucceeded
         : cache::TransferResult::kFailed));
}
class NullStream final : public cache::Stream {
public:
  [[nodiscard]] cache::TransferResult Synchronize() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

class LlamaSlot final : public cache::Slot {
public:
  explicit LlamaSlot(std::unique_ptr<SlotForward> f)
      : forward(std::move(f)) {}
  [[nodiscard]] bool IsValid() const noexcept override {
    return forward != nullptr;
  }
  std::unique_ptr<SlotForward> forward;
  // Restore bookkeeping: BeginRestore arms it, loads fill rows into
  // the forward's cache directly, Validate checks coverage.
  bool restoring = false;
  bool restore_failed = false;
  std::size_t restore_position = 0;
  std::vector<bool> restore_have;
};

class LlamaAdapter final : public cache::Adapter {
public:
  LlamaAdapter(std::shared_ptr<const LlamaModelWeights> weights,
               std::uint32_t max_context, cache::Identity identity)
      : weights_(std::move(weights)),
        max_context_(max_context),
        identity_(std::move(identity)) {
    const auto& cfg = weights_->config;
    row_bytes_ = static_cast<std::size_t>(cfg.num_layers) *
                 cfg.num_key_value_heads * cfg.head_dim * 2 * sizeof(float);
    descriptor_ = cache::ComponentDescriptor{
        .id = kKvRows,
        .layout_version = 1,
        .kind = cache::ComponentKind::kAppendRows,
        .row_bytes = row_bytes_,
        .rows_per_chunk = kRowsPerChunk};
  }

  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = true};
  }
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return std::span(&descriptor_, 1);
  }
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return identity_;
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override {
    auto forward = MakeSlotForward(*weights_, max_context_);
    if (!forward) throw cache::ResourceExhausted();
    return std::make_unique<LlamaSlot>(std::move(forward));
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    const auto& s = dynamic_cast<const LlamaSlot&>(slot);
    return {{.id = kKvRows, .valid_rows = s.forward->Length()}};
  }
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override {
    std::vector<cache::Rows> boundaries;
    if (first >= end) return boundaries;
    constexpr cache::Rows kStep = 2048;
    for (cache::Rows at = first + kStep; at < end; at += kStep)
      boundaries.push_back(at);
    boundaries.push_back(end);
    return boundaries;
  }
  void BeginRestore(cache::Slot& slot,
                    std::span<const cache::ComponentPosition> positions)
      override {
    auto& s = dynamic_cast<LlamaSlot&>(slot);
    s.restoring = true;
    s.restore_failed = false;
    s.restore_position = 0;
    for (const auto& pos : positions) {
      if (pos.id == kKvRows) s.restore_position = pos.valid_rows;
    }
    s.restore_have.assign(s.restore_position, false);
  }
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override {
    throw std::logic_error("llama cache has no private-state component");
  }
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override {
    throw std::logic_error("llama cache has no private-state component");
  }
  [[nodiscard]] cache::Completion CopyRowsOut(
      const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
      cache::Rows end, std::span<std::byte> bytes, cache::Stream&) override {
    if (id != kKvRows) return Done(false);
    const auto& s = dynamic_cast<const LlamaSlot&>(slot);
    if (end < first || bytes.size() < (end - first) * row_bytes_)
      return Done(false);
    return Done(s.forward->CopyKvRowsOut(static_cast<std::uint32_t>(first),
                                         static_cast<std::uint32_t>(end),
                                         bytes.data()));
  }
  [[nodiscard]] cache::Completion CopyRowsIn(
      cache::Slot& slot, cache::ComponentId id, cache::Rows first,
      cache::Rows end, std::span<const std::byte> bytes,
      cache::Stream&) override {
    if (id != kKvRows) return Done(false);
    auto& s = dynamic_cast<LlamaSlot&>(slot);
    if (!s.restoring || end < first || end > s.restore_have.size() ||
        bytes.size() < (end - first) * row_bytes_)
      return Done(false);
    if (!s.forward->CopyKvRowsIn(static_cast<std::uint32_t>(first),
                                  static_cast<std::uint32_t>(end),
                                  bytes.data())) {
      s.restore_failed = true;
      return Done(false);
    }
    for (cache::Rows r = first; r < end; ++r) s.restore_have[r] = true;
    return Done(true);
  }
  [[nodiscard]] bool Validate(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& s = dynamic_cast<LlamaSlot&>(slot);
    if (!s.restoring || s.restore_failed) return false;
    std::size_t expected = 0;
    bool found = false;
    for (const auto& pos : positions) {
      if (pos.id == kKvRows) { expected = pos.valid_rows; found = true; }
    }
    if (!found || expected != s.restore_position) return false;
    if (std::find(s.restore_have.begin(), s.restore_have.end(), false) !=
        s.restore_have.end())
      return false;
    s.restoring = false;
    s.forward->SetLength(static_cast<std::uint32_t>(s.restore_position));
    return true;
  }
  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override {
    auto& s = dynamic_cast<LlamaSlot&>(slot);
    s.restoring = false;
    s.restore_failed = false;
    s.restore_position = 0;
    s.restore_have.clear();
    s.forward->Reset();
    return true;
  }

  [[nodiscard]] SlotForward& ForwardOf(cache::Slot& slot) const {
    return *dynamic_cast<LlamaSlot&>(slot).forward;
  }
  [[nodiscard]] std::size_t row_bytes() const noexcept { return row_bytes_; }

private:
  std::shared_ptr<const LlamaModelWeights> weights_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  std::size_t row_bytes_ = 0;
  cache::ComponentDescriptor descriptor_;
};

class LlamaTextRunnerState final : public TextRunnerState {
public:
  LlamaTextRunnerState(SlotForward& forward, cache::Adapter& adapter,
                       cache::Slot& slot, std::size_t vocab)
      : forward_(&forward), adapter_(&adapter), slot_(&slot) {
    logits_.assign(vocab, 0.0F);
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled_ = check;
  }
  [[nodiscard]] bool cancelled() const { return cancelled_ && cancelled_(); }
  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    has_logits_ = false;
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes =
                static_cast<std::size_t>(forward_->Length()) *
                forward_->KvRowBytes(),
            .temporary_scratch_bytes = std::nullopt};
  }
  SlotForward& forward() const { return *forward_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t p) noexcept { position_ = p; }
  [[nodiscard]] std::span<float> logits() noexcept { return logits_; }
  [[nodiscard]] std::span<const float> logits() const noexcept {
    return logits_;
  }
  [[nodiscard]] bool has_logits() const noexcept { return has_logits_; }
  void set_has_logits(bool v) noexcept { has_logits_ = v; }

private:
  SlotForward* forward_;
  cache::Adapter* adapter_;
  cache::Slot* slot_;
  CancellationCheck cancelled_;
  std::size_t position_ = 0;
  std::vector<float> logits_;
  bool has_logits_ = false;
};

LlamaTextRunnerState& RequireLlamaState(TextRunnerState& state) {
  auto* s = dynamic_cast<LlamaTextRunnerState*>(&state);
  if (!s) throw std::logic_error("text runner state is not llama");
  return *s;
}
const LlamaTextRunnerState& RequireLlamaState(const TextRunnerState& state) {
  const auto* s = dynamic_cast<const LlamaTextRunnerState*>(&state);
  if (!s) throw std::logic_error("text runner state is not llama");
  return *s;
}

class LlamaTextRunner final : public HipTextModelRunner {
public:
  LlamaTextRunner(std::shared_ptr<const core::GgufReader> reader,
                  std::shared_ptr<const LlamaModelWeights> weights,
                  std::shared_ptr<const llama_text::LlamaTokenizer> tokenizer,
                  std::uint32_t max_context, cache::Identity identity)
      : reader_(std::move(reader)),
        weights_(std::move(weights)),
        tokenizer_(std::move(tokenizer)),
        max_context_(max_context),
        identity_(std::move(identity)) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const auto& cfg = weights_->config;
    return {
        .model_id = cfg.model_name.empty() ? std::string("llama")
                                           : cfg.model_name,
        .state_abi = "llama-kv-rows-1",
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                // Chunked Prefill calls append at the frontier.
                .incremental_prefill = true,
                // SelectNext reads the frontier the last pass left;
                // Advance feeds the selected token (the default
                // DecodeStep contract).
                .final_token_advance_required = true,
                // GPT2 byte-level BPE: a token's piece is its byte
                // string; span decode is piece concatenation.
                .incremental_text_is_exact = true,
                // The F4 forward is per-token: SelectNext+Advance
                // produce one token per step. No batched or
                // multi-token decode exists in this family today.
                .multi_token_decode = false,
                .batched_multi_token_decode = false,
                // The KV component cache restores exact prefixes.
                .prefix_reuse = true,
            },
        .sampling_defaults = std::nullopt,
        .scheduling =
            TextSchedulingProfile{
                .pass_tokens = 2048,
                .max_layer_groups = 1,
                .max_yield_decode_width = 1,
            },
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    const auto& cfg = weights_->config;
    const std::size_t kv_row = static_cast<std::size_t>(cfg.num_layers) *
                               cfg.num_key_value_heads * cfg.head_dim * 2 *
                               sizeof(float);
    return {
        .resident_weights_bytes = std::nullopt,
        .state_capacity_bytes = std::nullopt,
        .per_request_state_bytes = kv_row * max_context_,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        weights_->config.vocab_size, [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              tokenizer_->Decode(
                  std::span<const std::uint32_t>(&id, 1)),
              id == tokenizer_->EosId()};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return weights_->config.vocab_size;
  }

  // The drivers' tokenization, unchanged: Encode with special-token
  // parsing; the pinned files set add_bos_token=false and no BOS is
  // added implicitly (grading stays RAW, rule L-7).
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    auto ids = tokenizer_->Encode(text, true);
    return {ids.begin(), ids.end()};
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    auto prepared = PreparePrompt(request);
    if (!prepared) return std::nullopt;
    return std::move(prepared->tokens);
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    std::vector<std::pair<std::string, std::string>> messages;
    messages.reserve(request.messages.size());
    for (const auto& m : request.messages)
      messages.emplace_back(RoleName(m.role), m.content + m.framing_suffix);
    std::string error;
    auto rendered = tokenizer_->RenderChat(messages, true, &error);
    if (rendered.empty()) return std::nullopt;
    return rendered;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    for (const auto& message : request.messages) {
      if (!message.images.empty())
        throw std::invalid_argument("llama runner does not support image "
                                    "input");
    }
    auto rendered = RenderPrompt(request);
    if (!rendered) return std::nullopt;
    auto ids = tokenizer_->Encode(*rendered, true);
    if (ids.empty()) return std::nullopt;
    return TextPreparedPrompt{{ids.begin(), ids.end()}, {}, 0};
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<std::uint32_t> ids(tokens.begin(), tokens.end());
    return tokenizer_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t) const override {
    auto resources = std::make_unique<ComponentCacheResources>();
    resources->adapter =
        std::make_unique<LlamaAdapter>(weights_, max_context_, identity_);
    resources->stream = [] { return std::make_unique<NullStream>(); };
    resources->allocate =
        [&ledger](const cache::PayloadRequest& request)
        -> cache::ComponentCaptureBuffer {
      // Full append-row chunks arrive as kBackingAssigned. The ledger's
      // Reserve() refuses that category (and kBackingMaterialized): its
      // committed form is kBackingMaterialized, reached in the pooled
      // providers by ReserveBacking + Convert(). This allocator owns no
      // backing pool, so admit chunk payloads through ReserveShared --
      // the ledger's outside-the-pool committed charge, whose category
      // after Convert() is exactly the kBackingMaterialized that
      // Payload::Committed and ValidatePayload require for a
      // kBackingAssigned request. (Without this, every capture covering
      // a full 64-row chunk threw "ledger reserve requires a nonzero
      // allocation category" and prefix reuse never happened.)
      auto reservation = std::make_shared<cache::ResourceReservation>(
          request.category == cache::ResourceCategory::kBackingAssigned
              ? ledger.ReserveShared(request.bytes)
              : ledger.Reserve(request.category, request.bytes));
      auto data = std::make_shared<std::vector<std::byte>>(request.bytes);
      const std::span<std::byte> bytes(*data);
      return {bytes,
              [reservation, data] {
                return cache::Payload::Committed(
                    reservation->Convert(),
                    std::shared_ptr<const void>(data, data->data()));
              },
              data.get()};
    };
    resources->staging = [](std::size_t size) {
      auto data = std::make_shared<std::vector<std::uint8_t>>(size);
      return cache::StagingAllocation{data, *data};
    };
    return resources;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& llama_adapter = dynamic_cast<LlamaAdapter&>(adapter);
    return std::make_unique<LlamaTextRunnerState>(
        llama_adapter.ForwardOf(slot), adapter, slot,
        weights_->config.vocab_size);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& s = RequireLlamaState(state);
    s.forward().SetLength(static_cast<std::uint32_t>(position));
    s.set_position(position);
    // A restored frontier carries KV rows but no logits: the host
    // serves a prompt that ends here from a shallower boundary
    // (HasDecodeFrontier below), and a longer prompt re-prefills
    // the tail, which recreates the frontier exactly.
    s.set_has_logits(false);
  }

  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& state) const override {
    return RequireLlamaState(state).has_logits();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& s = RequireLlamaState(state);
    if (offset != s.position())
      throw std::logic_error(
          "llama prefill offset does not match retained state");
    if (offset >= prompt.size())
      throw std::logic_error("llama prefill has no remaining input");
    if (s.forward().Length() != offset)
      throw std::logic_error("llama forward frontier disagrees with state");
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    std::vector<std::uint32_t> chunk(prompt.begin() + offset,
                                     prompt.begin() + offset + consumed);
    std::string error;
    if (!s.forward().Prefill(chunk, s.logits(), &error))
      throw std::runtime_error("llama prefill failed: " + error);
    s.set_position(offset + consumed);
    s.set_has_logits(true);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& s = RequireLlamaState(state);
    if (s.position() >= max_context_) return {.stop = true, .piece = {}};
    if (!s.has_logits())
      throw std::logic_error("llama state has no next-token frontier");
    const auto token = sampler.Sample(s.logits());
    const bool stop = s.stop_at_eos() && token == tokenizer_->EosId();
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{}
                          : tokenizer_->Decode(
                                std::span<const std::uint32_t>(&token, 1)),
            .logprobs = sampling::CollectLogprobs(s.logits(), token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = RequireLlamaState(state);
    std::string error;
    if (!s.forward().DecodeStep(token, s.logits(), &error))
      throw std::runtime_error("llama decode failed: " + error);
    s.set_position(s.position() + 1);
    s.set_has_logits(true);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireLlamaState(state).position();
  }

private:
  [[nodiscard]] static std::string RoleName(ChatRole role) {
    switch (role) {
      case ChatRole::kSystem: return "system";
      case ChatRole::kDeveloper: return "developer";
      case ChatRole::kAssistant: return "assistant";
      case ChatRole::kTool: return "tool";
      case ChatRole::kUser: return "user";
    }
    return "user";
  }

  std::shared_ptr<const core::GgufReader> reader_;
  std::shared_ptr<const LlamaModelWeights> weights_;
  std::shared_ptr<const llama_text::LlamaTokenizer> tokenizer_;
  std::uint32_t max_context_;
  cache::Identity identity_;
};

std::string_view SpeculativeBackendName(TextSpeculativeBackend backend) {
  switch (backend) {
    case TextSpeculativeBackend::kMtp: return "mtp";
    case TextSpeculativeBackend::kDFlash: return "dflash2";
    case TextSpeculativeBackend::kDSpark: return "dspark";
    case TextSpeculativeBackend::kDisabled: return "off";
  }
  return "unknown";
}

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateLlamaTextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string load_error;
    auto reader_owner =
        core::GgufReader::OpenFile(options.model_path, &load_error);
    if (!reader_owner) {
      if (error) *error = "Failed to open GGUF: " + load_error;
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(reader_owner));
  }
  if (!options.vision_model_path.empty()) {
    if (error) *error = "llama runner does not support --mmproj";
    return nullptr;
  }
  // Gate part (e)'s fixed verdict, enforced by name at load: the
  // pinned SmolLM2 artifacts carry no MTP/nextn tensors and no
  // draft model exists for them (F3 census: 218 tensors, none), so
  // no speculative backend can engage on this family. Refusing at
  // load is the honest surface -- never a silent AR fallback
  // presented as speculation (the Wave-3 lookup lesson). Prompt
  // lookup is likewise NOT wired in this runner: DecodeStep is the
  // shared one-token SelectNext/Advance path and reports zero
  // draft/lookup counters, by construction.
  if (options.speculative.backend != TextSpeculativeBackend::kDisabled) {
    if (error)
      *error = std::string("llama speculative backend '") +
               std::string(SpeculativeBackendName(options.speculative.backend)) +
               "' is unavailable for this model: the artifact carries no "
               "MTP/nextn or draft tensors (llama family gate part (e) "
               "verdict) and no draft model exists for it";
    return nullptr;
  }
  std::string load_error;
  auto weights = LlamaModelWeights::LoadFromGguf(*reader, &load_error);
  if (!weights) {
    if (error) *error = "llama weights binding refused this file: " + load_error;
    return nullptr;
  }
  auto tokenizer = llama_text::LlamaTokenizer::CreateFromGguf(*reader,
                                                              &load_error);
  if (!tokenizer) {
    if (error) *error = "llama tokenizer refused this file: " + load_error;
    return nullptr;
  }
  // M1: YaRN is a FILE fact, not a serve option -- a file carrying
  // rope.scaling yarn is served with its scaling applied from
  // metadata (rule M-1) whether or not the flag is passed; the flag
  // on a file WITHOUT scaling facts is refused by name (there is no
  // scaling to enable: SmolLM2 serves at its trained context).
  if (options.enable_yarn && weights->config.rope_scaling_type != "yarn") {
    if (error)
      *error = "llama runner: --enable-yarn requested but this file "
               "carries no rope.scaling yarn facts (nothing to enable; "
               "scaling is read from the file, never invented)";
    return nullptr;
  }
  std::uint32_t max_context = options.max_context;
  if (max_context == 0) max_context = weights->config.context_length;
  if (max_context < 2 || max_context > weights->config.context_length) {
    if (error)
      *error = "llama HTTP context exceeds the loaded model context";
    return nullptr;
  }
  // Cache identity: the state ABI + geometry + the artifact
  // fingerprint when a disk cache is configured (the qwen pattern);
  // otherwise a process identity, since the RAM cache it keys dies
  // with the process anyway.
  std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
  if (!options.disk_cache.directory.empty() && fingerprint.empty()) {
    try {
      fingerprint = core::GgufIdentityHex(*reader);
    } catch (const std::exception& e) {
      if (error)
        *error = std::string("llama disk cache fingerprinting failed: ") +
                 e.what();
      return nullptr;
    }
  }
  const auto& cfg = weights->config;
  std::string identity_text = "llama-kv-rows-1:";
  identity_text += fingerprint.empty()
                       ? "process:" + options.model_path
                       : "gguf:" + fingerprint;
  identity_text += ":layers=" + std::to_string(cfg.num_layers) +
                   ":kv_heads=" + std::to_string(cfg.num_key_value_heads) +
                   ":head_dim=" + std::to_string(cfg.head_dim) +
                   ":ctx=" + std::to_string(max_context);
  cache::Identity identity(identity_text.begin(), identity_text.end());
  return std::make_shared<LlamaTextRunner>(
      reader,
      std::shared_ptr<const LlamaModelWeights>(
          std::make_shared<LlamaModelWeights>(std::move(*weights))),
      std::shared_ptr<const llama_text::LlamaTokenizer>(std::move(tokenizer)),
      max_context, std::move(identity));
}

}  // namespace gufo::models::llama
