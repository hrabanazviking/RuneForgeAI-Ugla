#ifndef GUFO_SERVER_TEXT_GENERATION_SCHEDULER_HPP_
#define GUFO_SERVER_TEXT_GENERATION_SCHEDULER_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/cli/serve/kv_scheduler_wiring.hpp"
#include "src/cli/serve/text_generation_backend.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/mem/pressure_contract.hpp"
#include "src/sched/policy.hpp"

namespace gufo::server {

enum class TextRequestPhase : std::uint8_t {
  kQueued,
  kAdmitted,
  kPrefilling,
  kDecodeReady,
  kDecoding,
  kTerminal,
};

inline constexpr std::size_t kDefaultMaxOutputBytes =
    static_cast<std::size_t>(1024) * 1024;
inline constexpr std::size_t kDefaultMaxBufferedOutputBytes =
    static_cast<std::size_t>(64) * 1024;
inline constexpr std::size_t kDefaultMaxBufferedOutputBytesTotal =
    static_cast<std::size_t>(256) * 1024;

struct TextSchedulerPolicy {
  /// Internal cadence; idle monitoring performs no work during inference.
  std::chrono::milliseconds device_probe_interval{std::chrono::seconds(5)};
  /// Internal bound after which a still-queued stream reports its start, so
  /// transports can keep the connection alive while it waits.
  std::chrono::milliseconds stream_start_delay{std::chrono::seconds(5)};
  std::size_t max_pending_requests{16};
  std::size_t max_pending_requests_per_client{4};
  std::size_t max_output_bytes_per_request{kDefaultMaxOutputBytes};
  std::size_t max_buffered_output_bytes_per_request{
      kDefaultMaxBufferedOutputBytes};
  std::size_t max_buffered_output_bytes_total{
      kDefaultMaxBufferedOutputBytesTotal};
  std::chrono::milliseconds request_timeout{0};
  /// A scheduler that has work but starts no work unit and completes no
  /// pending capture for this long is reported as a lost device. Zero
  /// disables it.
  std::chrono::milliseconds stall_timeout{0};
  /// Longest time a decoding request may stay paused for shared session
  /// state (#715) before the pause escalates (MC4 bounded pause-wait):
  /// the request's claim is retried once more -- ExtendState already
  /// reclaims idle sessions' state, lossless tail-trimming mapped tails
  /// and dropping idle frontiers cheapest-first -- and when the claim
  /// still does not fit, the youngest paused request is shed retryably
  /// (PreemptForState's kMemoryPressure shape), never a silent unbounded
  /// wait. When the retry does fit, the request resumes and the
  /// escalation is logged with action=reclaimed instead. A paused mid-decode request has no checkpoint to trim to
  /// (checkpoints publish only at lease Commit/Cancel), so no
  /// victim-checkpoint-trim exists in this escalation. Zero disables
  /// the bound: a pause then ends only by resume, by the request's own
  /// deadline/cancellation, or by the all-paused preemption in Run.
  std::chrono::milliseconds memory_pause_max_wait{0};
  bool log_progress{false};
  /// Internal prompt granularity of the scheduling policy
  /// (sched::kPrefillUnitTokens); tests shrink it to keep prompts small.
  std::size_t prefill_unit_tokens{sched::kPrefillUnitTokens};
  /// How often an idle scheduler lets the pool return memory only running
  /// work holds (TextRunnerPool::Idle): a /proc/meminfo read when nothing is
  /// held.
  std::chrono::milliseconds idle_interval{std::chrono::seconds(1)};
  /// A restore that would stop running decoders longer than this, and longer
  /// than `restore_beside_rounds` of their decode rounds, copies beside them
  /// instead (RunBesideDecoders). Shorter ones run inline: a worker hands them
  /// back only after the current decode round, so a restore shorter than a
  /// round would wait longer for it than it stops the decoders. A 224 MB
  /// DeepSeek restore beside its decode rounds raised that request's TTFT
  /// from 0.10 to 0.15 s and shortened no pause.
  std::chrono::microseconds restore_beside_decoders_after{
      std::chrono::milliseconds(10)};
  double restore_beside_rounds{1.0};
  /// M4 pressure governor (MC4R-C2 wiring, W14 section 2c): refresh
  /// cadence for the governor constructed when -- and only when -- the
  /// runner pool's memory budget knob is configured. Placed at the END
  /// of this struct to stay textually disjoint from
  /// memory_pause_max_wait (W13's field, above). Default 250 ms per
  /// the W8 joint design section 7 / Gate 0 ruling 3.
  std::chrono::milliseconds pressure_governor_refresh_interval{
      std::chrono::milliseconds(250)};
  /// KV-08 governor wiring (W19 section KV-08): when a snapshot
  /// provider is injected, the scheduler consumes the governor
  /// publication at the turn head, publishes it to the runner pool
  /// (KV-03's admission seam) and runs fixed-step KV sheds under the
  /// one-slot discipline. Null (the default) = no governor configured:
  /// no shedder runs, no new log lines -- today's behaviour bit-for-bit.
  std::shared_ptr<GovernorSnapshotProvider> kv_snapshot_provider;
  mem::MemoryGovernorConfig kv_governor_config;
};

/// Bounded pause-wait decision (MC4): true when a request paused since
/// `wait_start` has waited at least `bound` at `now`. A zero bound
/// disables the bound (always false: an unbounded wait is the
/// pre-governor behaviour). `wait_start` is the request's FIRST pause:
/// the scheduler never resets it while the request stays paused, so
/// the wait accumulates across failed re-extensions. Pure and clock-
/// free -- the scheduler has no fake-clock seam -- so the decision is
/// unit-testable from scripted time points (W16 contract test).
inline bool StateWaitBoundExceeded(
    std::chrono::steady_clock::time_point wait_start,
    std::chrono::steady_clock::time_point now,
    std::chrono::milliseconds bound) noexcept {
  return bound.count() > 0 && now - wait_start >= bound;
}

/// Single-owner scheduler for opaque text-model runner states.
///
/// Submitters never execute model code. One scheduler thread owns admission,
/// runner leases, prefill/decode work units, cancellation, and reclamation.
class TextGenerationScheduler {
public:
  using Clock = std::chrono::steady_clock;
  using Result = TextGenerationBackend::Result;
  using CancellationCheck = TextGenerationBackend::CancellationCheck;
  using TokenCallback = TextGenerationBackend::TokenCallback;
  using ProgressCallback = TextGenerationBackend::ProgressCallback;
  using StartCallback = TextGenerationBackend::StartCallback;
  using SessionState = TextGenerationBackend::SessionState;

  struct RequestMetadata {
    std::string client_id{"anonymous"};
    std::optional<Clock::time_point> deadline;
    Clock::time_point request_start{Clock::now()};
    std::shared_ptr<const TextPromptContext> prompt_context;
    bool cache_prompt{true};
    /// False keeps this request's checkpoints out of the disk cache.
    bool cache_persist{true};
    std::size_t cache_prefix_tokens{0};
    /// Token count of the prompt's leading system segment ONLY (KV-04),
    /// from prompt construction (TextPreparedPrompt). Zero when no
    /// system segment is separable -- the pin stamp is then zero, never
    /// the cache prefix and never the whole prompt.
    std::size_t system_prompt_tokens{0};
    bool stop_at_eos{true};
    std::vector<std::string> stop_sequences;
    bool return_progress{false};
    /// A chat template rendered the prompt, trimming whitespace from the
    /// edges of message content.
    bool chat_template{false};
    /// What the rendered chat left open, which `--trace` records for the
    /// output parser; absent for raw completions.
    std::optional<TextGenerationBackend::InitialOutputState>
        initial_output_state;
  };

  class Request {
  public:
    Request();
    ~Request();

    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
    Request(Request&&) noexcept;
    Request& operator=(Request&&) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] std::uint64_t id() const noexcept;
    [[nodiscard]] TextRequestPhase phase() const noexcept;

    /// Consumes queued output pieces on the calling thread and waits for the
    /// scheduler-owned request to become terminal. Streaming requests report
    /// only the latest prompt progress, always before their first piece.
    /// Their start is reported once at admission, or after
    /// `stream_start_delay` in the queue, before progress and pieces.
    Result Wait(const TokenCallback& on_token = {},
                const ProgressCallback& on_progress = {},
                const StartCallback& on_start = {});
    void Cancel() noexcept;

  private:
    friend class TextGenerationScheduler;
#ifdef GUFO_CACHE_TESTING
    // The fixture pauses the scheduler before observing its capture future.
    friend bool SnapshotPendingForTesting(const Request& request);
#endif
    struct Impl;

    explicit Request(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
  };

  explicit TextGenerationScheduler(std::shared_ptr<TextRunnerPool> runner_pool,
                                   TextSchedulerPolicy scheduler_policy = {});
  ~TextGenerationScheduler();

  TextGenerationScheduler(const TextGenerationScheduler&) = delete;
  TextGenerationScheduler& operator=(const TextGenerationScheduler&) = delete;
  TextGenerationScheduler(TextGenerationScheduler&&) = delete;
  TextGenerationScheduler& operator=(TextGenerationScheduler&&) = delete;

  [[nodiscard]] const TextModelRunner& runner() const noexcept;
  [[nodiscard]] std::size_t capacity() const noexcept;
  /// Set once a failed work unit finds the runner's device unusable; later
  /// submissions and failures report TextGenerationErrorCode::kDeviceLost.
  [[nodiscard]] bool device_lost() const noexcept;
  /// M4 pressure governor (MC4R-C2 wiring, W14 section 2b): the last
  /// published pressure rung. Atomic load only -- safe from any thread
  /// (Submit / metrics); never triggers a refresh. kNormal when no
  /// governor is configured (budget knob unset).
  [[nodiscard]] mem::PressureRung pressure_rung() const noexcept;
  /// The governor's rung publication, available after EVERY evaluation
  /// (not just transitions): rung, usage fraction of T, entry and
  /// evaluation stamps, snapshot sequence. A default publication
  /// (kNormal, sequence 0) when no governor is configured.
  [[nodiscard]] mem::RungPublication pressure_publication() const;
  /// One entry per session; admitted requests hold one until terminal.
  [[nodiscard]] std::vector<SessionState> SessionStates() const;
  [[nodiscard]] std::size_t buffered_output_bytes() const noexcept;
  [[nodiscard]] std::size_t max_buffered_output_bytes() const noexcept;

  struct PromptAdmissionBudget {
    std::size_t budget_bytes{0};
    std::size_t used_bytes{0};
    std::size_t available_bytes{0};
  };
  /// Null when the runner does not publish prompt-state admission inputs.
  [[nodiscard]] std::optional<PromptAdmissionBudget>
  PromptAdmissionBudgetSnapshot() const;
  /// Null unless sessions share their demand-mapped state (#715).
  [[nodiscard]] std::optional<TextGenerationBackend::SharedState>
  SharedStateSnapshot() const;

  [[nodiscard]] Request Submit(std::vector<TextRunnerToken> prompt,
                               std::size_t max_tokens,
                               const sampling::SamplingConfig& sampling,
                               const CancellationCheck& is_cancelled = {},
                               bool publish_token_pieces = false);

  [[nodiscard]] Request Submit(std::vector<TextRunnerToken> prompt,
                               std::size_t max_tokens,
                               const sampling::SamplingConfig& sampling,
                               const CancellationCheck& is_cancelled,
                               bool publish_token_pieces,
                               RequestMetadata metadata);

  [[nodiscard]] Request Submit(std::vector<TextRunnerToken> prompt,
                               std::size_t max_tokens, float temperature,
                               const CancellationCheck& is_cancelled = {},
                               bool publish_token_pieces = false);

  [[nodiscard]] Request Submit(std::vector<TextRunnerToken> prompt,
                               std::size_t max_tokens, float temperature,
                               const CancellationCheck& is_cancelled,
                               bool publish_token_pieces,
                               RequestMetadata metadata);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

using TextRequestMetadata = TextGenerationScheduler::RequestMetadata;

}  // namespace gufo::server

#endif  // GUFO_SERVER_TEXT_GENERATION_SCHEDULER_HPP_
