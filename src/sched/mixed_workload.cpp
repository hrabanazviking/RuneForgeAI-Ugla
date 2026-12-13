#include "src/sched/mixed_workload.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <variant>

namespace gufo::sched {
namespace {
// FNV-1a style stream shared by the per-request state machines and
// the independent oracles. The state machine advances one step per
// token it produces; the oracle recomputes a token from scratch by
// replaying the steps, so the two paths agree only if scheduling
// never disturbed a request's state.
inline constexpr std::uint64_t kFnvOffset = 1469598103934665603ull;
inline constexpr std::uint64_t kFnvPrime = 1099511628211ull;

std::uint64_t Step(std::uint64_t state, std::uint64_t salt) {
  state ^= salt + 0x9e3779b97f4a7c15ull;
  state *= kFnvPrime;
  state ^= state >> 29;
  return state;
}
}  // namespace

std::uint64_t OracleToken(std::uint64_t request_seed, std::size_t index) {
  std::uint64_t state = kFnvOffset ^ request_seed;
  for (std::size_t i = 0; i <= index; ++i) state = Step(state, i);
  return state;
}

std::uint64_t PromptChecksum(std::size_t tokens) {
  std::uint64_t state = kFnvOffset;
  for (std::size_t i = 0; i < tokens; ++i)
    state = Step(state, i * 2654435761ull + 97);
  return state;
}

double Percentile(std::vector<double> samples, double q) {
  if (samples.empty()) return 0.0;
  std::sort(samples.begin(), samples.end());
  const double rank = std::ceil(q * static_cast<double>(samples.size()));
  const std::size_t idx =
      static_cast<std::size_t>(std::max(1.0, rank)) - 1;
  return samples[std::min(idx, samples.size() - 1)];
}

MixedWorkloadResult RunMixedWorkload(const MixedWorkloadConfig& config) {
  Policy policy({.profile = config.profile,
                 .incremental_prefill = config.chunked,
                 .unit_tokens = config.unit_tokens});
  PrefillRate rate;
  // Calibrate the estimator from the fixture's own cost constants:
  // passes of 2048 tokens priced at the model's prefill rate.
  for (int i = 0; i < 8; ++i)
    rate.Observe(2048, 2048 * config.prefill_ms_per_token);

  struct Decoder {
    std::uint64_t seed{};
    std::uint64_t state{};
    std::size_t produced{};
    std::size_t target{};
    bool due{false};
    bool started{false};
    double last_completion_ms{-1};
  };
  std::vector<Decoder> decoders;
  for (std::size_t i = 0; i < config.steady_decoders; ++i) {
    const std::uint64_t seed = 0xD1B54A32D192ED03ull * (i + 1);
    decoders.push_back({.seed = seed,
                        .state = kFnvOffset ^ seed,
                        .target = config.decode_tokens});
  }
  // The prefill request joins as a decoder once its prefill completes.
  const std::uint64_t prefill_seed = 0x94D049BB133111EBull;
  bool prefill_active = config.prefill_tokens > 0;
  bool prefill_done = !prefill_active;
  std::size_t prefill_remaining = config.prefill_tokens;
  std::size_t prefill_position = 0;
  std::uint64_t prefill_checksum = kFnvOffset;

  MixedWorkloadResult result;
  result.traces.resize(config.steady_decoders + (prefill_active ? 1 : 0));
  for (std::size_t i = 0; i < config.steady_decoders; ++i)
    result.traces[i].seed = decoders[i].seed;
  if (prefill_active) result.traces.back().seed = prefill_seed;

  double clock_ms = 0.0;
  bool arrived = !prefill_active;
  if (!arrived && config.steady_decoders == 0) {
    arrived = true;
    result.arrival_ms = 0.0;
  }
  bool last_was_decode = true;

  auto step_decoder = [&](std::size_t idx, double completion_ms) {
    Decoder& d = decoders[idx];
    d.state = Step(d.state, d.produced);
    const std::uint64_t token = d.state;
    if (token != OracleToken(d.seed, d.produced))
      ++result.byte_mismatches;
    RequestTrace& trace = result.traces[idx];
    if (idx < config.steady_decoders && arrived &&
        d.last_completion_ms >= result.arrival_ms && d.produced > 0)
      result.steady_tpot_ms.push_back(completion_ms - d.last_completion_ms);
    trace.output.push_back(token);
    trace.completion_ms.push_back(completion_ms);
    d.last_completion_ms = completion_ms;
    ++d.produced;
    d.started = true;
    d.due = false;
  };

  for (std::size_t guard = 0; guard < 1000000; ++guard) {
    const bool decoders_done =
        std::all_of(decoders.begin(), decoders.end(), [](const Decoder& d) {
          return d.produced >= d.target;
        });
    if (prefill_done && decoders_done) break;

    if (!arrived) {
      const bool warmed = std::all_of(
          decoders.begin(), decoders.end(), [&](const Decoder& d) {
            return d.produced >= config.warmup_tokens;
          });
      if (warmed) {
        arrived = true;
        result.arrival_ms = clock_ms;
      }
    }

    // Build the queues in the production scheduler's own terms.
    std::vector<PrefillingRequest> prefilling;
    if (arrived && !prefill_done)
      prefilling.push_back({.remaining_tokens = prefill_remaining,
                            .position = prefill_position});
    std::vector<DecodingRequest> decoding;
    std::vector<std::size_t> active;  // decoders index per queue entry
    for (std::size_t i = 0; i < decoders.size(); ++i)
      if (decoders[i].produced < decoders[i].target) {
        decoding.push_back(
            {.due = decoders[i].due, .started = decoders[i].started});
        active.push_back(i);
      }
    if (prefilling.empty() && decoding.empty())
      throw std::runtime_error("mixed workload stalled with no work");

    const Work work = policy.Next(
        {.prefilling = prefilling,
         .decoding = decoding,
         .after_decode = last_was_decode},
        rate);

    if (const auto* prefill = std::get_if<PrefillWork>(&work)) {
      const std::size_t tokens =
          prefill->max_tokens
              ? std::min(*prefill->max_tokens, prefill_remaining)
              : prefill_remaining;
      const std::size_t groups = std::max<std::size_t>(prefill->layer_groups, 1);
      std::size_t consumed = 0;
      for (std::size_t g = 0; g < groups && consumed < tokens; ++g) {
        const std::size_t share =
            (tokens - consumed) / (groups - g) +
            ((tokens - consumed) % (groups - g) ? 1 : 0);
        clock_ms += share * config.prefill_ms_per_token;
        for (std::size_t t = 0; t < share; ++t)
          prefill_checksum =
              Step(prefill_checksum,
                   (prefill_position + t) * 2654435761ull + 97);
        prefill_position += share;
        prefill_remaining -= share;
        consumed += share;
        // A decode round between layer groups, as the host runs it:
        // repeat the BetweenGroups step until each decoder stepped.
        if (g + 1 < groups && consumed < tokens && !decoding.empty()) {
          std::vector<bool> stepped(decoding.size(), false);
          std::size_t left = decoding.size();
          while (left > 0) {
            const auto between = policy.BetweenGroups(decoding);
            if (!between) break;
            clock_ms += config.decode_ms_per_round;
            std::size_t n = std::min(between->candidates, left);
            for (std::size_t k = 0; k < decoding.size() && n > 0; ++k)
              if (!stepped[k]) {
                stepped[k] = true;
                --left;
                --n;
                step_decoder(active[k], clock_ms);
              }
          }
        }
      }
      // Every decoder waited through this prefill unit: all are due.
      for (auto& d : decoders) d.due = true;
      last_was_decode = false;
      if (prefill_remaining == 0 && !prefill_done) {
        prefill_done = true;
        result.prefill_ttft_ms = clock_ms - result.arrival_ms;
        decoders.push_back({.seed = prefill_seed,
                            .state = kFnvOffset ^ prefill_seed,
                            .target = config.prefill_output_tokens});
      }
      continue;
    }

    const auto& decode = std::get<DecodeWork>(work);
    clock_ms += config.decode_ms_per_round;
    std::size_t stepped = 0;
    for (std::size_t k = 0;
         k < decoding.size() && stepped < decode.candidates; ++k) {
      if (decode.due_only && !decoding[k].due) continue;
      step_decoder(active[k], clock_ms);
      ++stepped;
    }
    last_was_decode = true;
  }
  result.prefill_checksum = prefill_checksum;
  result.makespan_ms = clock_ms;
  return result;
}
}  // namespace gufo::sched
