#include "src/sched/admission_policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "src/sched/mixed_workload.hpp"

namespace gufo::sched {
namespace {
std::uint64_t SplitMix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
double Unit(std::uint64_t& s) {  // [0,1)
  return static_cast<double>(SplitMix(s) >> 11) * (1.0 / 9007199254740992.0);
}
}  // namespace

double EstimatedServiceMs(const AdmissionConfig& cfg,
                          const AdmissionRequest& r) {
  return static_cast<double>(r.prompt_tokens) * cfg.prefill_ms_per_token +
         static_cast<double>(r.output_tokens) * cfg.decode_ms_per_round;
}

double RemainingServiceMs(const AdmissionConfig& cfg,
                          const AdmissionRequest& r, bool resident) {
  const std::size_t covered =
      resident ? std::min(r.shared_prefix_tokens, r.prompt_tokens) : 0;
  return static_cast<double>(r.prompt_tokens - covered) *
             cfg.prefill_ms_per_token +
         static_cast<double>(r.output_tokens) * cfg.decode_ms_per_round;
}

AdmissionResult RunAdmission(const AdmissionConfig& cfg,
                             AdmissionPolicyKind kind,
                             const std::vector<AdmissionRequest>& requests) {
  const std::size_t n = requests.size();
  AdmissionResult out;
  out.completion_ms.assign(n, 0.0);
  out.slowdown.assign(n, 0.0);
  out.outputs.assign(n, {});
  std::vector<char> done(n, 0);
  // LRU resident prefix groups, front = most recently admitted.
  std::vector<std::uint32_t> resident;
  auto IsResident = [&](std::uint32_t g) {
    return g != 0 &&
           std::find(resident.begin(), resident.end(), g) != resident.end();
  };
  double now = 0.0;
  std::size_t remaining = n;
  while (remaining > 0) {
    // Myopic candidate set: arrived and not yet served.
    std::size_t best = n;
    double best_key = std::numeric_limits<double>::infinity();
    double best_aff = -1.0;
    bool any_waiting = false;
    double next_arrival = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
      if (done[i]) continue;
      if (requests[i].arrival_ms > now) {
        next_arrival = std::min(next_arrival, requests[i].arrival_ms);
        continue;
      }
      any_waiting = true;
      const AdmissionRequest& r = requests[i];
      const bool res = IsResident(r.prefix_group);
      double key = 0.0;
      double aff = static_cast<double>(r.shared_prefix_tokens);
      switch (kind) {
        case AdmissionPolicyKind::kFifo:
          key = r.arrival_ms;
          break;
        case AdmissionPolicyKind::kPacker:
          key = -EstimatedServiceMs(cfg, r);
          break;
        case AdmissionPolicyKind::kSjf:
          key = EstimatedServiceMs(cfg, r);
          break;
        case AdmissionPolicyKind::kSjfAffinity:
          key = RemainingServiceMs(cfg, r, res);
          break;
        case AdmissionPolicyKind::kLearnedLinear: {
          const double f[5] = {1.0, EstimatedServiceMs(cfg, r) / 1000.0,
                               -RemainingServiceMs(cfg, r, res) / 1000.0 +
                                   EstimatedServiceMs(cfg, r) / 1000.0,
                               (now - r.arrival_ms) / 1000.0,
                               static_cast<double>(r.prompt_tokens) / 1000.0};
          // f[2] = resident prefill saved, seconds (positive on a hit).
          key = 0.0;
          for (int k = 0; k < 5; ++k) key += cfg.learned_w[k] * f[k];
          break;
        }
      }
      // Deterministic order: key, then larger affinity, then index
      // (arrival order among equals).
      if (key < best_key - 1e-12 ||
          (std::abs(key - best_key) <= 1e-12 && aff > best_aff)) {
        best = i;
        best_key = key;
        best_aff = aff;
      }
    }
    if (!any_waiting) {  // idle until the next arrival
      now = next_arrival;
      continue;
    }
    const AdmissionRequest& r = requests[best];
    const bool res = IsResident(r.prefix_group);
    const double service = RemainingServiceMs(cfg, r, res);
    if (res) {
      ++out.cache_hits;
      out.prefill_ms_saved += static_cast<double>(std::min(
                                  r.shared_prefix_tokens, r.prompt_tokens)) *
                              cfg.prefill_ms_per_token;
    }
    now += service;
    done[best] = 1;
    --remaining;
    out.completion_ms[best] = now;
    const double full = EstimatedServiceMs(cfg, r);
    out.slowdown[best] = full > 0.0 ? (now - r.arrival_ms) / full : 1.0;
    out.outputs[best].reserve(r.output_tokens);
    for (std::size_t t = 0; t < r.output_tokens; ++t)
      out.outputs[best].push_back(OracleToken(r.seed, t));
    if (r.prefix_group != 0 && cfg.cache_groups > 0) {
      resident.erase(std::remove(resident.begin(), resident.end(),
                                 r.prefix_group),
                     resident.end());
      resident.insert(resident.begin(), r.prefix_group);
      if (resident.size() > cfg.cache_groups) resident.pop_back();
    }
  }
  double sc = 0.0, ss = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sc += out.completion_ms[i] - requests[i].arrival_ms;
    ss += out.slowdown[i];
  }
  if (n > 0) {
    out.mean_completion_ms = sc / static_cast<double>(n);
    out.mean_slowdown = ss / static_cast<double>(n);
  }
  return out;
}

std::vector<AdmissionRequest> MakeMixedWorkload(std::uint64_t seed,
                                                std::size_t n_requests) {
  std::uint64_t s = seed * 0xD16A2026ull + 0x8ull;
  std::vector<AdmissionRequest> v;
  v.reserve(n_requests);
  double arrival = 0.0;
  for (std::size_t i = 0; i < n_requests; ++i) {
    AdmissionRequest r;
    r.seed = 0xA000ull + seed * 1000 + i;
    r.client = i % 2;
    // Mean inter-arrival 900 ms: load high enough that order matters,
    // stated here so the fixture's pressure is checkable.
    arrival += Unit(s) * 1800.0;
    r.arrival_ms = arrival;
    const bool large = Unit(s) < 0.20;  // 80/20 bi-modal (companion)
    if (large) {
      r.prompt_tokens = 4096 + static_cast<std::size_t>(Unit(s) * 4096.0);
      r.output_tokens = 16 + static_cast<std::size_t>(Unit(s) * 48.0);
    } else {
      r.prompt_tokens = 128 + static_cast<std::size_t>(Unit(s) * 896.0);
      r.output_tokens = 8 + static_cast<std::size_t>(Unit(s) * 40.0);
    }
    // 40% of requests share one of two long system-prompt prefixes.
    if (Unit(s) < 0.40) {
      r.prefix_group = 1 + static_cast<std::uint32_t>(Unit(s) * 2.0);
      r.shared_prefix_tokens =
          std::min<std::size_t>(r.prompt_tokens - 1, 512);
    }
    v.push_back(r);
  }
  return v;
}

std::vector<AdmissionRequest> MakeFairnessWorkload(std::uint64_t seed) {
  std::uint64_t s = seed * 0xFA17ull + 0x3ull;
  std::vector<AdmissionRequest> v;
  double arrival = 0.0;
  for (int round = 0; round < 6; ++round) {
    // Client 0 (heavy): 3 long requests per round.
    for (int k = 0; k < 3; ++k) {
      AdmissionRequest r;
      r.seed = 0xB000ull + seed * 1000 + v.size();
      r.client = 0;
      arrival += 200.0 + Unit(s) * 400.0;
      r.arrival_ms = arrival;
      r.prompt_tokens = 4096 + static_cast<std::size_t>(Unit(s) * 2048.0);
      r.output_tokens = 32 + static_cast<std::size_t>(Unit(s) * 32.0);
      v.push_back(r);
    }
    // Client 1 (light): 1 short request per round.
    AdmissionRequest r;
    r.seed = 0xB000ull + seed * 1000 + v.size();
    r.client = 1;
    arrival += 200.0 + Unit(s) * 400.0;
    r.arrival_ms = arrival;
    r.prompt_tokens = 128 + static_cast<std::size_t>(Unit(s) * 256.0);
    r.output_tokens = 8 + static_cast<std::size_t>(Unit(s) * 16.0);
    v.push_back(r);
  }
  return v;
}

void TrainChallenger(std::uint64_t train_seed_first, std::size_t n_train,
                     double w_out[5]) {
  // Deterministic hill-climbing random search on TRAINING seeds:
  // start from the SJF direction (score = service), perturb, keep
  // improvements in mean AJCT. Eval seeds are disjoint (gate's job).
  std::vector<std::vector<AdmissionRequest>> train;
  for (std::size_t i = 0; i < n_train; ++i)
    train.push_back(MakeMixedWorkload(train_seed_first + i, 40));
  auto Objective = [&](const double w[5]) {
    AdmissionConfig cfg;
    for (int k = 0; k < 5; ++k) cfg.learned_w[k] = w[k];
    double total = 0.0;
    for (const auto& wl : train)
      total += RunAdmission(cfg, AdmissionPolicyKind::kLearnedLinear, wl)
                   .mean_completion_ms;
    return total / static_cast<double>(train.size());
  };
  double w[5] = {0.0, 1.0, 0.0, 0.0, 0.0};
  double best = Objective(w);
  std::uint64_t s = 0x1EA12EDull;
  for (int iter = 0; iter < 300; ++iter) {
    double cand[5];
    for (int k = 0; k < 5; ++k)
      cand[k] = w[k] + (Unit(s) * 2.0 - 1.0) * (k == 0 ? 0.25 : 0.6);
    const double obj = Objective(cand);
    if (obj < best) {
      best = obj;
      for (int k = 0; k < 5; ++k) w[k] = cand[k];
    }
  }
  for (int k = 0; k < 5; ++k) w_out[k] = w[k];
}

double JainIndex(const std::vector<double>& per_client) {
  double sum = 0.0, sq = 0.0;
  for (double x : per_client) {
    sum += x;
    sq += x * x;
  }
  if (sq <= 0.0) return 1.0;
  const double n = static_cast<double>(per_client.size());
  return (sum * sum) / (n * sq);
}
}  // namespace gufo::sched
