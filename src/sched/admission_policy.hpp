#ifndef GUFO_SCHED_ADMISSION_POLICY_HPP_
#define GUFO_SCHED_ADMISSION_POLICY_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gufo::sched {
// Divya R8: Heuristic-first serve scheduling; learned scheduling only
// against that baseline [single-node].
//
// The scheduling evaluation protocol in this slice — myopic heuristic baselines first, any learned policy admitted only on a statistically significant live-engine win — follows the claims-to-experiments method of Divya Chukkapalli's (@divya0795) *DRL Cloud Scheduling* companion (drl-cloud-scheduling-companion), whose DeepRM re-benchmark established the baseline discipline applied here.
//
// Original inventor systems credited as well: continuous batching is
// Orca's design (Yu et al., OSDI 2022), productised by vLLM;
// shortest-job-first is the classic flow-time-optimal myopic rule;
// the learned challenger follows DeepRM (Mao et al., HotNets 2016),
// the system the companion re-benchmarked. Divya credit does not
// replace inventor credit, and never claims Divya wrote or endorsed
// Ugla code.
//
// What already exists on this base (verified by inspection, stated
// plainly so this slice covers only the uncovered part):
//  * The production sched::Policy (policy.hpp) chooses the next work
//    UNIT among already-admitted resident requests (prefill chunk vs
//    decode round, Sarathi-style layer-group splitting). It holds no
//    request state and has no admission ordering: WorkQueues arrives
//    "in its service order", decided by the caller.
//  * R4 (mixed_workload.hpp, on this base) gates that Policy on a
//    mixed workload for per-class latency. It does not order
//    admissions and compares no admission policies.
//  * F16-171 measured the consequence on the real serve: short-stream
//    TTFT inflation 4.67x under a long stream, with the starvation
//    located AT ADMISSION ("this serve serializes sessions"),
//    and filed a scheduling-slice recommendation from that evidence.
// What none of those covers, and what this slice builds: the
// ADMISSION layer that decides service order for arriving requests —
// a correctly myopic SJF-class policy with cache-affinity ordering
// (the single-node shadow of prefix-aware routing, study section
// 2.13: admit the request whose prefix is resident first), fully
// instrumented, gated against the companion's weak baselines (FIFO
// and a Packer-class largest-first packing order) on the section 2.8
// mixed-workload and fairness fixtures, with outputs byte-identical
// under every policy. A learned challenger is admitted to the same
// gate only under the companion's protocol (below).
//
// Model: a deterministic discrete-event admission simulation. One
// server admits waiting requests one at a time (the F16-171 serve
// serialises sessions; continuous batching inside an admitted
// request's execution is R4/the production Policy's ground, not
// re-modelled here). A policy sees ONLY arrived, waiting requests
// (myopic, the companion's claim C1 discipline: baselines that see
// the future invalidate the comparison). Service time of a request:
//   prefill_ms = (prompt_tokens - resident_prefix_tokens) *
//                kPrefillMsPerToken        [affinity hit skips prefill]
//   decode_ms  = output_tokens * kDecodeMsPerRound
// with the R4 cost constants, sourced there from the campaign record:
// prefill 1676.84 tok/s (F16-006 census, cross-checked by F16-012),
// decode 54 tok/s midpoint (F16-012). The prefix cache is modelled
// as a resident set of shared-prefix groups with a fixed capacity in
// distinct groups, LRU-evicted (R1's baseline policy class); a
// request whose group is resident at admission pays no prefill for
// its shared prefix. This is an admission-order model, labelled as
// such everywhere: it prices ORDER, it is not a token-level engine
// simulation, and per the companion's sim-to-real finding (gains
// inflate 1.7x-3.4x in simulation) its numbers are gate evidence
// for the ordering, not a live-engine speed claim.
//
// Fidelity: each request's output tokens come from OracleToken
// (mixed_workload.hpp), a per-request state machine advanced only by
// that request's own decode steps, so the produced bytes cannot
// depend on service order; the gate asserts byte-identity of every
// request's output across all policies.

enum class AdmissionPolicyKind {
  kFifo,             // arrival order (weak baseline, companion)
  kPacker,           // largest estimated service first (Packer-class
                     // weak baseline: packs big jobs first)
  kSjf,              // shortest estimated service first, myopic
  kSjfAffinity,      // SJF on REMAINING service (service minus the
                     // prefill the resident prefix already covers),
                     // ties broken by larger resident prefix: the
                     // heuristic this slice banks
  kLearnedLinear,    // challenger: learned linear score (see below)
};

struct AdmissionRequest {
  std::uint64_t seed{};  // output oracle seed
  std::size_t client{0};
  double arrival_ms{0.0};
  std::size_t prompt_tokens{0};
  std::size_t output_tokens{0};
  // Tokens of this request's prompt covered by its shared prefix
  // group (0 = no shared prefix). If the group is resident at
  // admission, these tokens cost no prefill.
  std::size_t shared_prefix_tokens{0};
  std::uint32_t prefix_group{0};  // 0 = no group
};

struct AdmissionConfig {
  double prefill_ms_per_token{0.596405};   // 1000/1676.84, F16-006
  double decode_ms_per_round{18.518519};   // 1000/54, F16-012 mid
  std::size_t cache_groups{4};  // resident prefix groups (LRU)
  // Learned challenger weights over features
  // [1, service_ms/1000, -resident_ms/1000, wait_ms/1000,
  //  prompt_tokens/1000]; the policy picks the SMALLEST score.
  // Zero weights = untrained (never gated); TrainChallenger fills it.
  double learned_w[5]{0.0, 0.0, 0.0, 0.0, 0.0};
};

struct AdmissionResult {
  std::vector<double> completion_ms;   // per request: completion time
  std::vector<double> slowdown;        // completion-arrival / service
                                       // (service at full prefill cost)
  std::vector<std::vector<std::uint64_t>> outputs;  // per request
  double mean_completion_ms{0.0};      // AJCT analogue (from arrival)
  double mean_slowdown{0.0};
  std::size_t cache_hits{0};           // admissions with resident group
  double prefill_ms_saved{0.0};        // affinity prefill not recomputed
};

// Estimated full service (no affinity credit), ms.
double EstimatedServiceMs(const AdmissionConfig& cfg,
                          const AdmissionRequest& r);
// Service remaining if admitted now: full service minus the prefill
// the resident prefix covers when `resident` is true.
double RemainingServiceMs(const AdmissionConfig& cfg,
                          const AdmissionRequest& r, bool resident);

// Runs one workload instance to completion under one policy.
AdmissionResult RunAdmission(const AdmissionConfig& cfg,
                             AdmissionPolicyKind kind,
                             const std::vector<AdmissionRequest>& requests);

// Deterministic workload generators (splitmix64 streams; the same
// seed yields the same instance for every policy = paired design).
// Mixed lengths: 80% short / 20% long (the companion's bi-modal
// DeepRM-native shape), two shared-prefix groups among the prompts.
std::vector<AdmissionRequest> MakeMixedWorkload(std::uint64_t seed,
                                                std::size_t n_requests);
// Fairness fixture: client 0 issues many long requests, client 1 few
// short ones, interleaved arrivals (section 2.8 fairness shape).
std::vector<AdmissionRequest> MakeFairnessWorkload(std::uint64_t seed);

// Trains the challenger on TRAINING seeds only (hill-climbing random
// search on mean AJCT over the training instances, deterministic):
// returns weights for AdmissionConfig::learned_w. The gate evaluates
// the trained challenger on disjoint EVALUATION seeds.
void TrainChallenger(std::uint64_t train_seed_first,
                     std::size_t n_train, double w_out[5]);

// Jain fairness index over per-client mean slowdowns.
double JainIndex(const std::vector<double>& per_client);

}  // namespace gufo::sched
#endif
