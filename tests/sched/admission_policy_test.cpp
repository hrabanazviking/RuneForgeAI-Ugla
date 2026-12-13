// Divya R8 gate: heuristic-first serve scheduling.
//
// The scheduling evaluation protocol in this slice — myopic heuristic baselines first, any learned policy admitted only on a statistically significant live-engine win — follows the claims-to-experiments method of Divya Chukkapalli's (@divya0795) *DRL Cloud Scheduling* companion (drl-cloud-scheduling-companion), whose DeepRM re-benchmark established the baseline discipline applied here.
//
// PRE-REGISTERED CRITERIA (written before the first run of this
// gate; the companion's claims ledger shape — direction and
// significance, not decimals):
//  EVAL: 20 paired seeds (100..119), 40 requests each, mixed
//  workload; TRAIN: seeds 1..8 only, disjoint from EVAL.
//  Paired t over per-seed means, df=19, two-sided 5% critical
//  value 2.093.
//  C1 (baselines separate, companion C1): SJF mean AJCT is at
//     least 10% below BOTH weak baselines (FIFO, Packer). Near-
//     identical heuristics would mean the harness, not a tie.
//  C2 (the heuristic banks): SJF-Affinity AJCT beats FIFO and
//     Packer with paired significance (t > 2.093), and its mean
//     slowdown is no worse than FIFO's.
//  C3 (affinity earns its place): SJF-Affinity saves strictly
//     more prefill than plain SJF and its mean AJCT is no worse
//     than plain SJF's.
//  C4 (fidelity): every request's output bytes are identical
//     under every policy, on every eval seed and the fairness
//     fixture. Any difference fails the gate.
//  C5 (fairness, section 2.8 fixture): under SJF-Affinity the
//     light client's mean slowdown is lower than under FIFO and
//     under Packer; Jain index over per-client mean slowdowns
//     is reported for all policies.
//  C6 (challenger protocol): the learned challenger, trained on
//     TRAIN seeds only, banks as an improvement ONLY if it beats
//     SJF-Affinity on EVAL AJCT at paired significance AND is
//     not significantly worse on slowdown. The expected bar,
//     stated in advance from the companion's corrected result
//     (REINFORCE ties a correct SJF, p = 0.64; PPO collapses
//     below it): the challenger is expected NOT to clear C6, and
//     that negative is a valid, bankable result. This gate prints
//     the verdict; it does not fail on the challenger's loss.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "src/sched/admission_policy.hpp"

using namespace gufo::sched;

static int g_failures = 0;
static void Check(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

struct Paired {
  double mean_diff;  // a - b per-seed mean of the metric
  double t;
};
static Paired PairedT(const std::vector<double>& a,
                      const std::vector<double>& b) {
  const double n = static_cast<double>(a.size());
  double mean = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) mean += a[i] - b[i];
  mean /= n;
  double var = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = (a[i] - b[i]) - mean;
    var += d * d;
  }
  var /= (n - 1.0);
  const double se = std::sqrt(var / n);
  return {mean, se > 0.0 ? mean / se : 0.0};
}

int main() {
  constexpr double kCrit = 2.093;  // t(0.975, df=19)
  AdmissionConfig cfg;
  double w[5];
  TrainChallenger(1, 8, w);
  AdmissionConfig learned_cfg = cfg;
  for (int k = 0; k < 5; ++k) learned_cfg.learned_w[k] = w[k];
  std::printf("challenger weights (trained seeds 1..8): %.3f %.3f %.3f "
              "%.3f %.3f\n", w[0], w[1], w[2], w[3], w[4]);

  const AdmissionPolicyKind kinds[5] = {
      AdmissionPolicyKind::kFifo, AdmissionPolicyKind::kPacker,
      AdmissionPolicyKind::kSjf, AdmissionPolicyKind::kSjfAffinity,
      AdmissionPolicyKind::kLearnedLinear};
  const char* names[5] = {"FIFO", "Packer", "SJF", "SJF-Affinity",
                          "LearnedLinear"};
  std::vector<double> ajct[5], slow[5];
  double saved[5] = {0, 0, 0, 0, 0};
  std::size_t hits[5] = {0, 0, 0, 0, 0};
  std::size_t byte_mismatches = 0;
  for (int s = 0; s < 20; ++s) {
    const auto wl = MakeMixedWorkload(100 + s, 40);
    std::vector<std::vector<std::uint64_t>> ref;
    for (int p = 0; p < 5; ++p) {
      const AdmissionConfig& c = p == 4 ? learned_cfg : cfg;
      AdmissionResult r = RunAdmission(c, kinds[p], wl);
      ajct[p].push_back(r.mean_completion_ms);
      slow[p].push_back(r.mean_slowdown);
      saved[p] += r.prefill_ms_saved;
      hits[p] += r.cache_hits;
      if (p == 0) ref = r.outputs;
      else if (r.outputs != ref) ++byte_mismatches;
    }
  }
  auto Mean = [](const std::vector<double>& v) {
    double t = 0.0;
    for (double x : v) t += x;
    return t / static_cast<double>(v.size());
  };
  std::printf("\nMixed workload, 20 paired eval seeds x 40 requests:\n");
  std::printf("%-14s %12s %10s %12s %8s\n", "policy", "AJCT ms",
              "slowdown", "prefill saved", "hits");
  for (int p = 0; p < 5; ++p)
    std::printf("%-14s %12.1f %10.3f %12.0f %8zu\n", names[p],
                Mean(ajct[p]), Mean(slow[p]), saved[p], hits[p]);

  Check(Mean(ajct[2]) < 0.90 * Mean(ajct[0]),
        "C1: SJF AJCT >=10% below FIFO");
  Check(Mean(ajct[2]) < 0.90 * Mean(ajct[1]),
        "C1: SJF AJCT >=10% below Packer");
  const Paired aff_fifo = PairedT(ajct[3], ajct[0]);
  const Paired aff_packer = PairedT(ajct[3], ajct[1]);
  std::printf("  SJF-Affinity vs FIFO AJCT diff %.1f ms, t=%.2f; vs "
              "Packer diff %.1f, t=%.2f\n", aff_fifo.mean_diff,
              aff_fifo.t, aff_packer.mean_diff, aff_packer.t);
  Check(aff_fifo.t < -kCrit, "C2: SJF-Affinity beats FIFO (paired)");
  Check(aff_packer.t < -kCrit, "C2: SJF-Affinity beats Packer (paired)");
  Check(Mean(slow[3]) <= Mean(slow[0]),
        "C2: SJF-Affinity slowdown no worse than FIFO");
  Check(saved[3] > saved[2], "C3: affinity saves more prefill than SJF");
  Check(Mean(ajct[3]) <= Mean(ajct[2]),
        "C3: SJF-Affinity AJCT no worse than SJF");
  Check(byte_mismatches == 0, "C4: outputs byte-identical all policies");

  // Fairness fixture (C5).
  std::printf("\nFairness fixture (heavy client 0 x18, light client 1 "
              "x6), seed 7:\n");
  const auto fw = MakeFairnessWorkload(7);
  double light_slow[5];
  std::vector<std::vector<std::uint64_t>> fref;
  std::size_t f_mismatch = 0;
  for (int p = 0; p < 5; ++p) {
    const AdmissionConfig& c = p == 4 ? learned_cfg : cfg;
    AdmissionResult r = RunAdmission(c, kinds[p], fw);
    double per_client[2] = {0.0, 0.0};
    std::size_t cnt[2] = {0, 0};
    for (std::size_t i = 0; i < fw.size(); ++i) {
      per_client[fw[i].client] += r.slowdown[i];
      ++cnt[fw[i].client];
    }
    per_client[0] /= static_cast<double>(cnt[0]);
    per_client[1] /= static_cast<double>(cnt[1]);
    light_slow[p] = per_client[1];
    const double jain = JainIndex({per_client[0], per_client[1]});
    std::printf("%-14s heavy slowdown %8.3f  light slowdown %8.3f  "
                "Jain %.4f\n", names[p], per_client[0], per_client[1],
                jain);
    if (p == 0) fref = r.outputs;
    else if (r.outputs != fref) ++f_mismatch;
  }
  Check(light_slow[3] < light_slow[0],
        "C5: light-client slowdown SJF-Affinity < FIFO");
  Check(light_slow[3] < light_slow[1],
        "C5: light-client slowdown SJF-Affinity < Packer");
  Check(f_mismatch == 0, "C4: fairness outputs byte-identical");

  // Challenger verdict (C6) — printed, not asserted (see header).
  const Paired ch_ajct = PairedT(ajct[4], ajct[3]);
  const Paired ch_slow = PairedT(slow[4], slow[3]);
  const bool challenger_wins =
      ch_ajct.t < -kCrit && ch_slow.t < kCrit;
  std::printf("\nC6 challenger verdict: LearnedLinear vs SJF-Affinity "
              "AJCT diff %.1f ms (t=%.2f), slowdown diff %.3f "
              "(t=%.2f) -> %s\n", ch_ajct.mean_diff, ch_ajct.t,
              ch_slow.mean_diff, ch_slow.t,
              challenger_wins
                  ? "CHALLENGER BEATS THE HEURISTIC at significance: "
                    "would bank as an improvement"
                  : "challenger does NOT beat the heuristic at "
                    "significance: heuristic stands (the companion's "
                    "expected bar)");

  std::printf("\n%s (%d failures)\n",
              g_failures == 0 ? "ALL CHECKS PASSED" : "CHECKS FAILED",
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
