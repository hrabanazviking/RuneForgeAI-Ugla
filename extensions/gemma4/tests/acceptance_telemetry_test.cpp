// F16-111: acceptance telemetry in serve — the F16-102 per-request
// draft/accept counters, aggregated per request class in
// Session::Statistics. Loads the target named by GUFO_GEMMA4_MODEL
// with the drafter named by GUFO_GEMMA4_MTP_MODEL and asserts:
//   (a) after greedy decode steps, the mtp backend class and the
//       greedy sampling class both carry drafted > 0;
//   (b) after sampled decode steps on the same session, the sampled
//       class carries requests > 0 and drafted > 0;
//   (c) the class partitions are exact: mtp + lookup drafted and
//       accepted equal the session totals, and greedy + sampled
//       drafted and accepted equal the same totals;
//   (d) the mtp class request count equals the F16-102
//       draft_requests counter it aggregates.
// Prints one ACCEPTANCE line per class in the serve-log format.
// Exits 77 (ctest skip) without GUFO_GEMMA4_MODEL / GUFO_GEMMA4_MTP_MODEL.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "engine.hpp"

namespace g4 = gufo::models::gemma4;

namespace {
int Fail(const char* what, const std::string& detail) {
  std::fprintf(stderr, "FAIL: %s: %s\n", what, detail.c_str());
  return 1;
}

bool RunSteps(g4::Session* session, gufo::sampling::SamplerState* sampler,
              std::string* error) {
  std::size_t generated = 0;
  for (int i = 0; i < 16 && generated < 64; ++i) {
    g4::Session::DecodeResult step;
    if (!session->DecodeStep(8, *sampler, &step, error, false)) return false;
    generated += step.tokens.size();
    if (step.stop) break;
  }
  return true;
}
}  // namespace

int main() {
  const char* target_path = std::getenv("GUFO_GEMMA4_MODEL");
  const char* mtp_path = std::getenv("GUFO_GEMMA4_MTP_MODEL");
  if (!target_path || !*target_path || !mtp_path || !*mtp_path) return 77;

  g4::ModelOptions options;
  options.max_context = 4096;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  options.mtp_model_path = mtp_path;

  std::string error;
  auto model = g4::Model::Load(target_path, options, &error);
  if (!model) return Fail("load with drafter", error);
  if (!model->HasMtp()) return Fail("HasMtp", "drafter not bound");

  auto session = model->CreateSession(0, &error);
  if (!session) return Fail("session", error);
  const std::vector<g4::TokenId> prompt = {2, 651, 6037, 235248,
                                           108, 10747, 5646, 2134};
  if (!session->Sync(prompt, &error)) return Fail("prefill", error);
  std::vector<gufo::sampling::TokenId> history(prompt.begin(), prompt.end());

  // Phase 1: greedy steps.
  gufo::sampling::SamplingConfig greedy_config;  // temperature 0 = greedy
  gufo::sampling::SamplerState greedy(greedy_config, history);
  if (!RunSteps(session.get(), &greedy, &error)) {
    return Fail("greedy decode step", error);
  }
  {
    const auto& s = session->Statistics();
    const auto& mtp = s.acceptance_by_class[g4::Session::kAcceptanceMtp];
    const auto& grd = s.acceptance_by_class[g4::Session::kAcceptanceGreedy];
    if (mtp.drafted == 0 || grd.drafted == 0) {
      return Fail("greedy-phase classes",
                  "mtp or greedy class recorded no drafts");
    }
    if (mtp.requests != s.draft_requests) {
      return Fail("mtp requests", "class requests != draft_requests");
    }
  }

  // Phase 2: sampled steps on the same session.
  gufo::sampling::SamplingConfig sampled_config;
  sampled_config.temperature = 0.8F;
  sampled_config.seed = 42;
  gufo::sampling::SamplerState sampled(sampled_config, history);
  if (!RunSteps(session.get(), &sampled, &error)) {
    return Fail("sampled decode step", error);
  }
  const auto& stats = session->Statistics();
  for (std::size_t i = 0; i < g4::Session::kAcceptanceClassCount; ++i) {
    const auto& klass = stats.acceptance_by_class[i];
    std::printf(
        "ACCEPTANCE class=%s requests=%llu engaged=%llu drafted=%llu "
        "accepted=%llu rate=%.4f\n",
        g4::Session::AcceptanceClassName(i),
        (unsigned long long)klass.requests,
        (unsigned long long)klass.engaged,
        (unsigned long long)klass.drafted,
        (unsigned long long)klass.accepted,
        klass.drafted != 0
            ? (double)klass.accepted / (double)klass.drafted
            : 0.0);
  }
  const auto& mtp = stats.acceptance_by_class[g4::Session::kAcceptanceMtp];
  const auto& lookup =
      stats.acceptance_by_class[g4::Session::kAcceptanceLookup];
  const auto& cls_greedy =
      stats.acceptance_by_class[g4::Session::kAcceptanceGreedy];
  const auto& cls_sampled =
      stats.acceptance_by_class[g4::Session::kAcceptanceSampled];
  if (cls_sampled.requests == 0 || cls_sampled.drafted == 0) {
    return Fail("sampled class", "sampled steps recorded no drafts");
  }
  if (mtp.drafted + lookup.drafted != stats.drafted ||
      mtp.accepted + lookup.accepted != stats.accepted) {
    return Fail("backend partition",
                "mtp + lookup does not equal the drafted/accepted totals");
  }
  if (cls_greedy.drafted + cls_sampled.drafted != stats.drafted ||
      cls_greedy.accepted + cls_sampled.accepted != stats.accepted) {
    return Fail("sampling partition",
                "greedy + sampled does not equal the drafted/accepted "
                "totals");
  }
  if (cls_greedy.requests + cls_sampled.requests != stats.cycles) {
    return Fail("sampling requests", "greedy + sampled requests != cycles");
  }
  std::printf("PASS: acceptance_telemetry\n");
  return 0;
}
