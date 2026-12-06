// F16-102: MTP head precision assertion + per-request draft engagement
// telemetry. Loads the target named by GUFO_GEMMA4_MODEL with the drafter
// named by GUFO_GEMMA4_MTP_MODEL and asserts:
//   (a) the MTP head bound at its filed precision — the resident head
//       type after upload equals the type filed in the drafter GGUF;
//   (b) draft engagement is visible per request at the Session surface:
//       after greedy decode steps, Statistics() shows draft_requests > 0,
//       draft_requests_engaged > 0 and last_request_drafted > 0;
//   (c) when GUFO_GEMMA4_MTP_PACKED_MODEL names a drafter whose MTP head
//       was re-filed in a packed precision the draft path cannot execute
//       as filed (Q5_0), the load fails loudly with the assertion's own
//       error, naming the head, the filed precision and the requirement.
//
// Exits 77 (ctest skip) without GUFO_GEMMA4_MODEL / GUFO_GEMMA4_MTP_MODEL.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "engine.hpp"

namespace g4 = gufo::models::gemma4;
namespace core = gufo::core;

namespace {
int Fail(const char* what, const std::string& detail) {
  std::fprintf(stderr, "FAIL: %s: %s\n", what, detail.c_str());
  return 1;
}
}  // namespace

int main() {
  const char* target_path = std::getenv("GUFO_GEMMA4_MODEL");
  const char* mtp_path = std::getenv("GUFO_GEMMA4_MTP_MODEL");
  if (!target_path || !*target_path || !mtp_path || !*mtp_path) return 77;
  const char* packed_path = std::getenv("GUFO_GEMMA4_MTP_PACKED_MODEL");

  g4::ModelOptions options;
  options.max_context = 4096;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  options.mtp_model_path = mtp_path;

  std::string error;
  auto model = g4::Model::Load(target_path, options, &error);
  if (!model) return Fail("load with drafter", error);
  if (!model->HasMtp()) return Fail("HasMtp", "drafter not bound");

  // (a) Filed precision == resident precision.
  const auto filed = model->MtpHeadFiledPrecision();
  const auto resident = model->MtpHeadResidentPrecision();
  if (!filed || !resident) {
    return Fail("head precision accessors", "empty precision");
  }
  std::printf("MTP head: filed=%s resident=%s\n",
              std::string(core::ToString(*filed)).c_str(),
              std::string(core::ToString(*resident)).c_str());
  if (*filed != *resident) {
    return Fail("head precision assertion",
                "resident precision differs from filed precision");
  }

  // (b) Per-request draft engagement at the Session surface.
  auto session = model->CreateSession(0, &error);
  if (!session) return Fail("session", error);
  const std::vector<g4::TokenId> prompt = {2, 651, 6037, 235248,
                                           108, 10747, 5646, 2134};
  if (!session->Sync(prompt, &error)) return Fail("prefill", error);
  std::vector<gufo::sampling::TokenId> history(prompt.begin(), prompt.end());
  gufo::sampling::SamplingConfig config;  // temperature 0 = greedy
  gufo::sampling::SamplerState sampler(config, history);
  std::size_t generated = 0;
  for (int i = 0; i < 16 && generated < 64; ++i) {
    g4::Session::DecodeResult step;
    if (!session->DecodeStep(8, sampler, &step, &error, false)) {
      return Fail("decode step", error);
    }
    generated += step.tokens.size();
    if (step.stop) break;
  }
  const auto& stats = session->Statistics();
  std::printf(
      "telemetry: cycles=%llu drafted=%llu accepted=%llu draft_requests=%llu "
      "draft_requests_engaged=%llu last_request_drafted=%llu "
      "last_request_accepted=%llu generated=%zu\n",
      (unsigned long long)stats.cycles, (unsigned long long)stats.drafted,
      (unsigned long long)stats.accepted,
      (unsigned long long)stats.draft_requests,
      (unsigned long long)stats.draft_requests_engaged,
      (unsigned long long)stats.last_request_drafted,
      (unsigned long long)stats.last_request_accepted, generated);
  if (stats.draft_requests == 0 || stats.draft_requests_engaged == 0 ||
      stats.last_request_drafted == 0 || stats.drafted == 0) {
    return Fail("draft engagement telemetry",
                "MTP configured but no per-request draft engagement "
                "recorded");
  }

  // (c) Packed-head artifact fails load loudly, with the assertion's error.
  if (packed_path && *packed_path) {
    g4::ModelOptions packed_options = options;
    packed_options.mtp_model_path = packed_path;
    std::string packed_error;
    auto packed = g4::Model::Load(target_path, packed_options, &packed_error);
    if (packed) {
      return Fail("packed-head load",
                  "load SUCCEEDED with a packed MTP head; the assertion "
                  "did not fire");
    }
    std::printf("packed-head load error: %s\n", packed_error.c_str());
    if (packed_error.find("MTP head precision assertion failed") ==
            std::string::npos ||
        packed_error.find("token_embd.weight") == std::string::npos ||
        packed_error.find("Q5_0") == std::string::npos) {
      return Fail("packed-head load",
                  "load failed but not with the assertion's error: " +
                      packed_error);
    }
  } else {
    std::printf("packed-head leg skipped (GUFO_GEMMA4_MTP_PACKED_MODEL "
                "unset)\n");
  }
  std::printf("PASS: mtp_precision\n");
  return 0;
}
