// F16-112: speculative regression battery. Byte-identity per speculative
// method x fixture class, on the E4B F16 rung + MTP Q8_0 drafter named by
// GUFO_GEMMA4_MODEL / GUFO_GEMMA4_MTP_MODEL:
//   methods: prompt-lookup, MTP, combined (MTP + lookup)
//   classes: prose, code, long, repeat (the F16-106/107/109 class set)
// Reference: autoregressive (AR) greedy generation on the same fixture.
// Token-sequence equality is byte-identity of the detokenized output.
// Hard assertions:
//   (a) AR determinism: AR run twice is token-identical (the baseline
//       every other verdict stands on; not separately established before
//       this slice -- F16-105 named gap);
//   (b) lookup is byte-identical to AR on every class (exact method);
//   (c) combined output equals MTP-only output on every class
//       (F16-107 structural finding, regression-locked here);
//   (d) the F16-102 MTP head precision assertion, folded in: filed head
//       precision == resident head precision;
//   (e) gemma4.target diagnostic (its named home is this slice):
//       verification-width rows (chunk 5 / 16) vs single-token decode --
//       top-1 must agree on every row and mean KL must stay inside the
//       dense decode envelope (1e-5) filed in target_test.cpp; the
//       differing-float count and max abs diff are printed as the
//       measured exactness of the batched verify path.
// MTP-vs-AR verdicts are printed per class (SPEC_REG mtp <class> ...)
// and filed in F16-112_RECORD.md: MTP near-tie divergence, where it
// occurs, is the pre-existing F16-101-1 / F16-105 defect family, not a
// new failure of this battery. Exits 77 without the models.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "engine.hpp"
#include "hip/executor.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

namespace {

std::vector<g4::TokenId> PromptTokens(const g4::Model& model,
                                      const std::string& text) {
  gufo::ext::ChatMessage message(gufo::ext::ChatRole::kUser, text);
  std::string error;
  const auto rendered =
      g4::ChatTemplate::Render(std::span(&message, 1), {}, {}, &error);
  Require(rendered.has_value(), error);
  return model.Tokenize(rendered->text);
}

std::vector<g4::TokenId> GenerateAR(g4::Model& model,
                                    std::span<const g4::TokenId> prompt,
                                    std::size_t count) {
  std::string error;
  auto session = model.CreateSession(0, &error);
  Require(session && session->Sync(prompt, &error), error);
  gufo::sampling::SamplerState sampler({}, {});
  std::vector<g4::TokenId> out;
  while (out.size() < count) {
    const auto token =
        static_cast<g4::TokenId>(sampler.Sample(session->Logits()));
    sampler.Accept(static_cast<gufo::sampling::TokenId>(token));
    out.push_back(token);
    Require(session->Evaluate(token, &error), error);
  }
  return out;
}

std::vector<g4::TokenId> GenerateSpec(g4::Model& model,
                                      std::span<const g4::TokenId> prompt,
                                      std::size_t count,
                                      g4::Session::SpeculativeStats* stats_out) {
  std::string error;
  auto session = model.CreateSession(0, &error);
  Require(session && session->Sync(prompt, &error), error);
  gufo::sampling::SamplerState sampler({}, {});
  std::vector<g4::TokenId> out;
  while (out.size() < count) {
    g4::Session::DecodeResult step;
    Require(session->DecodeStep(count - out.size(), sampler, &step, &error,
                                false) &&
                !step.tokens.empty(),
            error);
    out.insert(out.end(), step.tokens.begin(), step.tokens.end());
  }
  if (stats_out) *stats_out = session->Statistics();
  return out;
}

std::vector<float> GpuLogits(g4::Model& model,
                             const std::vector<g4::TokenId>& tokens,
                             std::size_t chunk) {
  std::string error;
  auto session = model.CreateSession(0, &error);
  Require(session != nullptr, error);
  std::vector<float> all, part;
  for (std::size_t begin = 0; begin < tokens.size(); begin += chunk) {
    const std::size_t n = std::min(chunk, tokens.size() - begin);
    Require(session->EvaluateAll(std::span(tokens).subspan(begin, n), &part,
                                 &error),
            error);
    all.insert(all.end(), part.begin(), part.end());
  }
  return all;
}

long FirstDiff(const std::vector<g4::TokenId>& a,
               const std::vector<g4::TokenId>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i)
    if (a[i] != b[i]) return static_cast<long>(i);
  return a.size() == b.size() ? -1 : static_cast<long>(n);
}

void PrintVerdict(const char* method, const char* cls,
                  const std::vector<g4::TokenId>& ref,
                  const std::vector<g4::TokenId>& got,
                  const g4::Session::SpeculativeStats* st) {
  const long d = FirstDiff(ref, got);
  std::printf("SPEC_REG %s %s %s", method, cls,
              d < 0 ? "IDENTICAL" : "DIVERGES");
  if (d >= 0) std::printf(" first_diff_token=%ld", d);
  if (st)
    std::printf(" drafted=%llu accepted=%llu copied=%llu copies_accepted=%llu",
                (unsigned long long)st->drafted,
                (unsigned long long)st->accepted,
                (unsigned long long)st->copied,
                (unsigned long long)st->copied_accepted);
  std::printf("\n");
}

}  // namespace

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  const char* mtp_path = std::getenv("GUFO_GEMMA4_MTP_MODEL");
  if (!path || !*path || !mtp_path || !*mtp_path) return 77;
  return gemma4_test::Run([&] {
    std::string error;
    g4::ModelOptions base;
    base.max_context = 4096;
    base.prefill_chunk = 2048;
    base.max_logit_rows = 64;
    base.draft_calibration = g4::DraftCalibrationScope::kRequest;

    auto ar_model = g4::Model::Load(path, base, &error);
    Require(ar_model != nullptr, error);
    g4::ModelOptions mtp_options = base;
    mtp_options.mtp_model_path = mtp_path;
    mtp_options.draft_tokens = g4::rocm::kMaxDraftTokens;
    auto mtp_model = g4::Model::Load(path, mtp_options, &error);
    Require(mtp_model != nullptr && mtp_model->HasMtp(), error);
    g4::ModelOptions lookup_options = base;
    lookup_options.lookup_speculation = true;
    auto lookup_model = g4::Model::Load(path, lookup_options, &error);
    Require(lookup_model != nullptr, error);
    g4::ModelOptions combined_options = mtp_options;
    combined_options.lookup_speculation = true;
    auto combined_model = g4::Model::Load(path, combined_options, &error);
    Require(combined_model != nullptr && combined_model->HasMtp(), error);

    // (d) F16-102 assertion, folded in.
    const auto filed = mtp_model->MtpHeadFiledPrecision();
    const auto resident = mtp_model->MtpHeadResidentPrecision();
    Require(filed && resident && *filed == *resident,
            "F16-102 assertion: resident MTP head precision != filed");
    std::printf("SPEC_REG f16_102_assertion PASS filed=%s resident=%s\n",
                std::string(gufo::core::ToString(*filed)).c_str(),
                std::string(gufo::core::ToString(*resident)).c_str());

    // (e) gemma4.target diagnostic: verify-width rows vs decode rows.
    {
      const auto tokens = PromptTokens(
          *mtp_model, "Write one sentence about the sea near Genoa.");
      const std::size_t vocab = mtp_model->VocabSize();
      const auto single = GpuLogits(*mtp_model, tokens, 1);
      for (const std::size_t chunk : {5, 16}) {
        const auto wide = GpuLogits(*mtp_model, tokens, chunk);
        Require(wide.size() == single.size(), "logit row count differs");
        std::size_t differing = 0;
        double max_abs = 0.0;
        double mean_kl = 0.0;
        std::size_t top1 = 0;
        const std::size_t rows = single.size() / vocab;
        for (std::size_t r = 0; r < rows; ++r) {
          const float* a = single.data() + r * vocab;
          const float* b = wide.data() + r * vocab;
          double ma = *std::max_element(a, a + vocab);
          double mb = *std::max_element(b, b + vocab);
          top1 += (std::max_element(a, a + vocab) - a) ==
                  (std::max_element(b, b + vocab) - b);
          double sa = 0.0, sb = 0.0, kl = 0.0;
          for (std::size_t i = 0; i < vocab; ++i) {
            if (a[i] != b[i]) ++differing;
            max_abs = std::max(max_abs, (double)std::fabs(a[i] - b[i]));
            sa += std::exp((double)a[i] - ma);
            sb += std::exp((double)b[i] - mb);
          }
          for (std::size_t i = 0; i < vocab; ++i) {
            const double pa = std::exp((double)a[i] - ma) / sa;
            const double pb = std::exp((double)b[i] - mb) / sb;
            if (pa > 0) kl += pa * std::log(pa / std::max(pb, 1e-300));
          }
          mean_kl += kl / (double)rows;
        }
        std::printf("TARGET_DIAG chunk=%zu rows=%zu differing_floats=%zu "
                    "max_abs=%.6g mean_kl=%.6g top1=%zu/%zu\n",
                    chunk, rows, differing, max_abs, mean_kl, top1, rows);
        Require(top1 == rows, "verify-width rows flip a top-1 vs decode");
        Require(mean_kl < 1e-5,
                "verify-width rows exceed the dense decode KL envelope");
      }
    }

    struct ClassDef { const char* name; const char* prompt; };
    const std::vector<ClassDef> classes = {
        {"prose", "Write one sentence about the sea near Genoa."},
        {"code", "List the first twelve prime numbers, separated by commas."},
        {"long", "Write a paragraph about the history of Genoa's harbour."},
        {"repeat",
         "Repeat the following paragraph word for word, with nothing else:\n\n"
         "A harbour town usually begins with a sheltered cove and a handful "
         "of families who fish close to shore. The first boats are small, "
         "pulled up on the beach at night, and the village lives by the "
         "rhythm of the seasons: anchovies in spring, sardines in summer, "
         "storms that keep everyone ashore in winter."},
    };
    constexpr std::size_t kCount = 64;
    for (const auto& cls : classes) {
      const auto prompt = PromptTokens(*ar_model, cls.prompt);
      const auto ar = GenerateAR(*ar_model, prompt, kCount);
      const auto ar2 = GenerateAR(*ar_model, prompt, kCount);
      PrintVerdict("ar_determinism", cls.name, ar, ar2, nullptr);
      Require(ar == ar2, std::string("AR is not deterministic on ") + cls.name);
      g4::Session::SpeculativeStats st_mtp, st_lookup, st_combined;
      const auto mtp = GenerateSpec(*mtp_model, prompt, kCount, &st_mtp);
      const auto lookup =
          GenerateSpec(*lookup_model, prompt, kCount, &st_lookup);
      const auto combined =
          GenerateSpec(*combined_model, prompt, kCount, &st_combined);
      PrintVerdict("mtp", cls.name, ar, mtp, &st_mtp);
      PrintVerdict("lookup", cls.name, ar, lookup, &st_lookup);
      PrintVerdict("combined", cls.name, ar, combined, &st_combined);
      Require(lookup == ar,
              std::string("lookup differs from AR on ") + cls.name);
      Require(st_lookup.copied_accepted > 0 ||
                  std::string(cls.name) != "repeat",
              "lookup proposed no accepted copies on repeat");
      Require(combined == mtp,
              std::string("combined differs from MTP-only on ") + cls.name);
      Require(st_mtp.drafted > 0,
              std::string("MTP engaged no drafting on ") + cls.name);
    }
    std::printf("SPEC_REGRESSION GATE PASS\n");
  });
}
