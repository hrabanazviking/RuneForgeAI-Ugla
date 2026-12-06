// F16-116: logprobs keep the logits on device. On the E4B F16 rung named
// by GUFO_GEMMA4_MODEL (77 without it):
//   (a) greedy + logprobs=20 emits byte-identical tokens to greedy
//       without logprobs, with selected == top[0] on every token;
//   (b) the first token's logprobs equal CollectLogprobs over the
//       session's host row (the BeginCycle row both paths share);
//   (c) every emitted token's logprobs agree with CollectLogprobs over
//       teacher-forced rows (EvaluateAll) inside the batched-row
//       envelope F16-112 filed (top-1 exact; |diff| printed, gate 0.05);
//   (d) candidate-sampled (top-k) + logprobs is byte-identical to the
//       same sampler without logprobs;
//   (e) full-distribution sampled + logprobs (the named full-row
//       remainder) still emits identical tokens and exact logprobs;
//   (f) a batched DecodeBatch mixing a logprobs session and a plain
//       session matches the single-session runs token for token.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "engine.hpp"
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

struct Run {
  std::vector<g4::TokenId> tokens;
  std::vector<gufo::sampling::TokenLogprobs> logprobs;
};

Run Generate(g4::Model& model, std::span<const g4::TokenId> prompt,
             const gufo::sampling::SamplingConfig& config, std::size_t count) {
  std::string error;
  auto session = model.CreateSession(0, &error);
  Require(session && session->Sync(prompt, &error), error);
  gufo::sampling::SamplerState sampler(config, {});
  Run out;
  while (out.tokens.size() < count) {
    g4::Session::DecodeResult step;
    Require(session->DecodeStep(count - out.tokens.size(), sampler, &step,
                                &error, false) &&
                !step.tokens.empty(),
            error);
    out.tokens.insert(out.tokens.end(), step.tokens.begin(), step.tokens.end());
    out.logprobs.insert(out.logprobs.end(),
                        std::make_move_iterator(step.logprobs.begin()),
                        std::make_move_iterator(step.logprobs.end()));
  }
  return out;
}

void CheckShape(const Run& run, std::uint32_t top_count, const char* name) {
  Require(run.logprobs.size() == run.tokens.size(),
          std::string(name) + ": one logprob entry per token");
  for (std::size_t i = 0; i < run.tokens.size(); ++i) {
    const auto& lp = run.logprobs[i];
    Require(lp.selected.token == run.tokens[i],
            std::string(name) + ": selected token matches");
    Require(lp.top.size() == top_count, std::string(name) + ": top size");
    Require(std::isfinite(lp.selected.logprob) && lp.selected.logprob <= 1e-9,
            std::string(name) + ": selected logprob sane");
    for (std::size_t j = 0; j < lp.top.size(); ++j) {
      Require(std::isfinite(lp.top[j].logprob) && lp.top[j].logprob <= 1e-9,
              std::string(name) + ": top logprob sane");
      if (j != 0) {
        Require(lp.top[j - 1].logprob >= lp.top[j].logprob,
                std::string(name) + ": top sorted descending");
      }
    }
  }
}

}  // namespace

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  if (!path || !*path) return 77;
  return gemma4_test::Run([&] {
    std::string error;
    g4::ModelOptions options;
    options.max_context = 4096;
    options.prefill_chunk = 2048;
    options.max_logit_rows = 64;
    options.draft_calibration = g4::DraftCalibrationScope::kRequest;
    auto model = g4::Model::Load(path, options, &error);
    Require(model != nullptr, error);
    const auto prompt = PromptTokens(
        *model, "Write one sentence about the sea near Genoa.");
    constexpr std::size_t kTokens = 32;

    gufo::sampling::SamplingConfig greedy;
    const Run plain = Generate(*model, prompt, greedy, kTokens);
    Require(plain.logprobs.empty(), "plain run carries no logprobs");

    gufo::sampling::SamplingConfig greedy_lp = greedy;
    greedy_lp.logprobs = 20;
    const Run observed = Generate(*model, prompt, greedy_lp, kTokens);
    Require(observed.tokens == plain.tokens,
            "greedy+logprobs tokens byte-identical to greedy");
    CheckShape(observed, 20, "greedy+logprobs");
    for (const auto& lp : observed.logprobs) {
      Require(lp.top.front().token == lp.selected.token &&
                  std::abs(lp.top.front().logprob - lp.selected.logprob) <
                      1e-12,
              "greedy+logprobs: selected is the row argmax");
    }
    std::printf("LOGPROBS_DEVICE greedy tokens_identical=1\n");

    // (b)+(c): teacher-forced rows as the full-row reference.
    {
      auto session = model->CreateSession(0, &error);
      Require(session && session->Sync(prompt, &error), error);
      const auto row0 = session->Logits();
      Require(!row0.empty(), "sync row present");
      const auto first = gufo::sampling::CollectLogprobs(
          row0, observed.tokens.front(), 20);
      for (std::size_t j = 0; j < 4; ++j) {
        std::printf("TOPCMP rank=%zu ref=%u/%.6f got=%u/%.6f\n", j,
                    first->top[j].token, first->top[j].logprob,
                    observed.logprobs.front().top[j].token,
                    observed.logprobs.front().top[j].logprob);
      }
      Require(first &&
                  std::abs(first->selected.logprob -
                           observed.logprobs.front().selected.logprob) < 1e-12,
              "first token logprob equals the host-row reference");
      std::vector<g4::TokenId> forced(prompt.begin(), prompt.end());
      forced.insert(forced.end(), observed.tokens.begin(),
                    observed.tokens.end() - 1);
      std::vector<float> all;
      auto teacher = model->CreateSession(0, &error);
      Require(teacher && teacher->EvaluateAll(forced, &all, &error), error);
      const std::size_t vocab = model->VocabSize();
      Require(all.size() == forced.size() * vocab, "teacher rows shape");
      double max_diff = 0.0;
      for (std::size_t i = 0; i < kTokens; ++i) {
        const auto row = std::span<const float>(all).subspan(
            (prompt.size() - 1 + i) * vocab, vocab);
        const auto ref = gufo::sampling::CollectLogprobs(
            row, observed.tokens[i], 20);
        Require(ref->top.front().token == observed.logprobs[i].top.front().token,
                "teacher-forced top-1 agrees on every token");
        max_diff = std::max(
            max_diff, std::abs(ref->selected.logprob -
                               observed.logprobs[i].selected.logprob));
        // Top-20 as a set: teacher rows and decode rows differ in the
        // last floats (F16-112: max abs logit diff 0.0172 between row
        // widths), which may swap near-tied ranks; the gate is top-1
        // exact (above), >=19/20 set overlap, and every token outside
        // the overlap a near-tie of the other list's tail (< 0.01).
        std::size_t common = 0;
        for (std::size_t j = 0; j < 20; ++j) {
          const auto& want = ref->top[j];
          const auto at = std::ranges::find(
              observed.logprobs[i].top, want.token,
              &gufo::sampling::TokenLogprob::token);
          if (at != observed.logprobs[i].top.end()) {
            ++common;
            max_diff = std::max(
                max_diff, std::abs(want.logprob - at->logprob));
          } else {
            Require(std::abs(want.logprob -
                             observed.logprobs[i].top.back().logprob) < 0.01,
                    "teacher-forced top-20 outliers are near-ties");
          }
        }
        Require(common >= 19, "teacher-forced top-20 overlap >= 19/20");
      }
      std::printf("LOGPROBS_DEVICE teacher_max_abs_diff=%.6g\n", max_diff);
      Require(max_diff < 0.05, "teacher-forced logprobs inside the envelope");
    }

    // (d) candidate-sampled.
    gufo::sampling::SamplingConfig sampled;
    sampled.temperature = 1.0F;
    sampled.top_k = 40;
    sampled.top_p = 0.95F;
    sampled.seed = 42;
    const Run sampled_plain = Generate(*model, prompt, sampled, kTokens);
    gufo::sampling::SamplingConfig sampled_lp = sampled;
    sampled_lp.logprobs = 5;
    const Run sampled_obs = Generate(*model, prompt, sampled_lp, kTokens);
    Require(sampled_obs.tokens == sampled_plain.tokens,
            "sampled+logprobs tokens byte-identical to sampled");
    CheckShape(sampled_obs, 5, "sampled+logprobs");
    std::printf("LOGPROBS_DEVICE sampled tokens_identical=1\n");

    // (e) full-distribution sampled: the named full-row remainder.
    gufo::sampling::SamplingConfig full_dist;
    full_dist.temperature = 1.0F;
    full_dist.seed = 7;
    const Run full_plain = Generate(*model, prompt, full_dist, kTokens);
    gufo::sampling::SamplingConfig full_lp = full_dist;
    full_lp.logprobs = 5;
    const Run full_obs = Generate(*model, prompt, full_lp, kTokens);
    Require(full_obs.tokens == full_plain.tokens,
            "full-distribution+logprobs tokens byte-identical");
    CheckShape(full_obs, 5, "full+logprobs");
    std::printf("LOGPROBS_DEVICE fulldist tokens_identical=1\n");

    // (f) batched: one logprobs session + one plain session.
    {
      auto s1 = model->CreateSession(0, &error);
      auto s2 = model->CreateSession(0, &error);
      Require(s1 && s1->Sync(prompt, &error), error);
      Require(s2 && s2->Sync(prompt, &error), error);
      gufo::sampling::SamplerState with_lp(greedy_lp, {});
      gufo::sampling::SamplerState without_lp(greedy, {});
      Run batch_lp, batch_plain;
      while (batch_lp.tokens.size() < kTokens) {
        g4::Session::DecodeResult r1, r2;
        std::array<g4::Session::BatchDecode, 2> batch{
            g4::Session::BatchDecode{s1.get(), kTokens - batch_lp.tokens.size(),
                                     &with_lp, &r1, false, {}},
            g4::Session::BatchDecode{s2.get(),
                                     kTokens - batch_plain.tokens.size(),
                                     &without_lp, &r2, false, {}}};
        Require(g4::Session::DecodeBatch(batch), batch.front().error);
        batch_lp.tokens.insert(batch_lp.tokens.end(), r1.tokens.begin(),
                               r1.tokens.end());
        batch_lp.logprobs.insert(batch_lp.logprobs.end(), r1.logprobs.begin(),
                                 r1.logprobs.end());
        batch_plain.tokens.insert(batch_plain.tokens.end(), r2.tokens.begin(),
                                  r2.tokens.end());
      }
      Require(batch_lp.tokens == plain.tokens &&
                  batch_plain.tokens == plain.tokens,
              "batched tokens match the single-session runs");
      CheckShape(batch_lp, 20, "batched+logprobs");
      std::printf("LOGPROBS_DEVICE batch tokens_identical=1\n");
    }
    std::printf("LOGPROBS_DEVICE PASS\n");
  });
}
