// F16-139: quantized-KV interaction re-check. F16 weights with q8_0 KV
// was proven opt-in by the extension KV campaign (probes byte-identical
// vs same-binary f16; KV-13 decode mean KL 1.38831e-06 vs the scalar
// reference; Decision 3, 2026-11-18: q8_0 stays opt-in, f16 the
// default). Phases 3-5 of this campaign changed prefill/attention
// kernels since; this test re-grades q8_0 KV on the F16 fixtures
// (E4B F16 rung, the F16-112 class set) so F16-everything cannot
// silently change that path's grades.
//
// Per class, on GUFO_GEMMA4_MODEL:
//   (a) greedy generation (32 tokens, DecodeStep, fresh session) with
//       f16 KV (canonical) and with q8_0 KV: token byte-identity is
//       the headline grade (the extension campaign's bar);
//   (b) teacher-forced logits over prompt+canonical tokens, f16 KV vs
//       q8_0 KV, graded A-111-style with the target_test discipline:
//       mean/max KL + top-1 rows, decode rows (chunk 1) and prefill
//       rows (one chunk) separately. Bands are the filed target_test
//       Limits (never loosened): decode mean KL < limits.decode and
//       top-1 == rows; prefill mean KL < limits.prefill.
// Any class that diverges in generation prints KVQ8 DIVERGES with the
// first differing token; the KL legs still grade it. Exits 77 without
// the model.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "engine.hpp"
#include "kv_cache_format.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

namespace {

struct Limits { double decode; double prefill; };
constexpr Limits kDense{1e-5, 0.015};
constexpr Limits kExperts{1e-4, 1e-3};

struct Stats { double mean_kl{0.0}; double max_kl{0.0}; std::size_t top1{0}; std::size_t rows{0}; };

Stats Compare(const std::vector<float>& ref, const std::vector<float>& got,
              std::size_t vocab) {
  Stats s;
  s.rows = ref.size() / vocab;
  for (std::size_t r = 0; r < s.rows; ++r) {
    const float* a = &ref[r * vocab];
    const float* b = &got[r * vocab];
    double ma = -INFINITY, mb = -INFINITY;
    std::size_t aa = 0, ab = 0;
    for (std::size_t i = 0; i < vocab; ++i) {
      if (!std::isfinite(b[i]) && s.rows < 100000) { static int shown=0; if (shown++<5) std::printf("KVQ8 DIAG nonfinite q8 logit row=%zu col=%zu val=%g ref=%g\n", r, i, (double)b[i], (double)a[i]); }
      if (a[i] > ma) { ma = a[i]; aa = i; }
      if (b[i] > mb) { mb = b[i]; ab = i; }
    }
    double za = 0.0, zb = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) { za += std::exp(a[i] - ma); zb += std::exp(b[i] - mb); }
    const double la = std::log(za) + ma, lb = std::log(zb) + mb;
    double kl = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
      const double pa = a[i] - la;
      kl += std::exp(pa) * (pa - (b[i] - lb));
    }
    s.mean_kl += kl / static_cast<double>(s.rows);
    s.max_kl = std::max(s.max_kl, kl);
    s.top1 += aa == ab ? 1 : 0;
  }
  return s;
}

std::vector<float> GpuLogits(g4::Model& model,
                             const std::vector<g4::TokenId>& tokens,
                             std::size_t chunk) {
  std::string error;
  auto session = model.CreateSession(0, &error);
  Require(session != nullptr, error);
  std::vector<float> all, part;
  for (std::size_t begin = 0; begin < tokens.size(); begin += chunk) {
    const std::size_t count = std::min(chunk, tokens.size() - begin);
    Require(session->EvaluateAll(std::span(tokens).subspan(begin, count), &part, &error), error);
    all.insert(all.end(), part.begin(), part.end());
  }
  return all;
}

std::vector<g4::TokenId> PromptTokens(const g4::Model& model, const std::string& text) {
  gufo::ext::ChatMessage message(gufo::ext::ChatRole::kUser, text);
  std::string error;
  const auto rendered = g4::ChatTemplate::Render(std::span(&message, 1), {}, {}, &error);
  Require(rendered.has_value(), error);
  return model.Tokenize(rendered->text);
}

std::vector<std::int32_t> CollectGreedy(g4::Model& model,
                                        std::span<const g4::TokenId> prompt,
                                        std::size_t count) {
  std::string error;
  auto session = model.CreateSession(0, &error);
  Require(session != nullptr, error);
  Require(session->Sync(prompt, &error), error);
  gufo::sampling::SamplingConfig config;
  gufo::sampling::SamplerState sampler(config, {});
  std::vector<std::int32_t> out;
  while (out.size() < count) {
    g4::Session::DecodeResult step;
    Require(session->DecodeStep(2, sampler, &step, &error, false) && !step.tokens.empty(), error);
    for (const auto token : step.tokens) out.push_back(static_cast<std::int32_t>(token));
  }
  out.resize(count);
  return out;
}

std::shared_ptr<g4::Model> Load(const char* path, g4::KvCacheFormat format) {
  std::string error;
  g4::ModelOptions options;
  options.max_context = 4096;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  options.kv_cache_format = format;
  auto model = g4::Model::Load(path, options, &error);
  Require(model != nullptr, error);
  return model;
}

long FirstDiff(const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) if (a[i] != b[i]) return static_cast<long>(i);
  return a.size() == b.size() ? -1 : static_cast<long>(n);
}

}  // namespace

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_MODEL");
  if (!path || !*path) return 77;
  return gemma4_test::Run([&] {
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
    constexpr std::size_t kTokens = 32;
    auto f16 = Load(path, g4::KvCacheFormat::kF16);
    auto q8 = Load(path, g4::KvCacheFormat::kQ8_0);
    const Limits& limits = f16->config().HasExperts() ? kExperts : kDense;
    std::printf("KVQ8 limits: decode_mean_kl<%.1e prefill_mean_kl<%.1e (experts=%d)\n",
                limits.decode, limits.prefill, f16->config().HasExperts() ? 1 : 0);
    bool all_identical = true;
    for (const auto& cls : classes) {
      const auto prompt = PromptTokens(*f16, cls.prompt);
      const auto canon = CollectGreedy(*f16, prompt, kTokens);
      const auto q8gen = CollectGreedy(*q8, prompt, kTokens);
      std::printf("KVQ8 tokens %s f16:", cls.name); for (auto t: canon) std::printf(" %d", t); std::printf("\n");
      std::printf("KVQ8 tokens %s q8 :", cls.name); for (auto t: q8gen) std::printf(" %d", t); std::printf("\n");
      const long fd = FirstDiff(q8gen, canon);
      if (fd < 0) {
        std::printf("KVQ8 gen %s: BYTE-IDENTICAL q8_0 vs f16 (%zu tokens)\n", cls.name, kTokens);
      } else {
        all_identical = false;
        std::printf("KVQ8 DIVERGES gen %s: first_diff_token=%ld\n", cls.name, fd);
      }
      std::vector<g4::TokenId> seq(prompt.begin(), prompt.end());
      for (const auto t : canon) seq.push_back(static_cast<g4::TokenId>(t));
      const std::size_t vocab = f16->VocabSize();
      const auto ref_dec = GpuLogits(*f16, seq, 1);
      const auto got_dec = GpuLogits(*q8, seq, 1);
      const Stats dec = Compare(ref_dec, got_dec, vocab);
      std::printf("KVQ8 tf-decode %s: rows=%zu mean_kl=%.6g max_kl=%.6g top1=%zu/%zu\n",
                  cls.name, dec.rows, dec.mean_kl, dec.max_kl, dec.top1, dec.rows);
      Require(dec.mean_kl < limits.decode && dec.top1 == dec.rows,
              std::string("q8_0 decode-row KL/top-1 outside filed envelope on ") + cls.name);
      const auto ref_pre = GpuLogits(*f16, seq, seq.size());
      const auto got_pre = GpuLogits(*q8, seq, seq.size());
      const Stats pre = Compare(ref_pre, got_pre, vocab);
      std::printf("KVQ8 tf-prefill %s: rows=%zu mean_kl=%.6g max_kl=%.6g top1=%zu/%zu\n",
                  cls.name, pre.rows, pre.mean_kl, pre.max_kl, pre.top1, pre.rows);
      Require(pre.mean_kl < limits.prefill,
              std::string("q8_0 prefill KL outside filed envelope on ") + cls.name);
    }
    std::printf("KVQ8 generation byte-identity: %s\n", all_identical ? "ALL CLASSES IDENTICAL" : "SEE DIVERGES LINES");
    std::printf("KVQ8 GATE PASS\n");
  });
}
