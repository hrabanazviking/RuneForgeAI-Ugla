// F16-138: determinism check. Same input, same output, across runs and
// across graph/eager paths -- the property half the house's proofs stand
// on. On the E4B F16 rung named by GUFO_GEMMA4_MODEL, for each fixture
// class (the F16-112 set: prose, code, long, repeat):
//   (a) 10 repeated eager greedy runs (fresh session per run, 32 tokens
//       via DecodeStep), SHA-256 of the token bytes and of the final
//       frontier logits bytes hash-compared across all 10 runs, plus
//       memcmp of tokens and logits against run 0 -- hash-exact is the
//       test;
//   (b) graph path (GUFO_GRAPH_DECODE=1): 3 runs per class, hashes must
//       equal the eager canonical hash (tokens AND logits). Graph
//       engagement itself (captures per position, zero fallbacks) is
//       proven by the F16-054 gemma4.graph_decode test in the same
//       battery; this slice hash-compares the paths' outputs;
//   (c) seeded sampled leg (prose class): 10 runs with a fixed-seed
//       SamplerState (T=0.8, top_p=0.95, seed 4242) through the AR
//       Evaluate path; token hashes must agree across all 10 runs.
// Any divergence prints DETERMINISM DIVERGES with the class, leg, run
// index and first differing token/float so the nondeterminism is
// localized to a path rather than hidden. Exits 77 without the model.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "engine.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

namespace {

struct Sha256 {
  std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::uint64_t len = 0;
  std::array<std::uint8_t, 64> buf{};
  std::size_t bufn = 0;
  static std::uint32_t R(std::uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
  }
  void Block(const std::uint8_t* p) {
    static constexpr std::uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (std::uint32_t(p[4 * i]) << 24) | (std::uint32_t(p[4 * i + 1]) << 16) |
             (std::uint32_t(p[4 * i + 2]) << 8) | std::uint32_t(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = R(w[i - 15], 7) ^ R(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = R(w[i - 2], 17) ^ R(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5],
                  g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = R(e, 6) ^ R(e, 11) ^ R(e, 25);
      const std::uint32_t ch = (e & f) ^ (~e & g);
      const std::uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const std::uint32_t S0 = R(a, 2) ^ R(a, 13) ^ R(a, 22);
      const std::uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  void Update(const void* data, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    len += n;
    while (n) {
      const std::size_t take = std::min(n, buf.size() - bufn);
      std::memcpy(buf.data() + bufn, p, take);
      bufn += take; p += take; n -= take;
      if (bufn == buf.size()) { Block(buf.data()); bufn = 0; }
    }
  }
  std::string Hex() {
    const std::uint64_t bits = len * 8;
    const std::uint8_t one = 0x80;
    Update(&one, 1);
    const std::uint8_t zero = 0;
    while (bufn != 56) Update(&zero, 1);
    std::uint8_t lenbuf[8];
    for (int i = 0; i < 8; ++i) lenbuf[i] = std::uint8_t(bits >> (56 - 8 * i));
    std::memcpy(buf.data() + bufn, lenbuf, 8);
    Block(buf.data());
    char out[65];
    for (int i = 0; i < 8; ++i)
      std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 64);
  }
};

template <typename T>
std::string HashVec(const std::vector<T>& v) {
  Sha256 s;
  s.Update(v.data(), v.size() * sizeof(T));
  return s.Hex();
}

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
  std::vector<std::int32_t> tokens;
  std::vector<float> logits;
};

Run CollectGreedy(g4::Model& model, std::span<const g4::TokenId> prompt,
                  std::size_t count) {
  std::string error;
  auto session = model.CreateSession(0, &error);
  Require(session != nullptr, error);
  Require(session->Sync(prompt, &error), error);
  gufo::sampling::SamplingConfig config;
  gufo::sampling::SamplerState sampler(config, {});
  Run run;
  while (run.tokens.size() < count) {
    g4::Session::DecodeResult step;
    Require(session->DecodeStep(2, sampler, &step, &error, false) &&
                !step.tokens.empty(),
            error);
    for (const auto token : step.tokens)
      run.tokens.push_back(static_cast<std::int32_t>(token));
  }
  run.tokens.resize(count);
  const std::span<const float> logits = session->Logits();
  Require(!logits.empty(), "no logits after decode");
  run.logits.assign(logits.begin(), logits.end());
  return run;
}

std::vector<std::int32_t> CollectSampled(g4::Model& model,
                                         std::span<const g4::TokenId> prompt,
                                         std::size_t count) {
  std::string error;
  auto session = model.CreateSession(0, &error);
  Require(session != nullptr, error);
  Require(session->Sync(prompt, &error), error);
  gufo::sampling::SamplingConfig config;
  config.temperature = 0.8f;
  config.top_p = 0.95f;
  config.seed = 4242;
  gufo::sampling::SamplerState sampler(config, {});
  std::vector<std::int32_t> out;
  while (out.size() < count) {
    const auto token = static_cast<std::int32_t>(sampler.Sample(session->Logits()));
    sampler.Accept(static_cast<gufo::sampling::TokenId>(token));
    out.push_back(token);
    Require(session->Evaluate(static_cast<g4::TokenId>(token), &error), error);
  }
  return out;
}

long FirstDiffTok(const std::vector<std::int32_t>& a,
                  const std::vector<std::int32_t>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i)
    if (a[i] != b[i]) return static_cast<long>(i);
  return a.size() == b.size() ? -1 : static_cast<long>(n);
}

long FirstDiffFloat(const std::vector<float>& a, const std::vector<float>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i)
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return static_cast<long>(i);
  return a.size() == b.size() ? -1 : static_cast<long>(n);
}

std::shared_ptr<g4::Model> Load(const char* path) {
  std::string error;
  g4::ModelOptions options;
  options.max_context = 4096;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  auto model = g4::Model::Load(path, options, &error);
  Require(model != nullptr, error);
  return model;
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
    constexpr int kEagerRuns = 10;
    constexpr int kGraphRuns = 3;

    unsetenv("GUFO_GRAPH_DECODE");
    auto eager = Load(path);
    struct Canon { std::string tok_hash; std::string logit_hash; Run run; };
    std::vector<Canon> canons;
    for (const auto& cls : classes) {
      const auto prompt = PromptTokens(*eager, cls.prompt);
      Canon canon;
      for (int r = 0; r < kEagerRuns; ++r) {
        Run run = CollectGreedy(*eager, prompt, kTokens);
        const std::string th = HashVec(run.tokens);
        const std::string lh = HashVec(run.logits);
        if (r == 0) {
          canon = {th, lh, run};
        } else if (th != canon.tok_hash || lh != canon.logit_hash) {
          const long dt = FirstDiffTok(run.tokens, canon.run.tokens);
          const long df = FirstDiffFloat(run.logits, canon.run.logits);
          std::printf("DETERMINISM DIVERGES leg=eager class=%s run=%d "
                      "first_diff_token=%ld first_diff_logit=%ld\n",
                      cls.name, r, dt, df);
          Require(false, std::string("eager nondeterminism on ") + cls.name);
        }
        std::printf("DETERMINISM eager %s run=%d tokens_sha256=%s logits_sha256=%s\n",
                    cls.name, r, th.c_str(), lh.c_str());
      }
      std::printf("DETERMINISM eager %s runs=%d IDENTICAL tokens_sha256=%s logits_sha256=%s\n",
                  cls.name, kEagerRuns, canon.tok_hash.c_str(), canon.logit_hash.c_str());
      canons.push_back(std::move(canon));
    }

    setenv("GUFO_GRAPH_DECODE", "1", 1);
    auto graph = Load(path);
    for (std::size_t ci = 0; ci < classes.size(); ++ci) {
      const auto prompt = PromptTokens(*graph, classes[ci].prompt);
      for (int r = 0; r < kGraphRuns; ++r) {
        Run run = CollectGreedy(*graph, prompt, kTokens);
        const std::string th = HashVec(run.tokens);
        const std::string lh = HashVec(run.logits);
        if (th != canons[ci].tok_hash || lh != canons[ci].logit_hash) {
          const long dt = FirstDiffTok(run.tokens, canons[ci].run.tokens);
          const long df = FirstDiffFloat(run.logits, canons[ci].run.logits);
          std::printf("DETERMINISM DIVERGES leg=graph class=%s run=%d "
                      "first_diff_token=%ld first_diff_logit=%ld\n",
                      classes[ci].name, r, dt, df);
          Require(false, std::string("graph vs eager divergence on ") + classes[ci].name);
        }
        std::printf("DETERMINISM graph %s run=%d tokens_sha256=%s logits_sha256=%s MATCHES_EAGER\n",
                    classes[ci].name, r, th.c_str(), lh.c_str());
      }
      std::printf("DETERMINISM graph %s runs=%d IDENTICAL_TO_EAGER\n",
                  classes[ci].name, kGraphRuns);
    }
    unsetenv("GUFO_GRAPH_DECODE");

    {
      const auto prompt = PromptTokens(*eager, classes[0].prompt);
      std::string canon_hash;
      std::vector<std::int32_t> canon;
      for (int r = 0; r < 10; ++r) {
        const auto out = CollectSampled(*eager, prompt, kTokens);
        const std::string th = HashVec(out);
        if (r == 0) {
          canon_hash = th;
          canon = out;
        } else if (th != canon_hash) {
          std::printf("DETERMINISM DIVERGES leg=sampled_seeded class=prose run=%d first_diff_token=%ld\n",
                      r, FirstDiffTok(out, canon));
          Require(false, "seeded sampled nondeterminism on prose");
        }
        std::printf("DETERMINISM sampled_seeded prose run=%d tokens_sha256=%s\n", r, th.c_str());
      }
      std::printf("DETERMINISM sampled_seeded prose runs=10 IDENTICAL tokens_sha256=%s\n", canon_hash.c_str());
    }

    std::printf("DETERMINISM GATE PASS\n");
  });
}
