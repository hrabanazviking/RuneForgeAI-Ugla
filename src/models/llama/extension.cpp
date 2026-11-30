#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

#include "src/families/llama/text/tokenizer.hpp"
#include "src/models/llama/forward.hpp"
#include "src/models/llama/gpu_forward.hpp"
#include "src/models/llama/probe.hpp"
#include "src/models/llama/runner.hpp"
#include "src/models/llama/weights.hpp"

namespace gufo::models::llama {
namespace {

using Clock = std::chrono::steady_clock;
double Seconds(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

std::uint32_t Argmax(std::span<const float> v) {
  return static_cast<std::uint32_t>(
      std::max_element(v.begin(), v.end()) - v.begin());
}

// Greedy when temperature <= 0; otherwise temperature + top-k/top-p
// sampling with a seeded PRNG (the driver's own sampler; the serve
// runner in runner.cpp uses the shared sampler instead).
std::uint32_t Pick(std::span<const float> logits,
                   const sampling::SamplingConfig& cfg, std::mt19937_64& rng) {
  if (cfg.temperature <= 0.0F) return Argmax(logits);
  std::vector<std::pair<float, std::uint32_t>> cand;
  cand.reserve(logits.size());
  const float inv_t = 1.0F / cfg.temperature;
  float mx = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < logits.size(); ++i) mx = std::max(mx, logits[i]);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    cand.emplace_back(std::exp((logits[i] - mx) * inv_t),
                      static_cast<std::uint32_t>(i));
  }
  std::sort(cand.begin(), cand.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  if (cfg.top_k > 0 && static_cast<std::size_t>(cfg.top_k) < cand.size()) {
    cand.resize(static_cast<std::size_t>(cfg.top_k));
  }
  double total = 0.0;
  for (const auto& c : cand) total += c.first;
  if (cfg.top_p < 1.0F) {
    double acc = 0.0;
    std::size_t keep = 0;
    for (const auto& c : cand) {
      acc += c.first / total;
      ++keep;
      if (acc >= cfg.top_p) break;
    }
    cand.resize(std::max<std::size_t>(keep, 1));
    total = 0.0;
    for (const auto& c : cand) total += c.first;
  }
  std::uniform_real_distribution<double> dist(0.0, total);
  double r = dist(rng);
  for (const auto& c : cand) {
    r -= c.first;
    if (r <= 0.0) return c.second;
  }
  return cand.front().second;
}

// One generation surface over the two forwards: GPU preferred (the
// F4 serving path), CPU when forced or when the GPU surface is
// unavailable in this build -- the choice is printed, never silent.
struct Session {
  std::unique_ptr<LlamaGpuForward> gpu;
  std::unique_ptr<LlamaForward> cpu;
  bool on_gpu = false;
  bool Prefill(std::span<const std::uint32_t> t, std::span<float> l,
                std::string* e) {
    return on_gpu ? gpu->Prefill(t, l, e) : cpu->Prefill(t, l, e);
  }
  bool Decode(std::uint32_t t, std::span<float> l, std::string* e) {
    return on_gpu ? gpu->DecodeStep(t, l, e) : cpu->DecodeStep(t, l, e);
  }
};

std::unique_ptr<Session> MakeSession(const LlamaModelWeights& w, bool force_cpu,
                                     std::string* err,
                                     std::uint32_t max_context = 0) {
  auto s = std::make_unique<Session>();
  if (!force_cpu) {
    std::string gerr;
    auto gpu = std::make_unique<LlamaGpuForward>(w, max_context, &gerr);
    if (gpu->Valid()) {
      s->gpu = std::move(gpu);
      s->on_gpu = true;
      return s;
    }
    std::cerr << "llama: GPU forward unavailable (" << gerr
              << "); using the CPU forward.\n";
  }
  s->cpu = std::make_unique<LlamaForward>(w, max_context);
  return s;
}

int RunGenerate(const ext::TextPromptOptions& opt,
                const core::GgufReader& reader, Clock::time_point load_start,
                bool chat) {
  std::string err;
  const auto weights = LlamaModelWeights::LoadFromGguf(reader, &err);
  if (!weights) {
    std::cerr << "llama: weights binding refused this file: " << err << "\n";
    return 1;
  }
  auto tokenizer = llama_text::LlamaTokenizer::CreateFromGguf(reader, &err);
  if (!tokenizer) {
    std::cerr << "llama: tokenizer refused this file: " << err << "\n";
    return 1;
  }
  std::string prompt_text = opt.prompt_text;
  if (prompt_text.empty() && !opt.prompt_file.empty()) {
    std::ifstream in(opt.prompt_file);
    std::stringstream ss;
    ss << in.rdbuf();
    prompt_text = ss.str();
  }
  if (chat) {
    std::vector<std::pair<std::string, std::string>> messages;
    if (!opt.system_prompt.empty()) {
      messages.emplace_back("system", opt.system_prompt);
    }
    messages.emplace_back("user", prompt_text);
    prompt_text = tokenizer->RenderChat(messages, true, &err);
    if (prompt_text.empty()) {
      std::cerr << "llama: " << err << "\n";
      return 1;
    }
  }
  const double load_seconds = Seconds(load_start, Clock::now());
  std::cout << "[Model Load]: " << load_seconds << " s\n";
  auto session = MakeSession(*weights, opt.force_cpu, &err);
  std::cout << "[Engine]: " << (session->on_gpu ? "GPU (HIP)" : "CPU")
            << "\n";
  // Grading stays RAW-prompt (rule L-7): the prompt driver never
  // template-renders; the chat driver renders the file's own template.
  const auto prompt_tokens = tokenizer->Encode(prompt_text, true);
  if (prompt_tokens.empty()) {
    std::cerr << "llama: prompt tokenized to zero tokens\n";
    return 1;
  }
  const std::size_t vocab = weights->config.vocab_size;
  std::vector<float> logits(vocab);
  const auto t0 = Clock::now();
  if (!session->Prefill(prompt_tokens, logits, &err)) {
    std::cerr << "llama: prefill failed: " << err << "\n";
    return 1;
  }
  const auto t1 = Clock::now();
  std::mt19937_64 rng(opt.sampling.seed >= 0
                          ? static_cast<std::uint64_t>(opt.sampling.seed)
                          : 0x5EEDULL);
  std::vector<std::uint32_t> generated;
  std::uint32_t next = Pick(logits, opt.sampling, rng);
  const auto eos = tokenizer->EosId();
  while (generated.size() < opt.max_tokens) {
    if (next == eos) break;
    generated.push_back(next);
    if (generated.size() >= opt.max_tokens) break;
    if (!session->Decode(next, logits, &err)) {
      std::cerr << "llama: decode failed: " << err << "\n";
      return 1;
    }
    next = Pick(logits, opt.sampling, rng);
  }
  const auto t2 = Clock::now();
  std::cout << tokenizer->Decode(prompt_tokens);
  std::cout << tokenizer->Decode(generated) << "\n";
  const double pp_s = Seconds(t0, t1);
  const double tg_s = Seconds(t1, t2);
  std::cout << "\nGenerated " << generated.size() << " tokens (prompt "
            << prompt_tokens.size() << ") on "
            << (session->on_gpu ? "GPU" : "CPU") << ": pp "
            << (pp_s > 0 ? prompt_tokens.size() / pp_s : 0) << " tok/s, tg "
            << (tg_s > 0 && !generated.empty()
                    ? (generated.size() - 1) / tg_s
                    : 0)
            << " tok/s\n";
  return 0;
}

}  // namespace

int RunLlamaPrompt(const ext::TextPromptOptions& opt,
                   const core::GgufReader& reader,
                   Clock::time_point load_start) {
  return RunGenerate(opt, reader, load_start, false);
}

int RunLlamaChat(const ext::TextPromptOptions& opt,
                 const core::GgufReader& reader,
                 Clock::time_point load_start) {
  return RunGenerate(opt, reader, load_start, true);
}

int RunLlamaBench(const ext::TextBenchOptions& opt,
                  const std::shared_ptr<const core::GgufReader>& reader,
                  Clock::time_point load_start) {
  std::string err;
  const auto weights = LlamaModelWeights::LoadFromGguf(*reader, &err);
  if (!weights) {
    std::cerr << "llama bench: weights binding refused: " << err << "\n";
    return 1;
  }
  auto tokenizer = llama_text::LlamaTokenizer::CreateFromGguf(*reader, &err);
  if (!tokenizer) {
    std::cerr << "llama bench: tokenizer refused: " << err << "\n";
    return 1;
  }
  std::cout << "[Model Load]: " << Seconds(load_start, Clock::now()) << " s\n";
  // Bench prompt: a fixed sentence repeated and truncated (the
  // llama-bench convention of a deterministic token stream).
  const auto seed = tokenizer->Encode(
      "The quick brown fox jumps over the lazy dog. ", false);
  auto make_tokens = [&](std::size_t n) {
    std::vector<std::uint32_t> out;
    out.reserve(n);
    while (out.size() < n) {
      for (auto t : seed) {
        if (out.size() >= n) break;
        out.push_back(t);
      }
    }
    return out;
  };
  const std::size_t vocab = weights->config.vocab_size;
  std::vector<float> logits(vocab);
  for (std::size_t depth : opt.n_depths) {
    for (std::size_t n_prompt : opt.n_prompts) {
      for (std::size_t n_gen : opt.n_gens) {
        const auto bench_ctx = static_cast<std::uint32_t>(
            depth + n_prompt + n_gen + 16);
        auto session = MakeSession(*weights, false, &err, bench_ctx);
        // Warmup: short prefill + a few decode steps.
        {
          const auto warm = make_tokens(32);
          if (!session->Prefill(warm, logits, &err)) {
            std::cerr << "llama bench: warmup failed: " << err << "\n";
            return 1;
          }
          std::uint32_t t = Argmax(logits);
          for (int i = 0; i < 4; ++i) {
            if (!session->Decode(t, logits, &err)) break;
            t = Argmax(logits);
          }
        }
        session = MakeSession(*weights, false, &err, bench_ctx);
        if (depth > 0) {
          const auto filler = make_tokens(depth);
          if (!session->Prefill(filler, logits, &err)) {
            std::cerr << "llama bench: depth prefill failed: " << err << "\n";
            return 1;
          }
        }
        const auto prompt = make_tokens(n_prompt);
        const auto t0 = Clock::now();
        if (!session->Prefill(prompt, logits, &err)) {
          std::cerr << "llama bench: prefill failed: " << err << "\n";
          return 1;
        }
        const auto t1 = Clock::now();
        std::uint32_t next = Argmax(logits);
        for (std::size_t i = 0; i < n_gen; ++i) {
          if (!session->Decode(next, logits, &err)) {
            std::cerr << "llama bench: decode failed: " << err << "\n";
            return 1;
          }
          next = Argmax(logits);
        }
        const auto t2 = Clock::now();
        const double pp = Seconds(t0, t1);
        const double tg = Seconds(t1, t2);
        std::cout << "| llama (SmolLM2) | bench | "
                  << (session->on_gpu ? "ROCm (HIP)" : "CPU") << " | pp"
                  << n_prompt << " (d" << depth << ") | " << std::fixed
                  << std::setprecision(2)
                  << (pp > 0 ? static_cast<double>(n_prompt) / pp : 0)
                  << " t/s |\n";
        std::cout << "| llama (SmolLM2) | bench | "
                  << (session->on_gpu ? "ROCm (HIP)" : "CPU") << " | tg"
                  << n_gen << " (d" << depth << ") | " << std::fixed
                  << std::setprecision(2)
                  << (tg > 0 ? static_cast<double>(n_gen) / tg : 0)
                  << " t/s |\n";
      }
    }
  }
  return 0;
}

}  // namespace gufo::models::llama

void llama_register(gufo::ext::Registry& registry) {
  registry.AddTextProvider({
      .id = "llama",
      .probe = &gufo::models::llama::ProbeLlama,
      .probe_gguf = &gufo::models::llama::ProbeLlamaGguf,
      .create = &gufo::models::llama::CreateLlamaTextRunner,
      .bench_driver = &gufo::models::llama::RunLlamaBench,
      .prompt_driver = &gufo::models::llama::RunLlamaPrompt,
      .chat_driver = &gufo::models::llama::RunLlamaChat,
      .sampling_defaults = nullptr,
  });
}
