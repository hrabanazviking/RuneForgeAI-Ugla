// F16-LOOP-01 grading harness (Stage 1): runs looped-recurrent-depth
// arms over JSONL fixtures and emits results JSONL. Not a ctest gate;
// it is a tool the coordinator drives arm by arm.
//
// GENERATION mode:
//   gemma4_loop_grade --model GGUF --mode gen --fixture F.jsonl
//       --out R.jsonl [--passes 1|2] [--omega W] [--max-context N]
//   Fixture rows: {"id": ..., "prompt": ..., "cap_tokens": N}.
//   Greedy decoding (temperature 0, seed 42 -- the sampler is greedy
//   by construction at temperature 0, so the seed is inert and is
//   recorded for fixture parity). Prompts are rendered with the
//   built-in chat template exactly as the extension tests render
//   them, so RAW MODEL OUTPUT is what is graded and compared.
//   Per-problem output row: generated token ids + decoded text,
//   token counts, TTFT (the Sync/prefill wall time), decode tok/s
//   and the process peak RSS (VmHWM) at that point.
//
// FIDELITY mode (teacher-forced):
//   gemma4_loop_grade --model GGUF --mode fidelity --fixture F.jsonl
//       --out R.jsonl [--passes P] [--omega W]
//       [--ref-model GGUF] [--ref-passes P] [--ref-omega W]
//   Fixture rows: {"id": ..., "prompt": ..., "continuation": ...}.
//   Both arms teacher-force prompt+continuation; per row position the
//   next-token distributions are compared: top-1 agreement fraction
//   and mean KL(ref || arm) per prompt, plus an __aggregate__ row.
//   --ref-model defaults to --model (e.g. looped arm vs the same
//   weights unlooped, or an IQ rung arm vs the Q8_0 stock oracle).
//
// MTP and the prefix cache are off in this harness by construction:
// no drafter is loaded (Model::Load also refuses loop passes > 1
// with speculation), and every problem runs in a fresh session.
// Exits 77 without a model, 2 on usage errors.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "engine.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

namespace {

std::string JsonEscape(const std::string& s) {
  std::string out;
  for (const char ch : s) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
          out += buf;
        } else {
          out += ch;
        }
    }
  }
  return out;
}

// Minimal JSONL field extraction for flat fixture objects: string
// fields with standard escapes, and integer fields. Fixtures are
// house-generated flat objects; anything richer is out of scope.
bool JsonStringField(const std::string& line, const std::string& key,
                     std::string* out) {
  const std::string pat = "\"" + key + "\"";
  std::size_t at = line.find(pat);
  if (at == std::string::npos) return false;
  at = line.find(':', at + pat.size());
  if (at == std::string::npos) return false;
  ++at;
  while (at < line.size() && (line[at] == ' ' || line[at] == '\t')) ++at;
  if (at >= line.size() || line[at] != '"') return false;
  ++at;
  out->clear();
  while (at < line.size()) {
    const char ch = line[at++];
    if (ch == '"') return true;
    if (ch == '\\' && at < line.size()) {
      const char esc = line[at++];
      switch (esc) {
        case 'n': *out += '\n'; break;
        case 'r': *out += '\r'; break;
        case 't': *out += '\t'; break;
        case '/': *out += '/'; break;
        case '\\': *out += '\\'; break;
        case '"': *out += '"'; break;
        case 'u': {
          if (at + 4 > line.size()) return false;
          unsigned cp = 0;
          for (int i = 0; i < 4; ++i) {
            const char h = line[at++];
            cp *= 16;
            cp += (h >= '0' && h <= '9') ? unsigned(h - '0')
                  : (h >= 'a' && h <= 'f') ? unsigned(h - 'a' + 10)
                                           : unsigned(h - 'A' + 10);
          }
          if (cp < 0x80) {
            *out += static_cast<char>(cp);
          } else if (cp < 0x800) {
            *out += static_cast<char>(0xC0 | (cp >> 6));
            *out += static_cast<char>(0x80 | (cp & 0x3F));
          } else {
            *out += static_cast<char>(0xE0 | (cp >> 12));
            *out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            *out += static_cast<char>(0x80 | (cp & 0x3F));
          }
          break;
        }
        default: *out += esc; break;
      }
    } else {
      *out += ch;
    }
  }
  return false;
}

bool JsonIntField(const std::string& line, const std::string& key,
                  long* out) {
  const std::string pat = "\"" + key + "\"";
  std::size_t at = line.find(pat);
  if (at == std::string::npos) return false;
  at = line.find(':', at + pat.size());
  if (at == std::string::npos) return false;
  ++at;
  while (at < line.size() && (line[at] == ' ' || line[at] == '\t')) ++at;
  if (at >= line.size()) return false;
  char* end = nullptr;
  const long v = std::strtol(line.c_str() + at, &end, 10);
  if (end == line.c_str() + at) return false;
  *out = v;
  return true;
}

struct FixtureRow {
  std::string id;
  std::string prompt;
  std::string continuation;
  long cap_tokens = 0;
};

std::vector<FixtureRow> ReadFixture(const std::string& path) {
  std::ifstream in(path);
  Require(in.good(), "cannot open fixture " + path);
  std::vector<FixtureRow> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    FixtureRow row;
    Require(JsonStringField(line, "prompt", &row.prompt),
            "fixture row lacks a prompt string: " + line.substr(0, 80));
    if (!JsonStringField(line, "id", &row.id)) {
      row.id = "row" + std::to_string(rows.size());
    }
    JsonStringField(line, "continuation", &row.continuation);
    JsonIntField(line, "cap_tokens", &row.cap_tokens);
    rows.push_back(std::move(row));
  }
  return rows;
}

std::uint64_t PeakRssKb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      return std::strtoull(line.c_str() + 6, nullptr, 10);
    }
  }
  return 0;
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

std::shared_ptr<g4::Model> Load(const std::string& path,
                                std::uint32_t passes, double omega,
                                std::uint32_t max_context) {
  std::string error;
  g4::ModelOptions options;
  options.max_context = max_context;
  options.prefill_chunk = 2048;
  options.max_logit_rows = 64;
  options.loop_passes = passes;
  options.loop_omega = omega;
  auto model = g4::Model::Load(path, options, &error);
  Require(model != nullptr, error);
  return model;
}

int RunGen(const std::string& model_path, std::uint32_t passes, double omega,
           std::uint32_t max_context, const std::vector<FixtureRow>& rows,
           std::ofstream& out) {
  auto model = Load(model_path, passes, omega, max_context);
  for (const FixtureRow& row : rows) {
    const auto prompt = PromptTokens(*model, row.prompt);
    const std::size_t cap =
        row.cap_tokens > 0 ? static_cast<std::size_t>(row.cap_tokens) : 128;
    std::string error;
    auto session = model->CreateSession(0, &error);
    Require(session != nullptr, error);
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    Require(session->Sync(prompt, &error), error);
    const auto t1 = Clock::now();
    gufo::sampling::SamplingConfig config;
    config.temperature = 0.0F;  // greedy
    config.seed = 42;
    gufo::sampling::SamplerState sampler(config, {});
    std::vector<std::int32_t> gen;
    bool stopped = false;
    while (gen.size() < cap && !stopped) {
      g4::Session::DecodeResult step;
      Require(session->DecodeStep(2, sampler, &step, &error), error);
      if (step.tokens.empty()) break;
      for (const auto token : step.tokens) {
        gen.push_back(static_cast<std::int32_t>(token));
        if (gen.size() >= cap) break;
      }
      stopped = step.stop;
    }
    const auto t2 = Clock::now();
    const double ttft_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double decode_s = std::chrono::duration<double>(t2 - t1).count();
    const double tok_s =
        decode_s > 0 ? static_cast<double>(gen.size()) / decode_s : 0.0;
    std::vector<g4::TokenId> gen_ids(gen.begin(), gen.end());
    const std::string text = model->Decode(gen_ids);
    out << "{\"id\": \"" << JsonEscape(row.id) << "\", \"mode\": \"gen\""
        << ", \"passes\": " << passes << ", \"omega\": " << omega
        << ", \"prompt_tokens\": " << prompt.size()
        << ", \"gen_tokens\": " << gen.size() << ", \"gen_token_ids\": [";
    for (std::size_t i = 0; i < gen.size(); ++i) {
      out << (i ? ", " : "") << gen[i];
    }
    out << "], \"text\": \"" << JsonEscape(text) << "\""
        << ", \"ttft_ms\": " << ttft_ms
        << ", \"decode_tok_s\": " << tok_s
        << ", \"peak_mem_kb\": " << PeakRssKb() << "}\n";
    out.flush();
    std::fprintf(stderr, "loop_grade gen %s: %zu tokens, %.2f tok/s\n",
                 row.id.c_str(), gen.size(), tok_s);
  }
  return 0;
}

struct FidStats {
  std::size_t rows{0};
  std::size_t top1{0};
  double mean_kl{0.0};
};

FidStats CompareChunk(const float* ref, const float* arm, std::size_t rows,
                      std::size_t vocab) {
  FidStats s;
  s.rows = rows;
  for (std::size_t r = 0; r < rows; ++r) {
    const float* a = ref + r * vocab;
    const float* b = arm + r * vocab;
    double ma = -INFINITY, mb = -INFINITY;
    std::size_t aa = 0, ab = 0;
    for (std::size_t i = 0; i < vocab; ++i) {
      if (a[i] > ma) { ma = a[i]; aa = i; }
      if (b[i] > mb) { mb = b[i]; ab = i; }
    }
    if (aa == ab) ++s.top1;
    double za = 0.0, zb = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
      za += std::exp(a[i] - ma);
      zb += std::exp(b[i] - mb);
    }
    const double la = std::log(za) + ma, lb = std::log(zb) + mb;
    double kl = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
      const double pa = a[i] - la;
      kl += std::exp(pa) * (pa - (b[i] - lb));
    }
    s.mean_kl += kl / static_cast<double>(rows);
  }
  return s;
}

int RunFidelity(const std::string& model_path, std::uint32_t passes,
                double omega, const std::string& ref_path,
                std::uint32_t ref_passes, double ref_omega,
                std::uint32_t max_context,
                const std::vector<FixtureRow>& rows, std::ofstream& out) {
  auto arm = Load(model_path, passes, omega, max_context);
  auto ref = Load(ref_path, ref_passes, ref_omega, max_context);
  const std::size_t vocab = arm->VocabSize();
  Require(ref->VocabSize() == vocab, "fidelity arms disagree on vocab");
  FidStats total;
  for (const FixtureRow& row : rows) {
    Require(!row.continuation.empty(),
            "fidelity row lacks a continuation: " + row.id);
    auto seq = PromptTokens(*arm, row.prompt);
    const auto cont = arm->Tokenize(row.continuation);
    seq.insert(seq.end(), cont.begin(), cont.end());
    Require(seq.size() >= 2, "fidelity sequence too short: " + row.id);
    std::string error;
    auto sa = arm->CreateSession(0, &error);
    Require(sa != nullptr, error);
    auto sr = ref->CreateSession(0, &error);
    Require(sr != nullptr, error);
    FidStats agg;
    constexpr std::size_t kChunk = 16;
    std::vector<float> la, lb;
    for (std::size_t begin = 0; begin < seq.size(); begin += kChunk) {
      const std::size_t count = std::min(kChunk, seq.size() - begin);
      Require(sa->EvaluateAll(std::span(seq).subspan(begin, count), &la,
                              &error),
              error);
      Require(sr->EvaluateAll(std::span(seq).subspan(begin, count), &lb,
                              &error),
              error);
      // Rows [begin, begin+count) predict tokens begin+1..; the last
      // row of the sequence predicts nothing in the fixture.
      const std::size_t usable =
          begin + count < seq.size() ? count : count - 1;
      if (usable == 0) continue;
      const FidStats part = CompareChunk(lb.data(), la.data(), usable, vocab);
      agg.rows += part.rows;
      agg.top1 += part.top1;
      agg.mean_kl += part.mean_kl * static_cast<double>(part.rows);
    }
    Require(agg.rows > 0, "fidelity row produced no rows: " + row.id);
    agg.mean_kl /= static_cast<double>(agg.rows);
    total.rows += agg.rows;
    total.top1 += agg.top1;
    total.mean_kl += agg.mean_kl * static_cast<double>(agg.rows);
    out << "{\"id\": \"" << JsonEscape(row.id)
        << "\", \"mode\": \"fidelity\", \"passes\": " << passes
        << ", \"omega\": " << omega << ", \"ref_passes\": " << ref_passes
        << ", \"ref_omega\": " << ref_omega << ", \"rows\": " << agg.rows
        << ", \"top1_agree\": "
        << (static_cast<double>(agg.top1) / static_cast<double>(agg.rows))
        << ", \"mean_kl\": " << agg.mean_kl << "}\n";
    out.flush();
    std::fprintf(stderr, "loop_grade fidelity %s: rows=%zu top1=%zu kl=%.6g\n",
                 row.id.c_str(), agg.rows, agg.top1, agg.mean_kl);
  }
  if (total.rows > 0) {
    total.mean_kl /= static_cast<double>(total.rows);
    out << "{\"id\": \"__aggregate__\", \"mode\": \"fidelity\""
        << ", \"passes\": " << passes << ", \"omega\": " << omega
        << ", \"ref_passes\": " << ref_passes
        << ", \"ref_omega\": " << ref_omega << ", \"rows\": " << total.rows
        << ", \"top1_agree\": "
        << (static_cast<double>(total.top1) / static_cast<double>(total.rows))
        << ", \"mean_kl\": " << total.mean_kl << "}\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, ref_model, mode, fixture, out_path;
  std::uint32_t passes = 1, ref_passes = 1, max_context = 4096;
  double omega = 0.0, ref_omega = 0.0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc) std::exit(2);
      return argv[++i];
    };
    if (arg == "--model") model = value();
    else if (arg == "--ref-model") ref_model = value();
    else if (arg == "--mode") mode = value();
    else if (arg == "--fixture") fixture = value();
    else if (arg == "--out") out_path = value();
    else if (arg == "--passes") passes = std::stoul(value());
    else if (arg == "--ref-passes") ref_passes = std::stoul(value());
    else if (arg == "--omega") omega = std::stod(value());
    else if (arg == "--ref-omega") ref_omega = std::stod(value());
    else if (arg == "--max-context") max_context = std::stoul(value());
    else std::exit(2);
  }
  if (model.empty()) {
    const char* env = std::getenv("GUFO_GEMMA4_MODEL");
    if (env && *env) model = env;
  }
  if (model.empty() || fixture.empty() || out_path.empty() ||
      (mode != "gen" && mode != "fidelity")) {
    std::fprintf(stderr,
                 "usage: gemma4_loop_grade --model GGUF --mode gen|fidelity "
                 "--fixture F.jsonl --out R.jsonl [--passes N] [--omega W] "
                 "[--ref-model GGUF] [--ref-passes N] [--ref-omega W]\n");
    return model.empty() ? 77 : 2;
  }
  if (ref_model.empty()) ref_model = model;
  int rc = 0;
  const int run_rc = gemma4_test::Run([&] {
    const auto rows = ReadFixture(fixture);
    Require(!rows.empty(), "fixture has no rows: " + fixture);
    std::ofstream out(out_path);
    Require(out.good(), "cannot open out " + out_path);
    if (mode == "gen") {
      rc = RunGen(model, passes, omega, max_context, rows, out);
    } else {
      rc = RunFidelity(model, passes, omega, ref_model, ref_passes, ref_omega,
                       max_context, rows, out);
    }
  });
  return run_rc != 0 ? run_rc : rc;
}
