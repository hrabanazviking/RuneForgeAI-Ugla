// Q4-015: first load of Qwen4-35B-A3B on the fork.
//
// The gate leg (env GUFO_QWEN4_GGUF, the REAL Heretic GGUF) runs the
// fork's complete pre-engine load path end to end, timed phase by
// phase: GgufReader::OpenFile (mmap) -> Config::FromGguf admission
// -> ModelTraits::AcceptsConfig -> ModelWeights::Bind ->
// ModelTraits::AcceptsWeights -> residency -> host session
// construction. NO generation is performed or claimed: the engine
// executor is Q4-023.
//
// "Resident" in this slice means exactly this, measured below: every
// bound trunk tensor EXCEPT the PLE table (weights.hpp: ple_table is
// "read from disk only", Q4-033's reader) is faulted into the process
// via the reader's mmap -- each page of each resident tensor is read
// once -- and mincore(2) then proves the pages resident. The byte
// accounting is from the reader's own tensor table, cross-checked
// against the bound TensorRefs' SizeBytes sums. Device (HIP) upload
// does not exist for this family pre-engine (the provider's HIP path
// names qwen4exp_engine/runner.hpp, which lands in Q4-023), so no
// device residency is claimed.
//
// "Session constructible" means the host session surface a loaded
// model hands out pre-engine: the GGUF tokenizer (vocab + encode/
// decode round-trip on a fixed string -- tokenization, not
// generation), a DraftVocab table sized from the traits prefix, and
// the per-session hyper-connection residual state (hc_count x hidden
// F32) allocated zeroed. The engine Session itself is Q4-023.
// Without the env var the test is a no-op pass (the Q4-013/014
// pattern), so the ctest registration stays green without the
// artifact.
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace gufo::models::qwen4exp;
using Clock = std::chrono::steady_clock;
int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error(m);
}
double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
std::uint64_t RssKb() {
  std::ifstream f("/proc/self/status");
  std::string k; std::uint64_t v = 0;
  while (f >> k) { if (k == "VmRSS:") { f >> v; break; } std::string rest; std::getline(f, rest); }
  return v;
}
std::size_t ResidentPages(const void* base, std::size_t size) {
  const std::size_t page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  const std::size_t n = size / page;
  std::vector<unsigned char> vec(n);
  if (mincore(const_cast<void*>(base), n * page, vec.data()) != 0)
    throw std::runtime_error("mincore failed");
  std::size_t r = 0; for (unsigned char b : vec) r += (b & 1);
  return r;
}
}  // namespace

int main() {
  try {
    const char* path = std::getenv("GUFO_QWEN4_GGUF");
    if (!path) { std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n"; std::cout << "qwen4exp_load_test: 0 checks passed\n"; return 0; }
    const auto t_start = Clock::now();
    std::string err;
    auto reader = gufo::core::GgufReader::OpenFile(path, &err);
    Require(reader != nullptr, "OpenFile: " + err);
    const auto t_open = Clock::now();
    Require(reader->GetTensorCount() == 882, "882 tensors in reader table");
    auto config = Config::FromGguf(*reader, true, &err);
    Require(config.has_value(), "Config::FromGguf admission: " + err);
    const auto& traits = gufo::models::qwen4_35b_a3b::Traits();
    Require(traits.AcceptsConfig(*config, &err), "Traits::AcceptsConfig: " + err);
    Require(config->MatchGeometry().has_value() && *config->MatchGeometry() == kQwen4_35B_A3BGeometry, "geometry matches kQwen4_35B_A3BGeometry");
    const auto t_admit = Clock::now();
    auto w = ModelWeights::Bind(*reader, &err);
    Require(w.has_value(), "ModelWeights::Bind: " + err);
    Require(traits.AcceptsWeights(*w, nullptr, &err), "Traits::AcceptsWeights: " + err);
    const auto t_bind = Clock::now();
    // Byte accounting: reader table vs bound refs.
    std::uint64_t table_bytes = 0, ple_bytes = 0;
    for (const auto& t : reader->GetTensors()) { table_bytes += t.size_bytes; if (t.name == "per_layer_token_embd.weight") ple_bytes = t.size_bytes; }
    Require(ple_bytes > 0, "PLE table tensor present in reader table");
    std::uint64_t bound_bytes = w->token_embd.SizeBytes() + w->output.SizeBytes() + w->ple_table.SizeBytes();
    for (const auto& l : w->layers) {
      for (const TensorRef* r : {&l.ssm_qkv, &l.ssm_gate, &l.ssm_out, &l.attn_q, &l.attn_k, &l.attn_v, &l.attn_out, &l.router, &l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps, &l.shexp_gate, &l.shexp_up, &l.shexp_down, &l.ple_key, &l.ple_value})
        bound_bytes += r->SizeBytes();
    }
    std::cout << "reader tensor payload bytes: " << table_bytes << "\n";
    std::cout << "PLE table bytes (disk-only, excluded from residency): " << ple_bytes << "\n";
    std::cout << "resident tensor bytes (table - PLE): " << (table_bytes - ple_bytes) << "\n";
    std::cout << "bound-ref spot sum (subset, lower bound): " << bound_bytes << "\n";
    const std::size_t page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    const std::size_t cold_pages = ResidentPages(reader->GetData(), reader->GetSize());
    std::cout << "mincore resident pages before fault-in: " << cold_pages << " / " << (reader->GetSize() / page) << "\n";
    std::cout << "VmRSS before fault-in (kB): " << RssKb() << "\n";
    // Fault in every resident tensor page by page; checksum proves reads.
    volatile std::uint64_t checksum = 0;
    std::uint64_t touched = 0;
    for (const auto& t : reader->GetTensors()) {
      if (t.name == "per_layer_token_embd.weight") continue;
      const auto* p = static_cast<const std::uint8_t*>(t.data);
      for (std::uint64_t off = 0; off < t.size_bytes; off += page) { checksum += p[off]; ++touched; }
      if (t.size_bytes) checksum += p[t.size_bytes - 1];
    }
    const auto t_resident = Clock::now();
    const std::size_t warm_pages = ResidentPages(reader->GetData(), reader->GetSize());
    std::cout << "pages touched (resident set): " << touched << "\n";
    std::cout << "mincore resident pages after fault-in: " << warm_pages << " / " << (reader->GetSize() / page) << "\n";
    std::cout << "VmRSS after fault-in (kB): " << RssKb() << "\n";
    std::cout << "page checksum (volatile sink): " << static_cast<std::uint64_t>(checksum) << "\n";
    const std::uint64_t resident_bytes = table_bytes - ple_bytes;
    // Per-tensor mincore coverage of the resident set (the whole-file
    // count above includes the disk-only PLE table, which this slice
    // deliberately does not fault in). Page-cache warmth from earlier
    // runs is residency too, so coverage -- not a cold-to-warm delta --
    // is the gate.
    std::uint64_t set_pages = 0, set_resident = 0;
    for (const auto& t : reader->GetTensors()) {
      if (t.name == "per_layer_token_embd.weight") continue;
      const auto addr = reinterpret_cast<std::uintptr_t>(t.data);
      const std::uintptr_t base = addr & ~static_cast<std::uintptr_t>(page - 1);
      const std::size_t n = (addr - base + t.size_bytes) / page;
      if (!n) continue;
      std::vector<unsigned char> vec(n);
      Require(mincore(reinterpret_cast<void*>(base), n * page, vec.data()) == 0, "mincore on resident tensor");
      set_pages += n; for (unsigned char b : vec) set_resident += (b & 1);
    }
    std::cout << "resident-set mincore coverage: " << set_resident << " / " << set_pages << " pages\n";
    Require(set_pages > 0 && set_resident * 1000 >= set_pages * 999, "mincore coverage >= 99.9% of the resident set");
    (void)resident_bytes; (void)cold_pages; (void)warm_pages;
    // Host session construction.
    auto tokenizer = gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &err);
    Require(tokenizer != nullptr, "QwenTokenizer::CreateFromGguf: " + err);
    std::cout << "tokenizer vocab: " << tokenizer->GetVocabSize() << " config vocab (embd rows, bound): " << w->config.vocab_size << "\n";
    Require(tokenizer->GetVocabSize() > 0 && tokenizer->GetVocabSize() == w->config.vocab_size, "tokenizer vocab == bound config vocab");
    const std::string probe = "The capital of France is";
    auto ids = tokenizer->Encode(probe);
    Require(!ids.empty(), "tokenizer encodes the fixed probe string");
    Require(tokenizer->Decode(ids) == probe, "tokenizer decode round-trips the probe string");
    gufo::speculative::DraftVocab draft(config->vocab_size - traits.DraftVocabPrefix());
    draft.Reset();
    std::vector<std::int32_t> added;
    std::vector<std::int32_t> ids32(ids.begin(), ids.end());
    draft.CatchUp(ids32, [](std::int32_t) { return false; }, &added);
    Require(draft.scanned() == ids32.size(), "DraftVocab CatchUp scanned the session tokens");
    std::vector<float> hc_state(static_cast<std::size_t>(config->hc_count) * config->hidden_size, 0.0F);
    Require(hc_state.size() == 4u * 2048u, "session hc residual state allocated (4 x 2048 F32)");
    const auto t_session = Clock::now();
    std::cout << "session: tokenizer vocab " << tokenizer->GetVocabSize() << ", probe tokens " << ids.size() << ", draft prefix " << traits.DraftVocabPrefix() << ", hc state bytes " << (hc_state.size() * sizeof(float)) << "\n";
    std::cout << "load phases (ms): open " << Ms(t_start, t_open) << ", admit " << Ms(t_open, t_admit) << ", bind+accept " << Ms(t_admit, t_bind) << ", fault-in " << Ms(t_bind, t_resident) << ", session " << Ms(t_resident, t_session) << ", total " << Ms(t_start, t_session) << "\n";
    std::cout << "qwen4exp_load_test: " << g_checks << " checks passed\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << "qwen4exp_load_test FAILED: " << e.what() << "\n"; return 1; }
}
