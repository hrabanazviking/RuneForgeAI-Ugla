// F16-094: BF16-expansion cache, generalized -- the llama prefill
// dequant fallback. Audit finding: LlamaGpuForward::Prefill chunks
// at max_batch (4096) and the serve runner feeds prompts as
// successive Prefill calls, while GemmDeq re-dequantized every
// weight tensor into the shared fp32 scratch on EVERY chunk of
// EVERY call -- the same repeated-expansion defect item 2's session
// cache removed on the Qwen path (sr2). The fix generalizes that
// pattern: a session-lifetime (Impl-lifetime) cache of fp32
// expansions keyed by uploaded device pointer (+type+elements
// guard), budgeted like the Qwen cache (GUFO_BF16_CACHE_MB, 0
// disables to the exact scratch path).
//
// Gate: (a) profile counters prove the repetition removed -- a
// 5000-token prefill is 2 chunks, so each of the 7 per-layer GEMM
// tensors must miss exactly once (chunk 1) and hit on chunk 2 and
// on every chunk of a second identical prefill; (b) outputs are
// BYTE-IDENTICAL: logits and last-hidden memcmp-equal across the
// cold (cache-filling), warm (all-hit), and cache-disabled (old
// scratch path) prefills of the same prompt. A cached expansion is
// a pure function of immutable bytes, so any byte difference is a
// defect, not rounding.
//
// Other audit candidates (recorded in F16-094_RECORD.md): Qwen
// prefill -- already cached by sr2, present in this tree; gemma4
// PLE projections -- input is per-token hidden state, output is not
// chunk-invariant, nothing cacheable; gemma4 prefill quant GEMM --
// dequant is fused in-kernel, no expansion buffer exists to cache;
// llama weight uploads -- already once-per-session (Impl::uploaded).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/llama/gpu_forward.hpp"
#include "src/models/llama/weights.hpp"

namespace {
int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++failures;
}
double NowS() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
}  // namespace

int main() {
  using namespace gufo::models::llama;
  const char* dir = std::getenv("GUFO_LLAMA_FIXTURE_DIR");
  const std::string base = dir ? dir : "/home/volmarr/src/gufo-fixtures-models";
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(
      base + "/SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf", &err);
  if (!reader) { std::printf("skip: %s\n", err.c_str()); return 77; }
  auto w = LlamaModelWeights::LoadFromGguf(*reader, &err);
  Expect(w.has_value(), "bind: " + err);
  if (!w) return 1;
  const std::uint64_t per_chunk =
      7ULL * w->config.num_layers;  // q,k,v,o,gate,up,down per layer
  std::vector<std::uint32_t> prompt(5000);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<std::uint32_t>((i * 7 + 13) % 900 + 1);
  const std::size_t vocab = w->config.vocab_size;
  std::vector<float> logits_cold(vocab), logits_warm(vocab),
      logits_off(vocab);
  std::vector<float> hidden_cold, hidden_warm, hidden_off;

  LlamaGpuForward gpu(*w, 8192, &err);
  if (!gpu.Valid()) {
    std::printf("skip: gpu forward unavailable: %s\n", err.c_str());
    return 77;
  }
  double t0 = NowS();
  Expect(gpu.Prefill(prompt, logits_cold, &err), "cold prefill: " + err);
  const double cold_s = NowS() - t0;
  hidden_cold.assign(gpu.LastHidden().begin(), gpu.LastHidden().end());
  auto st = gpu.GetDequantCacheStats();
  std::printf("cold: misses %llu hits %llu fallbacks %llu entries %zu "
              "bytes %zu time %.3f s\n",
              (unsigned long long)st.misses, (unsigned long long)st.hits,
              (unsigned long long)st.fallbacks, st.entries, st.bytes,
              cold_s);
  Expect(st.misses == per_chunk, "cold: one miss per GEMM tensor");
  Expect(st.hits == per_chunk, "cold: chunk 2 served entirely by cache");
  Expect(st.fallbacks == 0, "cold: no scratch fallbacks");
  Expect(st.entries == per_chunk, "cold: entries == tensors");

  gpu.Reset();
  t0 = NowS();
  Expect(gpu.Prefill(prompt, logits_warm, &err), "warm prefill: " + err);
  const double warm_s = NowS() - t0;
  hidden_warm.assign(gpu.LastHidden().begin(), gpu.LastHidden().end());
  st = gpu.GetDequantCacheStats();
  std::printf("warm: misses %llu hits %llu fallbacks %llu time %.3f s\n",
              (unsigned long long)st.misses, (unsigned long long)st.hits,
              (unsigned long long)st.fallbacks, warm_s);
  Expect(st.misses == per_chunk, "warm: no new misses");
  Expect(st.hits == 3 * per_chunk, "warm: both chunks hit");
  Expect(std::memcmp(logits_cold.data(), logits_warm.data(),
                     vocab * sizeof(float)) == 0,
         "logits cold vs warm BYTE-IDENTICAL");
  Expect(std::memcmp(hidden_cold.data(), hidden_warm.data(),
                     hidden_cold.size() * sizeof(float)) == 0,
         "last-hidden cold vs warm BYTE-IDENTICAL");

  setenv("GUFO_BF16_CACHE_MB", "0", 1);
  LlamaGpuForward gpu_off(*w, 8192, &err);
  if (!gpu_off.Valid()) {
    std::printf("skip: disabled forward unavailable: %s\n", err.c_str());
    return 77;
  }
  t0 = NowS();
  Expect(gpu_off.Prefill(prompt, logits_off, &err),
         "disabled prefill: " + err);
  const double off_s = NowS() - t0;
  unsetenv("GUFO_BF16_CACHE_MB");
  hidden_off.assign(gpu_off.LastHidden().begin(), gpu_off.LastHidden().end());
  const auto stoff = gpu_off.GetDequantCacheStats();
  std::printf("disabled (pre-fix path): hits %llu misses %llu time %.3f s; "
              "dequant launches per 5000-token prefill: uncached %llu, "
              "cached cold %llu, cached warm 0\n",
              (unsigned long long)stoff.hits,
              (unsigned long long)stoff.misses, off_s,
              (unsigned long long)(2 * per_chunk),
              (unsigned long long)per_chunk);
  Expect(stoff.hits == 0 && stoff.misses == 0 && stoff.entries == 0,
         "disabled: cache fully off, exact scratch path");
  Expect(std::memcmp(logits_cold.data(), logits_off.data(),
                     vocab * sizeof(float)) == 0,
         "logits cached vs disabled BYTE-IDENTICAL");
  Expect(std::memcmp(hidden_cold.data(), hidden_off.data(),
                     hidden_cold.size() * sizeof(float)) == 0,
         "last-hidden cached vs disabled BYTE-IDENTICAL");
  std::printf("profile: cold %.3f s, warm %.3f s, disabled %.3f s "
              "(warm saves %.1f%% of the disabled path)\n",
              cold_s, warm_s, off_s,
              off_s > 0 ? 100.0 * (off_s - warm_s) / off_s : 0.0);
  std::printf("F16-094 dequant cache %s (failures %d)\n",
              failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
