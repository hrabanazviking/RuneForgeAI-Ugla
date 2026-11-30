// Probe admission tests for the Llama model extension on synthetic GGUF
// headers, on the qwen_probe_test pattern. No GPU, no model files: the
// synthetic builder is src/models/inkling2/tests/gguf_builder.hpp.
//
// Admission is FACTS-derived (the dense widening slice's rule, never a
// shape list): arch "llama" is claimed iff the dense facts are present
// and internally consistent -- embedding / blocks / ffn / heads /
// kv-heads / rope all present, kv-heads divide heads, head_dim exact
// (key_length, or embedding/heads), value_length == key_length when
// present, rotary_dim even and within head_dim -- and the extracted
// config validates under the same rules (LlamaConfig::IsValid), so the
// probe and the config machinery can never disagree. There is NO
// head_dim dispatch-set restriction in F1: the family has no forward
// kernel yet, and refusing head_dim 64 (the real SmolLM2 geometry)
// would state something false about the file; F3 owns the kernel-side
// question and inherits it in writing (F1 record).
//
// Optional real-artifact checks: when GUFO_LLAMA_PROBE_SMOLLM2_IQ2M_GGUF
// / GUFO_LLAMA_PROBE_SMOLLM2_IQ1S_GGUF name existing files, each must be
// admitted AND its extracted config must carry the census facts of the
// real file (geometry, Q5_K embedding per rule L-5, tied head). Unset or
// absent paths skip.

#include "src/models/llama/probe.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <vector>

#include "src/families/llama/llama_config/llama_config.hpp"
#include "src/models/inkling2/tests/gguf_builder.hpp"

namespace {

using namespace gufo::models::llama;
using namespace inkling2_test;

int g_failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

struct Geom {
  std::uint32_t ffn;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
};

// SmolLM2-1.7B geometry (the real first artifact): ffn 8192, 32 heads,
// 32 kv heads (MHA, GQA ratio 1), head_dim 64.
constexpr Geom kSmol{8192, 32, 32, 64};

std::vector<Kv> Meta(const std::string& arch, std::uint32_t embedding,
                     std::uint32_t blocks, bool full_shape = false,
                     Geom geom = kSmol) {
  std::vector<Kv> kv = {
      {"general.architecture", arch},
      {arch + ".embedding_length", embedding},
      {arch + ".block_count", blocks},
  };
  if (full_shape) {
    kv.push_back({arch + ".feed_forward_length", geom.ffn});
    kv.push_back({arch + ".attention.head_count", geom.heads});
    kv.push_back({arch + ".attention.head_count_kv", geom.kv_heads});
    kv.push_back({arch + ".attention.key_length", geom.head_dim});
    kv.push_back({arch + ".attention.value_length", geom.head_dim});
    kv.push_back({arch + ".context_length", 8192U});
    kv.push_back({arch + ".vocab_size", 49152U});
    kv.push_back({arch + ".rope.dimension_count", geom.head_dim});
    kv.push_back({arch + ".rope.freq_base", 130000.0F});
    kv.push_back({arch + ".attention.layer_norm_rms_epsilon", 1e-5F});
  }
  return kv;
}

bool Probe(const std::vector<Kv>& kv) {
  const auto image = BuildGguf(kv, {});
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenMemory(
      image.data(), image.size(), &error, {.allow_unsized_tensors = true});
  if (!reader) {
    std::fprintf(stderr, "reader failed: %s\n", error.c_str());
    ++g_failures;
    return false;
  }
  return ProbeLlamaGguf(*reader);
}

void TestAdmissions() {
  // (a) The real SmolLM2 geometry: llama / 2048 / 24 layers, full facts.
  CHECK(Probe(Meta("llama", 2048, 24, /*full_shape=*/true)));
  // (b) A GQA geometry (Llama-3-8B class): 4096 hidden, 32 layers,
  // ffn 14336, 32 heads, 8 kv heads, head_dim 128.
  CHECK(Probe(Meta("llama", 4096, 32, true, Geom{14336, 32, 8, 128})));
  // (c) A small geometry (Llama-3.2-1B class): 2048 hidden, 16 layers,
  // ffn 8192, 32 heads, 8 kv heads, head_dim 64.
  CHECK(Probe(Meta("llama", 2048, 16, true, Geom{8192, 32, 8, 64})));
  // (d) head_dim derived exactly when key_length is absent:
  // embedding 2048 / 32 heads = 64.
  {
    auto kv = Meta("llama", 2048, 24, true);
    kv.erase(std::remove_if(kv.begin(), kv.end(), [](const Kv& e) {
               return e.key == "llama.attention.key_length" ||
                      e.key == "llama.attention.value_length";
             }),
             kv.end());
    CHECK(Probe(kv));
  }
}

void TestRefusals() {
  // (e) Wrong architecture with llama-shaped keys.
  CHECK(!Probe(Meta("qwen3", 2048, 24, true)));
  // M1: mistral3 with llama-shaped keys under the llama prefix is NOT
  // this file -- prefix follows the arch, so this shape (mistral3 arch
  // string, llama.* keys) has no mistral3.* facts and refuses.
  {
    auto kv = Meta("llama", 2048, 24, true);
    for (auto& e : kv) {
      if (e.key == "general.architecture") e.value = std::string("mistral3");
    }
    CHECK(!Probe(kv));
  }
  // (f) llama arch but geometry incomplete (no facts beyond
  // embedding/block_count).
  CHECK(!Probe(Meta("llama", 2048, 24)));
  // (g) Missing feed_forward_length.
  {
    auto kv = Meta("llama", 2048, 24, true);
    kv.erase(std::remove_if(kv.begin(), kv.end(), [](const Kv& e) {
               return e.key == "llama.feed_forward_length";
             }),
             kv.end());
    CHECK(!Probe(kv));
  }
  // (h) Missing rope freq_base (rule L-4: rope facts come from the file).
  {
    auto kv = Meta("llama", 2048, 24, true);
    kv.erase(std::remove_if(kv.begin(), kv.end(), [](const Kv& e) {
               return e.key == "llama.rope.freq_base";
             }),
             kv.end());
    CHECK(!Probe(kv));
  }
  // (i) kv heads (12) do not divide heads (32).
  CHECK(!Probe(Meta("llama", 2048, 24, true, Geom{8192, 32, 12, 64})));
  // (j) kv heads exceed heads.
  CHECK(!Probe(Meta("llama", 2048, 24, true, Geom{8192, 32, 64, 64})));
  // (k) value_length != key_length.
  {
    auto kv = Meta("llama", 2048, 24, true);
    for (auto& e : kv) {
      if (e.key == "llama.attention.value_length") e.value = 128U;
    }
    CHECK(!Probe(kv));
  }
  // (l) rotary_dim odd.
  {
    auto kv = Meta("llama", 2048, 24, true);
    for (auto& e : kv) {
      if (e.key == "llama.rope.dimension_count") e.value = 63U;
    }
    CHECK(!Probe(kv));
  }
  // (m) rotary_dim beyond head_dim.
  {
    auto kv = Meta("llama", 2048, 24, true);
    for (auto& e : kv) {
      if (e.key == "llama.rope.dimension_count") e.value = 128U;
    }
    CHECK(!Probe(kv));
  }
  // (n) head_dim not exact: key_length absent and the embedding does
  // not divide by the head count (2000 / 32), so no exact head_dim
  // exists to admit on.
  {
    auto kv = Meta("llama", 2000, 24, true, Geom{8192, 32, 32, 64});
    kv.erase(std::remove_if(kv.begin(), kv.end(), [](const Kv& e) {
               return e.key == "llama.attention.key_length" ||
                      e.key == "llama.attention.value_length" ||
                      e.key == "llama.rope.dimension_count";
             }),
             kv.end());
    CHECK(!Probe(kv));
  }
}

void TestMistral() {
  // (o) mistral3, Ministral-3-3B geometry, plain (no scaling keys):
  // admitted -- scaling absent is a consistent fact set.
  CHECK(Probe(Meta("mistral3", 3072, 26, true, Geom{9216, 32, 8, 128})));
  // (p) mistral3 + the pinned file's YaRN fact set: admitted, and the
  // extracted config carries every scaling fact (rule M-1).
  {
    auto kv = Meta("mistral3", 3072, 26, true, Geom{9216, 32, 8, 128});
    kv.push_back({"mistral3.rope.scaling.type", std::string("yarn")});
    kv.push_back({"mistral3.rope.scaling.factor", 16.0F});
    kv.push_back({"mistral3.rope.scaling.original_context_length", 16384U});
    kv.push_back({"mistral3.rope.scaling.yarn_beta_fast", 32.0F});
    kv.push_back({"mistral3.rope.scaling.yarn_beta_slow", 1.0F});
    kv.push_back({"mistral3.rope.scaling.yarn_log_multiplier", 1.0F});
    kv.push_back({"mistral3.attention.temperature_scale", 0.1F});
    CHECK(Probe(kv));
    const auto image = BuildGguf(kv, {});
    std::string error;
    const auto reader = gufo::core::GgufReader::OpenMemory(
        image.data(), image.size(), &error, {.allow_unsized_tensors = true});
    CHECK(reader != nullptr);
    if (reader) {
      const auto config = ExtractLlamaConfig(*reader);
      CHECK(config.has_value());
      if (config) {
        CHECK(config->architecture == "mistral3");
        CHECK(config->rope_scaling_type == "yarn");
        CHECK(config->rope_scaling_factor == 16.0F);
        CHECK(config->rope_original_context == 16384);
        CHECK(config->yarn_beta_fast == 32.0F);
        CHECK(config->yarn_beta_slow == 1.0F);
        CHECK(config->yarn_log_multiplier == 1.0F);
        CHECK(config->attn_temperature_scale == 0.1F);
      }
    }
  }
  // (q) YaRN named but its factor absent: refuse by name (M-1).
  {
    auto kv = Meta("mistral3", 3072, 26, true, Geom{9216, 32, 8, 128});
    kv.push_back({"mistral3.rope.scaling.type", std::string("yarn")});
    kv.push_back({"mistral3.rope.scaling.original_context_length", 16384U});
    CHECK(!Probe(kv));
  }
  // (r) An unproven scaling curve (linear) refuses by name.
  {
    auto kv = Meta("mistral3", 3072, 26, true, Geom{9216, 32, 8, 128});
    kv.push_back({"mistral3.rope.scaling.type", std::string("linear")});
    kv.push_back({"mistral3.rope.scaling.factor", 16.0F});
    kv.push_back({"mistral3.rope.scaling.original_context_length", 16384U});
    CHECK(!Probe(kv));
  }
  // (s) attn temperature without an original context refuses (the
  // floor scale would be undefined; llama.cpp throws the same way).
  {
    auto kv = Meta("mistral3", 3072, 26, true, Geom{9216, 32, 8, 128});
    kv.push_back({"mistral3.attention.temperature_scale", 0.1F});
    CHECK(!Probe(kv));
  }
}

void TestRealMinistral() {
  const char* path = std::getenv("GUFO_LLAMA_PROBE_MINISTRAL3_Q4KM_GGUF");
  if (path == nullptr || !std::filesystem::exists(path)) {
    std::fprintf(stderr, "llama probe test: ministral3 check skipped (unset/absent)\n");
    return;
  }
  CHECK(ProbeLlama(path));
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(path, &err);
  CHECK(reader != nullptr);
  if (!reader) return;
  const auto config = ExtractLlamaConfig(*reader);
  CHECK(config.has_value());
  if (!config) return;
  // Census of the pinned file (docs/internal/models/ministral3/CENSUS.md).
  CHECK(config->architecture == "mistral3");
  CHECK(config->num_layers == 26);
  CHECK(config->hidden_size == 3072);
  CHECK(config->intermediate_size == 9216);
  CHECK(config->num_attention_heads == 32);
  CHECK(config->num_key_value_heads == 8);
  CHECK(config->head_dim == 128);
  CHECK(config->value_dim == 128);
  CHECK(config->context_length == 262144);
  CHECK(config->rotary_dim == 128);
  CHECK(config->rope_theta == 1000000.0F);
  CHECK(config->vocab_size == 131072);
  CHECK(config->rope_scaling_type == "yarn");
  CHECK(config->rope_scaling_factor == 16.0F);
  CHECK(config->rope_original_context == 16384);
  CHECK(config->attn_temperature_scale == 0.1F);
  CHECK(config->tokenizer_model == "gpt2");
  CHECK(config->bos_token_id == 1);
  CHECK(config->eos_token_id == 2);
  CHECK(config->add_bos_token == true);
  CHECK(config->embedding_type == "Q6_K");
  CHECK(config->tied_embeddings);
  CHECK(!config->has_qk_norm);
}

void TestExtractedConfig() {
  const auto image = BuildGguf(Meta("llama", 2048, 24, true), {});
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenMemory(
      image.data(), image.size(), &error, {.allow_unsized_tensors = true});
  CHECK(reader != nullptr);
  if (!reader) return;
  std::string config_error;
  const auto config = ExtractLlamaConfig(*reader, &config_error);
  if (!config.has_value()) {
    std::fprintf(stderr, "ExtractLlamaConfig refused llama shape: %s\n",
                 config_error.c_str());
  }
  CHECK(config.has_value());
  if (!config) return;
  CHECK(config->architecture == "llama");
  CHECK(config->num_layers == 24);
  CHECK(config->hidden_size == 2048);
  CHECK(config->intermediate_size == 8192);
  CHECK(config->num_attention_heads == 32);
  CHECK(config->num_key_value_heads == 32);
  CHECK(config->head_dim == 64);
  CHECK(config->value_dim == 64);
  CHECK(config->context_length == 8192);
  CHECK(config->rotary_dim == 64);
  CHECK(config->rope_theta == 130000.0F);
  CHECK(config->vocab_size == 49152);
}

void TestRealArtifact(const char* env_name) {
  const char* path = std::getenv(env_name);
  if (path == nullptr || !std::filesystem::exists(path)) {
    std::fprintf(stderr, "llama probe test: %s check skipped (unset/absent)\n",
                 env_name);
    return;
  }
  CHECK(ProbeLlama(path));
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(path, &err);
  CHECK(reader != nullptr);
  if (!reader) return;
  std::string config_error;
  const auto config = ExtractLlamaConfig(*reader, &config_error);
  CHECK(config.has_value());
  if (!config) return;
  // The census facts of the real SmolLM2 files (both quant mixes share
  // the geometry; see docs/internal/models/smollm2/CENSUS.md).
  CHECK(config->num_layers == 24);
  CHECK(config->hidden_size == 2048);
  CHECK(config->intermediate_size == 8192);
  CHECK(config->num_attention_heads == 32);
  CHECK(config->num_key_value_heads == 32);
  CHECK(config->head_dim == 64);
  CHECK(config->context_length == 8192);
  CHECK(config->rotary_dim == 64);
  CHECK(config->rope_theta == 130000.0F);
  CHECK(config->vocab_size == 49152);
  CHECK(config->tokenizer_model == "gpt2");
  CHECK(config->bos_token_id == 1);
  CHECK(config->eos_token_id == 2);
  CHECK(config->add_bos_token == false);
  // Rule L-5: the embedding's own type in BOTH files is Q5_K -- not the
  // headline IQ type of either file.
  CHECK(config->embedding_type == "Q5_K");
  // No output.weight tensor in either file: the head is tied.
  CHECK(config->tied_embeddings);
  CHECK(!config->has_qk_norm);
}

}  // namespace

int main() {
  TestAdmissions();
  TestRefusals();
  TestExtractedConfig();
  TestRealArtifact("GUFO_LLAMA_PROBE_SMOLLM2_IQ2M_GGUF");
  TestRealArtifact("GUFO_LLAMA_PROBE_SMOLLM2_IQ1S_GGUF");
  TestMistral();
  TestRealMinistral();
  if (g_failures == 0) {
    std::puts("llama probe test: OK");
  }
  return g_failures == 0 ? 0 : 1;
}
