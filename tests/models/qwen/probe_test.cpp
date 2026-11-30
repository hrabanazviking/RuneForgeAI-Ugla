// Probe admission tests for the Qwen model on synthetic GGUF headers.
// No GPU, no model files: the synthetic builder follows
// src/models/inkling2/tests/gguf_builder.hpp.
//
// The qwen3 cases pin the narrow widening admitted 2026-11-30 by
// Volmarr's decision: arch "qwen3" is claimed only at the pinned Zen-4B
// shape (embedding_length 2560, block_count 36). Every other qwen3 shape,
// unknown arches, and the explicit deepseek4/qwen4exp rejections stay
// refused; the pre-existing 5120 admissions are unchanged.
//
// Optional real-artifact check: when GUFO_QWEN_PROBE_ZEN_GGUF names an
// existing file, it must be admitted. Unset or absent paths skip it.

#include "src/models/qwen/probe.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <vector>

#include "src/families/qwen/config/qwen_config.hpp"
#include "src/models/inkling2/tests/gguf_builder.hpp"

namespace {

using namespace gufo::models::qwen;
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

std::vector<Kv> Meta(const std::string& arch, std::uint32_t embedding,
                     std::uint32_t blocks, bool full_shape = false) {
  std::vector<Kv> kv = {
      {"general.architecture", arch},
      {arch + ".embedding_length", embedding},
      {arch + ".block_count", blocks},
  };
  if (full_shape) {
    kv.push_back({arch + ".feed_forward_length", 9728U});
    kv.push_back({arch + ".attention.head_count", 32U});
    kv.push_back({arch + ".attention.head_count_kv", 8U});
    kv.push_back({arch + ".attention.key_length", 128U});
    kv.push_back({arch + ".attention.value_length", 128U});
    kv.push_back({arch + ".context_length", 32768U});
    kv.push_back({arch + ".rope.freq_base", 1000000.0F});
    kv.push_back({arch + ".attention.layer_norm_rms_epsilon", 1e-6F});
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
  return ProbeQwenGguf(*reader);
}

void TestAdmissions() {
  // (a) The pinned Zen-4B shape: qwen3 / 2560 / 36 layers.
  CHECK(Probe(Meta("qwen3", 2560, 36, /*full_shape=*/true)));
  // (b) The existing claimed shape still admitted.
  CHECK(Probe(Meta("qwen38", 5120, 64)));
  // (c) qwen2 at 5120 still admitted.
  CHECK(Probe(Meta("qwen2", 5120, 64)));
}

void TestRefusals() {
  // (d) qwen3 at the 5120 width is not the admitted shape.
  CHECK(!Probe(Meta("qwen3", 5120, 36)));
  // (e) Right width, wrong depth.
  CHECK(!Probe(Meta("qwen3", 2560, 28)));
  // (f) Wrong width, right depth.
  CHECK(!Probe(Meta("qwen3", 2048, 36)));
  // (g) Unknown architecture, even at a known width.
  CHECK(!Probe(Meta("llama", 5120, 36)));
  // (h) Explicit rejections hold even at the 5120 width.
  CHECK(!Probe(Meta("deepseek4", 5120, 64)));
  CHECK(!Probe(Meta("qwen4exp", 5120, 64)));
}

void TestExtractedConfig() {
  const auto image = BuildGguf(Meta("qwen3", 2560, 36, true), {});
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenMemory(
      image.data(), image.size(), &error, {.allow_unsized_tensors = true});
  CHECK(reader != nullptr);
  if (!reader) return;
  std::string config_error;
  const auto config = ExtractQwenConfig(*reader, &config_error);
  if (!config.has_value()) {
    std::fprintf(stderr, "ExtractQwenConfig refused qwen3 shape: %s\n",
                 config_error.c_str());
  }
  CHECK(config.has_value());
  if (!config) return;
  CHECK(config->architecture == "qwen3");
  CHECK(config->num_layers == 36);
  CHECK(config->hidden_size == 2560);
  CHECK(config->intermediate_size == 9728);
  CHECK(config->num_attention_heads == 32);
  CHECK(config->num_key_value_heads == 8);
  CHECK(config->head_dim == 128);
  CHECK(config->context_length == 32768);
}

void TestRealArtifact() {
  const char* path = std::getenv("GUFO_QWEN_PROBE_ZEN_GGUF");
  if (path == nullptr || !std::filesystem::exists(path)) {
    std::puts("qwen probe test: real-artifact check skipped (unset/absent)");
    return;
  }
  CHECK(ProbeQwen(path));
}

}  // namespace

int main() {
  TestAdmissions();
  TestRefusals();
  TestExtractedConfig();
  TestRealArtifact();
  if (g_failures == 0) {
    std::puts("qwen probe test: OK");
  }
  return g_failures == 0 ? 0 : 1;
}
