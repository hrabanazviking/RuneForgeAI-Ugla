// Probe admission tests for the Qwen model on synthetic GGUF headers.
// No GPU, no model files: the synthetic builder follows
// src/models/inkling2/tests/gguf_builder.hpp.
//
// The qwen3 cases pin the FACTS rule generalized 2026-11-30 by the dense
// shape-widening slice: arch "qwen3" is claimed iff the file is dense by
// its own facts (no full_attention_interval key, no ssm.* keys) AND its
// geometry is present and internally consistent (embedding / blocks /
// ffn / heads / kv-heads present, kv-heads divide heads, exact head_dim
// in the graph-decode dispatch set {128, 256}) AND the extracted config
// validates as dense. Hybrid-shaped qwen3 files (interval or ssm keys),
// inconsistent geometry, unknown arches, and the explicit
// deepseek4/qwen4exp rejections stay refused; the pre-existing 5120
// admissions are unchanged.
//
// DELIBERATE EXPECTATION CHANGE (design decision, recorded here and in
// the slice report): the old case "qwen3/2560/28 REFUSE" was an artifact
// of the shape-list rule (only 2560/36 was listed). Under the facts rule
// a consistent dense 2560/28 file ADMITs -- the forward path is
// shape-generic at interval 1, and 28 layers is a real dense geometry
// (Qwen3-0.6B class depth). The case below now expects ADMIT. The old
// "qwen3/5120 REFUSE" and "qwen3/2048/36 REFUSE" cases still REFUSE,
// but for the new reason: those synthetic files carry no geometry keys
// beyond embedding/block_count, so the facts rule finds the geometry
// incomplete. A FULL-geometry dense 5120 file would admit under the
// facts rule; that is the widening working as designed.
//
// Optional real-artifact check: when GUFO_QWEN_PROBE_ZEN_GGUF names an
// existing file, it must be admitted. Unset or absent paths skip it.

#include "src/models/qwen/probe.hpp"

#include <algorithm>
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

struct Geom {
  std::uint32_t ffn;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
};

// Zen-4B geometry: ffn 9728, 32 heads, 8 kv heads, head_dim 128.
constexpr Geom kZen{9728, 32, 8, 128};

std::vector<Kv> Meta(const std::string& arch, std::uint32_t embedding,
                     std::uint32_t blocks, bool full_shape = false,
                     Geom geom = kZen) {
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
  // (d) NEW (facts rule): a small dense geometry -- Qwen3-0.6B class:
  // hidden 1024, 28 layers, ffn 3072, 16 heads, 8 kv heads, head_dim 128.
  CHECK(Probe(Meta("qwen3", 1024, 28, true, Geom{3072, 16, 8, 128})));
  // (e) NEW (facts rule): a larger dense geometry -- Qwen3-8B class:
  // hidden 4096, 36 layers, ffn 12288, 32 heads, 8 kv heads, head_dim 128.
  CHECK(Probe(Meta("qwen3", 4096, 36, true, Geom{12288, 32, 8, 128})));
  // (f) CHANGED EXPECTATION (see header): consistent dense 2560/28 now
  // ADMITs under the facts rule; it refused only because the old rule
  // listed exactly (2560, 36).
  CHECK(Probe(Meta("qwen3", 2560, 28, /*full_shape=*/true)));
}

void TestRefusals() {
  // (g) qwen3 at 5120 with NO geometry beyond embedding/block_count:
  // still refused -- now because the geometry is incomplete, not
  // because 5120 is unlisted.
  CHECK(!Probe(Meta("qwen3", 5120, 36)));
  // (h) Wrong width with incomplete geometry: still refused (same
  // reason as (g)).
  CHECK(!Probe(Meta("qwen3", 2048, 36)));
  // (i) Unknown architecture, even at a known width.
  CHECK(!Probe(Meta("llama", 5120, 36)));
  // (j) Explicit rejections hold even at the 5120 width.
  CHECK(!Probe(Meta("deepseek4", 5120, 64)));
  CHECK(!Probe(Meta("qwen4exp", 5120, 64)));
  // (k) Hybrid-shaped qwen3: an interval key makes it NOT dense facts.
  {
    auto kv = Meta("qwen3", 2560, 36, true);
    kv.push_back({"qwen3.full_attention_interval", 4U});
    CHECK(!Probe(kv));
  }
  // (l) Hybrid-shaped qwen3: any ssm.* key makes it NOT dense facts.
  {
    auto kv = Meta("qwen3", 2560, 36, true);
    kv.push_back({"qwen3.ssm.inner_size", 4096U});
    CHECK(!Probe(kv));
  }
  // (m) Inconsistent geometry: kv heads (12) do not divide heads (32).
  CHECK(!Probe(Meta("qwen3", 2560, 36, true, Geom{9728, 32, 12, 128})));
  // (n) Inconsistent geometry: value_length != key_length.
  {
    auto kv = Meta("qwen3", 2560, 36, true);
    for (auto& e : kv) {
      if (e.key == "qwen3.attention.value_length") e.value = 64U;
    }
    CHECK(!Probe(kv));
  }
  // (o) head_dim 64 is outside the graph-decode dispatch set {128, 256}:
  // admitting it would hit the silent no-op in the graph attention
  // kernel, so the facts rule refuses it.
  CHECK(!Probe(Meta("qwen3", 1024, 28, true, Geom{3072, 16, 8, 64})));
  // (p) Missing geometry: full shape minus the feed_forward_length key.
  {
    auto kv = Meta("qwen3", 2560, 36, true);
    kv.erase(std::remove_if(kv.begin(), kv.end(), [](const Kv& e) {
               return e.key == "qwen3.feed_forward_length";
             }),
             kv.end());
    CHECK(!Probe(kv));
  }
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
  CHECK(config->IsDenseQwen());
}

void TestExtractedConfigSmall() {
  // The 0.6B-class geometry must extract as a valid dense config too.
  const auto image =
      BuildGguf(Meta("qwen3", 1024, 28, true, Geom{3072, 16, 8, 128}), {});
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenMemory(
      image.data(), image.size(), &error, {.allow_unsized_tensors = true});
  CHECK(reader != nullptr);
  if (!reader) return;
  std::string config_error;
  const auto config = ExtractQwenConfig(*reader, &config_error);
  CHECK(config.has_value());
  if (!config) return;
  CHECK(config->num_layers == 28);
  CHECK(config->hidden_size == 1024);
  CHECK(config->intermediate_size == 3072);
  CHECK(config->num_attention_heads == 16);
  CHECK(config->num_key_value_heads == 8);
  CHECK(config->head_dim == 128);
  CHECK(config->IsDenseQwen());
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
  TestExtractedConfigSmall();
  TestRealArtifact();
  if (g_failures == 0) {
    std::puts("qwen probe test: OK");
  }
  return g_failures == 0 ? 0 : 1;
}
