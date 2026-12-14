// Q4-013: config admission live for Qwen4-35B-A3B (Q4-003 section 4).
//
// Positive gates A1-A6 run on the REAL Heretic file's header (env
// GUFO_QWEN4_GGUF); negative controls N1-N5 plus a missing-required-key
// leg run on corrupted SPARSE copies of that header (env
// GUFO_QWEN4_CORRUPT_DIR, produced by the gate script in the bench
// folder -- the real file is never mutated). Without the env vars only
// the synthetic Config legs run, so the ctest registration stays green
// on machines without the artifact; the gate run sets both.
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/models/qwen4_35b_a3b/probe.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {
using namespace gufo::models::qwen4exp;
int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error(m);
}
void RequireContains(const std::string& hay, const std::string& needle,
                     const std::string& m) {
  ++g_checks;
  if (hay.find(needle) == std::string::npos)
    throw std::runtime_error(m + " (error was: \"" + hay + "\")");
}

Config Qwen4Config() {
  Config c;
  c.num_layers = 40; c.num_layers_all = 40; c.hidden_size = 2048;
  c.context_length = 1048576; c.rms_eps = 1e-6F;
  c.hc_count = 4; c.hc_low_rank = 256; c.full_attention_interval = 4;
  c.num_heads = 16; c.num_kv_heads = 2; c.head_dim = 256; c.rotary_dim = 64;
  c.rope_theta = 1e7F; c.rope_sections = {11, 11, 10, 0};
  c.indexer_heads = 4; c.indexer_head_dim = 128; c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4; c.ssm_head_dim = 128; c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 32; c.ssm_inner_size = 4096;
  c.num_experts = 256; c.num_experts_used = 8; c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_layer = 1; c.ple_ngram_size = 3; c.ple_heads_per_ngram = 8;
  c.ple_heads = 16; c.ple_head_dim = 128; c.ple_conv_kernel = 4;
  c.ple_eos_token = 248044;
  for (std::uint32_t h = 0; h < 16; ++h) {
    c.ple_head_offsets[h] = h * 1000; c.ple_head_vocab[h] = 1000;
  }
  c.ple_rows = 16000;
  return c;
}

std::unique_ptr<gufo::core::GgufReader> Open(const std::string& path) {
  std::string err;
  auto r = gufo::core::GgufReader::OpenFile(path, &err);
  Require(r != nullptr, "open " + path + ": " + err);
  return r;
}

void SyntheticLegs() {
  const auto& traits = gufo::models::qwen4_35b_a3b::Traits();
  std::string err;
  Config c = Qwen4Config();
  Require(Config::Validated(c, true, &err).has_value(),
          "synthetic Qwen4 shape validates: " + err);
  Require(traits.AcceptsConfig(c, &err), "traits accept Qwen4 shape: " + err);
  // A4 field-naming: wrong expert count.
  Config bad = c; bad.num_experts = 512;
  Require(!Config::Validated(bad, true, &err).has_value(), "N2 synthetic rejected");
  RequireContains(err, "num_experts", "N2 error names the field");
  RequireContains(err, "256", "N2 error states expected");
  RequireContains(err, "512", "N2 error states actual");
  Require(!traits.AcceptsConfig(bad, &err), "N2 traits reject");
  RequireContains(err, "num_experts", "N2 traits error names the field");
  // A4 field-naming: wrong width only.
  Config wide = c; wide.hidden_size = 2560;
  Require(!traits.AcceptsConfig(wide, &err), "N1 traits reject width");
  RequireContains(err, "hidden_size", "N1 traits error names the field");
  RequireContains(err, "2048", "N1 traits error states expected");
  // A5: ple_layer on a full-attention layer (3) rejected, field named.
  Config ple = c; ple.ple_layer = 3;
  Require(!Config::Validated(ple, true, &err).has_value(), "N5 synthetic rejected");
  RequireContains(err, "ple_layer", "N5 error names ple_layer");
  std::cout << "synthetic legs passed\n";
}

void RealLegs(const std::string& path) {
  const auto& traits = gufo::models::qwen4_35b_a3b::Traits();
  auto reader = Open(path);
  // A1 arch + A2 width, via the model probe.
  Require(reader->GetMetadataString("general.architecture").value_or("") ==
              "qwen4exp", "A1: architecture is qwen4exp");
  Require(reader->GetMetadataUint32("qwen4exp.embedding_length").value_or(0) ==
              2048, "A2: embedding_length is 2048");
  Require(gufo::models::qwen4_35b_a3b::ProbeQwen4Gguf(*reader),
          "A1/A2/A6: probe claims the real file");
  // A3: nextn absent -> 0 (the silent-no-op audit's one listed optional).
  Require(reader->FindMetadata("qwen4exp.nextn_predict_layers") == nullptr,
          "A3: nextn key is absent on the real file (absent->0 leg)");
  std::string err;
  auto cfg = Config::FromGguf(*reader, true, &err);
  Require(cfg.has_value(), "A-gates: FromGguf admits the real header: " + err);
  Require(cfg->nextn_layers == 0 && cfg->num_layers == 40 &&
              cfg->num_layers_all == 40, "A3: nextn 0 < block_count 40");
  // A4: geometry match field-for-field (Q4-003 section 1 row).
  auto m = cfg->MatchGeometry();
  Require(m.has_value() && *m == kQwen4_35B_A3BGeometry,
          "A4: MatchGeometry is the Qwen4 row");
  Require(cfg->hidden_size == 2048 && cfg->hc_low_rank == 256 &&
              cfg->num_heads == 16 && cfg->ssm_num_v_heads == 32 &&
              cfg->num_experts == 256 && cfg->num_experts_used == 8 &&
              cfg->expert_ff == 512 && cfg->ple_head_dim == 128,
          "A4: parsed fields match the row");
  Require(cfg->context_length == 1048576 && cfg->hc_count == 4 &&
              cfg->HcDim() == 8192 && cfg->ssm_inner_size == 4096 &&
              cfg->compress_ratio == 4,
          "A4: derived fields (hc_dim, ssm inner, compress ratio)");
  Require(traits.AcceptsConfig(*cfg, &err),
          "A4: Qwen4 traits accept the real config: " + err);
  // A5: shared-geometry predicate held inside Validated (FromGguf ends
  // with it); PLE placement: ple.layers == [1], layer 1 is linear.
  Require(cfg->ple_layer == 1 && cfg->IsLinearLayer(1) &&
              cfg->ple_heads == 16 && cfg->ple_ngram_size == 3,
          "A5: ple_layer 1 is a linear layer, ple geometry parsed");
  // A5 file-rows rule (Q4-003 section 2): the PLE table's FILE rows are
  // the bound; computed ple_rows must not exceed them.
  const auto* ple = reader->FindTensor("per_layer_token_embd.weight");
  Require(ple != nullptr && ple->dimensions.size() == 2,
          "A5: per_layer_token_embd tensor present");
  const std::uint64_t file_rows = ple->dimensions[1];
  Require(cfg->ple_rows == 160003086, "A5: computed ple_rows 160003086");
  Require(file_rows == 160003584 && file_rows >= cfg->ple_rows,
          "A5: file rows 160003584 >= computed ple_rows");
  std::cout << "PLE rows: computed " << cfg->ple_rows << ", file "
            << file_rows << "\n";
  // A6: every routed-expert tensor in the admitted format set; count 120.
  static constexpr std::array<gufo::core::GgmlType, 5> kFormats = {
      gufo::core::GgmlType::kQ4_K, gufo::core::GgmlType::kQ5_K,
      gufo::core::GgmlType::kQ6_K, gufo::core::GgmlType::kQ5_1,
      gufo::core::GgmlType::kQ8_0};
  int experts = 0;
  for (const auto& t : reader->GetTensors()) {
    const std::string name(t.name);
    if (name.find(".ffn_gate_exps.weight") != std::string::npos ||
        name.find(".ffn_up_exps.weight") != std::string::npos ||
        name.find(".ffn_down_exps.weight") != std::string::npos) {
      ++experts;
      bool ok = false;
      for (auto f : kFormats) ok = ok || (t.type == f);
      Require(ok, "A6: expert tensor format admitted: " + name);
    }
  }
  Require(experts == 120, "A6: 120 routed-expert tensors counted");
  // Silent-no-op audit: keys admission never reads are present on the
  // real file and ignored BY LISTING (Q4-002 section 1): the parse above
  // succeeded with all of them in place.
  for (const char* key : {"general.name", "general.sampling.top_k",
                          "general.sampling.top_p", "general.sampling.temp",
                          "qwen4exp.ple.image_token_id",
                          "qwen4exp.attention.recurrent_layers"}) {
    Require(reader->FindMetadata(key) != nullptr,
            std::string("audit: listed-unread key present: ") + key);
    std::cout << "audit: unread key ignored by listing: " << key << "\n";
  }
  std::cout << "real-file legs passed (A1-A6)\n";
}

void CorruptLegs(const std::string& dir) {
  const auto& traits = gufo::models::qwen4_35b_a3b::Traits();
  std::string err;
  {  // N1: width 2560 rejected at A2 (probe) and A4 (FromGguf, named).
    auto r = Open(dir + "/n1-width-2560.gguf");
    Require(!gufo::models::qwen4_35b_a3b::ProbeQwen4Gguf(*r),
            "N1: probe rejects width 2560");
    Require(!Config::FromGguf(*r, true, &err).has_value(), "N1: rejected");
    RequireContains(err, "hidden_size", "N1: error names hidden_size");
    std::cout << "N1 rejected: " << err << "\n";
  }
  {  // N2: expert count 512 rejected at A4, field named.
    auto r = Open(dir + "/n2-experts-512.gguf");
    Require(!Config::FromGguf(*r, true, &err).has_value(), "N2: rejected");
    RequireContains(err, "num_experts", "N2: error names num_experts");
    RequireContains(err, "512", "N2: error states actual");
    std::cout << "N2 rejected: " << err << "\n";
  }
  {  // N3: expert tensor format F16 (outside the A6 set) rejected at A6.
    auto r = Open(dir + "/n3-expert-f16.gguf");
    const auto* t = r->FindTensor("blk.0.ffn_gate_exps.weight");
    Require(t != nullptr && t->type == gufo::core::GgmlType::kF16,
            "N3: corrupted copy carries the F16 expert tensor");
    Require(!gufo::models::qwen4_35b_a3b::ProbeQwen4Gguf(*r),
            "N3: probe rejects the out-of-set expert format "
            "(tensor blk.0.ffn_gate_exps.weight)");
    std::cout << "N3 rejected: blk.0.ffn_gate_exps.weight type F16 "
                 "outside the A6 set\n";
  }
  {  // N4: two-entry ple.layers rejected at A5.
    auto r = Open(dir + "/n4-ple-layers-2.gguf");
    Require(!Config::FromGguf(*r, true, &err).has_value(), "N4: rejected");
    RequireContains(err, "ple.layers", "N4: error names ple.layers");
    RequireContains(err, "only one PLE layer is supported", "N4: message class");
    std::cout << "N4 rejected: " << err << "\n";
  }
  {  // N5: ple_layer 3 (full-attention) rejected at A5, field named.
    auto r = Open(dir + "/n5-ple-layer-3.gguf");
    Require(!Config::FromGguf(*r, true, &err).has_value(), "N5: rejected");
    RequireContains(err, "ple_layer", "N5: error names ple_layer");
    std::cout << "N5 rejected: " << err << "\n";
  }
  {  // Silent-no-op audit: a required key renamed away fails BY NAME.
    auto r = Open(dir + "/n6-no-expert-count.gguf");
    Require(!Config::FromGguf(*r, true, &err).has_value(), "N6: rejected");
    RequireContains(err, "qwen4exp.expert_count",
                    "N6: missing required key fails by name");
    std::cout << "N6 rejected: " << err << "\n";
  }
  (void)traits;
  std::cout << "corrupted-copy legs passed (N1-N5 + missing-key)\n";
}
}  // namespace

int main() {
  try {
    SyntheticLegs();
    if (const char* path = std::getenv("GUFO_QWEN4_GGUF")) RealLegs(path);
    if (const char* dir = std::getenv("GUFO_QWEN4_CORRUPT_DIR"))
      CorruptLegs(dir);
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << "qwen4exp_admission_test: " << g_checks << " checks passed\n";
  return 0;
}
