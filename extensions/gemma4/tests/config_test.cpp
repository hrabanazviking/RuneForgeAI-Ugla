#include "config.hpp"

#include <string>

#include "tests/check.hpp"
#include "tests/gguf_builder.hpp"
#include "weights.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::BoolArray;
using gemma4_test::GgufImage;
using gemma4_test::I32Array;
using gemma4_test::Metadata;
using gemma4_test::Require;
using gemma4_test::Tensors;
using gemma4_test::TensorSpec;
using gufo::core::GgmlType;

namespace {

/// A two-layer miniature of the 31B layout: one sliding and one global
/// layer, with the per-layer KV head array and rope factors of the real file.
Metadata TargetMetadata() {
  const std::string p = "gemma4.";
  return {
      {"general.architecture", std::string("gemma4")},
      {p + "block_count", std::uint32_t{2}},
      {p + "context_length", std::uint32_t{4096}},
      {p + "embedding_length", std::uint32_t{64}},
      {p + "feed_forward_length", std::uint32_t{128}},
      {p + "attention.head_count", std::uint32_t{4}},
      {p + "attention.head_count_kv", I32Array{{2, 1}}},
      {p + "attention.sliding_window_pattern", BoolArray{{true, false}}},
      {p + "attention.key_length", std::uint32_t{128}},
      {p + "attention.value_length", std::uint32_t{128}},
      {p + "attention.key_length_swa", std::uint32_t{64}},
      {p + "attention.value_length_swa", std::uint32_t{64}},
      {p + "rope.dimension_count", std::uint32_t{128}},
      {p + "rope.dimension_count_swa", std::uint32_t{64}},
      {p + "rope.freq_base", 1000000.0F},
      {p + "rope.freq_base_swa", 10000.0F},
      {p + "attention.sliding_window", std::uint32_t{16}},
      {p + "attention.layer_norm_rms_epsilon", 1e-6F},
      {p + "final_logit_softcapping", 30.0F},
      {p + "attention.shared_kv_layers", std::uint32_t{0}},
      {p + "embedding_length_per_layer_input", std::uint32_t{0}},
  };
}

Metadata DraftMetadata() {
  const std::string p = "gemma4-assistant.";
  return {
      {"general.architecture", std::string("gemma4-assistant")},
      {p + "block_count", std::uint32_t{2}},
      {p + "context_length", std::uint32_t{4096}},
      {p + "embedding_length", std::uint32_t{32}},
      {p + "feed_forward_length", std::uint32_t{64}},
      {p + "attention.head_count", std::uint32_t{4}},
      {p + "attention.head_count_kv", I32Array{{2, 1}}},
      {p + "attention.sliding_window_pattern", BoolArray{{true, false}}},
      {p + "attention.key_length", std::uint32_t{128}},
      {p + "attention.value_length", std::uint32_t{128}},
      {p + "attention.key_length_swa", std::uint32_t{64}},
      {p + "attention.value_length_swa", std::uint32_t{64}},
      {p + "rope.dimension_count", std::uint32_t{128}},
      {p + "rope.dimension_count_swa", std::uint32_t{64}},
      {p + "rope.freq_base", 1000000.0F},
      {p + "rope.freq_base_swa", 10000.0F},
      {p + "attention.sliding_window", std::uint32_t{16}},
      {p + "attention.layer_norm_rms_epsilon", 1e-6F},
      {p + "attention.shared_kv_layers", std::uint32_t{2}},
      {p + "embedding_length_out", std::uint32_t{64}},
      {p + "nextn_predict_layers", std::uint32_t{2}},
  };
}

std::optional<g4::Config> Parse(const Metadata& metadata) {
  GgufImage image(metadata);
  Require(image.reader() != nullptr,
          "in-memory GGUF rejected: " + image.error());
  std::string error;
  auto config = g4::Config::FromGguf(*image.reader(), &error);
  Require(config.has_value() == error.empty(),
          "error message must accompany every rejection");
  return config;
}

void CheckTarget() {
  const auto c = Parse(TargetMetadata());
  Require(c.has_value(), "valid gemma4 metadata rejected");
  Require(c->num_layers == 2 && c->hidden_size == 64 && c->ffn_size == 128,
          "dimensions");
  Require(c->IsSliding(0) && !c->IsSliding(1), "sliding pattern");
  Require(c->HeadDim(0) == 64 && c->HeadDim(1) == 128, "per-layer head dims");
  Require(c->kv_heads[0] == 2 && c->kv_heads[1] == 1, "per-layer KV heads");
  Require(c->QDim(1) == 512 && c->KvDim(1) == 128, "projection widths");
  Require(c->RopeTheta(0) == 10000.0F && c->RopeTheta(1) == 1000000.0F,
          "per-layer rope bases");
  Require(c->sliding_window == 16 && c->final_logit_softcap == 30.0F,
          "window and softcap");
  Require(c->GlobalLayerCount() == 1, "global layer count");
}

void CheckRejections() {
  const Metadata valid = TargetMetadata();
  const auto reject = [&](const std::string& key, gemma4_test::MetaValue value,
                          const char* what) {
    Metadata wrong = valid;
    wrong[key] = std::move(value);
    Require(!Parse(wrong).has_value(), what);
  };
  reject("general.architecture", std::string("qwen35"), "other architecture");
  reject("gemma4.attention.head_count_kv", I32Array{{2}}, "short KV array");
  reject("gemma4.attention.head_count_kv", I32Array{{3, 1}},
         "KV heads not dividing query heads");
  reject("gemma4.attention.head_count_kv", I32Array{{-2, 1}},
         "negative KV heads");
  reject("gemma4.attention.sliding_window_pattern", BoolArray{{true}},
         "short pattern");
  reject("gemma4.attention.sliding_window_pattern", BoolArray{{true, true}},
         "no global layer");
  reject("gemma4.attention.value_length", std::uint32_t{64},
         "key and value widths differ");
  reject("gemma4.attention.key_length_swa", std::uint32_t{48},
         "head dimension not a multiple of 64");
  reject("gemma4.rope.dimension_count", std::uint32_t{64}, "partial rope");
  reject("gemma4.attention.sliding_window", std::uint32_t{0}, "zero window");
  reject("gemma4.rope.freq_base", -1.0F, "negative rope base");
  for (const char* key :
       {"gemma4.block_count", "gemma4.attention.head_count_kv",
        "gemma4.attention.sliding_window_pattern",
        "gemma4.attention.key_length_swa", "gemma4.rope.freq_base_swa",
        "gemma4.attention.layer_norm_rms_epsilon"}) {
    Metadata wrong = valid;
    wrong.erase(key);
    Require(!Parse(wrong).has_value(), std::string("missing ") + key);
  }
  // A scalar KV head count applies to every layer.
  Metadata scalar = valid;
  scalar["gemma4.attention.head_count_kv"] = std::uint32_t{1};
  const auto c = Parse(scalar);
  Require(c && c->kv_heads[0] == 1 && c->kv_heads[1] == 1,
          "scalar KV head count");
}

/// The miniature with routed experts beside the dense MLP (26B-A4B).
Metadata MoeMetadata() {
  Metadata m = TargetMetadata();
  m["gemma4.expert_count"] = std::uint32_t{8};
  m["gemma4.expert_used_count"] = std::uint32_t{2};
  m["gemma4.expert_feed_forward_length"] = std::uint32_t{32};
  return m;
}

void CheckExpertConfig() {
  const auto c = Parse(MoeMetadata());
  Require(c && c->HasExperts() && c->num_experts == 8 && c->experts_used == 2 &&
              c->expert_ffn_size == 32,
          "expert metadata");
  Require(!Parse(TargetMetadata())->HasExperts(), "dense target has experts");
  const auto reject = [&](const std::string& key, gemma4_test::MetaValue value,
                          const char* what) {
    Metadata wrong = MoeMetadata();
    wrong[key] = std::move(value);
    Require(!Parse(wrong).has_value(), what);
  };
  reject("gemma4.expert_used_count", std::uint32_t{9},
         "more routed experts than the kernels support");
  reject("gemma4.expert_used_count", std::uint32_t{0}, "no routed experts");
  reject("gemma4.expert_count", std::uint32_t{512}, "too many experts");
  Metadata missing = MoeMetadata();
  missing.erase("gemma4.expert_feed_forward_length");
  Require(!Parse(missing).has_value(), "missing expert width");
}

std::vector<std::uint8_t> Zeros(std::size_t n) {
  return std::vector<std::uint8_t>(n, 0);
}

/// Q8_0 bytes for a [cols, rows] matrix.
TensorSpec Q8(std::uint64_t cols, std::uint64_t rows) {
  return {{cols, rows}, GgmlType::kQ8_0, Zeros(cols / 32 * 34 * rows)};
}
TensorSpec F32(std::uint64_t n, float value = 1.0F) {
  std::vector<std::uint8_t> data(n * 4);
  for (std::uint64_t i = 0; i < n; ++i) {
    std::memcpy(data.data() + i * 4, &value, 4);
  }
  return {{n}, GgmlType::kF32, data};
}

Tensors TargetTensors(const g4::Config& c, std::uint64_t vocab) {
  Tensors t;
  t["token_embd.weight"] = Q8(c.hidden_size, vocab);
  t["output_norm.weight"] = F32(c.hidden_size);
  t["rope_freqs.weight"] = F32(c.head_dim_global / 2);
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    t[p + "attn_norm.weight"] = F32(c.hidden_size);
    t[p + "attn_q.weight"] = Q8(c.hidden_size, c.QDim(l));
    t[p + "attn_k.weight"] = Q8(c.hidden_size, c.KvDim(l));
    if (c.IsSliding(l)) {
      t[p + "attn_v.weight"] = Q8(c.hidden_size, c.KvDim(l));
    }
    t[p + "attn_q_norm.weight"] = F32(c.HeadDim(l));
    t[p + "attn_k_norm.weight"] = F32(c.HeadDim(l));
    t[p + "attn_output.weight"] = Q8(c.QDim(l), c.hidden_size);
    t[p + "post_attention_norm.weight"] = F32(c.hidden_size);
    t[p + "ffn_norm.weight"] = F32(c.hidden_size);
    t[p + "ffn_gate.weight"] = Q8(c.hidden_size, c.FfnSize(l));
    t[p + "ffn_up.weight"] = Q8(c.hidden_size, c.FfnSize(l));
    t[p + "ffn_down.weight"] = Q8(c.FfnSize(l), c.hidden_size);
    t[p + "post_ffw_norm.weight"] = F32(c.hidden_size);
    t[p + "layer_output_scale.weight"] = F32(1, 0.5F + static_cast<float>(l));
  }
  return t;
}

/// Adds the router, norms and stacked experts of every layer.
void AddExperts(const g4::Config& c, Tensors* t) {
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    (*t)[p + "ffn_gate_inp.weight"] = {
        {c.hidden_size, c.num_experts},
        GgmlType::kF32,
        Zeros(c.hidden_size * c.num_experts * 4)};
    (*t)[p + "ffn_gate_inp.scale"] = F32(c.hidden_size);
    (*t)[p + "pre_ffw_norm_2.weight"] = F32(c.hidden_size);
    (*t)[p + "post_ffw_norm_1.weight"] = F32(c.hidden_size);
    (*t)[p + "post_ffw_norm_2.weight"] = F32(c.hidden_size);
    (*t)[p + "ffn_gate_up_exps.weight"] = {
        {c.hidden_size, 2 * c.expert_ffn_size, c.num_experts},
        GgmlType::kQ8_0,
        Zeros(c.hidden_size / 32 * 34 * 2 * c.expert_ffn_size * c.num_experts)};
    (*t)[p + "ffn_down_exps.weight"] = {
        {c.expert_ffn_size, c.hidden_size, c.num_experts},
        GgmlType::kQ5_1,
        Zeros(c.expert_ffn_size / 32 * 24 * c.hidden_size * c.num_experts)};
    (*t)[p + "ffn_down_exps.scale"] = F32(c.num_experts);
  }
}

void CheckExpertWeights() {
  const auto c = Parse(MoeMetadata());
  Tensors tensors = TargetTensors(*c, 96);
  AddExperts(*c, &tensors);
  std::string error;
  {
    GgufImage image(MoeMetadata(), tensors);
    const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
    Require(w.has_value(), "valid expert weights rejected: " + error);
    const auto& l = w->layers[1];
    Require(l.gate_up_exps.experts == 8 && l.gate_up_exps.rows == 64 &&
                l.down_exps.type == GgmlType::kQ5_1 &&
                l.down_exps.SizeBytes() == 32 / 32 * 24 * 64 * 8,
            "stacked expert tensors");
  }
  const auto rejects = [&](const Tensors& wrong, const Metadata& meta,
                           const char* what) {
    GgufImage image(meta, wrong);
    Require(!g4::ModelWeights::Bind(*image.reader(), &error) && !error.empty(),
            what);
  };
  auto wrong = tensors;
  wrong.erase("blk.0.ffn_gate_up_exps.weight");
  rejects(wrong, MoeMetadata(), "separate gate/up experts accepted");
  wrong = tensors;
  wrong["blk.0.ffn_down_exps.weight"].dims[2] = 7;
  rejects(wrong, MoeMetadata(), "short expert stack accepted");
  wrong = tensors;
  wrong["blk.1.ffn_gate_up_exps.weight"].type = GgmlType::kQ5_1;
  rejects(wrong, MoeMetadata(), "unsupported expert format accepted");
  rejects(tensors, TargetMetadata(), "experts in a dense model accepted");
}

void CheckWeights() {
  const auto c = Parse(TargetMetadata());
  Tensors tensors = TargetTensors(*c, 96);
  {
    GgufImage image(TargetMetadata(), tensors);
    std::string error;
    const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
    Require(w.has_value(), "valid weights rejected: " + error);
    Require(w->vocab_size == 96 && w->TiedOutput(), "tied vocabulary head");
    Require(
        w->layers[0].output_scale == 0.5F && w->layers[1].output_scale == 1.5F,
        "layer output scales");
    Require(!w->layers[0].attn_v.empty() && w->layers[1].attn_v.empty(),
            "global layer uses K as V");
    Require(w->rope_factors.values.size() == 64, "rope factors");

    // The draft reads target KV and embeddings; its own head is separate.
    Tensors dt;
    const auto dc_meta = DraftMetadata();
    dt["token_embd.weight"] = Q8(32, 96);
    dt["output_norm.weight"] = F32(32);
    dt["rope_freqs.weight"] = F32(64);
    dt["nextn.pre_projection.weight"] = Q8(128, 32);
    dt["nextn.post_projection.weight"] = Q8(32, 64);
    for (std::uint32_t l = 0; l < 2; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      const std::uint64_t hd = l == 0 ? 64 : 128;
      dt[p + "attn_norm.weight"] = F32(32);
      dt[p + "attn_q.weight"] = Q8(32, 4 * hd);
      dt[p + "attn_q_norm.weight"] = F32(hd);
      dt[p + "attn_output.weight"] = Q8(4 * hd, 32);
      dt[p + "post_attention_norm.weight"] = F32(32);
      dt[p + "ffn_norm.weight"] = F32(32);
      dt[p + "ffn_gate.weight"] = Q8(32, 64);
      dt[p + "ffn_up.weight"] = Q8(32, 64);
      dt[p + "ffn_down.weight"] = Q8(64, 32);
      dt[p + "post_ffw_norm.weight"] = F32(32);
      dt[p + "layer_output_scale.weight"] = F32(1, 0.25F);
    }
    GgufImage draft(dc_meta, dt);
    const auto d = g4::DraftWeights::Bind(*draft.reader(), *w, &error);
    Require(d.has_value(), "valid draft rejected: " + error);
    Require(d->config.SharedKvSource(0, w->config) == 0 &&
                d->config.SharedKvSource(1, w->config) == 1,
            "draft KV sources");

    auto wrong_vocab = dt;
    wrong_vocab["token_embd.weight"] = Q8(32, 95);
    GgufImage bad_draft(dc_meta, wrong_vocab);
    Require(!g4::DraftWeights::Bind(*bad_draft.reader(), *w, &error),
            "draft with another vocabulary accepted");
    auto with_k = dt;
    with_k["blk.0.attn_k.weight"] = Q8(32, 128);
    GgufImage kv_draft(dc_meta, with_k);
    Require(!g4::DraftWeights::Bind(*kv_draft.reader(), *w, &error),
            "draft layer with its own K accepted");
  }
  const auto rejects = [&](Tensors wrong, const char* what) {
    GgufImage image(TargetMetadata(), wrong);
    std::string error;
    Require(!g4::ModelWeights::Bind(*image.reader(), &error) && !error.empty(),
            what);
  };
  auto wrong = tensors;
  wrong.erase("blk.0.attn_v.weight");
  rejects(wrong, "sliding layer without V accepted");
  wrong = tensors;
  wrong["blk.1.attn_q.weight"] = Q8(64, 256);
  rejects(wrong, "wrong Q width accepted");
  wrong = tensors;
  wrong["blk.0.ffn_up.weight"].type = GgmlType::kQ4_1;
  rejects(wrong, "unsupported projection format accepted");
  wrong = tensors;
  wrong["rope_freqs.weight"] = F32(64, -1.0F);
  rejects(wrong, "non-positive rope factors accepted");
  wrong = tensors;
  wrong.erase("output_norm.weight");
  rejects(wrong, "missing output norm accepted");
}

/// Parses metadata + tensors and also returns the rejection message.
std::pair<std::optional<g4::Config>, std::string> ParseFull(
    const Metadata& metadata, const Tensors& tensors) {
  GgufImage image(metadata, tensors);
  Require(image.reader() != nullptr,
          "in-memory GGUF rejected: " + image.error());
  std::string error;
  auto config = g4::Config::FromGguf(*image.reader(), &error);
  Require(config.has_value() == error.empty(),
          "error message must accompany every rejection");
  return {config, error};
}

/// The miniature target widened to a PLE model: PLE dim 16 over 2 layers
/// stacks to a 32-wide per-layer input (the E4B ladder: 256 over 42 layers
/// stacks to 10752, hidden 2560, vocab 262144).
Metadata PleMetadata() {
  Metadata m = TargetMetadata();
  m["gemma4.embedding_length_per_layer_input"] = std::uint32_t{16};
  return m;
}

Tensors PleTensors(const g4::Config& c, std::uint64_t vocab) {
  Tensors t = TargetTensors(c, vocab);
  const std::uint64_t total = c.PerLayerInputTotal();
  t["per_layer_token_embd.weight"] = {
      {total, vocab}, GgmlType::kF32, Zeros(total * vocab * 4)};
  t["per_layer_model_proj.weight"] = {
      {c.hidden_size, total}, GgmlType::kF32, Zeros(c.hidden_size * total * 4)};
  t["per_layer_proj_norm.weight"] = F32(c.per_layer_input_dim);
  return t;
}

/// F16 bytes for a [cols, rows] matrix.
TensorSpec F16(std::uint64_t cols, std::uint64_t rows) {
  return {{cols, rows}, GgmlType::kF16, Zeros(cols * rows * 2)};
}

/// The PLE miniature with the ladder's real formats: F16 token embedding
/// (the F16-018 embedding admission), F16 PLE globals and per-block PLE
/// projections, F32 norms.
Tensors PleBindTensors(const g4::Config& c, std::uint64_t vocab) {
  Tensors t = TargetTensors(c, vocab);
  const std::uint64_t total = c.PerLayerInputTotal();
  const std::uint64_t ple = c.per_layer_input_dim;
  t["token_embd.weight"] = F16(c.hidden_size, vocab);
  t["per_layer_token_embd.weight"] = F16(total, vocab);
  t["per_layer_model_proj.weight"] = F16(c.hidden_size, total);
  t["per_layer_proj_norm.weight"] = F32(ple);
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    t[pfx + "inp_gate.weight"] = F16(c.hidden_size, ple);
    t[pfx + "proj.weight"] = F16(ple, c.hidden_size);
    t[pfx + "post_norm.weight"] = F32(c.hidden_size);
  }
  return t;
}

void CheckPleWeights() {
  const auto c = Parse(PleMetadata());
  Require(c.has_value(), "PLE miniature config rejected");
  const Tensors tensors = PleBindTensors(*c, 96);
  {
    GgufImage image(PleMetadata(), tensors);
    std::string error;
    const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
    Require(w.has_value(), "valid PLE weights rejected: " + error);
    Require(w->ple_tensors_bound == 9, "PLE bound count (3 global + 3 x 2)");
    Require(w->layer_output_scales_bound == 2, "layer_output_scale count");
    Require(!w->per_layer_token_embd.empty() &&
                w->per_layer_model_proj.type == GgmlType::kF16 &&
                w->per_layer_proj_norm.cols == 16,
            "global PLE tensors bound");
    Require(w->layers[1].ple_inp_gate.cols == 64 &&
                w->layers[1].ple_proj.rows == 64 &&
                !w->layers[0].ple_post_norm.empty(),
            "per-block PLE tensors bound");
    const std::string report = w->PleBindReport();
    Require(report.find("ple_bound=9/9") != std::string::npos &&
                report.find("layer_output_scale=2/2") != std::string::npos &&
                report.find("census_bound=11/11") != std::string::npos &&
                report.find("digest=") != std::string::npos,
            "PLE bind report: " + report);
  }
  const auto rejects = [&](Tensors wrong, const char* needle, const char* what) {
    GgufImage image(PleMetadata(), wrong);
    std::string error;
    Require(!g4::ModelWeights::Bind(*image.reader(), &error) &&
                error.find(needle) != std::string::npos,
            std::string(what) + " (error: " + error + ")");
  };
  auto wrong = tensors;
  wrong.erase("blk.1.proj.weight");
  rejects(wrong, "blk.1.proj.weight", "missing per-block PLE tensor accepted");
  wrong = tensors;
  wrong.erase("per_layer_token_embd.weight");
  rejects(wrong, "per_layer_token_embd", "missing global PLE tensor accepted");
  wrong = tensors;
  wrong["blk.0.inp_gate.weight"] = F16(64, 8);
  rejects(wrong, "blk.0.inp_gate.weight", "wrong PLE gate shape accepted");
  wrong = tensors;
  wrong["per_layer_model_proj.weight"] = {
      {64, 32}, GgmlType::kQ8_0, Zeros(64 / 32 * 34 * 32)};
  rejects(wrong, "per_layer_model_proj", "non-F16 PLE model projection accepted");
}


/// F16-032: the E2B-class geometry of the real artifact
/// /mnt/vault/models/gguf/gemma-4-E2B-it-ultra-uncensored-heretic.Q8_0.gguf
/// (GGUF header census, /tmp/f16032_out/Q8_0.json): 35 layers, hidden
/// 1536, PLE dim 256 (ple_total 8960), MQA (one KV head on every layer),
/// head_dim 512 global / 256 sliding, sliding pattern with a global
/// layer every fifth block, FFN 6144 on the sliding blocks. Nothing in
/// the PLE admission or binding path may assume the E4B numbers
/// (42 layers, hidden 2560, ple_total 10752, 8/2 heads).
Metadata E2bMetadata() {
  Metadata m = TargetMetadata();
  const std::string p = "gemma4.";
  m[p + "block_count"] = std::uint32_t{35};
  m[p + "embedding_length"] = std::uint32_t{1536};
  m[p + "feed_forward_length"] = std::uint32_t{6144};
  m[p + "attention.head_count"] = std::uint32_t{8};
  m[p + "attention.head_count_kv"] =
      I32Array{std::vector<std::int32_t>(35, 1)};
  std::vector<bool> pattern;
  for (std::uint32_t l = 0; l < 35; ++l) pattern.push_back(l % 5 != 4);
  m[p + "attention.sliding_window_pattern"] = BoolArray{pattern};
  m[p + "attention.key_length"] = std::uint32_t{512};
  m[p + "attention.value_length"] = std::uint32_t{512};
  m[p + "attention.key_length_swa"] = std::uint32_t{256};
  m[p + "attention.value_length_swa"] = std::uint32_t{256};
  m[p + "rope.dimension_count"] = std::uint32_t{512};
  m[p + "rope.dimension_count_swa"] = std::uint32_t{256};
  m[p + "embedding_length_per_layer_input"] = std::uint32_t{256};
  return m;
}

void CheckPleE2bGeometry() {
  const auto c = Parse(E2bMetadata());
  Require(c.has_value(), "E2B-class PLE config rejected");
  Require(c->num_layers == 35 && c->hidden_size == 1536 &&
              c->per_layer_input_dim == 256 &&
              c->PerLayerInputTotal() == 8960,
          "E2B PLE width fields");
  Require(c->kv_heads.size() == 35 && c->kv_heads[0] == 1 &&
              c->kv_heads[34] == 1,
          "E2B MQA KV heads");
  Require(c->HeadDim(0) == 256 && c->HeadDim(4) == 512 &&
              c->GlobalLayerCount() == 7,
          "E2B per-layer head dims and global count");
  const Tensors tensors = PleBindTensors(*c, 96);
  GgufImage image(E2bMetadata(), tensors);
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "E2B-class PLE weights rejected: " + error);
  Require(w->ple_tensors_bound == 108,
          "E2B PLE bound count (3 global + 3 x 35)");
  Require(w->layer_output_scales_bound == 35, "E2B layer_output_scale count");
  Require(w->per_layer_model_proj.cols == 1536 &&
              w->per_layer_model_proj.rows == 8960 &&
              w->per_layer_proj_norm.cols == 256,
          "E2B global PLE tensor shapes");
  Require(w->layers[34].ple_inp_gate.cols == 1536 &&
              w->layers[34].ple_proj.rows == 1536 &&
              !w->layers[34].ple_post_norm.empty(),
          "E2B per-block PLE tensor shapes (last layer)");
  const std::string report = w->PleBindReport();
  Require(report.find("ple_bound=108/108") != std::string::npos &&
              report.find("layer_output_scale=35/35") != std::string::npos &&
              report.find("census_bound=143/143") != std::string::npos,
          "E2B PLE bind report: " + report);
}


/// GEM-02 (REG-008 + REG-009 + REG-010): the real E2B artifact's three
/// admission gaps, in one synthetic image of its exact census shape:
/// per-layer FFN widths (6144 on layers 0-14, 12288 on 15-34),
/// shared_kv_layers=20 declared while attn_k rides on all 35 layers,
/// and per_layer_model_proj encoded BF16 instead of F16 (the file's
/// type id is 30 with a 1536*8960*2 byte span; the Q4_0_4_4 format
/// admitted beside it is bound in a second image below).
void CheckE2bRealArtifactAdmission() {
  Metadata m = E2bMetadata();
  const std::string p = "gemma4.";
  std::vector<std::int32_t> ffn(35, 6144);
  for (int l = 15; l < 35; ++l) {
    ffn[l] = 12288;
  }
  m[p + "feed_forward_length"] = I32Array{ffn};
  m[p + "attention.shared_kv_layers"] = std::uint32_t{20};
  const auto c0 = Parse(m);
  Require(c0.has_value(), "E2B real-artifact config rejected");
  Require(c0->ffn_size == 6144 && c0->FfnSize(0) == 6144 &&
              c0->FfnSize(14) == 6144 && c0->FfnSize(15) == 12288 &&
              c0->FfnSize(34) == 12288 && c0->MaxFfnSize() == 12288,
          "E2B per-layer FFN widths (REG-008)");
  Tensors tensors = PleBindTensors(*c0, 96);
  tensors["per_layer_model_proj.weight"] = {
      {1536, 8960}, GgmlType::kBF16, Zeros(1536ULL * 8960 * 2)};
  // The shared-KV cross-check reads the tensors, so the flag is only
  // observable on a parse of the full image.
  const auto [c, parse_error] = ParseFull(m, tensors);
  Require(c.has_value(), "E2B full-image config rejected: " + parse_error);
  Require(c->shared_kv_layers == 20 && c->kv_tensors_on_all_layers,
          "E2B shared-KV declaration admitted (REG-009)");
  GgufImage image(m, tensors);
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "E2B real-artifact weights rejected: " + error);
  Require(w->layers[0].ffn_gate.rows == 6144 &&
              w->layers[15].ffn_gate.rows == 12288 &&
              w->layers[34].ffn_down.cols == 12288,
          "E2B per-layer FFN binding (REG-008)");
  Require(!w->layers[20].attn_k.empty() && !w->layers[34].attn_k.empty(),
          "E2B tail layers bind their own KV tensors (REG-009)");
  Require(w->per_layer_model_proj.type == GgmlType::kBF16 &&
              w->ple_tensors_bound == 108,
          "E2B BF16 PLE projection bound (REG-010)");
  // The Q4_0_4_4 encoding admitted beside BF16 binds as well.
  Tensors q44 = tensors;
  q44["per_layer_model_proj.weight"] = {
      {1536, 8960}, GgmlType::kQ4_0_4_4, Zeros(1536ULL * 8960 / 128 * 72)};
  GgufImage q44_image(m, q44);
  const auto w44 = g4::ModelWeights::Bind(*q44_image.reader(), &error);
  Require(w44.has_value() &&
              w44->per_layer_model_proj.type == GgmlType::kQ4_0_4_4,
          "Q4_0_4_4 PLE projection rejected: " + error);
  // The shared-KV cross-check still rejects a partial pattern: a hole in
  // the KV-owning prefix, or a tail that only partly carries attn_k.
  Tensors holed = tensors;
  holed.erase("blk.3.attn_k.weight");
  GgufImage hole_image(m, holed);
  Require(!g4::ModelWeights::Bind(*hole_image.reader(), &error).has_value(),
          "shared-KV prefix hole accepted");
  Tensors partial = tensors;
  partial.erase("blk.20.attn_k.weight");
  GgufImage partial_image(m, partial);
  Require(!g4::ModelWeights::Bind(*partial_image.reader(), &error).has_value(),
          "partial shared-KV tail accepted");
}

void CheckSharedKvWeights() {
  const auto base = Parse(TargetMetadata());
  Tensors tensors = TargetTensors(*base, 96);
  tensors.erase("blk.1.attn_k.weight");
  Metadata shared = TargetMetadata();
  shared["gemma4.attention.shared_kv_layers"] = std::uint32_t{1};
  GgufImage image(shared, tensors);
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "shared-KV weights rejected: " + error);
  Require(!w->layers[0].attn_k.empty() && w->layers[1].attn_k.empty() &&
              w->layers[1].attn_v.empty(),
          "shared-KV tail layer binds no KV");
  Require(w->ple_tensors_bound == 0 && w->layer_output_scales_bound == 2,
          "shared-KV miniature accounting");
}

void CheckPerLayerConfig() {
  const auto base = Parse(TargetMetadata());
  Require(base.has_value(), "base miniature rejected");
  Require(!base->HasPerLayerEmbeddings() && base->per_layer_input_dim == 0,
          "dense miniature must not carry PLE");
  const auto ple_base = Parse(PleMetadata());
  Require(ple_base.has_value() && ple_base->PerLayerInputTotal() == 32,
          "metadata-only PLE miniature rejected");
  const Tensors tensors = PleTensors(*ple_base, 96);
  {
    const auto [c, error] = ParseFull(PleMetadata(), tensors);
    Require(c.has_value(), "valid PLE miniature rejected: " + error);
    Require(c->HasPerLayerEmbeddings() && c->per_layer_input_dim == 16 &&
                c->PerLayerInputTotal() == 32,
            "PLE width fields");
  }
  const auto rejects = [&](const Metadata& meta, const Tensors& wrong,
                           const char* needle, const char* what) {
    const auto [c, error] = ParseFull(meta, wrong);
    Require(!c.has_value() && error.find(needle) != std::string::npos,
            std::string(what) + " (error: " + error + ")");
  };
  // A PLE width that disagrees with the stacked token table fails by name.
  Metadata wrong_dim = PleMetadata();
  wrong_dim["gemma4.embedding_length_per_layer_input"] = std::uint32_t{8};
  rejects(wrong_dim, tensors, "per_layer_token_embd", "PLE dim vs token table");
  // The projection must be [hidden, blocks x ple].
  Tensors wrong_proj = tensors;
  wrong_proj["per_layer_model_proj.weight"] = {
      {64, 16}, GgmlType::kF32, Zeros(64 * 16 * 4)};
  rejects(PleMetadata(), wrong_proj, "per_layer_model_proj",
          "PLE model projection shape");
  // The projection norm must be exactly the PLE width.
  Tensors wrong_norm = tensors;
  wrong_norm["per_layer_proj_norm.weight"] = F32(8);
  rejects(PleMetadata(), wrong_norm, "per_layer_proj_norm", "PLE norm shape");
  // PLE declared but its tensors absent from a real (tensor-carrying) file.
  rejects(PleMetadata(), TargetTensors(*base, 96), "per_layer_token_embd",
          "PLE declared without its tensors");
  // PLE tensors present but the width metadata says none.
  rejects(TargetMetadata(), tensors, "embedding_length_per_layer_input",
          "PLE tensors without the width metadata");
  // A partially present PLE surface fails by the missing tensor's name.
  Tensors partial = tensors;
  partial.erase("per_layer_model_proj.weight");
  rejects(PleMetadata(), partial, "per_layer_model_proj", "missing PLE tensor");
}

void CheckSharedKvConfig() {
  const auto base = Parse(TargetMetadata());
  Tensors tensors = TargetTensors(*base, 96);
  tensors.erase("blk.1.attn_k.weight");
  Metadata shared = TargetMetadata();
  shared["gemma4.attention.shared_kv_layers"] = std::uint32_t{1};
  {
    const auto [c, error] = ParseFull(shared, tensors);
    Require(c.has_value(), "shared-KV miniature rejected: " + error);
    Require(c->shared_kv_layers == 1, "shared-KV count recorded");
  }
  // GEM-02 / REG-009: when every layer carries attn_k the tensors
  // govern (the E2B declaration: shared_kv_layers=20, attn_k on all 35
  // layers) and the count is admitted with kv_tensors_on_all_layers.
  {
    const auto [c, error] =
        ParseFull(shared, TargetTensors(*base, 96));
    Require(c.has_value() && c->kv_tensors_on_all_layers,
            "all-carry shared-KV miniature rejected (error: " + error + ")");
  }
  // Genuine disagreements (a hole in the KV-owning prefix, a partly
  // carrying tail) still reject; CheckE2bRealArtifactAdmission covers
  // both shapes on the 35-layer image, where blk.0.attn_k is present
  // and the cross-check runs.
  // Sharing in every layer leaves no KV source.
  Metadata all_shared = TargetMetadata();
  all_shared["gemma4.attention.shared_kv_layers"] = std::uint32_t{2};
  const auto [c, error] = ParseFull(all_shared, tensors);
  Require(!c.has_value() &&
              error.find("shared_kv_layers") != std::string::npos,
          "all layers sharing KV (error: " + error + ")");
}

/// F16-105: SharedKvSource must never name a shared-KV tail layer. On an
/// E4B-shaped target (the trailing shared_kv_layers own no KV) the sources
/// are the last KV-owning layers of each kind; the pre-fix code returned
/// tail layers, whose null attn_k_norm faulted the first E4B draft
/// generation (HSA, QueryPostWaveKernel).

/// F16-156: every rewritten refusal names its cause AND its size. Each
/// trigger below asserts the exact sized fragment of the emitted message;
/// ERROR_SURFACE.md pairs these triggers with the full messages.
void CheckErrorSurface() {
  const auto reject_with = [&](const Metadata& meta, const char* needle,
                               const char* what) {
    GgufImage image(meta);
    Require(image.reader() != nullptr,
            "in-memory GGUF rejected: " + image.error());
    std::string error;
    const auto c = g4::Config::FromGguf(*image.reader(), &error);
    Require(!c.has_value() && error.find(needle) != std::string::npos,
            std::string(what) + " (error: " + error + ")");
  };
  const auto mutate = [&](const std::string& key,
                          gemma4_test::MetaValue value, const char* needle,
                          const char* what) {
    Metadata wrong = TargetMetadata();
    wrong[key] = std::move(value);
    reject_with(wrong, needle, what);
  };
  mutate("general.architecture", std::string("qwen35"),
         "general.architecture='qwen35'", "architecture names the actual");
  mutate("gemma4.block_count", std::uint32_t{0}, "block_count=0",
         "zero dimensions are sized");
  // GEM-02 / REG-008: differing per-layer widths are admitted now; a
  // zero width is the sized refusal that remains for this key.
  mutate("gemma4.feed_forward_length", I32Array{{128, 0}},
         "feed_forward_length has an invalid entry: entry 1 is 0",
         "per-layer FFN widths");
  mutate("gemma4.attention.sliding_window_pattern", BoolArray{{true}},
         "has 1 entries, expected block_count=2", "pattern length sized");
  mutate("gemma4.attention.value_length", std::uint32_t{64},
         "attention.key_length=128 vs attention.value_length=64",
         "key/value widths sized");
  {
    Metadata wrong = TargetMetadata();
    wrong["gemma4.attention.key_length_swa"] = std::uint32_t{48};
    wrong["gemma4.attention.value_length_swa"] = std::uint32_t{48};
    wrong["gemma4.rope.dimension_count_swa"] = std::uint32_t{48};
    reject_with(wrong, "head dimension 48 is not", "head dimension sized");
  }
  mutate("gemma4.rope.dimension_count", std::uint32_t{64},
         "rope.dimension_count=64 vs attention.key_length=128",
         "rope span sized");
  mutate("gemma4.rope.freq_base", -1.0F, "rope.freq_base=-1.000000",
         "rope base sized");
  mutate("gemma4.attention.sliding_window", std::uint32_t{0},
         "attention.sliding_window=0", "zero window sized");
  mutate("gemma4.attention.head_count_kv", I32Array{{3, 1}},
         "attention.head_count=4 is not a multiple of 3 KV heads",
         "GQA ratio sized");
  mutate("gemma4.attention.head_count_kv", I32Array{{0, 1}},
         "has an invalid entry: entry 0 is 0", "zero KV heads refused by name");
  mutate("gemma4.attention.head_count_kv", I32Array{{2}},
         "must describe every layer: it has 1 entries for 2 layers",
         "short per-layer array sized");
  mutate("gemma4.attention.shared_kv_layers", std::uint32_t{2},
         "shared_kv_layers=2", "shared-KV overflow sized");
  mutate("gemma4.attention.sliding_window_pattern", BoolArray{{true, true}},
         "0 global of 2 layers", "sliding/global mix sized");
  mutate("gemma4.final_logit_softcapping", -5.0F,
         "final_logit_softcapping=-5.000000", "negative softcap sized");
  {
    Metadata moe = MoeMetadata();
    moe["gemma4.expert_used_count"] = std::uint32_t{9};
    reject_with(moe, "expert_used_count=9", "expert routing sized");
    Metadata moe_widths = MoeMetadata();
    moe_widths["gemma4.expert_feed_forward_length"] = I32Array{{32, 16}};
    reject_with(moe_widths, "layer 1 declares expert_feed_forward_length=16",
                "per-layer expert widths sized");
  }
  // PLE width overflow: 70000 layers x 70000 width exceeds 2^32.
  {
    Metadata big = TargetMetadata();
    big["gemma4.block_count"] = std::uint32_t{70000};
    big["gemma4.attention.head_count_kv"] = std::uint32_t{1};
    big["gemma4.attention.sliding_window_pattern"] =
        BoolArray{std::vector<bool>(70000, true)};
    big["gemma4.embedding_length_per_layer_input"] = std::uint32_t{70000};
    reject_with(big, "block_count=70000 x embedding_length_per_layer_input=70000",
                "PLE width overflow sized");
  }
  // Binding-stage messages (shape, format, missing) carry their sizes too.
  const auto base = Parse(TargetMetadata());
  Require(base.has_value(), "base miniature rejected");
  const auto bind_reject = [&](const Tensors& tensors, const char* needle,
                               const char* what) {
    GgufImage image(TargetMetadata(), tensors);
    Require(image.reader() != nullptr,
            "in-memory GGUF rejected: " + image.error());
    std::string error;
    Require(!g4::ModelWeights::Bind(*image.reader(), &error) &&
                error.find(needle) != std::string::npos,
            std::string(what) + " (error: " + error + ")");
  };
  {
    Tensors tensors = TargetTensors(*base, 96);
    tensors.erase("blk.0.attn_q.weight");
    bind_reject(tensors, "missing tensor blk.0.attn_q.weight (expected shape "
                         "[64, 256, 1])",
                "missing tensor names its expected shape");
  }
  {
    Tensors tensors = TargetTensors(*base, 96);
    tensors["blk.0.attn_q.weight"] = Q8(64, 128);
    bind_reject(tensors, "has shape [64, 128, 1], expected [64, 256, 1]",
                "shape mismatch sizes both sides");
  }
  {
    Tensors tensors = TargetTensors(*base, 96);
    tensors["blk.0.attn_norm.weight"] = {
        {64}, GgmlType::kF16, Zeros(64 * 2)};
    bind_reject(tensors, "has unsupported format F16 (admitted: F32",
                "unsupported format lists the admitted formats");
  }
}

void CheckSharedKvSource() {
  g4::Config draft;
  draft.num_layers = 4;
  draft.sliding = {1, 0, 1, 0};
  g4::Config target;
  target.num_layers = 6;
  target.shared_kv_layers = 2;  // Layers 4 and 5 own no KV.
  target.sliding = {1, 0, 1, 0, 1, 0};
  Require(draft.SharedKvSource(0, target) == 2,
          "sliding draft reads the last KV-owning sliding layer");
  Require(draft.SharedKvSource(1, target) == 3,
          "global draft reads the last KV-owning global layer");
  Require(draft.SharedKvSource(2, target) == 2 &&
              draft.SharedKvSource(3, target) == 3,
          "every draft layer's KV source owns KV");
}

}  // namespace

int main() {
  return gemma4_test::Run([] {
    CheckTarget();
    CheckRejections();
    CheckExpertConfig();
    CheckWeights();
    CheckExpertWeights();
    CheckPerLayerConfig();
    CheckSharedKvConfig();
    CheckSharedKvSource();
    CheckErrorSurface();
    CheckPleWeights();
    CheckPleE2bGeometry();
    CheckE2bRealArtifactAdmission();
    CheckSharedKvWeights();
  });
}
