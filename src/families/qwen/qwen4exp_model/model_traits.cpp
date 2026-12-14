#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"

#include <string_view>

namespace gufo::models::qwen4exp {

bool ModelTraits::AcceptsConfig(const Config& config,
                                std::string* error) const {
  if (config.MatchGeometry() == geometry()) {
    return true;
  }
  if (error != nullptr) {
    // Q4-013 (Q4-003 section 4, gate A4): name the first field that
    // differs from this model's geometry, expected vs actual.
    const Geometry& g = geometry();
    auto mismatch = [&g, this](std::string_view field,
                               std::uint64_t expected, std::uint64_t actual) {
      return "unsupported " + std::string(display_name()) +
             " kernel geometry: " + std::string(field) + " expected " +
             std::to_string(expected) + ", got " + std::to_string(actual);
    };
    if (config.num_layers != g.layers)
      *error = mismatch("num_layers", g.layers, config.num_layers);
    else if (config.hidden_size != g.hidden)
      *error = mismatch("hidden_size (embedding_length)", g.hidden,
                        config.hidden_size);
    else if (config.hc_low_rank != g.hc_rank)
      *error = mismatch("hc_low_rank", g.hc_rank, config.hc_low_rank);
    else if (config.num_heads != g.heads)
      *error = mismatch("num_heads", g.heads, config.num_heads);
    else if (config.ssm_num_v_heads != g.ssm_v_heads)
      *error = mismatch("ssm_num_v_heads", g.ssm_v_heads,
                        config.ssm_num_v_heads);
    else if (config.num_experts != g.experts)
      *error = mismatch("num_experts (expert_count)", g.experts,
                        config.num_experts);
    else if (config.num_experts_used != g.experts_used)
      *error = mismatch("num_experts_used", g.experts_used,
                        config.num_experts_used);
    else if (config.expert_ff != g.expert_ff)
      *error = mismatch("expert_ff", g.expert_ff, config.expert_ff);
    else if (config.shared_expert_ff != g.expert_ff)
      *error = mismatch("shared_expert_ff", g.expert_ff,
                        config.shared_expert_ff);
    else if (config.ple_layer >= 0 && config.ple_head_dim != g.ple_head_dim)
      *error = mismatch("ple_head_dim", g.ple_head_dim, config.ple_head_dim);
    else
      *error = "unsupported " + std::string(display_name()) +
               " kernel geometry";
  }
  return false;
}

bool ModelTraits::AcceptsWeights(const ModelWeights&, const MtpWeights*,
                                 std::string*) const {
  return true;
}

std::optional<sampling::TextSamplingDefaults> ModelTraits::SamplingDefaults()
    const {
  return sampling::PresetDefaults(sampling::TextModelPreset::kQwen38);
}

std::string ModelTraits::ResolveMtpPath(const core::GgufReader& reader,
                                        const std::string& model_path,
                                        const std::string& requested) const {
  if (!requested.empty())
    return requested;
  const auto blocks = reader.GetMetadataUint32("qwen4exp.block_count");
  const auto nextn =
      reader.GetMetadataUint32("qwen4exp.nextn_predict_layers").value_or(0);
  if (!blocks || nextn != 1 || *blocks == 0)
    return {};
  const std::string name =
      "blk." + std::to_string(*blocks - 1) + ".nextn.eh_proj.weight";
  return reader.FindTensor(name) != nullptr ? model_path : std::string{};
}

std::uint32_t ModelTraits::DraftVocabPrefix() const noexcept {
  return speculative::kDraftVocabPrefix;
}

DraftExtensionTokens ModelTraits::DraftExtension(
    const tokenization::QwenTokenizer&, std::uint32_t, std::uint32_t) const {
  return {};
}

float ModelTraits::MtpAloneDropProbability() const noexcept {
  return 0.0F;
}

LoraSites ModelTraits::TextLoraSites() const noexcept {
  return {};
}

}  // namespace gufo::models::qwen4exp
