#include "src/families/qwen/qwen4exp_model/upload_invariants.hpp"

#include <utility>

namespace gufo::models::qwen4exp {
namespace {
void AddMixer(std::vector<RequiredTensor>& out, const HcMixer& m,
              std::string_view prefix, bool with_inject) {
  out.push_back({&m.norm, prefix});
  out.push_back({&m.down, prefix});
  out.push_back({&m.up, prefix});
  if (with_inject) out.push_back({&m.inject, prefix});
}
}  // namespace

std::vector<RequiredTensor> RequiredLayerTensors(const LayerWeights& l,
                                                 bool ple, bool nextn) {
  std::vector<RequiredTensor> out;
  AddMixer(out, l.hc_attn, "hc_attn", true);
  AddMixer(out, l.hc_ffn, "hc_ffn", true);
  if (l.linear) {
    out.push_back({&l.ssm_qkv, "ssm_qkv"});
    out.push_back({&l.ssm_gate, "ssm_gate"});
    out.push_back({&l.ssm_conv1d, "ssm_conv1d"});
    out.push_back({&l.ssm_alpha, "ssm_alpha"});
    out.push_back({&l.ssm_beta, "ssm_beta"});
    out.push_back({&l.ssm_dt, "ssm_dt"});
    out.push_back({&l.ssm_a, "ssm_a"});
    out.push_back({&l.ssm_norm, "ssm_norm"});
    out.push_back({&l.ssm_out, "ssm_out"});
  } else {
    out.push_back({&l.attn_q, "attn_q"});
    out.push_back({&l.attn_k, "attn_k"});
    out.push_back({&l.attn_v, "attn_v"});
    out.push_back({&l.attn_out, "attn_out"});
    out.push_back({&l.attn_q_norm, "attn_q_norm"});
    out.push_back({&l.attn_k_norm, "attn_k_norm"});
    out.push_back({&l.indexer_q, "indexer_q"});
    out.push_back({&l.indexer_k, "indexer_k"});
    out.push_back({&l.indexer_q_norm, "indexer_q_norm"});
    out.push_back({&l.indexer_k_norm, "indexer_k_norm"});
  }
  if (ple) {
    out.push_back({&l.ple_key, "ple_key"});
    out.push_back({&l.ple_value, "ple_value"});
    out.push_back({&l.ple_norm_key, "ple_norm_key"});
    out.push_back({&l.ple_norm_query, "ple_norm_query"});
    out.push_back({&l.ple_norm_conv, "ple_norm_conv"});
    out.push_back({&l.ple_conv1d, "ple_conv1d"});
  }
  out.push_back({&l.router, "router"});
  out.push_back({&l.ffn_gate_exps, "ffn_gate_exps"});
  out.push_back({&l.ffn_up_exps, "ffn_up_exps"});
  out.push_back({&l.ffn_down_exps, "ffn_down_exps"});
  out.push_back({&l.shexp_gate_inp, "shexp_gate_inp"});
  out.push_back({&l.shexp_gate, "shexp_gate"});
  out.push_back({&l.shexp_up, "shexp_up"});
  out.push_back({&l.shexp_down, "shexp_down"});
  if (nextn) {
    out.push_back({&l.nextn_enorm, "nextn_enorm"});
    out.push_back({&l.nextn_hnorm, "nextn_hnorm"});
    AddMixer(out, l.nextn_head, "nextn_head", false);
  }
  return out;
}

std::vector<RequiredTensor> RequiredModelTensors(const ModelWeights& w) {
  std::vector<RequiredTensor> out;
  out.push_back({&w.token_embd, "token_embd"});
  out.push_back({&w.output, "output"});
  AddMixer(out, w.hc_head, "hc_head", false);
  return out;
}

bool CheckRequiredPresent(const std::vector<RequiredTensor>& required,
                          std::string* error) {
  for (const auto& r : required) {
    if (r.source == nullptr || r.source->empty()) {
      if (error != nullptr) {
        const std::string_view name =
            (r.source != nullptr && !r.source->name.empty()) ? r.source->name
                                                             : r.label;
        *error = "missing required tensor " + std::string(name);
      }
      return false;
    }
  }
  return true;
}

namespace {
void AddAllMixer(std::vector<const TensorRef*>& out, const HcMixer& m) {
  out.push_back(&m.norm); out.push_back(&m.down);
  out.push_back(&m.up); out.push_back(&m.inject);
}
void AddAllLayer(std::vector<const TensorRef*>& out, const LayerWeights& l) {
  AddAllMixer(out, l.hc_attn); AddAllMixer(out, l.hc_ffn);
  for (const TensorRef* t : {&l.ssm_qkv, &l.ssm_gate, &l.ssm_conv1d,
      &l.ssm_alpha, &l.ssm_beta, &l.ssm_dt, &l.ssm_a, &l.ssm_norm,
      &l.ssm_out, &l.attn_q, &l.attn_k, &l.attn_v, &l.attn_out,
      &l.attn_q_norm, &l.attn_k_norm, &l.indexer_q, &l.indexer_k,
      &l.indexer_q_norm, &l.indexer_k_norm, &l.ple_key, &l.ple_value,
      &l.ple_norm_key, &l.ple_norm_query, &l.ple_norm_conv, &l.ple_conv1d,
      &l.router, &l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps,
      &l.shexp_gate_inp, &l.shexp_gate, &l.shexp_up, &l.shexp_down,
      &l.nextn_enorm, &l.nextn_hnorm, &l.nextn_eh_proj,
      &l.nextn_fc_embedding, &l.nextn_fc_hidden})
    out.push_back(t);
  AddAllMixer(out, l.nextn_head);
}
}  // namespace

bool CheckTensorShape(const TensorRef& t, std::string* error) {
  if (t.empty()) return true;
  constexpr std::uint64_t kUint32Max = 0xFFFFFFFFULL;
  const std::string name = t.name.empty() ? "tensor" : std::string(t.name);
  for (const auto [label, value] :
       {std::pair{"cols", t.cols}, std::pair{"rows", t.rows},
        std::pair{"experts", t.experts}}) {
    if (value > kUint32Max) {
      if (error != nullptr)
        *error = "tensor " + name + ": " + label + " " +
                 std::to_string(value) + " exceeds the uint32 device range";
      return false;
    }
  }
  if (t.format_state == nullptr && t.RowBytes() == 0) {
    if (error != nullptr)
      *error = "tensor " + name +
               ": row bytes are 0 for its type and width (type/block "
               "mismatch)";
    return false;
  }
  return true;
}

bool ValidateUploadShapes(const ModelWeights& w, const MtpWeights* mtp,
                          std::string* error) {
  std::vector<const TensorRef*> all;
  all.push_back(&w.token_embd); all.push_back(&w.output);
  all.push_back(&w.ple_table);
  AddAllMixer(all, w.hc_head);
  for (const auto& l : w.layers) AddAllLayer(all, l);
  if (mtp != nullptr) AddAllLayer(all, mtp->block);
  for (const TensorRef* t : all)
    if (!CheckTensorShape(*t, error)) return false;
  return true;
}

bool ValidateUploadCompleteness(const ModelWeights& w, const MtpWeights* mtp,
                                std::string* error) {
  if (!CheckRequiredPresent(RequiredModelTensors(w), error)) return false;
  for (std::size_t i = 0; i < w.layers.size(); ++i) {
    const bool ple =
        w.config.IsPleLayer(static_cast<std::uint32_t>(i));
    if (!CheckRequiredPresent(RequiredLayerTensors(w.layers[i], ple, false),
                              error))
      return false;
  }
  if (mtp != nullptr &&
      !CheckRequiredPresent(RequiredLayerTensors(mtp->block, false, true),
                            error))
    return false;
  return ValidateUploadShapes(w, mtp, error);
}

}  // namespace gufo::models::qwen4exp
