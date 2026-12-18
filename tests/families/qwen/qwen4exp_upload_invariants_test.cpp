// Upload invariants (C9-W25): the host-side completeness checks the
// ROCm Uploader runs on both its walks. A source-built ModelWeights
// missing a required tensor must fail here, naming the tensor, instead
// of loading with a null device tensor and faulting in a kernel.
#include "src/families/qwen/qwen4exp_model/upload_invariants.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace gufo::models::qwen4exp;
int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error(m);
}
const std::uint8_t kDummy = 0;
TensorRef Fake(std::string_view name) {
  TensorRef t;
  t.data = &kDummy;
  t.type = gufo::core::GgmlType::kF32;
  t.cols = 32;
  t.rows = 1;
  t.experts = 1;
  t.name = name;
  return t;
}
void FillMixer(HcMixer& m, const char* /*p*/, bool inject) {
  m.norm = Fake("mixer_norm");
  m.down = Fake("mixer_down");
  m.up = Fake("mixer_up");
  if (inject) m.inject = Fake("mixer_inject");
}
void FillLayer(LayerWeights& l, bool linear) {
  l.linear = linear;
  FillMixer(l.hc_attn, "hc_attn", true);
  FillMixer(l.hc_ffn, "hc_ffn", true);
  if (linear) {
    l.ssm_qkv = Fake("ssm_qkv"); l.ssm_gate = Fake("ssm_gate");
    l.ssm_conv1d = Fake("ssm_conv1d"); l.ssm_alpha = Fake("ssm_alpha");
    l.ssm_beta = Fake("ssm_beta"); l.ssm_dt = Fake("ssm_dt");
    l.ssm_a = Fake("ssm_a"); l.ssm_norm = Fake("ssm_norm");
    l.ssm_out = Fake("ssm_out");
  } else {
    l.attn_q = Fake("attn_q"); l.attn_k = Fake("attn_k");
    l.attn_v = Fake("attn_v"); l.attn_out = Fake("attn_out");
    l.attn_q_norm = Fake("attn_q_norm"); l.attn_k_norm = Fake("attn_k_norm");
    l.indexer_q = Fake("indexer_q"); l.indexer_k = Fake("indexer_k");
    l.indexer_q_norm = Fake("indexer_q_norm");
    l.indexer_k_norm = Fake("indexer_k_norm");
  }
  l.router = Fake("router"); l.ffn_gate_exps = Fake("ffn_gate_exps");
  l.ffn_up_exps = Fake("ffn_up_exps"); l.ffn_down_exps = Fake("ffn_down_exps");
  l.shexp_gate_inp = Fake("shexp_gate_inp"); l.shexp_gate = Fake("shexp_gate");
  l.shexp_up = Fake("shexp_up"); l.shexp_down = Fake("shexp_down");
}
ModelWeights Complete() {
  ModelWeights w;
  w.config.num_layers = 2;
  w.config.full_attention_interval = 2;  // layer 0 linear, layer 1 attention
  w.config.ple_layer = -1;
  w.token_embd = Fake("token_embd");
  w.output = Fake("output");
  FillMixer(w.hc_head, "hc_head", false);
  w.layers.resize(2);
  FillLayer(w.layers[0], true);
  FillLayer(w.layers[1], false);
  return w;
}
bool FailsNaming(const ModelWeights& w, const MtpWeights* mtp,
                 const std::string& needle) {
  std::string err;
  return !ValidateUploadCompleteness(w, mtp, &err) &&
         err.find(needle) != std::string::npos;
}
}  // namespace

int main() {
  try {
    std::string err;
    Require(ValidateUploadCompleteness(Complete(), nullptr, &err),
            "complete synthetic weights pass: " + err);
    { auto w = Complete(); w.layers[0].ssm_out = {};
      Require(FailsNaming(w, nullptr, "ssm_out"), "missing ssm_out fails named"); }
    { auto w = Complete(); w.token_embd = {};
      Require(FailsNaming(w, nullptr, "token_embd"), "missing token_embd fails named"); }
    { auto w = Complete(); w.output = {};
      Require(FailsNaming(w, nullptr, "output"), "missing output fails named"); }
    { auto w = Complete(); w.hc_head.up = {};
      Require(FailsNaming(w, nullptr, "hc_head"), "missing hc_head up fails named"); }
    { auto w = Complete(); w.layers[1].attn_out = {};
      Require(FailsNaming(w, nullptr, "attn_out"), "missing attn_out fails named"); }
    { auto w = Complete(); w.layers[1].indexer_k = {};
      Require(FailsNaming(w, nullptr, "indexer_k"), "missing indexer_k fails named"); }
    { auto w = Complete(); w.layers[0].ffn_down_exps = {};
      Require(FailsNaming(w, nullptr, "ffn_down_exps"), "missing ffn_down_exps fails named"); }
    // PLE empties are legal off the PLE layer, required on it.
    { auto w = Complete(); w.config.ple_layer = 0;
      Require(FailsNaming(w, nullptr, "ple_key"), "PLE layer missing ple_key fails named");
      w.layers[0].ple_key = Fake("ple_key");
      w.layers[0].ple_value = Fake("ple_value");
      w.layers[0].ple_norm_key = Fake("ple_norm_key");
      w.layers[0].ple_norm_query = Fake("ple_norm_query");
      w.layers[0].ple_norm_conv = Fake("ple_norm_conv");
      w.layers[0].ple_conv1d = Fake("ple_conv1d");
      Require(ValidateUploadCompleteness(w, nullptr, &err),
              "filled PLE layer passes: " + err); }
    // MTP block: nextn required there, legal-empty on trunk layers.
    { MtpWeights mtp; FillLayer(mtp.block, false);
      mtp.block.nextn_enorm = Fake("nextn_enorm");
      mtp.block.nextn_hnorm = Fake("nextn_hnorm");
      FillMixer(mtp.block.nextn_head, "nextn_head", false);
      Require(ValidateUploadCompleteness(Complete(), &mtp, &err),
              "complete MTP passes: " + err);
      mtp.block.nextn_enorm = {};
      Require(FailsNaming(Complete(), &mtp, "nextn_enorm"),
              "MTP missing nextn_enorm fails named"); }
    // D9: a dimension at 2^32 would wrap in DeviceTensor formation.
    { auto w = Complete(); w.layers[0].ssm_out.cols = std::uint64_t{1} << 32;
      Require(FailsNaming(w, nullptr, "ssm_out"), "oversized cols fails named");
      std::string e2; Require(!ValidateUploadCompleteness(w, nullptr, &e2) &&
              e2.find("uint32") != std::string::npos, "oversized dim names uint32 range"); }
    { auto w = Complete(); w.layers[1].attn_q.rows = std::uint64_t{1} << 32;
      Require(FailsNaming(w, nullptr, "attn_q"), "oversized rows fails named"); }
    // D9: RowBytes()==0 (Q8_0 width not a whole number of 32-blocks).
    { auto w = Complete(); w.layers[0].ssm_out.type = gufo::core::GgmlType::kQ8_0;
      w.layers[0].ssm_out.cols = 33;
      Require(FailsNaming(w, nullptr, "ssm_out"), "zero row bytes fails named"); }
    // D8: UploadWidened handles exactly F16/BF16/Q5_K; Q8_0 and F32
    // must fail there, never be reinterpreted as BF16.
    Require(WidenedTypeSupported(gufo::core::GgmlType::kF16) &&
            WidenedTypeSupported(gufo::core::GgmlType::kBF16) &&
            WidenedTypeSupported(gufo::core::GgmlType::kQ5_K),
            "widened types: F16/BF16/Q5_K supported");
    Require(!WidenedTypeSupported(gufo::core::GgmlType::kQ8_0) &&
            !WidenedTypeSupported(gufo::core::GgmlType::kF32) &&
            !WidenedTypeSupported(gufo::core::GgmlType::kQ6_K),
            "widened types: Q8_0/F32/Q6_K rejected");
    // D7: MTP projection form selection.
    Require(SelectMtpProjectionForm(false, false, false) ==
                MtpProjectionForm::kNone, "no MTP form: none");
    Require(SelectMtpProjectionForm(true, false, false) ==
                MtpProjectionForm::kCombined, "combined only: split it");
    Require(SelectMtpProjectionForm(false, true, true) ==
                MtpProjectionForm::kSeparateHalves, "halves only: use them");
    Require(SelectMtpProjectionForm(true, true, true) ==
                MtpProjectionForm::kSeparateHalves,
            "both forms: halves preferred, combined not uploaded");
    Require(SelectMtpProjectionForm(true, true, false) ==
                MtpProjectionForm::kHalfOnly &&
            SelectMtpProjectionForm(false, false, true) ==
                MtpProjectionForm::kHalfOnly,
            "exactly one half: error form");
    std::cout << "qwen4exp_upload_invariants_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
