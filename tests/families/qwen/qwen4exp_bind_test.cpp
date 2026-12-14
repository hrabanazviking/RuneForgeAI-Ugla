// Q4-014: weight binding live for Qwen4-35B-A3B.
//
// The gate leg runs ModelWeights::Bind on the REAL Heretic GGUF (env
// GUFO_QWEN4_GGUF) and audits the result site by site: every TensorRef
// the trunk bind must populate is non-empty, every site class it must
// leave empty (attention refs on linear layers, SSM refs on attention
// layers, PLE refs off the PLE layer, all nextn refs) is empty, and the
// consumed-tensor accounting sums to the file's 882 tensors (Q4-001/002
// census): globals 6 (token_embd, output, output_hc norm/down/up,
// per_layer_token_embd) + 30 linear layers x 21 + 10 attention layers
// x 24 + 6 PLE sites at blk.1. Fused file tensors (hc down_inject,
// attn_qkv_gate, ssm_beta_alpha) count once; Bind exposes them as two
// sliced refs each.
// Negative legs (env GUFO_QWEN4_CORRUPT_DIR, the Q4-013 sparse copies):
// N2 (expert_count 512) fails inside Config with the field named; N3
// (blk.0.ffn_gate_exps.weight patched to F16) passes Config and fails
// inside Bind naming that tensor's unsupported format -- proving the
// rejection surface is Bind itself, not admission.
// Without the env vars the test is a no-op pass, so the ctest
// registration stays green on machines without the artifact (the
// admission test's pattern).
#include "src/families/qwen/qwen4exp_model/weights.hpp"

#include <cstdlib>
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
bool Bound(const TensorRef& t) { return !t.empty() && t.SizeBytes() > 0; }

std::unique_ptr<gufo::core::GgufReader> Open(const std::string& path) {
  std::string err;
  auto r = gufo::core::GgufReader::OpenFile(path, &err);
  Require(r != nullptr, "open " + path + ": " + err);
  return r;
}

void RealLegs(const std::string& path) {
  auto reader = Open(path);
  std::string err;
  auto w = ModelWeights::Bind(*reader, &err);
  Require(w.has_value(), "Bind succeeds on the real Heretic file: " + err);
  const Config& c = w->config;
  Require(c.num_layers == 40 && c.hidden_size == 2048 &&
              c.num_experts == 256 && c.vocab_size == 248320,
          "bound config: 40 layers, hidden 2048, 256 experts, vocab 248320");
  Require(!w->hadamard_folded, "no Hadamard/Prism metadata on this file");
  Require(w->layers.size() == 40, "40 layer weight sets bound");

  // Globals: 6 file tensors.
  Require(Bound(w->token_embd) && w->token_embd.type == gufo::core::GgmlType::kQ8_0 &&
              w->token_embd.rows == 248320,
          "token_embd bound Q8_0 [2048, 248320]");
  Require(Bound(w->output) && w->output.data != w->token_embd.data,
          "output bound as its own tensor (head not tied in this file)");
  Require(Bound(w->hc_head.norm) && Bound(w->hc_head.down) &&
              Bound(w->hc_head.up) && w->hc_head.inject.empty(),
          "output_hc mixer bound, inject absent on the head mixer");
  // PLE table: rows come from the FILE (160,003,584), not the computed
  // ple_rows (160,003,086) -- the Q4-001 NOTE / Q4-002 D4 rule.
  Require(Bound(w->ple_table) && w->ple_table.cols == 128 &&
              w->ple_table.rows == 160003584 &&
              w->ple_table.type == gufo::core::GgmlType::kQ8_0,
          "ple_table bound with file rows 160003584 (not computed 160003086)");
  Require(c.ple_rows == 160003086, "config ple_rows is the computed 160003086");
  long long consumed = 6;

  for (std::uint32_t il = 0; il < 40; ++il) {
    const LayerWeights& l = w->layers[il];
    const std::string at = "layer " + std::to_string(il) + ": ";
    const bool linear = c.IsLinearLayer(il);
    Require(l.linear == linear, at + "linear flag matches Config");
    // Hyper-connection mixers: norm + fused down_inject + up per mixer,
    // exposed as down + inject slices. 3 file tensors per mixer.
    for (const HcMixer* m : {&l.hc_attn, &l.hc_ffn}) {
      Require(Bound(m->norm) && Bound(m->down) && Bound(m->up) &&
                  Bound(m->inject),
              at + "hc mixer norm/down/up/inject all bound");
      Require(m->down.rows == 256 && m->inject.rows == 4 &&
                  m->down.data != m->inject.data,
              at + "fused down_inject sliced at the low-rank boundary");
    }
    consumed += 6;
    if (linear) {
      // 7 file tensors: fused qkv_gate, conv1d, fused beta_alpha, dt, a,
      // norm, out.
      Require(Bound(l.ssm_qkv) && Bound(l.ssm_gate) &&
                  Bound(l.ssm_conv1d) && Bound(l.ssm_alpha) &&
                  Bound(l.ssm_beta) && Bound(l.ssm_dt) && Bound(l.ssm_a) &&
                  Bound(l.ssm_norm) && Bound(l.ssm_out),
              at + "SSM/GDN sites all bound");
      Require(l.ssm_qkv.rows == 8192 && l.ssm_gate.rows == 4096 &&
                  l.ssm_beta.rows == 32 && l.ssm_alpha.rows == 32,
              at + "fused qkv_gate / beta_alpha sliced at their boundaries");
      Require(l.attn_q.empty() && l.attn_k.empty() && l.attn_v.empty() &&
                  l.attn_out.empty() && l.indexer_q.empty() &&
                  l.indexer_k.empty(),
              at + "attention sites empty on a linear layer");
      consumed += 7;
    } else {
      // 10 file tensors: q, k, v, out, q/k norms, indexer q/k + norms.
      Require(Bound(l.attn_q) && Bound(l.attn_k) && Bound(l.attn_v) &&
                  Bound(l.attn_out) && Bound(l.attn_q_norm) &&
                  Bound(l.attn_k_norm) && Bound(l.indexer_q) &&
                  Bound(l.indexer_k) && Bound(l.indexer_q_norm) &&
                  Bound(l.indexer_k_norm),
              at + "attention + indexer sites all bound");
      Require(l.ssm_qkv.empty() && l.ssm_gate.empty() &&
                  l.ssm_out.empty() && l.ssm_alpha.empty(),
              at + "SSM sites empty on an attention layer");
      consumed += 10;
    }
    if (il == 1) {
      Require(Bound(l.ple_key) && Bound(l.ple_value) &&
                  Bound(l.ple_norm_key) && Bound(l.ple_norm_query) &&
                  Bound(l.ple_norm_conv) && Bound(l.ple_conv1d),
              at + "PLE sites bound at the PLE layer");
      consumed += 6;
    } else {
      Require(l.ple_key.empty() && l.ple_value.empty() &&
                  l.ple_conv1d.empty(),
              at + "PLE sites empty off the PLE layer");
    }
    // MoE: 8 file tensors per layer.
    Require(Bound(l.router) && Bound(l.ffn_gate_exps) &&
                Bound(l.ffn_up_exps) && Bound(l.ffn_down_exps) &&
                Bound(l.shexp_gate_inp) && Bound(l.shexp_gate) &&
                Bound(l.shexp_up) && Bound(l.shexp_down),
            at + "MoE router/experts/shared-expert sites all bound");
    Require(l.ffn_gate_exps.experts == 256 &&
                l.ffn_gate_exps.type == gufo::core::GgmlType::kQ8_0,
            at + "routed experts bound Q8_0 x256");
    Require(l.nextn_enorm.empty() && l.nextn_eh_proj.empty() &&
                l.nextn_head.norm.empty(),
            at + "nextn sites empty (no NextN block in the trunk file)");
    consumed += 8;
  }
  Require(consumed == 882,
          "consumed-tensor accounting sums to 882, got " +
              std::to_string(consumed));
  // Q4-001/002 D8 corollary: no split Q8_0 inject/alpha/beta exists in
  // this file, so nothing needs device-side F32 expansion.
  long long expanded = 0;
  for (const auto& l : w->layers) expanded += ExpandedQ8_0Tensors(l);
  Require(expanded == 0, "ExpandedQ8_0Tensors == 0 on the fused file");
  std::cout << "real-file legs passed: Bind ok, 882/882 tensors consumed, "
               "0 unbound sites\n";
}

void NegativeLegs(const std::string& dir) {
  std::string err;
  {
    auto reader = Open(dir + "/n2-experts-512.gguf");
    auto w = ModelWeights::Bind(*reader, &err);
    Require(!w.has_value(), "N2: Bind rejects expert_count 512");
    Require(err.find("num_experts") != std::string::npos,
            "N2: rejection names num_experts (error was: \"" + err + "\")");
  }
  {
    auto reader = Open(dir + "/n3-expert-f16.gguf");
    auto w = ModelWeights::Bind(*reader, &err);
    Require(!w.has_value(), "N3: Bind rejects the F16 expert tensor");
    Require(err.find("blk.0.ffn_gate_exps.weight") != std::string::npos,
            "N3: rejection names the tensor (error was: \"" + err + "\")");
  }
  std::cout << "negative legs passed (N2 config rejection, N3 bind "
               "rejection)\n";
}
}  // namespace

int main() {
  try {
    bool ran = false;
    if (const char* p = std::getenv("GUFO_QWEN4_GGUF")) {
      RealLegs(p);
      ran = true;
    }
    if (const char* d = std::getenv("GUFO_QWEN4_CORRUPT_DIR")) {
      NegativeLegs(d);
      ran = true;
    }
    if (!ran)
      std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_bind_test: " << g_checks << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "qwen4exp_bind_test FAILED: " << e.what() << "\n";
    return 1;
  }
}
