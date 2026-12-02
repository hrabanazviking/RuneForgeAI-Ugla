// F16-025 gate (CPU): PLE injection + shared-KV behaviour at the
// layer boundaries of the Gemma 4 pattern (PLE_SPEC.md section 7).
//
// The miniature mirrors the E4B pattern at small scale: 12 blocks in
// the SSSSSF repeating pattern (global / full-attention blocks at 5
// and 11), shared_kv_layers = 6, so blocks 6..11 form the shared tail
// exactly as blocks 24..41 do on the real model. One miniature thus
// contains every boundary class:
//   - the first global layer (5), also the global KV source and the
//     last own-KV block;
//   - SWA->global (4->5) and global->SWA (5->6) transitions, the
//     latter coinciding with the own->shared transition;
//   - the first shared-KV layer (6, sliding, kv_source = 4);
//   - the shared tail 6..11 ending in a shared global layer (11,
//     kv_source = 5), with an SWA->global transition inside the tail
//     (10->11).
//
//  1. Injection at every boundary: zero attention/FFN weights, real
//     PLE weights, a distinct layer_output_scale per block. Each block
//     reduces to (x + PLE branch(x)) * scale, computed independently
//     in this test in double precision from x0 and the exposed
//     ple_in. A skipped, mis-sliced or mis-ordered injection at ANY
//     boundary layer changes that layer's traced output and fails.
//  2. KV-source behaviour: single-token prefill (attention weight is
//     exactly 1 on the only position, so a shared block's attention
//     output IS its source block's cached V). Blocks 4 (sliding) and
//     5 (global) write distinguishable V caches; shared probes 6 and
//     11 read them through a diagonal attn_output. The traced outputs
//     must match the in-test computation from the SOURCE caches, and
//     mutating one source's V projection must move only the traces
//     of the shared blocks that read that source.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ple_inject.hpp"
#include "reference.hpp"
#include "tests/check.hpp"
#include "tests/gguf_builder.hpp"
#include "weights.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;
using gemma4_test::Run;
using gemma4_test::GgufImage;
using gemma4_test::Metadata;
using gemma4_test::TensorSpec;
using gemma4_test::Tensors;
using gemma4_test::BoolArray;
using gemma4_test::I32Array;
using gufo::core::GgmlType;

namespace {

constexpr int kBlocks = 12;
constexpr int kOwn = 6;  // blocks 0..5 own KV; 6..11 shared tail

bool Sliding(int b) { return b % 6 != 5; }

std::vector<float> Values(std::size_t n, std::uint32_t seed) {
  std::vector<float> v(n);
  std::uint32_t state = seed;
  for (std::size_t i = 0; i < n; ++i) {
    state = state * 1664525U + 1013904223U;
    v[i] = static_cast<float>((state >> 8) & 0xFFFF) / 65536.0F - 0.5F;
  }
  return v;
}

float Half(float v) { return static_cast<float>(static_cast<_Float16>(v)); }

TensorSpec F16FromValues(std::uint64_t cols, std::uint64_t rows,
                         const std::vector<float>& values) {
  std::vector<std::uint8_t> data(values.size() * 2);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto half = static_cast<_Float16>(values[i]);
    std::memcpy(data.data() + i * 2, &half, 2);
  }
  return {{cols, rows}, GgmlType::kF16, data};
}

TensorSpec F16Spec(std::uint64_t cols, std::uint64_t rows, std::uint32_t seed) {
  return F16FromValues(cols, rows, Values(cols * rows, seed));
}

TensorSpec F16Zero(std::uint64_t cols, std::uint64_t rows) {
  return {{cols, rows}, GgmlType::kF16,
          std::vector<std::uint8_t>(cols * rows * 2, 0)};
}

TensorSpec F16Diag(std::uint64_t cols, std::uint64_t rows, float s) {
  std::vector<float> v(cols * rows, 0.0F);
  for (std::uint64_t i = 0; i < rows && i < cols; ++i) v[i * cols + i] = s;
  return F16FromValues(cols, rows, v);
}

TensorSpec F32Vec(std::uint64_t n, float value) {
  std::vector<std::uint8_t> data(n * 4);
  for (std::uint64_t i = 0; i < n; ++i) {
    std::memcpy(data.data() + i * 4, &value, 4);
  }
  return {{n}, GgmlType::kF32, data};
}

double GeluTanhRef(double x) {
  return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

std::vector<double> RmsNormRef(const std::vector<double>& x, std::size_t off,
                               std::size_t len, bool weighted) {
  double ss = 0.0;
  for (std::size_t i = 0; i < len; ++i) ss += x[off + i] * x[off + i];
  const double rms = 1.0 / std::sqrt(ss / static_cast<double>(len) + 1e-6);
  std::vector<double> out(len);
  for (std::size_t i = 0; i < len; ++i)
    out[i] = x[off + i] * rms * (weighted ? 1.0 : 1.0);
  return out;
}

Metadata MiniMetadata() {
  const std::string p = "gemma4.";
  Metadata m = {
      {"general.architecture", std::string("gemma4")},
      {p + "block_count", std::uint32_t{kBlocks}},
      {p + "context_length", std::uint32_t{4096}},
      {p + "embedding_length", std::uint32_t{64}},
      {p + "feed_forward_length", std::uint32_t{128}},
      {p + "attention.head_count", std::uint32_t{4}},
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
      {p + "attention.shared_kv_layers", std::uint32_t{kBlocks - kOwn}},
      {p + "embedding_length_per_layer_input", std::uint32_t{16}},
  };
  I32Array kv;
  BoolArray pat;
  for (int b = 0; b < kBlocks; ++b) {
    kv.values.push_back(Sliding(b) ? 2 : 1);
    pat.values.push_back(Sliding(b));
  }
  m[p + "attention.head_count_kv"] = kv;
  m[p + "attention.sliding_window_pattern"] = pat;
  return m;
}

Tensors Globals() {
  Tensors t;
  t["token_embd.weight"] = F16Spec(64, 8, 11);
  t["output_norm.weight"] = F32Vec(64, 1.0F);
  t["rope_freqs.weight"] = F32Vec(64, 1.0F);
  t["per_layer_token_embd.weight"] = F16Spec(16 * kBlocks, 8, 99);
  t["per_layer_model_proj.weight"] = F16Spec(64, 16 * kBlocks, 97);
  t["per_layer_proj_norm.weight"] = F32Vec(16, 1.0F);
  return t;
}

// Common block tensors. `kv` false builds a shared-tail block (no K/V
// tensors at all). PLE weights are real unless ple_proj_zero is set.
void AddBlockBase(Tensors* t, int b, bool kv, float scale,
                  bool ple_proj_zero) {
  const std::string p = "blk." + std::to_string(b) + ".";
  const std::uint32_t s = static_cast<std::uint32_t>(b);
  const bool sliding = Sliding(b);
  const std::uint64_t qdim = sliding ? 256 : 512;
  const std::uint64_t hdim = sliding ? 64 : 128;
  (*t)[p + "attn_norm.weight"] = F32Vec(64, 1.0F);
  (*t)[p + "attn_q.weight"] = F16Zero(64, qdim);
  if (kv) {
    (*t)[p + "attn_k.weight"] = F16Zero(64, 128);
    (*t)[p + "attn_v.weight"] = F16Zero(64, 128);
    (*t)[p + "attn_k_norm.weight"] = F32Vec(hdim, 1.0F);
  }
  (*t)[p + "attn_q_norm.weight"] = F32Vec(hdim, 1.0F);
  (*t)[p + "attn_output.weight"] = F16Zero(qdim, 64);
  (*t)[p + "post_attention_norm.weight"] = F32Vec(64, 1.0F);
  (*t)[p + "ffn_norm.weight"] = F32Vec(64, 1.0F);
  (*t)[p + "ffn_gate.weight"] = F16Zero(64, 128);
  (*t)[p + "ffn_up.weight"] = F16Zero(64, 128);
  (*t)[p + "ffn_down.weight"] = F16Zero(128, 64);
  (*t)[p + "post_ffw_norm.weight"] = F32Vec(64, 1.0F);
  (*t)[p + "layer_output_scale.weight"] = F32Vec(1, scale);
  (*t)[p + "inp_gate.weight"] = F16Spec(64, 16, 91 + s);
  (*t)[p + "proj.weight"] =
      ple_proj_zero ? F16Zero(16, 64) : F16Spec(16, 64, 93 + s);
  (*t)[p + "post_norm.weight"] = F32Vec(64, 1.0F);
}

float LayerScale(int l) { return 0.5F + 0.25F * static_cast<float>(l % 5); }

// Test 1: exact PLE injection at every layer of the patterned
// miniature, boundaries included. Zero attention/FFN make each block
// exactly (x + PLE branch(x)) * scale; the branch is recomputed here
// in double precision from x0 and the exposed ple_in.
void CheckPleAcrossBoundaries() {
  Tensors t = Globals();
  for (int b = 0; b < kBlocks; ++b)
    AddBlockBase(&t, b, b < kOwn, LayerScale(b), false);
  GgufImage image(MiniMetadata(), t);
  Require(image.reader() != nullptr, "boundary miniature rejected: " + image.error());
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "boundary weights rejected: " + error);
  g4::Reference ref(*w, g4::Reference::Storage::kFloat32);
  ref.SetTrace(true);
  const std::vector<g4::TokenId> tokens = {3, 0};
  ref.Forward(tokens, nullptr, nullptr);
  const std::vector<float>& trace = ref.LayerTrace();
  const std::vector<float>& ple_in = ref.PerLayerInputs();
  Require(trace.size() == static_cast<std::size_t>(kBlocks) * 2 * 64,
          "boundary trace shape");
  Require(ple_in.size() == static_cast<std::size_t>(kBlocks) * 2 * 16,
          "boundary ple_in shape");
  const std::vector<float> emb = Values(64 * 8, 11);
  for (std::size_t r = 0; r < 2; ++r) {
    std::vector<double> x(64);
    for (std::size_t i = 0; i < 64; ++i)
      x[i] = Half(emb[tokens[r] * 64 + i]) * 8.0;  // sqrt(64)
    for (int l = 0; l < kBlocks; ++l) {
      const std::vector<float> gw = Values(64 * 16, 91 + l);
      const std::vector<float> pw = Values(16 * 64, 93 + l);
      std::vector<double> act(16);
      for (std::size_t j = 0; j < 16; ++j) {
        double acc = 0.0;
        for (std::size_t c = 0; c < 64; ++c) acc += Half(gw[j * 64 + c]) * x[c];
        act[j] = GeluTanhRef(acc) * ple_in[(r * kBlocks + l) * 16 + j];
      }
      std::vector<double> branch(64);
      double ss = 0.0;
      for (std::size_t j = 0; j < 64; ++j) {
        double acc = 0.0;
        for (std::size_t c = 0; c < 16; ++c) acc += Half(pw[j * 16 + c]) * act[c];
        branch[j] = acc;
        ss += acc * acc;
      }
      const double rms = 1.0 / std::sqrt(ss / 64.0 + 1e-6);
      double peak_delta = 0.0;
      for (std::size_t i = 0; i < 64; ++i) {
        const double want = (x[i] + branch[i] * rms) * LayerScale(l);
        peak_delta = std::max(peak_delta, std::fabs(branch[i] * rms));
        const double got = trace[(static_cast<std::size_t>(l) * 2 + r) * 64 + i];
        Require(std::fabs(got - want) < 1e-4,
                "PLE injection mismatch at boundary layer " +
                    std::to_string(l));
        x[i] = want;
      }
      Require(peak_delta > 0.01,
              "PLE branch must be non-trivial at layer " + std::to_string(l));
    }
  }
}

// Test 2: KV-source behaviour at the shared boundary. Builds the
// probe miniature (PLE branch zeroed by a zero proj, so blocks are
// attention-only), runs a single-token prefill, returns the trace.
std::vector<float> RunKvMini(std::uint32_t seed_v4, std::uint32_t seed_v5,
                             bool decode) {
  Tensors t = Globals();
  for (int b = 0; b < kBlocks; ++b)
    AddBlockBase(&t, b, b < kOwn, 1.0F, true);
  t["blk.4.attn_k.weight"] = F16Spec(64, 128, 201);
  t["blk.4.attn_v.weight"] = F16Spec(64, 128, seed_v4);
  t["blk.5.attn_k.weight"] = F16Spec(64, 128, 205);
  t["blk.5.attn_v.weight"] = F16Spec(64, 128, seed_v5);
  t["blk.6.attn_q.weight"] = F16Spec(64, 256, 206);
  t["blk.6.attn_output.weight"] = F16Diag(256, 64, 0.5F);
  t["blk.11.attn_q.weight"] = F16Spec(64, 512, 211);
  t["blk.11.attn_output.weight"] = F16Diag(512, 64, 0.5F);
  GgufImage image(MiniMetadata(), t);
  Require(image.reader() != nullptr, "kv miniature rejected: " + image.error());
  std::string error;
  const auto w = g4::ModelWeights::Bind(*image.reader(), &error);
  Require(w.has_value(), "kv weights rejected: " + error);
  g4::Reference ref(*w, g4::Reference::Storage::kFloat32);
  ref.SetTrace(true);
  const std::vector<g4::TokenId> token = {3};
  ref.Forward(token, nullptr, nullptr);
  std::vector<float> trace = ref.LayerTrace();
  Require(trace.size() == static_cast<std::size_t>(kBlocks) * 64,
          "kv trace shape");
  if (decode) {
    const std::vector<g4::TokenId> step = {4};
    ref.Forward(step, nullptr, nullptr);  // shared sources reused in decode
    for (float v : ref.LayerTrace())
      Require(std::isfinite(v), "kv decode trace finite");
  }
  return trace;
}

double LayerRowDiff(const std::vector<float>& a, const std::vector<float>& b,
                    int layer) {
  double peak = 0.0;
  for (std::size_t i = 0; i < 64; ++i)
    peak = std::max(peak, std::fabs(static_cast<double>(a[layer * 64 + i]) -
                                    static_cast<double>(b[layer * 64 + i])));
  return peak;
}

void CheckKvSourceBoundaries() {
  const std::vector<float> trace = RunKvMini(301, 401, true);
  const std::vector<float> emb = Values(64 * 8, 11);
  std::vector<double> x0(64);
  for (std::size_t i = 0; i < 64; ++i) x0[i] = Half(emb[3 * 64 + i]) * 8.0;
  const std::vector<double> h = RmsNormRef(x0, 0, 64, true);
  // Source caches: V of block 4 (sliding source) and block 5 (global
  // source), each the per-head weightless RMS norm of the V projection
  // of the normed embedding (every earlier block passes x0 through).
  auto project_v = [&](std::uint32_t seed) {
    const std::vector<float> w = Values(64 * 128, seed);
    std::vector<double> full(128);
    for (std::size_t j = 0; j < 128; ++j) {
      double acc = 0.0;
      for (std::size_t c = 0; c < 64; ++c) acc += Half(w[j * 64 + c]) * h[c];
      full[j] = acc;
    }
    return full;
  };
  const std::vector<double> v4 = project_v(301);
  const std::vector<double> v5 = project_v(401);
  std::vector<double> cache4(128), cache5(128);
  for (int hh = 0; hh < 2; ++hh) {
    const std::vector<double> n = RmsNormRef(v4, hh * 64, 64, false);
    for (std::size_t i = 0; i < 64; ++i) cache4[hh * 64 + i] = n[i];
  }
  {
    const std::vector<double> n = RmsNormRef(v5, 0, 128, false);
    for (std::size_t i = 0; i < 128; ++i) cache5[i] = n[i];
  }
  // Shared sliding probe (layer 6): attention output is source 4's
  // cached V head 0, through the diagonal output projection and the
  // post-attention norm, added to x0.
  std::vector<double> x6(64);
  {
    std::vector<double> pre(64);
    for (std::size_t i = 0; i < 64; ++i) pre[i] = 0.5 * cache4[i];
    const std::vector<double> o = RmsNormRef(pre, 0, 64, true);
    double peak = 0.0;
    for (std::size_t i = 0; i < 64; ++i) {
      x6[i] = x0[i] + o[i];
      peak = std::max(peak, std::fabs(o[i]));
      Require(std::fabs(trace[6 * 64 + i] - x6[i]) < 1e-4,
              "shared sliding layer 6 must read kv_source 4 cache");
    }
    Require(peak > 0.01, "layer 6 attention contribution non-trivial");
  }
  // Shared global probe (layer 11): same, from source 5's cache, on
  // top of layer 6's output (layers 7..10 pass through).
  {
    std::vector<double> pre(64);
    for (std::size_t i = 0; i < 64; ++i) pre[i] = 0.5 * cache5[i];
    const std::vector<double> o = RmsNormRef(pre, 0, 64, true);
    double peak = 0.0;
    for (std::size_t i = 0; i < 64; ++i) {
      const double want = x6[i] + o[i];
      peak = std::max(peak, std::fabs(o[i]));
      Require(std::fabs(trace[11 * 64 + i] - want) < 1e-4,
              "shared global layer 11 must read kv_source 5 cache");
    }
    Require(peak > 0.01, "layer 11 attention contribution non-trivial");
  }
  // Source separation: mutating one source's V projection moves only
  // the shared traces that read that source.
  // Separation is judged on each probe's attention contribution
  // (trace[layer] - trace[layer-1]): the residual stream legitimately
  // carries layer 6's output into layer 11, so the raw layer-11 trace
  // depends on source 4 through its input, not through its KV read.
  auto contribution = [](const std::vector<float>& tr, int layer,
                         std::size_t i) {
    return static_cast<double>(tr[layer * 64 + i]) -
           static_cast<double>(tr[(layer - 1) * 64 + i]);
  };
  auto contrib_diff = [&](const std::vector<float>& a,
                          const std::vector<float>& b, int layer) {
    double peak = 0.0;
    for (std::size_t i = 0; i < 64; ++i)
      peak = std::max(peak, std::fabs(contribution(a, layer, i) -
                                      contribution(b, layer, i)));
    return peak;
  };
  const std::vector<float> mut4 = RunKvMini(302, 401, false);
  Require(LayerRowDiff(trace, mut4, 6) > 1e-3,
          "layer 6 trace must depend on source 4 V");
  Require(contrib_diff(trace, mut4, 11) < 1e-5,
          "layer 11 KV contribution must not depend on source 4 V");
  const std::vector<float> mut5 = RunKvMini(301, 402, false);
  Require(contrib_diff(trace, mut5, 11) > 1e-3,
          "layer 11 KV contribution must depend on source 5 V");
  Require(LayerRowDiff(trace, mut5, 6) < 1e-5,
          "layer 6 trace must not depend on source 5 V");
}

}  // namespace

int main() {
  return Run([] {
    CheckPleAcrossBoundaries();
    CheckKvSourceBoundaries();
  });
}
