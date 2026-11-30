// F3 stage 2: llama CPU forward proofs.
//
// Synthetic stack at llama geometry proportions (hidden 128, 2 heads x
// head_dim 64 -- the pinned files' head_dim -- MHA, ffn 256, vocab 64,
// NeoX RoPE theta 130000 rotary 64) with deterministic non-trivial F32
// weights, built by hand (the GGUF builder's tensors are zero-filled,
// which would make every hidden state trivially zero).
//
// Proofs:
//  1. Continuation bisect (the dense slice's method): prefill-all vs
//     prefill-prefix + decode-steps final hidden states -- cosine and
//     max-abs reported; the shared per-token path must agree tightly.
//  2. Silent-no-op audit for head_dim 64: the same token at different
//     positions, and the same final token after different prefixes,
//     must produce DIFFERENT hidden states (a no-op attention or a
//     dropped RoPE would fail this), and hidden states are non-zero.
//  3. Logits finite + greedy argmax deterministic across reruns.
//  4. Context overflow refuses by name; nothing partial is appended.
// Env-gated real-artifact smoke: both pinned files prefill 8 tokens
// and decode 4 more with finite logits (the full grade is the gate
// harness, not this test).
#include "src/models/llama/forward.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace {
using namespace gufo::models::llama;

void Expect(bool c, const std::string& m) {
  if (!c) {
    std::cerr << "FAIL: " << m << "\n";
    std::exit(1);
  }
}

struct Owned {
  std::vector<float> data;
  LlamaTensorRef Ref() const {
    return {.data = data.data(),
            .type = gufo::core::GgmlType::kF32,
            .num_elements = data.size(),
            .available_bytes = data.size() * sizeof(float)};
  }
};

std::uint32_t g_seed = 12345;
float Frand() {  // deterministic LCG in [-0.5, 0.5)
  g_seed = g_seed * 1664525U + 1013904223U;
  return static_cast<float>((g_seed >> 8) & 0xFFFFFF) / 16777216.0F - 0.5F;
}
Owned Make(std::size_t n, float scale = 0.2F) {
  Owned o;
  o.data.resize(n);
  for (float& v : o.data)
    v = Frand() * scale;
  return o;
}
Owned MakeNorm(std::size_t n) {
  Owned o;
  o.data.assign(n, 1.0F);
  return o;
}

struct Fixture {
  static constexpr std::uint32_t kHidden = 128, kHeads = 2, kHeadDim = 64;
  static constexpr std::uint32_t kInter = 256, kVocab = 64, kLayers = 2;
  std::vector<Owned> store;  // owns all tensor storage
  LlamaModelWeights w;
  Fixture() {
    auto add = [&](Owned o) -> LlamaTensorRef {
      store.push_back(std::move(o));
      return store.back().Ref();
    };
    w.config.architecture = "llama";
    w.config.num_layers = kLayers;
    w.config.hidden_size = kHidden;
    w.config.intermediate_size = kInter;
    w.config.num_attention_heads = kHeads;
    w.config.num_key_value_heads = kHeads;
    w.config.head_dim = kHeadDim;
    w.config.value_dim = kHeadDim;
    w.config.vocab_size = kVocab;
    w.config.context_length = 64;
    w.config.rotary_dim = kHeadDim;
    w.config.rope_theta = 130000.0F;
    w.config.rms_norm_epsilon = 1e-5F;
    w.config.embedding_type = "F32";
    w.config.tied_embeddings = true;
    w.token_embd = add(Make(kVocab * kHidden));
    w.output_norm = add(MakeNorm(kHidden));
    w.output = w.token_embd;
    w.output_is_tied = true;
    for (std::uint32_t i = 0; i < kLayers; ++i) {
      LlamaLayerWeights l;
      l.attn_norm = add(MakeNorm(kHidden));
      l.ffn_norm = add(MakeNorm(kHidden));
      l.attn_q = add(Make(kHeads * kHeadDim * kHidden));
      l.attn_k = add(Make(kHeads * kHeadDim * kHidden));
      l.attn_v = add(Make(kHeads * kHeadDim * kHidden));
      l.attn_output = add(Make(kHidden * kHeads * kHeadDim));
      l.ffn_gate = add(Make(kInter * kHidden));
      l.ffn_up = add(Make(kInter * kHidden));
      l.ffn_down = add(Make(kHidden * kInter));
      w.layers.push_back(l);
    }
  }
};

double Cosine(std::span<const float> a, std::span<const float> b) {
  double d = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return d / (std::sqrt(na) * std::sqrt(nb));
}
double MaxAbsDiff(std::span<const float> a, std::span<const float> b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]));
  return m;
}
double Norm(std::span<const float> a) {
  double s = 0;
  for (float v : a)
    s += v * v;
  return std::sqrt(s);
}

}  // namespace

int main() {
  Fixture fx;
  const std::vector<std::uint32_t> prompt = {3, 17, 42, 9, 55};
  std::vector<float> logits(Fixture::kVocab);
  std::string err;

  LlamaForward full(fx.w, 64);
  Expect(full.Prefill(prompt, logits, &err), "prefill-all: " + err);
  const std::vector<float> hidden_full(full.LastHidden().begin(),
                                       full.LastHidden().end());
  const std::vector<float> logits_full = logits;
  Expect(Norm(hidden_full) > 0.0, "hidden non-zero (no silent no-op stack)");
  for (float v : logits_full)
    Expect(std::isfinite(v), "logits finite");

  LlamaForward cont(fx.w, 64);
  Expect(cont.Prefill(std::vector<std::uint32_t>{3, 17, 42}, {}, &err),
         "prefill prefix: " + err);
  Expect(cont.DecodeStep(9, {}, &err), "decode step 1: " + err);
  Expect(cont.DecodeStep(55, logits, &err), "decode step 2: " + err);
  const double cos = Cosine(hidden_full, cont.LastHidden());
  const double mad = MaxAbsDiff(hidden_full, cont.LastHidden());
  std::cout << "bisect: prefill-vs-continuation hidden cosine=" << cos
            << " max-abs=" << mad << "\n";
  Expect(cos > 0.999999, "bisect cosine ~1");
  Expect(mad < 1e-5, "bisect max-abs tiny");
  Expect(MaxAbsDiff(logits_full, logits) < 1e-5, "bisect logits agree");

  // No-op audit: position and context must matter at head_dim 64.
  LlamaForward pa(fx.w, 64), pb(fx.w, 64);
  Expect(pa.Prefill(std::vector<std::uint32_t>{7}, {}, &err), "single token");
  Expect(pb.Prefill(std::vector<std::uint32_t>{1, 2, 7}, {}, &err),
         "same token later, other prefix");
  const double ctx_diff = MaxAbsDiff(pa.LastHidden(), pb.LastHidden());
  std::cout << "no-op audit: position/context hidden max-abs diff=" << ctx_diff
            << "\n";
  Expect(ctx_diff > 1e-3,
         "head_dim-64 attention+RoPE respond to position/context");

  // Determinism of greedy argmax.
  auto argmax = [](const std::vector<float>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
  };
  LlamaForward again(fx.w, 64);
  Expect(again.Prefill(prompt, logits, &err), "rerun prefill");
  Expect(argmax(logits) == argmax(logits_full), "greedy argmax deterministic");
  std::cout << "greedy next-token argmax=" << argmax(logits_full)
            << " (deterministic)\n";

  // Overflow refuses by name and appends nothing.
  LlamaForward small(fx.w, 4);
  Expect(small.Prefill(std::vector<std::uint32_t>{1, 2, 3, 4}, {}, &err),
         "fill to context");
  err.clear();
  Expect(!small.DecodeStep(5, logits, &err) && !err.empty(),
         "overflow refused by name: " + err);
  Expect(small.Length() == 4, "overflow appended nothing");

  // M1: YaRN + attention-temperature sensitivity on the synthetic
  // stack (the no-op audit pattern): the scaled paths must be
  // EXACTLY plain at the positions where the reference math says
  // they reduce to plain, and measurably different where they act.
  {
    Fixture fx;
    const std::vector<std::uint32_t> toks = {3, 5, 7, 11, 13, 17, 19, 23,
                                             29, 31, 37, 39, 41, 43, 47, 53,
                                             3, 5, 7, 11, 13, 17, 19, 23,
                                             29, 31, 37, 39, 41, 43, 47, 53,
                                             3, 5, 7, 11, 13, 17, 19, 23};
    std::vector<float> hidden_plain;
    {
      LlamaForward f(fx.w, 64);
      Expect(f.Prefill(toks, {}, &err), "plain prefill 40: " + err);
      hidden_plain.assign(f.LastHidden().begin(), f.LastHidden().end());
    }
    // YaRN on (factor 16, orig 32 < 40 positions): final hidden MUST
    // move (the scaled regime is not a no-op past the orig context).
    fx.w.config.rope_scaling_type = "yarn";
    fx.w.config.rope_scaling_factor = 16.0F;
    fx.w.config.rope_original_context = 32;
    fx.w.config.yarn_beta_fast = 32.0F;
    fx.w.config.yarn_beta_slow = 1.0F;
    fx.w.config.yarn_log_multiplier = 1.0F;
    std::vector<float> hidden_yarn;
    {
      LlamaForward f(fx.w, 64);
      Expect(f.Prefill(toks, {}, &err), "yarn prefill 40: " + err);
      hidden_yarn.assign(f.LastHidden().begin(), f.LastHidden().end());
    }
    const double cy = Cosine(hidden_plain, hidden_yarn);
    std::cout << "yarn sensitivity: cos(plain, yarn@40) = " << cy << "\n";
    Expect(cy < 0.999999, "yarn changes the hidden state at length");
    // Position 0 reduces to plain exactly (angle 0; mscale cancels
    // to 1 by the reference's construction): 1-token hidden equal.
    {
      LlamaForward fy(fx.w, 64);
      Expect(fy.Prefill(std::vector<std::uint32_t>{3}, {}, &err),
             "yarn prefill 1: " + err);
      fx.w.config.rope_scaling_type = "";
      LlamaForward fp(fx.w, 64);
      Expect(fp.Prefill(std::vector<std::uint32_t>{3}, {}, &err),
             "plain prefill 1: " + err);
      Expect(Cosine(fy.LastHidden(), fp.LastHidden()) > 0.9999999,
             "yarn == plain at position 0");
    }
    // Attention temperature alone (scale 0.1, floor 8): identical
    // below the floor, different once positions cross it.
    fx.w.config.attn_temperature_scale = 0.1F;
    fx.w.config.rope_original_context = 8;
    {
      LlamaForward ft(fx.w, 64);
      Expect(ft.Prefill(std::vector<std::uint32_t>(toks.begin(), toks.begin() + 4), {}, &err),
             "temp prefill 4: " + err);
      fx.w.config.attn_temperature_scale = 0.0F;
      LlamaForward fp(fx.w, 64);
      Expect(fp.Prefill(std::vector<std::uint32_t>(toks.begin(), toks.begin() + 4), {}, &err),
             "plain prefill 4: " + err);
      Expect(Cosine(ft.LastHidden(), fp.LastHidden()) > 0.9999999,
             "attn-temp == plain below the floor");
      fx.w.config.attn_temperature_scale = 0.1F;
      LlamaForward ft2(fx.w, 64);
      Expect(ft2.Prefill(std::vector<std::uint32_t>(toks.begin(), toks.begin() + 12), {}, &err),
             "temp prefill 12: " + err);
      fx.w.config.attn_temperature_scale = 0.0F;
      LlamaForward fp2(fx.w, 64);
      Expect(fp2.Prefill(std::vector<std::uint32_t>(toks.begin(), toks.begin() + 12), {}, &err),
             "plain prefill 12: " + err);
      const double ct = Cosine(ft2.LastHidden(), fp2.LastHidden());
      std::cout << "attn-temp sensitivity: cos = " << ct << "\n";
      Expect(ct < 0.999999, "attn-temp changes the hidden state past the floor");
    }
  }

  // Real-artifact smoke (env-gated).
  for (const char* env : {"GUFO_LLAMA_IQ2M_GGUF", "GUFO_LLAMA_IQ1S_GGUF"}) {
    const char* path = std::getenv(env);
    if (!path) {
      std::cout << env << " unset; real forward smoke skipped\n";
      continue;
    }
    auto reader = gufo::core::GgufReader::OpenFile(path, &err);
    Expect(reader != nullptr, std::string("reader: ") + err);
    auto w = LlamaModelWeights::LoadFromGguf(*reader, &err);
    Expect(w.has_value(), "bind: " + err);
    LlamaForward fwd(*w, 64);
    std::vector<float> lg(w->config.vocab_size);
    Expect(fwd.Prefill(std::vector<std::uint32_t>{1, 9707, 25, 2746, 310, 279,
                                                  12108, 13},
                       {}, &err),
           std::string(env) + " prefill: " + err);
    for (int i = 0; i < 4; ++i) {
      Expect(fwd.DecodeStep(9707, lg, &err),
             std::string(env) + " decode: " + err);
    }
    bool finite = true;
    for (float v : lg)
      finite = finite && std::isfinite(v);
    Expect(finite, std::string(env) + " real logits finite");
    Expect(Norm(fwd.LastHidden()) > 0.0,
           std::string(env) + " real hidden non-zero");
    std::cout << env << ": real forward smoke green (argmax=" << argmax(lg)
              << ")\n";
  }
  std::cout << "llama_forward_test: all green\n";
  return 0;
}
