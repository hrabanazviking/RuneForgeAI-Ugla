#include "src/models/llama/forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "src/families/llama/llama_config/rope_math.hpp"
#include "src/models/llama/routes.hpp"

namespace gufo::models::llama {
namespace {

void RmsNorm(std::span<const float> x, const LlamaTensorRef& w, float eps,
             std::span<float> out) {
  const std::size_t n = x.size();
  double ss = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    ss += static_cast<double>(x[i]) * x[i];
  const float scale =
      static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
  const auto* wp =
      static_cast<const float*>(w.data);  // norms are F32 (binder-enforced)
  for (std::size_t i = 0; i < n; ++i)
    out[i] = x[i] * scale * wp[i];
}

// RoPE over interleaved pairs (adjacent (2i, 2i+1)), frequencies from
// the file's theta -- proven against the llama.cpp CPU oracle on the
// pinned SmolLM2 file in the F3 gate bisect: with split-half (NeoX)
// pairing the step-0 top-5 runner-ups were entirely different
// tokens; with interleaved pairing they match the oracle to ~0.01
// nats (933 at -2.438 vs oracle -2.449, 637 and 24770 in place). The
// GGUF Q/K layout for this family is the classic interleaved form;
// the dossier's NeoX note described Aesir's engine-side convention,
// not this file's tensor layout. The gate record (F3_RECORD.md)
// carries the full bisect table.
//
// M1: the per-pair angle/scale now comes from LlamaRopeMath, which
// is plain RoPE for unscaled files (the F3 form above, unchanged)
// and ggml's YaRN curve for files whose metadata carries it
// (rule M-1: parameters from the file, curve as the reference
// implements it).
void ApplyRope(std::span<float> vec, std::uint32_t rotary_dim, std::uint32_t pos,
               float theta, const LlamaRopeMath& math) {
  const std::uint32_t half = rotary_dim / 2;
  for (std::uint32_t i = 0; i < half; ++i) {
    float c = 0.0F, sn = 0.0F;
    math.PairCosSin(i, rotary_dim, static_cast<double>(theta), pos, &c, &sn);
    const float x0 = vec[2 * i];
    const float x1 = vec[2 * i + 1];
    vec[2 * i] = x0 * c - x1 * sn;
    vec[2 * i + 1] = x1 * c + x0 * sn;
  }
}

float Silu(float v) {
  return v / (1.0F + std::exp(-v));
}

}  // namespace

LlamaForward::LlamaForward(const LlamaModelWeights& weights,
                           std::uint32_t max_context)
    : weights_(weights),
      rope_math_(LlamaRopeMath::FromConfig(weights.config)),
      max_context_(max_context == 0 ? weights.config.context_length
                                    : max_context) {
  const auto& cfg = weights_.config;
  const std::size_t cache_elems = static_cast<std::size_t>(cfg.num_layers) *
                                  cfg.num_key_value_heads * max_context_ *
                                  cfg.head_dim;
  k_cache_.assign(cache_elems, 0.0F);
  v_cache_.assign(cache_elems, 0.0F);
  last_hidden_.assign(cfg.hidden_size, 0.0F);
  x_.assign(cfg.hidden_size, 0.0F);
  residual_.assign(cfg.hidden_size, 0.0F);
  q_.assign(static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim,
            0.0F);
  k_.assign(static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim,
            0.0F);
  v_.assign(static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim,
            0.0F);
  attn_out_.assign(
      static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim, 0.0F);
  gate_.assign(cfg.intermediate_size, 0.0F);
  up_.assign(cfg.intermediate_size, 0.0F);
  mid_.assign(cfg.intermediate_size, 0.0F);
  scores_.assign(max_context_, 0.0F);
}

bool LlamaForward::Prefill(std::span<const std::uint32_t> tokens,
                           std::span<float> logits_out,
                           std::string* error_msg) {
  if (tokens.empty()) {
    if (error_msg)
      *error_msg = "llama forward: empty prefill";
    return false;
  }
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const bool last = (i + 1 == tokens.size());
    if (!RunToken(tokens[i], length_, last && !logits_out.empty(), logits_out,
                  error_msg)) {
      return false;
    }
    ++length_;
  }
  return true;
}

bool LlamaForward::DecodeStep(std::uint32_t token, std::span<float> logits_out,
                              std::string* error_msg) {
  if (!RunToken(token, length_, !logits_out.empty(), logits_out, error_msg)) {
    return false;
  }
  ++length_;
  return true;
}

bool LlamaForward::RunToken(std::uint32_t token, std::uint32_t pos,
                            bool want_logits, std::span<float> logits_out,
                            std::string* error_msg) {
  const auto& cfg = weights_.config;
  const std::size_t hidden = cfg.hidden_size;
  const std::size_t q_width =
      static_cast<std::size_t>(cfg.num_attention_heads) * cfg.head_dim;
  const std::size_t kv_width =
      static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;
  if (pos >= max_context_) {
    if (error_msg)
      *error_msg = "llama forward: position beyond context (cache full)";
    return false;
  }
  if (!LlamaEmbedToken(weights_, token, x_)) {
    if (error_msg) {
      *error_msg =
          "llama forward: embedding lookup failed (token out of range or "
          "embedding type has no admitted route: " +
          cfg.embedding_type + ")";
    }
    return false;
  }
  const std::uint32_t group = cfg.num_attention_heads / cfg.num_key_value_heads;
  const float attn_scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim));

  for (std::uint32_t li = 0; li < cfg.num_layers; ++li) {
    const auto& layer = weights_.layers[li];
    residual_ = x_;
    RmsNorm(x_, layer.attn_norm, cfg.rms_norm_epsilon, x_);
    if (!LlamaMatVec(layer.attn_q, x_, q_width, hidden, q_) ||
        !LlamaMatVec(layer.attn_k, x_, kv_width, hidden, k_) ||
        !LlamaMatVec(layer.attn_v, x_, kv_width, hidden, v_)) {
      if (error_msg)
        *error_msg =
            "llama forward: attention projection has no admitted route "
            "(layer " +
            std::to_string(li) + ")";
      return false;
    }
    for (std::uint32_t h = 0; h < cfg.num_attention_heads; ++h) {
      ApplyRope(std::span<float>(q_).subspan(
                    static_cast<std::size_t>(h) * cfg.head_dim, cfg.head_dim),
                cfg.rotary_dim, pos, cfg.rope_theta, rope_math_);
    }
    for (std::uint32_t h = 0; h < cfg.num_key_value_heads; ++h) {
      ApplyRope(std::span<float>(k_).subspan(
                    static_cast<std::size_t>(h) * cfg.head_dim, cfg.head_dim),
                cfg.rotary_dim, pos, cfg.rope_theta, rope_math_);
    }
    // Attention temperature tuning (mistral3 fact; 1.0 = no-op for
    // every other file): Q scaled per query position AFTER RoPE,
    // exactly where llama.cpp applies it.
    if (const float ts = rope_math_.AttnTempScale(pos); ts != 1.0F) {
      for (float& v : q_) v *= ts;
    }
    // Store K (post-RoPE) / V at [layer][kv_head][pos].
    for (std::uint32_t h = 0; h < cfg.num_key_value_heads; ++h) {
      const std::size_t base =
          ((static_cast<std::size_t>(li) * cfg.num_key_value_heads + h) *
               max_context_ +
           pos) *
          cfg.head_dim;
      std::memcpy(&k_cache_[base],
                  &k_[static_cast<std::size_t>(h) * cfg.head_dim],
                  cfg.head_dim * sizeof(float));
      std::memcpy(&v_cache_[base],
                  &v_[static_cast<std::size_t>(h) * cfg.head_dim],
                  cfg.head_dim * sizeof(float));
    }
    // Causal attention over t = 0..pos for every query head.
    for (std::uint32_t h = 0; h < cfg.num_attention_heads; ++h) {
      const std::uint32_t kvh = h / group;
      const float* qh = &q_[static_cast<std::size_t>(h) * cfg.head_dim];
      float max_score = -std::numeric_limits<float>::infinity();
      for (std::uint32_t t = 0; t <= pos; ++t) {
        const std::size_t base =
            ((static_cast<std::size_t>(li) * cfg.num_key_value_heads + kvh) *
                 max_context_ +
             t) *
            cfg.head_dim;
        double dot = 0.0;
        for (std::uint32_t d = 0; d < cfg.head_dim; ++d) {
          dot += static_cast<double>(qh[d]) *
                 static_cast<double>(k_cache_[base + d]);
        }
        scores_[t] = static_cast<float>(dot) * attn_scale;
        max_score = std::max(max_score, scores_[t]);
      }
      double denom = 0.0;
      for (std::uint32_t t = 0; t <= pos; ++t) {
        scores_[t] = std::exp(scores_[t] - max_score);
        denom += scores_[t];
      }
      float* oh = &attn_out_[static_cast<std::size_t>(h) * cfg.head_dim];
      std::fill(oh, oh + cfg.head_dim, 0.0F);
      for (std::uint32_t t = 0; t <= pos; ++t) {
        const float p = static_cast<float>(scores_[t] / denom);
        const std::size_t base =
            ((static_cast<std::size_t>(li) * cfg.num_key_value_heads + kvh) *
                 max_context_ +
             t) *
            cfg.head_dim;
        for (std::uint32_t d = 0; d < cfg.head_dim; ++d)
          oh[d] += p * v_cache_[base + d];
      }
    }
    if (!LlamaMatVec(layer.attn_output, attn_out_, hidden, q_width, x_)) {
      if (error_msg)
        *error_msg =
            "llama forward: attn_output has no admitted route (layer " +
            std::to_string(li) + ")";
      return false;
    }
    for (std::size_t i = 0; i < hidden; ++i)
      x_[i] += residual_[i];
    residual_ = x_;
    RmsNorm(x_, layer.ffn_norm, cfg.rms_norm_epsilon, x_);
    if (!LlamaMatVec(layer.ffn_gate, x_, cfg.intermediate_size, hidden,
                     gate_) ||
        !LlamaMatVec(layer.ffn_up, x_, cfg.intermediate_size, hidden, up_)) {
      if (error_msg)
        *error_msg =
            "llama forward: ffn gate/up has no admitted route (layer " +
            std::to_string(li) + ")";
      return false;
    }
    for (std::size_t i = 0; i < cfg.intermediate_size; ++i)
      mid_[i] = Silu(gate_[i]) * up_[i];
    if (!LlamaMatVec(layer.ffn_down, mid_, hidden, cfg.intermediate_size, x_)) {
      if (error_msg)
        *error_msg = "llama forward: ffn down has no admitted route (layer " +
                     std::to_string(li) + ")";
      return false;
    }
    for (std::size_t i = 0; i < hidden; ++i)
      x_[i] += residual_[i];
  }
  RmsNorm(x_, weights_.output_norm, cfg.rms_norm_epsilon, last_hidden_);
  if (want_logits) {
    if (!LlamaMatVec(weights_.output, last_hidden_, cfg.vocab_size, hidden,
                     logits_out)) {
      if (error_msg)
        *error_msg = "llama forward: output head has no admitted route";
      return false;
    }
  }
  return true;
}

// --- Serve-runner KV transfer surface (slice F5) ---
// Transfer layout per token row: for each layer, the K block
// (kv_heads*head_dim fp32, head-major over [kv_head][head_dim] at
// this position) followed by the V block. The cache itself is
// [layer][kv_head][pos][head_dim], so one (layer, kv_head) segment
// of a row range is one contiguous span per position -- the copies
// below walk position by position within a segment.

std::size_t LlamaForward::KvRowBytes() const noexcept {
  const auto& cfg = weights_.config;
  return static_cast<std::size_t>(cfg.num_layers) *
         cfg.num_key_value_heads * cfg.head_dim * 2 * sizeof(float);
}

bool LlamaForward::CopyKvRowsOut(std::uint32_t first, std::uint32_t end,
                                 std::byte* dst) const {
  if (dst == nullptr || first > end || end > length_) return false;
  const auto& cfg = weights_.config;
  const std::size_t seg = static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
  std::byte* out = dst;
  for (std::uint32_t pos = first; pos < end; ++pos) {
    for (std::uint32_t li = 0; li < cfg.num_layers; ++li) {
      for (int kv = 0; kv < 2; ++kv) {
        const std::vector<float>& cache = kv == 0 ? k_cache_ : v_cache_;
        for (std::uint32_t h = 0; h < cfg.num_key_value_heads; ++h) {
          const std::size_t base =
              ((static_cast<std::size_t>(li) * cfg.num_key_value_heads + h) *
                   max_context_ +
               pos) *
              cfg.head_dim;
          std::memcpy(out, &cache[base], seg);
          out += seg;
        }
      }
    }
  }
  return true;
}

bool LlamaForward::CopyKvRowsIn(std::uint32_t first, std::uint32_t end,
                                const std::byte* src) {
  if (src == nullptr || first > end || end > max_context_) return false;
  const auto& cfg = weights_.config;
  const std::size_t seg = static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
  const std::byte* in = src;
  for (std::uint32_t pos = first; pos < end; ++pos) {
    for (std::uint32_t li = 0; li < cfg.num_layers; ++li) {
      for (int kv = 0; kv < 2; ++kv) {
        std::vector<float>& cache = kv == 0 ? k_cache_ : v_cache_;
        for (std::uint32_t h = 0; h < cfg.num_key_value_heads; ++h) {
          const std::size_t base =
              ((static_cast<std::size_t>(li) * cfg.num_key_value_heads + h) *
                   max_context_ +
               pos) *
              cfg.head_dim;
          std::memcpy(&cache[base], in, seg);
          in += seg;
        }
      }
    }
  }
  return true;
}

}  // namespace gufo::models::llama
