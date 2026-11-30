#ifndef GUFO_MODELS_LLAMA_FORWARD_HPP_
#define GUFO_MODELS_LLAMA_FORWARD_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/families/llama/llama_config/rope_math.hpp"
#include "src/models/llama/weights.hpp"

namespace gufo::models::llama {

/// CPU forward for the dense llama stack (slice F3, stage 2).
///
/// Prefill, single-token decode, and continuation share ONE per-token
/// path (RunToken): prefill is that path applied left-to-right over
/// the prompt with the KV cache growing causally, decode is the same
/// path for one new token at the cache frontier. Continuation is
/// therefore exact by construction, and the forward test proves it
/// (prefill-all vs prefill-prefix + decode-rest hidden states agree
/// to cosine 1.0 / max-abs 0 on a synthetic stack).
///
/// Stack facts (all from LlamaConfig, i.e. from the file -- rule L-4):
/// RMS norms (file epsilon), plain-width non-gated attention with GQA
/// head mapping, interleaved-pairing RoPE with the file's theta and
/// rotary_dim (pairing proven against the CPU oracle in the F3 gate
/// bisect -- see forward.cpp; the split-half form mismatches this
/// family's GGUF Q/K layout), SwiGLU FFN, tied-or-own output head through the same
/// route table as every projection (the Q5_K embedding path for both
/// pinned SmolLM2 files -- rule L-5 end-to-end).
///
/// head_dim 64 RUNS here: the attention below is shape-generic host
/// code with no dispatch table, so there is no {128,256}-only silent
/// no-op of the kind the qwen graph-decode kernel carries. The
/// no-op audit in llama_forward_test proves position- and context-
/// sensitivity of the head_dim-64 output explicitly.
class LlamaForward {
public:
  /// `weights` must outlive the forward. max_context 0 = the file's
  /// context_length. The cache is plain attention KV (interval-free
  /// stack: no recurrent state to checkpoint).
  LlamaForward(const LlamaModelWeights& weights, std::uint32_t max_context = 0);

  [[nodiscard]] std::uint32_t Length() const noexcept { return length_; }
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return max_context_;
  }
  void Reset() noexcept { length_ = 0; }

  /// Processes `tokens` at the current cache frontier (position =
  /// Length() at entry). On success Length() grows by tokens.size()
  /// and, when `logits_out` is non-empty (vocab_size floats), it
  /// receives the next-token logits after the final token. Returns
  /// false with a named cause in *error_msg on any failure (context
  /// overflow, unrouted tensor type) -- never a partial silent run.
  bool Prefill(std::span<const std::uint32_t> tokens,
               std::span<float> logits_out, std::string* error_msg = nullptr);

  /// One decode step: appends `token` at the frontier and writes the
  /// next-token logits. Same contract as Prefill.
  bool DecodeStep(std::uint32_t token, std::span<float> logits_out,
                  std::string* error_msg = nullptr);

  /// Post-output-norm hidden state of the most recently processed
  /// token (hidden_size floats). Empty before the first token. This is
  /// the bisect surface: prefill vs decode+continuation runs are
  /// compared on it layer-output-exactly (the dense slice's method,
  /// applied at the stack output).
  [[nodiscard]] std::span<const float> LastHidden() const noexcept {
    return last_hidden_;
  }

  // --- Serve-runner KV transfer surface (slice F5) ---
  /// Bytes of one token position's KV across all layers, in the
  /// family's transfer layout: per layer, the K block
  /// (kv_heads*head_dim fp32, head-major) then the V block.
  [[nodiscard]] std::size_t KvRowBytes() const noexcept;
  /// Copies rows [first, end) of the cache into `dst` (KvRowBytes()
  /// per row, in the layout above). False when the range leaves the
  /// cache or exceeds Length().
  bool CopyKvRowsOut(std::uint32_t first, std::uint32_t end,
                     std::byte* dst) const;
  /// Loads rows [first, end) from `src` (same layout). Does not move
  /// Length(); the runner reconciles the frontier explicitly.
  bool CopyKvRowsIn(std::uint32_t first, std::uint32_t end,
                    const std::byte* src);
  /// Sets the frontier without touching cache bytes: after a restore
  /// the rows below it are the restored ones; rows at or above it are
  /// dead and will be overwritten before they are read.
  void SetLength(std::uint32_t length) noexcept { length_ = length; }

private:
  bool RunToken(std::uint32_t token, std::uint32_t pos, bool want_logits,
                std::span<float> logits_out, std::string* error_msg);

  const LlamaModelWeights& weights_;
  LlamaRopeMath rope_math_;
  std::uint32_t max_context_;
  std::uint32_t length_ = 0;
  // KV cache: [layer][kv_head][pos][head_dim], K post-RoPE.
  std::vector<float> k_cache_;
  std::vector<float> v_cache_;
  std::vector<float> last_hidden_;
  // Scratch (sized once).
  std::vector<float> x_, residual_, q_, k_, v_, attn_out_, gate_, up_, mid_;
  std::vector<float> scores_;
};

}  // namespace gufo::models::llama

#endif  // GUFO_MODELS_LLAMA_FORWARD_HPP_
