#ifndef GUFO_MODELS_LLAMA_GPU_FORWARD_HPP_
#define GUFO_MODELS_LLAMA_GPU_FORWARD_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/llama/weights.hpp"

namespace gufo::models::llama {

/// GPU (HIP) forward for the dense llama stack (slice F4, stage 2).
/// Same math as the proven CPU LlamaForward, two distinct execution
/// paths whose agreement is the stage's bisect proof:
///  - DECODE: packed-quant GEMV direct (the family's own Sub16 HIP
///    decoders) + head_dim-64 graph-style attention kernel.
///  - PREFILL: dequant-fallback -- weights dequantized once to fp32
///    device buffers, dense GEMM over the whole prompt, same
///    attention kernel per position.
/// RoPE pairing is INTERLEAVED (F3's proven file layout). When HIP is
/// not compiled in, construction fails with a named error -- never a
/// silent CPU fallback.
class LlamaGpuForward {
public:
  LlamaGpuForward(const LlamaModelWeights& weights,
                  std::uint32_t max_context, std::string* error_msg);
  ~LlamaGpuForward();
  LlamaGpuForward(const LlamaGpuForward&) = delete;
  LlamaGpuForward& operator=(const LlamaGpuForward&) = delete;

  [[nodiscard]] bool Valid() const noexcept { return impl_ != nullptr; }
  [[nodiscard]] std::uint32_t Length() const noexcept;
  void Reset() noexcept;
  void SetCaptureLayers(bool on) noexcept;

  bool Prefill(std::span<const std::uint32_t> tokens,
               std::span<float> logits_out, std::string* error_msg = nullptr);
  bool DecodeStep(std::uint32_t token, std::span<float> logits_out,
                  std::string* error_msg = nullptr);

  // --- Serve-runner KV transfer surface (slice F5) ---
  /// Same transfer layout as LlamaForward::KvRowBytes: per token,
  /// per layer, the K block (kv_heads*head_dim fp32) then the V
  /// block. The copies are synchronous device<->host transfers.
  [[nodiscard]] std::size_t KvRowBytes() const noexcept;
  bool CopyKvRowsOut(std::uint32_t first, std::uint32_t end,
                     std::byte* dst) const;
  bool CopyKvRowsIn(std::uint32_t first, std::uint32_t end,
                    const std::byte* src);
  /// Sets the frontier without touching cache bytes (restore
  /// reconcile; see LlamaForward::SetLength).
  void SetLength(std::uint32_t length) noexcept;

  /// F16-094: session dequant-expansion cache counters (see
  /// gpu_forward.cpp GemmDeq). hits = GemmDeq calls served by a
  /// cached fp32 expansion (one dequant launch removed each);
  /// misses = expansions computed once and admitted; fallbacks =
  /// calls that kept the shared scratch path (disabled, over
  /// budget, shape-mismatched key, or allocation failure).
  struct DequantCacheStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t fallbacks = 0;
    std::size_t entries = 0;
    std::size_t bytes = 0;
  };
  [[nodiscard]] DequantCacheStats GetDequantCacheStats() const noexcept;

  /// Post-norm hidden of the last processed token (host copy).
  [[nodiscard]] std::span<const float> LastHidden() const noexcept;
  /// Per-layer post-residual hidden states of the last processed
  /// token, captured when SetCaptureLayers(true). [layer][hidden].
  [[nodiscard]] const std::vector<std::vector<float>>& LayerHiddens()
      const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::llama

#endif  // GUFO_MODELS_LLAMA_GPU_FORWARD_HPP_
