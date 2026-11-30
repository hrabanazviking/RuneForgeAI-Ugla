#include "src/models/llama/weights.hpp"

#include "src/models/llama/routes.hpp"

#include <set>

namespace gufo::models::llama {
namespace {

LlamaTensorRef ExtractTensorRef(const core::GgufReader& reader,
                                std::string_view name) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr || tensor->data == nullptr) return {};
  const auto addr = reinterpret_cast<std::uintptr_t>(tensor->data);
  std::size_t available = 0;
  for (const auto& region : reader.GetMappedRegions()) {
    const auto raddr = reinterpret_cast<std::uintptr_t>(region.data);
    if (addr >= raddr) {
      const auto off = addr - raddr;
      if (off < region.size) { available = region.size - off; break; }
    }
  }
  return {.data = tensor->data,
          .type = tensor->type,
          .num_elements = static_cast<std::size_t>(tensor->ElementCount()),
          .available_bytes = available};
}

enum class TensorRole : std::uint8_t { kEmbedding, kNorm, kProjection };

[[nodiscard]] constexpr std::string_view RoleName(TensorRole r) noexcept {
  switch (r) {
    case TensorRole::kEmbedding: return "embedding";
    case TensorRole::kNorm: return "normalization";
    case TensorRole::kProjection: return "projection";
  }
  return "unknown";
}

[[nodiscard]] bool SupportsProjectionType(core::GgmlType t) noexcept {
  // Every type here has a core CPU dequant path (ggml_dequant) proven
  // against the CPU oracle in the qwen tranches. Binding validates and
  // holds the tensor; the llama GPU decode route is F3 (see report).
  switch (t) {
    case core::GgmlType::kF32: case core::GgmlType::kF16:
    case core::GgmlType::kBF16: case core::GgmlType::kQ8_0:
    case core::GgmlType::kQ8_K: case core::GgmlType::kQ2_K:
    case core::GgmlType::kQ3_K: case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K: case core::GgmlType::kQ6_K:
    case core::GgmlType::kIQ1_S: case core::GgmlType::kIQ1_M:
    case core::GgmlType::kIQ2_XXS: case core::GgmlType::kIQ2_XS:
    case core::GgmlType::kIQ2_S: case core::GgmlType::kIQ3_XXS:
    case core::GgmlType::kIQ3_S: case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
      return true;
    default:
      return false;
  }
}

bool ValidateTensor(const LlamaTensorRef& tensor,
                    std::size_t expected_elements, TensorRole role,
                    std::string_view name, std::string* error_msg,
                    std::size_t row_elements = 0) {
  if (tensor.empty()) {
    if (error_msg) *error_msg = "Missing required llama tensor: " + std::string(name);
    return false;
  }
  bool supported = false;
  if (role == TensorRole::kEmbedding) {
    supported = !LlamaEmbeddingBindingPath(tensor.type).empty();
  } else if (role == TensorRole::kNorm) {
    supported = tensor.type == core::GgmlType::kF32;
  } else {
    supported = SupportsProjectionType(tensor.type);
  }
  if (!supported) {
    if (error_msg) {
      *error_msg = "Unsupported " + std::string(RoleName(role)) +
                   " tensor type for " + std::string(name) + ": " +
                   std::string(core::ToString(tensor.type)) +
                   " (no binding path; load refused, rule L-5 fail-closed)";
    }
    return false;
  }
  if (tensor.num_elements != expected_elements) {
    if (error_msg) {
      *error_msg = "Tensor shape mismatch for " + std::string(name) +
                   ": expected " + std::to_string(expected_elements) +
                   " elements, found " + std::to_string(tensor.num_elements);
    }
    return false;
  }
  if (!tensor.FitsAvailableStorage()) {
    if (error_msg) *error_msg = "Tensor payload is truncated or has invalid encoded size: " + std::string(name);
    return false;
  }
  const bool quantized = tensor.type != core::GgmlType::kF32 &&
                         tensor.type != core::GgmlType::kF16 &&
                         tensor.type != core::GgmlType::kBF16;
  if (quantized && row_elements != 0 &&
      gufo::quant::QuantizedRowBytes(tensor.type, row_elements) == 0) {
    if (error_msg) *error_msg = "Quantized tensor row is not block aligned: " + std::string(name);
    return false;
  }
  return true;
}

}  // namespace

std::string_view LlamaEmbeddingBindingPath(core::GgmlType type) noexcept {
  // RULE L-5 (binding law): dispatch on token_embd.weight's OWN type.
  // Each admitted type names its own path; anything else returns empty
  // and the load FAILS CLOSED naming the type. There is deliberately
  // no default/fallback branch: an unhandled embedding type must never
  // be decoded as another type (Aesir's phase-4 <unk> collapse).
  switch (type) {
    case core::GgmlType::kF32: return "embedding/f32-direct";
    case core::GgmlType::kF16: return "embedding/f16-dequant";
    case core::GgmlType::kBF16: return "embedding/bf16-dequant";
    case core::GgmlType::kQ8_0: return "embedding/q8_0-dequant";
    case core::GgmlType::kQ2_K: return "embedding/q2_k-dequant";
    case core::GgmlType::kQ3_K: return "embedding/q3_k-dequant";
    case core::GgmlType::kQ4_K: return "embedding/q4_k-dequant";
    case core::GgmlType::kQ5_K: return "embedding/q5_k-dequant";  // both pinned SmolLM2 files
    case core::GgmlType::kQ6_K: return "embedding/q6_k-dequant";
    case core::GgmlType::kQ8_K: return "embedding/q8_k-dequant";
    case core::GgmlType::kIQ1_S: return "embedding/iq1_s-dequant";
    case core::GgmlType::kIQ1_M: return "embedding/iq1_m-dequant";
    case core::GgmlType::kIQ2_XXS: return "embedding/iq2_xxs-dequant";
    case core::GgmlType::kIQ2_XS: return "embedding/iq2_xs-dequant";
    case core::GgmlType::kIQ2_S: return "embedding/iq2_s-dequant";
    case core::GgmlType::kIQ3_XXS: return "embedding/iq3_xxs-dequant";
    case core::GgmlType::kIQ3_S: return "embedding/iq3_s-dequant";
    case core::GgmlType::kIQ4_NL: return "embedding/iq4_nl-dequant";
    case core::GgmlType::kIQ4_XS: return "embedding/iq4_xs-dequant";
    default: return {};
  }
}

bool LlamaHasDecodeRoute(core::GgmlType type) noexcept {
  // F3: the llama family now owns a CPU decode route table
  // (routes.cpp) over core's public dequant surface. Admission is
  // exactly LlamaHasCpuDecodeRoute's proven set.
  return LlamaHasCpuDecodeRoute(type);
}

bool LlamaHasGpuDecodeRoute(core::GgmlType type) noexcept {
  // F4: the llama family owns its HIP route table now
  // (src/families/llama/hip_common + kernels). Admission is exactly
  // the pinned-file set proven bit-exact against the CPU oracle in
  // llama_hip_quant_ops_test (real pinned blocks + PRNG blocks):
  // F32 (dense) + the six Sub16 quant types the two pinned files use.
  // Every other type stays unadmitted and refuses by name.
  switch (type) {
    case core::GgmlType::kF32:
    case core::GgmlType::kQ4_K:  // M1: parity-proven in llama_hip_quant_ops_test (Ministral rows)
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:  // M1: same proof (incl. the Q6_K embedding rows)
    case core::GgmlType::kQ2_K:
    case core::GgmlType::kIQ1_S:
    case core::GgmlType::kIQ2_XXS:
    case core::GgmlType::kIQ2_S:
    case core::GgmlType::kIQ3_S:
      return true;
    default:
      return false;
  }
}

std::optional<LlamaModelWeights> LlamaModelWeights::LoadFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  const auto config_opt = ExtractLlamaConfig(reader, error_msg);
  if (!config_opt.has_value()) return std::nullopt;
  LlamaModelWeights w;
  w.config = *config_opt;

  // QK-norm surprise: these files carry none and F2 has no binding for
  // them. Refuse by name; never silently misbind as plain llama.
  if (w.config.has_qk_norm) {
    if (error_msg) *error_msg = "llama file carries attn_q_norm/attn_k_norm tensors (QK-norm); the llama binding has no QK-norm path in F2 -- load refused, not silently misbound";
    return std::nullopt;
  }

  const std::size_t hidden = w.config.hidden_size;
  const std::size_t vocab = w.config.vocab_size;
  const std::size_t inter = w.config.intermediate_size;
  const std::size_t attn = static_cast<std::size_t>(w.config.num_attention_heads) * w.config.head_dim;
  const std::size_t kv = static_cast<std::size_t>(w.config.num_key_value_heads) * w.config.head_dim;

  std::set<std::string> accounted;
  const auto account = [&](std::string_view n) { accounted.insert(std::string(n)); };

  // --- Embedding (rule L-5): consume the per-file embedding_type the
  // config recorded from THIS file; cross-check it against the tensor.
  w.token_embd = ExtractTensorRef(reader, "token_embd.weight");
  if (!w.token_embd.empty() &&
      std::string(core::ToString(w.token_embd.type)) != w.config.embedding_type) {
    if (error_msg) *error_msg = "token_embd.weight type disagrees with config embedding_type (rule L-5 per-file record)";
    return std::nullopt;
  }
  if (!ValidateTensor(w.token_embd, vocab * hidden, TensorRole::kEmbedding,
                      "token_embd.weight", error_msg, hidden)) return std::nullopt;
  account("token_embd.weight");

  w.output_norm = ExtractTensorRef(reader, "output_norm.weight");
  if (!ValidateTensor(w.output_norm, hidden, TensorRole::kNorm,
                      "output_norm.weight", error_msg)) return std::nullopt;
  account("output_norm.weight");

  // --- Tied / untied head, per the file's own facts.
  if (reader.HasTensor("output.weight")) {
    w.output = ExtractTensorRef(reader, "output.weight");
    w.output_is_tied = false;
    if (!ValidateTensor(w.output, vocab * hidden, TensorRole::kProjection,
                        "output.weight", error_msg, hidden)) return std::nullopt;
    account("output.weight");
  } else {
    // TIED: the LM head is the embedding matrix itself.
    w.output = w.token_embd;
    w.output_is_tied = true;
  }
  if (w.output_is_tied != w.config.tied_embeddings) {
    if (error_msg) *error_msg = "tied-embedding fact disagrees between config and binding";
    return std::nullopt;
  }

  w.layers.resize(w.config.num_layers);
  for (std::uint32_t i = 0; i < w.config.num_layers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    auto& l = w.layers[i];
    l.attn_norm = ExtractTensorRef(reader, p + "attn_norm.weight");
    l.ffn_norm = ExtractTensorRef(reader, p + "ffn_norm.weight");
    l.attn_q = ExtractTensorRef(reader, p + "attn_q.weight");
    l.attn_k = ExtractTensorRef(reader, p + "attn_k.weight");
    l.attn_v = ExtractTensorRef(reader, p + "attn_v.weight");
    l.attn_output = ExtractTensorRef(reader, p + "attn_output.weight");
    l.ffn_gate = ExtractTensorRef(reader, p + "ffn_gate.weight");
    l.ffn_up = ExtractTensorRef(reader, p + "ffn_up.weight");
    l.ffn_down = ExtractTensorRef(reader, p + "ffn_down.weight");
    // Plain (non-gated) widths for head_dim from the file: attn_q is
    // exactly attn x hidden -- a gated 2*attn width fails the shape
    // check by name, as in the dense qwen weights pattern.
    if (!ValidateTensor(l.attn_norm, hidden, TensorRole::kNorm, p + "attn_norm.weight", error_msg) ||
        !ValidateTensor(l.ffn_norm, hidden, TensorRole::kNorm, p + "ffn_norm.weight", error_msg) ||
        !ValidateTensor(l.attn_q, attn * hidden, TensorRole::kProjection, p + "attn_q.weight", error_msg, hidden) ||
        !ValidateTensor(l.attn_k, kv * hidden, TensorRole::kProjection, p + "attn_k.weight", error_msg, hidden) ||
        !ValidateTensor(l.attn_v, kv * hidden, TensorRole::kProjection, p + "attn_v.weight", error_msg, hidden) ||
        !ValidateTensor(l.attn_output, hidden * attn, TensorRole::kProjection, p + "attn_output.weight", error_msg, attn) ||
        !ValidateTensor(l.ffn_gate, inter * hidden, TensorRole::kProjection, p + "ffn_gate.weight", error_msg, hidden) ||
        !ValidateTensor(l.ffn_up, inter * hidden, TensorRole::kProjection, p + "ffn_up.weight", error_msg, hidden) ||
        !ValidateTensor(l.ffn_down, hidden * inter, TensorRole::kProjection, p + "ffn_down.weight", error_msg, inter)) {
      return std::nullopt;
    }
    for (const char* n : {"attn_norm.weight", "ffn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) account(p + n);
  }

  // --- Reconciliation: EVERY tensor in the file accounted for. An
  // unrecognised tensor refuses the load naming it (no silent skips).
  w.report.total_tensors = static_cast<std::size_t>(reader.GetTensorCount());
  for (const auto& t : reader.GetTensors()) {
    if (!accounted.count(std::string(t.name))) {
      if (error_msg) *error_msg = "Unaccounted llama tensor (no binding path; load refused): " + std::string(t.name);
      return std::nullopt;
    }
  }
  w.report.bound_tensors = accounted.size();
  const auto tally = [&](const LlamaTensorRef& r) {
    w.report.bound_by_type[std::string(core::ToString(r.type))]++;
  };
  tally(w.token_embd); tally(w.output_norm);
  if (!w.output_is_tied) tally(w.output);
  std::set<std::string> unrouted;
  const auto note_route = [&](const LlamaTensorRef& r) {
    if (!LlamaHasDecodeRoute(r.type)) unrouted.insert(std::string(core::ToString(r.type)));
  };
  note_route(w.token_embd); note_route(w.output_norm); note_route(w.output);
  for (const auto& l : w.layers) {
    tally(l.attn_norm); tally(l.ffn_norm); tally(l.attn_q); tally(l.attn_k);
    tally(l.attn_v); tally(l.attn_output); tally(l.ffn_gate); tally(l.ffn_up); tally(l.ffn_down);
    note_route(l.attn_norm); note_route(l.ffn_norm); note_route(l.attn_q);
    note_route(l.attn_k); note_route(l.attn_v); note_route(l.attn_output);
    note_route(l.ffn_gate); note_route(l.ffn_up); note_route(l.ffn_down);
  }
  w.report.types_without_llama_decode_route.assign(unrouted.begin(), unrouted.end());
  {
    std::set<std::string> gpu_unrouted;
    const auto note_gpu = [&](const LlamaTensorRef& r) {
      if (!LlamaHasGpuDecodeRoute(r.type)) gpu_unrouted.insert(std::string(core::ToString(r.type)));
    };
    note_gpu(w.token_embd); note_gpu(w.output_norm); note_gpu(w.output);
    for (const auto& l : w.layers) {
      note_gpu(l.attn_norm); note_gpu(l.ffn_norm); note_gpu(l.attn_q);
      note_gpu(l.attn_k); note_gpu(l.attn_v); note_gpu(l.attn_output);
      note_gpu(l.ffn_gate); note_gpu(l.ffn_up); note_gpu(l.ffn_down);
    }
    w.report.types_without_llama_gpu_route.assign(gpu_unrouted.begin(), gpu_unrouted.end());
  }
  return w;
}

}  // namespace gufo::models::llama
