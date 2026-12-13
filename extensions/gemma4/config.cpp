#include "config.hpp"

#include <cmath>
#include <string_view>
#include <utility>
#include <variant>

namespace gufo::models::gemma4 {
namespace {

constexpr std::string_view kTargetArchitecture = "gemma4";
constexpr std::string_view kDraftArchitecture = "gemma4-assistant";

struct Reader {
  const core::GgufReader& gguf;
  std::string prefix;
  std::string* error;
  bool ok{true};

  void Fail(std::string message) {
    if (ok && error != nullptr) {
      *error = std::move(message);
    }
    ok = false;
  }

  [[nodiscard]] std::string Key(std::string_view suffix) const {
    return prefix + std::string(suffix);
  }

  std::uint32_t U32(std::string_view suffix, bool required = true,
                    std::uint32_t fallback = 0) {
    const std::string key = Key(suffix);
    const auto value = gguf.GetMetadataUint32(key);
    if (value.has_value()) {
      return *value;
    }
    if (required || gguf.FindMetadata(key) != nullptr) {
      Fail("missing or invalid GGUF integer " + key);
    }
    return fallback;
  }

  float F32(std::string_view suffix, bool required = true,
            float fallback = 0.0F) {
    const std::string key = Key(suffix);
    const auto value = gguf.GetMetadataFloat32(key);
    if (value.has_value() && std::isfinite(*value)) {
      return *value;
    }
    if (required || gguf.FindMetadata(key) != nullptr) {
      Fail("missing or invalid GGUF float " + key);
    }
    return fallback;
  }

  /// Integer or boolean arrays of any width; GGUF writers pick the type.
  std::vector<std::uint64_t> U64Array(std::string_view suffix) {
    const std::string key = Key(suffix);
    const auto* meta = gguf.FindMetadata(key);
    std::vector<std::uint64_t> out;
    if (meta == nullptr) {
      Fail("missing GGUF array " + key);
      return out;
    }
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      out = *u;
    } else if (const auto* s =
                   std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      for (auto v : *s) {
        if (v < 0) {
          Fail("negative GGUF array value " + key);
          return {};
        }
        out.push_back(static_cast<std::uint64_t>(v));
      }
    } else {
      Fail("GGUF array must contain integers: " + key);
    }
    return out;
  }

  /// Per-layer values stored either as one scalar or as one entry per layer.
  std::vector<std::uint32_t> PerLayer(std::string_view suffix,
                                      std::uint32_t layers) {
    const std::string key = Key(suffix);
    const auto* meta = gguf.FindMetadata(key);
    if (meta == nullptr) {
      Fail("missing GGUF value " + key);
      return {};
    }
    if (const auto scalar = gguf.GetMetadataUint32(key)) {
      return std::vector<std::uint32_t>(layers, *scalar);
    }
    const auto values = U64Array(suffix);
    if (!ok) {
      return {};
    }
    if (values.size() != layers) {
      Fail(key + " must describe every layer: it has " +
           std::to_string(values.size()) + " entries for " +
           std::to_string(layers) + " layers");
      return {};
    }
    std::vector<std::uint32_t> out;
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto v = values[i];
      if (v == 0 || v > 0xffffffffULL) {
        Fail(key + " has an invalid entry: entry " + std::to_string(i) +
             " is " + std::to_string(v) +
             " (entries must be 1..4294967295)");
        return {};
      }
      out.push_back(static_cast<std::uint32_t>(v));
    }
    return out;
  }
};

/// Validates a nonzero PLE width against the global PLE tensor shapes
/// (PLE census: per_layer_token_embd [blocks*ple, vocab],
/// per_layer_model_proj [hidden, blocks*ple], per_layer_proj_norm [ple]).
/// Tensor headers are all the config stage may judge: when an image carries
/// no PLE tensors at all (a metadata-only fixture), presence is left for
/// the binding stage; when it carries any of them, all three must be
/// present with exactly the shapes the width implies.
void ValidatePerLayerInputs(Reader& r, const Config& c) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(c.num_layers) * c.per_layer_input_dim;
  if (total > 0xffffffffULL) {
    r.Fail("gemma4 per-layer input width overflows: block_count=" +
           std::to_string(c.num_layers) +
           " x embedding_length_per_layer_input=" +
           std::to_string(c.per_layer_input_dim) + " = " +
           std::to_string(total) + " exceeds the 4294967295 maximum");
    return;
  }
  const auto* token_embd = r.gguf.FindTensor("per_layer_token_embd.weight");
  const auto* model_proj = r.gguf.FindTensor("per_layer_model_proj.weight");
  const auto* proj_norm = r.gguf.FindTensor("per_layer_proj_norm.weight");
  if (token_embd == nullptr && model_proj == nullptr && proj_norm == nullptr) {
    // A PLE width with no PLE tensors anywhere in the image is inconsistent
    // only when the image does carry tensors (a real file); a header-only
    // image defers presence to binding. The census files carry all three.
    if (r.gguf.GetTensorCount() != 0) {
      r.Fail("gemma4 per-layer embeddings declared by "
             "embedding_length_per_layer_input but per_layer_token_embd.weight "
             "is missing");
    }
    return;
  }
  const auto shape = [](const core::GgufTensorInfo* info) {
    std::string out = "[";
    for (std::size_t i = 0; i < info->dimensions.size(); ++i) {
      out += (i == 0 ? "" : ", ") + std::to_string(info->dimensions[i]);
    }
    return out + "]";
  };
  if (token_embd == nullptr) {
    r.Fail("gemma4 per_layer_token_embd.weight is missing");
    return;
  }
  if (model_proj == nullptr) {
    r.Fail("gemma4 per_layer_model_proj.weight is missing");
    return;
  }
  if (proj_norm == nullptr) {
    r.Fail("gemma4 per_layer_proj_norm.weight is missing");
    return;
  }
  std::uint64_t vocab = 0;
  if (const auto* embd = r.gguf.FindTensor("token_embd.weight");
      embd != nullptr && embd->dimensions.size() == 2) {
    vocab = embd->dimensions[1];
  }
  if (token_embd->dimensions.size() != 2 || token_embd->dimensions[0] != total ||
      (vocab != 0 && token_embd->dimensions[1] != vocab)) {
    r.Fail("gemma4 per_layer_token_embd.weight has shape " + shape(token_embd) +
           ", expected [" + std::to_string(total) + ", " +
           (vocab != 0 ? std::to_string(vocab) : std::string("vocab")) +
           "] for embedding_length_per_layer_input=" +
           std::to_string(c.per_layer_input_dim));
    return;
  }
  if (model_proj->dimensions.size() != 2 ||
      model_proj->dimensions[0] != c.hidden_size ||
      model_proj->dimensions[1] != total) {
    r.Fail("gemma4 per_layer_model_proj.weight has shape " + shape(model_proj) +
           ", expected [" + std::to_string(c.hidden_size) + ", " +
           std::to_string(total) +
           "] for embedding_length_per_layer_input=" +
           std::to_string(c.per_layer_input_dim));
    return;
  }
  if (proj_norm->dimensions.size() != 1 ||
      proj_norm->dimensions[0] != c.per_layer_input_dim) {
    r.Fail("gemma4 per_layer_proj_norm.weight has shape " + shape(proj_norm) +
           ", expected [" + std::to_string(c.per_layer_input_dim) +
           "] for embedding_length_per_layer_input=" +
           std::to_string(c.per_layer_input_dim));
  }
}

/// Fields shared by the target and the drafter; `r.prefix` selects the
/// architecture namespace.
Config ReadCommon(Reader& r) {
  Config c;
  c.num_layers = r.U32("block_count");
  c.hidden_size = r.U32("embedding_length");
  c.context_length = r.U32("context_length");
  c.rms_eps = r.F32("attention.layer_norm_rms_epsilon");
  c.num_heads = r.U32("attention.head_count");
  if (!r.ok) {
    return c;
  }
  if (c.num_layers == 0 || c.hidden_size == 0 || c.num_heads == 0 ||
      c.context_length == 0 || !(c.rms_eps > 0.0F)) {
    r.Fail("gemma4 dimensions must be positive: block_count=" +
           std::to_string(c.num_layers) +
           ", embedding_length=" + std::to_string(c.hidden_size) +
           ", attention.head_count=" + std::to_string(c.num_heads) +
           ", context_length=" + std::to_string(c.context_length) +
           ", attention.layer_norm_rms_epsilon=" +
           std::to_string(c.rms_eps));
    return c;
  }

  const auto ffn = r.PerLayer("feed_forward_length", c.num_layers);
  if (!r.ok) {
    return c;
  }
  // GEM-02 / REG-008: per-layer FFN widths are admitted (the E2B target
  // declares 6144 on layers 0-14 and 12288 on layers 15-34). ffn_size
  // keeps the layer-0 width; consumers that run per layer read FfnSize.
  c.ffn_size = ffn[0];
  c.ffn_sizes = ffn;
  c.kv_heads = r.PerLayer("attention.head_count_kv", c.num_layers);

  const auto pattern = r.U64Array("attention.sliding_window_pattern");
  if (r.ok && pattern.size() != c.num_layers) {
    r.Fail("attention.sliding_window_pattern has " +
           std::to_string(pattern.size()) +
           " entries, expected block_count=" +
           std::to_string(c.num_layers) + " (one entry per layer)");
  }
  if (!r.ok) {
    return c;
  }
  for (auto v : pattern) {
    c.sliding.push_back(v != 0 ? 1 : 0);
  }

  c.head_dim_global = r.U32("attention.key_length");
  c.head_dim_sliding = r.U32("attention.key_length_swa");
  const std::uint32_t value_dim_global = r.U32("attention.value_length");
  const std::uint32_t value_dim_sliding = r.U32("attention.value_length_swa");
  if (value_dim_global != c.head_dim_global ||
      value_dim_sliding != c.head_dim_sliding) {
    r.Fail("gemma4 requires equal key and value head dimensions: "
           "attention.key_length=" +
           std::to_string(c.head_dim_global) +
           " vs attention.value_length=" + std::to_string(value_dim_global) +
           ", attention.key_length_swa=" + std::to_string(c.head_dim_sliding) +
           " vs attention.value_length_swa=" +
           std::to_string(value_dim_sliding));
  }
  c.rope_dim_global = r.U32("rope.dimension_count");
  c.rope_dim_sliding = r.U32("rope.dimension_count_swa");
  c.rope_theta_global = r.F32("rope.freq_base");
  c.rope_theta_sliding = r.F32("rope.freq_base_swa");
  c.sliding_window = r.U32("attention.sliding_window");
  if (!r.ok) {
    return c;
  }

  for (const std::uint32_t dim : {c.head_dim_global, c.head_dim_sliding}) {
    // Kernels reduce heads in 64-wide lane groups and GGUF K-quants need
    // 256-aligned reductions for the output projection.
    if (dim == 0 || dim % 64 != 0) {
      r.Fail("gemma4 head dimensions must be positive multiples of 64: "
             "head dimension " +
             std::to_string(dim) + " is not");
      return c;
    }
  }
  if (c.rope_dim_global != c.head_dim_global ||
      c.rope_dim_sliding != c.head_dim_sliding) {
    r.Fail("gemma4 rope must span the full head dimension: "
           "rope.dimension_count=" +
           std::to_string(c.rope_dim_global) +
           " vs attention.key_length=" + std::to_string(c.head_dim_global) +
           ", rope.dimension_count_swa=" +
           std::to_string(c.rope_dim_sliding) +
           " vs attention.key_length_swa=" +
           std::to_string(c.head_dim_sliding));
    return c;
  }
  if (!(c.rope_theta_global > 0.0F) || !(c.rope_theta_sliding > 0.0F)) {
    r.Fail("gemma4 rope bases must be positive: rope.freq_base=" +
           std::to_string(c.rope_theta_global) +
           ", rope.freq_base_swa=" + std::to_string(c.rope_theta_sliding));
    return c;
  }
  if (c.sliding_window == 0) {
    r.Fail("gemma4 sliding window must be positive: "
           "attention.sliding_window=0");
    return c;
  }
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (c.kv_heads[l] == 0 || c.num_heads % c.kv_heads[l] != 0) {
      r.Fail("gemma4 query heads must be a multiple of KV heads in layer " +
             std::to_string(l) + ": attention.head_count=" +
             std::to_string(c.num_heads) + " is not a multiple of " +
             std::to_string(c.kv_heads[l]) + " KV heads");
      return c;
    }
  }
  c.per_layer_input_dim = r.U32("embedding_length_per_layer_input", false, 0);
  if (!r.ok) {
    return c;
  }
  if (c.per_layer_input_dim != 0) {
    ValidatePerLayerInputs(r, c);
  } else if (r.gguf.FindTensor("per_layer_token_embd.weight") != nullptr ||
             r.gguf.FindTensor("per_layer_model_proj.weight") != nullptr ||
             r.gguf.FindTensor("per_layer_proj_norm.weight") != nullptr) {
    r.Fail("gemma4 per-layer embedding tensors present but "
           "gemma4.embedding_length_per_layer_input is 0 or missing");
  }
  return c;
}

}  // namespace

std::uint32_t Config::GlobalLayerCount() const noexcept {
  std::uint32_t count = 0;
  for (auto s : sliding) {
    count += s == 0 ? 1U : 0U;
  }
  return count;
}

std::uint32_t Config::SharedKvSource(std::uint32_t draft_layer,
                                     const Config& target) const noexcept {
  const bool want_sliding = IsSliding(draft_layer);
  // F16-105 (port of the F16-045-B candidate fix, aa84aa2e): a target's
  // shared-KV tail layers own no KV of their own (no attn_k/attn_v/
  // attn_k_norm tensors; their KV lives in the last owning layers).
  // Returning a tail layer here made DraftChains pass that layer's null
  // attn_k_norm as QueryPost's key_weight, so the first E4B draft
  // generation faulted (HSA, QueryPostWaveKernel) on the un-fixed tree.
  // Only KV-owning layers are KV sources.
  const std::uint32_t owning = target.num_layers - target.shared_kv_layers;
  for (std::uint32_t l = owning; l-- > 0;) {
    if (target.IsSliding(l) == want_sliding) {
      return l;
    }
  }
  return target.num_layers;
}

std::optional<Config> Config::FromGguf(const core::GgufReader& gguf,
                                       std::string* error_msg) {
  Reader r{gguf, std::string(kTargetArchitecture) + ".", error_msg};
  const std::string architecture(
      gguf.GetMetadataString("general.architecture").value_or(""));
  if (architecture != kTargetArchitecture) {
    r.Fail("GGUF architecture is not gemma4: general.architecture='" +
           architecture + "'");
    return std::nullopt;
  }
  Config c = ReadCommon(r);
  if (!r.ok) {
    return std::nullopt;
  }
  c.final_logit_softcap = r.F32("final_logit_softcapping", false, 0.0F);
  // E4B targets share KV in their trailing layers (18 of 42 on the ladder:
  // blocks 24..41 read an earlier layer's KV). Admit and record the count;
  // it must leave at least one layer owning KV. When the image carries
  // tensors, either the own-KV prefix matches it exactly (attn_k present
  // on the first num_layers - shared layers, absent on the shared tail)
  // or every layer carries attn_k (the E2B declaration, REG-009), in
  // which case kv_tensors_on_all_layers records that the tensors govern.
  c.shared_kv_layers = r.U32("attention.shared_kv_layers", false, 0);
  if (r.ok && c.shared_kv_layers >= c.num_layers) {
    r.Fail("gemma4 attention.shared_kv_layers=" +
           std::to_string(c.shared_kv_layers) +
           " must leave at least one layer owning KV: block_count=" +
           std::to_string(c.num_layers));
  }
  if (r.ok && c.shared_kv_layers != 0 &&
      gguf.FindTensor("blk.0.attn_k.weight") != nullptr) {
    const std::uint32_t own = c.num_layers - c.shared_kv_layers;
    bool all_carry_k = true;
    for (std::uint32_t l = 0; l < c.num_layers; ++l) {
      const bool has_k =
          gguf.FindTensor("blk." + std::to_string(l) + ".attn_k.weight") !=
          nullptr;
      if (!has_k) {
        all_carry_k = false;
      }
      // GEM-02 / REG-009: a layer missing attn_k must sit in the shared
      // tail; a layer carrying it in the prefix is the E4B pattern. The
      // E2B pattern (every layer carries attn_k) is admitted whole via
      // kv_tensors_on_all_layers below, so only a hole in the prefix or
      // a partial tail disagrees.
      if (!has_k && l < own) {
        r.Fail("gemma4 attention.shared_kv_layers=" +
               std::to_string(c.shared_kv_layers) +
               " disagrees with the attn_k tensors at layer " +
               std::to_string(l));
        break;
      }
    }
    if (r.ok && all_carry_k) {
      c.kv_tensors_on_all_layers = true;
    } else if (r.ok && !all_carry_k) {
      // E4B pattern: the shared tail must carry no attn_k at all.
      for (std::uint32_t l = own; l < c.num_layers; ++l) {
        if (gguf.FindTensor("blk." + std::to_string(l) +
                            ".attn_k.weight") != nullptr) {
          r.Fail("gemma4 attention.shared_kv_layers=" +
                 std::to_string(c.shared_kv_layers) +
                 " disagrees with the attn_k tensors at layer " +
                 std::to_string(l));
          break;
        }
      }
    }
  }
  c.num_experts = r.U32("expert_count", false, 0);
  if (r.ok && c.num_experts != 0) {
    c.experts_used = r.U32("expert_used_count");
    const auto widths = r.PerLayer("expert_feed_forward_length", c.num_layers);
    if (r.ok) {
      c.expert_ffn_size = widths[0];
      for (std::size_t i = 0; i < widths.size(); ++i) {
        if (widths[i] != c.expert_ffn_size) {
          r.Fail("per-layer expert widths are not supported: layer " +
                 std::to_string(i) +
                 " declares expert_feed_forward_length=" +
                 std::to_string(widths[i]) + " but layer 0 declares " +
                 std::to_string(c.expert_ffn_size) +
                 "; every layer must share one width");
          break;
        }
      }
    }
    if (r.ok &&
        (c.experts_used == 0 || c.experts_used > c.num_experts ||
         c.experts_used > kMaxExpertsUsed || c.num_experts > kMaxExperts)) {
      r.Fail("gemma4 expert routing must use 1.." +
             std::to_string(kMaxExpertsUsed) + " of at most " +
             std::to_string(kMaxExperts) +
             " experts: expert_used_count=" + std::to_string(c.experts_used) +
             ", expert_count=" + std::to_string(c.num_experts));
    }
  } else if (r.ok && gguf.FindTensor("blk.0.ffn_gate_inp.weight") != nullptr) {
    r.Fail("gemma4 expert tensors without gemma4.expert_count");
  }
  if (r.ok && c.final_logit_softcap < 0.0F) {
    r.Fail("gemma4 final logit softcap must not be negative: "
           "final_logit_softcapping=" +
           std::to_string(c.final_logit_softcap));
  }
  if (r.ok &&
      (c.GlobalLayerCount() == 0 || c.GlobalLayerCount() == c.num_layers)) {
    r.Fail("gemma4 targets need both sliding and global layers: " +
           std::to_string(c.GlobalLayerCount()) + " global of " +
           std::to_string(c.num_layers) + " layers");
  }
  if (!r.ok) {
    return std::nullopt;
  }
  return c;
}

std::optional<Config> Config::DraftFromGguf(const core::GgufReader& gguf,
                                            const Config& target,
                                            std::string* error_msg) {
  Reader r{gguf, std::string(kDraftArchitecture) + ".", error_msg};
  const std::string architecture(
      gguf.GetMetadataString("general.architecture").value_or(""));
  if (architecture != kDraftArchitecture) {
    r.Fail("GGUF architecture is not gemma4-assistant: "
           "general.architecture='" +
           architecture + "'");
    return std::nullopt;
  }
  Config c = ReadCommon(r);
  if (!r.ok) {
    return std::nullopt;
  }
  if (c.per_layer_input_dim != 0) {
    r.Fail("gemma4-assistant drafts do not carry per-layer embeddings");
    return std::nullopt;
  }
  c.target_hidden_size = r.U32("embedding_length_out");
  c.shared_kv_layers = r.U32("attention.shared_kv_layers");
  const std::uint32_t nextn =
      r.U32("nextn_predict_layers", false, c.num_layers);
  if (!r.ok) {
    return std::nullopt;
  }
  if (c.target_hidden_size != target.hidden_size) {
    r.Fail("gemma4-assistant embedding_length_out=" +
           std::to_string(c.target_hidden_size) +
           " must match the target embedding_length=" +
           std::to_string(target.hidden_size));
  } else if (c.shared_kv_layers != c.num_layers || nextn != c.num_layers) {
    r.Fail("gemma4-assistant drafts must share KV in every layer: "
           "attention.shared_kv_layers=" +
           std::to_string(c.shared_kv_layers) +
           ", nextn_predict_layers=" + std::to_string(nextn) +
           ", block_count=" + std::to_string(c.num_layers));
  } else if (c.head_dim_global != target.head_dim_global ||
             c.head_dim_sliding != target.head_dim_sliding ||
             c.rope_theta_global != target.rope_theta_global ||
             c.rope_theta_sliding != target.rope_theta_sliding ||
             c.sliding_window != target.sliding_window ||
             c.rms_eps != target.rms_eps) {
    r.Fail("gemma4-assistant attention constants differ from the target: "
           "key_length " +
           std::to_string(c.head_dim_global) + " vs " +
           std::to_string(target.head_dim_global) + ", key_length_swa " +
           std::to_string(c.head_dim_sliding) + " vs " +
           std::to_string(target.head_dim_sliding) + ", sliding_window " +
           std::to_string(c.sliding_window) + " vs " +
           std::to_string(target.sliding_window));
  } else {
    for (std::uint32_t l = 0; l < c.num_layers; ++l) {
      const std::uint32_t source = c.SharedKvSource(l, target);
      if (source >= target.num_layers ||
          c.kv_heads[l] != target.kv_heads[source]) {
        r.Fail("gemma4-assistant layer " + std::to_string(l) +
               " cannot attend its target KV source: source layer " +
               std::to_string(source) + " of " +
               std::to_string(target.num_layers) + " target layers, draft " +
               std::to_string(c.kv_heads[l]) + " KV heads vs target " +
               (source < target.num_layers
                    ? std::to_string(target.kv_heads[source])
                    : std::string("none")));
        break;
      }
    }
  }
  if (!r.ok) {
    return std::nullopt;
  }
  return c;
}

}  // namespace gufo::models::gemma4
