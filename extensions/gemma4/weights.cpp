#include "weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>

namespace gufo::models::gemma4 {
namespace {

using core::GgmlType;

struct Format {
  std::uint32_t block;
  std::uint32_t bytes;
};

/// Storage geometry of the formats this runtime decodes. Unknown types get a
/// zero block, which every validation below rejects.
[[nodiscard]] Format FormatOf(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kQ4_0_4_4:
      return {128, 72};
    case GgmlType::kQ4_0:
      return {32, 18};
    case GgmlType::kQ5_0:
      return {32, 22};
    case GgmlType::kQ5_1:
      return {32, 24};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    default:
      return {0, 0};
  }
}

/// Projection formats with decode GEMV, batched verification and prefill
/// GEMM kernels. BF16 projections run as binary16 (converted at upload).
constexpr std::initializer_list<GgmlType> kProjection = {
    GgmlType::kQ8_0, GgmlType::kQ4_0, GgmlType::kQ5_0, GgmlType::kQ4_K,
    GgmlType::kQ5_K, GgmlType::kQ6_K, GgmlType::kF16,  GgmlType::kBF16};
/// Embedding rows are decoded one token at a time; the tied LM head also
/// needs a GEMV, which every listed format has.
constexpr std::initializer_list<GgmlType> kEmbedding = {
    GgmlType::kF16,  GgmlType::kBF16, GgmlType::kQ8_0, GgmlType::kQ4_0,
    GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K};
/// The PLE model projection is F16 in every ladder rung (PLE_CENSUS.md),
/// including both quantized rungs. GEM-02 / REG-010: the real E2B
/// artifact encodes it BF16 (type 30; byte span 1536*8960*2 verified
/// against the file -- the F16-032 census's Q4_0_4_4 reading does not
/// match the artifact's bytes). BF16 is admitted beside F16: the
/// device upload already converts it to binary16 (Uploader::Half),
/// so the executor's F16 gate still sees an F16 tensor. Q4_0_4_4
/// (ggml's 4-row interleaved Q4_0) is admitted as well and is
/// dequantized to F16 at upload; no other format is.
constexpr std::initializer_list<GgmlType> kPleModelProj = {
    GgmlType::kF16, GgmlType::kBF16, GgmlType::kQ4_0_4_4};
constexpr std::initializer_list<GgmlType> kVector = {GgmlType::kF32};
/// Routed expert formats with decode, verification and prefill kernels: the
/// fused gate/up projection reduces over the hidden width, the down
/// projection over the (not 256-aligned) expert width. BF16 experts run as
/// binary16, like BF16 projections.
constexpr std::initializer_list<GgmlType> kExpertGateUp = {
    GgmlType::kQ4_0, GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K,
    GgmlType::kQ8_0, GgmlType::kF16,  GgmlType::kBF16};
constexpr std::initializer_list<GgmlType> kExpertDown = {
    GgmlType::kQ4_0, GgmlType::kQ5_0, GgmlType::kQ5_1,
    GgmlType::kQ8_0, GgmlType::kF16,  GgmlType::kBF16};


/// F16-149-D1 — declared-type validation. The binder below checks each
/// tensor's type against the formats its role admits, but roles admit
/// several formats (an embedding may be F16 on one ladder rung and Q8_0
/// on another), so a header that redeclares one tensor in another
/// admitted format bound and served garbage: the F16 rung's
/// token_embd.weight redeclared Q8_0 loaded and served deterministic
/// wrong output with no warning. Two artifact-level invariants close
/// the hole without touching legitimate rung variance:
///
/// 1. Layout: a GGUF data section packs its tensors back to back, each
///    offset aligned up from the previous tensor's declared extent.
///    Every ladder artifact on record satisfies this exactly (the
///    F16/Q8_0/Q4_K_M/Q5_K_M/Q6_K E4B rungs and the 26B Q8_0 file,
///    verified tensor by tensor), so a tensor whose declared type
///    implies a different extent than the layout reserves for it is a
///    corrupt or tampered header, whatever role it plays.
/// 2. File type: `general.file_type` records the rung the quantizer
///    produced, and the census rungs fix the embedding type per rung
///    (PLE_CENSUS.md; F16-015 census): F16 files carry F16 embeddings,
///    Q8_0 files Q8_0, and the K_M/Q6_K files Q6_K. The embedding
///    tensors (token_embd, the untied output head when present, and
///    per_layer_token_embd) must match it — this also catches a
///    same-size redeclaration (F16 -> BF16) the layout cannot see.
///    File types outside the census table are not second-guessed; the
///    layout check still guards them.
[[nodiscard]] bool FailWith(std::string* error, const std::string& message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

[[nodiscard]] bool ValidateTensorLayout(const core::GgufReader& reader,
                                        std::string* error) {
  const std::uint64_t alignment =
      reader.GetAlignment() == 0 ? 32 : reader.GetAlignment();
  const auto regions = reader.GetMappedRegions();
  const auto tensors = reader.GetTensors();
  for (const auto& region : regions) {
    const auto base = reinterpret_cast<std::uintptr_t>(region.data);
    struct Placed {
      const core::GgufTensorInfo* info;
      std::uint64_t offset;
    };
    std::vector<Placed> placed;
    for (const auto& tensor : tensors) {
      if (!tensor.sized || tensor.data == nullptr) {
        continue;
      }
      const auto address = reinterpret_cast<std::uintptr_t>(tensor.data);
      if (address >= base && address < base + region.size) {
        placed.push_back({&tensor, address - base});
      }
    }
    std::sort(placed.begin(), placed.end(),
              [](const Placed& a, const Placed& b) {
                return a.offset < b.offset;
              });
    for (std::size_t i = 0; i < placed.size(); ++i) {
      const auto& tensor = *placed[i].info;
      const std::uint64_t end = placed[i].offset + tensor.size_bytes;
      if (end < placed[i].offset || end > region.size) {
        return FailWith(error, "tensor " + std::string(tensor.name) +
                                   " extends past the end of its GGUF "
                                   "data section: it ends at byte " +
                                   std::to_string(end) + " of a " +
                                   std::to_string(region.size) +
                                   " B section (F16-149-D1)");
      }
      if (i + 1 < placed.size()) {
        const std::uint64_t expected =
            (end + alignment - 1) / alignment * alignment;
        if (placed[i + 1].offset != expected) {
          return FailWith(
              error,
              "tensor " + std::string(tensor.name) + " has declared type " +
                  std::string(core::ToString(tensor.type)) + " implying " +
                  std::to_string(tensor.size_bytes) +
                  " bytes, but the next tensor " +
                  std::string(placed[i + 1].info->name) + " begins " +
                  std::to_string(placed[i + 1].offset - placed[i].offset) +
                  " bytes after it in the file layout: the declared "
                  "tensor type does not match the artifact's tensor "
                  "layout (F16-149-D1)");
        }
      } else if (region.size - end >= alignment) {
        return FailWith(
            error,
            "tensor " + std::string(tensor.name) + " has declared type " +
                std::string(core::ToString(tensor.type)) + " implying " +
                std::to_string(tensor.size_bytes) +
                " bytes, but the GGUF data section reserves " +
                std::to_string(region.size - placed[i].offset) +
                " bytes for it as the last tensor: the declared tensor "
                "type does not match the artifact's tensor layout "
                "(F16-149-D1)");
      }
    }
  }
  return true;
}

/// The embedding type the census fixes for a `general.file_type` rung,
/// or nullopt for a rung the census does not cover.
[[nodiscard]] std::optional<GgmlType> ExpectedEmbeddingType(
    std::uint32_t file_type) noexcept {
  switch (file_type) {
    case 0:  // ALL_F32
      return GgmlType::kF32;
    case 1:  // MOSTLY_F16
      return GgmlType::kF16;
    case 7:  // MOSTLY_Q8_0
      return GgmlType::kQ8_0;
    case 15:  // MOSTLY_Q4_K_M
    case 17:  // MOSTLY_Q5_K_M
    case 18:  // MOSTLY_Q6_K
      return GgmlType::kQ6_K;
    default:
      return std::nullopt;
  }
}

[[nodiscard]] bool ValidateDeclaredTypes(const core::GgufReader& reader,
                                         std::string* error) {
  if (!ValidateTensorLayout(reader, error)) {
    return false;
  }
  const auto file_type = reader.GetMetadataUint32("general.file_type");
  if (!file_type.has_value()) {
    return true;
  }
  const auto expected = ExpectedEmbeddingType(*file_type);
  if (!expected.has_value()) {
    return true;
  }
  for (const char* name :
       {"token_embd.weight", "output.weight", "per_layer_token_embd.weight"}) {
    const auto* info = reader.FindTensor(name);
    if (info == nullptr || info->type == *expected) {
      continue;
    }
    return FailWith(error,
                    "tensor " + std::string(name) + " has declared type " +
                        std::string(core::ToString(info->type)) +
                        ", expected " +
                        std::string(core::ToString(*expected)) +
                        " for general.file_type " +
                        std::to_string(*file_type) +
                        ": the declared tensor type does not match the "
                        "artifact's quantization rung (F16-149-D1)");
  }
  return true;
}

/// How a layer's KV projections bind: the layer owns them, the layer is a
/// shared-KV target tail layer (config already cross-checked that it
/// carries none), or the layer is a Q-only draft layer (carrying K/V is an
/// error there).
enum class KvBinding { kOwn, kSharedTarget, kDraftShared };

struct Binder {
  const core::GgufReader& reader;
  std::string* error;
  bool ok{true};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  /// Binds `name` with the exact shape and one of the accepted formats;
  /// `experts` > 1 expects a stack of that many [cols, rows] matrices.
  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
                std::initializer_list<GgmlType> types, bool required = true,
                std::uint64_t experts = 1) {
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name + " (expected shape [" +
             std::to_string(cols) + ", " + std::to_string(rows) + ", " +
             std::to_string(experts) + "])");
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    const std::uint64_t got_experts = d.size() > 2 ? d[2] : 1;
    if (got_cols != cols || got_rows != rows || got_experts != experts ||
        d.size() > 3) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + ", " + std::to_string(got_experts) +
           "], expected [" + std::to_string(cols) + ", " +
           std::to_string(rows) + ", " + std::to_string(experts) + "]");
      return t;
    }
    bool type_ok = false;
    for (auto type : types) {
      type_ok = type_ok || info->type == type;
    }
    const Format format = FormatOf(info->type);
    if (!type_ok || format.block == 0 || cols % format.block != 0) {
      std::string admitted;
      for (auto type : types) {
        if (!admitted.empty()) {
          admitted += ", ";
        }
        admitted += core::ToString(type);
      }
      Fail("tensor " + name + " has unsupported format " +
           std::string(core::ToString(info->type)) + " (admitted: " +
           admitted + "; format block " + std::to_string(format.block) +
           " must divide its " + std::to_string(cols) + " columns)");
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.name = info->name;
    // Locate the shard so disk readers can address the payload directly and
    // a payload running past its shard is caught here, not as a fault later.
    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        inside = t.SizeBytes() <= regions[i].size - t.file_offset;
        break;
      }
    }
    if (!inside) {
      Fail("tensor " + name + " is truncated: it needs " +
           std::to_string(t.SizeBytes()) + " B at file offset " +
           std::to_string(t.file_offset) + " of its GGUF data section");
      return TensorRef{};
    }
    return t;
  }

  /// Reads a one-element F32 tensor such as layer_output_scale.
  float Scalar(const std::string& name) {
    const TensorRef t = Get(name, 1, 1, kVector);
    if (!ok) {
      return 0.0F;
    }
    float value = 0.0F;
    std::memcpy(&value, t.data, sizeof(value));
    if (!std::isfinite(value)) {
      Fail("tensor " + name + " is not finite (value is " +
           std::string(std::isnan(value) ? "NaN" : "infinite") + ")");
    }
    return value;
  }

  RopeFactors Factors(const Config& c) {
    RopeFactors f;
    const TensorRef t =
        Get("rope_freqs.weight", c.head_dim_global / 2, 1, kVector);
    if (!ok) {
      return f;
    }
    f.values.resize(c.head_dim_global / 2);
    std::memcpy(f.values.data(), t.data, f.values.size() * sizeof(float));
    for (std::size_t i = 0; i < f.values.size(); ++i) {
      const float v = f.values[i];
      if (!std::isfinite(v) || !(v > 0.0F)) {
        Fail("rope_freqs.weight must contain positive finite divisors: "
             "entry " +
             std::to_string(i) + " of " + std::to_string(f.values.size()) +
             " is " + std::to_string(v));
        break;
      }
    }
    return f;
  }

  /// Binds one block; `kv` says how the layer's KV projections bind.
  LayerWeights Layer(const Config& c, std::uint32_t l, KvBinding kv) {
    LayerWeights w;
    const std::string p = "blk." + std::to_string(l) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t head_dim = c.HeadDim(l);
    w.attn_norm = Get(p + "attn_norm.weight", hidden, 1, kVector);
    w.attn_q = Get(p + "attn_q.weight", hidden, c.QDim(l), kProjection);
    w.attn_q_norm = Get(p + "attn_q_norm.weight", head_dim, 1, kVector);
    if (kv == KvBinding::kOwn) {
      w.attn_k = Get(p + "attn_k.weight", hidden, c.KvDim(l), kProjection);
      w.attn_v =
          Get(p + "attn_v.weight", hidden, c.KvDim(l), kProjection, false);
      w.attn_k_norm = Get(p + "attn_k_norm.weight", head_dim, 1, kVector);
    } else if (kv == KvBinding::kDraftShared &&
               (reader.FindTensor(p + "attn_k.weight") != nullptr ||
                reader.FindTensor(p + "attn_v.weight") != nullptr)) {
      Fail("shared-KV draft layer " + std::to_string(l) +
           " must not carry K/V projections");
    }
    // A shared-KV target tail layer binds no KV of its own: the config stage
    // already cross-checked the attn_k pattern against shared_kv_layers.
    w.attn_output =
        Get(p + "attn_output.weight", c.QDim(l), hidden, kProjection);
    w.post_attn_norm =
        Get(p + "post_attention_norm.weight", hidden, 1, kVector);
    w.ffn_norm = Get(p + "ffn_norm.weight", hidden, 1, kVector);
    const std::uint64_t ffn = c.FfnSize(l);
    w.ffn_gate = Get(p + "ffn_gate.weight", hidden, ffn, kProjection);
    w.ffn_up = Get(p + "ffn_up.weight", hidden, ffn, kProjection);
    w.ffn_down = Get(p + "ffn_down.weight", ffn, hidden, kProjection);
    w.post_ffn_norm = Get(p + "post_ffw_norm.weight", hidden, 1, kVector);
    if (reader.FindTensor(p + "layer_output_scale.weight") != nullptr) {
      w.output_scale = Scalar(p + "layer_output_scale.weight");
      w.has_output_scale = ok;
    }
    if (c.HasPerLayerEmbeddings()) {
      const std::uint64_t ple = c.per_layer_input_dim;
      w.ple_inp_gate = Get(p + "inp_gate.weight", hidden, ple, kProjection);
      w.ple_proj = Get(p + "proj.weight", ple, hidden, kProjection);
      w.ple_post_norm = Get(p + "post_norm.weight", hidden, 1, kVector);
    }
    if (c.HasExperts()) {
      Experts(c, p, &w);
    } else if (reader.FindTensor(p + "ffn_gate_inp.weight") != nullptr) {
      Fail("layer " + std::to_string(l) + " carries experts in a dense model");
    }
    return w;
  }

  /// The router and the routed experts of an expert layer. Only the fused
  /// gate/up layout is supported.
  void Experts(const Config& c, const std::string& p, LayerWeights* w) {
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t experts = c.num_experts;
    const std::uint64_t width = c.expert_ffn_size;
    w->router = Get(p + "ffn_gate_inp.weight", hidden, experts, kVector);
    w->router_scale = Get(p + "ffn_gate_inp.scale", hidden, 1, kVector);
    w->pre_ffn_norm_2 = Get(p + "pre_ffw_norm_2.weight", hidden, 1, kVector);
    w->post_ffn_norm_1 = Get(p + "post_ffw_norm_1.weight", hidden, 1, kVector);
    w->post_ffn_norm_2 = Get(p + "post_ffw_norm_2.weight", hidden, 1, kVector);
    if (ok && reader.FindTensor(p + "ffn_gate_up_exps.weight") == nullptr) {
      Fail("tensor " + p +
           "ffn_gate_up_exps.weight is missing; separate gate and up "
           "experts are not supported");
      return;
    }
    w->gate_up_exps = Get(p + "ffn_gate_up_exps.weight", hidden, 2 * width,
                          kExpertGateUp, true, experts);
    w->down_exps = Get(p + "ffn_down_exps.weight", width, hidden, kExpertDown,
                       true, experts);
    w->down_exps_scale = Get(p + "ffn_down_exps.scale", experts, 1, kVector);
  }
};

/// Vocabulary size from the embedding tensor, which every other vocabulary
/// sized tensor must match.
std::uint64_t VocabRows(const core::GgufReader& reader) {
  const auto* info = reader.FindTensor("token_embd.weight");
  if (info == nullptr || info->dimensions.size() != 2) {
    return 0;
  }
  return info->dimensions[1];
}

}  // namespace

std::size_t TensorRef::RowBytes() const noexcept {
  const Format f = FormatOf(type);
  return f.block == 0 ? 0 : static_cast<std::size_t>(cols / f.block) * f.bytes;
}

std::optional<ModelWeights> ModelWeights::Bind(const core::GgufReader& reader,
                                               std::string* error_msg) {
  auto config = Config::FromGguf(reader, error_msg);
  if (!config) {
    return std::nullopt;
  }
  if (!ValidateDeclaredTypes(reader, error_msg)) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  ModelWeights w;
  w.config = std::move(*config);
  const Config& c = w.config;
  const std::uint64_t vocab = VocabRows(reader);
  if (vocab == 0 || vocab > 0x7fffffffULL) {
    b.Fail("token_embd.weight must be a [hidden, vocab] matrix: its "
           "vocabulary dimension reads " +
           std::to_string(vocab) + " (0 or above the 2147483647 maximum)");
    return std::nullopt;
  }
  w.vocab_size = static_cast<std::uint32_t>(vocab);
  w.token_embd = b.Get("token_embd.weight", c.hidden_size, vocab, kEmbedding);
  w.output = b.Get("output.weight", c.hidden_size, vocab, kEmbedding, false);
  if (w.output.empty()) {
    w.output = w.token_embd;
  }
  w.output_norm = b.Get("output_norm.weight", c.hidden_size, 1, kVector);
  w.rope_factors = b.Factors(c);
  if (c.HasPerLayerEmbeddings()) {
    const std::uint64_t total = c.PerLayerInputTotal();
    w.per_layer_token_embd =
        b.Get("per_layer_token_embd.weight", total, vocab, kEmbedding);
    w.per_layer_model_proj = b.Get("per_layer_model_proj.weight",
                                   c.hidden_size, total, kPleModelProj);
    w.per_layer_proj_norm = b.Get("per_layer_proj_norm.weight",
                                  c.per_layer_input_dim, 1, kVector);
  }
  const std::uint32_t own_kv = c.num_layers - c.shared_kv_layers;
  for (std::uint32_t l = 0; b.ok && l < c.num_layers; ++l) {
    // GEM-02 / REG-009: when the artifact carries KV projections on
    // every layer (E2B), every layer binds its own KV.
    const bool owns_kv = c.kv_tensors_on_all_layers || l < own_kv;
    w.layers.push_back(
        b.Layer(c, l, owns_kv ? KvBinding::kOwn : KvBinding::kSharedTarget));
    // A missing V projection means V is the unnormalized K projection; that
    // is only defined when K and V share a width. Shared-KV tail layers own
    // no KV at all and are exempt.
    if (b.ok && owns_kv && w.layers.back().attn_v.empty() && c.IsSliding(l)) {
      b.Fail("sliding layer " + std::to_string(l) +
             " lacks attn_v: a sliding layer needs its own V projection of "
             "width " + std::to_string(c.KvDim(l)) +
             " (a missing V is only defined for global layers, where V is "
             "the unnormalized K projection)");
    }
  }
  if (!b.ok) {
    return std::nullopt;
  }
  // Binding proof (F16-018): count what was bound and assert the PLE surface
  // is whole. Get() already fails by name on a missing tensor; this is the
  // second belt, so a future binder change cannot silently drop a tensor.
  for (const LayerWeights& layer : w.layers) {
    if (layer.has_output_scale) {
      ++w.layer_output_scales_bound;
    }
  }
  if (c.HasPerLayerEmbeddings()) {
    std::vector<std::pair<std::string, const TensorRef*>> expected;
    expected.emplace_back("per_layer_token_embd.weight", &w.per_layer_token_embd);
    expected.emplace_back("per_layer_model_proj.weight", &w.per_layer_model_proj);
    expected.emplace_back("per_layer_proj_norm.weight", &w.per_layer_proj_norm);
    for (std::uint32_t l = 0; l < c.num_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      expected.emplace_back(p + "inp_gate.weight", &w.layers[l].ple_inp_gate);
      expected.emplace_back(p + "proj.weight", &w.layers[l].ple_proj);
      expected.emplace_back(p + "post_norm.weight", &w.layers[l].ple_post_norm);
    }
    for (const auto& [name, ref] : expected) {
      if (ref->empty()) {
        b.Fail("PLE binding incomplete: tensor " + name +
               " was not bound (bound " +
               std::to_string(w.ple_tensors_bound) + " of " +
               std::to_string(expected.size()) + " PLE tensors)");
        return std::nullopt;
      }
      ++w.ple_tensors_bound;
    }
  }
  return w;
}

std::string ModelWeights::PleBindReport() const {
  if (!config.HasPerLayerEmbeddings()) {
    return "PLE_BIND: none (target carries no per-layer embeddings)";
  }
  // FNV-1a over the bound PLE tensor names, in binding order.
  std::uint64_t digest = 14695981039346656037ULL;
  const auto mix = [&digest](std::string_view name) {
    for (char ch : name) {
      digest ^= static_cast<unsigned char>(ch);
      digest *= 1099511628211ULL;
    }
    digest ^= 0xffU;
    digest *= 1099511628211ULL;
  };
  if (!per_layer_token_embd.empty()) mix(per_layer_token_embd.name);
  if (!per_layer_model_proj.empty()) mix(per_layer_model_proj.name);
  if (!per_layer_proj_norm.empty()) mix(per_layer_proj_norm.name);
  for (const LayerWeights& layer : layers) {
    if (!layer.ple_inp_gate.empty()) mix(layer.ple_inp_gate.name);
    if (!layer.ple_proj.empty()) mix(layer.ple_proj.name);
    if (!layer.ple_post_norm.empty()) mix(layer.ple_post_norm.name);
  }
  const std::uint32_t ple_expected = 3 + 3 * config.num_layers;
  // PLE_CENSUS.md counts the per-block layer_output_scale tensors inside
  // its 171-tensor PLE surface (3 global + 42 x 4 per-block), so the report
  // also states that combined census count.
  const std::uint32_t census_bound =
      ple_tensors_bound + layer_output_scales_bound;
  const std::uint32_t census_expected = ple_expected + config.num_layers;
  char buffer[224];
  std::snprintf(buffer, sizeof(buffer),
                "PLE_BIND: ple_bound=%u/%u layer_output_scale=%u/%u "
                "census_bound=%u/%u digest=%016llx",
                ple_tensors_bound, ple_expected, layer_output_scales_bound,
                config.num_layers, census_bound, census_expected,
                static_cast<unsigned long long>(digest));
  return buffer;
}

std::optional<DraftWeights> DraftWeights::Bind(const core::GgufReader& reader,
                                               const ModelWeights& target,
                                               std::string* error_msg) {
  auto config = Config::DraftFromGguf(reader, target.config, error_msg);
  if (!config) {
    return std::nullopt;
  }
  if (!ValidateDeclaredTypes(reader, error_msg)) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  DraftWeights w;
  w.config = std::move(*config);
  const Config& c = w.config;
  if (VocabRows(reader) != target.vocab_size) {
    b.Fail("gemma4-assistant vocabulary differs from the target: draft "
           "token_embd.weight has " +
           std::to_string(VocabRows(reader)) +
           " rows, target vocabulary is " +
           std::to_string(target.vocab_size));
    return std::nullopt;
  }
  const std::uint64_t target_hidden = c.target_hidden_size;
  w.pre_projection = b.Get("nextn.pre_projection.weight", 2 * target_hidden,
                           c.hidden_size, kProjection);
  w.post_projection = b.Get("nextn.post_projection.weight", c.hidden_size,
                            target_hidden, kProjection);
  // F16-102 — MTP head precision assertion. The draft LM head must bind
  // at its filed precision: a head filed in a packed format the draft
  // path cannot execute as filed fails the load HERE, by name — it is
  // never silently skipped, repacked or rebound at another precision
  // (the silent-0%-acceptance loader trap this slice closes).
  const auto* head_info = reader.FindTensor("token_embd.weight");
  if (head_info == nullptr) {
    b.Fail("missing tensor token_embd.weight");
    return std::nullopt;
  }
  bool head_filed_ok = false;
  std::string head_formats;
  for (const auto type : kEmbedding) {
    head_filed_ok = head_filed_ok || head_info->type == type;
    if (!head_formats.empty()) {
      head_formats += ", ";
    }
    head_formats += core::ToString(type);
  }
  if (!head_filed_ok) {
    b.Fail("MTP head precision assertion failed: the draft LM head "
           "'token_embd.weight' is filed as " +
           std::string(core::ToString(head_info->type)) +
           ", a packed precision the draft path cannot execute at its "
           "filed precision (the MTP head must be filed as one of " +
           head_formats +
           "); refusing to skip, repack or rebind the MTP head silently");
    return std::nullopt;
  }
  w.head_filed_type = head_info->type;
  w.token_embd =
      b.Get("token_embd.weight", c.hidden_size, target.vocab_size, kEmbedding);
  w.output_norm = b.Get("output_norm.weight", c.hidden_size, 1, kVector);
  w.rope_factors = b.Factors(c);
  for (std::uint32_t l = 0; b.ok && l < c.num_layers; ++l) {
    w.layers.push_back(b.Layer(c, l, KvBinding::kDraftShared));
  }
  if (!b.ok) {
    return std::nullopt;
  }
  return w;
}

}  // namespace gufo::models::gemma4
