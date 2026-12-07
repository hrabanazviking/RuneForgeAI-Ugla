#include "src/models/llama/gpu_forward.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <unordered_map>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip/kv_placement.hpp"
#include "src/families/llama/kernels/ops.hpp"
#include "src/families/llama/llama_config/rope_math.hpp"
#include "src/models/llama/routes.hpp"
#endif

namespace gufo::models::llama {

#if defined(ENGINE_ENABLE_HIP)
namespace {

struct DevTensor {
  void* dev = nullptr;
  std::size_t bytes = 0;
};

bool Ck(hipError_t e) { return e == hipSuccess; }

}  // namespace

struct LlamaGpuForward::Impl {
  const LlamaModelWeights& weights;
  std::uint32_t max_context;
  std::uint32_t length = 0;
  bool capture = false;
  std::map<const void*, DevTensor> uploaded;
  // Device scratch.
  float* k_cache = nullptr;
  float* v_cache = nullptr;
  float* deq_scratch = nullptr;
  float* x = nullptr;
  float* residual = nullptr;
  float* q = nullptr;
  float* k = nullptr;
  float* v = nullptr;
  float* attn = nullptr;
  float* gate = nullptr;
  float* up = nullptr;
  float* mid = nullptr;
  float* xb = nullptr;   // prefill batch hidden [max_batch][hidden]
  float* rb = nullptr;   // prefill batch residual
  float* qb = nullptr;
  float* kb = nullptr;
  float* vb = nullptr;
  float* ab = nullptr;
  float* gb = nullptr;
  float* ub = nullptr;
  float* mb = nullptr;
  float* last_hidden_dev = nullptr;
  float* logits_dev = nullptr;
  std::size_t max_batch = 0;
  std::vector<float> last_hidden;
  std::vector<std::vector<float>> layer_hiddens;

  explicit Impl(const LlamaModelWeights& w, std::uint32_t ctx)
      : weights(w), max_context(ctx) {}

  // F16-118: KV placement allocations (freed via hip::FreeKv).
  hip::KvAllocation k_alloc{};
  hip::KvAllocation v_alloc{};
  bool kv_placed = false;

  ~Impl() {
    for (auto& [_, e] : deq_cache) hipFree(e.dev);
    for (auto& [_, t] : uploaded) hipFree(t.dev);
    if (kv_placed) {
      (void)hip::FreeKv(k_alloc);
      (void)hip::FreeKv(v_alloc);
    } else {
      if (k_cache) hipFree(k_cache);
      if (v_cache) hipFree(v_cache);
    }
    for (float* p : {deq_scratch, x, residual, q, k, v,
                     attn, gate, up, mid, xb, rb, qb, kb, vb, ab, gb, ub, mb,
                     last_hidden_dev, logits_dev}) {
      if (p) hipFree(p);
    }
  }

  // F16-094: session-lifetime cache of fp32 weight expansions,
  // generalizing item 2's Qwen BF16-expansion cache pattern
  // (QwenGpuArena::Bf16WeightCacheAcquire) to the llama prefill
  // dequant fallback. GemmDeq otherwise re-dequantizes every weight
  // tensor on every chunk of every Prefill call: Prefill chunks at
  // max_batch and the serve runner feeds prompts as successive
  // Prefill calls, so a tensor's expansion -- a pure function of the
  // immutable uploaded bytes -- was recomputed chunk after chunk.
  // Keyed by the uploaded tensor's device pointer (+type+elements
  // guard; a mismatched key never aliases). Admission is bounded by
  // a byte budget (default min(free/2, 48 GiB) at construction;
  // GUFO_BF16_CACHE_MB overrides in MiB, 0 disables and restores the
  // exact scratch path). Over-budget tensors keep the scratch path.
  struct DeqEntry {
    float* dev = nullptr;
    std::size_t elems = 0;
    core::GgmlType type = core::GgmlType::kF32;
  };
  std::unordered_map<const void*, DeqEntry> deq_cache;
  std::size_t deq_cache_bytes = 0;
  std::size_t deq_cache_budget_bytes = 0;
  bool deq_cache_disabled = true;
  std::uint64_t deq_hits = 0;
  std::uint64_t deq_misses = 0;
  std::uint64_t deq_fallbacks = 0;

  void InitDeqCacheBudget() {
    std::size_t free_bytes = 0, total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      deq_cache_budget_bytes =
          std::min<std::size_t>(free_bytes / 2, 48ULL << 30);
    } else {
      (void)hipGetLastError();
      deq_cache_budget_bytes = 8ULL << 30;
    }
    if (const char* env = std::getenv("GUFO_BF16_CACHE_MB")) {
      char* end = nullptr;
      const unsigned long long mb = std::strtoull(env, &end, 10);
      if (end != env) deq_cache_budget_bytes = std::size_t(mb) << 20;
    }
    deq_cache_disabled = deq_cache_budget_bytes == 0;
  }

  const DevTensor* Upload(const LlamaTensorRef& ref) {
    const auto it = uploaded.find(ref.data);
    if (it != uploaded.end()) return &it->second;
    DevTensor t;
    t.bytes = ref.EncodedSizeBytes();
    if (t.bytes == 0 || hipMalloc(&t.dev, t.bytes) != hipSuccess) {
      return nullptr;
    }
    if (hipMemcpy(t.dev, ref.data, t.bytes, hipMemcpyHostToDevice) !=
        hipSuccess) {
      hipFree(t.dev);
      return nullptr;
    }
    const auto [pos, _] = uploaded.emplace(ref.data, t);
    return &pos->second;
  }

  bool Gemv(const LlamaTensorRef& ref, const float* xv, std::size_t rows,
            std::size_t cols, float* y) {
    const DevTensor* t = Upload(ref);
    return t && llama_hip::LaunchLlamaGemv(t->dev, ref.type, xv, rows, cols,
                                           y, nullptr);
  }

  // Prefill GEMM through the dequant fallback: dequantize the tensor
  // into the shared fp32 scratch, then dense GEMM. F16-094: the
  // expansion comes from the session cache when admitted (see
  // deq_cache above); a cached expansion is bit-identical to a fresh
  // dequant of the same immutable bytes, so the GEMM consumes
  // identical data and outputs are byte-identical.
  bool GemmDeq(const LlamaTensorRef& ref, const float* xv, std::size_t rows,
               std::size_t cols, std::size_t tokens, float* y) {
    const DevTensor* t = Upload(ref);
    if (!t) return false;
    const std::size_t elems = rows * cols;
    if (!deq_cache_disabled) {
      const auto it = deq_cache.find(t->dev);
      if (it != deq_cache.end()) {
        if (it->second.type == ref.type && it->second.elems == elems) {
          ++deq_hits;
          return llama_hip::LaunchLlamaDenseGemm(it->second.dev, xv, rows,
                                                  cols, tokens, y, nullptr);
        }
        ++deq_fallbacks;  // same pointer, different shape: never alias
      } else if (elems * sizeof(float) <=
                 deq_cache_budget_bytes - deq_cache_bytes) {
        float* buf = nullptr;
        if (hipMalloc(reinterpret_cast<void**>(&buf),
                      elems * sizeof(float)) == hipSuccess) {
          if (!llama_hip::LaunchLlamaDequantize(t->dev, ref.type, elems,
                                                buf, nullptr)) {
            hipFree(buf);
            return false;
          }
          deq_cache.emplace(t->dev, DeqEntry{buf, elems, ref.type});
          deq_cache_bytes += elems * sizeof(float);
          ++deq_misses;
          return llama_hip::LaunchLlamaDenseGemm(buf, xv, rows, cols,
                                                  tokens, y, nullptr);
        }
        ++deq_fallbacks;  // allocation failed: scratch path
      } else {
        ++deq_fallbacks;  // over budget: scratch path
      }
    }
    if (!llama_hip::LaunchLlamaDequantize(t->dev, ref.type, elems,
                                          deq_scratch, nullptr)) {
      return false;
    }
    return llama_hip::LaunchLlamaDenseGemm(deq_scratch, xv, rows, cols,
                                           tokens, y, nullptr);
  }
};

LlamaGpuForward::LlamaGpuForward(const LlamaModelWeights& weights,
                                 std::uint32_t max_context,
                                 std::string* error_msg) {
  const auto& cfg = weights.config;
  const std::uint32_t ctx =
      max_context == 0 ? cfg.context_length : max_context;
  auto impl = std::make_unique<Impl>(weights, ctx);
  impl->InitDeqCacheBudget();
  const std::size_t hidden = cfg.hidden_size;
  const std::size_t qw = static_cast<std::size_t>(cfg.num_attention_heads) *
                         cfg.head_dim;
  const std::size_t kvw = static_cast<std::size_t>(cfg.num_key_value_heads) *
                          cfg.head_dim;
  const std::size_t interm = cfg.intermediate_size;
  impl->max_batch = 4096;
  const std::size_t cache_elems = static_cast<std::size_t>(cfg.num_layers) *
                                  cfg.num_key_value_heads * ctx *
                                  cfg.head_dim;
  std::size_t max_tensor_elems = 0;
  for (const auto& layer : weights.layers) {
    for (const LlamaTensorRef* r :
         {&layer.attn_q, &layer.attn_k, &layer.attn_v, &layer.attn_output,
          &layer.ffn_gate, &layer.ffn_up, &layer.ffn_down}) {
      max_tensor_elems = std::max(max_tensor_elems, r->num_elements);
    }
  }
  auto alloc = [](float** p, std::size_t n) {
    return hipMalloc(reinterpret_cast<void**>(p), n * sizeof(float)) ==
           hipSuccess;
  };
  // F16-118: the K/V caches take the selected KV placement
  // (GUFO_KV_PLACEMENT; default device -- the measured winner,
  // KV_PLACEMENT.md); every other buffer keeps plain hipMalloc.
  // Placement only: same element counts, layout and numerics.
  hip::KvAllocation k_alloc, v_alloc;
  const bool kv_ok =
      hip::AllocateKv(cache_elems * sizeof(float),
                      hip::KvPlacementFromEnv(), &k_alloc) == hipSuccess &&
      hip::AllocateKv(cache_elems * sizeof(float),
                      hip::KvPlacementFromEnv(), &v_alloc) == hipSuccess;
  if (kv_ok) {
    impl->k_alloc = k_alloc;
    impl->v_alloc = v_alloc;
    impl->kv_placed = true;
    impl->k_cache = static_cast<float*>(k_alloc.device);
    impl->v_cache = static_cast<float*>(v_alloc.device);
  }
  const bool ok =
      kv_ok &&
      alloc(&impl->deq_scratch, max_tensor_elems) && alloc(&impl->x, hidden) &&
      alloc(&impl->residual, hidden) && alloc(&impl->q, qw) &&
      alloc(&impl->k, kvw) && alloc(&impl->v, kvw) && alloc(&impl->attn, qw) &&
      alloc(&impl->gate, interm) && alloc(&impl->up, interm) &&
      alloc(&impl->mid, interm) &&
      alloc(&impl->xb, impl->max_batch * hidden) &&
      alloc(&impl->rb, impl->max_batch * hidden) &&
      alloc(&impl->qb, impl->max_batch * qw) &&
      alloc(&impl->kb, impl->max_batch * kvw) &&
      alloc(&impl->vb, impl->max_batch * kvw) &&
      alloc(&impl->ab, impl->max_batch * qw) &&
      alloc(&impl->gb, impl->max_batch * interm) &&
      alloc(&impl->ub, impl->max_batch * interm) &&
      alloc(&impl->mb, impl->max_batch * interm) &&
      alloc(&impl->last_hidden_dev, hidden) &&
      alloc(&impl->logits_dev, cfg.vocab_size);
  // Upload every tensor once (packed); failure names the surface.
  bool uploads_ok = ok;
  if (uploads_ok) {
    uploads_ok = impl->Upload(weights.token_embd) &&
                 impl->Upload(weights.output_norm) &&
                 impl->Upload(weights.output);
    for (const auto& layer : weights.layers) {
      uploads_ok = uploads_ok && impl->Upload(layer.attn_norm) &&
                   impl->Upload(layer.ffn_norm) &&
                   impl->Upload(layer.attn_q) && impl->Upload(layer.attn_k) &&
                   impl->Upload(layer.attn_v) &&
                   impl->Upload(layer.attn_output) &&
                   impl->Upload(layer.ffn_gate) && impl->Upload(layer.ffn_up) &&
                   impl->Upload(layer.ffn_down);
    }
  }
  if (!uploads_ok) {
    if (error_msg)
      *error_msg = "llama gpu forward: device allocation/upload failed";
    return;
  }
  impl->last_hidden.assign(hidden, 0.0F);
  impl->layer_hiddens.assign(cfg.num_layers, std::vector<float>(hidden, 0.0F));
  impl_ = std::move(impl);
}

LlamaGpuForward::~LlamaGpuForward() = default;
std::uint32_t LlamaGpuForward::Length() const noexcept {
  return impl_ ? impl_->length : 0;
}
void LlamaGpuForward::Reset() noexcept {
  if (impl_) impl_->length = 0;
}
void LlamaGpuForward::SetCaptureLayers(bool on) noexcept {
  if (impl_) impl_->capture = on;
}
std::span<const float> LlamaGpuForward::LastHidden() const noexcept {
  return impl_ ? std::span<const float>(impl_->last_hidden)
               : std::span<const float>{};
}
const std::vector<std::vector<float>>& LlamaGpuForward::LayerHiddens()
    const noexcept {
  static const std::vector<std::vector<float>> kEmpty;
  return impl_ ? impl_->layer_hiddens : kEmpty;
}

LlamaGpuForward::DequantCacheStats LlamaGpuForward::GetDequantCacheStats()
    const noexcept {
  DequantCacheStats st;
  if (!impl_) return st;
  st.hits = impl_->deq_hits;
  st.misses = impl_->deq_misses;
  st.fallbacks = impl_->deq_fallbacks;
  st.entries = impl_->deq_cache.size();
  st.bytes = impl_->deq_cache_bytes;
  return st;
}

std::size_t LlamaGpuForward::KvRowBytes() const noexcept {
  if (!impl_) return 0;
  const auto& cfg = impl_->weights.config;
  return static_cast<std::size_t>(cfg.num_layers) *
         cfg.num_key_value_heads * cfg.head_dim * 2 * sizeof(float);
}

bool LlamaGpuForward::CopyKvRowsOut(std::uint32_t first, std::uint32_t end,
                                    std::byte* dst) const {
  if (!impl_ || dst == nullptr || first > end || end > impl_->length)
    return false;
  Impl& im = *impl_;
  const auto& cfg = im.weights.config;
  const std::size_t seg = static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
  const std::size_t span_floats =
      static_cast<std::size_t>(end - first) * cfg.head_dim;
  std::byte* out = dst;
  // Walk the transfer layout (token, layer, K|V, kv_head) but copy
  // each (layer, kv_head) segment's whole position range in ONE
  // device->host transfer into a staging row, then scatter it into
  // the per-token layout on the host: 2*layers*kv_heads transfers
  // per call, independent of the range length.
  std::vector<float> staging(span_floats);
  for (std::uint32_t li = 0; li < cfg.num_layers; ++li) {
    const std::size_t layer_cache = static_cast<std::size_t>(
        cfg.num_key_value_heads) * im.max_context * cfg.head_dim;
    for (int kv = 0; kv < 2; ++kv) {
      const float* cache = (kv == 0 ? im.k_cache : im.v_cache) +
                           static_cast<std::size_t>(li) * layer_cache;
      for (std::uint32_t h = 0; h < cfg.num_key_value_heads; ++h) {
        const float* src = cache +
                           static_cast<std::size_t>(h) * im.max_context *
                               cfg.head_dim +
                           static_cast<std::size_t>(first) * cfg.head_dim;
        if (hipMemcpy(staging.data(), src, span_floats * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess)
          return false;
        for (std::uint32_t i = 0; i < end - first; ++i) {
          std::byte* at = out +
              (static_cast<std::size_t>(i) * cfg.num_layers * 2 +
               static_cast<std::size_t>(li) * 2 + kv) *
                  static_cast<std::size_t>(cfg.num_key_value_heads) * seg +
              static_cast<std::size_t>(h) * seg;
          std::memcpy(at, &staging[static_cast<std::size_t>(i) * cfg.head_dim],
                      seg);
        }
      }
    }
  }
  return true;
}

bool LlamaGpuForward::CopyKvRowsIn(std::uint32_t first, std::uint32_t end,
                                   const std::byte* src) {
  if (!impl_ || src == nullptr || first > end || end > impl_->max_context)
    return false;
  Impl& im = *impl_;
  const auto& cfg = im.weights.config;
  const std::size_t seg = static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
  const std::size_t span_floats =
      static_cast<std::size_t>(end - first) * cfg.head_dim;
  std::vector<float> staging(span_floats);
  for (std::uint32_t li = 0; li < cfg.num_layers; ++li) {
    const std::size_t layer_cache = static_cast<std::size_t>(
        cfg.num_key_value_heads) * im.max_context * cfg.head_dim;
    for (int kv = 0; kv < 2; ++kv) {
      float* cache = (kv == 0 ? im.k_cache : im.v_cache) +
                     static_cast<std::size_t>(li) * layer_cache;
      for (std::uint32_t h = 0; h < cfg.num_key_value_heads; ++h) {
        for (std::uint32_t i = 0; i < end - first; ++i) {
          const std::byte* at = src +
              (static_cast<std::size_t>(i) * cfg.num_layers * 2 +
               static_cast<std::size_t>(li) * 2 + kv) *
                  static_cast<std::size_t>(cfg.num_key_value_heads) * seg +
              static_cast<std::size_t>(h) * seg;
          std::memcpy(&staging[static_cast<std::size_t>(i) * cfg.head_dim], at,
                      seg);
        }
        float* dst = cache +
                     static_cast<std::size_t>(h) * im.max_context *
                         cfg.head_dim +
                     static_cast<std::size_t>(first) * cfg.head_dim;
        if (hipMemcpy(dst, staging.data(), span_floats * sizeof(float),
                      hipMemcpyHostToDevice) != hipSuccess)
          return false;
      }
    }
  }
  return true;
}

void LlamaGpuForward::SetLength(std::uint32_t length) noexcept {
  if (impl_) impl_->length = length;
}

namespace {
// M1: one rope surface for both forwards' call sites -- plain RoPE
// for unscaled files (freq_scale 1 / ext 0 / attn 1 reduces to the
// F3 kernel exactly), ggml YaRN for scaled files, and the
// attention-temperature post-scale on Q only. Parameters come from
// LlamaRopeMath (file facts via LlamaConfig, rule M-1).
bool LaunchRopeScaled(float* vecs, std::uint32_t vectors,
                      const LlamaConfig& cfg, std::uint32_t pos, bool is_q) {
  const LlamaRopeMath math = LlamaRopeMath::FromConfig(cfg);
  return llama_hip::LaunchLlamaRopeInterleavedScaled(
      vecs, vectors, cfg.head_dim, cfg.rotary_dim, pos, cfg.rope_theta,
      static_cast<float>(math.freq_scale), static_cast<float>(math.ext_factor),
      static_cast<float>(math.attn_factor), static_cast<float>(math.corr_low),
      static_cast<float>(math.corr_high),
      is_q ? math.AttnTempScale(pos) : 1.0F, nullptr);
}
bool Fail(std::string* e, const std::string& m) {
  if (e) *e = m;
  return false;
}
}  // namespace

bool LlamaGpuForward::DecodeStep(std::uint32_t token,
                                 std::span<float> logits_out,
                                 std::string* error_msg) {
  if (!impl_) return Fail(error_msg, "llama gpu forward: not initialized");
  Impl& im = *impl_;
  const auto& cfg = im.weights.config;
  const std::size_t hidden = cfg.hidden_size;
  const std::size_t qw = static_cast<std::size_t>(cfg.num_attention_heads) *
                         cfg.head_dim;
  const std::size_t kvw = static_cast<std::size_t>(cfg.num_key_value_heads) *
                          cfg.head_dim;
  const std::uint32_t pos = im.length;
  if (pos >= im.max_context)
    return Fail(error_msg, "llama gpu forward: position beyond context");
  const DevTensor* embd = im.Upload(im.weights.token_embd);
  bool ok = embd && llama_hip::LaunchLlamaEmbedRow(
                        embd->dev, im.weights.token_embd.type, token, hidden,
                        im.x, nullptr);
  const std::size_t layer_cache =
      static_cast<std::size_t>(cfg.num_key_value_heads) * im.max_context *
      cfg.head_dim;
  for (std::uint32_t li = 0; ok && li < cfg.num_layers; ++li) {
    const auto& layer = im.weights.layers[li];
    const DevTensor* an = im.Upload(layer.attn_norm);
    const DevTensor* fn = im.Upload(layer.ffn_norm);
    float* kc = im.k_cache + li * layer_cache;
    float* vc = im.v_cache + li * layer_cache;
    ok = an && fn &&
         Ck(hipMemcpy(im.residual, im.x, hidden * sizeof(float),
                      hipMemcpyDeviceToDevice)) &&
         llama_hip::LaunchLlamaRmsNormRows(
             im.x, static_cast<const float*>(an->dev), cfg.rms_norm_epsilon,
             hidden, 1, im.x, nullptr) &&
         im.Gemv(layer.attn_q, im.x, qw, hidden, im.q) &&
         im.Gemv(layer.attn_k, im.x, kvw, hidden, im.k) &&
         im.Gemv(layer.attn_v, im.x, kvw, hidden, im.v) &&
         LaunchRopeScaled(im.q, cfg.num_attention_heads, cfg, pos, true) &&
         LaunchRopeScaled(im.k, cfg.num_key_value_heads, cfg, pos, false) &&
         llama_hip::LaunchLlamaStoreKv(im.k, im.v, kc, vc,
                                       cfg.num_key_value_heads, cfg.head_dim,
                                       pos, 1, im.max_context, nullptr) &&
         llama_hip::LaunchLlamaAttention(im.q, kc, vc,
                                         cfg.num_attention_heads,
                                         cfg.num_key_value_heads,
                                         cfg.head_dim, pos, im.max_context,
                                         im.attn, nullptr) &&
         im.Gemv(layer.attn_output, im.attn, hidden, qw, im.x) &&
         llama_hip::LaunchLlamaAddInPlace(im.x, im.residual, hidden, nullptr) &&
         Ck(hipMemcpy(im.residual, im.x, hidden * sizeof(float),
                      hipMemcpyDeviceToDevice)) &&
         llama_hip::LaunchLlamaRmsNormRows(
             im.x, static_cast<const float*>(fn->dev), cfg.rms_norm_epsilon,
             hidden, 1, im.x, nullptr) &&
         im.Gemv(layer.ffn_gate, im.x, cfg.intermediate_size, hidden, im.gate) &&
         im.Gemv(layer.ffn_up, im.x, cfg.intermediate_size, hidden, im.up) &&
         llama_hip::LaunchLlamaSiluMul(im.gate, im.up, cfg.intermediate_size,
                                       im.mid, nullptr) &&
         im.Gemv(layer.ffn_down, im.mid, hidden, cfg.intermediate_size, im.x) &&
         llama_hip::LaunchLlamaAddInPlace(im.x, im.residual, hidden, nullptr);
    if (ok && im.capture) {
      ok = Ck(hipMemcpy(im.layer_hiddens[li].data(), im.x,
                        hidden * sizeof(float), hipMemcpyDeviceToHost));
    }
  }
  if (!ok) return Fail(error_msg, "llama gpu forward: decode kernel failed");
  const DevTensor* on = im.Upload(im.weights.output_norm);
  ok = on && llama_hip::LaunchLlamaRmsNormRows(
                 im.x, static_cast<const float*>(on->dev),
                 cfg.rms_norm_epsilon, hidden, 1, im.last_hidden_dev, nullptr) &&
       Ck(hipMemcpy(im.last_hidden.data(), im.last_hidden_dev,
                    hidden * sizeof(float), hipMemcpyDeviceToHost));
  if (!ok) return Fail(error_msg, "llama gpu forward: output norm failed");
  if (!logits_out.empty()) {
    if (!im.Gemv(im.weights.output, im.last_hidden_dev, cfg.vocab_size,
                 hidden, im.logits_dev) ||
        !Ck(hipMemcpy(logits_out.data(), im.logits_dev,
                      cfg.vocab_size * sizeof(float),
                      hipMemcpyDeviceToHost))) {
      return Fail(error_msg, "llama gpu forward: output head failed");
    }
  }
  ++im.length;
  return true;
}

bool LlamaGpuForward::Prefill(std::span<const std::uint32_t> tokens,
                              std::span<float> logits_out,
                              std::string* error_msg) {
  if (!impl_) return Fail(error_msg, "llama gpu forward: not initialized");
  Impl& im = *impl_;
  const auto& cfg = im.weights.config;
  const std::size_t hidden = cfg.hidden_size;
  const std::size_t qw = static_cast<std::size_t>(cfg.num_attention_heads) *
                         cfg.head_dim;
  const std::size_t kvw = static_cast<std::size_t>(cfg.num_key_value_heads) *
                          cfg.head_dim;
  const std::size_t interm = cfg.intermediate_size;
  const std::uint32_t start = im.length;
  const auto total = static_cast<std::uint32_t>(tokens.size());
  if (tokens.empty()) return Fail(error_msg, "llama gpu forward: empty prefill");
  if (start + total > im.max_context)
    return Fail(error_msg, "llama gpu forward: prefill beyond context");
  // Chunked at max_batch.
  std::uint32_t last_chunk_count = 0;
  for (std::uint32_t chunk0 = 0; chunk0 < total;) {
    const std::uint32_t tcount =
        std::min<std::uint32_t>(static_cast<std::uint32_t>(im.max_batch),
                                total - chunk0);
    const std::uint32_t pos0 = start + chunk0;
    const DevTensor* embd = im.Upload(im.weights.token_embd);
    bool ok = embd != nullptr;
    for (std::uint32_t t = 0; ok && t < tcount; ++t) {
      ok = llama_hip::LaunchLlamaEmbedRow(
          embd->dev, im.weights.token_embd.type, tokens[chunk0 + t], hidden,
          im.xb + t * hidden, nullptr);
    }
    const std::size_t layer_cache =
        static_cast<std::size_t>(cfg.num_key_value_heads) * im.max_context *
        cfg.head_dim;
    for (std::uint32_t li = 0; ok && li < cfg.num_layers; ++li) {
      const auto& layer = im.weights.layers[li];
      const DevTensor* an = im.Upload(layer.attn_norm);
      const DevTensor* fn = im.Upload(layer.ffn_norm);
      float* kc = im.k_cache + li * layer_cache;
      float* vc = im.v_cache + li * layer_cache;
      ok = an && fn &&
           Ck(hipMemcpy(im.rb, im.xb, tcount * hidden * sizeof(float),
                        hipMemcpyDeviceToDevice)) &&
           llama_hip::LaunchLlamaRmsNormRows(
               im.xb, static_cast<const float*>(an->dev),
               cfg.rms_norm_epsilon, hidden, tcount, im.xb, nullptr) &&
           im.GemmDeq(layer.attn_q, im.xb, qw, hidden, tcount, im.qb) &&
           im.GemmDeq(layer.attn_k, im.xb, kvw, hidden, tcount, im.kb) &&
           im.GemmDeq(layer.attn_v, im.xb, kvw, hidden, tcount, im.vb);
      for (std::uint32_t t = 0; ok && t < tcount; ++t) {
        ok = LaunchRopeScaled(im.qb + t * qw, cfg.num_attention_heads, cfg,
                              pos0 + t, true) &&
             LaunchRopeScaled(im.kb + t * kvw, cfg.num_key_value_heads, cfg,
                              pos0 + t, false);
      }
      ok = ok &&
           llama_hip::LaunchLlamaStoreKv(im.kb, im.vb, kc, vc,
                                         cfg.num_key_value_heads,
                                         cfg.head_dim, pos0, tcount,
                                         im.max_context, nullptr);
      // F16-092: head_dim 128 GQA shapes take the group-batched road
      // first (each KV tile loaded once per group; every K/V row of
      // the chunk is already stored above). A decline falls through
      // to F16-091's batched road (head_dim {64, 96}), then to the
      // per-token loop below, unchanged.
      bool attn_ok =
          ok && llama_hip::LaunchLlamaPrefillGqaAttention(
                    im.qb, kc, vc, cfg.num_attention_heads,
                    cfg.num_key_value_heads, cfg.head_dim, pos0, tcount,
                    im.max_context, im.ab, nullptr);
      if (ok && !attn_ok) {
        attn_ok = llama_hip::LaunchLlamaPrefillAttention(
            im.qb, kc, vc, cfg.num_attention_heads,
            cfg.num_key_value_heads, cfg.head_dim, pos0, tcount,
            im.max_context, im.ab, nullptr);
      }
      if (ok && !attn_ok) {
        attn_ok = true;
        for (std::uint32_t t = 0; t < tcount; ++t) {
          attn_ok = llama_hip::LaunchLlamaAttention(
              im.qb + t * qw, kc, vc, cfg.num_attention_heads,
              cfg.num_key_value_heads, cfg.head_dim, pos0 + t,
              im.max_context, im.ab + t * qw, nullptr);
          if (!attn_ok) break;
        }
      }
      ok = ok && attn_ok;
      ok = ok &&
           im.GemmDeq(layer.attn_output, im.ab, hidden, qw, tcount, im.xb) &&
           llama_hip::LaunchLlamaAddInPlace(im.xb, im.rb,
                                            tcount * hidden, nullptr) &&
           Ck(hipMemcpy(im.rb, im.xb, tcount * hidden * sizeof(float),
                        hipMemcpyDeviceToDevice)) &&
           llama_hip::LaunchLlamaRmsNormRows(
               im.xb, static_cast<const float*>(fn->dev),
               cfg.rms_norm_epsilon, hidden, tcount, im.xb, nullptr) &&
           im.GemmDeq(layer.ffn_gate, im.xb, interm, hidden, tcount, im.gb) &&
           im.GemmDeq(layer.ffn_up, im.xb, interm, hidden, tcount, im.ub) &&
           llama_hip::LaunchLlamaSiluMul(im.gb, im.ub, tcount * interm,
                                         im.mb, nullptr) &&
           im.GemmDeq(layer.ffn_down, im.mb, hidden, interm, tcount, im.xb) &&
           llama_hip::LaunchLlamaAddInPlace(im.xb, im.rb, tcount * hidden,
                                            nullptr);
      if (ok && im.capture && chunk0 + tcount == total) {
        ok = Ck(hipMemcpy(im.layer_hiddens[li].data(),
                          im.xb + (tcount - 1) * hidden,
                          hidden * sizeof(float), hipMemcpyDeviceToHost));
      }
    }
    if (!ok)
      return Fail(error_msg, "llama gpu forward: prefill kernel failed");
    last_chunk_count = tcount;
    chunk0 += tcount;
  }
  const DevTensor* on = im.Upload(im.weights.output_norm);
  const bool ok =
      on && llama_hip::LaunchLlamaRmsNormRows(
                im.xb + (last_chunk_count - 1) * hidden,
                static_cast<const float*>(on->dev), cfg.rms_norm_epsilon,
                hidden, 1, im.last_hidden_dev, nullptr) &&
      Ck(hipMemcpy(im.last_hidden.data(), im.last_hidden_dev,
                   hidden * sizeof(float), hipMemcpyDeviceToHost));
  if (!ok) return Fail(error_msg, "llama gpu forward: output norm failed");
  if (!logits_out.empty()) {
    if (!im.Gemv(im.weights.output, im.last_hidden_dev, cfg.vocab_size,
                 hidden, im.logits_dev) ||
        !Ck(hipMemcpy(logits_out.data(), im.logits_dev,
                      cfg.vocab_size * sizeof(float),
                      hipMemcpyDeviceToHost))) {
      return Fail(error_msg, "llama gpu forward: output head failed");
    }
  }
  im.length += total;
  return true;
}

#else  // !ENGINE_ENABLE_HIP

struct LlamaGpuForward::Impl {};
LlamaGpuForward::LlamaGpuForward(const LlamaModelWeights&, std::uint32_t,
                                 std::string* error_msg) {
  if (error_msg)
    *error_msg = "llama gpu forward: HIP is not compiled into this build";
}
LlamaGpuForward::~LlamaGpuForward() = default;
std::uint32_t LlamaGpuForward::Length() const noexcept { return 0; }
void LlamaGpuForward::Reset() noexcept {}
void LlamaGpuForward::SetCaptureLayers(bool) noexcept {}
std::span<const float> LlamaGpuForward::LastHidden() const noexcept {
  return {};
}
const std::vector<std::vector<float>>& LlamaGpuForward::LayerHiddens()
    const noexcept {
  static const std::vector<std::vector<float>> kEmpty;
  return kEmpty;
}
LlamaGpuForward::DequantCacheStats LlamaGpuForward::GetDequantCacheStats()
    const noexcept {
  return {};
}
std::size_t LlamaGpuForward::KvRowBytes() const noexcept { return 0; }
bool LlamaGpuForward::CopyKvRowsOut(std::uint32_t, std::uint32_t,
                                    std::byte*) const {
  return false;
}
bool LlamaGpuForward::CopyKvRowsIn(std::uint32_t, std::uint32_t,
                                   const std::byte*) {
  return false;
}
void LlamaGpuForward::SetLength(std::uint32_t) noexcept {}
bool LlamaGpuForward::Prefill(std::span<const std::uint32_t>, std::span<float>,
                              std::string* error_msg) {
  if (error_msg)
    *error_msg = "llama gpu forward: HIP is not compiled into this build";
  return false;
}
bool LlamaGpuForward::DecodeStep(std::uint32_t, std::span<float>,
                                 std::string* error_msg) {
  if (error_msg)
    *error_msg = "llama gpu forward: HIP is not compiled into this build";
  return false;
}

#endif  // ENGINE_ENABLE_HIP

}  // namespace gufo::models::llama
