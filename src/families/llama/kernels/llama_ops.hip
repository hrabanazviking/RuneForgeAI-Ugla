// Llama-family HIP kernels (slice F4): decode GEMV over the family's
// own Sub16 decoders, dequantize (element parity surface + prefill
// fallback), dense GEMM, RMS norm, interleaved RoPE, head_dim-64
// attention, SwiGLU epilogue pieces. All arithmetic mirrors the CPU
// forward (forward.cpp) so the GPU surface grades against it.

#include "src/families/llama/kernels/ops.hpp"

#include <cmath>

#include "src/families/llama/hip_common/quant_ops.hpp"

namespace gufo::llama_hip {
namespace {

__device__ inline float DecodeElement(core::GgmlType type, const void* base,
                                      std::size_t index) noexcept {
  if (type == core::GgmlType::kF32) {
    return static_cast<const float*>(base)[index];
  }
  return QuantBlockElement(type, base, index);
}

__global__ void DequantizeKernel(const void* __restrict__ src,
                                 core::GgmlType type, std::size_t n,
                                 float* __restrict__ dst) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (i < n) dst[i] = DecodeElement(type, src, i);
}

__global__ void GemvQuantKernel(const void* __restrict__ w,
                                core::GgmlType type,
                                const float* __restrict__ x, std::size_t k,
                                float* __restrict__ y) {
  const std::size_t row = blockIdx.x;
  const float v = QuantWarpBlockDot<float>(type, w, row, x, k, threadIdx.x,
                                           0, 1);
  if (threadIdx.x == 0) y[row] = v;
}

__global__ void GemvF32Kernel(const float* __restrict__ w,
                              const float* __restrict__ x, std::size_t k,
                              float* __restrict__ y) {
  const std::size_t row = blockIdx.x;
  float sum = 0.0F;
  const float* wr = w + row * k;
  for (std::size_t i = threadIdx.x; i < k; i += blockDim.x) {
    sum += wr[i] * x[i];
  }
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
  if (threadIdx.x == 0) y[row] = sum;
}

// Tiled dense GEMM (16x16 output tiles, K in 16-chunks through shared
// memory): W tile rows are loaded once per token-tile instead of once
// per token -- the naive per-thread form re-read the whole matrix per
// token (~137 TB of traffic at T=2048 on the FFN, measured as a
// multi-minute pp2048; this tiling is the fix).
__global__ void DenseGemmKernel(const float* __restrict__ w,
                                const float* __restrict__ x, std::size_t rows,
                                std::size_t k, std::size_t tokens,
                                float* __restrict__ y) {
  __shared__ float wt[16][17];
  __shared__ float xt[16][17];
  const std::size_t r = blockIdx.x * 16 + threadIdx.x;
  const std::size_t t = blockIdx.y * 16 + threadIdx.y;
  float sum = 0.0F;
  for (std::size_t k0 = 0; k0 < k; k0 += 16) {
    const std::size_t kr = blockIdx.x * 16 + threadIdx.y;
    wt[threadIdx.y][threadIdx.x] =
        (kr < rows && k0 + threadIdx.x < k)
            ? w[kr * k + k0 + threadIdx.x]
            : 0.0F;
    const std::size_t kt = blockIdx.y * 16 + threadIdx.y;
    xt[threadIdx.y][threadIdx.x] =
        (kt < tokens && k0 + threadIdx.x < k)
            ? x[kt * k + k0 + threadIdx.x]
            : 0.0F;
    __syncthreads();
    for (int j = 0; j < 16; ++j) sum += wt[threadIdx.x][j] * xt[threadIdx.y][j];
    __syncthreads();
  }
  if (r < rows && t < tokens) y[t * rows + r] = sum;
}

__global__ void RmsNormKernel(const float* __restrict__ x,
                              const float* __restrict__ w, float eps,
                              std::size_t n, float* __restrict__ out) {
  __shared__ float red[32];
  float ss = 0.0F;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0F;
    const int warps = static_cast<int>((blockDim.x + 31) / 32);
    for (int i = 0; i < warps; ++i) total += red[i];
    red[0] = rsqrtf(total / static_cast<float>(n) + eps);
  }
  __syncthreads();
  const float scale = red[0];
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    out[i] = x[i] * scale * w[i];
  }
}

__global__ void RmsNormRowsKernel(const float* __restrict__ x,
                                   const float* __restrict__ w, float eps,
                                   std::size_t n, float* __restrict__ out) {
  const float* xr = x + static_cast<std::size_t>(blockIdx.x) * n;
  float* outr = out + static_cast<std::size_t>(blockIdx.x) * n;
  __shared__ float red[32];
  float ss = 0.0F;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0F;
    const int warps = static_cast<int>((blockDim.x + 31) / 32);
    for (int i = 0; i < warps; ++i) total += red[i];
    red[0] = rsqrtf(total / static_cast<float>(n) + eps);
  }
  __syncthreads();
  const float scale = red[0];
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    outr[i] = xr[i] * scale * w[i];
  }
}

__global__ void StoreKvKernel(const float* __restrict__ k_src,
                              const float* __restrict__ v_src,
                              float* __restrict__ k_cache,
                              float* __restrict__ v_cache,
                              std::uint32_t num_kv_heads,
                              std::uint32_t head_dim, std::uint32_t pos0,
                              std::uint32_t max_context) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t kv_width = num_kv_heads * head_dim;
  const std::uint32_t t = idx / kv_width;
  const std::uint32_t within = idx % kv_width;
  const std::uint32_t h = within / head_dim;
  const std::uint32_t d = within % head_dim;
  const std::size_t dst =
      (static_cast<std::size_t>(h) * max_context + (pos0 + t)) * head_dim + d;
  k_cache[dst] = k_src[idx];
  v_cache[dst] = v_src[idx];
}

__global__ void RopeKernel(float* __restrict__ vecs, std::uint32_t head_dim,
                           std::uint32_t rotary_dim, std::uint32_t pos,
                           float theta) {
  const std::size_t vec = blockIdx.x;
  float* v = vecs + vec * head_dim;
  const std::uint32_t half = rotary_dim / 2;
  for (std::uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
    const float freq = powf(theta, -2.0F * static_cast<float>(i) /
                                       static_cast<float>(rotary_dim));
    const float ang = static_cast<float>(pos) * freq;
    const float c = cosf(ang);
    const float sn = sinf(ang);
    const float x0 = v[2 * i];
    const float x1 = v[2 * i + 1];
    v[2 * i] = x0 * c - x1 * sn;
    v[2 * i + 1] = x1 * c + x0 * sn;
  }
}

__global__ void RopeYarnKernel(float* __restrict__ vecs,
                               std::uint32_t head_dim,
                               std::uint32_t rotary_dim, std::uint32_t pos,
                               float theta, float freq_scale,
                               float ext_factor, float attn_factor,
                               float corr_low, float corr_high,
                               float post_scale) {
  const std::size_t vec = blockIdx.x;
  float* v = vecs + vec * head_dim;
  const std::uint32_t half = rotary_dim / 2;
  // ggml rope_yarn: mscale = attn_factor, corrected for interpolation
  // when ext_factor != 0 (1 + 0.1 * log(1/freq_scale)).
  float mscale = attn_factor;
  if (ext_factor != 0.0F) mscale *= 1.0F + 0.1F * logf(1.0F / freq_scale);
  for (std::uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
    const float freq = powf(theta, -2.0F * static_cast<float>(i) /
                                       static_cast<float>(rotary_dim));
    const float theta_extrap = static_cast<float>(pos) * freq;
    float ang = theta_extrap;
    if (ext_factor != 0.0F) {
      const float theta_interp = freq_scale * theta_extrap;
      const float y = (static_cast<float>(i) - corr_low) /
                      fmaxf(0.001F, corr_high - corr_low);
      const float ramp_mix = (1.0F - fminf(1.0F, fmaxf(0.0F, y))) * ext_factor;
      ang = theta_interp * (1.0F - ramp_mix) + theta_extrap * ramp_mix;
    }
    const float c = cosf(ang) * mscale * post_scale;
    const float sn = sinf(ang) * mscale * post_scale;
    const float x0 = v[2 * i];
    const float x1 = v[2 * i + 1];
    v[2 * i] = x0 * c - x1 * sn;
    v[2 * i + 1] = x1 * c + x0 * sn;
  }
}

// One block per query head; two-pass over t in [0, pos] with the score
// row in shared memory (max_context <= 8192 by config contract).
template <std::uint32_t kHeadDim>
__global__ void AttentionKernel(const float* __restrict__ q,
                                const float* __restrict__ k_cache,
                                const float* __restrict__ v_cache,
                                std::uint32_t num_kv_heads,
                                std::uint32_t group, std::uint32_t pos,
                                std::uint32_t max_context,
                                std::uint32_t head_dim_rt,
                                float* __restrict__ out) {
  extern __shared__ float scores[];
  const std::uint32_t kDim = (kHeadDim == 0) ? head_dim_rt : kHeadDim;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kvh = h / group;
  const float* qh = q + static_cast<std::size_t>(h) * kDim;
  const float scale = rsqrtf(static_cast<float>(kDim));
  const std::size_t cache_stride =
      static_cast<std::size_t>(max_context) * kDim;
  const float* kb = k_cache + static_cast<std::size_t>(kvh) * cache_stride;
  float mx = -INFINITY;
  for (std::uint32_t t = threadIdx.x; t <= pos; t += blockDim.x) {
    const float* kt = kb + static_cast<std::size_t>(t) * kDim;
    float dot = 0.0F;
    for (std::uint32_t d = 0; d < kDim; ++d) dot += qh[d] * kt[d];
    scores[t] = dot * scale;
  }
  __syncthreads();
  // M1 length-leg fix: the softmax pass must be single-writer. The
  // original code let every thread rewrite scores[t] in place while
  // other threads were still reading raw scores for the max and the
  // denominator -- a race that stays hidden at short positions (all
  // warps march in near-lockstep) and corrupts the distribution as
  // pos grows (found by the Ministral length bisect: exact to pos 63,
  // ~4e-2 error by pos 127). One thread runs the serial pass (the
  // cost was already paid redundantly by every thread), publishes
  // the denominator through shared memory, and a barrier orders the
  // exponentiated scores before the V pass reads them.
  if (threadIdx.x == 0) {
    for (std::uint32_t t = 0; t <= pos; ++t) mx = fmaxf(mx, scores[t]);
    for (std::uint32_t t = 0; t <= pos; ++t) {
      scores[t] = expf(scores[t] - mx);
    }
  }
  __syncthreads();
  // No extra shared memory for the denominator (the score row alone
  // fills the 64 KiB LDS budget at max_context 16384): every thread
  // re-sums the exponentiated scores read-only, as the original code
  // already did redundantly.
  float denom = 0.0F;
  for (std::uint32_t t = 0; t <= pos; ++t) denom += scores[t];
  const float* vb = v_cache + static_cast<std::size_t>(kvh) * cache_stride;
  float* oh = out + static_cast<std::size_t>(h) * kDim;
  for (std::uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    float acc = 0.0F;
    for (std::uint32_t t = 0; t <= pos; ++t) {
      acc += (scores[t] / denom) *
             vb[static_cast<std::size_t>(t) * kDim + d];
    }
    oh[d] = acc;
  }
}

__global__ void SiluMulKernel(const float* __restrict__ gate,
                              const float* __restrict__ up, std::size_t n,
                              float* __restrict__ out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0F + expf(-g))) * up[i];
  }
}

__global__ void AddKernel(float* __restrict__ a, const float* __restrict__ b,
                          std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (i < n) a[i] += b[i];
}

__global__ void EmbedRowKernel(const void* __restrict__ embd,
                               core::GgmlType type, std::uint32_t token,
                               std::size_t hidden, float* __restrict__ out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (i < hidden) {
    out[i] = DecodeElement(type, embd,
                           static_cast<std::size_t>(token) * hidden + i);
  }
}

bool Ok(hipError_t e) { return e == hipSuccess; }

// Host-side mirror of the device admission predicate (IsSub16DecodedQuant
// is __device__-only): the F4 GPU route set.
bool HostHasGpuRoute(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kF32:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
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

}  // namespace

bool LaunchLlamaDequantize(const void* src, core::GgmlType type,
                           std::size_t num_elements, float* dst,
                           hipStream_t stream) {
  if (!HostHasGpuRoute(type)) return false;
  const std::size_t threads = 256;
  const std::size_t blocks = (num_elements + threads - 1) / threads;
  DequantizeKernel<<<static_cast<unsigned int>(blocks),
                     static_cast<unsigned int>(threads), 0, stream>>>(
      src, type, num_elements, dst);
  return Ok(hipGetLastError());
}

bool LaunchLlamaGemv(const void* w, core::GgmlType type, const float* x,
                     std::size_t rows, std::size_t k, float* y,
                     hipStream_t stream) {
  if (type == core::GgmlType::kF32) {
    GemvF32Kernel<<<static_cast<unsigned int>(rows), 32, 0, stream>>>(
        static_cast<const float*>(w), x, k, y);
    return Ok(hipGetLastError());
  }
  if (!HostHasGpuRoute(type) || type == core::GgmlType::kF32) return false;
  GemvQuantKernel<<<static_cast<unsigned int>(rows), 32, 0, stream>>>(
      w, type, x, k, y);
  return Ok(hipGetLastError());
}

bool LaunchLlamaDenseGemm(const float* w, const float* x, std::size_t rows,
                          std::size_t k, std::size_t tokens, float* y,
                          hipStream_t stream) {
  const dim3 grid(static_cast<unsigned int>((rows + 15) / 16),
                  static_cast<unsigned int>((tokens + 15) / 16));
  DenseGemmKernel<<<grid, dim3(16, 16), 0, stream>>>(w, x, rows, k, tokens, y);
  return Ok(hipGetLastError());
}

bool LaunchLlamaRmsNorm(const float* x, const float* w, float eps,
                        std::size_t n, float* out, hipStream_t stream) {
  RmsNormKernel<<<1, 256, 0, stream>>>(x, w, eps, n, out);
  return Ok(hipGetLastError());
}

bool LaunchLlamaRmsNormRows(const float* x, const float* w, float eps,
                            std::size_t n, std::size_t rows, float* out,
                            hipStream_t stream) {
  RmsNormRowsKernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
      x, w, eps, n, out);
  return Ok(hipGetLastError());
}

bool LaunchLlamaStoreKv(const float* k_src, const float* v_src,
                        float* k_cache, float* v_cache,
                        std::uint32_t num_kv_heads, std::uint32_t head_dim,
                        std::uint32_t pos0, std::uint32_t tokens,
                        std::uint32_t max_context, hipStream_t stream) {
  const std::uint32_t total = tokens * num_kv_heads * head_dim;
  StoreKvKernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0,
                  stream>>>(k_src, v_src, k_cache, v_cache, num_kv_heads,
                            head_dim, pos0, max_context);
  return Ok(hipGetLastError());
}

bool LaunchLlamaRopeInterleaved(float* vecs, std::size_t vectors,
                                std::uint32_t head_dim,
                                std::uint32_t rotary_dim, std::uint32_t pos,
                                float theta, hipStream_t stream) {
  RopeKernel<<<static_cast<unsigned int>(vectors), 64, 0, stream>>>(
      vecs, head_dim, rotary_dim, pos, theta);
  return Ok(hipGetLastError());
}

bool LaunchLlamaRopeInterleavedScaled(float* vecs, std::size_t vectors,
                                      std::uint32_t head_dim,
                                      std::uint32_t rotary_dim,
                                      std::uint32_t pos, float theta,
                                      float freq_scale, float ext_factor,
                                      float attn_factor, float corr_low,
                                      float corr_high, float post_scale,
                                      hipStream_t stream) {
  RopeYarnKernel<<<static_cast<unsigned int>(vectors), 64, 0, stream>>>(
      vecs, head_dim, rotary_dim, pos, theta, freq_scale, ext_factor,
      attn_factor, corr_low, corr_high, post_scale);
  return Ok(hipGetLastError());
}

bool LaunchLlamaAttention(const float* q, const float* k_cache,
                          const float* v_cache, std::uint32_t num_heads,
                          std::uint32_t num_kv_heads, std::uint32_t head_dim,
                          std::uint32_t pos, std::uint32_t max_context,
                          float* out, hipStream_t stream) {
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::size_t shmem = static_cast<std::size_t>(max_context) * sizeof(float);
  // M1 length leg: the score row is max_context floats of dynamic
  // shared memory; beyond the 64 KiB default the launch needs the
  // per-kernel opt-in (gfx1151 LDS admits far more). Set it on every
  // instantiation we may launch at this size, once per size.
  if (shmem > 65536) {
    static std::size_t raised_for = 0;
    if (raised_for != shmem) {
      const int bytes = static_cast<int>(shmem);
      hipFuncSetAttribute(reinterpret_cast<const void*>(&AttentionKernel<64>), hipFuncAttributeMaxDynamicSharedMemorySize, bytes);
      hipFuncSetAttribute(reinterpret_cast<const void*>(&AttentionKernel<128>), hipFuncAttributeMaxDynamicSharedMemorySize, bytes);
      hipFuncSetAttribute(reinterpret_cast<const void*>(&AttentionKernel<256>), hipFuncAttributeMaxDynamicSharedMemorySize, bytes);
      hipFuncSetAttribute(reinterpret_cast<const void*>(&AttentionKernel<0>), hipFuncAttributeMaxDynamicSharedMemorySize, bytes);
      raised_for = shmem;
    }
  }
  switch (head_dim) {
    case 64:
      AttentionKernel<64><<<num_heads, 64, shmem, stream>>>(
          q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
      break;
    case 128:
      AttentionKernel<128><<<num_heads, 128, shmem, stream>>>(
          q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
      break;
    case 256:
      AttentionKernel<256><<<num_heads, 256, shmem, stream>>>(
          q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
      break;
    default:
      AttentionKernel<0><<<num_heads, 64, shmem, stream>>>(
          q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
      break;
  }
  return Ok(hipGetLastError());
}

bool LaunchLlamaSiluMul(const float* gate, const float* up, std::size_t n,
                        float* out, hipStream_t stream) {
  const std::size_t threads = 256;
  SiluMulKernel<<<static_cast<unsigned int>((n + threads - 1) / threads),
                  static_cast<unsigned int>(threads), 0, stream>>>(gate, up,
                                                                   n, out);
  return Ok(hipGetLastError());
}

bool LaunchLlamaAddInPlace(float* a, const float* b, std::size_t n,
                           hipStream_t stream) {
  const std::size_t threads = 256;
  AddKernel<<<static_cast<unsigned int>((n + threads - 1) / threads),
              static_cast<unsigned int>(threads), 0, stream>>>(a, b, n);
  return Ok(hipGetLastError());
}

bool LaunchLlamaEmbedRow(const void* embd, core::GgmlType type,
                         std::uint32_t token, std::size_t hidden, float* out,
                         hipStream_t stream) {
  if (!HostHasGpuRoute(type)) return false;
  const std::size_t threads = 256;
  EmbedRowKernel<<<static_cast<unsigned int>((hidden + threads - 1) / threads),
                   static_cast<unsigned int>(threads), 0, stream>>>(
      embd, type, token, hidden, out);
  return Ok(hipGetLastError());
}

}  // namespace gufo::llama_hip
