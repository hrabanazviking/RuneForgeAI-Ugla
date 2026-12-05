// Llama-family HIP kernels (slice F4): decode GEMV over the family's
// own Sub16 decoders, dequantize (element parity surface + prefill
// fallback), dense GEMM, RMS norm, interleaved RoPE, head_dim-64
// attention, SwiGLU epilogue pieces. All arithmetic mirrors the CPU
// forward (forward.cpp) so the GPU surface grades against it.

#include "src/families/llama/kernels/ops.hpp"

#include <cmath>
#include <cstdlib>

#include "src/families/llama/hip_common/quant_ops.hpp"

#include "src/core/hip/detail/dispatch_telemetry.hpp"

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
                              std::uint32_t tokens,
                              std::uint32_t max_context) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t kv_width = num_kv_heads * head_dim;
  const std::uint32_t t = idx / kv_width;
  // F16-080 defect fix: the launch grid rounds up to whole 256-thread
  // blocks; threads past tokens*kv_width used to fall through and
  // write a spurious extra row at position pos0+tokens (reading the
  // source out of range), corrupting the first slot past the stored
  // range -- and past the cache allocation itself when the range
  // ends at max_context. Guard on the token index (equivalent to
  // idx >= tokens*kv_width).
  if (t >= tokens) return;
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

// One block per query head; online-softmax (flash-style) streaming
// over t in [0, pos] in fixed tiles of kTile positions (SR1).
// Replaces the two-pass design whose full score row lived in dynamic
// shared memory -- 64 KiB of LDS at max_context 16384, the old GPU
// context cap (a 24576 score row needs 96 KiB and the launch failed;
// there is no other admission cap -- ctx flows from the session
// request / GGUF context_length straight to this launch) -- and
// whose denominator every thread re-summed redundantly over the
// whole row. Per tile this kernel keeps the old kernel's two long
// sweeps, which profiling showed are its speed on gfx1151: every
// thread strides the tile computing Q.K dots into a shared score
// buffer, one thread runs the serial max/exp pass over the tile
// (the M1 race-fix shape, now per tile), and every thread strides
// the tile again accumulating V into a REGISTER accumulator. The
// running max / sum / accumulator are rescaled between tiles
// exactly as in online softmax, so shared use is O(kTile) floats --
// independent of pos -- and the kernel imposes no context cap
// (proven to 65536 by the attention context test and the S-104 legs;
// F16-075).
// Two measured traps shaped this code (rocprofv3 kernel trace,
// m1_gate prefill at ctx 2048, average per launch; two-pass base
// 91.6 us): (1) an output accumulator held in a dynamically indexed
// local array -- or in shared memory -- costs ~2.2x (186-207 us
// across four variants): the array spills to local memory and the
// V sweep loses its register accumulator. The accumulator is a
// scalar register whenever head_dim <= block width (every launch
// this family makes today); wider runtime head dims take the
// register-blocked panel accumulator (F16-070: the head is processed
// in block-width panels, each panel's accumulator one scalar
// register per thread, panel indices compile-time after unroll);
// the dynamically indexed array path remains only beyond the panel
// cap (head_dim > block width x 16). (2) Parallel tree reductions + a strided beta
// pass per tile cost ~110 us more than the serial per-tile pass on
// this target, so the serial pass stays. Net measured result:
// 71.8 us per launch vs the two-pass kernel's 91.6 us.

// F16-074: DPP intra-wave reduction helpers for the tile-softmax
// re-examination. The reduction structure is new evidence, not a
// retry of the measured-slower design: the old parallel attempt used
// parallel tree reductions (LDS/shuffle tree across the block) plus a
// separate strided beta pass per tile and cost ~110 us/launch more
// than the serial pass. Here each wave reduces its lanes' partials
// register-to-register via DPP row shifts (the same DPP opcodes the
// qwen score reduction uses: row_shr 8/4/2/1 after a 16-lane shuffle
// fold), and only the <=8 per-wave partials cross through LDS.
template <int kCtrl>
__device__ __forceinline__ float DppMoved74(float v) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v),
                                         kCtrl, 0xF, 0xF, false));
}
__device__ __forceinline__ float WaveReduceMaxDpp74(float v) {
  v = fmaxf(v, __shfl_down(v, 16));
  v = fmaxf(v, DppMoved74<0x168>(v));
  v = fmaxf(v, DppMoved74<0x164>(v));
  v = fmaxf(v, DppMoved74<0x162>(v));
  v = fmaxf(v, DppMoved74<0x161>(v));
  return __shfl(v, 0);
}
__device__ __forceinline__ float WaveReduceSumDpp74(float v) {
  v += __shfl_down(v, 16);
  v += DppMoved74<0x168>(v);
  v += DppMoved74<0x164>(v);
  v += DppMoved74<0x162>(v);
  v += DppMoved74<0x161>(v);
  return __shfl(v, 0);
}

template <std::uint32_t kHeadDim, bool kDppTileSoftmax = false>
__global__ void AttentionKernel(const float* __restrict__ q,
                                const float* __restrict__ k_cache,
                                const float* __restrict__ v_cache,
                                std::uint32_t num_kv_heads,
                                std::uint32_t group, std::uint32_t pos,
                                std::uint32_t max_context,
                                std::uint32_t head_dim_rt,
                                float* __restrict__ out) {
  constexpr std::uint32_t kTile = 2048;
  __shared__ float scores[kTile];
  __shared__ float tile_meta[2];  // [0] tile max, [1] tile weight sum
  __shared__ float wave_meta[8];  // F16-074 DPP path: per-wave partials
  const std::uint32_t kDim = (kHeadDim == 0) ? head_dim_rt : kHeadDim;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kvh = h / group;
  const float* qh = q + static_cast<std::size_t>(h) * kDim;
  const float scale = rsqrtf(static_cast<float>(kDim));
  const std::size_t cache_stride =
      static_cast<std::size_t>(max_context) * kDim;
  const float* kb = k_cache + static_cast<std::size_t>(kvh) * cache_stride;
  const float* vb = v_cache + static_cast<std::size_t>(kvh) * cache_stride;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t nth = blockDim.x;
  const bool scalar_acc = kDim <= nth;
  // F16-070 register-blocked wide-head path: panels of one block
  // width, capped exactly as LlamaAttentionUsesRegisterBlocked-
  // Accumulator states on the host side (ops.hpp). The blocked
  // machinery exists only in the generic (runtime head_dim)
  // instantiation -- the templated 64/128/256 instantiations keep
  // their original codegen untouched (if constexpr discards the
  // branches there, they do not merely dead-branch at runtime).
  constexpr std::uint32_t kMaxPanels =
      kLlamaAttentionWideHeadMaxPanels;
  const std::uint32_t panels = (kDim + nth - 1) / nth;
  const bool blocked_acc =
      kHeadDim == 0 && !scalar_acc && panels <= kMaxPanels;
  float acc0 = 0.0F;
  float acc[kMaxPanels];
  if constexpr (kHeadDim == 0) {
    if (blocked_acc) {
#pragma unroll
      for (std::uint32_t panel = 0; panel < kMaxPanels; ++panel) {
        acc[panel] = 0.0F;
      }
    } else {
      std::uint32_t nd = 0;
      for (std::uint32_t d = tid; d < kDim; d += nth) acc[nd++] = 0.0F;
    }
  } else {
    std::uint32_t nd = 0;
    for (std::uint32_t d = tid; d < kDim; d += nth) acc[nd++] = 0.0F;
  }
  float run_max = -INFINITY;
  float run_sum = 0.0F;
  for (std::uint32_t t0 = 0; t0 <= pos; t0 += kTile) {
    const std::uint32_t tile_n =
        (kTile < pos + 1 - t0) ? kTile : pos + 1 - t0;
    for (std::uint32_t i = tid; i < tile_n; i += nth) {
      const float* kt = kb + static_cast<std::size_t>(t0 + i) * kDim;
      float dot = 0.0F;
      for (std::uint32_t d = 0; d < kDim; ++d) dot += qh[d] * kt[d];
      scores[i] = dot * scale;
    }
    __syncthreads();
    float new_max;
    float alpha;
    if constexpr (kDppTileSoftmax) {
      // F16-074 DPP variant of the per-tile softmax pass: every lane
      // takes the max / exp-sum over its own strided share of the
      // tile, each wave folds its 32 partials with the DPP tree
      // above, and thread 0 combines only the <=8 wave partials.
      // The exp values are the serial pass's own (same expf, same
      // argument); only the sum's reduction order differs.
      float local_max = -INFINITY;
      for (std::uint32_t i = tid; i < tile_n; i += nth) {
        local_max = fmaxf(local_max, scores[i]);
      }
      const float wave_max = WaveReduceMaxDpp74(local_max);
      if ((tid & 31U) == 0U) wave_meta[tid / 32U] = wave_max;
      __syncthreads();
      if (tid == 0) {
        float mx = -INFINITY;
        for (std::uint32_t w = 0; w < nth / 32U; ++w) {
          mx = fmaxf(mx, wave_meta[w]);
        }
        tile_meta[0] = mx;
      }
      __syncthreads();
      new_max = fmaxf(run_max, tile_meta[0]);
      alpha = expf(run_max - new_max);  // expf(-inf)=0 first tile
      float local_sum = 0.0F;
      for (std::uint32_t i = tid; i < tile_n; i += nth) {
        const float b = expf(scores[i] - new_max);
        scores[i] = b;
        local_sum += b;
      }
      const float wave_sum = WaveReduceSumDpp74(local_sum);
      if ((tid & 31U) == 0U) wave_meta[tid / 32U] = wave_sum;
      __syncthreads();
      if (tid == 0) {
        float ts = 0.0F;
        for (std::uint32_t w = 0; w < nth / 32U; ++w) ts += wave_meta[w];
        tile_meta[1] = ts;
      }
      __syncthreads();
    } else {
      // Serial single-writer softmax pass over the tile (the M1 race
      // fix shape): thread 0 publishes the tile max, then the
      // exponentiated scores and their sum, ordered by barriers.
      if (tid == 0) {
        float mx = -INFINITY;
        for (std::uint32_t i = 0; i < tile_n; ++i) mx = fmaxf(mx, scores[i]);
        tile_meta[0] = mx;
      }
      __syncthreads();
      new_max = fmaxf(run_max, tile_meta[0]);
      alpha = expf(run_max - new_max);  // expf(-inf)=0 first tile
      if (tid == 0) {
        float ts = 0.0F;
        for (std::uint32_t i = 0; i < tile_n; ++i) {
          const float b = expf(scores[i] - new_max);
          scores[i] = b;
          ts += b;
        }
        tile_meta[1] = ts;
      }
      __syncthreads();
    }
    run_sum = run_sum * alpha + tile_meta[1];
    if (scalar_acc) {
      float a = acc0 * alpha;
      if (tid < kDim) {
        for (std::uint32_t i = 0; i < tile_n; ++i) {
          a += scores[i] * vb[static_cast<std::size_t>(t0 + i) * kDim + tid];
        }
      }
      acc0 = a;
    } else if constexpr (kHeadDim == 0) {
      if (blocked_acc) {
      // Per-dimension arithmetic is the array path's own, in the
      // same order (rescale by alpha, then the tile's V sweep in
      // position order); only the accumulator's home changes -- a
      // scalar register per panel instead of a dynamically indexed
      // local array slot.
#pragma unroll
      for (std::uint32_t panel = 0; panel < kMaxPanels; ++panel) {
        if (panel < panels) {
          const std::uint32_t d = tid + panel * nth;
          float a = acc[panel] * alpha;
          if (d < kDim) {
            for (std::uint32_t i = 0; i < tile_n; ++i) {
              a += scores[i] *
                   vb[static_cast<std::size_t>(t0 + i) * kDim + d];
            }
          }
          acc[panel] = a;
        }
      }
      } else {
        std::uint32_t jj = 0;
        for (std::uint32_t d = tid; d < kDim; d += nth, ++jj) {
          float a = acc[jj] * alpha;
          for (std::uint32_t i = 0; i < tile_n; ++i) {
            a += scores[i] * vb[static_cast<std::size_t>(t0 + i) * kDim + d];
          }
          acc[jj] = a;
        }
      }
    } else {
      std::uint32_t jj = 0;
      for (std::uint32_t d = tid; d < kDim; d += nth, ++jj) {
        float a = acc[jj] * alpha;
        for (std::uint32_t i = 0; i < tile_n; ++i) {
          a += scores[i] * vb[static_cast<std::size_t>(t0 + i) * kDim + d];
        }
        acc[jj] = a;
      }
    }
    run_max = new_max;
    __syncthreads();
  }
  float* oh = out + static_cast<std::size_t>(h) * kDim;
  const float inv = 1.0F / run_sum;
  if (scalar_acc) {
    if (tid < kDim) oh[tid] = acc0 * inv;
  } else if constexpr (kHeadDim == 0) {
    if (blocked_acc) {
#pragma unroll
      for (std::uint32_t panel = 0; panel < kMaxPanels; ++panel) {
        if (panel < panels) {
          const std::uint32_t d = tid + panel * nth;
          if (d < kDim) oh[d] = acc[panel] * inv;
        }
      }
    } else {
      std::uint32_t jj = 0;
      for (std::uint32_t d = tid; d < kDim; d += nth, ++jj) oh[d] = acc[jj] * inv;
    }
  } else {
    std::uint32_t jj = 0;
    for (std::uint32_t d = tid; d < kDim; d += nth, ++jj) oh[d] = acc[jj] * inv;
  }
}

// F16-091: batched prefill attention for the small templated head dims
// {64, 96}. One block per (token, head); each block executes exactly
// the serial AttentionKernel<kHeadDim> arithmetic for its token --
// same 2048-position tile loop, same thread-0 serial softmax pass,
// same scalar-register accumulation order -- so the output is
// byte-identical to the per-token LaunchLlamaAttention loop it
// replaces. The parallelism is across tokens x heads, never inside
// the reductions. Profile basis (F16-085 census + this slice's
// bench): the per-token road launches num_heads blocks of head_dim
// threads per token, leaving the GPU nearly empty; the batched road
// launches token_count x num_heads blocks in one launch.
template <std::uint32_t kHeadDim>
__global__ void PrefillAttentionKernel(const float* __restrict__ q,
                                       const float* __restrict__ k_cache,
                                       const float* __restrict__ v_cache,
                                       std::uint32_t num_heads,
                                       std::uint32_t group,
                                       std::uint32_t pos0,
                                       std::uint32_t max_context,
                                       float* __restrict__ out) {
  constexpr std::uint32_t kTile = 2048;
  __shared__ float scores[kTile];
  __shared__ float tile_meta[2];  // [0] tile max, [1] tile weight sum
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t pos = pos0 + t;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kvh = h / group;
  const float* qh =
      q + (static_cast<std::size_t>(t) * num_heads + h) * kHeadDim;
  const float scale = rsqrtf(static_cast<float>(kHeadDim));
  const std::size_t cache_stride =
      static_cast<std::size_t>(max_context) * kHeadDim;
  const float* kb = k_cache + static_cast<std::size_t>(kvh) * cache_stride;
  const float* vb = v_cache + static_cast<std::size_t>(kvh) * cache_stride;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t nth = blockDim.x;
  float acc0 = 0.0F;
  float run_max = -INFINITY;
  float run_sum = 0.0F;
  for (std::uint32_t t0 = 0; t0 <= pos; t0 += kTile) {
    const std::uint32_t tile_n =
        (kTile < pos + 1 - t0) ? kTile : pos + 1 - t0;
    for (std::uint32_t i = tid; i < tile_n; i += nth) {
      const float* kt = kb + static_cast<std::size_t>(t0 + i) * kHeadDim;
      float dot = 0.0F;
      for (std::uint32_t d = 0; d < kHeadDim; ++d) dot += qh[d] * kt[d];
      scores[i] = dot * scale;
    }
    __syncthreads();
    float new_max;
    float alpha;
    if (tid == 0) {
      float mx = -INFINITY;
      for (std::uint32_t i = 0; i < tile_n; ++i) mx = fmaxf(mx, scores[i]);
      tile_meta[0] = mx;
    }
    __syncthreads();
    new_max = fmaxf(run_max, tile_meta[0]);
    alpha = expf(run_max - new_max);  // expf(-inf)=0 first tile
    if (tid == 0) {
      float ts = 0.0F;
      for (std::uint32_t i = 0; i < tile_n; ++i) {
        const float b = expf(scores[i] - new_max);
        scores[i] = b;
        ts += b;
      }
      tile_meta[1] = ts;
    }
    __syncthreads();
    run_sum = run_sum * alpha + tile_meta[1];
    float a = acc0 * alpha;
    if (tid < kHeadDim) {
      for (std::uint32_t i = 0; i < tile_n; ++i) {
        a += scores[i] * vb[static_cast<std::size_t>(t0 + i) * kHeadDim + tid];
      }
    }
    acc0 = a;
    run_max = new_max;
    __syncthreads();
  }
  float* oh =
      out + (static_cast<std::size_t>(t) * num_heads + h) * kHeadDim;
  const float inv = 1.0F / run_sum;
  if (tid < kHeadDim) oh[tid] = acc0 * inv;
}

// F16-092: GQA-aware group-batched prefill tiling for head_dim 128.
// One block per (token, kv_head): the block stages the group's Q rows
// in shared memory once, then walks the position tiles a single time
// for all kGroup query heads of the group -- each K tile element and
// each V tile element is loaded from the cache exactly once per block
// and used for every head in the group, so the schedule's KV traffic
// per prefill token falls by the group factor versus the per-head
// schedules (both F16-091's batched kernel and the per-token loop
// re-load the same KV tile once per query head). The online softmax
// keeps the serial kernel's per-tile structure (thread-0 pass, same
// expf) at a 1024-position tile, so outputs round within the A-111
// band of the serial oracle rather than bit-identically -- the
// fidelity rule the roadmap files for this slice.
template <std::uint32_t kGroup>
__global__ void PrefillGqaAttentionKernel(const float* __restrict__ q,
                                          const float* __restrict__ k_cache,
                                          const float* __restrict__ v_cache,
                                          std::uint32_t num_heads,
                                          std::uint32_t pos0,
                                          std::uint32_t max_context,
                                          float* __restrict__ out) {
  constexpr std::uint32_t kDim = 128;
  constexpr std::uint32_t kTile = 1024;
  __shared__ float q_stage[kGroup * kDim];
  __shared__ float scores[kGroup][kTile];
  __shared__ float tile_meta[kGroup][3];  // [0] alpha, [1] sum, [2] new max
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t pos = pos0 + t;
  const std::uint32_t kvh = blockIdx.x;
  const std::uint32_t h0 = kvh * kGroup;
  const std::size_t cache_stride =
      static_cast<std::size_t>(max_context) * kDim;
  const float* kb = k_cache + static_cast<std::size_t>(kvh) * cache_stride;
  const float* vb = v_cache + static_cast<std::size_t>(kvh) * cache_stride;
  const std::uint32_t tid = threadIdx.x;
  const float scale = rsqrtf(static_cast<float>(kDim));
  for (std::uint32_t i = tid; i < kGroup * kDim; i += kDim) {
    q_stage[i] =
        q[(static_cast<std::size_t>(t) * num_heads + h0) * kDim + i];
  }
  __syncthreads();
  float acc[kGroup];
  float run_max[kGroup];
  float run_sum[kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    acc[g] = 0.0F;
    run_max[g] = -INFINITY;
    run_sum[g] = 0.0F;
  }
  for (std::uint32_t t0 = 0; t0 <= pos; t0 += kTile) {
    const std::uint32_t tile_n =
        (kTile < pos + 1 - t0) ? kTile : pos + 1 - t0;
    // Scores: each K element of the tile is read once per block and
    // dotted against every head of the group from the staged Q rows.
    for (std::uint32_t i = tid; i < tile_n; i += kDim) {
      const float* kt = kb + static_cast<std::size_t>(t0 + i) * kDim;
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
        const float* qg = q_stage + g * kDim;
        float dot = 0.0F;
        for (std::uint32_t d = 0; d < kDim; ++d) dot += qg[d] * kt[d];
        scores[g][i] = dot * scale;
      }
    }
    __syncthreads();
    // Serial thread-0 softmax pass, one head after another (the
    // serial kernel's own pass shape); every thread then folds the
    // published alpha/sum/max into its replicated per-head state.
    if (tid == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
        float mx = -INFINITY;
        for (std::uint32_t i = 0; i < tile_n; ++i) {
          mx = fmaxf(mx, scores[g][i]);
        }
        const float new_max = fmaxf(run_max[g], mx);
        const float alpha = expf(run_max[g] - new_max);
        float ts = 0.0F;
        for (std::uint32_t i = 0; i < tile_n; ++i) {
          const float b = expf(scores[g][i] - new_max);
          scores[g][i] = b;
          ts += b;
        }
        tile_meta[g][0] = alpha;
        tile_meta[g][1] = ts;
        tile_meta[g][2] = new_max;
      }
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      const float alpha = tile_meta[g][0];
      run_sum[g] = run_sum[g] * alpha + tile_meta[g][1];
      run_max[g] = tile_meta[g][2];
      acc[g] *= alpha;
    }
    // P.V: each V element of the tile is read once per block (by the
    // thread owning its dimension) and accumulated into every head.
    for (std::uint32_t i = 0; i < tile_n; ++i) {
      const float vv = vb[static_cast<std::size_t>(t0 + i) * kDim + tid];
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
        acc[g] += scores[g][i] * vv;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    float* oh =
        out + (static_cast<std::size_t>(t) * num_heads + h0 + g) * kDim;
    oh[tid] = acc[g] / run_sum[g];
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
                            head_dim, pos0, tokens, max_context);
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
  // SR1: the kernel uses no dynamic shared memory at all (fixed
  // tile buffers + a register accumulator), so LaunchLlamaAttention
  // admits any max_context the caller's KV cache admits -- the old
  // max_context-float score row capped launches at 16384 positions.
  const std::size_t shmem = 0;
  // F16-074: the DPP tile-softmax variant is behind a default-off
  // flag (GUFO_F16_074_DPP_EXP=1); the serial pass stays the
  // production default unless the slice gate adopts the variant.
  static const bool kUseDppTileSoftmax = [] {
    const char* e = std::getenv("GUFO_F16_074_DPP_EXP");
    return e != nullptr && e[0] == '1';
  }();
  // F16-081: path proof -- every launch records its road + shape. The
  // templated instantiations {64, 96, 128, 256} are the fast road; the
  // generic AttentionKernel<0> launch (register-blocked panels or the
  // legacy array accumulator) is the fallback and must never be silent.
  {
    const bool templated =
        head_dim == 64 || head_dim == 96 || head_dim == 128 || head_dim == 256;
    gufo::hip::detail::RecordAttentionPath(
        {"llama",
         templated ? (kUseDppTileSoftmax ? "llama_templated_dpp" : "llama_templated")
                   : (kUseDppTileSoftmax ? "llama_generic_dpp" : "llama_generic"),
         !templated, num_heads, num_kv_heads, head_dim,
         static_cast<std::uint64_t>(pos) + 1, 1});
  }
  if (kUseDppTileSoftmax) {
    switch (head_dim) {
      case 64:
        AttentionKernel<64, true><<<num_heads, 64, shmem, stream>>>(
            q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
        break;
      case 96:
        AttentionKernel<96, true><<<num_heads, 96, shmem, stream>>>(
            q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
        break;
      case 128:
        AttentionKernel<128, true><<<num_heads, 128, shmem, stream>>>(
            q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
        break;
      case 256:
        AttentionKernel<256, true><<<num_heads, 256, shmem, stream>>>(
            q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
        break;
      default:
        AttentionKernel<0, true><<<num_heads, 64, shmem, stream>>>(
            q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
        break;
    }
    return Ok(hipGetLastError());
  }
  switch (head_dim) {
    case 64:
      AttentionKernel<64><<<num_heads, 64, shmem, stream>>>(
          q, k_cache, v_cache, num_kv_heads, group, pos, max_context, head_dim, out);
      break;
    case 96:
      // F16-072: head_dim 96 gets its own templated instantiation
      // (block width == head_dim, scalar-register accumulator),
      // extending the small-head set {64, 128, 256}; before this it
      // took the generic launch's register-blocked panel path.
      AttentionKernel<96><<<num_heads, 96, shmem, stream>>>(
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

bool LaunchLlamaPrefillAttention(const float* q, const float* k_cache,
                                 const float* v_cache,
                                 std::uint32_t num_heads,
                                 std::uint32_t num_kv_heads,
                                 std::uint32_t head_dim, std::uint32_t pos0,
                                 std::uint32_t token_count,
                                 std::uint32_t max_context, float* out,
                                 hipStream_t stream) {
  // F16-091: the batched prefill road owns head_dim {64, 96} only;
  // every other shape declines (returns false) and the caller keeps
  // the per-token loop. The F16-074 DPP tile-softmax experiment also
  // declines: it has no batched instantiation, and its reduction
  // order differs from the serial oracle this road is byte-identical
  // to.
  if (token_count == 0) return false;
  if (head_dim != 64 && head_dim != 96) return false;
  static const bool kDpp = [] {
    const char* e = std::getenv("GUFO_F16_074_DPP_EXP");
    return e != nullptr && e[0] == '1';
  }();
  if (kDpp) return false;
  const std::uint32_t group = num_heads / num_kv_heads;
  gufo::hip::detail::RecordAttentionPath(
      {"llama", "llama_prefill_batched", false, num_heads, num_kv_heads,
       head_dim, static_cast<std::uint64_t>(pos0) + token_count,
       token_count});
  const dim3 grid(num_heads, token_count);
  if (head_dim == 64) {
    PrefillAttentionKernel<64><<<grid, 64, 0, stream>>>(
        q, k_cache, v_cache, num_heads, group, pos0, max_context, out);
  } else {
    PrefillAttentionKernel<96><<<grid, 96, 0, stream>>>(
        q, k_cache, v_cache, num_heads, group, pos0, max_context, out);
  }
  return Ok(hipGetLastError());
}

bool LaunchLlamaPrefillGqaAttention(const float* q, const float* k_cache,
                                    const float* v_cache,
                                    std::uint32_t num_heads,
                                    std::uint32_t num_kv_heads,
                                    std::uint32_t head_dim, std::uint32_t pos0,
                                    std::uint32_t token_count,
                                    std::uint32_t max_context, float* out,
                                    hipStream_t stream) {
  // F16-092: the group-batched prefill road owns head_dim 128 with
  // GQA group in {2, 4, 6, 8} only; every other shape declines
  // (returns false) and the caller keeps the F16-091 batched road or
  // the per-token loop. The F16-074 DPP tile-softmax experiment also
  // declines: it has no group-batched instantiation.
  if (token_count == 0) return false;
  if (head_dim != 128) return false;
  if (num_kv_heads == 0 || num_heads % num_kv_heads != 0) return false;
  const std::uint32_t group = num_heads / num_kv_heads;
  if (group != 2 && group != 4 && group != 6 && group != 8) return false;
  static const bool kDpp = [] {
    const char* e = std::getenv("GUFO_F16_074_DPP_EXP");
    return e != nullptr && e[0] == '1';
  }();
  if (kDpp) return false;
  gufo::hip::detail::RecordAttentionPath(
      {"llama", "llama_prefill_gqa_grouped", false, num_heads, num_kv_heads,
       head_dim, static_cast<std::uint64_t>(pos0) + token_count,
       token_count});
  const dim3 grid(num_kv_heads, token_count);
  switch (group) {
    case 2:
      PrefillGqaAttentionKernel<2><<<grid, 128, 0, stream>>>(
          q, k_cache, v_cache, num_heads, pos0, max_context, out);
      break;
    case 4:
      PrefillGqaAttentionKernel<4><<<grid, 128, 0, stream>>>(
          q, k_cache, v_cache, num_heads, pos0, max_context, out);
      break;
    case 6:
      PrefillGqaAttentionKernel<6><<<grid, 128, 0, stream>>>(
          q, k_cache, v_cache, num_heads, pos0, max_context, out);
      break;
    default:
      PrefillGqaAttentionKernel<8><<<grid, 128, 0, stream>>>(
          q, k_cache, v_cache, num_heads, pos0, max_context, out);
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
