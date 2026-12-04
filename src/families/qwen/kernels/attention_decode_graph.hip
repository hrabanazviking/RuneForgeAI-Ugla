#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/families/qwen/kernels/ops/attention.hpp"

namespace gufo::hip {

__global__ void WriteKVCachePtrKernel(
    const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    __half* __restrict__ k_cache_f16, __half* __restrict__ v_cache_f16,
    std::uint32_t layer_idx, const std::uint32_t* __restrict__ d_pos,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim) {
  const std::uint32_t kv_h = blockIdx.x;
  if (kv_h >= num_kv_heads)
    return;
  const std::size_t tid = threadIdx.x;
  if (tid >= head_dim)
    return;

  const std::uint32_t pos = *d_pos;
  const std::size_t kv_offset =
      (((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_h) *
            max_context +
        pos) *
       head_dim);
  const float key = k[static_cast<std::size_t>(kv_h) * head_dim + tid];
  const float val = v[static_cast<std::size_t>(kv_h) * head_dim + tid];
  if (k_cache != nullptr) {
    k_cache[kv_offset + tid] = key;
  }
  if (v_cache != nullptr) {
    v_cache[kv_offset + tid] = val;
  }

  if (k_cache_f16 != nullptr || v_cache_f16 != nullptr) {
    const std::size_t kv_width =
        static_cast<std::size_t>(num_kv_heads) * head_dim;
    const std::size_t f16_offset =
        ((static_cast<std::size_t>(layer_idx) * max_context + pos) * kv_width) +
        (static_cast<std::size_t>(kv_h) * head_dim) + tid;
    if (k_cache_f16 != nullptr) {
      k_cache_f16[f16_offset] = __float2half_rn(key);
    }
    if (v_cache_f16 != nullptr) {
      v_cache_f16[f16_offset] = __float2half_rn(val);
    }
  }
}

__device__ __forceinline__ float4 LoadGraphHalf4(const __half* source) {
  const auto* pairs = reinterpret_cast<const __half2*>(source);
  const float2 lower = __half22float2(pairs[0]);
  const float2 upper = __half22float2(pairs[1]);
  return make_float4(lower.x, lower.y, upper.x, upper.y);
}

template<std::uint32_t HeadDim>
__launch_bounds__(32) __global__ void QwenDecodeOnlineAttentionPtrKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const float* __restrict__ k_cache, const float* __restrict__ v_cache,
    float* __restrict__ out_context, std::uint32_t layer_idx,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads) {
  constexpr std::uint32_t head_dim = HeadDim;
  constexpr std::uint32_t vector_width = head_dim / 4;
  constexpr std::uint32_t vectors_per_lane = vector_width / 32;

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || lane >= 32) {
    return;
  }

  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t cache_head_offset =
      ((static_cast<std::size_t>(layer_idx) * num_kv_heads + kv_head) *
       max_context * head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  float4 query_values[vectors_per_lane];
  float4 output_values[vectors_per_lane] = {};
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    query_values[vector] = query[lane + (vector * 32)];
  }

  float running_max = -INFINITY;
  float running_sum = 0.0F;
  const std::uint32_t pos = *d_pos;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  for (std::size_t position = 0; position < sequence_length; ++position) {
    const auto* key = reinterpret_cast<const float4*>(
        k_cache + cache_head_offset + (position * head_dim));
    float score = 0.0F;
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 query_value = query_values[vector];
      const float4 key_value = key[lane + (vector * 32)];
      score += (query_value.x * key_value.x) + (query_value.y * key_value.y) +
               (query_value.z * key_value.z) + (query_value.w * key_value.w);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      score += __shfl_down(score, offset);
    }
    score = __shfl(score, 0) * scale;

    const float new_max = fmaxf(running_max, score);
    const float previous_scale = expf(running_max - new_max);
    const float value_scale = expf(score - new_max);
    running_sum = (running_sum * previous_scale) + value_scale;
    running_max = new_max;

    const auto* value = reinterpret_cast<const float4*>(
        v_cache + cache_head_offset + (position * head_dim));
#pragma unroll
    for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
      const float4 value_data = value[lane + (vector * 32)];
      float4& output = output_values[vector];
      output.x = (output.x * previous_scale) + (value_data.x * value_scale);
      output.y = (output.y * previous_scale) + (value_data.y * value_scale);
      output.z = (output.z * previous_scale) + (value_data.z * value_scale);
      output.w = (output.w * previous_scale) + (value_data.w * value_scale);
    }
  }

  auto* output = reinterpret_cast<float4*>(
      out_context + (static_cast<std::size_t>(head) * head_dim));
  const auto* gate_values =
      gate == nullptr ? nullptr
                      : reinterpret_cast<const float4*>(
                            gate + (static_cast<std::size_t>(head) * head_dim));
  const float inverse_sum = 1.0F / running_sum;
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    float4 result = output_values[vector];
    result.x *= inverse_sum;
    result.y *= inverse_sum;
    result.z *= inverse_sum;
    result.w *= inverse_sum;
    if (gate_values != nullptr) {
      const float4 gate_value = gate_values[lane + (vector * 32)];
      result.x *= 1.0F / (1.0F + expf(-gate_value.x));
      result.y *= 1.0F / (1.0F + expf(-gate_value.y));
      result.z *= 1.0F / (1.0F + expf(-gate_value.z));
      result.w *= 1.0F / (1.0F + expf(-gate_value.w));
    }
    output[lane + (vector * 32)] = result;
  }
}

template<std::uint32_t HeadDim>
__launch_bounds__(32) __global__ void QwenDecodeOnlineAttentionHalfPtrKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out_context, std::uint32_t layer_idx,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads) {
  constexpr std::uint32_t head_dim = HeadDim;
  constexpr std::uint32_t vector_width = head_dim / 4;
  constexpr std::uint32_t vectors_per_lane = vector_width / 32;

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || lane >= 32) {
    return;
  }

  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t cache_head_offset =
      (static_cast<std::size_t>(layer_idx) * max_context * kv_width) +
      (static_cast<std::size_t>(kv_head) * head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  float4 query_values[vectors_per_lane];
  float4 output_values[vectors_per_lane] = {};
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    query_values[vector] = query[lane + (vector * 32)];
  }

  float running_max = -INFINITY;
  float running_sum = 0.0F;
  const std::uint32_t pos = *d_pos;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  // Load a block of positions' keys and values together (all loads issued
  // before any reduction), then retain the scalar position order for every
  // score, softmax and output update. The per-position arithmetic and its
  // order are unchanged, so results are bit-identical; only the memory
  // pipeline depth changes. With one wave per head and a serial recurrence,
  // a 2-position window leaves the loop bound by exposed load latency
  // (~0.95 us per position at depth, measured with rocprofv3 on gfx1151);
  // an 8-position window overlaps the loads. HeadDim 256 keeps the narrower
  // window: its per-position register footprint is twice as wide.
  constexpr std::size_t positions_per_load = HeadDim <= 128 ? 8 : 2;
  for (std::size_t position = 0; position < sequence_length;
       position += positions_per_load) {
    float scores[positions_per_load]{};
    float4 keys[positions_per_load][vectors_per_lane];
    float4 values[positions_per_load][vectors_per_lane];
#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= sequence_length)
        break;
      const auto offset = cache_head_offset + ((position + step) * kv_width);
      const __half* key = k_cache + offset;
      const __half* value = v_cache + offset;
#pragma unroll
      for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
        const auto element = (lane + (vector * 32)) * 4;
        keys[step][vector] = LoadGraphHalf4(key + element);
        values[step][vector] = LoadGraphHalf4(value + element);
      }
    }
#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= sequence_length)
        break;
      float score = 0.0F;
#pragma unroll
      for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
        const float4 query_value = query_values[vector];
        const float4 key_value = keys[step][vector];
        score += (query_value.x * key_value.x) + (query_value.y * key_value.y) +
                 (query_value.z * key_value.z) + (query_value.w * key_value.w);
      }
      // Lane zero keeps the descending reduction tree. Inside each
      // 16-lane row, DPP avoids the LDS path used by shuffle instructions.
      score += __shfl_down(score, 16);
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x168, 0xF, 0xF, false));
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x164, 0xF, 0xF, false));
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x162, 0xF, 0xF, false));
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x161, 0xF, 0xF, false));
      scores[step] = __shfl(score, 0) * scale;
    }

#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= sequence_length)
        break;
      const float new_max = fmaxf(running_max, scores[step]);
      const float previous_scale = expf(running_max - new_max);
      const float value_scale = expf(scores[step] - new_max);
      running_sum = (running_sum * previous_scale) + value_scale;
      running_max = new_max;

#pragma unroll
      for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
        const float4 value_data = values[step][vector];
        float4& output = output_values[vector];
        // Retain the original half-pair kernel's rounded product and FMA.
        output.x = __fmaf_rn(output.x, previous_scale,
                             __fmul_rn(value_data.x, value_scale));
        output.y = __fmaf_rn(output.y, previous_scale,
                             __fmul_rn(value_data.y, value_scale));
        output.z = __fmaf_rn(value_data.z, value_scale,
                             __fmul_rn(output.z, previous_scale));
        output.w = __fmaf_rn(value_data.w, value_scale,
                             __fmul_rn(output.w, previous_scale));
      }
    }
  }

  auto* output = reinterpret_cast<float4*>(
      out_context + (static_cast<std::size_t>(head) * head_dim));
  const auto* gate_values =
      gate == nullptr ? nullptr
                      : reinterpret_cast<const float4*>(
                            gate + (static_cast<std::size_t>(head) * head_dim));
  const float inverse_sum = 1.0F / running_sum;
#pragma unroll
  for (std::uint32_t vector = 0; vector < vectors_per_lane; ++vector) {
    float4 result = output_values[vector];
    result.x *= inverse_sum;
    result.y *= inverse_sum;
    result.z *= inverse_sum;
    result.w *= inverse_sum;
    if (gate_values != nullptr) {
      const float4 gate_value = gate_values[lane + (vector * 32)];
      result.x *= 1.0F / (1.0F + expf(-gate_value.x));
      result.y *= 1.0F / (1.0F + expf(-gate_value.y));
      result.z *= 1.0F / (1.0F + expf(-gate_value.z));
      result.w *= 1.0F / (1.0F + expf(-gate_value.w));
    }
    output[lane + (vector * 32)] = result;
  }
}

// F16-067: tiled decode attention for head_dim 128 (F16 KV cache). One
// block per query head, kTiledSpans waves per block; each wave runs an
// independent online-softmax recurrence over its own contiguous span of
// the position range, streaming KV in 8-position load tiles (the window
// the serial HalfPtr kernel measured best) with the output accumulator
// held in scalar registers (one float4 per lane). The per-span partial
// states (m, l, O) merge exactly (log-sum-exp) through LDS at the end of
// the block. Replaces the one-wave-per-head serial scan, whose 32
// concurrent waves leave gfx1151 almost empty at batch 1.
__launch_bounds__(256) __global__ void QwenDecodeTiledAttentionHalf128Kernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out_context, std::uint32_t layer_idx,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads) {
  constexpr std::uint32_t head_dim = 128;
  constexpr std::uint32_t kSpans = 8;

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t wave = threadIdx.x / 32;
  const std::uint32_t lane = threadIdx.x % 32;
  if (head >= num_heads) {
    return;
  }

  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t cache_head_offset =
      (static_cast<std::size_t>(layer_idx) * max_context * kv_width) +
      (static_cast<std::size_t>(kv_head) * head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float4 query_value = query[lane];

  const std::uint32_t pos = *d_pos;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const std::size_t span_length = (sequence_length + kSpans - 1) / kSpans;
  const std::size_t span_begin = static_cast<std::size_t>(wave) * span_length;
  const std::size_t span_end = (span_begin + span_length < sequence_length)
                                   ? (span_begin + span_length)
                                   : sequence_length;

  float4 output_value = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float running_max = -INFINITY;
  float running_sum = 0.0F;
  constexpr std::size_t positions_per_load = 8;
  for (std::size_t position = span_begin; position < span_end;
       position += positions_per_load) {
    float scores[positions_per_load]{};
    float4 keys[positions_per_load];
    float4 values[positions_per_load];
#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= span_end) break;
      const auto offset = cache_head_offset + ((position + step) * kv_width);
      const auto element = lane * 4;
      keys[step] = LoadGraphHalf4(k_cache + offset + element);
      values[step] = LoadGraphHalf4(v_cache + offset + element);
    }
#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= span_end) break;
      const float4 key_value = keys[step];
      float score = (query_value.x * key_value.x) +
                    (query_value.y * key_value.y) +
                    (query_value.z * key_value.z) +
                    (query_value.w * key_value.w);
      // Same DPP reduction tree as the serial HalfPtr kernel.
      score += __shfl_down(score, 16);
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x168, 0xF, 0xF, false));
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x164, 0xF, 0xF, false));
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x162, 0xF, 0xF, false));
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x161, 0xF, 0xF, false));
      scores[step] = __shfl(score, 0) * scale;
    }
#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= span_end) break;
      const float new_max = fmaxf(running_max, scores[step]);
      const float previous_scale = expf(running_max - new_max);
      const float value_scale = expf(scores[step] - new_max);
      running_sum = (running_sum * previous_scale) + value_scale;
      running_max = new_max;
      const float4 value_data = values[step];
      // Retain the serial kernel's rounded product and FMA pattern.
      output_value.x = __fmaf_rn(output_value.x, previous_scale,
                                 __fmul_rn(value_data.x, value_scale));
      output_value.y = __fmaf_rn(output_value.y, previous_scale,
                                 __fmul_rn(value_data.y, value_scale));
      output_value.z = __fmaf_rn(value_data.z, value_scale,
                                 __fmul_rn(output_value.z, previous_scale));
      output_value.w = __fmaf_rn(value_data.w, value_scale,
                                 __fmul_rn(output_value.w, previous_scale));
    }
  }

  // Merge the span partials through LDS (exact log-sum-exp merge).
  __shared__ float s_out[kSpans][head_dim];
  __shared__ float s_max[kSpans];
  __shared__ float s_sum[kSpans];
  float* my_out = s_out[wave];
  my_out[(lane * 4) + 0] = output_value.x;
  my_out[(lane * 4) + 1] = output_value.y;
  my_out[(lane * 4) + 2] = output_value.z;
  my_out[(lane * 4) + 3] = output_value.w;
  if (lane == 0) {
    s_max[wave] = running_max;
    s_sum[wave] = running_sum;
  }
  __syncthreads();

  if (wave == 0) {
    float merged_max = -INFINITY;
    for (std::uint32_t span = 0; span < kSpans; ++span) {
      merged_max = fmaxf(merged_max, s_max[span]);
    }
    float weights[kSpans];
    float denominator = 0.0F;
    for (std::uint32_t span = 0; span < kSpans; ++span) {
      weights[span] =
          (s_sum[span] > 0.0F) ? expf(s_max[span] - merged_max) : 0.0F;
      denominator += weights[span] * s_sum[span];
    }
    float4 result = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (std::uint32_t span = 0; span < kSpans; ++span) {
      const float weight = weights[span];
      if (weight == 0.0F) continue;
      result.x += weight * s_out[span][(lane * 4) + 0];
      result.y += weight * s_out[span][(lane * 4) + 1];
      result.z += weight * s_out[span][(lane * 4) + 2];
      result.w += weight * s_out[span][(lane * 4) + 3];
    }
    const float inverse_sum = 1.0F / denominator;
    result.x *= inverse_sum;
    result.y *= inverse_sum;
    result.z *= inverse_sum;
    result.w *= inverse_sum;
    if (gate != nullptr) {
      const auto* gate_values = reinterpret_cast<const float4*>(
          gate + (static_cast<std::size_t>(head) * head_dim));
      const float4 gate_value = gate_values[lane];
      result.x *= 1.0F / (1.0F + expf(-gate_value.x));
      result.y *= 1.0F / (1.0F + expf(-gate_value.y));
      result.z *= 1.0F / (1.0F + expf(-gate_value.z));
      result.w *= 1.0F / (1.0F + expf(-gate_value.w));
    }
    auto* output = reinterpret_cast<float4*>(
        out_context + (static_cast<std::size_t>(head) * head_dim));
    output[lane] = result;
  }
}

// F16-068: grid split-K decode attention for head_dim 128 (F16 KV cache).
// The KV range is split into kSplitK128Splits chunks across the grid (one
// wave per (head, split) block); each block runs the tiled kernel's exact
// per-position arithmetic over its chunk and writes its partial
// (m, l, O) to the arena split-K scratch (layout [head][split][128 + 2],
// stride kSplitK128MaxSplits, matching
// detail::DecodeAttentionScratchElements). A second kernel merges the
// partials with the exact log-sum-exp merge and the serial kernel's gate
// epilogue. When no scratch is supplied the dispatch keeps the F16-067
// tiled kernel, which is the splits=1 case (merge skipped by
// construction). Split count is fixed at launch; each block derives its
// chunk from *d_pos on device, so HIP graph capture/replay stays valid
// as the position advances.
inline constexpr std::uint32_t kSplitK128Splits = 16;
inline constexpr std::uint32_t kSplitK128MaxSplits = 32;

__launch_bounds__(32) __global__ void
QwenDecodeSplitKAttentionHalf128PartialsKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, float* __restrict__ scratch,
    std::uint32_t layer_idx, const std::uint32_t* __restrict__ d_pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t split_count) {
  constexpr std::uint32_t head_dim = 128;
  const std::uint32_t head = blockIdx.x / split_count;
  const std::uint32_t split = blockIdx.x % split_count;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || lane >= 32) {
    return;
  }
  const std::uint32_t group_size = num_heads / num_kv_heads;
  const std::uint32_t kv_head = head / group_size;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  const std::size_t cache_head_offset =
      (static_cast<std::size_t>(layer_idx) * max_context * kv_width) +
      (static_cast<std::size_t>(kv_head) * head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float4 query_value = query[lane];

  const std::uint32_t pos = *d_pos;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const std::size_t span_length =
      (sequence_length + split_count - 1) / split_count;
  const std::size_t span_begin = static_cast<std::size_t>(split) * span_length;
  const std::size_t span_end = (span_begin + span_length < sequence_length)
                                   ? (span_begin + span_length)
                                   : sequence_length;

  float4 output_value = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  float running_max = -INFINITY;
  float running_sum = 0.0F;
  constexpr std::size_t positions_per_load = 8;
  for (std::size_t position = span_begin; position < span_end;
       position += positions_per_load) {
    float scores[positions_per_load]{};
    float4 keys[positions_per_load];
    float4 values[positions_per_load];
#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= span_end) break;
      const auto offset = cache_head_offset + ((position + step) * kv_width);
      const auto element = lane * 4;
      keys[step] = LoadGraphHalf4(k_cache + offset + element);
      values[step] = LoadGraphHalf4(v_cache + offset + element);
    }
#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= span_end) break;
      const float4 key_value = keys[step];
      float score = (query_value.x * key_value.x) +
                    (query_value.y * key_value.y) +
                    (query_value.z * key_value.z) +
                    (query_value.w * key_value.w);
      // Same DPP reduction tree as the serial HalfPtr kernel.
      score += __shfl_down(score, 16);
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x168, 0xF, 0xF, false));
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x164, 0xF, 0xF, false));
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x162, 0xF, 0xF, false));
      score += __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, score),
                                             0x161, 0xF, 0xF, false));
      scores[step] = __shfl(score, 0) * scale;
    }
#pragma unroll
    for (std::size_t step = 0; step < positions_per_load; ++step) {
      if (position + step >= span_end) break;
      const float new_max = fmaxf(running_max, scores[step]);
      const float previous_scale = expf(running_max - new_max);
      const float value_scale = expf(scores[step] - new_max);
      running_sum = (running_sum * previous_scale) + value_scale;
      running_max = new_max;
      const float4 value_data = values[step];
      // Retain the serial kernel's rounded product and FMA pattern.
      output_value.x = __fmaf_rn(output_value.x, previous_scale,
                                 __fmul_rn(value_data.x, value_scale));
      output_value.y = __fmaf_rn(output_value.y, previous_scale,
                                 __fmul_rn(value_data.y, value_scale));
      output_value.z = __fmaf_rn(value_data.z, value_scale,
                                 __fmul_rn(output_value.z, previous_scale));
      output_value.w = __fmaf_rn(value_data.w, value_scale,
                                 __fmul_rn(output_value.w, previous_scale));
    }
  }

  float* dst = scratch + ((static_cast<std::size_t>(head) *
                               kSplitK128MaxSplits +
                           split) *
                          (head_dim + 2));
  dst[(lane * 4) + 0] = output_value.x;
  dst[(lane * 4) + 1] = output_value.y;
  dst[(lane * 4) + 2] = output_value.z;
  dst[(lane * 4) + 3] = output_value.w;
  if (lane == 0) {
    dst[head_dim] = running_max;
    dst[head_dim + 1] = running_sum;
  }
}

__launch_bounds__(32) __global__ void
QwenDecodeSplitKAttentionHalf128ReduceKernel(
    const float* __restrict__ gate, const float* __restrict__ scratch,
    float* __restrict__ out_context, std::uint32_t num_heads,
    std::uint32_t split_count) {
  constexpr std::uint32_t head_dim = 128;
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;
  if (head >= num_heads || lane >= 32) {
    return;
  }
  const float* base =
      scratch + (static_cast<std::size_t>(head) * kSplitK128MaxSplits *
                 (head_dim + 2));
  float merged_max = -INFINITY;
  for (std::uint32_t split = 0; split < split_count; ++split) {
    merged_max = fmaxf(merged_max, base[split * (head_dim + 2) + head_dim]);
  }
  float weights[kSplitK128Splits];
  float denominator = 0.0F;
  for (std::uint32_t split = 0; split < split_count; ++split) {
    const float l = base[split * (head_dim + 2) + head_dim + 1];
    weights[split] = (l > 0.0F) ? expf(base[split * (head_dim + 2) +
                                            head_dim] -
                                       merged_max)
                                : 0.0F;
    denominator += weights[split] * l;
  }
  float4 result = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  for (std::uint32_t split = 0; split < split_count; ++split) {
    const float weight = weights[split];
    if (weight == 0.0F) continue;
    const float* src = base + (split * (head_dim + 2)) + (lane * 4);
    result.x += weight * src[0];
    result.y += weight * src[1];
    result.z += weight * src[2];
    result.w += weight * src[3];
  }
  const float inverse_sum = 1.0F / denominator;
  result.x *= inverse_sum;
  result.y *= inverse_sum;
  result.z *= inverse_sum;
  result.w *= inverse_sum;
  if (gate != nullptr) {
    const auto* gate_values = reinterpret_cast<const float4*>(
        gate + (static_cast<std::size_t>(head) * head_dim));
    const float4 gate_value = gate_values[lane];
    result.x *= 1.0F / (1.0F + expf(-gate_value.x));
    result.y *= 1.0F / (1.0F + expf(-gate_value.y));
    result.z *= 1.0F / (1.0F + expf(-gate_value.z));
    result.w *= 1.0F / (1.0F + expf(-gate_value.w));
  }
  auto* output = reinterpret_cast<float4*>(
      out_context + (static_cast<std::size_t>(head) * head_dim));
  output[lane] = result;
}

void LaunchAttention(const float* q, const float* k, const float* v,
                     const float* gate, float* k_cache, float* v_cache,
                     void* k_cache_f16, void* v_cache_f16, float* out_context,
                     std::uint32_t layer_idx, const std::uint32_t* d_pos,
                     std::uint32_t max_context, std::uint32_t num_heads,
                     std::uint32_t num_kv_heads, std::uint32_t head_dim,
                     hipStream_t stream, bool skip_kv_write,
                     float* split_k_scratch) {
  if (!skip_kv_write) {
    WriteKVCachePtrKernel<<<num_kv_heads, 256, 0, stream>>>(
        k, v, k_cache, v_cache, static_cast<__half*>(k_cache_f16),
        static_cast<__half*>(v_cache_f16), layer_idx, d_pos, max_context,
        num_kv_heads, head_dim);
  }

  if ((head_dim == 256 || head_dim == 128) && num_kv_heads > 0 &&
      (num_heads % num_kv_heads) == 0) {
    if (k_cache != nullptr && v_cache != nullptr) {
      detail::RecordAttentionPath({"qwen", "decode_online_fp32_graph", false, num_heads, num_kv_heads, head_dim, 0, 1});
      if (head_dim == 256) {
        QwenDecodeOnlineAttentionPtrKernel<256><<<num_heads, 32, 0, stream>>>(
            q, gate, k_cache, v_cache, out_context, layer_idx, d_pos,
            max_context, num_heads, num_kv_heads);
      } else {
        QwenDecodeOnlineAttentionPtrKernel<128><<<num_heads, 32, 0, stream>>>(
            q, gate, k_cache, v_cache, out_context, layer_idx, d_pos,
            max_context, num_heads, num_kv_heads);
      }
    } else {
      detail::RecordAttentionPath({"qwen", "decode_online_fp16_graph", false, num_heads, num_kv_heads, head_dim, 0, 1});
      if (head_dim == 256) {
        QwenDecodeOnlineAttentionHalfPtrKernel<256>
            <<<num_heads, 32, 0, stream>>>(
                q, gate, static_cast<const __half*>(k_cache_f16),
                static_cast<const __half*>(v_cache_f16), out_context, layer_idx,
                d_pos, max_context, num_heads, num_kv_heads);
      } else if (split_k_scratch != nullptr) {
        detail::RecordAttentionPath({"qwen", "decode_splitk_fp16_graph", false, num_heads, num_kv_heads, head_dim, 0, 1});
        QwenDecodeSplitKAttentionHalf128PartialsKernel
            <<<num_heads * kSplitK128Splits, 32, 0, stream>>>(
                q, static_cast<const __half*>(k_cache_f16),
                static_cast<const __half*>(v_cache_f16), split_k_scratch,
                layer_idx, d_pos, max_context, num_heads, num_kv_heads,
                kSplitK128Splits);
        QwenDecodeSplitKAttentionHalf128ReduceKernel
            <<<num_heads, 32, 0, stream>>>(
                gate, split_k_scratch, out_context, num_heads,
                kSplitK128Splits);
      } else {
        detail::RecordAttentionPath({"qwen", "decode_tiled_fp16_graph", false, num_heads, num_kv_heads, head_dim, 0, 1});
        QwenDecodeTiledAttentionHalf128Kernel<<<num_heads, 256, 0, stream>>>(
                q, gate, static_cast<const __half*>(k_cache_f16),
                static_cast<const __half*>(v_cache_f16), out_context, layer_idx,
                d_pos, max_context, num_heads, num_kv_heads);
      }
    }
  } else {
    detail::RecordAttentionPath({"qwen", "decode_none_graph", true, num_heads, num_kv_heads, head_dim, 0, 1});
  }
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
