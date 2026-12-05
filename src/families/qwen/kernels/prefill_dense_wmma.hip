#if defined(ENGINE_ENABLE_HIP) || defined(WMMA_BENCH_STANDALONE)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/families/qwen/kernels/ops/prefill_dense_wmma.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "src/families/qwen/hip_common/gemm_dispatch_rules.hpp"
#endif

namespace gufo::hip {
namespace {
using v16bf = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f WmmaHalf(v16bf a, v16bf b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
// Swizzled LDS pair, mirrored from prefill_fp16.hip (F16-088 baseline
// inherits the quant GEMM's LDS permute + 128-bit fragment loads).
__device__ __forceinline__ v16bf LoadSwizzled(const short* p) {
  union {
    v16bf f;
    uint4 q[2];
  } bits;
  const unsigned row = threadIdx.x & 15, shift = (row ^ (row >> 2)) & 1;
  bits.q[0] = reinterpret_cast<const uint4*>(p)[shift];
  bits.q[1] = reinterpret_cast<const uint4*>(p)[shift ^ 1];
  return bits.f;
}
__device__ __forceinline__ void StoreSwizzled(short* p, uint4 lo, uint4 hi,
                                              unsigned row) {
  const unsigned shift = (row ^ (row >> 2)) & 1;
  reinterpret_cast<uint4*>(p)[shift] = lo;
  reinterpret_cast<uint4*>(p)[shift ^ 1] = hi;
}
using BufferRsrc = __amdgpu_buffer_rsrc_t;
__device__ __forceinline__ BufferRsrc MakeRsrc(const void* ptr,
                                               std::uint32_t bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(ptr), 0,
                                           static_cast<int>(bytes),
                                           0x11000000);
}
__device__ __forceinline__ uint4 BufLoad128(BufferRsrc rsrc, int byte_off) {
  using v4u = __attribute__((__vector_size__(4 * sizeof(unsigned)))) unsigned;
  const v4u v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, byte_off, 0, 0);
  uint4 out;
  __builtin_memcpy(&out, &v, 16);
  return out;
}

// Dense F16 WMMA GEMM: Y[batch][m] = X[batch][k] * W[m][k]^T.
// LDS modes: 0 = swizzle/permute (quant GEMM scheme), 1 = padded rows.
template<int BM, int BN, int BKs, int WM, int WN, bool DB, int LDS_MODE,
         bool DESC, bool COPY128, int GROUP_SHIFT, bool IGLP, bool Complete>
__launch_bounds__(WM * WN * 32) __global__ void DenseWmmaGemmKernel(
    const short* __restrict__ w, const short* __restrict__ x,
    float* __restrict__ y, int batch, int m, int k) {
  constexpr int kThreads = WM * WN * 32;
  constexpr int WRS = (BM / 16) / WM;
  constexpr int WTS = (BN / 16) / WN;
  constexpr int kStages = DB ? 2 : 1;
  constexpr int kRowStride = (LDS_MODE == 1) ? 24 : 16;
  constexpr int PFA = (BM * BKs + kThreads - 1) / kThreads;
  constexpr int PFB = (BN * BKs + kThreads - 1) / kThreads;
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(PFA >= 1 && PFB >= 1);

  __shared__ short s_a[kStages][BKs * BM * kRowStride];
  __shared__ short s_b[kStages][BKs * BN * kRowStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / 32;
  const int lane = tid % 32;
  const int sl = lane & 15;
  const int hi = lane / 16;
  const int wr = wave / WN;
  const int wt = wave % WN;

  unsigned row_tile = blockIdx.y, token_tile = blockIdx.x;
  {
    constexpr unsigned group = 1U << GROUP_SHIFT;
    unsigned first = (blockIdx.y >> GROUP_SHIFT) << GROUP_SHIFT;
    unsigned within = (blockIdx.y & (group - 1)) * gridDim.x + blockIdx.x;
    unsigned rows = min(group, gridDim.y - first);
    row_tile = first + within % rows;
    token_tile = within / rows;
  }
  const int r_block = static_cast<int>(row_tile) * BM;
  const int t_block = static_cast<int>(token_tile) * BN;
  const int ksteps = k / 16;

  const short* w_row[PFA];
#pragma unroll
  for (int p = 0; p < PFA; ++p) {
    const int row = ((p * kThreads) + tid) / BKs;
    const int r = r_block + row;
    w_row[p] = w + static_cast<std::size_t>(
                       (Complete || r < m) ? r : (m - 1)) *
                       static_cast<std::size_t>(k);
  }
  const short* x_row[PFB];
#pragma unroll
  for (int p = 0; p < PFB; ++p) {
    const int t = t_block + (((p * kThreads) + tid) / BKs);
    x_row[p] = x + static_cast<std::size_t>(
                       (Complete || t < batch) ? t : (batch - 1)) *
                       static_cast<std::size_t>(k);
  }
  const BufferRsrc w_rsrc = DESC ? MakeRsrc(w, static_cast<std::uint32_t>(
                              static_cast<std::size_t>(m) * k * 2))
                            : MakeRsrc(nullptr, 0);
  const BufferRsrc x_rsrc = DESC ? MakeRsrc(x, static_cast<std::uint32_t>(
                              static_cast<std::size_t>(batch) * k * 2))
                            : MakeRsrc(nullptr, 0);

  uint4 ra[PFA][2], rb[PFB][2];
  const auto load_seg = [&](const short* base, int kk, uint4 out[2]) {
    const short* src = base + static_cast<std::size_t>(kk) * 16;
    if constexpr (COPY128) {
      out[0] = *reinterpret_cast<const uint4*>(src);
      out[1] = *reinterpret_cast<const uint4*>(src + 8);
    } else {
      short tmp[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) tmp[i] = src[i];
      __builtin_memcpy(out, tmp, 32);
    }
  };
  const auto fetch = [&](int ks0) {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int idx = p * kThreads + tid, kk = ks0 + idx % BKs;
      if (idx < BM * BKs && (Complete || kk < ksteps)) {
        if constexpr (DESC) {
          const std::size_t elem =
              static_cast<std::size_t>(w_row[p] - w) +
              static_cast<std::size_t>(kk) * 16;
          ra[p][0] = BufLoad128(w_rsrc, static_cast<int>(elem * 2));
          ra[p][1] = BufLoad128(w_rsrc, static_cast<int>(elem * 2 + 16));
        } else {
          load_seg(w_row[p], kk, ra[p]);
        }
      } else {
        ra[p][0] = make_uint4(0, 0, 0, 0);
        ra[p][1] = make_uint4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, kk = ks0 + idx % BKs;
      if (idx < BN * BKs && (Complete || kk < ksteps)) {
        if constexpr (DESC) {
          const std::size_t elem =
              static_cast<std::size_t>(x_row[p] - x) +
              static_cast<std::size_t>(kk) * 16;
          rb[p][0] = BufLoad128(x_rsrc, static_cast<int>(elem * 2));
          rb[p][1] = BufLoad128(x_rsrc, static_cast<int>(elem * 2 + 16));
        } else {
          load_seg(x_row[p], kk, rb[p]);
        }
      } else {
        rb[p][0] = make_uint4(0, 0, 0, 0);
        rb[p][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  const auto commit = [&](int stage) {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int idx = p * kThreads + tid, row = idx / BKs, ks = idx % BKs;
      if (idx < BM * BKs) {
        if constexpr (LDS_MODE == 1) {
          short* dst = &s_a[stage][(ks * BM + row) * kRowStride];
          reinterpret_cast<uint4*>(dst)[0] = ra[p][0];
          reinterpret_cast<uint4*>(dst)[1] = ra[p][1];
        } else {
          const int placed = row ^ (ks & 3);
          short* dst = &s_a[stage][(ks * BM + placed) * 16];
          StoreSwizzled(dst, ra[p][0], ra[p][1], row);
        }
      }
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, row = idx / BKs, ks = idx % BKs;
      if (idx < BN * BKs) {
        if constexpr (LDS_MODE == 1) {
          short* dst = &s_b[stage][(ks * BN + row) * kRowStride];
          reinterpret_cast<uint4*>(dst)[0] = rb[p][0];
          reinterpret_cast<uint4*>(dst)[1] = rb[p][1];
        } else {
          const int placed = row ^ (ks & 3);
          short* dst = &s_b[stage][(ks * BN + placed) * 16];
          StoreSwizzled(dst, rb[p][0], rb[p][1], row);
        }
      }
    }
  };
  const auto load_frag = [&](const short* stage_base, int total_rows, int ks,
                             int row) -> v16bf {
    if constexpr (LDS_MODE == 1) {
      const short* p = stage_base + (ks * total_rows + row) * kRowStride;
      union {
        v16bf f;
        uint4 q[2];
      } bits;
      bits.q[0] = reinterpret_cast<const uint4*>(p)[0];
      bits.q[1] = reinterpret_cast<const uint4*>(p)[1];
      return bits.f;
    } else {
      return LoadSwizzled(stage_base + (ks * total_rows + row) * 16);
    }
  };

  v8f acc[WRS][WTS] = {};
  const auto compute = [&](int stage) {
#pragma unroll
    for (int ks = 0; ks < BKs; ++ks) {
      struct Fragment {
        v16bf v;
      } a[WRS];
#pragma unroll
      for (int i = 0; i < WRS; ++i) {
        const int row =
            (wr * WRS + i) * 16 + (LDS_MODE == 1 ? sl : (sl ^ (ks & 3)));
        a[i].v = load_frag(s_a[stage], BM, ks, row);
      }
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const int brow =
            (wt * WTS + j) * 16 + (LDS_MODE == 1 ? sl : (sl ^ (ks & 3)));
        const v16bf b = load_frag(s_b[stage], BN, ks, brow);
#pragma unroll
        for (int i = 0; i < WRS; ++i) acc[i][j] = WmmaHalf(b, a[i].v, acc[i][j]);
      }
    }
    if constexpr (IGLP) __builtin_amdgcn_iglp_opt(0);
  };

  fetch(0);
  commit(0);
  __syncthreads();
  int stage = 0;
  for (int ks0 = 0; ks0 < ksteps; ks0 += BKs) {
    const bool has_next = ks0 + BKs < ksteps;
    if constexpr (DB) {
      if (has_next) fetch(ks0 + BKs);
      compute(stage);
      if (has_next) {
        __syncthreads();
        commit(stage ^ 1);
        __syncthreads();
        stage ^= 1;
      }
    } else {
      if (has_next) fetch(ks0 + BKs);
      compute(stage);
      if (has_next) {
        __syncthreads();
        commit(0);
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int i = 0; i < WRS; ++i) {
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
      const int row = r_block + ((wr * WRS + i) * 16) + sl;
      const int t0 = t_block + ((wt * WTS + j) * 16);
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int token = t0 + 2 * l + hi;
        if (Complete || (row < m && token < batch))
          y[static_cast<std::size_t>(token) * m + row] = acc[i][j][l];
      }
    }
  }
}

template<int BM, int BN, int BKs, int WM, int WN, bool DB, int LDS_MODE,
         bool DESC, bool COPY128, int GROUP_SHIFT, bool IGLP>
void LaunchVariant(const short* w, const short* x, float* y, int batch, int m,
                   int k, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>((batch + BN - 1) / BN),
                  static_cast<unsigned>((m + BM - 1) / BM));
  constexpr int kThreads = WM * WN * 32;
  if (m % BM == 0 && batch % BN == 0) {
    DenseWmmaGemmKernel<BM, BN, BKs, WM, WN, DB, LDS_MODE, DESC, COPY128,
                        GROUP_SHIFT, IGLP, true>
        <<<grid, kThreads, 0, stream>>>(w, x, y, batch, m, k);
  } else {
    DenseWmmaGemmKernel<BM, BN, BKs, WM, WN, DB, LDS_MODE, DESC, COPY128,
                        GROUP_SHIFT, IGLP, false>
        <<<grid, kThreads, 0, stream>>>(w, x, y, batch, m, k);
  }
}
}  // namespace

void LaunchBatchedDenseGEMMF16Variant(int variant, const void* weights_f16,
                                      const void* input_f16, float* output,
                                      std::size_t batch, std::size_t m,
                                      std::size_t k, hipStream_t stream) {
  if (batch == 0 || m == 0 || k == 0) return;
  if (k % 16 != 0) throw std::runtime_error("dense WMMA GEMM: k % 16 != 0");
  const auto* w = static_cast<const short*>(weights_f16);
  const auto* x = static_cast<const short*>(input_f16);
  const int b = static_cast<int>(batch), mm = static_cast<int>(m),
            kk = static_cast<int>(k);
  switch (variant) {
    case 0: LaunchVariant<128,128,4,4,4,false,0,false,false,3,false>(w,x,output,b,mm,kk,stream); break;
    case 1: LaunchVariant<128,128,4,4,4,false,0,false,true,3,false>(w,x,output,b,mm,kk,stream); break;
    case 2: LaunchVariant<256,256,4,8,4,false,0,false,true,3,false>(w,x,output,b,mm,kk,stream); break;
    case 3: LaunchVariant<128,128,4,4,4,true,0,false,true,3,false>(w,x,output,b,mm,kk,stream); break;
    case 4: LaunchVariant<128,128,4,4,4,false,1,false,true,3,false>(w,x,output,b,mm,kk,stream); break;
    case 5: LaunchVariant<256,256,4,8,4,false,0,true,true,3,false>(w,x,output,b,mm,kk,stream); break;
    case 6: LaunchVariant<128,128,8,4,4,false,0,false,true,3,false>(w,x,output,b,mm,kk,stream); break;
    case 7: LaunchVariant<256,256,4,8,4,false,0,false,true,5,false>(w,x,output,b,mm,kk,stream); break;
    case 8: LaunchVariant<256,256,4,8,4,false,0,false,true,5,true>(w,x,output,b,mm,kk,stream); break;
    case 9: LaunchVariant<128,128,4,4,4,true,0,false,true,5,true>(w,x,output,b,mm,kk,stream); break;
    case 10: LaunchVariant<128,128,4,4,4,false,0,false,true,5,true>(w,x,output,b,mm,kk,stream); break;
    default: throw std::runtime_error("dense WMMA GEMM: bad variant");
  }
}
void LaunchBatchedDenseGEMMF16(const void* weights_f16, const void* input_f16,
                               float* output, std::size_t batch, std::size_t m,
                               std::size_t k, hipStream_t stream) {
  // F16-089: per-shape variant from the measured dispatch table
  // (hip_common/gemm_dispatch_rules.hpp); the standalone bench build
  // has no route headers and keeps the adopted production variant.
#if defined(ENGINE_ENABLE_HIP)
  const int variant =
      ::gufo::models::qwen::ResolveDenseGemmDispatch(batch, m, k)
          .wmma_variant;
  LaunchBatchedDenseGEMMF16Variant(variant >= 0 ? variant
                                                : kDenseWmmaProductionVariant,
                                   weights_f16, input_f16, output, batch, m,
                                   k, stream);
#else
  LaunchBatchedDenseGEMMF16Variant(kDenseWmmaProductionVariant, weights_f16,
                                   input_f16, output, batch, m, k, stream);
#endif
}
}  // namespace gufo::hip
#endif
