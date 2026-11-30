// SPDX-License-Identifier: MIT
// U1 audit, DeepSeek-copy translation unit. The DeepSeek V4 Flash
// vendored MMQ copy (kernels/rocm/mmq/vecdotq.hip.hpp) lives at global
// scope in production (ds4_mmq.hip.cpp), while the Flash-Next copy is
// wrapped in namespace qfn_mmq; both copies' ggml-common.h share an
// include guard, so the two can never be included in one TU. This
// file mirrors the production arrangement and exposes plain C entry
// points for the audit harness in mmq_iq_vecdot_audit_test.hip.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common.hip.hpp"
#include "vecdotq.hip.hpp"

namespace {

__global__ void VecdotDsKernel(int type, const unsigned char* blocks,
                               const block_q8_1* act, float* out,
                               int nblocks) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  float sum = 0.0F;
  for (int iqs = 0; iqs < 16; iqs += 2) {
    switch (type) {
      case 0: sum += vec_dot_iq2_xxs_q8_1(blocks, act, b, iqs); break;
      case 1: sum += vec_dot_iq2_xs_q8_1(blocks, act, b, iqs); break;
    }
  }
  out[b] = sum;
}

__global__ void DumpTablesDsKernel(std::uint64_t* iq2xs,
                                   std::uint8_t* ksigns) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 512) iq2xs[i] = iq2xs_grid[i];
  if (i < 128) ksigns[i] = ksigns_iq2xs[i];
}

bool Fail(hipError_t e, const char* what) {
  if (e == hipSuccess) return false;
  std::fprintf(stderr, "DS HIP error at %s: %s\n", what,
               hipGetErrorString(e));
  return true;
}

}  // namespace

// type: 0 = IQ2_XXS, 1 = IQ2_XS. h_act points to 8 block_q8_1 records
// (36 bytes each) in the caller's layout, byte-identical to this
// copy's block_q8_1. Returns 0 on success.
extern "C" int u1_ds_vecdot(int type, const unsigned char* h_blocks,
                            std::size_t block_bytes, const void* h_act,
                            float* h_out, int n) {
  unsigned char* d_blocks = nullptr;
  block_q8_1* d_act = nullptr;
  float* d_out = nullptr;
  const std::size_t blocks_size = block_bytes * static_cast<std::size_t>(n);
  if (Fail(hipMalloc(&d_blocks, blocks_size), "malloc")) return 1;
  if (Fail(hipMalloc(&d_act, sizeof(block_q8_1) * 8), "malloc")) return 1;
  if (Fail(hipMalloc(&d_out, sizeof(float) * n), "malloc")) return 1;
  if (Fail(hipMemcpy(d_blocks, h_blocks, blocks_size,
                     hipMemcpyHostToDevice), "copy"))
    return 1;
  if (Fail(hipMemcpy(d_act, h_act, sizeof(block_q8_1) * 8,
                     hipMemcpyHostToDevice), "copy"))
    return 1;
  VecdotDsKernel<<<(n + 255) / 256, 256>>>(type, d_blocks, d_act, d_out, n);
  if (Fail(hipGetLastError(), "launch")) return 1;
  if (Fail(hipDeviceSynchronize(), "sync")) return 1;
  if (Fail(hipMemcpy(h_out, d_out, sizeof(float) * n,
                     hipMemcpyDeviceToHost), "copy"))
    return 1;
  hipFree(d_blocks);
  hipFree(d_act);
  hipFree(d_out);
  return 0;
}

extern "C" int u1_ds_tables(std::uint64_t* h_iq2xs, std::uint8_t* h_ksigns) {
  std::uint64_t* d_xs = nullptr;
  std::uint8_t* d_ks = nullptr;
  if (Fail(hipMalloc(&d_xs, sizeof(std::uint64_t) * 512), "malloc"))
    return 1;
  if (Fail(hipMalloc(&d_ks, 128), "malloc")) return 1;
  DumpTablesDsKernel<<<2, 256>>>(d_xs, d_ks);
  if (Fail(hipDeviceSynchronize(), "sync")) return 1;
  if (Fail(hipMemcpy(h_iq2xs, d_xs, sizeof(std::uint64_t) * 512,
                     hipMemcpyDeviceToHost), "copy"))
    return 1;
  if (Fail(hipMemcpy(h_ksigns, d_ks, 128, hipMemcpyDeviceToHost), "copy"))
    return 1;
  hipFree(d_xs);
  hipFree(d_ks);
  return 0;
}
