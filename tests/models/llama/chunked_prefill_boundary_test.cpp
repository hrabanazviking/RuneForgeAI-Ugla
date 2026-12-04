// F16-080: chunked-prefill attention boundary cases for the llama
// family. Chunked prefill serves a prompt in chunks; the positions
// where one chunk ends and the next begins (1023/1024, 4095/4096,
// and tile edges) are the classic off-by-one habitat: a store that
// lands one slot early/late, or an attend that sees one key too
// many/few, passes everywhere except exactly at the seam.
//
// Oracle: the MONOLITHIC pattern -- one batched LaunchLlamaStoreKv
// for the whole window, then per-token LaunchLlamaAttention (the
// F16-079 prefill pattern). The CHUNKED pattern stores and attends
// chunk by chunk, interleaved exactly as a chunked-prefill server
// does (chunk 2 is not yet in the cache while chunk 1 attends).
// Gate (oracle-exact): the two final KV caches must be BIT-
// IDENTICAL, and every token's attention output -- above all the
// tokens at boundary-1, boundary, boundary+1 -- must be BIT-
// IDENTICAL to the monolithic oracle (same kernel, same cache
// bytes, same position: any difference is a seam defect, not
// rounding). Outputs are sentinel-filled before every launch.
//
// DEFECT FOUND BY THIS TEST (fixed in-slice under the bug law,
// see F16-080_RECORD.md): StoreKvKernel had no bounds guard, so
// grid-roundup threads wrote a spurious row at pos0+tokens. The
// ragged-1024 window at head_dim 64 caught it: the final 3-token
// chunk left a garbage row at position 1064, one past the window.
// The full-cache bit-compare below is what catches this class.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/families/llama/kernels/ops.hpp"
#include <hip/hip_runtime.h>

namespace {
int failures = 0;
constexpr std::uint32_t kCtx = 8192;
constexpr std::uint32_t kHeads = 8;
constexpr std::uint32_t kKv = 2;
constexpr float kSentinel = 1.0e30F;

bool Attend(const float* q, const float* kc, const float* vc,
            std::uint32_t dim, std::uint32_t pos, float* out,
            std::vector<float>& host_out) {
  std::vector<float> sentinel(host_out.size(), kSentinel);
  hipMemcpy(out, sentinel.data(), host_out.size() * 4,
            hipMemcpyHostToDevice);
  const bool ok = gufo::llama_hip::LaunchLlamaAttention(
      q, kc, vc, kHeads, kKv, dim, pos, kCtx, out, nullptr);
  hipDeviceSynchronize();
  hipMemcpy(host_out.data(), out, host_out.size() * 4,
            hipMemcpyDeviceToHost);
  return ok;
}

// One window [pos0, pos0+n) split into chunks at the given sizes.
void CheckWindow(std::uint32_t dim, std::uint32_t layer,
                 std::uint32_t pos0, const std::vector<std::uint32_t>& chunks,
                 const char* tag) {
  std::uint32_t n = 0;
  for (auto c : chunks) n += c;
  const std::size_t qw = std::size_t{kHeads} * dim;
  const std::size_t kvw = std::size_t{kKv} * dim;
  const std::size_t cache_elems = std::size_t{kKv} * kCtx * dim;
  float *dq = nullptr, *dk = nullptr, *dv = nullptr;
  float *kca = nullptr, *vca = nullptr, *kcb = nullptr, *vcb = nullptr;
  float* dout = nullptr;
  hipMalloc(reinterpret_cast<void**>(&dq), n * qw * 4);
  hipMalloc(reinterpret_cast<void**>(&dk), n * kvw * 4);
  hipMalloc(reinterpret_cast<void**>(&dv), n * kvw * 4);
  hipMalloc(reinterpret_cast<void**>(&kca), cache_elems * 4);
  hipMalloc(reinterpret_cast<void**>(&vca), cache_elems * 4);
  hipMalloc(reinterpret_cast<void**>(&kcb), cache_elems * 4);
  hipMalloc(reinterpret_cast<void**>(&vcb), cache_elems * 4);
  hipMalloc(reinterpret_cast<void**>(&dout), qw * 4);
  std::mt19937 rng(8000 + dim * 131 + layer * 1009 + pos0);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  std::vector<float> q(n * qw), kk(n * kvw), vv(n * kvw);
  for (auto& v : q) v = dist(rng);
  for (auto& v : kk) v = dist(rng);
  for (auto& v : vv) v = dist(rng);
  hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dk, kk.data(), kk.size() * 4, hipMemcpyHostToDevice);
  hipMemcpy(dv, vv.data(), vv.size() * 4, hipMemcpyHostToDevice);
  for (float* c : {kca, vca, kcb, vcb}) hipMemset(c, 0, cache_elems * 4);
  // Monolithic oracle.
  if (!gufo::llama_hip::LaunchLlamaStoreKv(dk, dv, kca, vca, kKv, dim, pos0,
                                           n, kCtx, nullptr)) {
    std::printf("BND80 %s dim %u: oracle store rejected\n", tag, dim);
    ++failures;
  }
  std::vector<std::vector<float>> oracle(n, std::vector<float>(qw));
  for (std::uint32_t t = 0; t < n; ++t) {
    if (!Attend(dq + t * qw, kca, vca, dim, pos0 + t, dout, oracle[t])) {
      std::printf("BND80 %s dim %u token %u: oracle attend rejected\n", tag,
                  dim, pos0 + t);
      ++failures;
    }
  }
  // Chunked: store chunk, attend its tokens, repeat.
  std::uint32_t off = 0;
  for (std::uint32_t cs : chunks) {
    if (!gufo::llama_hip::LaunchLlamaStoreKv(dk + off * kvw, dv + off * kvw,
                                             kcb, vcb, kKv, dim, pos0 + off,
                                             cs, kCtx, nullptr)) {
      std::printf("BND80 %s dim %u chunk at %u: store rejected\n", tag, dim,
                  pos0 + off);
      ++failures;
    }
    for (std::uint32_t t = off; t < off + cs; ++t) {
      std::vector<float> got(qw);
      if (!Attend(dq + t * qw, kcb, vcb, dim, pos0 + t, dout, got)) {
        std::printf("BND80 %s dim %u token %u: chunked attend rejected\n",
                    tag, dim, pos0 + t);
        ++failures;
        continue;
      }
      std::size_t sent = 0;
      for (float v : got) sent += (v == kSentinel) ? 1 : 0;
      if (sent != 0) {
        std::printf("BND80 %s dim %u token %u: %zu sentinel slots\n", tag,
                    dim, pos0 + t, sent);
        ++failures;
        continue;
      }
      if (std::memcmp(got.data(), oracle[t].data(), qw * 4) != 0) {
        std::size_t bad = 0;
        float md = 0;
        for (std::size_t i = 0; i < qw; ++i) {
          if (got[i] != oracle[t][i]) { ++bad; float d = got[i]-oracle[t][i]; if (d<0) d=-d; if (d>md) md=d; }
        }
        std::printf("BND80 %s dim %u token %u (abs pos %u): chunked != "
                    "oracle, %zu/%zu elems differ, max diff %g\n", tag, dim,
                    t, pos0 + t, bad, qw, md);
        ++failures;
      }
    }
    off += cs;
  }
  std::vector<float> ka(cache_elems), kb(cache_elems), va(cache_elems),
      vb(cache_elems);
  hipMemcpy(ka.data(), kca, cache_elems * 4, hipMemcpyDeviceToHost);
  hipMemcpy(kb.data(), kcb, cache_elems * 4, hipMemcpyDeviceToHost);
  hipMemcpy(va.data(), vca, cache_elems * 4, hipMemcpyDeviceToHost);
  hipMemcpy(vb.data(), vcb, cache_elems * 4, hipMemcpyDeviceToHost);
  if (std::memcmp(ka.data(), kb.data(), cache_elems * 4) != 0 ||
      std::memcmp(va.data(), vb.data(), cache_elems * 4) != 0) {
    std::printf("BND80 %s dim %u: chunked vs oracle caches differ\n", tag,
                dim);
    ++failures;
  }
  hipFree(dq); hipFree(dk); hipFree(dv);
  hipFree(kca); hipFree(vca); hipFree(kcb); hipFree(vcb); hipFree(dout);
  std::printf("BND80 %s dim %u layer %u window [%u,%u): done\n", tag, dim,
              layer, pos0, pos0 + n);
}

void CheckDim(std::uint32_t dim) {
  for (std::uint32_t layer = 0; layer < 2; ++layer) {
    // Seam exactly at 1024: chunk 1 ends at position 1023.
    CheckWindow(dim, layer, 1000, {24, 24}, "seam-1024");
    // Seam exactly at 4096.
    CheckWindow(dim, layer, 4072, {24, 24}, "seam-4096");
    // Tile edges: 16/32-wide tiles, odd remainder, single-token chunk.
    CheckWindow(dim, layer, 992, {16, 16, 16}, "tile16-1024");
    CheckWindow(dim, layer, 4064, {32, 32}, "tile32-4096");
    CheckWindow(dim, layer, 1020, {1, 7, 16, 17, 3}, "ragged-1024");
  }
}
}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  for (std::uint32_t dim : {64u, 128u, 256u, 512u}) CheckDim(dim);
  if (failures != 0) {
    std::printf("LLAMA CHUNKED-PREFILL BOUNDARY: FAIL (%d legs)\n", failures);
    return 1;
  }
  std::printf("LLAMA CHUNKED-PREFILL BOUNDARY: PASS\n");
  return 0;
}
