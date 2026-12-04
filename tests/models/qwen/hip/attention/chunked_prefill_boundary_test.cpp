// F16-080: chunked-prefill attention boundary cases for the qwen
// family. A chunked prefill calls the batched attention entry once
// per chunk with a nonzero start_pos; the seams at 1023/1024,
// 4095/4096 and at tile edges are where start_pos arithmetic
// (cache slot, causal limit, tile phase) goes off by one.
//
// Oracle: ONE monolithic LaunchBatchedAttentionTile call over the
// whole window (and LaunchQwenWmmaAttention on the shape that
// admits it). Chunked: the same window served in chunks. Gate:
// the packed F16 KV caches must be BIT-IDENTICAL (cache diff
// exactly 0, the backend_ops_test standard), every row's output
// must agree with the oracle at cosine >= 0.9999 with max abs diff
// < 5e-3 (the filed chunked-tile band), and the rows at seam-1,
// seam, seam+1 are tracked and reported by absolute position.
// Windows start at a nonzero start_pos over a zeroed prefix cache:
// oracle and chunked read identical prefix bytes, so any divergence
// is seam arithmetic, not prefix content.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#include "src/core/hip/hip_utils.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

namespace {
constexpr std::uint32_t kMaxContext = 8192;
constexpr std::uint32_t kLayers = 2;
constexpr double kCosGate = 0.9999;
constexpr float kDiffGate = 5e-3F;
int failures = 0;
double worst_cos = 1.0;
float worst_diff = 0;
char worst_tag[160] = "";

double Cosine(const float* a, const float* b, std::size_t n) {
  double da = 0.0, db = 0.0, dd = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    da += double(a[i]) * a[i]; db += double(b[i]) * b[i]; dd += double(a[i]) * b[i];
  }
  return dd / std::sqrt(da * db);
}
float Pat(std::size_t i, std::uint32_t seed, float amp, float freq) {
  return amp * std::sin(static_cast<float>((i + seed * 977) % 751) * freq);
}
struct Shape { std::uint32_t heads, kv, dim; const char* name; bool wmma; };

void CheckWindow(const Shape& s, bool wmma, std::uint32_t layer,
                 std::uint32_t start, const std::vector<std::uint32_t>& chunks,
                 const char* tag) {
  std::uint32_t n = 0; for (auto c : chunks) n += c;
  const std::size_t qw = std::size_t{s.heads} * s.dim;
  const std::size_t kvw = std::size_t{s.kv} * s.dim;
  const std::size_t cache_elems = std::size_t{s.kv} * kMaxContext * s.dim;
  float *dq=nullptr,*dk=nullptr,*dv=nullptr,*dkc=nullptr,*dvc=nullptr;
  float *dkc2=nullptr,*dvc2=nullptr,*dout=nullptr,*dout2=nullptr;
  void *df=nullptr,*dvf=nullptr,*df2=nullptr,*dvf2=nullptr;
  HIP_CHECK(hipMalloc(&dq, n*qw*4)); HIP_CHECK(hipMalloc(&dk, n*kvw*4));
  HIP_CHECK(hipMalloc(&dv, n*kvw*4));
  HIP_CHECK(hipMalloc(&dkc, cache_elems*4)); HIP_CHECK(hipMalloc(&dvc, cache_elems*4));
  HIP_CHECK(hipMalloc(&dkc2, cache_elems*4)); HIP_CHECK(hipMalloc(&dvc2, cache_elems*4));
  HIP_CHECK(hipMalloc(&df, cache_elems*2)); HIP_CHECK(hipMalloc(&dvf, cache_elems*2));
  HIP_CHECK(hipMalloc(&df2, cache_elems*2)); HIP_CHECK(hipMalloc(&dvf2, cache_elems*2));
  HIP_CHECK(hipMalloc(&dout, n*qw*4)); HIP_CHECK(hipMalloc(&dout2, n*qw*4));
  std::vector<float> hq(n*qw), hk(n*kvw), hv(n*kvw);
  for (std::size_t i=0;i<hq.size();++i) hq[i]=Pat(i, layer+1+start, 0.10F, 0.023F);
  for (std::size_t i=0;i<hk.size();++i){ hk[i]=Pat(i, layer+11+start, 0.07F, 0.013F); hv[i]=Pat(i, layer+21+start, 0.20F, 0.017F); }
  HIP_CHECK(hipMemcpy(dq,hq.data(),hq.size()*4,hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dk,hk.data(),hk.size()*4,hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dv,hv.data(),hv.size()*4,hipMemcpyHostToDevice));
  auto launch = [&](float* kc,float* vc,void* kf,void* vf,float* out,
                    std::uint32_t off,std::uint32_t cnt,std::uint32_t spos)->bool{
    if (wmma) return gufo::hip::LaunchQwenWmmaAttention(
        dq+off*qw, dk+off*kvw, dv+off*kvw, nullptr, kc, vc, kf, vf, out+off*qw,
        0, spos, cnt, kMaxContext, s.heads, s.kv, s.dim, nullptr);
    return gufo::hip::LaunchBatchedAttentionTile(
        dq+off*qw, dk+off*kvw, dv+off*kvw, nullptr, kc, vc, kf, vf, out+off*qw,
        0, spos, cnt, kMaxContext, s.heads, s.kv, s.dim, nullptr);
  };
  for (void* p : {static_cast<void*>(dkc),static_cast<void*>(dvc),static_cast<void*>(dkc2),static_cast<void*>(dvc2)}) HIP_CHECK(hipMemset(p,0,cache_elems*4));
  for (void* p : {df,dvf,df2,dvf2}) HIP_CHECK(hipMemset(p,0,cache_elems*2));
  if (!launch(dkc,dvc,df,dvf,dout,0,n,start)) { std::cerr<<"BND80 FAIL "<<s.name<<" "<<tag<<" oracle rejected\n"; ++failures; }
  HIP_CHECK(hipDeviceSynchronize());
  std::uint32_t off=0;
  for (std::uint32_t cs : chunks) {
    if (!launch(dkc2,dvc2,df2,dvf2,dout2,off,cs,start+off)) { std::cerr<<"BND80 FAIL "<<s.name<<" "<<tag<<" chunk at "<<(start+off)<<" rejected\n"; ++failures; }
    HIP_CHECK(hipDeviceSynchronize());
    off+=cs;
  }
  std::vector<float> o1(n*qw), o2(n*qw);
  HIP_CHECK(hipMemcpy(o1.data(),dout,o1.size()*4,hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(o2.data(),dout2,o2.size()*4,hipMemcpyDeviceToHost));
  std::vector<std::uint16_t> c1(cache_elems), c2(cache_elems), w1(cache_elems), w2(cache_elems);
  HIP_CHECK(hipMemcpy(c1.data(),df,c1.size()*2,hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(c2.data(),df2,c2.size()*2,hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(w1.data(),dvf,w1.size()*2,hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(w2.data(),dvf2,w2.size()*2,hipMemcpyDeviceToHost));
  if (std::memcmp(c1.data(),c2.data(),cache_elems*2)!=0 || std::memcmp(w1.data(),w2.data(),cache_elems*2)!=0) {
    std::cerr<<"BND80 FAIL "<<s.name<<" "<<tag<<" layer "<<layer<<": chunked F16 cache != oracle cache\n"; ++failures;
  }
  for (std::uint32_t t=0;t<n;++t) {
    const double c = Cosine(&o1[t*qw], &o2[t*qw], qw);
    float md=0; for (std::size_t i=0;i<qw;++i) md=std::max(md, std::abs(o1[t*qw+i]-o2[t*qw+i]));
    char buf[160]; std::snprintf(buf,sizeof(buf),"%s/%s layer %u abs-pos %u", s.name, tag, layer, start+t);
    if (c<worst_cos){ worst_cos=c; std::snprintf(worst_tag,sizeof(worst_tag),"%s",buf); }
    if (md>worst_diff) worst_diff=md;
    if (c<kCosGate || md>=kDiffGate || !std::isfinite(c)) {
      std::cerr<<"BND80 FAIL "<<buf<<" cosine "<<c<<" maxdiff "<<md<<"\n"; ++failures;
    }
  }
  for (void* p : {static_cast<void*>(dq),static_cast<void*>(dk),static_cast<void*>(dv),static_cast<void*>(dkc),static_cast<void*>(dvc),static_cast<void*>(dkc2),static_cast<void*>(dvc2),df,dvf,df2,dvf2,static_cast<void*>(dout),static_cast<void*>(dout2)}) HIP_CHECK(hipFree(p));
  std::cout<<"BND80 "<<s.name<<" "<<(wmma?"wmma":"tile")<<" "<<tag<<" layer "<<layer<<" window ["<<start<<","<<(start+n)<<") done, worst cos "<<worst_cos<<" worst diff "<<worst_diff<<"\n";
}

void RunShape(const Shape& s) {
  const int variants = s.wmma ? 2 : 1;
  for (int v=0; v<variants; ++v) {
    for (std::uint32_t layer=0; layer<kLayers; ++layer) {
      CheckWindow(s, v==1, layer, 1000, {24,24}, "seam-1024");
      CheckWindow(s, v==1, layer, 4072, {24,24}, "seam-4096");
      CheckWindow(s, v==1, layer, 992, {16,16,16}, "tile16-1024");
      CheckWindow(s, v==1, layer, 4064, {32,32}, "tile32-4096");
      CheckWindow(s, v==1, layer, 1020, {1,7,16,17,3}, "ragged-1024");
    }
  }
}
}  // namespace
int main() {
  RunShape({32, 8, 128, "qwen-zen-32/8/128", false});
  RunShape({24, 4, 256, "qwen-24/4/256", true});
  std::cout<<"BND80 qwen worst cosine "<<worst_cos<<" at "<<worst_tag<<" worst diff "<<worst_diff<<"\n";
  if (failures!=0){ std::cout<<"QWEN CHUNKED-PREFILL BOUNDARY: FAIL ("<<failures<<" legs)\n"; return 1; }
  std::cout<<"QWEN CHUNKED-PREFILL BOUNDARY: PASS\n"; return 0;
}
#else
int main() { return 77; }
#endif
