// F16-080: chunked-prefill attention boundary cases for the gemma4
// extension. Chunked prefill serves rows in chunks whose first
// positions land on seams: 1023/1024, 4095/4096, the sliding-window
// edge (512), the ring edge (768), and the kSplitRows (16) row-count
// seam where the Attention entry switches roads. Oracle: the
// single-row RowSplit decode road (F16-079's oracle) evaluated at
// the exact boundary positions over the same binary16 KV cache.
// Gate: per (layer, row, head) cosine >= 0.999 against the oracle
// (the filed WMMA-road band); rows at seam-1/seam/seam+1 are the
// rows under test, not a sample. Outputs are NaN-filled before
// every launch: a silent no-op fails the finiteness check.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <gufo/ext/experimental/hip_utils.hpp>
#include "hip/kernels.hpp"
#include "tests/check.hpp"
namespace k = gufo::models::gemma4::rocm;
using gemma4_test::Require;
namespace {
constexpr double kCosGate = 0.999;
constexpr std::uint32_t kLayers = 2;
double worst_cos = 1.0;
std::string worst_tag;
std::uint16_t ToHalf(float x) { const _Float16 h = static_cast<_Float16>(x); std::uint16_t b; std::memcpy(&b,&h,2); return b; }
template <class T> T* Device(const std::vector<T>& host) { T* p=nullptr; HIP_CHECK(hipMalloc(&p, host.size()*sizeof(T)+16)); HIP_CHECK(hipMemcpy(p, host.data(), host.size()*sizeof(T), hipMemcpyHostToDevice)); return p; }
struct Shape { std::uint32_t head_dim, heads, kv_heads, window, ring; const char* name; };
std::vector<float> RunRows(const Shape& s, const std::vector<float>& q, const std::vector<std::uint16_t>& kc, const std::vector<std::uint16_t>& vc, std::uint32_t rows, std::uint32_t first_position, std::uint32_t max_keys) {
  float* dq = Device(q); auto* dk = Device(kc); auto* dv = Device(vc);
  std::vector<float> out(std::size_t{rows}*s.heads*s.head_dim, NAN);
  float* dout = Device(out);
  std::vector<float> partials(k::AttentionPartialFloats(rows, s.heads, s.head_dim, max_keys));
  float* dpart = Device(partials);
  k::AttentionArgs a{}; a.q=dq; a.k_cache=dk; a.v_cache=dv; a.out=dout; a.partials=dpart;
  a.rows=rows; a.heads=s.heads; a.kv_heads=s.kv_heads; a.head_dim=s.head_dim;
  a.first_position=first_position; a.shared_position=false;
  a.key_limit=std::numeric_limits<std::uint32_t>::max(); a.window=s.window; a.ring=s.ring;
  k::Attention(a, nullptr); HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(out.data(), dout, out.size()*4, hipMemcpyDeviceToHost));
  for (void* p : {static_cast<void*>(dq),static_cast<void*>(dk),static_cast<void*>(dv),static_cast<void*>(dout),static_cast<void*>(dpart)}) HIP_CHECK(hipFree(p));
  return out;
}
double Cosine(const float* a, const float* b, std::size_t n) { double da=0,db=0,dd=0; for (std::size_t i=0;i<n;++i){da+=double(a[i])*a[i];db+=double(b[i])*b[i];dd+=double(a[i])*b[i];} return dd/std::sqrt(da*db); }
void CheckWindow(const Shape& s, std::uint32_t first, std::uint32_t rows, const char* tag, std::mt19937& rng) {
  const std::uint32_t D = s.head_dim;
  const std::uint32_t last = first + rows - 1;
  const std::uint32_t max_keys = last + 1;
  const std::uint32_t slots = s.ring != 0 ? s.ring : max_keys;
  for (std::uint32_t layer=0; layer<kLayers; ++layer) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> q(std::size_t{rows}*s.heads*D);
    for (float& v : q) v = normal(rng)*0.35F;
    std::vector<std::uint16_t> kc(std::size_t{slots}*s.kv_heads*D), vc(kc.size());
    for (auto& v : kc) v = ToHalf(normal(rng));
    for (auto& v : vc) v = ToHalf(normal(rng));
    const auto pre = RunRows(s, q, kc, vc, rows, first, max_keys);
    for (std::uint32_t r=0; r<rows; ++r) {
      std::vector<float> q1(q.begin()+std::size_t{r}*s.heads*D, q.begin()+std::size_t{r+1}*s.heads*D);
      const auto dec = RunRows(s, q1, kc, vc, 1, first+r, max_keys);
      for (float v : dec) Require(std::isfinite(v), std::string(s.name)+" "+tag+": oracle row not finite");
      for (float v : {pre[std::size_t{r}*s.heads*D]}) Require(std::isfinite(v), std::string(s.name)+" "+tag+": chunked row not finite");
      const std::string base = std::string(s.name)+" "+tag+" layer "+std::to_string(layer)+" abs-pos "+std::to_string(first+r);
      const double c = Cosine(&pre[std::size_t{r}*s.heads*D], dec.data(), std::size_t{s.heads}*D);
      if (c<worst_cos){ worst_cos=c; worst_tag=base; }
      Require(c>=kCosGate, base+": chunked/oracle cosine "+std::to_string(c)+" below gate");
      for (std::uint32_t h=0; h<s.heads; ++h) {
        const double ch = Cosine(&pre[(std::size_t{r}*s.heads+h)*D], &dec[h*D], D);
        if (ch<worst_cos){ worst_cos=ch; worst_tag=base+" head "+std::to_string(h); }
        Require(ch>=kCosGate, base+" head "+std::to_string(h)+": cosine "+std::to_string(ch)+" below gate");
      }
    }
    std::cout<<s.name<<" "<<tag<<" layer "<<layer<<" window ["<<first<<","<<(first+rows)<<"): rows agree, worst cosine so far "<<worst_cos<<" at "<<worst_tag<<'\n';
  }
}
}  // namespace
int main() {
  int devices=0;
  if (hipGetDeviceCount(&devices)!=hipSuccess || devices==0) { std::cout<<"SKIP: no HIP device\n"; return 77; }
  return gemma4_test::Run([] {
    std::mt19937 rng(20261204);
    const Shape sliding{256, 8, 2, 512, 768, "sliding-256 E4B G4"};
    CheckWindow(sliding, 1000, 48, "seam-1024", rng);
    CheckWindow(sliding, 744, 48, "ring-768", rng);
    CheckWindow(sliding, 1496, 32, "window-slide-1512", rng);
    CheckWindow(sliding, 4080, 32, "seam-4096", rng);
    const Shape global512{512, 8, 2, 0, 0, "global-512 G4"};
    CheckWindow(global512, 1008, 32, "seam-1024", rng);
    CheckWindow(global512, 4080, 32, "seam-4096", rng);
    CheckWindow(global512, 1020, 17, "splitrows-17-cross-1024", rng);
    CheckWindow(global512, 1020, 16, "splitrows-16-cross-1024", rng);
    CheckWindow(global512, 1020, 15, "splitrows-15-cross-1024", rng);
    std::cout<<"BND80 gemma4 worst cosine "<<worst_cos<<" at "<<worst_tag<<" gate "<<kCosGate<<'\n';
    Require(worst_cos>=kCosGate, "gemma4 worst cosine below gate");
  });
}
