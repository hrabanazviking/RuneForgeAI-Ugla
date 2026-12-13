// Divya R7 gate: block-paged KV allocation. Credit: see
// src/cache/paged_kv_allocator.hpp (Divya Chukkapalli @divya0795 taxonomy +
// companion; inventors PagedAttention/vLLM, vAttention).
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <unordered_map>
#include "src/cache/paged_kv_allocator.hpp"
using namespace gufo::cache;
namespace { int failures{}; void Check(bool ok, const std::string& w){ if(!ok){++failures; std::cerr<<"FAIL: "<<w<<'\n';} }
std::vector<std::uint8_t> Tok(std::uint64_t s, std::size_t p){ std::vector<std::uint8_t> v(kPagedSlotBytes); std::uint64_t h=s*0x9E3779B97F4A7C15ull+p*2654435761ull; for(std::size_t i=0;i<v.size();++i){h^=h>>13;h*=0xBF58476D1CE4E5B9ull;v[i]=std::uint8_t(h>>56);} return v; }
// Contiguous control: first-fit contiguous spans (in blocks) over an arena.
struct Contig { std::size_t n; std::vector<int> owner; std::unordered_map<std::uint64_t,std::pair<std::size_t,std::size_t>> m;
  explicit Contig(std::size_t n_):n(n_),owner(n_,-1){}
  bool Alloc(std::uint64_t s,std::size_t blocks){ for(std::size_t i=0;i+blocks<=n;){ std::size_t j=i; while(j<i+blocks&&owner[j]<0)++j; if(j==i+blocks){ for(std::size_t k=i;k<j;++k)owner[k]=int(s); m[s]={i,blocks}; return true;} i=j+1;} return false; }
  void Free(std::uint64_t s){ auto it=m.find(s); if(it==m.end())return; for(std::size_t k=0;k<it->second.second;++k)owner[it->second.first+k]=-1; m.erase(it);} };
}  // namespace
int main(){
  // Mixed lengths + fragmentation stats
  PagedKvAllocator a(64);
  Check(a.Allocate(1,100)&&a.Allocate(2,33)&&a.Allocate(3,16)&&a.Allocate(4,17),"mixed alloc");
  auto st=a.Stats(); Check(st.used_blocks==7+3+1+2,"used blocks 13");
  Check(st.internal_frag_bytes==((112-100)+(48-33)+0+(32-17))*kPagedSlotBytes,"internal frag");
  std::cout<<"mixed: used="<<st.used_blocks<<" util="<<st.utilisation()<<" internal_frag_bytes="<<st.internal_frag_bytes<<'\n';
  // Byte identity vs contiguous control bytes
  for(std::uint64_t s=1;s<=4;++s){ std::vector<std::uint8_t> expect; for(std::size_t p=0;p<a.Tokens(s);++p){auto t=Tok(s,p); Check(a.WriteToken(s,p,t),"write"); expect.insert(expect.end(),t.begin(),t.end());} Check(a.ReadAll(s)==expect,"byte-identical seq "+std::to_string(s)); }
  // Fork sharing + CoW
  Check(a.ForkShared(5,1,64,100),"fork"); Check(a.Stats().shared_blocks==4,"4 shared blocks");
  auto before=a.ReadAll(1); Check(a.WriteToken(5,0,Tok(99,0)),"cow write"); Check(a.Stats().cow_copies==1,"cow 1");
  Check(a.ReadAll(1)==before,"source unchanged after CoW"); Check(a.ReadAll(5)!=a.ReadAll(1),"fork diverged");
  Check(a.Free(1),"free source"); Check(a.ReadAll(5).size()==100*kPagedSlotBytes,"shared survives free");
  // Churn: paged admits where fragmented contiguous arena refuses
  PagedKvAllocator p(32); Contig c(32); std::uint64_t seed=0xD16A07;
  auto rnd=[&](){ seed^=seed<<13; seed^=seed>>7; seed^=seed<<17; return seed; };
  std::vector<std::uint64_t> live; std::uint64_t next=1; std::size_t paged_ok=0, contig_fail_paged_ok=0;
  for(int i=0;i<2000;++i){ if(!live.empty()&&rnd()%3==0){ std::size_t idx=rnd()%live.size(); p.Free(live[idx]); c.Free(live[idx]); live.erase(live.begin()+idx);} else { std::size_t blocks=1+rnd()%4; bool pok=p.Allocate(next,blocks*kPagedBlockTokens); bool cok=c.Alloc(next,blocks); if(pok){++paged_ok; live.push_back(next);} if(pok&&!cok)++contig_fail_paged_ok; ++next; } }
  auto pst=p.Stats(); std::cout<<"churn: paged_admitted="<<paged_ok<<" paged_ok_where_contig_refused="<<contig_fail_paged_ok<<" live_blocks="<<pst.used_blocks<<" free="<<pst.free_blocks<<'\n';
  Check(contig_fail_paged_ok>0,"paged wins under churn fragmentation");
  for(auto s: live) p.Free(s); Check(p.Stats().used_blocks==0&&p.Stats().free_blocks==32,"no leak after churn");
  // Append + refusal honesty
  PagedKvAllocator small(2); Check(small.Allocate(1,32),"fill"); Check(!small.Allocate(2,16),"refuse when full"); Check(small.Stats().refusals==1,"refusal counted");
  // Decode cost model (sourced constants, labelled model)
  double frac=PagedTableOverheadFraction(kPagedZenKvBytesPerToken);
  double c_ms=DecodeReadMs(2048,kPagedZenKvBytesPerToken,false), p_ms=DecodeReadMs(2048,kPagedZenKvBytesPerToken,true);
  std::cout<<"decode model depth2048: contiguous_ms="<<c_ms<<" paged_ms="<<p_ms<<" table_overhead_fraction="<<frac<<'\n';
  Check(frac<0.001,"table overhead < 0.1%"); Check(p_ms>c_ms&&(p_ms-c_ms)/c_ms<0.001,"no material decode regression in model");
  if(failures){ std::cerr<<failures<<" FAILURES\n"; return 1; } std::cout<<"ALL CHECKS PASSED\n"; return 0;
}
