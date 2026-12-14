#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include <cstdlib>
#include <iostream>
#include <string_view>
namespace {
using namespace gufo::models::qwen4exp;
void Expect(bool c, std::string_view m){ if(!c){ std::cerr<<"Assertion failed: "<<m<<"\n"; std::exit(1);} }
Config Qwen4Config(){
  Config c; c.num_layers=40; c.num_layers_all=40; c.hidden_size=2048; c.context_length=1048576; c.rms_eps=1e-6F;
  c.hc_count=4; c.hc_low_rank=256; c.full_attention_interval=4; c.num_heads=16; c.num_kv_heads=2; c.head_dim=256; c.rotary_dim=64; c.rope_theta=1e7F; c.rope_sections={11,11,10,0};
  c.indexer_heads=4; c.indexer_head_dim=128; c.indexer_top_k=2048; c.compress_ratio=4;
  c.ssm_conv_kernel=4; c.ssm_head_dim=128; c.ssm_num_k_heads=16; c.ssm_num_v_heads=32; c.ssm_inner_size=4096;
  c.num_experts=256; c.num_experts_used=8; c.expert_ff=512; c.shared_expert_ff=512;
  c.ple_layer=1; c.ple_ngram_size=3; c.ple_heads_per_ngram=8; c.ple_heads=16; c.ple_head_dim=128; c.ple_conv_kernel=4; c.ple_eos_token=248044;
  for(std::uint32_t h=0;h<16;++h){ c.ple_head_offsets[h]=h*1000; c.ple_head_vocab[h]=1000; } c.ple_rows=16000;
  return c;
}
}
int main(){
  // Q4-003 section 1: Qwen4 row field-for-field {40,2048,256,16,32,256,8,512,128}
  constexpr Geometry q=kQwen4_35B_A3BGeometry;
  Expect(q.layers==40&&q.hidden==2048&&q.hc_rank==256&&q.heads==16&&q.ssm_v_heads==32&&q.experts==256&&q.experts_used==8&&q.expert_ff==512&&q.ple_head_dim==128, "Qwen4 geometry row field-for-field");
  constexpr Geometry f=kFlashNextGeometry;
  Expect(f.layers==48&&f.hidden==2560&&f.hc_rank==320&&f.heads==24&&f.ssm_v_heads==48&&f.experts==512&&f.experts_used==10&&f.expert_ff==640&&f.ple_head_dim==160, "Flash-Next geometry row field-for-field");
  Expect(sizeof(kKnownGeometries)/sizeof(kKnownGeometries[0])==2, "two known geometries");
  Expect(kMaxKnownHidden==2560&&kMaxKnownHcRank==320, "max known hidden/hc_rank");
  Expect(!(q==f), "geometries differ");
  Config c=Qwen4Config();
  auto m=c.MatchGeometry(); Expect(m.has_value()&&*m==q, "Qwen4 config matches Qwen4 geometry");
  Expect(c.HcDim()==8192&&c.SsmValueDim()==4096&&c.ssm_inner_size==c.SsmValueDim(), "derived dims");
  // Negative: wrong expert count rejected by MatchGeometry and Validated
  Config bad=c; bad.num_experts=512; Expect(!bad.MatchGeometry().has_value(), "wrong experts no match");
  std::string err; Expect(!Config::Validated(bad,true,&err).has_value()&&!err.empty(), "Validated rejects wrong experts by name");
  // Negative: Flash-Next width config matches Flash-Next, not Qwen4
  Config fn=c; fn.num_layers=48; fn.hidden_size=2560; fn.hc_low_rank=320; fn.num_heads=24; fn.ssm_num_v_heads=48; fn.ssm_inner_size=6144; fn.num_experts=512; fn.num_experts_used=10; fn.expert_ff=640; fn.shared_expert_ff=640; fn.ple_head_dim=160;
  auto fm=fn.MatchGeometry(); Expect(fm.has_value()&&*fm==f&&!(*fm==q), "Flash-Next config matches only Flash-Next row");
  // Validated positive on the real Qwen4 shape
  Expect(Config::Validated(c,true,&err).has_value(), "Validated accepts Qwen4 shape: "+err);
  // YaRN rope_scaling
  Expect(ScaledContextLength(RopeScaling{},1048576)==1048576, "YaRN off keeps native context");
  auto rs=RopeScalingForContext(2097152,1048576); Expect(rs.has_value()&&rs->Enabled(), "YaRN for 2x context");
  Expect(ScaledContextLength(*rs,1048576)>=2097152, "YaRN scaled context reaches request");
  std::string rerr; Expect(ValidateRopeScaling(*rs,1048576,&rerr), "YaRN scaling validates");
  RopeScaling badrs; badrs.factor=0.5F; Expect(!ValidateRopeScaling(badrs,1048576,&rerr), "sub-unit YaRN factor rejected");
  Expect(RopePositionPolicy(RopeScaling{})=="absolute-v1", "rope policy off");
  std::cout<<"qwen4exp_geometry_test: all assertions passed\n"; return 0;
}
