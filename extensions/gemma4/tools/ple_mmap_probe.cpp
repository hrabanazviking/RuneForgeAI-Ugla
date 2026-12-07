// F16-123 probe: mmap vs explicit-resident access to the gemma4 PLE table
// (per_layer_token_embd.weight) in the E4B F16 GGUF. See docs/internal/PLE_MMAP.md.
// Modes: resident (pread whole tensor to anon buffer, then gather),
// mmap (gather straight from an mmap of the GGUF), both (memcmp every row).
#define _GNU_SOURCE
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
static double NowS(){timespec ts{};clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
struct Faults{long minflt,majflt;};
static Faults Rusage(){rusage ru{};getrusage(RUSAGE_SELF,&ru);return {ru.ru_minflt,ru.ru_majflt};}
struct TensorLoc{uint64_t offset;uint64_t ne[4];int n_dims;uint32_t type;};
static bool ReadExact(int fd,void* dst,size_t n,uint64_t off){return pread(fd,dst,n,(off_t)off)==(ssize_t)n;}
template<typename T> static bool Rd(int fd,T& v,uint64_t& off){if(!ReadExact(fd,&v,sizeof(T),off))return false;off+=sizeof(T);return true;}
static bool RdStr(int fd,std::string& s,uint64_t& off){uint64_t len=0;if(!Rd(fd,len,off))return false;s.resize(len);if(len&&!ReadExact(fd,s.data(),len,off))return false;off+=len;return true;}
static bool SkipVal(int fd,uint32_t t,uint64_t& off){
 switch(t){
  case 0: case 1: case 7: off+=1; return true;
  case 2: case 3: off+=2; return true;
  case 4: case 5: case 6: off+=4; return true;
  case 10: case 11: case 12: off+=8; return true;
  case 8: {std::string s; return RdStr(fd,s,off);}
  case 9: {uint32_t et=0;uint64_t n=0;if(!Rd(fd,et,off)||!Rd(fd,n,off))return false;
   if(et==8){for(uint64_t i=0;i<n;++i){std::string s;if(!RdStr(fd,s,off))return false;}return true;}
   size_t esz=(et==0||et==1||et==7)?1:(et==2||et==3)?2:(et==4||et==5||et==6)?4:8;
   off+=esz*n; return true;}
  default: return false;}}
static bool FindTensor(int fd,const char* want,TensorLoc& out,uint64_t& data_start){
 uint64_t off=0; char magic[4];
 if(!ReadExact(fd,magic,4,0)||memcmp(magic,"GGUF",4))return false;
 off=4; uint32_t version=0; uint64_t n_tensors=0,n_kv=0;
 if(!Rd(fd,version,off)||!Rd(fd,n_tensors,off)||!Rd(fd,n_kv,off))return false;
 uint64_t alignment=32;
 for(uint64_t i=0;i<n_kv;++i){std::string key;uint32_t t=0;
  if(!RdStr(fd,key,off)||!Rd(fd,t,off))return false;
  if(key=="general.alignment"&&t==4){uint32_t v=0;if(!Rd(fd,v,off))return false;alignment=v;continue;}
  if(!SkipVal(fd,t,off))return false;}
 bool found=false;
 for(uint64_t i=0;i<n_tensors;++i){std::string name;uint32_t nd=0,type=0;uint64_t dims[4]={0,0,0,0};uint64_t toff=0;
  if(!RdStr(fd,name,off)||!Rd(fd,nd,off))return false;
  for(uint32_t d=0;d<nd;++d)if(!Rd(fd,dims[d],off))return false;
  if(!Rd(fd,type,off)||!Rd(fd,toff,off))return false;
  if(name==want){out={toff,{dims[0],dims[1],dims[2],dims[3]},(int)nd,type};found=true;}}
 data_start=(off+alignment-1)/alignment*alignment;
 return found;}
int main(int argc,char** argv){
 if(argc<4){fprintf(stderr,"usage: %s <gguf> <resident|mmap|both> <gathers> [passes]\n",argv[0]);return 2;}
 const char* path=argv[1]; const std::string mode=argv[2];
 const uint64_t gathers=strtoull(argv[3],nullptr,10);
 const int passes=argc>4?atoi(argv[4]):2;
 int fd=open(path,O_RDONLY); if(fd<0){perror("open");return 1;}
 TensorLoc loc{}; uint64_t data_start=0;
 if(!FindTensor(fd,"per_layer_token_embd.weight",loc,data_start)){fprintf(stderr,"tensor not found\n");return 1;}
 const uint64_t cols=loc.ne[0],rows=loc.ne[1];
 const uint64_t row_bytes=cols*2, table_bytes=row_bytes*rows, table_off=data_start+loc.offset;
 printf("tensor type=%u cols=%llu rows=%llu row_bytes=%llu table_bytes=%llu file_offset=%llu\n",loc.type,(unsigned long long)cols,(unsigned long long)rows,(unsigned long long)row_bytes,(unsigned long long)table_bytes,(unsigned long long)table_off);
 if(loc.type!=1){fprintf(stderr,"expected F16 type 1\n");return 1;}
 std::vector<uint32_t> tokens(gathers); uint64_t s=0x9E3779B97F4A7C15ull;
 for(uint64_t i=0;i<gathers;++i){s=s*6364136223846793005ull+1442695040888963407ull;tokens[i]=(uint32_t)((s>>33)%rows);}
 const bool want_res=mode=="resident"||mode=="both";
 const bool want_map=mode=="mmap"||mode=="both";
 const uint8_t* res=nullptr; const uint8_t* map=nullptr;
 if(want_res){auto* buf=(uint8_t*)aligned_alloc(4096,table_bytes); if(!buf)return 1;
  const auto f0=Rusage(); const double t0=NowS(); uint64_t done=0;
  while(done<table_bytes){ssize_t r=pread(fd,buf+done,table_bytes-done,(off_t)(table_off+done)); if(r<=0){perror("pread");return 1;} done+=(uint64_t)r;}
  const auto f1=Rusage(); const double dt=NowS()-t0;
  printf("resident_load wall=%.3f s minflt_delta=%ld majflt_delta=%ld (%.2f GiB/s)\n",dt,f1.minflt-f0.minflt,f1.majflt-f0.majflt,table_bytes/dt/1073741824.0);
  res=buf;}
 if(want_map){struct stat st{}; fstat(fd,&st);
  void* base=mmap(nullptr,st.st_size,PROT_READ,MAP_SHARED,fd,0);
  if(base==MAP_FAILED){perror("mmap");return 1;}
  map=(const uint8_t*)base+table_off;
  printf("mmap ready file_bytes=%lld (no load pass)\n",(long long)st.st_size);}
 std::vector<uint8_t> rowbuf(row_bytes),rowbuf2(row_bytes); uint64_t mismatches=0;
 for(int p=0;p<passes;++p){
  const auto f0=Rusage(); const double t0=NowS(); uint64_t checksum=1469598103934665603ull;
  for(uint64_t i=0;i<gathers;++i){
   const uint8_t* src=(mode=="mmap"?map:res)+(uint64_t)tokens[i]*row_bytes;
   memcpy(rowbuf.data(),src,row_bytes);
   if(mode=="both"){memcpy(rowbuf2.data(),map+(uint64_t)tokens[i]*row_bytes,row_bytes); if(memcmp(rowbuf.data(),rowbuf2.data(),row_bytes)!=0)++mismatches;}
   for(uint64_t k=0;k<row_bytes;k+=512){checksum^=rowbuf[k];checksum*=1099511628211ull;}}
  const auto f1=Rusage(); const double dt=NowS()-t0;
  printf("pass %d mode=%s wall=%.3f s gathers=%llu gather_rate=%.0f rows/s eff=%.2f GiB/s minflt_delta=%ld majflt_delta=%ld checksum=%016llx\n",p,mode.c_str(),dt,(unsigned long long)gathers,gathers/dt,gathers*row_bytes/dt/1073741824.0,f1.minflt-f0.minflt,f1.majflt-f0.majflt,(unsigned long long)checksum);
  fflush(stdout);}
 if(mode=="both")printf("fidelity memcmp mismatches=%llu over %llu gathers x %d passes\n",(unsigned long long)mismatches,(unsigned long long)gathers,passes);
 return 0;}
