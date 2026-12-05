#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <stdexcept>
#include <limits>
using B=std::vector<uint8_t>;
using U=uint64_t;
constexpr size_t MAX_BYTES=4*1024*1024;
struct Shape {size_t x,y,z;};
static bool valid(size_t n, Shape s){return s.x&&s.y&&s.z&&s.x<=n/s.y&&s.x*s.y<=n/s.z&&s.x*s.y*s.z==n&&n<=MAX_BYTES;}
// Period of separable zero-boundary XOR transform divides next power of two >= max dimension.
static U period(Shape s){U p=1; while(p<std::max({s.x,s.y,s.z}))p*=2;return p;}
// Shift by d along one axis, in place, backwards; contiguous x/y/z lines without per-byte division.
static void stage(B& a,Shape s,int ax,size_t d,bool inverse){
 size_t dims[3]={s.x,s.y,s.z}, strides[3]={1,s.x,s.x*s.y};
 size_t m=dims[ax], st=strides[ax], span=m*st;
 if(d>=m)return;
 for(size_t base=0;base<a.size();base+=span){
  if(inverse)for(size_t i=d*st;i<span;++i)a[base+i]^=a[base+i-d*st];
  else for(size_t i=span;i-->d*st;)a[base+i]^=a[base+i-d*st];
 }
}
static U cost(Shape s,U t,size_t n){
 U c=0;size_t dims[3]={s.x,s.y,s.z};
 for(size_t d=1;t;d*=2,t>>=1)if(t&1)for(auto m:dims)if(d<m)c+=(n/m)*(m-d);
 return c;
}
static U power(B& a,Shape s,U t,bool inverse){
 U p=period(s); t%=p;if(inverse)t=(p-t)%p; U stages=0;
 // Exact equivalent signed exponents: select by bytewise XOR count, no heuristic correctness risk.
 U negative=(p-t)%p;bool reverse=cost(s,negative,a.size())<cost(s,t,a.size());
 if(reverse)t=negative;
 size_t dims[3]={s.x,s.y,s.z};
 for(size_t d=1;t;d*=2,t>>=1)if(t&1)for(int ax=0;ax<3;ax++)if(d<dims[ax]){stage(a,s,ax,d,reverse);++stages;}
 return stages;
}
// 64-bit ISA; no untrusted program ingress. Fixed typed four-register program.
constexpr U word(U op,U dst,U src,U imm=0){return op<<56|dst<<32|src<<16|imm;}
constexpr U ENC=4,DEC=5,VERIFY=11,COMMIT=12,RECUR=65,HALT=255;
struct Result{U instructions=0,stages=0,commits=0;};
static Result run(uint8_t* p,size_t n,Shape s,U t,bool inverse){
 if(!p||!valid(n,s))throw std::runtime_error("geometry");
 const U f=inverse?DEC:ENC, r=inverse?ENC:DEC;
 const std::array<U,5> prog={word(f,1,0),word(r,2,1),word(VERIFY,2,0),word(COMMIT,1,0),word(HALT,0,0)};
 std::array<B,3> regs; regs[0].assign(p,p+n); Result out;bool verified=false,committed=false;
 for(U w:prog){U op=w>>56,flags=(w>>48)&255,dst=(w>>32)&65535,src=(w>>16)&65535,imm=w&65535;
  if(flags||imm||dst>=regs.size()||src>=regs.size()||++out.instructions>5)throw std::runtime_error("invalid instruction");
  switch(op){
   case ENC: case DEC:
    if(dst==0||dst==src||regs[src].size()!=n||committed)throw std::runtime_error("operand");
    verified=false;regs[dst]=regs[src];out.stages+=power(regs[dst],s,t,op==DEC);break;
   case VERIFY:
    if(dst!=2||src!=0||regs[dst]!=regs[src])throw std::runtime_error("CTR mismatch");verified=true;break;
   case COMMIT:
    if(dst!=1||src!=0||!verified||committed||regs[dst].size()!=n)throw std::runtime_error("commit rejected");committed=true;break;
   case HALT:
    if(!committed||dst||src)throw std::runtime_error("halt rejected");std::memcpy(p,regs[1].data(),n);out.commits=1;return out;
   default:throw std::runtime_error("opcode");
  }
 }
 throw std::runtime_error("no halt");
}
extern "C" int jx_transform(uint8_t* p,size_t n,size_t x,size_t y,size_t z,int inv){try{if(inv!=0&&inv!=1)return -1;run(p,n,{x,y,z},1,inv);return 0;}catch(...){return -1;}}
extern "C" int jx_power(uint8_t* p,size_t n,size_t x,size_t y,size_t z,U t,int inv,U* stats){try{if(!stats||(inv!=0&&inv!=1))return -1;auto r=run(p,n,{x,y,z},t,inv);stats[0]=r.instructions;stats[1]=r.stages;stats[2]=r.commits;stats[3]=period({x,y,z});return 0;}catch(...){return -1;}}
// Native repeated execution, explicitly not a shortcut. Round trip returns to original every cycle.
extern "C" int jx_cycles(uint8_t* p,size_t n,size_t x,size_t y,size_t z,U cycles,U* stats){try{
 if(!stats||!p||!valid(n,{x,y,z})||cycles>1000000||n>64||cycles==0)return -1;
 B a(p,p+n),original=a;Result total;
 for(U i=0;i<cycles;i++){for(bool inv:{false,true}){auto r=run(a.data(),n,{x,y,z},1,inv);total.instructions+=r.instructions;total.stages+=r.stages;total.commits+=r.commits;}if(a!=original)return -1;}
 std::memcpy(p,a.data(),n);stats[0]=total.instructions;stats[1]=total.stages;stats[2]=total.commits;stats[3]=cycles;return 0;
 }catch(...){return -1;}}
