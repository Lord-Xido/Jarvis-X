#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/evp.h>
using u64=uint64_t; using u32=uint32_t; using U=__uint128_t;
constexpr u32 N=1u<<30, MASK=N-1, C=N/2;
constexpr U MASK90=(U(1)<<90)-1;
using P=std::array<u32,3>; using Words=std::array<u64,4>; using Bytes=std::vector<uint8_t>;
void require(bool x,const char* m){if(!x)throw std::runtime_error(m);}
u32 spread(u32 v){v&=1023;v=(v^(v<<16))&0xff0000ff;v=(v^(v<<8))&0x0300f00f;v=(v^(v<<4))&0x030c30c3;return (v^(v<<2))&0x09249249;}
u32 compact(u32 v){v&=0x09249249;v=(v^(v>>2))&0x030c30c3;v=(v^(v>>4))&0x0300f00f;v=(v^(v>>8))&0xff0000ff;return (v^(v>>16))&1023;}
U morton(P p){U m=0;for(auto x:p)require(x<N,"coordinate");for(int k=0;k<3;++k){u32 a=spread(p[0]>>(10*k))|(spread(p[1]>>(10*k))<<1)|(spread(p[2]>>(10*k))<<2);m|=U(a)<<(30*k);}return m;}
P decode(U m){require(m<=MASK90,"90-bit address");P p{};for(int k=0;k<3;++k){u32 a=u32(m>>(30*k))&0x3fffffff;for(int j=0;j<3;++j)p[j]|=compact(a>>j)<<(10*k);}return p;}
U rot(U m,unsigned r){r%=90;return r?((m<<r)|(m>>(90-r)))&MASK90:m;}
constexpr U SEED=(U(0x9e3779b9)<<58)|(U(0x7f4a7c15)<<26)|0x1555555;
U perm(U m,unsigned r){return rot(m,r)^SEED;}
U unperm(U m,unsigned r){return rot(m^SEED,90-r%90);}
struct Fold{P q; unsigned residual;};
Fold fold(P p){Fold f{};for(int j=0;j<3;++j){u32 s=p[j]+C;f.q[j]=s/2;f.residual|=(s&1)<<j;}return f;}
P unfold(Fold f){P p{};for(int j=0;j<3;++j){int64_t v=2LL*f.q[j]+((f.residual>>j)&1)-C;require(v>=0&&v<N,"fold residual");p[j]=u32(v);}return p;}
P fixed_fold(P p){for(auto& x:p)x=x<C?C-1:C;return p;}
constexpr u64 X0=0x1111111111111111ULL,X3=0x8888888888888888ULL;
constexpr u64 Y0=0x000f000f000f000fULL,Y3=0xf000f000f000f000ULL;
constexpr u64 Z0=0x000000000000ffffULL,Z3=0xffff000000000000ULL;
// Six neighbours: face bits are taken from adjacent tiles, not circular word rotations.
u64 majority(u64 c,const std::array<u64,6>& h){
 std::array<u64,7> v{c,((c&~X0)>>1)|((h[0]&X0)<<3),((c&~X3)<<1)|((h[1]&X3)>>3),((c&~Y0)>>4)|((h[2]&Y0)<<12),((c&~Y3)<<4)|((h[3]&Y3)>>12),((c&~Z0)>>16)|((h[4]&Z0)<<48),((c&~Z3)<<16)|((h[5]&Z3)>>48)};
 // Positive source shifts down and imports neighbor's low face into high face.
 // Masks exclude the source face that would otherwise cross an internal row or plane boundary.
 u64 a=0,b=0,d=0;for(u64 t:v){u64 carry=a&t;a^=t;u64 carry2=b&carry;b^=carry;d^=carry2;}return d;
}
constexpr u32 TN=N/4, TM=TN-1;
struct Memory{std::map<U,Words> tiles;
 u64 get(P t,unsigned plane)const{auto it=tiles.find(morton(t));return it==tiles.end()?0:it->second[plane];}
 void set(P t,unsigned plane,u64 w){auto key=morton(t);auto it=tiles.find(key);if(it==tiles.end()){if(!w)return;it=tiles.emplace(key,Words{}).first;}it->second[plane]=w;if(it->second==Words{})tiles.erase(it);}
 std::array<u64,6> halo(P t,unsigned plane)const{std::array<u64,6> h{};for(int j=0;j<3;++j){P a=t,b=t;a[j]=(a[j]+1)&TM;b[j]=(b[j]-1)&TM;h[2*j]=get(a,plane);h[2*j+1]=get(b,plane);}return h;}
 bool bit(P p,unsigned plane)const{P t{p[0]/4,p[1]/4,p[2]/4};return (get(t,plane)>>(p[0]%4+4*(p[1]%4)+16*(p[2]%4)))&1;}
};
u64 scalar_majority(const Memory& m,P tile,unsigned plane){u64 w=0;for(unsigned i=0;i<64;++i){P p{4*tile[0]+i%4,4*tile[1]+i/4%4,4*tile[2]+i/16};unsigned n=m.bit(p,plane);for(int j=0;j<3;++j){P a=p,b=p;a[j]=(a[j]+1)&MASK;b[j]=(b[j]-1)&MASK;n+=m.bit(a,plane)+m.bit(b,plane);}if(n>=4)w|=1ULL<<i;}return w;}
u64 mix(u64 x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
// Synthetic, deterministic supervision; not a trained model.
u64 target(P t,unsigned p){U a=morton(t);return mix(u64(a)^u64(a>>64)^mix(p+19));}
unsigned loss(u64 w,u64 t){return std::popcount(w^t);}
struct Choice{u64 w;unsigned mode;};
Choice select(u64 c,u64 m,u64 t){u64 diff=c^t;u64 repair=c^(diff&(~diff+1));Choice best{c,0};for(Choice q:std::array<Choice,2>{{{m,1},{repair,2}}})if(loss(q.w,t)<loss(best.w,t))best=q;return best;}
bool verify(u64 old,u64 next,u64 t){return next==old||loss(next,t)<loss(old,t);}
enum Op:uint8_t{LOOP=1,PERM=2,JUMP=3,FOLD=4,MAP=5,MAJ=6,TUNE=7,VERIFY=8,COMMIT=9,END=10,HALT=255};
constexpr u64 instr(Op op,u64 imm=0){return (u64(op)<<56)|imm;}
void put(Bytes& b,u64 x,unsigned n=8){for(unsigned i=0;i<n;++i)b.push_back(uint8_t(x>>(8*i)));}
u64 read(const Bytes& b,size_t& p,unsigned n=8){require(p<=b.size()&&n<=b.size()-p,"truncated");u64 v=0;for(unsigned i=0;i<n;++i)v|=u64(b[p++])<<(8*i);return v;}
void put90(Bytes& b,U a){put(b,u64(a));put(b,u64(a>>64),4);}
U read90(const Bytes& b,size_t& p){U a=read(b,p);a|=U(read(b,p,4))<<64;require(a<=MASK90,"bad address");return a;}
Bytes load(std::string path){std::ifstream f(path,std::ios::binary);require(bool(f),"open input");return Bytes(std::istreambuf_iterator<char>(f),{});}
void save(std::string path,const Bytes& b){std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),b.size());require(bool(f),"write output");}
std::string sha(const Bytes& b){unsigned char md[32];unsigned n=0;require(EVP_Digest(b.data(),b.size(),md,&n,EVP_sha256(),nullptr)==1&&n==32,"sha256");std::string s;for(auto x:md){s+="0123456789abcdef"[x>>4];s+="0123456789abcdef"[x&15];}return s;}
Bytes program(u64 n){Bytes b{'J','X','I','N','0','0','0','1'};for(u64 w:{instr(LOOP,n),instr(PERM),instr(JUMP),instr(FOLD),instr(MAP),instr(MAJ),instr(TUNE),instr(VERIFY),instr(COMMIT),instr(END),instr(HALT)})put(b,w);return b;}
std::vector<u64> validate(const Bytes& b){require(b.size()==96,"program length");auto ref=program(0);for(int j=0;j<8;++j)require(b[j]==ref[j],"program header");size_t p=8;std::vector<u64> v;while(p<b.size())v.push_back(read(b,p));u64 n=v[0]&0x00ffffffffffffffULL;require(n>0&&n<=10000000,"iteration budget");require(b==program(n),"invalid opcode/order/operand");return v;}
struct VM{Memory mem;U cursor=morton({999,888,777});u64 epoch=0,accepted=0;unsigned rotation=7;std::array<u64,3> modes{};
 // Scheduling deliberately restricts physical working set to 4^3 tiles, while addressing stays global.
 static constexpr u32 BASE=TN/2;
 void init(){for(u32 z=0;z<4;++z)for(u32 y=0;y<4;++y)for(u32 x=0;x<4;++x)for(unsigned p=0;p<4;++p)mem.set({BASE+x,BASE+y,BASE+z},p,mix(x+4*y+16*z+64*p));}
 u64 objective()const{u64 s=0;for(u32 z=0;z<4;++z)for(u32 y=0;y<4;++y)for(u32 x=0;x<4;++x)for(unsigned p=0;p<4;++p){P t{BASE+x,BASE+y,BASE+z};s+=loss(mem.get(t,p),target(t,p));}return s;}
 void run(const Bytes& b){auto code=validate(b);u64 count=code[0]&0x00ffffffffffffffULL;require(epoch<=UINT64_MAX-count,"epoch overflow");
 for(u64 k=0;k<count;++k){U next=cursor;P tile{};unsigned plane=0,newrot=rotation;u64 c=0,m=0,t=0;Choice q{};bool verified=false;
 for(size_t pc=1;pc<code.size()-1;++pc){switch(Op(code[pc]>>56)){
 case PERM:next=perm(next,rotation);break;
 case JUMP:next^=U(1)<<(3*(29-epoch%30)+epoch%3);break;
 case FOLD:next=morton(fold(decode(next)).q);break;
 case MAP:{P p=decode(next);tile={BASE+(p[0]&3),BASE+(p[1]&3),BASE+(p[2]&3)};plane=unsigned(epoch&3);c=mem.get(tile,plane);t=target(tile,plane);break;}
 case MAJ:m=majority(c,mem.halo(tile,plane));break;
 case TUNE:q=select(c,m,t);newrot=1+(rotation-1+1+loss(c,t)-loss(q.w,t))%89;break;
 case VERIFY:verified=verify(c,q.w,t)&&q.mode<=2&&newrot>=1&&newrot<=89&&next<=MASK90; {auto expected=select(c,m,t);verified=verified&&q.w==expected.w&&q.mode==expected.mode;}require(verified,"transaction rejected");break;
 case COMMIT:require(verified,"unverified commit");mem.set(tile,plane,q.w);cursor=next;rotation=newrot;accepted+=(q.w!=c);++modes[q.mode];++epoch;break;
 case END:break;default:throw std::runtime_error("unexpected op");}}} }
 Bytes checkpoint()const{Bytes b{'J','X','S','T','0','0','0','1'};put90(b,cursor);put(b,epoch);put(b,accepted);put(b,rotation,4);for(auto x:modes)put(b,x);put(b,mem.tiles.size());for(auto& [k,w]:mem.tiles){put90(b,k);for(auto x:w)put(b,x);}return b;}
 static VM restore(const Bytes& b){VM v;require(b.size()>=72,"checkpoint size");Bytes hdr{'J','X','S','T','0','0','0','1'};require(std::equal(hdr.begin(),hdr.end(),b.begin()),"checkpoint header");size_t p=8;v.cursor=read90(b,p);v.epoch=read(b,p);v.accepted=read(b,p);v.rotation=unsigned(read(b,p,4));require(v.rotation>=1&&v.rotation<=89,"rotation");for(auto& x:v.modes)x=read(b,p);require(v.modes[0]<=v.epoch&&v.modes[1]<=v.epoch-v.modes[0]&&v.modes[2]==v.epoch-v.modes[0]-v.modes[1]&&v.accepted==v.modes[1]+v.modes[2],"counters");u64 n=read(b,p);require(n<=64&&b.size()-p==n*44,"tile count");for(u64 i=0;i<n;++i){U k=read90(b,p);P t=decode(k);for(auto x:t)require(x>=BASE&&x<BASE+4,"tile range");Words w{};for(auto& x:w)x=read(b,p);require(w!=Words{}&&v.mem.tiles.emplace(k,w).second,"tile record");}return v;}
};
void selftest(){std::mt19937_64 rng(42);for(int i=0;i<10000;++i){P p{u32(rng())&MASK,u32(rng())&MASK,u32(rng())&MASK};U a=morton(p);require(decode(a)==p,"Morton inverse");unsigned r=unsigned(rng()%90);require(unperm(perm(a,r),r)==a,"permutation inverse");require(unfold(fold(p))==p,"fold inverse");P q=p;for(int j=0;j<32;++j)q=fold(q).q;require(q==fixed_fold(p),"fold fast-forward");}for(int i=0;i<256;++i){Memory m;P t{(i&1)?0u:TM, (i&2)?0u:TM, (i&4)?0u:TM};m.set(t,0,rng());for(int j=0;j<3;++j)for(int s:{-1,1}){P a=t;a[j]=(a[j]+s)&TM;m.set(a,0,rng());}require(majority(m.get(t,0),m.halo(t,0))==scalar_majority(m,t,0),"majority scalar equivalence");}require(!verify(0,1,0),"fault acceptance");for(int i=0;i<5;++i){Bytes b=program(10);if(i==0)b.pop_back();if(i==1)b[0]=0;if(i==2)b[23]=0;if(i==3)b[8]=0;if(i==4)b[24]=1;bool rejected=false;try{validate(b);}catch(...){rejected=true;}require(rejected,"bad bytecode accepted");}VM a;a.init();VM b=a;a.run(program(1000));b.run(program(400));b=VM::restore(b.checkpoint());b.run(program(600));require(a.checkpoint()==b.checkpoint(),"restart mismatch");std::cout<<"selftest: 10000 Morton/permutation/fold/fast-forward; 256 halo scalar; 5 malformed programs; fault gate; checkpoint replay PASS\n";}
int main(int argc,char** argv){try{selftest();std::string prefix=argc>1?argv[1]:"jx";u64 n=argc>2?std::stoull(argv[2]):1000000;auto code=argc>3?load(argv[3]):program(n);auto decoded=validate(code);n=decoded[0]&0x00ffffffffffffffULL;save(prefix+".bin",code);VM v;if(argc>4)v=VM::restore(load(argv[4]));else v.init();u64 before=v.objective();auto t=std::chrono::steady_clock::now();v.run(code);double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();auto state=v.checkpoint();save(prefix+".state",state);require(VM::restore(load(prefix+".state")).checkpoint()==state,"readback");P p=decode(v.cursor);std::cout<<"iterations="<<v.epoch<<" seconds="<<sec<<" iterations_per_second="<<n/sec<<"\nobjective_before="<<before<<" objective_after="<<v.objective()<<" accepted="<<v.accepted<<" hold="<<v.modes[0]<<" majority="<<v.modes[1]<<" repair="<<v.modes[2]<<"\ntiles="<<v.mem.tiles.size()<<" payload_bytes="<<v.mem.tiles.size()*32<<" cursor="<<p[0]<<","<<p[1]<<","<<p[2]<<" rotation="<<v.rotation<<"\nprogram_sha256="<<sha(code)<<"\nstate_sha256="<<sha(state)<<"\ncheckpoint_readback=PASS\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
