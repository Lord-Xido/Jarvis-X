#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <openssl/evp.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
using W=uint64_t; using B=std::vector<uint8_t>; using Grid=std::vector<W>;
constexpr unsigned N=1000000,S=32,V=S*S*S; constexpr W MASK=(1ULL<<20)-1;
void req(bool b,const char* s){if(!b)throw std::runtime_error(s);}
W addr(W x,W y,W z){req(x<N&&y<N&&z<N,"coordinate");return x<<40|y<<20|z;}
std::array<W,3> coords(W a){req(!(a>>60),"reserved address bits");std::array<W,3> p={a>>40,(a>>20)&MASK,a&MASK};for(auto x:p)req(x<N,"coordinate");return p;}
struct Mem{std::map<W,std::array<W,V>> tiles;static constexpr size_t quota=128;
 static auto locate(W a){auto p=coords(a);return std::pair<W,size_t>{addr(p[0]/S,p[1]/S,p[2]/S),size_t((p[0]%S)*S*S+(p[1]%S)*S+p[2]%S)};}
 W get(W a)const{auto [k,i]=locate(a);auto t=tiles.find(k);return t==tiles.end()?0:t->second[i];}
 void put(W a,W v){auto [k,i]=locate(a);auto t=tiles.find(k);if(t==tiles.end()){if(!v)return;req(tiles.size()<quota,"tile quota");t=tiles.try_emplace(k).first;}t->second[i]=v;}
};
B readfile(const std::string& p,size_t max=2000000){std::ifstream f(p,std::ios::binary|std::ios::ate);req(bool(f),"open input");auto n=f.tellg();req(n>=0&&uint64_t(n)<=max,"file quota");B b(static_cast<size_t>(n));f.seekg(0);req(bool(f.read(reinterpret_cast<char*>(b.data()),b.size())),"read input");return b;}
void writefile(const std::string& p,const B& b){std::ofstream f(p,std::ios::binary);req(bool(f.write(reinterpret_cast<const char*>(b.data()),b.size())),"write output");}
void append(B& b,W v){for(int i=0;i<8;++i)b.push_back(v>>(8*i));}
W word(const B& b,size_t i){W v=0;for(int k=0;k<8;++k)v|=W(b.at(i+k))<<(8*k);return v;}
std::string sha(const B& b){unsigned char h[32];unsigned n=0;req(EVP_Digest(b.data(),b.size(),h,&n,EVP_sha256(),nullptr)==1&&n==32,"SHA256");std::ostringstream s;for(auto x:h)s<<std::hex<<std::setw(2)<<std::setfill('0')<<int(x);return s.str();}
struct Media{unsigned w,h,d,b,z; B raw;}; using MediaSet=std::array<Media,4>;
void validate(const MediaSet& m){for(unsigned i=0;i<4;++i){auto&a=m[i];req(a.w&&a.h&&a.d&&a.w<=64&&a.h<=64&&a.d<=128&&a.z==1024*(i+1)&&a.b==(i<2?3:i==2?2:1),"descriptor");req(a.raw.size()==W(a.w)*a.h*a.d*a.b,"media length");}req(m[0].d==1&&m[1].d==m[2].d&&m[1].d==m[3].d&&m[1].d>=64,"alignment");}
using Row=std::array<double,4>; using Rows=std::vector<Row>;
struct Net{std::array<std::array<double,5>,8> w{};std::array<double,9> v{};bool trained=false;
 static double sig(double x){return 1/(1+std::exp(-x));}
 double forward(const Row& x,std::array<double,8>* hidden=nullptr)const{std::array<double,8> h{};double z=v[8];for(int j=0;j<8;++j){double a=w[j][4];for(int i=0;i<4;++i)a+=w[j][i]*x[i];h[j]=std::tanh(a);z+=v[j]*h[j];}if(hidden)*hidden=h;return sig(z);}
 void train(const Rows& x,const B& y,unsigned epochs){std::mt19937 rng(42);for(auto& a:w)for(auto& b:a)b=(int(rng()%2001)-1000)/2000.;for(auto& b:v)b=(int(rng()%2001)-1000)/2000.;for(unsigned e=0;e<epochs;++e){for(size_t i=0;i<64;++i){size_t k=(i*17+e)%64;std::array<double,8> h;double d=forward(x[k],&h)-y[k];for(int j=0;j<8;++j){double g=d*v[j]*(1-h[j]*h[j]);for(int q=0;q<4;++q)w[j][q]-=.12*g*x[k][q];w[j][4]-=.12*g;v[j]-=.12*d*h[j];}v[8]-=.12*d;}}trained=true;}
};
Grid step(const Grid&a,unsigned d){Grid b(V);for(unsigned x=0;x<S;++x)for(unsigned y=0;y<S;++y)for(unsigned z=0;z<S;++z){auto ix=[](unsigned a,unsigned b,unsigned c){return ((a&31)*S+(b&31))*S+(c&31);};auto i=ix(x,y,z);b[i]=a[i]^a[ix(x+d,y,z)]^a[ix(x-d,y,z)]^a[ix(x,y+d,z)]^a[ix(x,y-d,z)]^a[ix(x,y,z+d)]^a[ix(x,y,z-d)];}return b;}
Grid evolve(Grid a,unsigned t,bool opt){if(opt){t%=16;for(unsigned d=1;t;t>>=1,d*=2)if(t&1)a=step(a,d);}else for(unsigned i=0;i<t;++i)a=step(a,1);return a;}
enum Op:uint8_t{SET=1,ADD=2,MUL=3,XOR=4,LOAD=5,STORE=6,DEC=7,JNZ=8,ENC=0x10,DECODE=0x11,FEATURE=0x12,FUSE=0x13,VERIFY=0x14,COMMIT=0x15,STENCIL=0x20,TRAIN=0x30,PREDICT=0x31,HALT=255};
W ins(Op op,unsigned d=0,unsigned s=0,uint32_t imm=0){return W(op)<<56|W(d)<<48|W(s)<<40|imm;}
struct I{unsigned op,d,s,q,imm;explicit I(W a):op(a>>56),d((a>>48)&255),s((a>>40)&255),q((a>>32)&255),imm(uint32_t(a)){} };
using Prog=std::vector<W>;
void valid(const Prog& p){req(p.size()>=3&&p.size()<=4096,"program size");req(p[p.size()-3]==ins(VERIFY)&&p[p.size()-2]==ins(COMMIT)&&p.back()==ins(HALT),"terminal protocol");for(size_t k=0;k<p.size();++k){I i(p[k]);req(!i.q,"reserved operand");switch(i.op){case SET:case ADD:case MUL:case XOR:req(i.d<16&&!i.s,"register");break;case DEC:req(i.d<16&&!i.s&&!i.imm,"DEC operands");break;case JNZ:req(i.d<16&&!i.s&&i.imm<p.size()-3,"branch target");break;case LOAD:case STORE:req(i.d<16&&i.s<16&&!i.imm,"memory operands");break;case ENC:case DECODE:case FEATURE:req(!i.d&&!i.s&&i.imm<4,"media operands");break;case STENCIL:req(!i.d&&!i.s&&i.imm<=1024,"stencil bound");break;case TRAIN:req(!i.d&&!i.s&&i.imm>0&&i.imm<=2000,"epoch bound");break;case FUSE:case PREDICT:req(!i.d&&!i.s&&!i.imm,"unused operands");break;case VERIFY:case COMMIT:case HALT:req(k==p.size()-3+(i.op==VERIFY?0:i.op==COMMIT?1:2)&&!i.d&&!i.s&&!i.imm,"terminal opcode");break;default:req(false,"unknown opcode");}}}
struct State{Mem mem;std::array<W,16> r{};std::array<B,4> decoded;std::array<std::vector<W>,4> f;std::array<bool,4> enc{};Rows fused;Net net;B pred;Grid grid;unsigned gridT=0;bool gridDone=false;};
void bytes(B& b,const B& x){append(b,x.size());b.insert(b.end(),x.begin(),x.end());}
void real(B& b,double x){W u;static_assert(sizeof(double)==8);std::memcpy(&u,&x,8);append(b,u);}
B snapshot(const State& s,const Prog& p,W version){B b;append(b,version);append(b,p.size());for(auto a:p)append(b,a);for(auto x:s.r)append(b,x);append(b,s.mem.tiles.size());for(auto& [k,t]:s.mem.tiles){append(b,k);for(auto x:t)append(b,x);}for(unsigned i=0;i<4;++i){append(b,s.enc[i]);bytes(b,s.decoded[i]);append(b,s.f[i].size());for(auto x:s.f[i])append(b,x);}append(b,s.fused.size());for(auto a:s.fused)for(double x:a)real(b,x);append(b,s.net.trained);for(auto a:s.net.w)for(double x:a)real(b,x);for(double x:s.net.v)real(b,x);bytes(b,s.pred);append(b,s.gridDone);append(b,s.gridT);append(b,s.grid.size());for(auto x:s.grid)append(b,x);return b;}
std::string digest(const State& s,const Prog& p,W version){return sha(snapshot(s,p,version));}
void checkpoint(const std::string& path,const B& b){const auto tmp=path+".tmp";int fd=::open(tmp.c_str(),O_WRONLY|O_CREAT|O_TRUNC,0600);req(fd>=0,"checkpoint open");size_t i=0;while(i<b.size()){auto n=::write(fd,b.data()+i,b.size()-i);if(n<=0){::close(fd);throw std::runtime_error("checkpoint write");}i+=size_t(n);}int sync=::fsync(fd),closed=::close(fd);req(sync==0&&closed==0,"checkpoint sync");req(std::rename(tmp.c_str(),path.c_str())==0,"checkpoint rename");auto d=path.substr(0,path.find_last_of('/'));int dirfd=::open(d.c_str(),O_RDONLY|O_DIRECTORY);req(dirfd>=0,"checkpoint directory");sync=::fsync(dirfd);closed=::close(dirfd);req(sync==0&&closed==0,"checkpoint directory sync");}
struct VM{const MediaSet m;const B labels;const Grid seed;State committed;W version=0;std::string receipt;W fuel=0,dispatch=0;VM(MediaSet a,B y,Grid g):m(std::move(a)),labels(std::move(y)),seed(std::move(g)){validate(m);req(labels.size()==m[1].d&&seed.size()==V,"fixtures");for(auto a:labels)req(a<=1,"label");}
 template<class F>void visit(unsigned id,F fn)const{auto&a=m[id];size_t i=0;for(unsigned z=0;z<a.d;++z)for(unsigned y=0;y<a.h;++y)for(unsigned x=0;x<a.w;++x){fn(addr(x,y,a.z+z),i,z);i+=a.b;}}
 static W signal(unsigned id,W v){if(id<2)return (77*(v&255)+150*((v>>8)&255)+29*((v>>16)&255))>>8;if(id==2){int s=v&65535;if(s>=32768)s-=65536;return std::abs(s);}return v!=0;}
 std::vector<W> features(unsigned id,const State* s)const{auto&a=m[id];std::vector<W> f(a.d);visit(id,[&](W p,size_t i,unsigned z){W v=0;if(s)v=s->mem.get(p);else for(unsigned k=0;k<a.b;++k)v|=W(a.raw[i+k])<<(8*k);f[z]+=signal(id,v);});if(id!=3)for(auto& v:f)v/=W(a.w)*a.h;return f;}
 Rows fuse(const std::array<std::vector<W>,4>& f)const{for(unsigned i=0;i<4;++i)req(f[i].size()==m[i].d,"missing features");Rows r;for(unsigned t=0;t<m[1].d;++t)r.push_back({f[0][0]/255.,f[1][t]/255.,f[2][t]/32768.,f[3][t]/double(m[3].w*m[3].h)});return r;}
 B decode(unsigned id,const State& s)const{B b(m[id].raw.size());visit(id,[&](W p,size_t i,unsigned){W v=s.mem.get(p);for(unsigned k=0;k<m[id].b;++k)b[i+k]=v>>(8*k);req((v>>(8*m[id].b))==0,"media high bits");});return b;}
 void run(const Prog& p,bool opt=true,W budget=100000,int fault=0){valid(p);State s; // each invocation is an isolated job, not a continuation
 fuel=dispatch=0;W work=0;auto charge=[&](W n){req(n<=100000000-work,"kernel work quota");work+=n;};std::string proof;bool accepted=false;size_t pc=0;while(pc<p.size()){I i(p[pc]);++dispatch;W cost=1;
 if(opt&&(i.op==ADD||i.op==MUL)){W a=1,b=0;size_t j=pc;for(;j<p.size();++j){I k(p[j]);if(k.d!=i.d||(k.op!=ADD&&k.op!=MUL))break;if(k.op==ADD)b+=k.imm;else{a*=k.imm;b*=k.imm;}}cost=j-pc;req(cost<=budget-fuel,"fuel");fuel+=cost;s.r[i.d]=a*s.r[i.d]+b;pc=j;continue;}
 req(fuel<budget,"fuel");++fuel;++pc;switch(i.op){case SET:s.r[i.d]=i.imm;break;case ADD:s.r[i.d]+=i.imm;break;case MUL:s.r[i.d]*=i.imm;break;case XOR:s.r[i.d]^=i.imm;break;case DEC:--s.r[i.d];break;case JNZ:if(s.r[i.d])pc=i.imm;break;
 case LOAD:case STORE:{W a=s.r[i.s];auto c=coords(a);req(c[0]<64&&c[1]<64&&c[2]<64,"CPU region permission");if(i.op==LOAD)s.r[i.d]=s.mem.get(a);else s.mem.put(a,s.r[i.d]);break;}
 case ENC:{unsigned id=i.imm;auto&a=m[id];charge(a.raw.size());visit(id,[&](W p,size_t j,unsigned){W v=0;for(unsigned k=0;k<a.b;++k)v|=W(a.raw[j+k])<<(8*k);s.mem.put(p,v);});s.enc[id]=true;s.decoded[id].clear();s.f[id].clear();s.fused.clear();s.net=Net{};s.pred.clear();break;}
 case DECODE:charge(m[i.imm].raw.size());req(s.enc[i.imm],"encode first");s.decoded[i.imm]=decode(i.imm,s);break;
 case FEATURE:charge(m[i.imm].raw.size());req(s.enc[i.imm],"encode first");s.f[i.imm]=features(i.imm,&s);s.fused.clear();s.net=Net{};s.pred.clear();break;
 case FUSE:s.fused=fuse(s.f);s.net=Net{};s.pred.clear();break;
 case STENCIL:charge(W(i.imm)*V);s.grid=evolve(seed,i.imm,opt);s.gridT=i.imm;s.gridDone=true;break;
 case TRAIN:charge(W(i.imm)*64*128);req(s.fused.size()==labels.size(),"fuse first");s.net.train(s.fused,labels,i.imm);s.pred.clear();break;
 case PREDICT:req(s.net.trained,"train first");s.pred.clear();for(auto x:s.fused)s.pred.push_back(s.net.forward(x)>=.5);break;
 case VERIFY:{charge(W(s.gridT)*V);if(fault==1)s.mem.put(addr(0,0,m[0].z),s.mem.get(addr(0,0,m[0].z))^1);std::array<std::vector<W>,4> ref;for(unsigned j=0;j<4;++j){req(s.enc[j]&&s.decoded[j]==m[j].raw&&decode(j,s)==m[j].raw,"media reconstruction");ref[j]=features(j,nullptr);req(ref[j]==s.f[j],"feature mismatch");}req(fuse(ref)==s.fused,"fusion mismatch");req(s.gridDone&&s.grid==evolve(seed,s.gridT,false),"stencil mismatch");req(s.net.trained&&s.pred.size()==labels.size(),"prediction missing");for(size_t j=0;j<s.pred.size();++j)req(s.pred[j]==(s.net.forward(s.fused[j])>=.5),"prediction mismatch");proof=digest(s,p,version+1);if(fault==2)s.mem.put(addr(0,0,0),s.mem.get(addr(0,0,0))^1);break;}
 case COMMIT:req(!proof.empty()&&proof==digest(s,p,version+1),"stale verification");accepted=true;break;
 case HALT:req(accepted&&pc==p.size(),"uncommitted");committed=std::move(s);receipt=proof;++version;return;
 default:req(false,"unreachable");}}
 req(false,"missing halt");}
};
Prog program(){Prog p={ins(SET,0,0,7),ins(SET,1,0,100),ins(ADD,0,0,3),ins(MUL,0,0,5),ins(ADD,0,0,7),ins(MUL,0,0,2),ins(DEC,1),ins(JNZ,1,0,2),ins(SET,2,0,9),ins(STORE,0,2),ins(LOAD,3,2)};for(unsigned i=0;i<4;++i){p.push_back(ins(ENC,0,0,i));p.push_back(ins(FEATURE,0,0,i));p.push_back(ins(DECODE,0,0,i));}for(W a:{ins(FUSE),ins(STENCIL,0,0,127),ins(TRAIN,0,0,600),ins(PREDICT),ins(VERIFY),ins(COMMIT),ins(HALT)})p.push_back(a);return p;}
int main(int argc,char** argv){try{req(argc==2,"usage: jx directory");std::string dir=argv[1];auto path=[&](std::string s){return dir+"/"+s;};MediaSet m={Media{16,16,1,3,1024,readfile(path("image.rgb"))},Media{16,16,96,3,2048,readfile(path("video.rgb"))},Media{64,1,96,2,3072,readfile(path("audio.pcm"))},Media{8,1,96,1,4096,readfile(path("text.raw"))}};auto y=readfile(path("labels.raw"));Grid g(V);std::mt19937_64 rng(20261213);for(auto& x:g)x=rng();VM a(m,y,g),b(m,y,g);auto p=program();B bin;for(W x:p)append(bin,x);writefile(path("program.bin"),bin);auto raw=readfile(path("program.bin"),32768);req(raw.size()%8==0,"bytecode length");Prog loaded;for(size_t i=0;i<raw.size();i+=8)loaded.push_back(word(raw,i));a.run(loaded,false);b.run(loaded,true);req(a.receipt==b.receipt&&a.fuel==b.fuel,"reference mismatch");std::cout<<"instructions="<<p.size()<<" bytes="<<bin.size()<<"\nsemantic_fuel="<<a.fuel<<" reference_dispatch="<<a.dispatch<<" optimised_dispatch="<<b.dispatch<<"\nreceipt_sha256="<<b.receipt<<"\n";unsigned hit=0,train=0;for(size_t i=0;i<y.size();++i){if(i<64)train+=b.committed.pred[i]==y[i];else hit+=b.committed.pred[i]==y[i];}std::cout<<"training_accuracy="<<train<<"/64 heldout_accuracy="<<hit<<"/32\n";
 unsigned checks=0;for(unsigned t:{0u,1u,2u,7u,15u,16u,17u,31u,63u,127u,255u,1000u}){req(evolve(g,t,true)==evolve(g,t,false),"fold test");++checks;}std::cout<<"stencil_checks="<<checks<<"/12\n";
 auto negative=[&](const char* name,Prog q,W budget=100000,int fault=0,bool opt=true){auto old=b.receipt;auto ver=b.version;auto previous=digest(b.committed,p,ver);bool fail=false;try{b.run(q,opt,budget,fault);}catch(const std::exception& e){fail=true;std::cout<<"rejected "<<name<<": "<<e.what()<<"\n";}req(fail&&b.receipt==old&&b.version==ver&&digest(b.committed,p,ver)==previous,"rollback failure");++checks;};
 auto q=p;q[0]|=1ULL<<32;negative("reserved bits",q);q=p;q[0]=ins(SET,16);negative("register",q);q=p;q[0]=0xEEULL<<56;negative("unknown opcode",q);q=p;q[7]=ins(JNZ,1,0,999);negative("bad branch",q);q=p;q.pop_back();negative("missing halt",q);q=p;q[8]=ins(SET,2,0,1000000);negative("noncanonical address",q);q=p;q[8]=ins(SET,2,0,1024);negative("protected media store",q);negative("fuel reference",p,50,0,false);negative("fuel optimised",p,50);negative("preverify corruption",p,100000,1);negative("postverify mutation",p,100000,2);q=p;q[q.size()-4]=ins(FUSE);negative("stale inference",q);
 auto bad=m;bad[0].b=1;bool reject=false;try{VM x(bad,y,g);}catch(...){reject=true;}req(reject,"invalid media accepted");++checks;std::cout<<"negative_checks="<<checks-12<<"/13\n";
 auto tile=b.committed.mem.tiles.size();size_t total=0;for(unsigned i=0;i<4;++i){auto& d=b.committed.decoded[i];writefile(path("decoded_"+std::to_string(i)+".raw"),d);total+=d.size();}writefile(path("predictions.raw"),b.committed.pred);std::cout<<"media_roundtrip=4/4 bytes="<<total<<" tiles="<<tile<<" tile_payload="<<tile*V*8<<"\n";req(hit>=30,"heldout target");auto snap=snapshot(b.committed,p,b.version);checkpoint(path("checkpoint.bin"),snap);auto restored=readfile(path("checkpoint.bin"),16000000);req(restored==snap&&sha(restored)==b.receipt,"checkpoint integrity");restored[0]^=1;req(sha(restored)!=b.receipt,"checkpoint corruption");std::cout<<"checkpoint_bytes="<<snap.size()<<" SHA256 readback and corruption check: 2/2\n";return 0;}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}}
