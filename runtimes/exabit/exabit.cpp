// JARVIS-X Exabit runtime v1.0: C++20, POSIX, OpenSSL, zlib.
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/sha.h>
#include <zlib.h>
#include <unistd.h>
namespace jx {
using B=std::vector<unsigned char>; using U=uint64_t; namespace fs=std::filesystem;
constexpr U L=1000000, T=L/32, CAP=L*L*L/8, N=4096;
void check(bool v,const char* m){if(!v)throw std::runtime_error(m);}
U morton(U x,U y,U z){check(x<L&&y<L&&z<L,"coordinate");U r=0;for(int i=0;i<20;++i)r|=((x>>i&1)<<(3*i))|((y>>i&1)<<(3*i+1))|((z>>i&1)<<(3*i+2));return r;}
std::array<U,3> xyz(U m){std::array<U,3> a{};for(int i=0;i<20;++i)for(int d=0;d<3;++d)a[d]|=(m>>(3*i+d)&1)<<i;return a;}
U base(U shard){check(shard<T*T*T,"capacity");return morton(32*(shard/(T*T)),32*(shard/T%T),32*(shard%T));}
B sha(const B& b){B d(32);SHA256(b.data(),b.size(),d.data());return d;}
void write(std::ostream& o,const B& b){o.write((const char*)b.data(),b.size());check(bool(o),"write");}
B read(std::istream& i,size_t n){B b(n);if(n)i.read((char*)b.data(),n);check(bool(i),"truncated input");return b;}
void put(std::ostream& o,U n){B b(8);for(int k=0;k<8;++k)b[k]=n>>(8*k);write(o,b);}
U get(std::istream& i){auto b=read(i,8);U n=0;for(int k=0;k<8;++k)n|=U(b[k])<<(8*k);return n;}
int bit(const B& b,U j){return (b[j/8]>>(j%8))&1;}
void set(B& b,U j,int v){if(v)b[j/8]|=1u<<(j%8);}
// Adaptive integer ANN: one causal perceptron, shared weights, reset per shard.
// Negative-axis Morton neighbors always precede the current lane; no float ABI.
B predict(const B& in,bool inverse){B out(in.size()),known(in.size());int w[4]={0,1,1,1};for(U j=0;j<in.size()*8;++j){auto p=xyz(j);int f[4]={1,0,0,0};for(int d=0;d<3;++d)if(p[d]){auto q=p;--q[d];U k=morton(q[0],q[1],q[2]);check(k<j,"causality");f[d+1]=2*bit(known,k)-1;}int s=0;for(int d=0;d<4;++d)s+=w[d]*f[d];int h=s>0;int v=bit(in,j)^ (inverse?h:0);set(known,j,v);set(out,j,inverse?v:(v^h));if(h!=v)for(int d=0;d<4;++d)w[d]=std::clamp(w[d]+(2*v-1)*f[d],-16,16);}return out;}
unsigned char gf(unsigned char x){return (x<<1)^((x&128)?0x1b:0);}
void shear(B& b,bool inv){for(size_t i=0;i+8<b.size();i+=16)for(size_t k=0;k<8&&i+8+k<b.size();++k){auto& a=b[i+k];auto& c=b[i+8+k];if(inv){a^=gf(c);c^=gf(a);}else{c^=gf(a);a^=gf(c);}}}
B zip(const B& b){uLongf n=compressBound(b.size());B r(n);check(compress2(r.data(),&n,b.data(),b.size(),6)==Z_OK,"compress");r.resize(n);return r;}
B unzip(const B& b,size_t n){B r(n);uLongf m=n;check(uncompress(r.data(),&m,b.data(),b.size())==Z_OK&&m==n,"deflate");return r;}
B decode(U mode,const B& b,size_t n){check(mode<=2,"codec");if(!mode){check(b.size()==n,"raw length");return b;}auto r=unzip(b,n);if(mode==2){shear(r,true);r=predict(r,true);}return r;}
struct Candidate{U mode=0;B bytes;};
Candidate encode(const B& raw){Candidate c{0,raw};auto a=zip(raw);if(a.size()<c.bytes.size())c={1,a};auto r=predict(raw,false);shear(r,false);auto z=zip(r);if(z.size()<c.bytes.size())c={2,z};check(decode(c.mode,c.bytes,raw.size())==raw,"CTR candidate");return c;}
// Transaction stages in same destination directory; publish only after verification.
struct Tx{fs::path dst,tmp;bool done=false;Tx(fs::path p):dst(p){std::string s=dst.string()+".tmp.XXXXXX";std::vector<char> a(s.begin(),s.end());a.push_back(0);int fd=mkstemp(a.data());check(fd>=0,"temp");close(fd);tmp=a.data();}~Tx(){if(!done){std::error_code ec;fs::remove(tmp,ec);}}void commit(){fs::rename(tmp,dst);done=true;}};
void run(bool inv,const fs::path& src,const fs::path& dst){check(!fs::exists(dst)||!fs::equivalent(src,dst),"same file");std::ifstream i(src,std::ios::binary);check(bool(i),"open input");Tx tx(dst);std::ofstream o(tx.tmp,std::ios::binary|std::ios::trunc);check(bool(o),"open output");const B magic={'J','X','E','X','1',0,0,0};U total=0;if(inv){check(read(i,8)==magic,"magic");total=get(i);}else{total=fs::file_size(src);write(o,magic);put(o,total);}check(total<=CAP,"logical capacity");U count[3]={};for(U off=0;off<total;off+=N){U n=std::min(N,total-off),id=base(off/N);if(inv){check(get(i)==id,"Morton shard order");U mode=get(i),len=get(i);check(mode<=2&&len<=n&&len>0,"record bounds");auto hash=read(i,32);auto raw=decode(mode,read(i,len),n);check(sha(raw)==hash,"SHA256 mismatch");write(o,raw);++count[mode];}else{auto raw=read(i,n);auto c=encode(raw);put(o,id);put(o,c.mode);put(o,c.bytes.size());write(o,sha(raw));write(o,c.bytes);++count[c.mode];}}check(i.peek()==EOF&&!i.bad(),"trailing input");o.flush();check(bool(o),"flush");o.close();check(!o.fail(),"close");tx.commit();std::cout<<"{\"status\":\"COMMIT\",\"bytes\":"<<total<<",\"raw\":"<<count[0]<<",\"deflate\":"<<count[1]<<",\"ann_gf\":"<<count[2]<<"}\n";}
void selftest(){U s=1234567;auto rng=[&](){s^=s<<13;s^=s>>7;s^=s<<17;return s;};for(int i=0;i<100000;++i){U x=rng()%L,y=rng()%L,z=rng()%L;check(xyz(morton(x,y,z))==std::array<U,3>{x,y,z},"Morton inverse");}for(int i=0;i<1000;++i){B b(1+rng()%N);for(auto& x:b)x=rng();auto r=predict(b,false);check(predict(r,true)==b,"ANN inverse");auto c=r;shear(c,false);check(decode(2,zip(c),b.size())==b,"ANN codec inverse");shear(c,true);check(c==r,"GF inverse");auto a=encode(b);check(decode(a.mode,a.bytes,b.size())==b,"codec inverse");}std::cout<<"SELFTEST PASS: 100000 Morton, 1000 ANN/GF/codec cycles\n";}
}
int main(int argc,char** argv){try{if(argc==2&&std::string(argv[1])=="selftest")jx::selftest();else if(argc==4&&(std::string(argv[1])=="encode"||std::string(argv[1])=="decode"))jx::run(std::string(argv[1])=="decode",argv[2],argv[3]);else throw std::runtime_error("usage: exabit selftest | encode INPUT OUTPUT | decode INPUT OUTPUT");return 0;}catch(const std::exception& e){std::cerr<<"ROLLBACK: "<<e.what()<<'\n';return 1;}}
