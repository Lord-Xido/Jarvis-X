// JARVIS-X Omega: bounded file-level 3D predictive codec and adaptive kernel search.
// C++17, zlib, OpenSSL. Original uploaded source is not modified.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>
#include <openssl/sha.h>
namespace fs=std::filesystem;
using B=std::vector<uint8_t>; using Clock=std::chrono::steady_clock;
constexpr int N=16,V=4096,Q=65536; constexpr size_t LIMIT=64u*1024*1024;
void req(bool a,const char* m){if(!a)throw std::runtime_error(m);}
using Digest=std::array<uint8_t,32>;
Digest sha(const B& b,size_t n){Digest d{};SHA256(b.data(),n,d.data());return d;}
B read(const fs::path& p,size_t cap=LIMIT){auto n=fs::file_size(p);req(n<=cap,"input limit");B b(n);std::ifstream f(p,std::ios::binary);req(bool(f),"open");if(n)f.read((char*)b.data(),n);req(bool(f),"read");return b;}
void write(const fs::path& p,const B& b){std::ofstream f(p,std::ios::binary);req(bool(f),"open output");if(!b.empty())f.write((const char*)b.data(),b.size());req(bool(f),"write");}
uint64_t morton(unsigned x,unsigned y,unsigned z){req(x<1000000&&y<1000000&&z<1000000,"coordinate bounds");uint64_t r=0;for(int j=0;j<20;j++)for(int k=0;k<3;k++)r|=uint64_t(((k==0?x:k==1?y:z)>>j)&1)<<(3*j+k);return r;}
std::array<unsigned,3> inv(uint64_t m){std::array<unsigned,3> a{};for(int j=0;j<20;j++)for(int k=0;k<3;k++)a[k]|=unsigned((m>>(3*j+k))&1)<<j;return a;}
struct Pos{int i,a,b,c;}; std::array<std::vector<Pos>,3> order;
int ti(int t){req(t==4||t==8||t==16,"tile");return t==4?0:t==8?1:2;}
void init(){for(int t:{4,8,16}){auto& o=order[ti(t)];std::array<bool,V> seen{};for(int z=0;z<N;z+=t)for(int y=0;y<N;y+=t)for(int x=0;x<N;x+=t)for(int m=0;m<t*t*t;m++){auto a=inv(m);int i=x+a[0]+N*(y+a[1]+N*(z+a[2]));Pos p{i,a[0]?i-1:-1,a[1]?i-N:-1,a[2]?i-N*N:-1};req(!seen[i],"duplicate");for(int k:{p.a,p.b,p.c})req(k<0||seen[k],"causality");seen[i]=true;o.push_back(p);}req(o.size()==V,"coverage");}}
struct Genome{int tile=16;std::array<int32_t,8> w{Q,0,0,0,0,0,0,0};};
// Eight fixed nonlinear/linear features, learned Q16.16 output neuron.
std::array<int,8> feat(const uint8_t* b,Pos p){int a=p.a<0?0:b[p.a],c=p.c<0?0:b[p.c],d=p.b<0?0:b[p.b];return {a,d,c,(a+d)/2,(a+c)/2,(d+c)/2,std::max({a,d,c})-std::min({a,d,c}),255};}
int predict(const Genome& g,const std::array<int,8>& f){int64_t s=0;for(int j=0;j<8;j++)s+=int64_t(g.w[j])*f[j];return int(std::clamp<int64_t>(s/Q,0,255));}
B transform(const B& b,const Genome& g,bool decode){B r(b.size());auto& o=order[ti(g.tile)];for(size_t base=0;base<b.size();base+=V){size_t n=std::min<size_t>(V,b.size()-base),j=0;for(auto p:o){if(size_t(p.i)>=n)continue;if(decode){int v=predict(g,feat(r.data()+base,p));r[base+p.i]=b[base+j++]^v;}else{int v=predict(g,feat(b.data()+base,p));r[base+j++]=b[base+p.i]^v;}}req(j==n,"tile length");}return r;}
B zip(const B& b){uLongf n=compressBound(b.size());B c(n);req(compress2(c.data(),&n,b.data(),b.size(),1)==Z_OK,"compress");c.resize(n);return c;}
B unzip(const B& b,size_t start,size_t end,size_t len){B out(std::max<size_t>(1,len));uLongf n=out.size();uLong s=end-start;req(uncompress2(out.data(),&n,b.data()+start,&s)==Z_OK&&n==len&&s==end-start,"decompress");out.resize(len);return out;}
void put(B& b,uint64_t x,int n){for(int i=0;i<n;i++)b.push_back(uint8_t(x>>(8*i)));}
uint64_t get(const B& b,size_t off,int n){req(off+n<=b.size(),"truncated");uint64_t v=0;for(int i=0;i<n;i++)v|=uint64_t(b[off+i])<<(8*i);return v;}
constexpr size_t HEADER=82;
// magic(8), mode(1), tile(1), 8 signed weights encoded with +2Q offset (32), length(8), SHA256(32), payload, archive SHA256(32).
B frame(const B& x,const Genome& g,int mode){B b{'J','X','O','M','E','G','A','1',uint8_t(mode),uint8_t(g.tile)};for(auto w:g.w){req(w>=-2*Q&&w<=2*Q,"weights");put(b,uint32_t(w+2*Q),4);}put(b,x.size(),8);auto d=sha(x,x.size());b.insert(b.end(),d.begin(),d.end());req(b.size()==HEADER,"header size");B p=mode==2?x:zip(mode==1?transform(x,g,false):x);b.insert(b.end(),p.begin(),p.end());d=sha(b,b.size());b.insert(b.end(),d.begin(),d.end());return b;}
B restore(const B& b){req(b.size()>=HEADER+32,"short frame");req(std::string(b.begin(),b.begin()+8)=="JXOMEGA1","magic");size_t end=b.size()-32;auto d=sha(b,end);req(std::equal(d.begin(),d.end(),b.begin()+end),"archive digest");int mode=b[8];req(mode<=2,"mode");Genome g;g.tile=b[9];ti(g.tile);for(int i=0;i<8;i++){auto w=get(b,10+i*4,4);req(w<=4*Q,"weight range");g.w[i]=int32_t(w)-2*Q;}size_t n=get(b,42,8);req(n<=LIMIT,"decoded limit");B x;if(mode==2){req(end-HEADER==n,"raw length");x.assign(b.begin()+HEADER,b.begin()+end);}else{x=unzip(b,HEADER,end,n);if(mode==1)x=transform(x,g,true);}d=sha(x,x.size());req(std::equal(d.begin(),d.end(),b.begin()+50),"source digest");return x;}
struct Score{size_t bytes;uint64_t sse;};
Score score(const B& b,const Genome& g){uint64_t s=0;for(auto p:order[ti(g.tile)])if(size_t(p.i)<b.size()){int e=int(b[p.i])-predict(g,feat(b.data(),p));s+=e*e;}return {zip(transform(b,g,false)).size(),s};}
bool better(Score a,Score b){return a.bytes<b.bytes||(a.bytes==b.bytes&&a.sse<b.sse);}
Genome learn(const B& b,Genome g,int k){std::array<int64_t,8> grad{};for(auto p:order[ti(g.tile)])if(size_t(p.i)<b.size()){auto f=feat(b.data(),p);int e=int(b[p.i])-predict(g,f);for(int j=0;j<8;j++)grad[j]+=int64_t(e)*f[j];}int lr=Q/4-(Q/5)*k/1000;for(int j=0;j<8;j++){int64_t delta=grad[j]*lr/(int64_t(std::max<size_t>(1,b.size()))*65025);g.w[j]=int32_t(std::clamp<int64_t>(g.w[j]+delta,-2*Q,2*Q));}return g;}
B block(const B& x,size_t k){size_t a=k*V,n=std::min<size_t>(V,x.size()-a);return B(x.begin()+a,x.begin()+a+n);}
struct Job{fs::path path;B data;Genome g;size_t train=0,total=0;int commits=0;};
void evolve(std::vector<Job>& jobs,const fs::path& out){fs::create_directories(out);std::ofstream trace(out/"trace.csv");req(bool(trace),"trace");trace<<"iteration,file_id,train_block,validation_block,incumbent_bytes,candidate_bytes,incumbent_sse,candidate_sse,tile,action\n";std::mt19937 rng(42);int commits=0,roundtrips=0,faults=0;for(int k=1;k<=1000;k++){auto& j=jobs[(k-1)%jobs.size()];if(j.train<2){trace<<k<<','<<(k-1)%jobs.size()<<",-1,-1,0,0,0,0,"<<j.g.tile<<",SKIP_SMALL\n";continue;}size_t a=rng()%j.train,b=(a+1+rng()%(j.train-1))%j.train;B x=block(j.data,a),v=block(j.data,b);Genome c=j.g;if(k%3==0)c.tile=4<<(rng()%3);if(k%11==0){c.w.fill(0);c.w[rng()%3]=Q;}c=learn(x,c,k);Score old=score(v,j.g),now=score(v,c);B p=frame(v,c,1);req(restore(p)==v,"candidate round trip");roundtrips++;if(k%20==0){for(size_t off:{size_t(9),HEADER,p.size()-1}){B bad=p;bad[off]^=1;bool reject=false;try{restore(bad);}catch(const std::runtime_error&){reject=true;}req(reject,"fault accepted");faults++;}}bool ok=better(now,old);if(ok){j.g=c;j.commits++;commits++;}trace<<k<<','<<(k-1)%jobs.size()<<','<<a<<','<<b<<','<<old.bytes<<','<<now.bytes<<','<<old.sse<<','<<now.sse<<','<<j.g.tile<<','<<(ok?"COMMIT":"KEEP")<<'\n';}
std::cout<<"iterations=1000 commits="<<commits<<" candidate_roundtrips="<<roundtrips<<" fault_rejections="<<faults<<"\n";size_t raw=0,baseline=0,neural=0,selected=0,holdbase=0,holdneural=0;double tb=0,tn=0;for(size_t i=0;i<jobs.size();i++){auto& j=jobs[i];auto a=Clock::now();B base=frame(j.data,j.g,0);req(restore(base)==j.data,"base");auto b=Clock::now();B nn=frame(j.data,j.g,1);req(restore(nn)==j.data,"neural");auto c=Clock::now();B plain=frame(j.data,j.g,2);B* best=&base;int mode=0;if(nn.size()<best->size()){best=&nn;mode=1;}if(plain.size()<best->size()){best=&plain;mode=2;}auto name=std::to_string(i)+"_"+j.path.filename().string();write(out/(name+".jxo"),*best);B recovered=restore(read(out/(name+".jxo"),LIMIT+1024*1024));req(recovered==j.data,"final disk roundtrip");write(out/(name+".decoded"),recovered);size_t hb=0,hn=0;for(size_t k=j.train;k<j.total;k++){B h=block(j.data,k);hb+=zip(h).size();hn+=zip(transform(h,j.g,false)).size();}holdbase+=hb;holdneural+=hn;raw+=j.data.size();baseline+=base.size();neural+=nn.size();selected+=best->size();tb+=std::chrono::duration<double,std::milli>(b-a).count();tn+=std::chrono::duration<double,std::milli>(c-b).count();std::cout<<name<<" raw="<<j.data.size()<<" baseline="<<base.size()<<" neural="<<nn.size()<<" selected="<<best->size()<<" mode="<<mode<<" commits="<<j.commits<<" tile="<<j.g.tile<<" holdout_native="<<hb<<" holdout_neural="<<hn<<" weights=";for(auto w:j.g.w)std::cout<<w<<',';std::cout<<" PASS\n";}
std::cout<<"TOTAL raw="<<raw<<" baseline="<<baseline<<" neural="<<neural<<" selected="<<selected<<" holdout_native="<<holdbase<<" holdout_neural="<<holdneural<<" baseline_ms="<<tb<<" neural_ms="<<tn<<"\nPASS\n";}
int main(int argc,char** argv){try{init();if(argc==4&&std::string(argv[1])=="decode"){write(argv[3],restore(read(argv[2],LIMIT+1024*1024)));return 0;}req(argc>=4&&std::string(argv[1])=="run","usage: run OUTPUT_DIR INPUT... | decode ARCHIVE OUTPUT");std::mt19937 rng(123);for(int i=0;i<1000000;i++){unsigned x=rng()%1000000,y=rng()%1000000,z=rng()%1000000;req(inv(morton(x,y,z))==std::array<unsigned,3>{x,y,z},"Morton");}std::cout<<"Morton round trips=1000000 PASS; causal traversal=3 PASS\n";std::vector<Job> jobs;size_t all=0;for(int i=3;i<argc;i++){Job j;j.path=argv[i];j.data=read(j.path);all+=j.data.size();req(all<=LIMIT,"aggregate input limit");j.total=(j.data.size()+V-1)/V;j.train=j.total/2;jobs.push_back(std::move(j));}evolve(jobs,argv[2]);}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
