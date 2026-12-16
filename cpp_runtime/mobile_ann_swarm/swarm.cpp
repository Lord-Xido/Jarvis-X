// JARVIS-X: bounded native C++17 inference and verification port.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>
#include <openssl/sha.h>
#include <zlib.h>
using I=std::int64_t; using U=std::uint64_t; using B=std::vector<unsigned char>;
constexpr int S=8,N=S*S*S,H=16,R=4,W=1290,Y=2796;
constexpr U CAP=1000000000000ULL; constexpr size_t PAGE=4096;
using P=std::array<int,3>; using V=std::array<I,H>; using Field=std::array<V,N>;
using Seq=std::array<Field,R+1>; using Hash=std::array<unsigned char,32>;
void need(bool b,const char* s){if(!b)throw std::runtime_error(s);}
int mod(int x){return (x%S+S)%S;}
int idx(P p){return (mod(p[0])*S+mod(p[1]))*S+mod(p[2]);}
P xyz(int i){return {i/(S*S),i/S%S,i%S};}
P enc(P p){auto [x,y,z]=p;return {mod(x+y),mod(y+z),mod(x+y+z)};}
P dec(P p){auto [a,b,c]=p;return {mod(c-b),mod(a+b-c),mod(c-a)};}
U address(U x,U y,U z){need(x<10000&&y<10000&&z<10000,"address bounds");return x+10000*y+100000000*z;}
std::array<int,6> neighbors(P p){auto [x,y,z]=p;return {idx({x+1,y,z}),idx({x-1,y,z}),idx({x,y+1,z}),idx({x,y-1,z}),idx({x,y,z+1}),idx({x,y,z-1})};}
struct Input{I x,y;std::array<I,8> sensor;};
struct Local{std::array<I,6> cpu;V neural,base;};
Local local(Input a){Local l{};for(int j=0;j<6;++j){l.cpu[j]=(a.x+(j+1)*a.y)%65521;l.base[j]=l.cpu[j]*1024/65521;}for(int j=0;j<H;++j){I v=0;for(int k=0;k<8;++k)v+=a.sensor[k]*(((j+1)*(k+3))%11-5);l.neural[j]=std::max<I>(0,v);if(j<10)l.base[j+6]=std::min<I>(65521,l.neural[j])*1024/65521;}return l;}
Seq evolve(const Field& base,int workers){Seq s{};s[0]=base;for(int t=0;t<R;++t){std::vector<std::thread> ts;auto job=[&](int w){for(int i=w;i<N;i+=workers){auto ns=neighbors(xyz(i));for(int j=0;j<H;++j){I v=2*s[t][i][j]+2*base[i][j];for(auto n:ns)v+=s[t][n][j];s[t+1][i][j]=std::max<I>(0,v/10);}}};if(workers==1)job(0);else{for(int w=0;w<workers;++w)ts.emplace_back(job,w);for(auto& th:ts)th.join();}}return s;}
using Weights=std::array<I,1+(R+1)*H>;
I floor_div(I a,I b){I q=a/b;return q-(a%b<0);}
I predict(const Seq& s,int i,const Weights& q){I v=1024*q[0];int k=1;for(auto& f:s)for(I a:f[i])v+=a*q[k++];return floor_div(v+(1<<19),1<<20);}
Hash seal(const B& b){Hash h{};SHA256(b.data(),b.size(),h.data());return h;}
void put(B& b,I x){U u=static_cast<U>(x);for(int i=0;i<8;++i)b.push_back(static_cast<unsigned char>(u>>(8*i)));}
I get(const B& b,size_t& p){need(p<=b.size()&&b.size()-p>=8,"truncated record");U v=0;for(int i=0;i<8;++i)v|=U(b[p++])<<(8*i);need(v<=0x7fffffffffffffffULL,"record value");return I(v);}
B pack(const B& b){need(b.size()<=PAGE,"record size");uLongf n=compressBound(b.size());B z(n);need(compress2(z.data(),&n,b.data(),b.size(),6)==Z_OK,"compress");z.resize(n);return z;}
B unpack(const B& b,size_t expected){need(expected<=PAGE&&b.size()<=PAGE&&!b.empty(),"packed bounds");B out(expected+1);z_stream s{};s.next_in=const_cast<unsigned char*>(b.data());s.avail_in=b.size();s.next_out=out.data();s.avail_out=out.size();need(inflateInit(&s)==Z_OK,"inflate init");int r=inflate(&s,Z_FINISH);bool ok=r==Z_STREAM_END&&s.total_out==expected&&s.avail_in==0;inflateEnd(&s);need(ok,"bad compressed record");out.resize(expected);return out;}
struct NAND{std::map<U,std::array<unsigned char,PAGE>> pages;void write(U a,const B& b){need(a<=CAP&&b.size()<=CAP-a,"write bounds");for(size_t i=0;i<b.size();++i)pages[(a+i)/PAGE][(a+i)%PAGE]=b[i];}B read(U a,size_t n)const{need(a<=CAP&&n<=CAP-a&&n<=PAGE,"read bounds");B b(n);for(size_t i=0;i<n;++i){auto p=pages.find((a+i)/PAGE);if(p!=pages.end())b[i]=p->second[(a+i)%PAGE];}return b;}};
B record(P p,Input in,Local l,V h,I pred){B b;for(auto v:p)put(b,v);put(b,in.x);put(b,in.y);for(auto v:in.sensor)put(b,v);for(auto v:l.cpu)put(b,v);for(auto v:l.neural)put(b,v);for(auto v:h)put(b,v);put(b,pred);return b;}
// Analytic sphere rendering; float rounding is local to this C++ renderer.
B render(I pred,int workers){B b(size_t(W)*Y*3);float light=float(.55+std::min<I>(5000,std::max<I>(0,pred))/10000.0);auto job=[&](int lane){for(int y=lane;y<Y;y+=workers)for(int x=0;x<W;++x){float a=(float(x)-W/2.f)/(W*.39f),c=(float(y)-Y/2.f)/(W*.39f);float r=a*a+c*c,z=std::sqrt(std::max(0.f,1-r));float lum=std::clamp((-a*.48f-c*.36f+z*.8f)*light,0.f,1.f);float bg=std::clamp(17.f+22.f*(1-std::abs(c)/3.f),0.f,255.f);int lo[]={22,47,82},hi[]={93,176,170};for(int k=0;k<3;++k)b[(size_t(y)*W+x)*3+k]=static_cast<unsigned char>(r<=1?lo[k]+hi[k]*lum:bg+k*8);}};if(workers==1)job(0);else{std::vector<std::thread> ts;for(int k=0;k<workers;++k)ts.emplace_back(job,k);for(auto& t:ts)t.join();}return b;}
int main(int argc,char** argv){try{auto start=std::chrono::steady_clock::now();std::ifstream f(argc>1?argv[1]:"fixture.txt");need(bool(f),"fixture file");Weights q;for(auto& w:q){need(bool(f>>w)&&w>=-100000000&&w<=100000000,"weight");}std::array<Input,N> in;std::array<Local,N> ls;Field base,expected;std::array<I,N> out,target;
for(int i=0;i<N;++i){auto& a=in[i];need(bool(f>>a.x>>a.y)&&a.x>=0&&a.x<W&&a.y>=0&&a.y<Y,"touch");for(auto& v:a.sensor)need(bool(f>>v)&&v>=0&&v<=12288,"sensor");ls[i]=local(a);base[i]=ls[i].base;I v;for(auto n:ls[i].cpu)need(bool(f>>v)&&v==n,"CPU Python oracle");for(auto n:ls[i].neural)need(bool(f>>v)&&v==n,"neural Python oracle");for(auto& n:expected[i])need(bool(f>>n),"hidden fixture");need(bool(f>>out[i]>>target[i])&&target[i]>=0&&target[i]<=10000,"target");}std::string tail;need(!(f>>tail),"trailing fixture");
auto s=evolve(base,6);need(s==evolve(base,1)&&s[R]==expected,"message replay/oracle");std::array<NAND,N> storage;std::array<B,N> accepted;std::array<Hash,N> hashes;std::array<Input,N> recovered;std::array<bool,N> seen{};U a=address(17,23,41);double err=0;int faults=0;
for(int i=0;i<N;++i){P p=xyz(i),e=enc(p);int k=idx(e);need(dec(e)==p&&!seen[k],"geometry");seen[k]=true;I v=predict(s,i,q);need(v==out[i],"readout Python oracle");err+=double(v-target[i])*(v-target[i]);B raw=record(p,in[i],ls[i],s[R][i],v);auto z=pack(raw);need(z.size()<=PAGE,"compressed bounds");auto& n=storage[k];n.write(a,z);n.write(CAP-1,B{165});need(n.read(CAP-1,1)==B{165}&&n.read(0,8)==B(8),"sparse boundaries");auto back=unpack(n.read(a,z.size()),raw.size());need(back==raw,"roundtrip");hashes[k]=seal(raw);accepted[k]=back;size_t pos=0;P p2{};for(auto& x:p2)x=int(get(back,pos));need(p2==p,"record coordinate");auto& ri=recovered[i];ri.x=get(back,pos);ri.y=get(back,pos);for(auto& x:ri.sensor)x=get(back,pos);
if(i%32==0){need(!z.empty(),"empty compressed record");B bad(z.begin(),z.end()-1);B extra=z;extra.push_back(0);B alt=raw;alt.back()^=1;for(auto& candidate:std::array<B,3>{bad,extra,pack(alt)}){bool ok=false;try{ok=seal(unpack(candidate,raw.size()))==hashes[k];}catch(const std::runtime_error&){}need(!ok&&accepted[k]==raw,"fault rollback");++faults;}}}
Field rb;for(int i=0;i<N;++i)rb[i]=local(recovered[i]).base;auto replay=evolve(rb,1);need(replay==s,"decoded replay");B root;size_t pages=0;for(int k=0;k<N;++k){need(seal(accepted[k])==hashes[k],"accepted state");root.insert(root.end(),hashes[k].begin(),hashes[k].end());pages+=storage[k].pages.size();}for(int i=0;i<N;++i){need(predict(replay,i,q)==out[i],"decoded readout");}
for(int i:{0,N/2,N-1}){auto image=render(out[i],6);need(image==render(out[i],1),"frame parallel equivalence");if(i==0){std::ofstream o("native.ppm",std::ios::binary);o<<"P6\n"<<W<<" "<<Y<<"\n255\n";o.write(reinterpret_cast<const char*>(image.data()),image.size());need(bool(o),"write frame");}}
std::cout<<"nodes="<<N<<"\nCPU_oracle="<<N*6<<"\nneural_oracle="<<N*16<<"\nmessage_components="<<N*H<<"\nreadout_oracle="<<N<<"\nmessages="<<N*6*R<<"\nRMSE="<<std::sqrt(err/N)<<"\nnode_records="<<N<<"\npage_payload_bytes="<<pages*PAGE<<"\nfaults_rejected="<<faults<<"\nframe_pixels="<<3ULL*W*Y<<"\nroot_sha256=";const char* hex="0123456789abcdef";for(auto c:seal(root))std::cout<<hex[c>>4]<<hex[c&15];std::cout<<"\nPASS\nelapsed_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<'\n';}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
