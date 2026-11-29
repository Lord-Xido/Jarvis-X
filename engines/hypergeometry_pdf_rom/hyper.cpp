// JARVIS-X OLED 1 Ki coordinate cubed, packed bit VM — C++17, standard library only.
// g++ -O3 -std=c++17 -Wall -Wextra -pedantic jarvis_oled_bit.cpp -o jarvis_oled
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using U=uint32_t; using Q=uint64_t; using B=uint8_t;
using RGB=std::array<B,3>; using Frame=std::vector<RGB>;
constexpr U AX=1u<<10, MASK=AX-1, SIDE=32, VOL=SIDE*SIDE*SIDE;
constexpr Q BASIS=14695981039346656037ull, PRIME=1099511628211ull;
constexpr std::array<int,3> G{204,220,236};
void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
Q mix(Q h,B b){return (h^b)*PRIME;}
Q hashword(Q h,Q x){for(int i=0;i<8;++i){h=mix(h,B(x));x>>=8;}return h;}
struct P{U x,y,z;};
Q morton(P p){require(p.x<AX&&p.y<AX&&p.z<AX,"coordinate outside domain"); Q a=0;for(U i=0;i<10;++i){a|=Q((p.x>>i)&1)<<(3*i);a|=Q((p.y>>i)&1)<<(3*i+1);a|=Q((p.z>>i)&1)<<(3*i+2);}return a;}
P unmorton(Q a){require(a<(Q(1)<<30),"address outside domain");P p{};for(U i=0;i<10;++i){p.x|=U((a>>(3*i))&1)<<i;p.y|=U((a>>(3*i+1))&1)<<i;p.z|=U((a>>(3*i+2))&1)<<i;}return p;}
P neighbor(P p,int axis,int delta){require(axis>=0&&axis<3&&(delta==1||delta==-1),"invalid neighbor");U* v[]={&p.x,&p.y,&p.z};*v[axis]=(*v[axis]+U(delta))&MASK;return p;}
// One 32-bit word per x-row; tile boundaries reset the predictor to zero.
using Tile=std::array<U,SIDE*SIDE>;
constexpr size_t TILE_BYTES=sizeof(Tile);
static_assert(TILE_BYTES==4096,"packed tile must occupy 4096 bytes");
size_t ix(U y,U z){return z*SIDE+y;}
Tile encode(const Tile& t){Tile q{};for(U z=0;z<SIDE;++z)for(U y=0;y<SIDE;++y){auto i=ix(y,z);U v=t[i];q[i]=v^(v<<1)^(y?t[ix(y-1,z)]:0)^(z?t[ix(y,z-1)]:0);}return q;}
Tile decode(const Tile& q){Tile t{};for(U z=0;z<SIDE;++z)for(U y=0;y<SIDE;++y){auto i=ix(y,z);U v=q[i]^(y?t[ix(y-1,z)]:0)^(z?t[ix(y,z-1)]:0);for(U k=1;k<32;k*=2)v^=v<<k;t[i]=v;}return t;}
struct Record{Tile code{};Q checksum=0;};
Q checksum(Q key,const Tile& t){Q h=hashword(BASIS,key);for(U w:t)for(int j=0;j<4;++j){h=mix(h,B(w));w>>=8;}return h;}
using Archive=std::map<Q,Record>;
struct Volume{
 size_t cap;std::map<Q,Tile> tiles;
 explicit Volume(size_t c):cap(c){}
 static Q key(P p){return morton({p.x/SIDE,p.y/SIDE,p.z/SIDE});}
 static void bounds(P p){require(p.x<AX&&p.y<AX&&p.z<AX,"coordinate outside domain");}
 Tile& tile(P p){bounds(p);Q k=key(p);auto i=tiles.find(k);if(i==tiles.end()){require(tiles.size()<cap,"tile budget exceeded");i=tiles.try_emplace(k,Tile{}).first;}return i->second;}
 const Tile* find(P p)const{bounds(p);auto i=tiles.find(key(p));return i==tiles.end()?nullptr:&i->second;}
 void put(P p,B b){require(b<=1,"not a bit");auto& w=tile(p)[ix(p.y%SIDE,p.z%SIDE)];U mask=U(1)<<(p.x%SIDE);w=(w&~mask)|(b?mask:0);}
 B get(P p)const{auto t=find(p);return t?B(((*t)[ix(p.y%SIDE,p.z%SIDE)]>>(p.x%SIDE))&1):0;}
 // Eight adjacent z planes, all within a single 32-plane tile.
 void byte_put(P p,B b){require(p.z%8==0&&p.z<=AX-8,"unaligned byte plane");auto& t=tile(p);U mask=U(1)<<(p.x%SIDE);for(U k=0;k<8;++k){auto& w=t[ix(p.y%SIDE,p.z%SIDE+k)];w=(w&~mask)|(((b>>k)&1)?mask:0);}}
 B byte_get(P p)const{require(p.z%8==0&&p.z<=AX-8,"unaligned byte plane");auto t=find(p);B b=0;if(t)for(U k=0;k<8;++k)b|=B((((*t)[ix(p.y%SIDE,p.z%SIDE+k)]>>(p.x%SIDE))&1)<<k);return b;}
 Archive pack()const{Archive a;for(auto& [k,t]:tiles){auto q=encode(t);require(decode(q)==t,"codec round trip failed");a.emplace(k,Record{q,checksum(k,t)});}return a;}
 static Volume unpack(const Archive& a,size_t cap){require(a.size()<=cap,"archive exceeds tile budget");Volume v(cap);for(auto& [k,r]:a){P p=unmorton(k);require(p.x<AX/SIDE&&p.y<AX/SIDE&&p.z<AX/SIDE,"bad tile key");auto t=decode(r.code);require(checksum(k,t)==r.checksum,"archive checksum mismatch");v.tiles.emplace(k,std::move(t));}return v;}
};
B light(B d,int c){return B(int(d)*G[c]/256);}
RGB ann(const RGB& r,const RGB& d,bool signed_mode){RGB o{};for(int c=0;c<3;++c){int e=int(r[c])-light(d[c],c);int h=std::max(0,e);if(signed_mode)h-=std::max(0,-e);o[c]=B(std::clamp(int(d[c])+h,0,255));}return o;}
struct Metrics{Q sum=0,sse=0;};
Metrics measure(const Frame& r,const Frame& d){require(r.size()==d.size(),"frame size mismatch");Metrics m;for(size_t i=0;i<r.size();++i)for(int c=0;c<3;++c){m.sum+=d[i][c];int e=int(r[i][c])-light(d[i][c],c);m.sse+=Q(e*e);}return m;}
bool valid(Metrics m,Q cap,Metrics base){return m.sum<=cap&&m.sse<=base.sse;}
Frame target(U w,U h,Q f){Frame r(size_t(w)*h);for(U y=0;y<h;++y)for(U x=0;x<w;++x)r[size_t(y)*w+x]={B(30+(3*x+y+f)%100),B(30+(x+2*y+2*f)%100),B(30+(2*x+3*y+3*f)%100)};return r;}
// z=0..23 target, 24..47 drive, 48..71 emitted light; independent immutable target.
Volume state(const Frame& r,const Frame& d,U w,U h,size_t cap){Volume v(cap);for(U y=0;y<h;++y)for(U x=0;x<w;++x){auto i=size_t(y)*w+x;for(U c=0;c<3;++c){v.byte_put({x,y,8*c},r[i][c]);v.byte_put({x,y,24+8*c},d[i][c]);v.byte_put({x,y,48+8*c},light(d[i][c],c));}}return v;}
Frame readplane(const Volume& v,U w,U h,U z){Frame f(size_t(w)*h);for(U y=0;y<h;++y)for(U x=0;x<w;++x)for(U c=0;c<3;++c)f[size_t(y)*w+x][c]=v.byte_get({x,y,z+8*c});return f;}
void verify_state(const Volume& v,const Frame& r,const Frame& d,U w,U h){require(readplane(v,w,h,0)==r,"target mutated");require(readplane(v,w,h,24)==d,"drive mutated");auto y=readplane(v,w,h,48);for(size_t i=0;i<d.size();++i)for(int c=0;c<3;++c)require(y[i][c]==light(d[i][c],c),"optical model plane mismatch");}
void ppm(const std::string& path,const Frame& f,U w,U h){std::ofstream o(path,std::ios::binary);require(bool(o),"cannot open PPM");o<<"P6\n"<<w<<' '<<h<<"\n255\n";for(auto p:f)o.write(reinterpret_cast<const char*>(p.data()),3);require(bool(o),"PPM write failed");}
struct Opt{U w=64,h=36,frames=1000,steps=4;size_t tiles=32768;int fault=16,bitfault=32;bool warm=true,selftest=false;std::string trace="trace.csv",out="oled_output.ppm";};
Q num(const std::string& s){require(!s.empty()&&s.find_first_not_of("0123456789")==std::string::npos,"expected unsigned integer");size_t n=0;auto x=std::stoull(s,&n);require(n==s.size(),"bad integer");return x;}
Opt parse(int ac,char** av){Opt o;for(int i=1;i<ac;++i){std::string a=av[i];auto arg=[&](){require(i+1<ac,"missing argument");return std::string(av[++i]);};auto bounded=[&](Q max){Q n=num(arg());require(n<=max,"argument too large");return U(n);};if(a=="--width")o.w=bounded(AX);else if(a=="--height")o.h=bounded(AX);else if(a=="--frames")o.frames=bounded(1000000);else if(a=="--steps")o.steps=bounded(64);else if(a=="--max-tiles")o.tiles=bounded(32768);else if(a=="--fault"){auto s=arg();if(s=="none")o.fault=-1;else{Q n=num(s);require(n<=1000000,"fault index too large");o.fault=int(n);}}else if(a=="--bitfault"){auto s=arg();if(s=="none")o.bitfault=-1;else {Q n=num(s);require(n<=1000000,"bitfault index too large");o.bitfault=int(n);}}else if(a=="--warm")o.warm=true;else if(a=="--cold")o.warm=false;else if(a=="--selftest")o.selftest=true;else if(a=="--trace")o.trace=arg();else if(a=="--out")o.out=arg();else throw std::runtime_error("unknown option: "+a);}require(o.w&&o.h&&o.frames&&o.steps&&o.tiles,"zero size/budget");require(Q((o.w+31)/32)*((o.h+31)/32)*3<=o.tiles,"raster exceeds sparse tile budget");require(Q(o.w)*o.h<=4194304,"raster exceeds demo pixel cap");return o;}
void selftest(){Q s=0x123456789abcdef0ull;auto rng=[&](){s^=s<<13;s^=s>>7;s^=s<<17;return s;};for(int i=0;i<1000000;++i){P p{U(rng())&MASK,U(rng())&MASK,U(rng())&MASK};auto q=unmorton(morton(p));require(p.x==q.x&&p.y==q.y&&p.z==q.z,"Morton roundtrip");}require(morton({MASK,MASK,MASK})==(Q(1)<<30)-1,"Morton maximum");require(neighbor({0,0,0},0,-1).x==MASK&&neighbor({0,MASK,0},1,1).y==0,"torus wrap");Tile t{};for(auto& b:t)b=U(rng());require(decode(encode(t))==t,"random codec");for(int j=0;j<64;++j){for(auto& w:t)w=U(rng());require(decode(encode(t))==t,"random tile codec");}for(U x=0;x<32;++x){Tile u{};u[ix(31,31)]=U(1)<<x;require(decode(encode(u))==u,"bit basis codec");}Volume v(2);v.put({0,0,0},1);v.put({MASK,MASK,MASK},1);v.byte_put({1,1,0},173);auto a=v.pack();auto d=Volume::unpack(a,2);require(d.get({0,0,0})==1&&d.get({MASK,MASK,MASK})==1&&d.byte_get({1,1,0})==173&&d.get({2,2,2})==0,"sparse data");bool caught=false;try{v.put({64,0,0},1);}catch(const std::runtime_error&){caught=true;}require(caught,"budget not enforced");a.begin()->second.code[0]^=1;caught=false;try{(void)Volume::unpack(a,2);}catch(const std::runtime_error&){caught=true;}require(caught,"corruption not rejected");for(int c=0;c<3;++c)for(int r=0;r<256;++r)for(int d0=0;d0<256;++d0){RGB rr{},dd{};rr[c]=B(r);dd[c]=B(d0);auto z=ann(rr,dd,true);int e=r-light(B(d0),c),e2=r-light(z[c],c);require(e2*e2<=e*e,"signed ANN increased error");}std::cout<<"SELFTEST PASS: 1000000 Morton, torus, sparse budget, XOR roundtrip, corruption rejection, 196608 scalar ANN cases\n";}
int run(const Opt& o){auto t0=std::chrono::steady_clock::now();std::ofstream csv(o.trace);require(bool(csv),"cannot open trace");csv<<"frame,accepted,baseline_sse,candidate_sse,committed_sse,committed_code_sum,tiles,encoded_bytes,chain_fnv64,reason\n";Q cap=Q(o.w)*o.h*3*153,base_total=0,actual=0,peak=0,chain=BASIS,drivehash=BASIS;U accepted=0,rejected=0;Archive memory;Frame last;
 for(U f=0;f<o.frames;++f){Frame r=target(o.w,o.h,f),base=r,prev;
  if(!memory.empty()){auto old=Volume::unpack(memory,o.tiles);if(o.warm)prev=readplane(old,o.w,o.h,24);}
  auto bm=measure(r,base);require(bm.sum<=cap,"baseline infeasible: no scanout");Frame cand=base;
  if(o.warm&&!prev.empty()&&valid(measure(r,prev),cap,bm))cand=std::move(prev);
  for(U k=0;k<o.steps;++k)for(size_t i=0;i<cand.size();++i)cand[i]=ann(r[i],cand[i],o.warm);
  if(int(f)==o.fault)std::fill(cand.begin(),cand.end(),RGB{255,255,255});
  auto cm=measure(r,cand);bool ok=valid(cm,cap,bm);std::string reason=ok?"accepted":"constraint";
  // Stage and validate encoded candidate; reject a deliberately corrupted bit.
  Archive staged; if(ok){staged=state(r,cand,o.w,o.h,o.tiles).pack();if(int(f)==o.bitfault)staged.begin()->second.code[0]^=1u;try{auto restored=Volume::unpack(staged,o.tiles);verify_state(restored,r,cand,o.w,o.h);}catch(const std::runtime_error&){ok=false;reason="integrity";}}
  const Frame& chosen=ok?cand:base;auto m=measure(r,chosen);require(valid(m,cap,bm),"commit invariant failed");
  if(!ok){staged=state(r,base,o.w,o.h,o.tiles).pack();}auto restored=Volume::unpack(staged,o.tiles);verify_state(restored,r,chosen,o.w,o.h);memory.swap(staged);last=readplane(restored,o.w,o.h,48);
  accepted+=ok;rejected+=!ok;base_total+=bm.sse;actual+=m.sse;peak=std::max(peak,m.sum);chain=hashword(chain,f);chain=hashword(chain,ok);chain=hashword(chain,m.sse);for(auto& [k,rec]:memory){chain=hashword(chain,k);chain=hashword(chain,rec.checksum);}for(auto p:chosen)for(B b:p)drivehash=mix(drivehash,b);
  csv<<f<<','<<ok<<','<<bm.sse<<','<<cm.sse<<','<<m.sse<<','<<m.sum<<','<<memory.size()<<','<<memory.size()*TILE_BYTES<<','<<std::hex<<chain<<std::dec<<','<<reason<<'\n';
 }
 require(bool(csv),"trace write failed");ppm(o.out,last,o.w,o.h);auto sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();std::cout<<"frames="<<o.frames<<" pixels="<<Q(o.w)*o.h*o.frames<<" accepted="<<accepted<<" rejected="<<rejected<<" violations=0\n"<<"baseline_sse="<<base_total<<" committed_sse="<<actual<<" peak_code_sum="<<peak<<" limit="<<cap<<"\n"<<"active_tiles="<<memory.size()<<" encoded_payload_bytes="<<memory.size()*TILE_BYTES<<" drive_fnv64="<<std::hex<<drivehash<<" chain_fnv64="<<chain<<std::dec<<"\n"<<"seconds="<<sec<<" frames_per_second="<<o.frames/sec<<"\n";return 0;}
int legacy_main(int ac,char** av){try{auto o=parse(ac,av);if(o.selftest){selftest();return 0;}return run(o);}catch(const std::exception& e){std::cerr<<"FAIL CLOSED: "<<e.what()<<'\n';return 1;}}

// Hypergeometry extension: radix 10^12 digits; level j = outer*T+inner.
#include <set>
#include <tuple>
#include <sstream>
constexpr Q T=1000000000000ull;
struct Digit { Q outer,inner,q; };
using Path=std::vector<Digit>;
std::string key(const Path& p){
 require(p.size()<=64,"symbolic path budget"); std::ostringstream s;
 Q a=0,b=0;
 for(auto d:p){require(d.outer<T&&d.inner<T&&d.q>0&&d.q<T,"digit bounds");
 require(std::tie(a,b)<std::tie(d.outer,d.inner),"levels must be strictly increasing and nonzero");
 s<<d.outer<<':'<<d.inner<<':'<<d.q<<';';a=d.outer;b=d.inner;}
 return s.str();
}
Path parsepath(const std::string& s){Path p;size_t i=0;while(i<s.size()){
 size_t a=s.find(':',i),b=a==std::string::npos?a:s.find(':',a+1),c=b==std::string::npos?b:s.find(';',b+1);
 require(c!=std::string::npos,"invalid path syntax");p.push_back({num(s.substr(i,a-i)),num(s.substr(a+1,b-a-1)),num(s.substr(b+1,c-b-1))});i=c+1;}
 require(key(p)==s,"noncanonical path");return p;
}
Q digit(U x,U y,U z){require(x<10000&&y<10000&&z<10000,"radix coordinate");return x+10000ull*y+100000000ull*z;}
P undigit(Q q){require(q<T,"radix digit");return {U(q%10000),U(q/10000%10000),U(q/100000000)};}
using Banks=std::map<std::string,Archive>;
// Deterministic little-endian archive format with bounded lengths.
void putq(std::ostream& s,Q q){for(int i=0;i<8;++i){s.put(char(q&255));q>>=8;}}
Q getq(std::istream& s){Q q=0;for(int i=0;i<8;++i){int c=s.get();require(c!=EOF,"truncated checkpoint");q|=Q(c)<<(8*i);}return q;}
std::string serialize(const Banks& b){std::ostringstream s(std::ios::binary);s.write("JXHP1",5);putq(s,b.size());for(auto& [k,a]:b){putq(s,k.size());s.write(k.data(),k.size());putq(s,a.size());for(auto& [id,r]:a){putq(s,id);putq(s,r.checksum);for(U w:r.code)for(int j=0;j<4;++j){s.put(char(w&255));w>>=8;}}}return s.str();}
Banks deserialize(const std::string& data){std::istringstream s(data,std::ios::binary);char m[5];s.read(m,5);require(s.gcount()==5&&std::string(m,5)=="JXHP1","bad magic");Banks b;Q n=getq(s);require(n<=8,"bank budget");for(Q i=0;i<n;++i){Q len=getq(s);require(len<=3000,"path length");std::string k(len,'\0');s.read(k.data(),len);require(Q(s.gcount())==len,"short path");parsepath(k);Q count=getq(s);require(count<=12,"tile budget");Archive a;for(Q j=0;j<count;++j){Q id=getq(s);Record r;r.checksum=getq(s);for(auto& w:r.code){w=0;for(int h=0;h<4;++h){int c=s.get();require(c!=EOF,"truncated tile");w|=U(c)<<(8*h);}}require(a.emplace(id,r).second,"duplicate tile");}Volume::unpack(a,12);require(b.emplace(k,std::move(a)).second,"duplicate bank");}require(s.peek()==EOF,"trailing checkpoint bytes");return b;}
void writebin(const std::string& p,const std::string& v){std::ofstream f(p,std::ios::binary);f.write(v.data(),v.size());require(bool(f),"checkpoint write");}
void hypertest(){selftest();Q rng=42;auto rand=[&](){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return rng;};for(int i=0;i<100000;++i){P p{U(rand()%10000),U(rand()%10000),U(rand()%10000)};auto q=undigit(digit(p.x,p.y,p.z));require(p.x==q.x&&p.y==q.y&&p.z==q.z,"radix roundtrip");Path a{{0,1,1},{T-1,T-1,1+rand()%(T-1)}};require(key(parsepath(key(a)))==key(a),"path roundtrip");}bool rejected=false;try{key({{0,1,1},{0,1,2}});}catch(...){rejected=true;}require(rejected,"duplicate level accepted");require(key({{0,1,1}})!=key({{T-1,T-1,1}}),"bank alias");std::cout<<"HYPERTEST PASS: 100000 radix and path roundtrips; level bounds; canonical keys\n";}
int hyperrun(){constexpr U w=64,h=36;constexpr Q cap=Q(w)*h*3*153;Banks banks;std::ofstream csv("hyper_trace.csv");csv<<"frame,bank,steps,accepted,baseline_sse,committed_sse,tiles,reason\n";Q baseline=0,actual=0;U accept=0,reject=0;std::array<U,5> hist{};Frame last;
 for(U f=0;f<1000;++f){std::string k=key({{0,1,1+f%4},{T-1,T-1,1+f%4}});Frame r=target(w,h,f),base=r,seed=r;auto bm=measure(r,base);auto it=banks.find(k);if(it!=banks.end()){auto old=Volume::unpack(it->second,12);auto prev=readplane(old,w,h,24);if(valid(measure(r,prev),cap,bm))seed=std::move(prev);}Frame trial=seed,best=base;Q objective=bm.sse;U chosen=0;
 // Online bounded architecture search: select depth by error + cost proxy.
 for(U step=1;step<=4;++step){for(size_t j=0;j<trial.size();++j)trial[j]=ann(r[j],trial[j],true);if(step==3)continue;auto m=measure(r,trial);Q score=m.sse+Q(step)*128;if(valid(m,cap,bm)&&score<objective){objective=score;best=trial;chosen=step;}}
 if(f==16){std::fill(best.begin(),best.end(),RGB{255,255,255});}bool ok=valid(measure(r,best),cap,bm);std::string reason=ok?"accepted":"constraint";Archive staged;
 if(ok){staged=state(r,best,w,h,12).pack();if(f==32)staged.begin()->second.code[0]^=1;try{verify_state(Volume::unpack(staged,12),r,best,w,h);}catch(...){ok=false;reason="integrity";}}
 if(!ok){best=base;chosen=0;staged=state(r,base,w,h,12).pack();}auto m=measure(r,best);require(valid(m,cap,bm),"commit constraint");auto v=Volume::unpack(staged,12);verify_state(v,r,best,w,h);banks[k]=std::move(staged);last=readplane(v,w,h,48);baseline+=bm.sse;actual+=m.sse;accept+=ok;reject+=!ok;hist[chosen]++;csv<<f<<','<<f%4<<','<<chosen<<','<<ok<<','<<bm.sse<<','<<m.sse<<','<<banks[k].size()<<','<<reason<<'\n';}
 require(bool(csv),"trace write");auto cp=serialize(banks);require(serialize(deserialize(cp))==cp,"checkpoint roundtrip");writebin("hyper_checkpoint.bin",cp);ppm("hyper_output.ppm",last,w,h);std::cout<<"frames=1000 accepted="<<accept<<" rejected="<<reject<<" committed_violations=0 banks="<<banks.size()<<"\nbaseline_sse="<<baseline<<" committed_sse="<<actual<<" checkpoint_bytes="<<cp.size()<<"\nsteps_0="<<hist[0]<<" steps_1="<<hist[1]<<" steps_2="<<hist[2]<<" steps_4="<<hist[4]<<"\n";return 0;}
int main(int argc,char** argv){try{if(argc==2&&std::string(argv[1])=="--selftest"){hypertest();return 0;}if(argc==3&&std::string(argv[1])=="--check"){std::ifstream f(argv[2],std::ios::binary);require(bool(f),"checkpoint missing");f.seekg(0,std::ios::end);require(f.tellg()>=0&&f.tellg()<=250000,"checkpoint size");f.seekg(0);std::string s((std::istreambuf_iterator<char>(f)),{});require(serialize(deserialize(s))==s,"checkpoint noncanonical");std::cout<<"CHECKPOINT PASS\n";return 0;}require(argc==1,"usage: hyper [--selftest | --check file]");return hyperrun();}catch(const std::exception& e){std::cerr<<"FAIL CLOSED: "<<e.what()<<'\n';return 1;}}
