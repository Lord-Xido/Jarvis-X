// JARVIS-X Omega-3 procedural 8K cartridge. C++17.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <tuple>
#include <cstring>
using U=uint8_t; using RGB=std::array<U,3>; using Bytes=std::vector<U>;
constexpr int W=7680,H=4320,T=36000,S=64,NX=120,NY=68;
using Clock=std::chrono::steady_clock;
void check(bool x,const char* m){if(!x)throw std::runtime_error(m);}
struct Pt{int x,y;}; struct Rect{int x,y,w,h;};
struct Prim{Pt a,b; RGB c; bool disc; int r; int x0,y0,x1,y1;};
using Wide=unsigned __int128;
constexpr uint64_t PAGES=1000, SMALL=36000, LARGE=1000000000;
struct Coord{uint64_t p,t;int x,y;};
Wide addr(Coord v,uint64_t n){check(v.p<PAGES&&v.t<n&&v.x>=0&&v.x<W&&v.y>=0&&v.y<H,"bounds");return (Wide(v.p)*n+v.t)*W*H+uint64_t(v.y)*W+v.x;}
Coord inv(Wide a,uint64_t n){check(a<Wide(PAGES)*n*W*H,"address");uint64_t z=a/(uint64_t(W)*H);return {z/n,z%n,int(a%W),int(a/W%H)};}
bool eq(Coord a,Coord b){return a.p==b.p&&a.t==b.t&&a.x==b.x&&a.y==b.y;}
Wide pack(Coord v,uint64_t n){addr(v,n);return (Wide(v.p)<<56)|(Wide(v.t)<<26)|(Wide(v.y)<<13)|v.x;}
Coord unpack(Wide a,uint64_t n){check(a>>66==0,"packed width");Coord v{uint64_t(a>>56),uint64_t((a>>26)&((Wide(1)<<30)-1)),int(a&8191),int((a>>13)&8191)};addr(v,n);return v;}
std::string dec(Wide x){std::string s;do{s+=char('0'+x%10);x/=10;}while(x);std::reverse(s.begin(),s.end());return s;}
// Rational quarter-circle rotation, quantised Q16.16; no floating point.
std::pair<int64_t,int64_t> phase(int t){int p=(t*4)%T,q=p/9000;int64_t k=p%9000,d=9000,den=d*d+k*k;int64_t c=65536*(d*d-k*k)/den,s=65536*2*d*k/den;switch(q){case 0:return {c,s};case 1:return {-s,c};case 2:return {-c,-s};default:return {s,-c};}}
Pt project(int x,int y,int z,int64_t c,int64_t s){int64_t a=2*x-3,b=2*y-3,e=2*z-3;return {W/2+int(430*(a*c-b*s)/65536),H/2+int(200*(a*s+b*c)/65536)-390*int(e)};}
struct Scene{uint64_t global,n;int t;std::vector<Prim> p;std::vector<std::vector<int>> bins;};
void add(Scene& f,Pt a,Pt b,RGB c,bool disc=false,int r=0){f.p.push_back({a,b,c,disc,r,std::min(a.x,b.x)-r,std::min(a.y,b.y)-r,std::max(a.x,b.x)+r,std::max(a.y,b.y)+r});}
Scene scene(uint64_t p,uint64_t t,uint64_t n){addr({p,t,0,0},n);int local=int(t%T);Scene f{p*n+t,n,local,{}, {}};auto [c,s]=phase(int((local+37*p)%T));Pt pts[4][4][4];for(int z=0;z<4;z++)for(int y=0;y<4;y++)for(int x=0;x<4;x++)pts[z][y][x]=project(x,y,z,c,s);for(int z=0;z<4;z++)for(int y=0;y<4;y++)for(int x=0;x<4;x++){auto a=pts[z][y][x];RGB col{30,104,137};if(x<3)add(f,a,pts[z][y][x+1],col);if(y<3)add(f,a,pts[z][y+1][x],col);if(z<3)add(f,a,pts[z+1][y][x],col);}for(int z=0;z<4;z++)for(int y=0;y<4;y++)for(int x=0;x<4;x++){int v=(x+2*y+4*z+local/75+p)%22;RGB col=v<7?RGB{244,178,64}:RGB{54,192,214};add(f,pts[z][y][x],pts[z][y][x],col,true,11+v);}return f;}
void index(Scene& f){f.bins.resize(NX*NY);for(int i=0;i<int(f.p.size());i++){auto &p=f.p[i];if(p.x1<0||p.y1<0||p.x0>=W||p.y0>=H)continue;for(int y=std::max(0,p.y0)/S;y<=std::min(H-1,p.y1)/S;y++)for(int x=std::max(0,p.x0)/S;x<=std::min(W-1,p.x1)/S;x++)f.bins[y*NX+x].push_back(i);}}
RGB base_pixel(int X,int Y){if(X%480==0||Y%480==0)return {17,38,53};return {U(7+Y/540),U(18+Y/360),U(30+X/480)};}
RGB overlay(int X,int Y,const Scene& f,RGB c){if(Y>=H-48&&Y<H-24&&X>=240&&X<240+uint64_t(W-480)*(f.global+1)/(PAGES*f.n))c={54,192,214};if(Y>=64&&Y<96&&X>=64&&X<64+40*32)c=((f.global>>((X-64)/32))&1)?RGB{244,178,64}:RGB{30,65,83};return c;}
struct RowCache{std::vector<Bytes> rows;std::array<int,H> map{};RowCache(){std::map<std::tuple<int,int,bool>,int> m;for(int y=0;y<H;y++){auto key=std::make_tuple(y/540,y/360,y%480==0);auto it=m.find(key);if(it==m.end()){int id=rows.size();Bytes b(W*3);for(int x=0;x<W;x++){auto c=base_pixel(x,y);std::copy(c.begin(),c.end(),b.begin()+x*3);}rows.push_back(std::move(b));it=m.emplace(key,id).first;}map[y]=it->second;}}};
const RowCache& cache(){static const RowCache c;return c;}
Bytes bg(Rect r,const Scene& f,bool fast){Bytes b(size_t(r.w)*r.h*3);for(int y=0;y<r.h;y++){int Y=r.y+y;auto* dst=b.data()+size_t(y)*r.w*3;if(fast){auto& c=cache();std::memcpy(dst,c.rows[c.map[Y]].data()+r.x*3,size_t(r.w)*3);if(!(Y>=64&&Y<96)&&!(Y>=H-48&&Y<H-24))continue;}for(int x=0;x<r.w;x++){int X=r.x+x;auto c=overlay(X,Y,f,base_pixel(X,Y));std::copy(c.begin(),c.end(),dst+x*3);}}return b;}
void put(Bytes& b,Rect r,int x,int y,RGB c){if(x<r.x||y<r.y||x>=r.x+r.w||y>=r.y+r.h)return;size_t i=(size_t(y-r.y)*r.w+x-r.x)*3;std::copy(c.begin(),c.end(),b.begin()+i);}
bool overlaps(const Prim& p,Rect r){return p.x1>=r.x&&p.y1>=r.y&&p.x0<r.x+r.w&&p.y0<r.y+r.h;}
void draw(Bytes& b,Rect r,const Prim& p){if(p.disc){for(int y=-p.r;y<=p.r;y++)for(int x=-p.r;x<=p.r;x++)if(x*x+y*y<=p.r*p.r)put(b,r,p.a.x+x,p.a.y+y,p.c);return;}int x=p.a.x,y=p.a.y,dx=std::abs(p.b.x-x),dy=-std::abs(p.b.y-y),sx=x<p.b.x?1:-1,sy=y<p.b.y?1:-1,err=dx+dy;for(;;){put(b,r,x,y,p.c);if(x==p.b.x&&y==p.b.y)break;int e=2*err;if(e>=dy){err+=dy;x+=sx;}if(e<=dx){err+=dx;y+=sy;}}}
Rect tile(int bx,int by){return {bx*S,by*S,S,std::min(S,H-by*S)};}
Bytes render(const Scene& f,Rect r,int mode){auto b=bg(r,f,mode>=3);if(mode==2||mode==4){check(r.x%S==0&&r.y%S==0&&r.w<=S&&r.h<=S&&!f.bins.empty(),"index");for(int i:f.bins[r.y/S*NX+r.x/S])draw(b,r,f.p[i]);}else for(auto &p:f.p)if(mode==0||overlaps(p,r))draw(b,r,p);return b;}
void save(const std::string& name,Rect r,const Bytes& b){std::ofstream o(name,std::ios::binary);o<<"P6\n"<<r.w<<' '<<r.h<<"\n255\n";o.write(reinterpret_cast<const char*>(b.data()),b.size());check(bool(o),"write");}
double us(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();}
uint64_t hash(const Bytes& b){uint64_t h=14695981039346656037ull;for(U x:b){h^=x;h*=1099511628211ull;}return h;}
uint64_t num(const char* s){check(*s&&*s!='-',"nonnegative integer");size_t q;auto n=std::stoull(s,&q);check(q==std::string(s).size(),"integer");return n;}
uint64_t profile(const char* s){auto n=num(s);check(n==SMALL||n==LARGE,"profile must be 36000 or 1000000000");return n;}
using Residual=std::vector<std::pair<size_t,U>>;
Residual encode(const Bytes& target,const Bytes& pred){check(target.size()==pred.size(),"length");Residual r;for(size_t i=0;i<target.size();i++)if(target[i]!=pred[i])r.emplace_back(i,target[i]^pred[i]);return r;}
Bytes decode(Bytes p,const Residual& r){size_t prev=0;bool first=true;for(auto [i,v]:r){check(i<p.size()&&v&&(first||i>prev),"residual bounds/order");p[i]^=v;prev=i;first=false;}return p;}
int main(int argc,char**argv){try{
if(argc==7&&std::string(argv[1])=="frame"){auto n=profile(argv[2]),p=num(argv[3]),t=num(argv[4]);auto m=num(argv[5]);check(m==0||m==1||m==3,"full frame kernel 0,1,3");auto f=scene(p,t,n);Rect r{0,0,W,H};save(argv[6],r,render(f,r,m));return 0;}
check(argc==3&&std::string(argv[1])=="test","usage: test DIR | frame FRAMES_PER_PAGE PAGE LOCAL_FRAME MODE OUT.ppm");std::string d=argv[2];std::mt19937_64 rng(42);
for(auto n:{SMALL,LARGE}){for(int i=0;i<500000;i++){Coord c{rng()%PAGES,rng()%n,int(rng()%W),int(rng()%H)};check(eq(inv(addr(c,n),n),c)&&eq(unpack(pack(c,n),n),c),"address");}for(uint64_t p=0;p<PAGES;p++)for(auto t:{uint64_t(0),n-1}){Coord c{p,t,W-1,H-1};check(eq(inv(addr(c,n),n),c),"page boundary");check(scene(p,t,n).p.size()==208,"topology");}std::cout<<"profile="<<n<<" max_pixel_address="<<dec(Wide(PAGES)*n*W*H-1)<<" PASS\n";}
auto ca=Clock::now();auto& c=cache();std::cout<<"row_cache_bytes="<<c.rows.size()*W*3+sizeof(c.map)<<" init_us="<<us(ca,Clock::now())<<"\n";
std::ofstream csv(d+"/trace.csv");check(bool(csv),"trace");csv<<"iteration,frames_per_page,page,local_frame,base_us,bbox_us,index_us,cached_bbox_us,cached_index_us,match,phase,winner,residual_entries\n";
double train[5]{},hold[5]{};int winner=0;
for(int k=0;k<1000;k++){uint64_t n=k%2?LARGE:SMALL,p=rng()%PAGES,t=rng()%n;t=t/16*16;uint64_t t2=std::min(t+15,n-1);auto f=scene(p,t,n),g=scene(p,t2,n);std::array<Rect,4> rr{tile(rng()%NX,rng()%NY),tile(35+rng()%50,15+rng()%38),tile(rng()%NX,rng()%NY),tile(35+rng()%50,15+rng()%38)};auto a=Clock::now();index(f);index(g);double ix=us(a,Clock::now());std::array<std::array<Bytes,4>,5> b;double tm[5]{};
for(int j=0;j<5;j++){int m=(k+j)%5;a=Clock::now();for(int i=0;i<4;i++)b[m][i]=render(i<2?f:g,rr[i],m);tm[m]=us(a,Clock::now())+((m==2||m==4)?ix:0);}for(int m=1;m<5;m++)check(b[0]==b[m],"pixel mismatch");
Bytes target=b[0][0];for(int j=0;j<16;j++)target[rng()%target.size()]^=1+int(rng()%255);auto residual=encode(target,b[0][0]);check(decode(b[3][0],residual)==target,"XOR mismatch");auto bad=residual;bad.emplace_back(target.size(),1);bool reject=false;try{decode(b[3][0],bad);}catch(const std::runtime_error&){reject=true;}check(reject,"bad residual accepted");
for(int m=0;m<5;m++)(k<800?train:hold)[m]+=tm[m];if(k<800)winner=int(std::min_element(train,train+5)-train);csv<<k+1<<','<<n<<','<<p<<','<<t;for(double v:tm)csv<<','<<v;csv<<",1,"<<(k<800?"tune":"holdout")<<','<<winner<<','<<residual.size()<<'\n';}
std::cout<<"address_tests=1000000 packed_tests=1000000 boundary_scene_tests=4000 iterations=1000 tile_comparisons=16000 residual_roundtrips=1000 malformed_residual_rejections=1000 mismatches=0\n";for(int m=0;m<5;m++)std::cout<<"mode="<<m<<" tune_us="<<train[m]<<" holdout_us="<<hold[m]<<'\n';std::cout<<"winner="<<winner<<" holdout_speedup="<<hold[0]/hold[winner]<<'\n';
for(auto spec:std::array<std::array<uint64_t,3>,4>{{{SMALL,0,0},{SMALL,999,35999},{LARGE,500,123456789},{LARGE,999,LARGE-1}}}){auto n=spec[0],p=spec[1],t=spec[2];auto f=scene(p,t,n);auto full=render(f,{0,0,W,H},0);index(f);for(int y=0;y<NY;y++)for(int x=0;x<NX;x++){auto r=tile(x,y);auto b=render(f,r,winner);for(int j=0;j<r.h;j++){auto off=(size_t(r.y+j)*W+r.x)*3;check(std::equal(b.begin()+size_t(j)*r.w*3,b.begin()+size_t(j+1)*r.w*3,full.begin()+off),"full mismatch");}}uint64_t id=0;for(int bit=0;bit<40;bit++){auto i=(size_t(80)*W+64+32*bit+16)*3;if(full[i]==244)id|=uint64_t(1)<<bit;else check(full[i]==30,"marker");}check(id==p*n+t,"frame ID");std::cout<<"frame="<<p<<':'<<t<<" profile="<<n<<" rgb_bytes="<<full.size()<<" fnv64="<<std::hex<<hash(full)<<std::dec<<" PASS\n";if(n==LARGE&&p==500)save(d+"/sample.ppm",{0,0,W,H},full);}
std::cout<<"PASS\n";}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
