#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace jx {
constexpr int N=1000000,S=64,L=31,V=S*S*S,T=22,W=512;
using P=std::array<int,3>;
using U=std::uint64_t;
constexpr std::array<int,6> off{4096,-4096,64,-64,1,-1};
struct Cell { std::uint8_t a=0,b=0; bool live() const {return a||b;} };
struct RGB { std::uint8_t r,g,b; };
using Grid=std::array<Cell,V>;
using Atlas=std::array<RGB,V>;
void check(bool b,const char* why){if(!b)throw std::runtime_error(why);}
constexpr int mod(int x){return (x%N+N)%N;}
constexpr P global(P q){return {mod(q[0]),mod(500000+q[1]),mod(500000+q[2])};}
U pack(P p){for(int x:p)check(x>=0&&x<N,"global coordinate");return (U(p[0])<<40)|(U(p[1])<<20)|U(p[2]);}
P unpack(U k){check(k<(U(1)<<60),"key range");constexpr U m=(U(1)<<20)-1;P p{int(k>>40),int((k>>20)&m),int(k&m)};for(int x:p)check(x<N,"coordinate padding");return p;}
constexpr int index(int x,int y,int z){return (x*S+y)*S+z;}
constexpr int local_index(P p){return index(p[0]+L,p[1]+L,p[2]+L);}
constexpr P xyz(int i){return {i/(S*S),i/S%S,i%S};}
constexpr int pixel(int x,int y,int z){return (64*(z/8)+y)*W+64*(z%8)+x;}
constexpr P unpixel(int j){int u=j%W,v=j/W;return {u%64,v%64,8*(v/64)+u/64};}
constexpr int d10(int x){return (x*52429)>>19;}
constexpr int d6(int x){return (x*43691)>>18;}
Cell ann(Cell c,int peak,int avg,int u){
 int h0=d10(9*c.a+5*u),h1=std::max(0,d10(5*peak+2*avg)-5),h2=std::max(0,d10(3*u+2*c.a+c.b)-9);
 int a=std::min(255,d10(8*h0+9*h1+4*h2)),b=std::min(255,d10(6*c.b+2*h1+h2));
 int keep=-int((a>=4)|(b>=4));return {std::uint8_t(a&keep),std::uint8_t(b&keep)};
}
RGB encode(Cell c){return {c.a,c.b,std::uint8_t(c.live()?255:0)};}
Cell decode(RGB p){check(p.b==((p.r||p.g)?255:0),"invalid occupancy channel");return {p.r,p.g};}
void encode3D(const Grid& g,Atlas& a){for(int i=0;i<V;++i){auto q=xyz(i);a[pixel(q[0],q[1],q[2])]=encode(g[i]);}}
void decode3D(const Atlas& a,Grid& g){for(int j=0;j<V;++j){auto q=unpixel(j);g[index(q[0],q[1],q[2])]=decode(a[j]);}}
void write_atlas(const std::string& path,const Atlas& a){std::ofstream f(path,std::ios::binary);f<<"P6\n512 512\n255\n";for(auto p:a){const char bytes[3]={char(p.r),char(p.g),char(p.b)};f.write(bytes,3);}check(bool(f),"write failed");}
void read_atlas(const std::string& path,Atlas& a){std::ifstream f(path,std::ios::binary);std::string h;int w=0,y=0,m=0;f>>h>>w>>y>>m;check(h=="P6"&&w==W&&y==W&&m==255&&f.get()=='\n',"unsupported PPM header");for(auto& p:a){char b[3];check(bool(f.read(b,3)),"truncated atlas");p={std::uint8_t(b[0]),std::uint8_t(b[1]),std::uint8_t(b[2])};}check(f.peek()==EOF,"trailing atlas bytes");}
struct Workspace{Grid a{},b{},restored{};Atlas atlas{};std::array<U,V/64> visited{};std::array<int,V> active{},next{},cands{};};
void verify(const Grid& a,const Grid& b){for(int i=0;i<V;++i)check(a[i].a==b[i].a&&a[i].b==b[i].b,"state mismatch");}
void dump(const Grid& g){for(int i=0;i<V;++i)if(g[i].live()){auto p=xyz(i);for(auto& x:p)x-=L;auto k=pack(global(p));check(unpack(k)==global(p),"key roundtrip");std::cout<<p[0]<<','<<p[1]<<','<<p[2]<<','<<int(g[i].a)<<','<<int(g[i].b)<<','<<k<<'\n';}}
void selftest(){for(int i=0;i<=4989;++i)check(d10(i)==i/10,"div10");for(int i=0;i<=1530;++i)check(d6(i)==i/6,"div6");for(int a=0;a<256;++a)for(int b=0;b<256;++b){Cell c{std::uint8_t(a),std::uint8_t(b)};auto r=decode(encode(c));check(r.a==a&&r.b==b,"RGB roundtrip");}for(int i=0;i<V;++i){auto q=xyz(i);check(unpixel(pixel(q[0],q[1],q[2]))==q,"atlas mapping");}}
void run(const std::string& prefix){static Workspace ws;auto* old=&ws.a;auto* next=&ws.b;auto* active=&ws.active;auto* na=&ws.next;int n=0,total=0;constexpr int l=local_index({-1,0,0}),s=local_index({2,3,-1});static_assert(T+3<L-1,"causal bound");
 for(int t=0;t<=T;++t){
  encode3D(*old,ws.atlas);std::string path=prefix+ (t<10?"0":"")+std::to_string(t)+".ppm";write_atlas(path,ws.atlas);read_atlas(path,ws.atlas);decode3D(ws.atlas,ws.restored);verify(*old,ws.restored);
  std::cout<<"tick,"<<t<<','<<n<<'\n';dump(ws.restored);
  if(t==T)break;
  int nc=0,nn=0;auto push=[&](int j){check(j>=0&&j<V,"candidate index");U m=U(1)<<(j&63);auto& v=ws.visited[j>>6];if(!(v&m)){v|=m;check(nc<V,"candidate capacity");ws.cands[nc++]=j;}};
  if(t<7)push(l);
  if(t>=5&&t<11)push(s);
  for(int i=0;i<n;++i){int j=(*active)[i];push(j);for(int d:off)push(j+d);}
  total+=nc;std::cout<<"evaluated,"<<t+1<<','<<nc<<'\n';
  for(int i=0;i<nc;++i){int j=ws.cands[i];ws.visited[j>>6]&=~(U(1)<<(j&63));auto q=xyz(j);for(int x:q)check(x>0&&x<S-1,"gather boundary");int peak=0,sum=0;for(int d:off){int a=(*old)[j+d].a;peak=std::max(peak,a);sum+=a;}int u=(j==l&&t<7)?255:(j==s&&t>=5&&t<11)?220:0;Cell c=ann((*old)[j],peak,d6(sum),u);if(c.live()){(*next)[j]=c;check(nn<V,"active capacity");(*na)[nn++]=j;}}
  for(int i=0;i<n;++i)(*old)[(*active)[i]]={};
  std::swap(old,next);std::swap(active,na);n=nn;
 }
 check(total==31024&&n==4426,"fixture totals");std::cerr<<"PASS: 23 atlases, "<<total<<" candidates, "<<n<<" active at tick 22\n";
}
}
int main(int argc,char** argv){try{jx::selftest();if(argc==3&&std::string(argv[1])=="--decode"){static jx::Atlas a;static jx::Grid g;jx::read_atlas(argv[2],a);jx::decode3D(a,g);jx::dump(g);}else if(argc==2)jx::run(argv[1]);else {std::cerr<<"Usage: decoder <output-prefix> OR decoder --decode <atlas.ppm>\n";return 2;}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
