#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <vector>
#include <openssl/sha.h>
using U=std::uint64_t;
constexpr int N=8,V=N*N*N,L=8;
constexpr double dx=2.0/N,dt=.02,D=.05,k=.1,alpha=.15,gain=1.0,beta=.001;
using Field=std::array<double,V>; using Latent=std::array<double,L>;
using Digest=std::array<unsigned char,32>;
struct alignas(64) Weights { std::array<double,V*L> e{},d{}; };
struct State { Weights w; Field rho{}; Latent z{}; Digest omega{}; U tick=0; };
struct Face { int i,j; double a,b; };
int idx(int x,int y,int z){return (x*N+y)*N+z;}
double coord(int x){return -1+(x+.5)*dx;}
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
struct Engine {
 Field target{},mask{}; std::vector<Face> faces; State s;
 Engine(){
  for(int x=0;x<N;++x)for(int y=0;y<N;++y)for(int z=0;z<N;++z){
   int i=idx(x,y,z); double X=coord(x),Y=coord(y),Z=coord(z),r=X*X+Y*Y+Z*Z;
   mask[i]=i!=0; target[i]=mask[i]*(.15+.8*std::exp(-2*r)); s.rho[i]=mask[i]*.5;
   for(int m=0;m<L;++m){double p=std::exp(-.75*r)*std::cos((m%3+1)*std::numbers::pi*X)*std::cos((m/3%3+1)*std::numbers::pi*Y)*std::cos((m/9%3+1)*std::numbers::pi*Z); s.w.e[m*V+i]=16*p/V; s.w.d[i*L+m]=p;}
   auto face=[&](int j,double v){faces.push_back({i,j,dt*(D/(dx*dx)+std::max(v,0.0)/dx),dt*(D/(dx*dx)+std::max(-v,0.0)/dx)});};
   if(x+1<N)face(idx(x+1,y,z),-k*(X+dx/2));
   if(y+1<N)face(idx(x,y+1,z),-k*(Y+dx/2));
   if(z+1<N)face(idx(x,y,z+1),-k*(Z+dx/2));
  }
  Field outgoing{}; for(auto f:faces){outgoing[f.i]+=f.a;outgoing[f.j]+=f.b;}
  require(*std::max_element(outgoing.begin(),outgoing.end())+alpha*dt<=1,"CFL");
 }
 double phase(int j) const {unsigned u=0;for(int b=0;b<4;++b)u|=unsigned(s.omega[j*4+b])<<(8*b);return u/4294967296.0;}
 Field input() const {Field a{}; for(int x=0;x<N;++x)for(int y=0;y<N;++y)for(int z=0;z<N;++z){int i=idx(x,y,z);double p=2*std::numbers::pi;a[i]=s.rho[i]*(1+.015*phase(3)*std::sin(3*coord(x)+p*phase(0))*std::cos(3*coord(y)+p*phase(1))*std::sin(3*coord(z)+p*phase(2)));}return a;}
 Field transport(const Field& a) const {Field b=a;for(auto f:faces){double q=f.a*a[f.i]-f.b*a[f.j];b[f.i]-=q;b[f.j]+=q;}return b;}
 struct Eval { Field raw{},rho{},pre{};Latent z{};double loss=0; };
 Eval evaluate(const Weights& w,const Field& a) const {
  Eval h;for(int m=0;m<L;++m){double u=0;for(int i=0;i<V;++i)u+=w.e[m*V+i]*a[i];h.z[m]=std::tanh(u);h.loss+=beta*h.z[m]*h.z[m]/L;}
  for(int i=0;i<V;++i){double u=0;for(int m=0;m<L;++m)u+=gain*w.d[i*L+m]*h.z[m];h.pre[i]=u;h.raw[i]=std::max(u,0.0)+std::log1p(std::exp(-std::abs(u)));}
  h.rho=transport(h.raw);for(int i=0;i<V;++i){h.rho[i]=mask[i]*(h.rho[i]+alpha*dt*(target[i]-h.raw[i]));double e=h.rho[i]-target[i],r=h.raw[i]-target[i];h.loss+=(e*e+r*r)/V;}return h;
 }
 Weights gradient(const Weights& w,const Field& a,const Eval& h) const {
  Weights g;Field b{},q{};Latent dz{};
  for(int i=0;i<V;++i){b[i]=2*(h.rho[i]-target[i])*mask[i]/V;q[i]=(1-alpha*dt)*b[i]+2*(h.raw[i]-target[i])/V;}
  for(auto f:faces){double d=b[f.j]-b[f.i];q[f.i]+=f.a*d;q[f.j]-=f.b*d;}
  for(int i=0;i<V;++i){double u=h.pre[i],sig=u>=0?1/(1+std::exp(-u)):std::exp(u)/(1+std::exp(u));double d=q[i]*sig;for(int m=0;m<L;++m){g.d[i*L+m]=d*gain*h.z[m];dz[m]+=d*gain*w.d[i*L+m];}}
  for(int m=0;m<L;++m){double d=(dz[m]+2*beta*h.z[m]/L)*(1-h.z[m]*h.z[m]);for(int i=0;i<V;++i)g.e[m*V+i]=d*a[i];}return g;
 }
 Digest digest(const State& c) const {std::vector<unsigned char> b(c.omega.begin(),c.omega.end());auto put=[&](U u){for(int j=0;j<8;++j)b.push_back(static_cast<unsigned char>(u>>(8*j)));};auto arr=[&](const auto& a){for(double x:a)put(std::bit_cast<U>(x));};put(c.tick);arr(c.rho);arr(c.z);arr(c.w.e);arr(c.w.d);arr(target);arr(mask);Digest out{};require(SHA256(b.data(),b.size(),out.data())!=nullptr,"SHA256");return out;}
 bool valid(const Eval& h) const {if(!std::isfinite(h.loss))return false;for(int i=0;i<V;++i)if(!std::isfinite(h.rho[i])||h.rho[i]<0||(!mask[i]&&h.rho[i]!=0))return false;return true;}
 bool step(bool fault=false){Field a=input();auto old=evaluate(s.w,a);auto g=gradient(s.w,a,old);for(double lr=.2;lr>=1e-8;lr*=.5){State c=s;for(int i=0;i<V*L;++i){c.w.e[i]-=lr*g.e[i];c.w.d[i]-=lr*g.d[i];}auto h=evaluate(c.w,a);if(fault)h.rho[0]=1;if(valid(h)&&h.loss<=old.loss){c.rho=h.rho;c.z=h.z;++c.tick;c.omega=digest(c);s=c;return true;}}return false;}
 double mse() const {double e=0;for(int i=0;i<V;++i)e+=std::pow(s.rho[i]-target[i],2)/V;return e;}
};
void hex(const Digest& d){for(auto b:d)std::cout<<std::hex<<std::setw(2)<<std::setfill('0')<<int(b);std::cout<<std::dec;}
int main(){try{
 Engine e, replay;auto a=e.input();auto h=e.evaluate(e.s.w,a);auto g=e.gradient(e.s.w,a,h);double worst=0;
 for(int kind=0;kind<2;++kind)for(int j=0;j<16;++j){int i=(j*257+11)%(V*L);auto w=e.s.w;auto& p=kind?w.d:w.e;p[i]+=1e-5;double hi=e.evaluate(w,a).loss;p[i]-=2e-5;double lo=e.evaluate(w,a).loss;worst=std::max(worst,std::abs((hi-lo)/2e-5-(kind?g.d[i]:g.e[i])));}
 require(worst<1e-8,"gradient");auto tr=e.transport(a);double mass=0;for(int i=0;i<V;++i)mass+=tr[i]-a[i];require(std::abs(mass)<1e-10,"mass");auto before=e.digest(e.s);require(!e.step(true)&&e.digest(e.s)==before,"rollback");
 std::cout<<std::setprecision(12)<<"gradient_max_abs="<<worst<<" mass_delta="<<mass<<" rollback=PASS\n";
 std::cout<<"tick,mse,omega\n0,"<<e.mse()<<',';hex(e.s.omega);std::cout<<'\n';int accepted=0;
 for(int i=1;i<=1000;++i){bool ok=e.step(),other=replay.step();require(ok==other&&e.s.omega==replay.s.omega&&e.digest(e.s)==replay.digest(replay.s),"replay");accepted+=ok;if(i%100==0){std::cout<<e.s.tick<<','<<e.mse()<<',';hex(e.s.omega);std::cout<<'\n';}}
 require(accepted==1000,"commit count");require(e.mse()<Engine{}.mse(),"reconstruction");std::cout<<"accepted="<<accepted<<" replay=PASS\n";return 0;
 }catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}}
