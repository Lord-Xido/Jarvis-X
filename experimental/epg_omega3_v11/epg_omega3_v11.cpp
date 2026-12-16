// EPG Omega3 v1.1: bounded ephemeral bytecode + exact periodic lift + CTR.
// g++ -std=c++17 -O3 -Wall -Wextra epg_omega3_v11.cpp -o epg
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using U=std::uint64_t; using W=std::uint32_t;
constexpr int N=1000,P=20,R=40,STEPS=12; constexpr W Q=65521;
constexpr U REPS=U(N/P)*(N/P)*(N/P); static_assert(N%P==0 && R%P==0);
using Coord=std::array<int,3>;
void check(bool c,const char* s){if(!c)throw std::runtime_error(s);}
int mod(int x,int n){int r=x%n;return r<0?r+n:r;}
Coord enc(Coord p){auto [x,y,z]=p;return {mod(x+y,N),mod(y+z,N),mod(x+y+z,N)};}
Coord dec(Coord p){auto [a,b,c]=p;return {mod(c-b,N),mod(a+b-c,N),mod(c-a,N)};}
W morton(Coord p){W v=0;for(unsigned b=0;b<10;++b)for(unsigned a=0;a<3;++a)v|=W((p[a]>>b)&1)<<(3*b+a);return v;}
Coord unmorton(W v){Coord p{};for(unsigned b=0;b<10;++b)for(unsigned a=0;a<3;++a)p[a]|=int((v>>(3*b+a))&1)<<b;return p;}
struct Grid{int n;std::vector<W> a;explicit Grid(int s):n(s),a(U(s)*s*s){} size_t i(int x,int y,int z)const{return (size_t(mod(x,n))*n+mod(y,n))*n+mod(z,n);} W get(int x,int y,int z)const{return a[i(x,y,z)];}};
W seed(int x,int y,int z){x%=P;y%=P;z%=P;return (17*x+31*y+47*z+13*x*z+7*y*y)%Q;}
void init(Grid& g){for(int x=0;x<g.n;++x)for(int y=0;y<g.n;++y)for(int z=0;z<g.n;++z)g.a[g.i(x,y,z)]=seed(x,y,z);}
using Input=std::array<W,8>; // center, +x,-x,+y,-y,+z,-z, constant(17+t)
Input perceive(const Grid& g,int x,int y,int z,int t){return {g.get(x,y,z),g.get(x+1,y,z),g.get(x-1,y,z),g.get(x,y+1,z),g.get(x,y-1,z),g.get(x,y,z+1),g.get(x,y,z-1),W(17+t)};}
unsigned configure(const Input& u,int t){return (u[0]+u[1]+u[4]+W(t))&3;}
// Each word [coefficient:8 | input-index:8] is a bounded MAC instruction.
using Weights=std::array<unsigned,8>;
constexpr std::array<Weights,4> rules{{{{3,0,0,0,0,0,0,1}},{{1,2,1,0,0,0,0,0}},{{1,1,1,1,1,0,0,0}},{{1,1,1,1,1,1,1,0}}}};
struct Program{std::array<std::uint16_t,8> code{};unsigned len=0;};
Program encode_rule(unsigned mode){check(mode<4,"invalid mode");Program p;for(unsigned i=0;i<8;++i)if(rules[mode][i])p.code[p.len++]=std::uint16_t((rules[mode][i]<<8)|i);return p;}
Weights decode_rule(const Program& p){check(p.len<=8,"length");Weights w{};for(unsigned j=0;j<p.len;++j){unsigned i=p.code[j]&255,c=p.code[j]>>8;check(i<8 && c>0 && w[i]==0,"invalid code");w[i]=c;}return w;}
W execute(const Program& p,const Input& u){U acc=0;for(unsigned j=0;j<p.len;++j){unsigned i=p.code[j]&255,c=p.code[j]>>8;check(i<8 && c>0,"bad MAC");acc+=U(c)*u[i];}return acc%Q;}
W fused(unsigned m,const Input& u){switch(m){case 0:return (3*u[0]+u[7])%Q;case 1:return (u[0]+2*u[1]+u[2])%Q;case 2:return (u[0]+u[1]+u[2]+u[3]+u[4])%Q;case 3:return (u[0]+u[1]+u[2]+u[3]+u[4]+u[5]+u[6])%Q;}throw std::runtime_error("mode");}
struct Result{Grid g;std::vector<unsigned> modes;explicit Result(int n):g(n),modes(g.a.size()){}};
Result step(const Grid& g,int t,int strategy){Result r(g.n);for(int x=0;x<g.n;++x)for(int y=0;y<g.n;++y)for(int z=0;z<g.n;++z){auto u=perceive(g,x,y,z,t);auto m=configure(u,t);auto i=g.i(x,y,z);r.modes[i]=m;if(strategy==0){auto p=encode_rule(m);r.g.a[i]=execute(p,u);}else r.g.a[i]=fused(m,u); }return r;}
// Separate explicit scalar oracle, not using the bytecode or fused implementation.
Result reference(const Grid& g,int t){Result r(g.n);int n=g.n;auto read=[&](int x,int y,int z)->U{return g.a[(size_t((x+n)%n)*n+(y+n)%n)*n+(z+n)%n];};for(int x=0;x<n;++x)for(int y=0;y<n;++y)for(int z=0;z<n;++z){U a=read(x,y,z),b=read(x+1,y,z),c=read(x-1,y,z),d=read(x,y+1,z),e=read(x,y-1,z),f=read(x,y,z+1),h=read(x,y,z-1);unsigned m=(a+b+e+t)%4;U v=m==0?a+a+a+17+t:m==1?a+b+b+c:m==2?a+b+c+d+e:a+b+c+d+e+f+h;auto i=(size_t(x)*n+y)*n+z;r.g.a[i]=v%65521;r.modes[i]=m;}return r;}
U errors(const Result& q,const Result& r){U e=0;for(int x=0;x<r.g.n;++x)for(int y=0;y<r.g.n;++y)for(int z=0;z<r.g.n;++z){auto i=q.g.i(x,y,z),j=r.g.i(x,y,z);e+=(q.g.a[i]!=r.g.a[j] || q.modes[i]!=r.modes[j]);}return e;}
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
int main(){try{U geo=0;for(int x=0;x<P;++x)for(int y=0;y<P;++y)for(int z=0;z<P;++z){Coord p{x,y,z};check(dec(unmorton(morton(enc(p))))==p,"geometry");++geo;}for(int x:{0,1,998,999})for(int y:{0,1,998,999})for(int z:{0,1,998,999}){Coord p{x,y,z};check(dec(unmorton(morton(enc(p))))==p,"boundary");++geo;}
for(unsigned m=0;m<4;++m)check(decode_rule(encode_rule(m))==rules[m],"bytecode round trip");
Grid q(P),r(R);init(q);init(r);U comparisons=0,changes=0;double vm=0,fu=0,ref=0;unsigned wins[2]{};std::vector<unsigned> prev;
std::cout<<"epoch,local,axial,planar,volume,changed,vm_ms,fused_ms,reference_ms,selected\n";
for(int t=0;t<STEPS;++t){auto a=Clock::now();auto v=step(q,t,0);auto b=Clock::now();auto f=step(q,t,1);auto c=Clock::now();auto oracle=reference(r,t);auto d=Clock::now();double vms=ms(a,b),fms=ms(b,c),rms=ms(c,d);vm+=vms;fu+=fms;ref+=rms;
check(errors(v,oracle)==0 && errors(f,oracle)==0,"CTR rejection: prior state retained");comparisons+=2*oracle.g.a.size();unsigned winner=vms<=fms?0:1;++wins[winner];auto& selected=winner?f:v;std::array<U,4> counts{};U changed=0;for(size_t i=0;i<selected.modes.size();++i){++counts[selected.modes[i]];if(!prev.empty()&&prev[i]!=selected.modes[i])++changed;}changes+=changed*REPS;
std::cout<<t+1;for(U n:counts)std::cout<<','<<n*REPS;std::cout<<','<<changed*REPS<<','<<vms<<','<<fms<<','<<rms<<','<<(winner?"fused":"vm")<<'\n';
// Commit only verified candidate; ephemeral programs have expired.
prev=std::move(selected.modes);q=std::move(selected.g);r=std::move(oracle.g);
}
auto good=step(q,STEPS,0);auto oracle=reference(r,STEPS);check(errors(good,oracle)==0,"fault test setup");auto bad=good;bad.g.a[0]=(bad.g.a[0]+1)%Q;U fault=errors(bad,oracle);check(fault>0,"fault not detected");check(q.a.size()==8000,"prior grid");
std::cout<<"geometry_roundtrips="<<geo<<" rule_roundtrips=4 logical_cells="<<U(N)*N*N<<" logical_updates="<<U(N)*N*N*STEPS<<" representative_updates_per_strategy="<<U(P)*P*P*STEPS<<" reference_comparisons="<<comparisons<<" mode_changes="<<changes<<" fault_mismatches="<<fault<<"\nvm_ms="<<vm<<" fused_ms="<<fu<<" reference_ms="<<ref<<" vm_wins="<<wins[0]<<" fused_wins="<<wins[1]<<" final_probe="<<q.get(999,999,999)<<"\nPASS\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
