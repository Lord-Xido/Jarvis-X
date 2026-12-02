#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>
#include <utility>
#include <openssl/evp.h>
#include <iomanip>
#include <memory>
using U=uint64_t; using B=uint8_t; using Bytes=std::vector<B>; using P=std::pair<U,U>;
constexpr U N=1000000000000ULL; constexpr U AXIS_EXP=2000000000000ULL; constexpr int L=8,A=L*L*L,T=1200,START=-4;
void ck(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
U mix(U x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
// Local chart of Z/(10^AXIS_EXP): signed offsets represent residues near zero.
// Negative offsets stand for 10^AXIS_EXP + offset, without expanding the integer.
unsigned zig(int v){ck(v>=-512&&v<=511,"chart range");return unsigned(v<0?-2*v-1:2*v);}
int unzig(unsigned v){return v%2?-int((v+1)/2):int(v/2);}
U morton(int x,int y,int z){U m=0;unsigned a=zig(x),b=zig(y),c=zig(z);for(unsigned i=0;i<10;++i){m|=U((a>>i)&1)<<(3*i);m|=U((b>>i)&1)<<(3*i+1);m|=U((c>>i)&1)<<(3*i+2);}return m;}
std::array<int,3> unmap(U m){std::array<unsigned,3> p{};for(unsigned i=0;i<10;++i)for(unsigned j=0;j<3;++j)p[j]|=unsigned((m>>(3*i+j))&1)<<i;return {unzig(p[0]),unzig(p[1]),unzig(p[2])};}
int wrap(int n){ck(n>=-512&&n<=511,"chart boundary");return n;}
std::array<int,3> coord(int i){return {START+i%L,START+(i/L)%L,START+i/(L*L)};}
int slot(int x,int y,int z){x-=START;y-=START;z-=START;if(x<0||y<0||z<0||x>=L||y>=L||z>=L)return -1;return x+L*(y+L*z);}
struct State{U id=0,t=0,seed=0,dx=0,dy=0;bool inv=false;std::vector<P> r;
 P base(U x,U y)const{return {(x+N-dx)%N,(y+N-dy)%N};}
 bool at(U x,U y)const{auto p=base(x,y);return bool(mix(seed^mix(p.first)^mix(p.second+0x1234ULL))&1)^inv^std::binary_search(r.begin(),r.end(),p);}
 void toggle(U x,U y){auto p=base(x,y);auto i=std::lower_bound(r.begin(),r.end(),p);if(i!=r.end()&&*i==p)r.erase(i);else{ck(r.size()<2048,"residual budget");r.insert(i,p);}}
 bool operator==(const State& s)const{return id==s.id&&t==s.t&&seed==s.seed&&dx==s.dx&&dy==s.dy&&inv==s.inv&&r==s.r;}
};
State genesis(U id){State s;s.id=id;s.seed=mix(42^id);return s;}
U hash(const Bytes& b){U h=14695981039346656037ULL;for(B x:b){h^=x;h*=1099511628211ULL;}return h;}
void put(Bytes& b,U n){for(unsigned j=0;j<8;++j)b.push_back(B(n>>(8*j)));}
struct Reader{const Bytes& b;size_t i=0;B get(){ck(i<b.size(),"truncated");return b[i++];}U u(){U n=0;for(unsigned j=0;j<8;++j)n|=U(get())<<(8*j);return n;}void expect(B x){ck(get()==x,"GIF profile");}void expect(const Bytes& b2){for(B x:b2)expect(x);}};
Bytes payload(const State& s){Bytes b{1};put(b,s.id);put(b,s.t);put(b,s.seed);put(b,s.dx);put(b,s.dy);b.push_back(B(s.inv));put(b,s.r.size());for(auto p:s.r){put(b,p.first);put(b,p.second);}put(b,hash(b));return b;}
const Bytes hdr={'G','I','F','8','9','a',1,0,1,0,0x80,0,0,0,0,0,255,255,255};
const Bytes app={0x21,0xff,11,'J','X','H','Y','P','E','R','0','0','0','1'};
const Bytes img={0x21,0xf9,4,0,2,0,0,0,0x2c,0,0,0,0,1,0,1,0,0,2,2};
void append(Bytes& b,const Bytes& v){b.insert(b.end(),v.begin(),v.end());}
Bytes encode(const State& s){Bytes b=hdr;append(b,app);auto p=payload(s);for(size_t i=0;i<p.size();){size_t n=std::min<size_t>(255,p.size()-i);b.push_back(B(n));b.insert(b.end(),p.begin()+i,p.begin()+i+n);i+=n;}b.push_back(0);append(b,img);b.push_back(s.at(0,0)?0x4c:0x44);b.push_back(1);b.push_back(0);b.push_back(0x3b);return b;}
State decode(const Bytes& b){Reader g{b};g.expect(hdr);g.expect(app);Bytes p;for(B n=g.get();n;n=g.get()){ck(p.size()+n<=58+2048*16,"payload cap");while(n--)p.push_back(g.get());}Reader d{p};d.expect(1);State s;s.id=d.u();s.t=d.u();s.seed=d.u();s.dx=d.u();s.dy=d.u();auto f=d.get();ck(f<=1&&s.id<(1ULL<<30)&&s.t<T&&s.dx<N&&s.dy<N,"state bounds");auto c=unmap(s.id);for(int v:c)ck(v>=-512&&v<=511,"invalid chart coordinate");s.inv=f;U n=d.u();ck(n<=2048,"residual count");while(n--){U x=d.u(),y=d.u();P q{x,y};ck(x<N&&y<N&&(s.r.empty()||s.r.back()<q),"residual order/bounds");s.r.push_back(q);}auto h=d.u();ck(d.i==p.size(),"payload trailing");p.resize(p.size()-8);ck(hash(p)==h,"checksum");g.expect(img);g.expect(s.at(0,0)?0x4c:0x44);g.expect(1);g.expect(0);g.expect(0x3b);ck(g.i==b.size()&&encode(s)==b,"canonical wire");return s;}
struct Result{State s;B signal;bool influenced;};
const int dirs[6][3]={{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
Result evolve(const std::vector<State>& old,int i){State s=old[i];++s.t;s.dx=(s.dx+17)%N;s.dy=(s.dy+31)%N;s.inv=!s.inv;U x=mix(s.t)%N,y=mix(s.t+1)%N;
 unsigned local=unsigned(s.at(x,y))+unsigned(s.at((x+1)%N,y))+unsigned(s.at((x+N-1)%N,y))+unsigned(s.at(x,(y+1)%N))+unsigned(s.at(x,(y+N-1)%N));
 auto c=coord(i);unsigned remote=0;for(auto& d:dirs){int a=wrap(c[0]+d[0]),b=wrap(c[1]+d[1]),z=wrap(c[2]+d[2]);int j=slot(a,b,z);remote+=unsigned(j>=0?old[j].at(x,y):genesis(morton(a,b,z)).at(x,y));}
 bool out=local+remote>=6;bool influence=out!=(local>=3);if(s.at(x,y)!=out)s.toggle(x,y);return {std::move(s),B(local*16+remote*16),influence};}
std::string digest(const std::vector<State>& v){std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> c(EVP_MD_CTX_new(),EVP_MD_CTX_free);ck(bool(c)&&EVP_DigestInit_ex(c.get(),EVP_sha256(),nullptr)==1,"digest init");for(auto& s:v){auto b=encode(s);ck(EVP_DigestUpdate(c.get(),b.data(),b.size())==1,"digest update");}unsigned char out[32];unsigned n=0;ck(EVP_DigestFinal_ex(c.get(),out,&n)==1&&n==32,"digest final");const char* h="0123456789abcdef";std::string str;for(auto x:out){str+=h[x>>4];str+=h[x&15];}return str;}
