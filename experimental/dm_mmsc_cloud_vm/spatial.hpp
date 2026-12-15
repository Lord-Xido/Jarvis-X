#pragma once
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <future>
#include <vector>
#include <string>
#include "game_core.hpp"
#ifdef NATIVE_TEST
#include "generated_kernel.hpp"
#endif
using U=uint32_t; using W=uint64_t; using Grid=std::vector<U>; using Code=std::vector<U>;
using Input=std::array<U,7>; using Poly=std::array<U,8>; // constant + seven neighbour coefficients
constexpr unsigned N=32, SIZE=N*N*N, TILE=8, TILES=(N/TILE)*(N/TILE)*(N/TILE);
constexpr W VIRTUAL_N=1000000;
void require(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
U add(U a,U b){return U(a+b);} U mul(U a,U b){return U(W(a)*b);}
W morton(W x,W y,W z){require(x<VIRTUAL_N&&y<VIRTUAL_N&&z<VIRTUAL_N,"address bounds");W a=0;for(int i=0;i<20;i++){a|=((x>>i)&1)<<(3*i);a|=((y>>i)&1)<<(3*i+1);a|=((z>>i)&1)<<(3*i+2);}return a;}
std::array<W,3> unmorton(W a){std::array<W,3> r{};for(int i=0;i<20;i++)for(int k=0;k<3;k++)r[k]|=((a>>(3*i+k))&1)<<i;return r;}
// Postfix instructions: INPUT index, CONST literal, ADD, SCALE literal, HALT.
enum Op:U{IN=1,CONST=2,ADD=3,SCALE=4,HALT=255};
void validate(const Code& c){unsigned depth=0;require(c.size()<=4096,"code limit");for(size_t pc=0;pc<c.size();){U op=c[pc++];switch(op){case IN:require(pc<c.size()&&c[pc++]<7,"input");++depth;break;case CONST:require(pc<c.size(),"constant");++pc;++depth;break;case ADD:require(depth>=2,"add underflow");--depth;break;case SCALE:require(depth&&pc<c.size(),"scale");++pc;break;case HALT:require(depth==1&&pc==c.size(),"halt");return;default:throw std::runtime_error("invalid opcode");}require(depth<=128,"stack limit");}throw std::runtime_error("missing halt");}
U vm(const Code&c,const Input& v){std::array<U,128> s;unsigned p=0;for(size_t i=0;;){switch(c[i++]){case IN:s[p++]=v[c[i++]];break;case CONST:s[p++]=c[i++];break;case ADD:s[p-2]=add(s[p-2],s[p-1]);--p;break;case SCALE:s[p-1]=mul(s[p-1],c[i++]);break;case HALT:return s[0];default:throw std::runtime_error("vm");}}}
// Symbolic execution is exact in Z/(2^32), not an approximate search.
Poly normalize(const Code&c){validate(c);std::vector<Poly>s;for(size_t i=0;;){switch(c[i++]){case IN:{Poly a{};a[1+c[i++]]=1;s.push_back(a);break;}case CONST:{Poly a{};a[0]=c[i++];s.push_back(a);break;}case ADD:{auto b=s.back();s.pop_back();for(unsigned k=0;k<8;k++)s.back()[k]=add(s.back()[k],b[k]);break;}case SCALE:{U a=c[i++];for(U& b:s.back())b=mul(a,b);break;}case HALT:return s.back();default:throw std::runtime_error("normalize");}}}
void term(Code& c,unsigned input,U coeff,unsigned depth){if(!depth){c.insert(c.end(),{IN,input,SCALE,coeff});return;}U left=coeff/2;term(c,input,left,depth-1);term(c,input,coeff-left,depth-1);c.push_back(ADD);}
Code generate(const Poly& p,unsigned depth){require(depth<=5,"recursion bound");Code c{CONST,p[0]};for(unsigned k=0;k<7;k++){term(c,k,p[k+1],depth);c.push_back(ADD);}c.push_back(HALT);validate(c);return c;}
Code compact(const Poly& p){Code c{CONST,p[0]};for(unsigned k=0;k<7;k++)if(p[k+1]){c.insert(c.end(),{IN,k});if(p[k+1]!=1)c.insert(c.end(),{SCALE,p[k+1]});c.push_back(ADD);}c.push_back(HALT);return c;}
U fused(const Poly&p,const Input& a){U v=p[0];for(unsigned i=0;i<7;i++)v=add(v,mul(p[i+1],a[i]));return v;}
void emit(const Poly&p,const std::vector<Poly>& history){std::ofstream f("generated_kernel.hpp");require(bool(f),"emit open");f<<"#pragma once\n#include <array>\n#include <cstdint>\ninline uint32_t generated_kernel(const std::array<uint32_t,7>& a){return uint32_t("<<p[0]<<"u";for(unsigned k=0;k<7;k++)if(p[k+1])f<<"+uint32_t(uint64_t("<<p[k+1]<<"u)*a["<<k<<"])";f<<");}\n";
 for(unsigned i=0;i<history.size();i++){const auto& q=history[i];f<<"inline uint32_t kernel_"<<i<<"(const std::array<uint32_t,7>& a){return uint32_t("<<q[0]<<"u";for(unsigned k=0;k<7;k++)if(q[k+1])f<<"+uint32_t(uint64_t("<<q[k+1]<<"u)*a["<<k<<"])";f<<");}\n";}
 f<<"inline constexpr std::array<uint32_t(*)(const std::array<uint32_t,7>&),"<<history.size()<<"> generated_bank{{";for(unsigned i=0;i<history.size();i++)f<<"kernel_"<<i<<",";f<<"}};\n";require(bool(f),"emit write");}
unsigned idx(unsigned x,unsigned y,unsigned z){return x+N*(y+N*z);}
Input sample(const Grid&g,unsigned x,unsigned y,unsigned z){return {g[idx(x,y,z)],g[idx((x+1)%N,y,z)],g[idx((x+N-1)%N,y,z)],g[idx(x,(y+1)%N,z)],g[idx(x,(y+N-1)%N,z)],g[idx(x,y,(z+1)%N)],g[idx(x,y,(z+N-1)%N)]};}
// Disjoint 8^3 output tiles, immutable input epoch, barrier before publication.
template<class F> Grid evolve(const Grid&g,unsigned workers,F fn){Grid out(SIZE);workers=std::clamp(workers,1u,TILES);auto job=[&](unsigned id){for(unsigned t=id;t<TILES;t+=workers){unsigned tx=t%(N/TILE),ty=(t/(N/TILE))%(N/TILE),tz=t/((N/TILE)*(N/TILE));for(unsigned z=tz*TILE;z<(tz+1)*TILE;z++)for(unsigned y=ty*TILE;y<(ty+1)*TILE;y++)for(unsigned x=tx*TILE;x<(tx+1)*TILE;x++)out[idx(x,y,z)]=fn(sample(g,x,y,z));}};std::vector<std::future<void>> ts;for(unsigned i=1;i<workers;i++)ts.emplace_back(std::async(std::launch::async,job,i));job(0);for(auto&t:ts)t.get();return out;}
std::array<unsigned,SIZE> mapping(){std::array<unsigned,SIZE> m{};for(unsigned z=0;z<N;z++)for(unsigned y=0;y<N;y++)for(unsigned x=0;x<N;x++)m[idx(x,y,z)]=unsigned(morton(x,y,z));return m;}
const auto M=mapping();
Grid encode(const Grid&g){Grid out(SIZE);for(unsigned i=0;i<SIZE;i++)out[M[i]]=g[i];return out;}
Grid decode(const Grid&g){Grid out(SIZE);for(unsigned i=0;i<SIZE;i++)out[i]=g[M[i]];return out;}
bool commit(Grid& state,const Grid& candidate,const Grid& reference,bool inject){if(candidate!=reference)return false;auto enc=encode(candidate);if(inject)enc[17]^=1;auto dec=decode(enc);if(dec!=reference||encode(dec)!=enc)return false;state.swap(dec);return true;}
W checksum(const Grid&g){W h=14695981039346656037ULL;for(U x:g)for(unsigned k=0;k<4;k++){h^=uint8_t(x>>(k*8));h*=1099511628211ULL;}return h;}
using Clock=std::chrono::steady_clock;
template<class F> double time_ms(F f){auto a=Clock::now();f();return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
