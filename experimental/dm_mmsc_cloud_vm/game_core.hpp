#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace jx {
constexpr int N=32, Q=256, H=8, I=6, A=4, COUNT=12;
using B=std::vector<uint8_t>;
struct Agent {int32_t x,z;};
struct State {uint64_t rng=1,tick=0; int32_t px=2*Q,pz=2*Q, score=0, goalx=28*Q,goalz=28*Q; std::array<Agent,COUNT> a{}; std::array<int32_t,H*I> w1{}; std::array<int32_t,A*H> w2{};};
inline uint64_t random(State& s){uint64_t x=s.rng; x^=x<<13; x^=x>>7; x^=x<<17; return s.rng=x;}
inline bool wall(int x,int z){return x<=0||z<=0||x>=N-1||z>=N-1||((x%7==0)&&(z%7>=2&&z%7<=4));}
inline bool free(int x,int z){return x>=0&&z>=0&&!wall(x/Q,z/Q);}
inline int32_t clampw(int64_t a){return int32_t(std::clamp<int64_t>(a,-4096,4096));}
inline uint64_t hash(const B& b){uint64_t h=14695981039346656037ULL;for(auto v:b){h^=v;h*=1099511628211ULL;}return h;}
inline void put(B& b,uint64_t v,int n){for(int i=0;i<n;i++)b.push_back(uint8_t(v>>(8*i)));}
inline B pack(const State&s){B b;put(b,s.rng,8);put(b,s.tick,8);for(int v:{s.px,s.pz,s.score,s.goalx,s.goalz})put(b,uint32_t(v),4);for(auto a:s.a){put(b,uint32_t(a.x),4);put(b,uint32_t(a.z),4);}for(auto v:s.w1)put(b,uint32_t(v),4);for(auto v:s.w2)put(b,uint32_t(v),4);return b;}
inline State unpack(const B& b){size_t p=0;auto get=[&](int n){uint64_t v=0;for(int i=0;i<n;i++)v|=uint64_t(b.at(p++))<<(8*i);return v;};auto si=[&](){auto u=get(4);return int32_t(u>=0x80000000ULL?int64_t(u)-4294967296LL:int64_t(u));};State s;s.rng=get(8);s.tick=get(8);s.px=si();s.pz=si();s.score=si();s.goalx=si();s.goalz=si();for(auto&a:s.a){a.x=si();a.z=si();}for(auto&v:s.w1)v=si();for(auto&v:s.w2)v=si();if(p!=b.size())throw std::runtime_error("length");return s;}
// One physical 8x8x8 voxel byte tile, Morton ordinal -> Cartesian linear address.
inline size_t spatial(size_t m){size_t x=0,y=0,z=0;for(int k=0;k<3;k++){x|=((m>>(3*k))&1)<<k;y|=((m>>(3*k+1))&1)<<k;z|=((m>>(3*k+2))&1)<<k;}return x+8*y+64*z;}
inline B encode(const B& b){if(b.size()>512)throw std::runtime_error("tile overflow");B t(512);for(size_t i=0;i<b.size();i++)t[spatial(i)]=b[i];return t;}
inline B decode(const B&t,size_t n){if(t.size()!=512||n>512)throw std::runtime_error("bad tile");B b(n);for(size_t i=0;i<n;i++)b[i]=t[spatial(i)];return b;}
inline bool valid(const State&s){if(!s.rng||s.score<0||!free(s.px,s.pz)||!free(s.goalx,s.goalz))return false;for(auto a:s.a)if(!free(a.x,a.z))return false;for(auto w:s.w1)if(w< -4096||w>4096)return false;for(auto w:s.w2)if(w< -4096||w>4096)return false;return true;}
inline Agent spawn(State&s){for(unsigned tries=0;tries<1024;++tries){int x=1+random(s)%30,z=1+random(s)%30;if(!wall(x,z))return {x*Q+Q/2,z*Q+Q/2};}throw std::runtime_error("spawn quota");}
inline State init(uint64_t seed){State s;s.rng=seed?seed:1;for(auto&a:s.a)a=spawn(s);for(auto&v:s.w1)v=int(random(s)%129)-64;for(auto&v:s.w2)v=int(random(s)%129)-64;return s;}
constexpr int DX[A]={1,-1,0,0},DZ[A]={0,0,1,-1};
inline bool move(int32_t&x,int32_t&z,int action,int step){if(action<0||action>=A)return false;int nx=x+DX[action]*step,nz=z+DZ[action]*step;if(!free(nx,nz))return false;x=nx;z=nz;return true;}
// Fixed-point two-layer perceptron. Online supervised updates imitate a collision-aware greedy teacher.
inline int brain(State&s,Agent a,int& correct){std::array<int,I> f{std::clamp((s.px-a.x)/16,-256,256),std::clamp((s.pz-a.z)/16,-256,256),0,0,0,0};for(int j=0;j<A;j++)f[2+j]=free(a.x+DX[j]*Q/2,a.z+DZ[j]*Q/2)?256:-256;int best=0,teach=-1;int64_t dist=INT64_MAX;std::array<int,H> h{},pre{};std::array<int,A> o{},err{};for(int j=0;j<H;j++){int v=0;for(int k=0;k<I;k++)v+=s.w1[j*I+k]*f[k];pre[j]=v/256;h[j]=std::clamp(pre[j],0,256);}for(int j=0;j<A;j++){for(int k=0;k<H;k++)o[j]+=s.w2[j*H+k]*h[k];o[j]/=256;if(o[j]>o[best])best=j;int nx=a.x+DX[j]*Q/2,nz=a.z+DZ[j]*Q/2;if(f[2+j]>0){int64_t d=std::abs(nx-s.px)+std::abs(nz-s.pz);if(d<dist){dist=d;teach=j;}}}if(teach<0)return -1;correct+=(best==teach);for(int j=0;j<A;j++)err[j]=std::clamp((j==teach?256:0)-o[j],-512,512);auto old=s.w2;for(int j=0;j<A;j++)for(int k=0;k<H;k++)s.w2[j*H+k]=clampw(s.w2[j*H+k]+err[j]*h[k]/4096);for(int k=0;k<H;k++)if(pre[k]>0&&pre[k]<256){int g=0;for(int j=0;j<A;j++)g+=err[j]*old[j*H+k];g=std::clamp(g/256,-512,512);for(int j=0;j<I;j++)s.w1[k*I+j]=clampw(s.w1[k*I+j]+g*f[j]/8192);}if(random(s)%8==0)return int(random(s)%A);return best;}
struct Result{bool committed;int agreement;};
enum class Op:uint8_t { PLAYER=1, ANN=2, COLLECT=3, EVENT=4, TICK=5, HALT=255 };
inline constexpr std::array<uint8_t,6> program{1,2,3,4,5,255};
inline Result step(State& s,int input,bool inject=false){State c=s;int correct=0;for(auto byte:program){switch(static_cast<Op>(byte)){
case Op::PLAYER: move(c.px,c.pz,input,Q/2);break;
case Op::ANN: for(auto&a:c.a){int action=brain(c,a,correct);move(a.x,a.z,action,Q/4);}break;
case Op::COLLECT: if(std::abs(c.px-c.goalx)+std::abs(c.pz-c.goalz)<=Q){c.score++;auto a=spawn(c);c.goalx=a.x;c.goalz=a.z;}break;
case Op::EVENT: if(random(c)%127==0){auto a=spawn(c);c.a[random(c)%COUNT]=a;}break;
case Op::TICK: c.tick++;break;
case Op::HALT: goto verify;
default:return {false,0};}}
return {false,0};
verify: B b=pack(c),t=encode(b);if(inject)t[spatial(17)]^=1;B r=decode(t,b.size());if(r!=b||hash(r)!=hash(b)||encode(r)!=t)return {false,0};auto d=unpack(r);if(!valid(d)||pack(d)!=b)return {false,0};s=d;return {true,correct};}

struct V {float x,y,z,r,g,b;};
inline void box(std::vector<V>&v,float x,float y,float z,float sx,float sy,float sz,float r,float g,float b){float p[8][3]={{x,y,z},{x+sx,y,z},{x+sx,y+sy,z},{x,y+sy,z},{x,y,z+sz},{x+sx,y,z+sz},{x+sx,y+sy,z+sz},{x,y+sy,z+sz}};int faces[6][6]={{0,1,2,0,2,3},{4,7,6,4,6,5},{0,4,5,0,5,1},{3,2,6,3,6,7},{0,3,7,0,7,4},{1,5,6,1,6,2}};float sh[]={.75f,.9f,.5f,1.f,.65f,.82f};for(int f=0;f<6;f++)for(int k:faces[f])v.push_back({p[k][0],p[k][1],p[k][2],r*sh[f],g*sh[f],b*sh[f]});}
inline std::vector<V> mesh(const State&s){std::vector<V> v;v.reserve(18000);for(int z=0;z<N;z++)for(int x=0;x<N;x++){if(wall(x,z)){float ht=(x==0||z==0||x==31||z==31)?0.8f:1.6f+float((x*17+z*13)%7)*.42f;box(v,x,0,z,1,ht,1,.12f,.38f,.52f);}else if((x+z)%2==0)box(v,x,-.09f,z,1,.08f,1,.09f,.16f,.21f);}box(v,0,-.2f,0,32,.09f,32,.055f,.1f,.15f);for(auto a:s.a)box(v,a.x/256.f-.18f,0,a.z/256.f-.18f,.36f,.65f,.36f,.9f,.28f,.14f);box(v,s.px/256.f-.24f,0,s.pz/256.f-.24f,.48f,.9f,.48f,.15f,.95f,.8f);box(v,s.goalx/256.f-.32f,0,s.goalz/256.f-.32f,.64f,1.5f,.64f,.95f,.78f,.15f);return v;}
}
