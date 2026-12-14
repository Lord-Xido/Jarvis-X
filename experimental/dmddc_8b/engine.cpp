#include <array>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <stdexcept>
#include <chrono>
using U=uint64_t; constexpr U N=8000000000ULL; constexpr int S=32,V=S*S*S,F=60,STRIDE=4; using Field=std::array<double,V>; using Tile=std::array<U,512>;
void req(bool b,const char* s){if(!b)throw std::runtime_error(s);}
struct Addr{U lo=0,hi=0;};
Addr morton(std::array<U,3> p){Addr a;for(int j=0;j<3;j++){req(p[j]<N,"address bound");for(int b=0;b<33;b++){int k=3*b+j;U v=(p[j]>>b)&1; if(k<64)a.lo|=v<<k;else a.hi|=v<<(k-64);}}return a;}
std::array<U,3> unmorton(Addr a){req((a.hi>>35)==0,"address width");std::array<U,3> p{};for(int j=0;j<3;j++)for(int b=0;b<33;b++){int k=3*b+j;p[j]|=((k<64?a.lo>>k:a.hi>>(k-64))&1)<<b;}for(U x:p)req(x<N,"decoded coordinate");return p;}
int id(int x,int y,int z){return ((x+S)%S)+S*((y+S)%S)+S*S*((z+S)%S);}
int lane(int i){int p[3]={i%8,(i/8)%8,i/64},m=0;for(int b=0;b<3;b++)for(int j=0;j<3;j++)m|=((p[j]>>b)&1)<<(3*b+j);return m;}
U bits(double d){U u;std::memcpy(&u,&d,8);return u;} double real(U u){double d;std::memcpy(&d,&u,8);return d;}
Tile enc(Tile t){for(int s:{1,8,64})for(int i=511;i>=0;i--)if((i/s)%8)t[i]^=t[i-s];Tile r{};for(int i=0;i<512;i++)r[lane(i)]=t[i];return r;}
Tile dec(const Tile& e){Tile t{};for(int i=0;i<512;i++)t[i]=e[lane(i)];for(int s:{64,8,1})for(int i=0;i<512;i++)if((i/s)%8)t[i]^=t[i-s];return t;}
std::vector<Tile> encode(const Field& f){std::vector<Tile> out;for(int z=0;z<S;z+=8)for(int y=0;y<S;y+=8)for(int x=0;x<S;x+=8){Tile t{};for(int i=0;i<512;i++)t[i]=bits(f[id(x+i%8,y+(i/8)%8,z+i/64)]);out.push_back(enc(t));}return out;}
Field decode(const std::vector<Tile>& e){req(e.size()==64,"tile count");Field f{};int k=0;for(int z=0;z<S;z+=8)for(int y=0;y<S;y+=8)for(int x=0;x<S;x+=8){auto t=dec(e[k++]);for(int i=0;i<512;i++)f[id(x+i%8,y+(i/8)%8,z+i/64)]=real(t[i]);}return f;}
bool exact(const Field& a,const Field& b){for(int i=0;i<V;i++)if(bits(a[i])!=bits(b[i]))return false;return true;}
Field step(const Field& f){Field g{};for(int z=0;z<S;z++)for(int y=0;y<S;y++)for(int x=0;x<S;x++){int i=id(x,y,z);g[i]=0.5*f[i]+(f[id(x+1,y,z)]+f[id(x-1,y,z)]+f[id(x,y+1,z)]+f[id(x,y-1,z)]+f[id(x,y,z+1)]+f[id(x,y,z-1)])/12.0;}return g;}
void writeword(std::ostream& out,U w){for(int j=0;j<8;j++)out.put(char((w>>(8*j))&255));}
int main(){static_assert(sizeof(double)==8);auto start=std::chrono::steady_clock::now();std::mt19937_64 rng(20261214);for(int i=0;i<10000;i++){std::array<U,3> p{rng()%N,rng()%N,rng()%N};req(unmorton(morton(p))==p,"Morton roundtrip");}std::array<U,3> edge{N-1,N-1,N-1};req(unmorton(morton(edge))==edge,"edge");for(int i=0;i<256;i++){Tile t{};for(auto& w:t)w=rng();req(dec(enc(t))==t,"arbitrary binary roundtrip");}
Field state{};state[id(8,16,16)]=1;state[id(23,16,16)]=0.8;state[id(16,8,23)]=0.6;state[id(16,23,8)]=0.4;const double mass0=2.8;
std::ofstream raw("states.raw",std::ios::binary),code("encoded_final.bin",std::ios::binary),csv("trace.csv");req(raw&&code&&csv,"output open");csv<<"frame,step,mass,peak,residual,gradient_rms,laplacian_rms,committed\n"<<std::setprecision(17);int rejects=0;
for(int f=0;f<F;f++){Field candidate=state;for(int s=0;s<(f?STRIDE:0);s++)candidate=step(candidate);auto encoded=encode(candidate);auto recovered=decode(encoded);req(exact(recovered,candidate),"candidate bit exact");if(f%10==0){auto fault=encoded;fault[0][0]^=1;req(!exact(decode(fault),candidate),"fault rejection");++rejects;}double mass=0,peak=0,r=0,g=0,l=0;for(int z=0;z<S;z++)for(int y=0;y<S;y++)for(int x=0;x<S;x++){int i=id(x,y,z);double a=recovered[i];req(std::isfinite(a)&&a>=0,"finite positive");mass+=a;peak=std::max(peak,a);r+=(a-state[i])*(a-state[i]);double dx=recovered[id(x+1,y,z)]-a,dy=recovered[id(x,y+1,z)]-a,dz=recovered[id(x,y,z+1)]-a;g+=dx*dx+dy*dy+dz*dz;double lap=recovered[id(x+1,y,z)]+recovered[id(x-1,y,z)]+recovered[id(x,y+1,z)]+recovered[id(x,y-1,z)]+recovered[id(x,y,z+1)]+recovered[id(x,y,z-1)]-6*a;l+=lap*lap;}
req(std::abs(mass-mass0)<1e-11,"mass conservation");state=recovered;for(double a:state)writeword(raw,bits(a));csv<<f<<','<<f*STRIDE<<','<<mass<<','<<peak<<','<<std::sqrt(r)<<','<<std::sqrt(g/V)<<','<<std::sqrt(l/V)<<",1\n";if(f==F-1)for(auto& t:encoded)for(U w:t)writeword(code,w);}
raw.close();code.close();csv.close();req(raw&&code&&csv,"output write");std::cout<<"PASS address_roundtrips=10001 random_tile_tests=256 frames="<<F<<" iterations="<<(F-1)*STRIDE<<" voxel_updates="<<U(F-1)*STRIDE*V<<" snapshot_voxel_roundtrips="<<U(F)*V<<" fault_rejections="<<rejects<<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';}
