// JARVIS-X Omega3: bounded sparse 3D inward verification demonstrator.
// C++17. Not a trained transformer and not a 1000x speedup claim.
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using Vec=std::array<double,4>;
constexpr std::uint64_t N=1000, TOTAL=N*N*N;
std::uint64_t address(std::uint64_t x,std::uint64_t y,std::uint64_t z){
  if(x>=N||y>=N||z>=N) throw std::out_of_range("coordinate");
  return x+N*y+N*N*z;
}
std::array<std::uint64_t,3> inverse(std::uint64_t id){
  if(id>=TOTAL) throw std::out_of_range("address");
  return {id%N,(id/N)%N,id/(N*N)};
}
Vec encode(const Vec& x){ return {x[0]+x[1],x[1]-x[2],x[2]+x[3],x[3]-x[0]}; }
Vec decode_approx(const Vec& z){ return {z[0]*0.5,z[1]*0.5,z[2]*0.5,z[3]*0.5}; }
bool same(const Vec& a,const Vec& b){for(int k=0;k<4;++k)if(a[k]!=b[k])return false;return true;}
struct Cell {std::uint64_t id; Vec input,latent,approx,residual;};
Cell make_cell(std::uint64_t id){
  auto p=inverse(id);
  Vec x={double(p[0]),double(p[1]),double(p[2]),double((p[0]+p[1]+p[2])%17)};
  Vec z=encode(x),a=decode_approx(z),r{};
  for(int k=0;k<4;++k)r[k]=x[k]-a[k];
  return {id,x,z,a,r};
}
bool verify(const Cell& c){
  if(address(inverse(c.id)[0],inverse(c.id)[1],inverse(c.id)[2])!=c.id)return false;
  if(!same(encode(c.input),c.latent))return false;
  if(!same(decode_approx(c.latent),c.approx))return false;
  Vec reconstructed{};
  for(int k=0;k<4;++k) reconstructed[k]=c.approx[k]+c.residual[k];
  return same(reconstructed,c.input);
}
int main(){
  constexpr int ACTIVE=1000, CYCLES=1000;
  std::vector<Cell> committed; committed.reserve(ACTIVE);
  std::uint64_t checks=0, rollbacks=0;
  for(int i=0;i<ACTIVE;++i){
    auto id=address((i*17)%N,(i*31)%N,(i*47)%N);
    Cell candidate=make_cell(id);
    if(!verify(candidate))return 2;
    committed.push_back(candidate);
  }
  for(int cycle=0;cycle<CYCLES;++cycle)
    for(const auto& c:committed){ if(!verify(c))return 3; ++checks; }
  for(int i=0;i<10;++i){
    Cell corrupted=committed[i]; corrupted.residual[0]+=1.0;
    if(verify(corrupted))return 4;
    ++rollbacks;
  }
  std::cout<<"logical="<<TOTAL<<" active="<<committed.size()
           <<" checks="<<checks<<" detected_faults="<<rollbacks<<" PASS\n";
}
