// JARVIS-X 3D geometry companion (C++17). Independent reversible-address checks.
// Build: c++ -std=c++17 -O2 -Wall -Wextra -pedantic tests/geometry/geometry_1000.cpp -o geometry_1000
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
namespace jxgeom {
constexpr uint64_t VX=8192,VY=8192,VZ=16384,BX=128,BY=128,BZ=64;
constexpr uint64_t GX=VX/BX,GY=VY/BY,GZ=VZ/BZ,BLOCK=BX*BY*BZ,NTILES=GX*GY*GZ;
struct Point {uint64_t x,y,z;};
uint64_t linear(Point p){if(p.x>=VX||p.y>=VY||p.z>=VZ)throw std::out_of_range("voxel");return p.x+VX*(p.y+VY*p.z);}
Point unlinear(uint64_t i){if(i>=VX*VY*VZ)throw std::out_of_range("index");return {i%VX,(i/VX)%VY,i/(VX*VY)};}
uint64_t tile_id(Point p){if(p.x>=GX||p.y>=GY||p.z>=GZ)throw std::out_of_range("tile");return p.x+GX*(p.y+GY*p.z);}
Point tile_point(uint64_t i){if(i>=NTILES)throw std::out_of_range("tile id");return {i%GX,(i/GX)%GY,i/(GX*GY)};}
uint64_t local_offset(Point p){if(p.x>=BX||p.y>=BY||p.z>=BZ)throw std::out_of_range("local");return p.x+BX*(p.y+BY*p.z);}
Point local_point(uint64_t i){if(i>=BLOCK)throw std::out_of_range("offset");return {i%BX,(i/BX)%BY,i/(BX*BY)};}
Point global(Point t,Point p){return {t.x*BX+p.x,t.y*BY+p.y,t.z*BZ+p.z};}
}
int main(){using namespace jxgeom;uint64_t checks=0;
 for(uint64_t t=0;t<1000;t++){Point q=tile_point(t);if(tile_id(q)!=t)return 1;
  for(uint64_t k:std::array<uint64_t,8>{0,1,127,128,16383,16384,524288,1048575}){
   Point p=global(q,local_point(k));
   if(p.x>=VX||p.y>=VY||p.z>=VZ)return 2;
   if(linear(unlinear(linear(p)))!=linear(p))return 3;
   if(local_offset(local_point(k))!=k)return 4;
   ++checks;
  }
 }
 std::cout<<"PASS "<<checks<<" reversible coordinate checks; virtual bytes="<<(VX*VY*VZ)<<"\n";
}
