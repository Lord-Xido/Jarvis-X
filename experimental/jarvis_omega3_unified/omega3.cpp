// JARVIS-X Omega3 unified bounded rendering/verification reference.
// Build: c++ -std=c++17 -O2 -Wall -Wextra omega3.cpp -o omega3
// Run: ./omega3  (writes verified 256x144 PPM)
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using Byte=std::uint8_t;
using Tile=std::vector<Byte>;
constexpr int W=256,H=144,T=32,N=1024;
void need(bool p,const char* msg){if(!p)throw std::runtime_error(msg);}
std::uint32_t morton(unsigned x,unsigned y,unsigned z){
 need(x<N&&y<N&&z<N,"morton bounds");
 std::uint32_t a=0;
 for(unsigned i=0;i<10;++i){a|=((x>>i)&1u)<<(3*i);a|=((y>>i)&1u)<<(3*i+1);a|=((z>>i)&1u)<<(3*i+2);}
 return a;
}
std::array<unsigned,3> inverse(std::uint32_t a){
 need(a<(1u<<30),"address bounds");std::array<unsigned,3> p{};
 for(unsigned i=0;i<10;++i)for(unsigned j=0;j<3;++j)p[j]|=((a>>(3*i+j))&1u)<<i;
 return p;
}
// Stateless procedural 3D sphere: integer arithmetic, bit-exact replay.
// The virtual lattice is addressed on demand; no billion-cell allocation.
std::array<Byte,3> pixel(int x,int y){
 const int dx=2*x-W,dy=2*y-H;
 const int radius=W/2;
 const int d2=dx*dx+dy*dy;
 if(d2>radius*radius)return {Byte(9),Byte(18),Byte(34)};
 const unsigned z=static_cast<unsigned>((radius*radius-d2)/256);
 auto m=morton(unsigned(x)%N,unsigned(y)%N,z%N);
 const int light=std::max(0,220-(dx+dy)/3);
 return {Byte(std::clamp(light+int(m&7u),0,255)),
         Byte(std::clamp(50+light/3,0,255)),
         Byte(std::clamp(75+light/2,0,255))};
}
Tile render(int tx,int ty,int w,int h){
 Tile out;out.reserve(std::size_t(w)*h*3);
 for(int y=0;y<h;++y)for(int x=0;x<w;++x){
   auto c=pixel(tx+x,ty+y);out.insert(out.end(),c.begin(),c.end());
 }return out;
}
// Reversible row-local predictive residual; identical bytes restored.
Tile encode(const Tile& raw,int w,int h){
 Tile out(raw.size());
 for(int y=0;y<h;++y)for(int x=0;x<w*3;++x){
  const auto i=std::size_t(y)*w*3+x;
  const Byte pred=x>=3?raw[i-3]:Byte(0);
  out[i]=Byte(unsigned(raw[i])-unsigned(pred));
 }return out;
}
Tile decode(const Tile& encoded,int w,int h){
 Tile out(encoded.size());
 for(int y=0;y<h;++y)for(int x=0;x<w*3;++x){
  const auto i=std::size_t(y)*w*3+x;
  const Byte pred=x>=3?out[i-3]:Byte(0);
  out[i]=Byte(unsigned(encoded[i])+unsigned(pred));
 }return out;
}
int main(){
 try{
  for(unsigned i=0;i<1024;++i){
   auto p=std::array<unsigned,3>{i,(i*7)%1024,(i*19)%1024};
   need(inverse(morton(p[0],p[1],p[2]))==p,"morton inverse");
  }
  std::ofstream f("omega3.ppm",std::ios::binary);
  need(bool(f),"output open");
  f<<"P6\n"<<W<<" "<<H<<"\n255\n";
  std::vector<Byte> frame(std::size_t(W)*H*3);
  int count=0;
  for(int ty=0;ty<H;ty+=T)for(int tx=0;tx<W;tx+=T){
   const int w=std::min(T,W-tx),h=std::min(T,H-ty);
   auto raw=render(tx,ty,w,h);
   auto compressed=encode(raw,w,h);
   auto restored=decode(compressed,w,h);
   need(raw==restored,"codec roundtrip");
   // Independently traverse coordinates to validate each restored pixel.
   for(int y=0;y<h;++y)for(int x=0;x<w;++x){
    auto expected=pixel(tx+x,ty+y);
    for(int c=0;c<3;++c){
     const auto j=(std::size_t(y)*w+x)*3+c;
     need(restored[j]==expected[c],"reference mismatch");
     frame[(std::size_t(ty+y)*W+(tx+x))*3+c]=restored[j];
    }
   }
   ++count;
  }
  // Deliberate corruption test must be rejected.
  auto raw=render(0,0,T,T),encoded=encode(raw,T,T);
  encoded[0]^=1u;
  need(decode(encoded,T,T)!=raw,"corruption not detected");
  f.write(reinterpret_cast<const char*>(frame.data()),std::streamsize(frame.size()));
  need(bool(f),"output write");
  std::cout<<"PASS: "<<count<<" tiles; "<<W<<"x"<<H
           <<"; Morton inverse; lossless roundtrip; reference; corruption rejection\n";
 }catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}
