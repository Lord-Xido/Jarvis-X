// JARVIS-X Omega3: deterministic 3D procedural RGB frame stream.
// Build: g++ -std=c++17 -O2 -Wall -Wextra tools/hour_video.cpp -o hour_video
// Preview: ./hour_video --frames 120 | ffmpeg -y -f rawvideo -pixel_format rgb24 -video_size 320x180 -framerate 60 -i pipe:0 -c:v libx264 -pix_fmt yuv420p preview.mp4
// Full hour (216000 individually evaluated frames):
// ./hour_video --frames 216000 | ffmpeg -y -f rawvideo -pixel_format rgb24 -video_size 320x180 -framerate 60 -i pipe:0 -c:v libx264 -pix_fmt yuv420p hour.mp4
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>
using Byte = std::uint8_t;
constexpr int W=320,H=180,FPS=60;
constexpr double PI=3.14159265358979323846;
struct Vec3 {double x,y,z;};
Vec3 rotate(Vec3 p,double a) {
  return {std::cos(a)*p.x+std::sin(a)*p.z,p.y,-std::sin(a)*p.x+std::cos(a)*p.z};
}
void pixel(std::vector<Byte>& rgb,int x,int y,Byte r,Byte g,Byte b) {
  if(x<0||x>=W||y<0||y>=H)return;
  const auto k=3u*(static_cast<std::size_t>(y)*W+x);
  rgb[k]=r;rgb[k+1]=g;rgb[k+2]=b;
}
void line(std::vector<Byte>& rgb,int x0,int y0,int x1,int y1) {
  const int dx=std::abs(x1-x0),sx=x0<x1?1:-1;
  const int dy=-std::abs(y1-y0),sy=y0<y1?1:-1;
  int err=dx+dy;
  for(;;) {
    pixel(rgb,x0,y0,50,210,255);
    if(x0==x1&&y0==y1)break;
    const int e=2*err;
    if(e>=dy){err+=dy;x0+=sx;}
    if(e<=dx){err+=dx;y0+=sy;}
  }
}
std::vector<Byte> encode(const std::vector<Byte>& src) {
  std::vector<Byte> out;out.reserve(src.size()*2);
  for(std::size_t i=0;i<src.size();) {
    std::size_t run=1;
    while(i+run<src.size()&&run<255&&src[i+run]==src[i])++run;
    out.push_back(static_cast<Byte>(run));out.push_back(src[i]);i+=run;
  }
  return out;
}
std::vector<Byte> decode(const std::vector<Byte>& src,std::size_t limit) {
  if(src.size()%2)throw std::runtime_error("truncated RLE");
  std::vector<Byte> out;out.reserve(limit);
  for(std::size_t i=0;i<src.size();i+=2) {
    const auto n=src[i];
    if(!n||n>limit-out.size())throw std::runtime_error("invalid RLE run");
    out.insert(out.end(),n,src[i+1]);
  }
  if(out.size()!=limit)throw std::runtime_error("wrong decoded size");
  return out;
}
int main(int argc,char**argv) {
  try {
    std::uint64_t frames=120;
    if(argc==3&&std::string(argv[1])=="--frames") {
      const std::string arg=argv[2];
      if(arg.empty()||arg.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid frame count");
      frames=std::stoull(arg);
    } else if(argc!=1)throw std::runtime_error("usage: hour_video [--frames N]");
    if(frames==0||frames>216000)throw std::runtime_error("frames must be 1..216000");
    const Vec3 vertices[8]={{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}};
    const int edges[12][2]={{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
    for(std::uint64_t n=0;n<frames;++n) {
      std::vector<Byte> rgb(static_cast<std::size_t>(W)*H*3,0);
      int sx[8],sy[8];
      const double t=static_cast<double>(n)/FPS;
      for(int k=0;k<8;++k) {
        Vec3 p=rotate(vertices[k],t*0.45);
        const double z=p.z+4.5;
        sx[k]=static_cast<int>(std::lround(W/2+85*p.x/z));
        sy[k]=static_cast<int>(std::lround(H/2-85*p.y/z));
      }
      for(const auto& e:edges)line(rgb,sx[e[0]],sy[e[0]],sx[e[1]],sy[e[1]]);
      const auto packed=encode(rgb);
      if(decode(packed,rgb.size())!=rgb)throw std::runtime_error("frame roundtrip mismatch");
      std::cout.write(reinterpret_cast<const char*>(rgb.data()),static_cast<std::streamsize>(rgb.size()));
      if(!std::cout)throw std::runtime_error("stdout write failed");
    }
    std::cerr<<"verified_frames="<<frames<<" fps="<<FPS<<"\n";
  }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}
