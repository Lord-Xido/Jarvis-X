#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace jx {
constexpr int I=6,K=12,O=3,Q=1024;
using Bytes=std::vector<uint8_t>; using In=std::array<float,I>; using Out=std::array<float,O>;
struct RNG { uint32_t s; float next(){s^=s<<13;s^=s>>17;s^=s<<5;return float(s>>8)/16777216.f;} };
float triangle(float x){x-=std::floor(x);return 1.f-std::abs(2.f*x-1.f);}
Out target(const In& x){return {0.06f+0.78f*triangle(.75f*x[0]+.25f*x[1]+.65f*x[2])+.13f*x[3],0.06f+.78f*triangle(.15f*x[0]+.85f*x[1]-.5f*x[2])+.13f*x[4],0.06f+.78f*triangle(.65f*x[0]-.65f*x[1]+.45f*x[2]+.3f)+.13f*x[5]};}
struct Model {
 float a[K][I]{},b[K]{},c[O][K]{},d[O]{};
 Model(){RNG r{0x12345678};for(auto& row:a)for(float& v:row)v=(r.next()-.5f)*1.4f;for(auto& row:c)for(float& v:row)v=(r.next()-.5f)*.7f;for(float& v:b)v=.1f;for(float& v:d)v=.4f;}
 Out forward(const In& x,std::array<float,K>& h) const {for(int k=0;k<K;++k){float v=b[k];for(int i=0;i<I;++i)v+=a[k][i]*x[i];h[k]=std::max(0.f,v);}Out y{};for(int o=0;o<O;++o){y[o]=d[o];for(int k=0;k<K;++k)y[o]+=c[o][k]*h[k];}return y;}
 double mse() const {RNG r{0xACE12345};double e=0;for(int n=0;n<4096;++n){In x;for(auto& v:x)v=r.next();std::array<float,K> h;auto y=forward(x,h), t=target(x);for(int o=0;o<O;++o)e+=(y[o]-t[o])*(y[o]-t[o]);}return e/(4096*O);}
 void train(int steps){RNG r{0xA341316C};for(int n=0;n<steps;++n){In x;for(auto& v:x)v=r.next();auto t=target(x);std::array<float,K> h,dh{};auto y=forward(x,h);float lr=.018f/(1.f+float(n)/60000.f);for(int o=0;o<O;++o){float e=y[o]-t[o];for(int k=0;k<K;++k)dh[k]+=e*c[o][k];for(int k=0;k<K;++k)c[o][k]-=lr*e*h[k];d[o]-=lr*e;}for(int k=0;k<K;++k)if(h[k]>0){for(int i=0;i<I;++i)a[k][i]-=lr*dh[k]*x[i];b[k]-=lr*dh[k];}}}
};
struct Fixed {
 int a[K][I],b[K],c[O][K],d[O];
 static int quant(float v){if(!std::isfinite(v)||std::abs(v)>16.f)throw std::runtime_error("weight outside verified range");return int(std::lround(v*Q));}
 explicit Fixed(const Model& m){for(int k=0;k<K;++k){b[k]=quant(m.b[k]);for(int i=0;i<I;++i)a[k][i]=quant(m.a[k][i]);}for(int o=0;o<O;++o){d[o]=quant(m.d[o]);for(int k=0;k<K;++k)c[o][k]=quant(m.c[o][k]);}}
 void output(const int* h,uint8_t* out)const{for(int o=0;o<O;++o){int s=d[o]*Q;for(int k=0;k<K;++k)s+=c[o][k]*h[k];int v=std::clamp(s/Q,0,Q);out[o]=uint8_t((v*255+Q/2)/Q);}}
 void eval(const int* x,uint8_t* out) const {int h[K];for(int k=0;k<K;++k){int s=b[k]*Q;for(int i=0;i<I;++i)s+=a[k][i]*x[i];h[k]=std::clamp(s/Q,0,4*Q);}output(h,out);}
 void eval_panel(const int* xx,const int* yy,const uint8_t* prev,uint8_t* out)const{int h[K];const int r=prev[0]*Q/255,g=prev[1]*Q/255,bl=prev[2]*Q/255;for(int k=0;k<K;++k){int s=xx[k]+yy[k]+a[k][3]*r+a[k][4]*g+a[k][5]*bl;h[k]=std::clamp(s/Q,0,4*Q);}output(h,out);}
 double mse()const{RNG r{0xACE12345};double e=0;for(int n=0;n<4096;++n){In x;int q[I];for(int i=0;i<I;++i){x[i]=r.next();q[i]=int(std::lround(x[i]*Q));}uint8_t y[O];eval(q,y);auto t=target(x);for(int o=0;o<O;++o){double a=double(y[o])/255-t[o];e+=a*a;}}return e/(4096*O);}
};
uint64_t hash(const Bytes& b){uint64_t h=14695981039346656037ULL;for(auto v:b){h^=v;h*=1099511628211ULL;}return h;}
}
