#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>
using U=uint64_t; using I=uint32_t;
constexpr U DIM=1000, TOTAL=DIM*DIM*DIM, A=387420489, B=2654435761ULL%TOTAL, INV=513180409;
constexpr U STEPS=1000000;
constexpr U MIN_GAP=180409000;
static_assert((A*INV)%TOTAL==1);
struct P {I x,y,z;};
P map(U t,bool raster=false){ U p=raster?t:(t*A+B)%TOTAL; return {I(p%DIM),I(p/DIM%DIM),I(p/(DIM*DIM))}; }
U linear(P p){return p.x+DIM*p.y+DIM*DIM*p.z;}
I key(P p){return p.x|(p.y<<10)|(p.z<<20);}
U inverse(P p,bool raster=false){return raster?linear(p):((linear(p)+TOTAL-B)%TOTAL*INV)%TOTAL;}
std::array<P,6> neighbors(P p){auto [x,y,z]=p;return {{{I((x+1)%DIM),y,z},{I((x+DIM-1)%DIM),y,z},{x,I((y+1)%DIM),z},{x,I((y+DIM-1)%DIM),z},{x,y,I((z+1)%DIM)},{x,y,I((z+DIM-1)%DIM)}}};}
struct ANN {
 float E[256][16]{},W1[64][16]{},W2[32][64]{};
 ANN(){I seed=0x9E3779B9u;auto f=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return float(seed&0xffff)/32768.f-1.f;};for(auto& r:E)for(auto& v:r)v=f();for(auto& r:W1)for(auto& v:r)v=f()*.25f;for(auto& r:W2)for(auto& v:r)v=f()*.25f;}
 static constexpr int idx(int x,int y,int z){return x+4*y+16*z;}
 I infer(I token,float field) const {float pre[64]{},h[64]{},Y[32]{};
 for(int n=0;n<64;n++){float s=.25f*field;for(int j=0;j<16;j++)s+=W1[n][j]*E[token&255][j];pre[n]=s;}
 for(int z=0;z<4;z++)for(int y=0;y<4;y++)for(int x=0;x<4;x++){int n=idx(x,y,z);float c=pre[n];float lap=pre[idx((x+1)&3,y,z)]+pre[idx((x+3)&3,y,z)]+pre[idx(x,(y+1)&3,z)]+pre[idx(x,(y+3)&3,z)]+pre[idx(x,y,(z+1)&3)]+pre[idx(x,y,(z+3)&3)]-6.f*c;h[n]=std::max(0.f,c+.125f*lap);}
 for(int k=0;k<32;k++)for(int n=0;n<64;n++)Y[k]+=W2[k][n]*h[n];return I(std::max_element(Y,Y+32)-Y);}
};
I token(P p,I state){I s=(p.x*73856093u)^(p.y*19349663u)^(p.z*83492791u);return ((s>>16)^s^(state*37u))&255;}
struct Result{std::vector<uint8_t> trace; U checksum=0,active=0,misses=0; double secs=0;};
Result run(const ANN& ann,int mode,bool raster=false){ // mode 0 reference hash; 1 inverse-index field; 2 certified zero-field LUT
 if(mode==2&&(raster||STEPS>MIN_GAP))throw std::runtime_error("zero field not certified");
 Result r;r.trace.reserve(STEPS);I state=0;std::unordered_map<I,float> field;
 auto start=std::chrono::steady_clock::now();if(mode==0)field.reserve(1<<20);
 std::unordered_map<U,I> cache; if(mode==3)cache.reserve(65536);
 std::array<I,256> lut{};if(mode==2)for(I i=0;i<256;i++)lut[i]=ann.infer(i,0.f);
 for(U t=0;t<STEPS;t++){P p=map(t,raster);float nb=0.f;
 if(mode!=2){auto n=neighbors(p);std::array<float,6> v{};for(int j=0;j<6;j++){if(mode==0){auto it=field.find(key(n[j]));if(it!=field.end())v[j]=it->second;}else{U s=inverse(n[j],raster);if(s<t)v[j]=float(r.trace[s])/31.f;}}nb=(v[0]+v[1]+v[2]+v[3]+v[4]+v[5])/6.f;}
 r.active+=nb!=0.f; I in=token(p,state);if(mode==3){I bits;std::memcpy(&bits,&nb,sizeof(bits));U k=(U(bits)<<8)|in;auto it=cache.find(k);if(it==cache.end()){state=ann.infer(in,nb);cache.emplace(k,state);++r.misses;}else state=it->second;}else state=mode==2?lut[in]:ann.infer(in,nb);r.trace.push_back(uint8_t(state));if(mode==0)field[key(p)]=float(state)/31.f;
 r.checksum=(r.checksum*1315423911ULL)^(state+(p.x^p.y^p.z));}
 r.secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();return r;}
void show(const char* name,const Result& r){std::printf("%s: %.6f s | %.0f steps/s | nonzero-neighbor=%llu | checksum=%016llx\n",name,r.secs,STEPS/r.secs,(unsigned long long)r.active,(unsigned long long)r.checksum);}
void verify(const Result& a,const Result& b){if(a.trace!=b.trace||a.checksum!=b.checksum||a.active!=b.active)throw std::runtime_error("trace mismatch");}
int main(){ANN ann;for(U t=0;t<STEPS;t++)if(inverse(map(t))!=t)throw std::runtime_error("inverse mismatch");
 auto a=run(ann,0),b=run(ann,1),c=run(ann,2);show("Original hash field",a);show("Inverse-address field",b);show("Certified zero-field LUT",c);verify(a,b);verify(a,c);std::printf("Permuted trace equality: %llu/%llu; speedup %.2fx (LUT vs hash)\n",(unsigned long long)STEPS,(unsigned long long)STEPS,a.secs/c.secs);
 auto d=run(ann,0,true),e=run(ann,1,true);show("Raster hash field",d);show("Raster inverse-address field",e);verify(d,e);std::printf("Raster trace equality: %llu/%llu; speedup %.2fx (inverse vs hash)\n",(unsigned long long)STEPS,(unsigned long long)STEPS,d.secs/e.secs);
 auto f=run(ann,3,true);show("Raster exact field/token cache",f);verify(d,f);std::printf("Raster cached trace equality: %llu/%llu; cache misses=%llu; speedup %.2fx (cache vs hash)\n",(unsigned long long)STEPS,(unsigned long long)STEPS,(unsigned long long)f.misses,d.secs/f.secs);
}
