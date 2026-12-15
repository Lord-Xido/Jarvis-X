// Integer orthographic sphere renderer; no floating-point math or libm dependency.
#include <cstdint>
#include <algorithm>
static uint32_t root(uint64_t v){uint64_t r=0,b=1ULL<<62;while(b>v)b>>=2;while(b){if(v>=r+b){v-=r+b;r=(r>>1)+b;}else r>>=1;b>>=2;}return uint32_t(r);}
extern "C" void render(uint8_t* out,int w,int h,int x0,int y0,int dx,int dy,int f){
 const int phase=(f%80+80)%80, swing=phase<40?phase:80-phase;
 const int cx[3]={22000+200*swing,40000,61000-100*swing},cy[3]={36000,30000+80*swing,42000},cz[3]={18000,25000,16000},r[3]={12000,14500,11500};
 const int rgb[3][3]={{35,193,230},{156,75,240},{242,133,38}};
 for(int j=0;j<h;++j)for(int i=0;i<w;++i){int x=x0+i*dx,y=y0+j*dy;int best=100000,hit=-1,shade=0;
 for(int k=0;k<3;++k){int a=x-cx[k],b=y-cy[k];int64_t q=int64_t(r[k])*r[k]-int64_t(a)*a-int64_t(b)*b;if(q<0)continue;int nz=root(q),depth=cz[k]-nz;if(depth<best){best=depth;hit=k;shade=std::clamp(90+(nz*125-a*35-b*45)/r[k],40,255);}}
 auto* p=out+4*(size_t(j)*w+i);if(hit>=0){for(int k=0;k<3;++k)p[k]=uint8_t(rgb[hit][k]*shade/255);}else{int g=(y>48000 && ((x%4000)<100 || (y%4000)<100))?35:0;p[0]=uint8_t(8+y/5000+g/3);p[1]=uint8_t(16+y/3500+g);p[2]=uint8_t(32+y/2500+g);}p[3]=255;}
}
