#include <cmath>
#include <cstdint>
#include <algorithm>
struct V{double x,y,z; V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};} V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};} V operator*(double s)const{return{x*s,y*s,z*s};}};
double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;} V norm(V a){return a*(1/std::sqrt(dot(a,a)));} double cl(double a){return std::clamp(a,0.,1.);} V mix(V a,V b,double s){return a*(1-s)+b*s;}
extern "C" void render(uint8_t* out,int w,int h,int x0,int y0,int dx,int dy,int f){
 double t=f*6.28318530718/80.; V eye{0,2.05,-6.5},light=norm({-.7+.3*std::sin(t),1,-.5}); V c[3]={{-1.65+.28*std::sin(t),0,2.5},{0,.28+.15*std::cos(t),3.4},{1.65,.02,2.5+.45*std::sin(t)}}; V col[3]={{.07,.75,.92},{.62,.27,.98},{.98,.49,.13}}; double rad[3]={.93,1.08,.89};
 for(int j=0;j<h;j++)for(int i=0;i<w;i++){double u=(x0+i*dx+.5)/80000.,v=(y0+j*dy+.5)/80000.; V d=norm({(u-.5)*2.05,(.5-v)*2.05-.25,1.65}); V rgb=mix({.045,.12,.22},{.015,.026,.072},cl(d.y*2+.45));double best=1e8;int hit=-1;
 if(d.y<0){double s=(-1-eye.y)/d.y;if(s>0){best=s;hit=3;}} for(int k=0;k<3;k++){V o=eye-c[k];double b=dot(o,d),q=b*b-dot(o,o)+rad[k]*rad[k];if(q>=0){double s=-b-std::sqrt(q);if(s>0&&s<best){best=s;hit=k;}}}
 if(hit==3){V p=eye+d*best;double gx=std::abs(p.x-std::round(p.x)),gz=std::abs(p.z-std::round(p.z));double grid=std::exp(-std::min(gx,gz)*65),fog=std::exp(-best*.055);double sh=1;for(int k=0;k<3;k++){double a=p.x-c[k].x+.25,b=p.z-c[k].z+.3;sh*=1-.55*std::exp(-(a*a+b*b)*1.6);}rgb=mix(rgb,(V{.04,.08,.14}+V{.02,.35,.48}*grid)*sh,fog);}
 else if(hit>=0){V p=eye+d*best,n=norm(p-c[hit]);double lam=std::max(0.,dot(n,light)),rim=std::pow(1-cl(dot(n,d*(-1))),3);V refl=n*(2*dot(n,light))-light;double spec=std::pow(std::max(0.,dot(refl,d*(-1))),40);rgb=col[hit]*((.2+.8*lam)*(.9+.1*std::cos(18*p.y+4*p.x+t)))+V{.72,.9,1.}*(spec*.8+rim*.28);}
 int z=4*(j*w+i);out[z]=uint8_t(255*std::sqrt(cl(rgb.x)));out[z+1]=uint8_t(255*std::sqrt(cl(rgb.y)));out[z+2]=uint8_t(255*std::sqrt(cl(rgb.z)));out[z+3]=255;}}
