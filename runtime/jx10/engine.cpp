#include <array>
#include <vector>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <cmath>
using namespace std;
constexpr int N=4,S=4096,W=6400,H=4200,T=1000;
using B=uint8_t; using V=vector<B>; using P=array<uint32_t,6>; using A=array<uint32_t,3>;
A encode(P p){A a{};for(int d=0;d<3;d++){uint32_t x=(p[d]<<16)|p[d+3];for(int b=0;b<32;b++){int k=3*b+d;a[k/32]|=((x>>b)&1u)<<(k%32);}}return a;}
P decode(A a){P p{};for(int d=0;d<3;d++){uint32_t x=0;for(int b=0;b<32;b++){int k=3*b+d;x|=((a[k/32]>>(k%32))&1u)<<b;}p[d]=x>>16;p[d+3]=x&65535;}return p;}
void check(bool x){if(!x)throw runtime_error("verification failure");}
int main(){V x(S),target(S),y(S),best(S),initial; vector<array<int,12>> nb(S); uint32_t rng=12345;for(int i=0;i<S;i++){P p{};int stride=1;for(int d=0;d<6;d++){int c=i/stride%N;p[d]=c;nb[i][2*d]=i+(c==N-1?1-N:1)*stride;nb[i][2*d+1]=i+(c==0?N-1:-1)*stride;stride*=N;}check(decode(encode(p))==p);target[i]=B(30+20*p[0]+15*p[1]+10*p[2]+8*p[3]+5*p[4]+3*p[5]);rng=rng*1664525u+1013904223u;x[i]=rng>>24;}initial=x;auto cost=[&](const V& v){uint64_t s=0;for(int i=0;i<S;i++){int e=int(v[i])-target[i];s+=e*e;}return s;};auto start=cost(x),j=start;ofstream hist("residuals.bin",ios::binary),trace("trace.csv");trace<<"epoch,objective,accepted\n";int commits=0;for(int t=0;t<T;t++){auto bj=j;best=x;for(int w:{1,4,16}){
#pragma omp parallel for
for(int i=0;i<S;i++){int sum=0;for(int q:nb[i])sum+=int(x[q])-target[q];int e=int(x[i])-target[i];int v=int(target[i])+(w*e+sum)/(w+12);y[i]=clamp(v,0,255);}auto c=cost(y);if(c<bj){bj=c;best=y;}}
V r(S);for(int i=0;i<S;i++){r[i]=x[i]^best[i];check((best[i]^r[i])==x[i]);}hist.write((char*)r.data(),S);commits+=bj<j;trace<<t+1<<','<<bj<<','<<(bj<j)<<'\n';x.swap(best);j=bj;}hist.close();V back=x,r(S);ifstream in("residuals.bin",ios::binary);for(int t=T-1;t>=0;t--){in.seekg(t*S);in.read((char*)r.data(),S);check(bool(in));for(int i=0;i<S;i++)back[i]^=r[i];}check(back==initial);ofstream raw("frame.rgb",ios::binary);V row(W*3);for(int py=0;py<H;py++){for(int px=0;px<W;px++){double u=(px-W/2.)/(H/2.),v=(py-H/2.)/(H/2.);double rr=u*u+v*v;int k=3*px;row[k]=8;row[k+1]=15;row[k+2]=24;if(rr<0.85){double z=sqrt(0.85-rr);int a=clamp(int((u+1)*2),0,3),b=clamp(int((v+1)*2),0,3),c=clamp(int(z*4),0,3);int d=clamp(int((atan2(v,u)+3.141593)*4/6.283186),0,3);int i=a+4*b+16*c+64*d+256*((px/80)%4)+1024*((py/80)%4);double light=.25+.75*max(0.,(-u-v+z)/1.732);row[k]=B(x[i]*light);row[k+1]=B(min(255,int(x[i])+45)*light);row[k+2]=B(240*light);}}raw.write((char*)row.data(),row.size());}cout<<"initial="<<start<<" final="<<j<<" commits="<<commits<<" candidates="<<3LL*T*S<<" residual_checks="<<T*S<<" reverse=PASS\n";}
