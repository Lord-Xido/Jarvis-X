// JARVIS-X 80K^3 sparse synthetic visual intelligence, C++17
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
using U=uint64_t; constexpr int N=80000,T=16,K=4096; constexpr U V=U(N)*N*N;
using P=std::array<int,3>; using Cell=std::array<uint8_t,8>; using Tile=std::array<Cell,K>; using F=std::array<float,4>;
void req(bool x,const char* m){if(!x)throw std::runtime_error(m);}
bool valid(P p){return std::all_of(p.begin(),p.end(),[](int a){return a>=0&&a<N;});}
U addr(P p){req(valid(p),"coordinate out of range");return (U(p[2])*N+p[1])*N+p[0];}
P inv(U a){req(a<V,"address out of range");return {int(a%N),int(a/N%N),int(a/N/N)};}
U morton(P p){req(valid(p),"coordinate out of range");U a=0;for(int i=0;i<17;++i)for(int j=0;j<3;++j)a|=U((p[j]>>i)&1)<<(3*i+j);return a;}
P unmorton(U a){req(a<(1ULL<<51),"invalid Morton width");P p{};for(int i=0;i<17;++i)for(int j=0;j<3;++j)p[j]|=int((a>>(3*i+j))&1)<<i;req(valid(p),"invalid Morton coordinate");return p;}
P origin(P p){for(auto &v:p)v=v/T*T;return p;} int local(P p){return (p[2]%T*T+p[1]%T)*T+p[0]%T;}
P point(P o,int i){return {o[0]+i%T,o[1]+i/T%T,o[2]+i/T/T};}
struct Obs{std::array<uint8_t,4> rgba;int label;};
Obs scene(P p){if(!valid(p))return {{0,0,0,0},0};float x=(p[0]-40000)/40000.f,y=(p[1]-40000)/40000.f,z=(p[2]-40000)/40000.f;
 float a=x+.43f,b=y+.08f,c=z+.12f;int cls=0;
 if(a*a+b*b+c*c<.32f*.32f)cls=1;
 if(std::abs(x-.40f)<.24f&&std::abs(y+.04f)<.27f&&std::abs(z-.05f)<.24f)cls=2;
 float d=std::sqrt(x*x+(y-.46f)*(y-.46f))-.23f; if(d*d+(z+.05f)*(z+.05f)<.085f*.085f)cls=3;
 if(!cls){return {{0,0,0,0},0};}constexpr int colors[4][3]={{0,0,0},{220,60,55},{55,220,105},{65,100,235}};Obs o{{0,0,0,255},cls};int jitter=int((U(p[0])*73856093ULL ^ U(p[1])*19349663ULL ^ U(p[2])*83492791ULL)%45)-22;for(int k=0;k<3;++k)o.rgba[k]=uint8_t(std::clamp(colors[cls][k]+jitter,0,255));return o;}
F features(Obs o){F f{};for(int k=0;k<4;++k)f[k]=o.rgba[k]/255.f;return f;}
struct Net{static constexpr int H=12;float a[H][4]{},b[H]{},c[4][H]{},d[4]{};Net(){std::mt19937 g(11);std::uniform_real_distribution<float> u(-.4,.4);for(auto&r:a)for(float&x:r)x=u(g);for(auto&r:c)for(float&x:r)x=u(g);for(float&x:b)x=.1;}
 F forward(F x,std::array<float,H>&h)const{for(int i=0;i<H;++i){float s=b[i];for(int j=0;j<4;++j)s+=a[i][j]*x[j];h[i]=std::max(0.f,s);}F y{};for(int k=0;k<4;++k){y[k]=d[k];for(int i=0;i<H;++i)y[k]+=c[k][i]*h[i];}float m=*std::max_element(y.begin(),y.end()),s=0;for(float&v:y){v=std::exp(v-m);s+=v;}for(float&v:y)v/=s;return y;}
 void train(F x,int label){std::array<float,H>h,dh{};F y=forward(x,h);for(int k=0;k<4;++k){float e=y[k]-(k==label);for(int i=0;i<H;++i){dh[i]+=e*c[k][i];c[k][i]-=.015f*e*h[i];}d[k]-=.015f*e;}for(int i=0;i<H;++i)if(h[i]>0){for(int j=0;j<4;++j)a[i][j]-=.015f*dh[i]*x[j];b[i]-=.015f*dh[i];}}
 F predict(Obs o)const{std::array<float,H>h;return forward(features(o),h);}
};
P randomP(std::mt19937&g){std::uniform_int_distribution<int>u(0,N-1);return {u(g),u(g),u(g)};}
Obs sample(std::mt19937&g,int label){for(;;){auto o=scene(randomP(g));if(o.label==label)return o;}}
int evaluate(const Net&net){std::mt19937 g(112);int ok=0;for(int i=0;i<4000;++i){auto o=sample(g,i%4);auto y=net.predict(o);ok+=std::max_element(y.begin(),y.end())-y.begin()==o.label;}return ok;}
Cell baseline(P p){Cell c{};auto o=scene(p);std::copy(o.rgba.begin(),o.rgba.end(),c.begin());c[4]=255;return c;}
struct World{std::map<U,Tile> tiles;U epoch=0;const Net& net;explicit World(const Net&n):net(n){}
 Cell read(P p)const{if(!valid(p))return baseline(p);auto it=tiles.find(addr(origin(p)));return it==tiles.end()?baseline(p):it->second[local(p)];}
 void activate(P p){req(valid(p),"activation out of bounds");auto o=origin(p);U key=addr(o);if(tiles.count(key))return;req(tiles.size()<1024,"active tile cap");Tile t;for(int i=0;i<K;++i)t[i]=baseline(point(o,i));tiles.emplace(key,std::move(t));}
 Cell infer(P p)const{Cell old=read(p),out=old;Obs ob{{old[0],old[1],old[2],old[3]},0};F pred=net.predict(ob);int sum[4]{};for(int axis=0;axis<3;++axis)for(int s:{-1,1}){auto q=p;q[axis]+=s;auto c=read(q);for(int k=0;k<4;++k)sum[k]+=c[k+4];}for(int k=0;k<4;++k)out[k+4]=uint8_t(std::clamp(int(std::lround(.50f*old[k+4]+.40f*255*pred[k]+.10f*sum[k]/6.f)),0,255));return out;}
 bool tick(bool inject=false){auto staged=tiles,residual=tiles;for(auto& [a,t]:staged){P o=inv(a);for(int i=0;i<K;++i){t[i]=infer(point(o,i));for(int k=0;k<8;++k)residual.at(a)[i][k]=tiles.at(a)[i][k]^t[i][k];}}if(inject&&!residual.empty())residual.begin()->second[0][0]^=1;for(const auto&[a,t]:staged)for(int i=0;i<K;++i)for(int k=0;k<8;++k)if((tiles.at(a)[i][k]^residual.at(a)[i][k])!=t[i][k])return false;tiles.swap(staged);++epoch;return true;}
 U digest()const{U h=14695981039346656037ULL;auto mix=[&](uint8_t b){h=(h^b)*1099511628211ULL;};for(auto&[a,t]:tiles){for(int i=0;i<8;++i)mix(uint8_t(a>>(8*i)));for(auto&c:t)for(auto b:c)mix(b);}return h;}
};
void save(const std::string&p,int w,int h,const std::vector<uint8_t>&b,bool raw=false){std::ofstream f(p,std::ios::binary);if(!raw)f<<"P6\n"<<w<<' '<<h<<"\n255\n";f.write((const char*)b.data(),b.size());req(bool(f),"write failure");}
void render(const World&w,int W,int H,int steps,const std::string&prefix){std::vector<uint8_t> rgb(size_t(W)*H*3),sem(rgb.size()),depth(rgb.size());U hits=0,rays=0;constexpr int palette[4][3]={{20,25,35},{240,80,65},{60,235,130},{90,130,255}};
 #pragma omp parallel for reduction(+:hits,rays) schedule(static)
 for(int y=0;y<H;++y)for(int x=0;x<W;++x){size_t idx=(size_t(y)*W+x)*3;int X=int(U(x)*N/W),Y=int(U(H-1-y)*N/H);int step=0;for(;step<steps;++step){int Z=int(U(step)*(N-1)/(steps-1));P p{X,Y,Z};auto o=scene(p);++rays;if(!o.rgba[3])continue;auto c=w.read(p);auto it=w.tiles.find(addr(origin(p)));F pred=w.net.predict({{c[0],c[1],c[2],c[3]},0});int cls=it==w.tiles.end()?int(std::max_element(pred.begin(),pred.end())-pred.begin()):int(std::max_element(c.begin()+4,c.end())-(c.begin()+4));float shade=.55f+.45f*(1.f-float(Z)/N);for(int k=0;k<3;++k){rgb[idx+k]=uint8_t(c[k]*shade);sem[idx+k]=palette[cls][k];depth[idx+k]=uint8_t(255-220.f*Z/N);}++hits;break;}if(step==steps){rgb[idx]=12;rgb[idx+1]=20;rgb[idx+2]=32;for(int k=0;k<3;++k)sem[idx+k]=palette[0][k];}}
 save(prefix+".ppm",W,H,rgb);save(prefix+"_semantic.ppm",W,H,sem);save(prefix+"_depth.ppm",W,H,depth);save(prefix+".rgb",W,H,rgb,true);std::cout<<"projection="<<W<<'x'<<H<<" ray_samples="<<rays<<" surface_hits="<<hits<<"\n";}
int main(int argc,char**argv){try{int W=640,H=360,steps=160,ticks=8;std::string prefix="view";bool query=false;P qp{};std::vector<P> extra;for(int i=1;i<argc;++i){std::string a=argv[i];auto v=[&](){req(++i<argc,"missing argument");return std::string(argv[i]);};if(a=="--width")W=std::stoi(v());else if(a=="--height")H=std::stoi(v());else if(a=="--steps")steps=std::stoi(v());else if(a=="--ticks")ticks=std::stoi(v());else if(a=="--out")prefix=v();else if(a=="--activate"){P p{};for(int&n:p)n=std::stoi(v());extra.push_back(p);}else if(a=="--query"){query=true;for(int&n:qp)n=std::stoi(v());}else throw std::runtime_error("unknown argument");}req(W>0&&H>0&&U(W)*H<=9000000&&steps>=2&&steps<=2048&&ticks>=1&&ticks<=10000,"invalid bounds");
 auto start=std::chrono::steady_clock::now();std::mt19937 g(51);for(int i=0;i<100000;++i){P p=randomP(g);req(inv(addr(p))==p&&unmorton(morton(p))==p,"address test");}for(P p: {P{0,0,0},P{N-1,N-1,N-1},P{N-1,0,N-1}})req(inv(addr(p))==p&&unmorton(morton(p))==p,"edge test");std::cout<<"PASS address_roundtrips=100003 each linear_and_morton; logical_voxels="<<V<<"\n";
 Net n;int before=evaluate(n);std::mt19937 tr(88);for(int i=0;i<12000;++i){auto o=sample(tr,i%4);n.train(features(o),o.label);}int after=evaluate(n);req(after>3800,"synthetic classifier below threshold");std::cout<<"training_steps=12000 heldout_before="<<before<<"/4000 after="<<after<<"/4000\n";
 World w(n);for(P p:{P{0,0,0},P{79999,79999,79999},P{22800,36800,22400},P{22816,36800,22400},P{56000,38400,32400},P{40000,58400,34600},P{40016,58400,34600},P{40000,40000,40000}})w.activate(p);for(P p:extra)w.activate(p);auto d=w.digest();req(!w.tick(true)&&w.digest()==d&&w.epoch==0,"rollback test");World w2=w;req(w.tick()&&w2.tick()&&w.digest()==w2.digest(),"determinism test");for(int i=1;i<ticks;++i)req(w.tick(),"tick failed");std::cout<<"PASS rollback determinism active_tiles="<<w.tiles.size()<<" active_voxels="<<w.tiles.size()*K<<" committed_ticks="<<w.epoch<<" voxel_updates="<<w.epoch*w.tiles.size()*K<<" payload_bytes="<<w.tiles.size()*sizeof(Tile)<<" digest="<<std::hex<<w.digest()<<std::dec<<"\n";
 if(query){req(valid(qp),"query out of bounds");auto c=w.read(qp);auto p=n.predict({{c[0],c[1],c[2],c[3]},0});std::cout<<"query_linear="<<addr(qp)<<" morton="<<morton(qp)<<" predicted_class="<<std::max_element(p.begin(),p.end())-p.begin()<<"\n";}
 auto renderstart=std::chrono::steady_clock::now();render(w,W,H,steps,prefix);std::cout<<"render_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-renderstart).count()<<" total_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
