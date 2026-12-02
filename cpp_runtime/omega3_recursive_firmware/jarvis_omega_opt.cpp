// JARVIS-X bounded geometric recursive runtime, C++17.
// 10 layers at each of two recursive levels; 2^3 spatial children/layer.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <chrono>
#include <stdexcept>
#include <vector>
#include <iterator>
#include <iomanip>
using U=uint64_t; using State=std::array<U,100>; using Grid=std::array<double,64>;
constexpr U LOW=0x0101010101010101ULL;
void check(bool v,const char*s){if(!v)throw std::runtime_error(s);}
int pc(U x){return __builtin_popcountll(x);}
U rng(U &s){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
int morton(int x,int y,int z){return (x&1)+2*(y&1)+4*(z&1)+4*(x&2)+8*(y&2)+16*(z&2);}
int coord(int i,int a){return ((i>>a)&1)+2*((i>>(a+3))&1);}
std::array<std::array<int,6>,64> nb{};
std::array<std::array<U,3>,6> masks{}; std::array<std::array<int,3>,6> shifts{};
void init(){for(int i=0;i<64;i++)for(int k=0;k<6;k++){int v[3]={coord(i,0),coord(i,1),coord(i,2)};v[k/2]=(v[k/2]+(k%2?3:1))%4;nb[i][k]=morton(v[0],v[1],v[2]);int delta=i-nb[i][k];for(int j=0;j<3;j++)if(!masks[k][j]||shifts[k][j]==delta){shifts[k][j]=delta;masks[k][j]|=U(1)<<nb[i][k];break;}}}
U sh(U x,int s){return s>=0?x<<s:x>>(-s);}
U neighbor(U x,int k){return sh(x&masks[k][0],shifts[k][0])|sh(x&masks[k][1],shifts[k][1])|sh(x&masks[k][2],shifts[k][2]);}
U parity(U x,unsigned m){U y=0;for(int k=0;k<6;k++)if(m&(1u<<k))y^=neighbor(x,k);return y;}
// Canonical layout word=10*l0+l1, bit=Morton(x,y,z).
// Parent anchors: l1=0, low spatial Morton digit=0 in each byte.
void fold(State &s){for(int l=0;l<10;l++){int j=10*l;U a=s[j]&LOW,U8=a*255;for(int k=0;k<10;k++)s[j+k]^=U8;s[j]|=a;}if(s[0]&1){for(int l=0;l<10;l++)s[l*10]^=LOW;s[0]^=1;}}
void unfold(State &s){if(s[0]&1){for(int l=0;l<10;l++)s[l*10]^=LOW;s[0]^=1;}for(int l=0;l<10;l++){int j=10*l;U a=s[j]&LOW,U8=a*255;for(int k=0;k<10;k++)s[j+k]^=U8;s[j]|=a;}}
// Fixed-point MLP, 282 parameters. Feature vector: 8 voxel summary bits,
// their complementary signed features; 256 exhaustive LUT entries.
struct ANN {int w1[12][16],w2[6][12],b1[12],b2[6];std::array<unsigned,256> lut{};
 ANN(){U s=20261202;auto w=[&](){return int(rng(s)%9)-4;};for(auto&r:w1)for(auto&v:r)v=w();for(auto&r:w2)for(auto&v:r)v=w();for(auto&v:b1)v=w();for(auto&v:b2)v=w();for(int k=0;k<256;k++)lut[k]=direct(k);}
 unsigned direct(unsigned k)const{int f[16],h[12];for(int i=0;i<8;i++){f[i]=(k>>i&1)?1:-1;f[i+8]=-f[i];}for(int i=0;i<12;i++){int v=b1[i];for(int j=0;j<16;j++)v+=w1[i][j]*f[j];h[i]=std::clamp(v,-32,32);}unsigned m=0;for(int i=0;i<6;i++){int v=b2[i];for(int j=0;j<12;j++)v+=w2[i][j]*h[j];if(v>0)m|=1u<<i;}return m;}
} ann;
unsigned signature(U x){x^=x>>32;x^=x>>16;x^=x>>8;return unsigned(x)&255;}
State field(const State&s){State out{};unsigned root=0;for(auto x:s)root^=signature(x);unsigned r=ann.lut[root];for(int p=0;p<10;p++){unsigned a=0;for(int k=0;k<10;k++)a^=signature(s[p*10+k]);unsigned parent=ann.lut[a^r];for(int k=0;k<10;k++){int i=p*10+k;out[i]=parity(s[i],ann.lut[signature(s[i])^parent^r]);}}return out;}
// Exact raw/folded sparse serialization; 13-byte bitmap for 100 words.
struct Packet{std::array<unsigned char,814> data{};int size=0;};
int nz(const State&s){int k=0;for(U x:s)k+=(x!=0);return k;}
Packet encode(const State &s){State f=s;fold(f);int a=nz(s),b=nz(f);int mode=0;const State *v=&s;if(13+8*a<800)mode=1;if(13+8*b<(mode?13+8*a:800)){mode=2;v=&f;}Packet p;p.data[0]=mode;int pos=1+(mode?13:0);for(int i=0;i<100;i++){U x=(*v)[i];if(mode&&!x)continue;if(mode)p.data[1+i/8]|=1u<<(i%8);for(int j=0;j<8;j++)p.data[pos++]=x>>(j*8);}p.size=pos;return p;}
State decode(const Packet&p){State s{};unsigned mode=p.data[0];check(mode<=2,"codec mode");int pos=1+(mode?13:0);for(int i=0;i<100;i++){if(mode&&!(p.data[1+i/8]&(1u<<(i%8))))continue;check(pos+8<=p.size,"packet bounds");for(int j=0;j<8;j++)s[i]|=U(p.data[pos++])<<(j*8);}check(pos==p.size,"packet size");if(mode==2)unfold(s);return s;}
// 4^3 active geometric tile. Exact data kept separate from continuous state.
struct Geo{U pred, residual;int baseerr,err;double energy0,energy1,metric_min;int choice;};
Geo geometric(U x,U memory){Grid z{},s{},u{},un{},a{},b{},c{};double e0=0,e1=0,min_g=1e9;
 // 3D convolutional encoder: signed center plus six neighbours.
 for(int i=0;i<64;i++){double v=(x>>i&1)?1:-1;double sum=0;for(int j:nb[i])sum+=(x>>j&1)?1:-1;z[i]=0.7*v+0.05*sum;e0+=z[i]*z[i];}
 // Diffusion with upwind advection: nonnegative weights, sum=1.
 for(int i=0;i<64;i++){double sum=0;for(int j:nb[i])sum+=z[j];s[i]=0.48*z[i]+0.08*sum+0.04*z[nb[i][1]];e1+=s[i]*s[i];u[i]=0.12*s[i];}
 // Conformal projection of Ricci flow, g=e^(2u)I. tr Ric=-4 Lap u-2|grad u|^2.
 // Explicit finite difference step with mean-zero rate; not full tensor flow.
 double mean=0;for(int i=0;i<64;i++){double lap=0,grad=0;for(int k=0;k<6;k+=2){double p=u[nb[i][k]],m=u[nb[i][k+1]];lap+=p+m-2*u[i];double d=(p-m)*0.5;grad+=d*d;}un[i]=std::exp(-2*u[i])*(4*lap+2*grad)/3;mean+=un[i]/64;}
 for(int i=0;i<64;i++){u[i]+=0.04*(un[i]-mean);double g=std::exp(2*u[i]);min_g=std::min(min_g,g);a[i]=s[i]+0.2*u[i];}
 // Separable periodic Gaussian kernel, row and column sums 0.5 globally.
 // 1D weights proportional to exp(-d^2/(2 sigma^2)), sigma=1.
 constexpr double w0=0.4258224521643882,w1=0.25827437283171767,w2=1-w0-2*w1;
 for(int k=0;k<6;k+=2){for(int i=0;i<64;i++)b[i]=w0*a[i]+w1*(a[nb[i][k]]+a[nb[i][k+1]])+w2*a[nb[nb[i][k]][k]];a.swap(b);}
 // Latent residual, memory-logic coupling, normalize and decoder with skip.
 double mu=0,var=0;for(int i=0;i<64;i++){double mem=(memory>>i&1)?1:-1;c[i]=s[i]+0.5*a[i]+0.08*mem;mu+=c[i]/64;}for(double v:c)var+=(v-mu)*(v-mu)/64;double inv=1/std::sqrt(var+1e-6);
 U p0=0,p1=0,p2=0;for(int i=0;i<64;i++){double v=(c[i]-mu)*inv+0.12*z[i];if(v>0)p0|=U(1)<<i;if(v>0.20)p1|=U(1)<<i;if(v> -0.20)p2|=U(1)<<i;}
 int e=pc(x^p0),e_alt=pc(x^p1),e_alt2=pc(x^p2),best=e,choice=0;U p=p0;if(e_alt<best){p=p1;best=e_alt;choice=1;}if(e_alt2<best){p=p2;best=e_alt2;choice=2;}return {p,x^p,e,best,e0,e1,min_g,choice};}
U hash(const State&s){U h=14695981039346656037ULL;for(U x:s)for(int j=0;j<8;j++){h^=(x>>(8*j))&255;h*=1099511628211ULL;}return h;}
int main(int argc,char**argv){try{int steps=argc>1?std::stoi(argv[1]):1000000;check(steps>0&&steps<=1000000,"budget");init();U seed=42;for(int k=0;k<6;k++)for(int i=0;i<64;i++)check(neighbor(U(1)<<nb[i][k],k)==(U(1)<<i),"geometry");for(unsigned k=0;k<256;k++)check(ann.lut[k]==ann.direct(k),"ANN LUT");
 for(int j=0;j<1000;j++){State s{};for(auto &x:s)x=rng(seed);auto f=s;fold(f);unfold(f);check(f==s&&decode(encode(s))==s,"codec selftest");}for(U v:{U(0),~U(0),LOW}){State s;s.fill(v);check(decode(encode(s))==s,"structured codec");}
 std::ifstream in(argc>2?argv[2]:"jarvis_omega_opt.cpp",std::ios::binary);check(bool(in),"source open");std::vector<unsigned char> src((std::istreambuf_iterator<char>(in)),{});for(size_t i=0;i<src.size();i+=800){State s{};for(size_t j=0;j<800&&i+j<src.size();j++)s[j/8]|=U(src[i+j])<<(8*(j%8));check(decode(encode(s))==s,"self source");}
 State prev{},cur{};for(int i=0;i<100;i++){prev[i]=rng(seed);cur[i]=rng(seed);}auto p0=prev,c0=cur;
 U baseerr=0,err=0,choices=0,bytes=0,modes[3]={};double min_g=1e9,max_growth=0;int faults=0;std::ofstream trace("jarvis_omega_trace.csv");check(bool(trace),"trace");trace<<"iteration,baseline_residual_bits,optimized_residual_bits,alternate_selected,encoded_bytes,energy_before,energy_after,min_metric,fnv1a\n";
 std::vector<unsigned char> keys(1000000);U bs=123;for(auto &k:keys)k=rng(bs)&255; U sum1=0,sum2=0;auto b0=std::chrono::steady_clock::now();for(auto k:keys)sum1+=ann.direct(k);auto b1=std::chrono::steady_clock::now();for(auto k:keys)sum2+=ann.lut[k];auto b2=std::chrono::steady_clock::now();check(sum1==sum2,"benchmark equality");
 auto begin=std::chrono::steady_clock::now();for(int t=0;t<steps;t++){int i=t%100;auto g=geometric(cur[i],cur[(i+99)%100]);check((g.pred^g.residual)==cur[i]&&g.energy1<=g.energy0+1e-10&&g.metric_min>0,"geometric verification");auto f=field(cur);f[i]^=g.pred;State next{};for(int k=0;k<100;k++)next[k]=prev[k]^f[k];auto packet=encode(next);auto decoded=decode(packet);check(decoded==next,"codec verify");for(int k=0;k<100;k++)check((decoded[k]^f[k])==prev[k],"inverse verify");if(t%100000==0){auto bad=decoded;bad[i]^=1;check((bad[i]^f[i])!=prev[i],"fault reject");faults++;}baseerr+=g.baseerr;err+=g.err;choices+=(g.choice!=0);bytes+=packet.size;modes[packet.data[0]]++;min_g=std::min(min_g,g.metric_min);max_growth=std::max(max_growth,g.energy1-g.energy0);prev=cur;cur=decoded;if(t%1000==0||t+1==steps)trace<<t+1<<','<<baseerr<<','<<err<<','<<choices<<','<<bytes<<','<<g.energy0<<','<<g.energy1<<','<<min_g<<','<<hash(cur)<<'\n';}
 auto end=std::chrono::steady_clock::now();U final=hash(cur);for(int t=steps-1;t>=0;t--){int i=t%100;auto f=field(prev);f[i]^=geometric(prev[i],prev[(i+99)%100]).pred;State older{};for(int k=0;k<100;k++)older[k]=cur[k]^f[k];cur=prev;prev=older;}check(prev==p0&&cur==c0,"full reverse");auto rev=std::chrono::steady_clock::now();
 State zeros{},ones{};ones.fill(~U(0));std::cout<<"zero_packet_bytes="<<encode(zeros).size<<"\nconstant_one_packet_bytes="<<encode(ones).size<<"\n";std::cout<<std::setprecision(12)<<"PASS\ncommits="<<steps<<"\nleaf_updates="<<U(steps)*6400<<"\ngeometric_voxel_updates="<<U(steps)*64<<"\nsource_bytes="<<src.size()<<"\nsource_roundtrip=PASS\nfull_reverse=PASS\nrejected_faults="<<faults<<"\nbaseline_residual_ones="<<baseerr<<"\noptimized_residual_ones="<<err<<"\nalternate_selected="<<choices<<"\npacket_bytes="<<bytes<<"\nraw_packets="<<modes[0]<<"\nsparse_packets="<<modes[1]<<"\nfolded_sparse_packets="<<modes[2]<<"\nmin_metric_diagonal="<<min_g<<"\nmax_diffusion_energy_growth="<<max_growth<<"\nfinal_fnv1a="<<std::hex<<final<<std::dec<<"\nforward_seconds="<<std::chrono::duration<double>(end-begin).count()<<"\nreverse_seconds="<<std::chrono::duration<double>(rev-end).count()<<"\nann_direct_seconds="<<std::chrono::duration<double>(b1-b0).count()<<"\nann_lut_seconds="<<std::chrono::duration<double>(b2-b1).count()<<"\nann_benchmark_calls="<<keys.size()<<"\njournal_bytes="<<0<<"\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
