// JARVIS-X Omega3: bounded, exact quarter-grid FP32 + trained linear ANN codec.
// g++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off jarvis_x_ann_omega3.cpp -o jx_ann
#include <array>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <random>
#include <stdexcept>
#include <boost/multiprecision/cpp_int.hpp>
using namespace std; using boost::multiprecision::cpp_int;
using U=uint64_t; using B=uint8_t; using Q=array<int32_t,8>; using P=array<cpp_int,3>; using S=array<U,3>;
using Bytes=vector<B>; using Clock=chrono::steady_clock;
static_assert(sizeof(float)==4 && numeric_limits<float>::is_iec559 && numeric_limits<float>::digits==24,"binary32 required");
void need(bool b,const char*m){if(!b)throw runtime_error(m);}
const cpp_int L=[](){cpp_int x=1; for(int i=0;i<1000;i++)x*=1000; return x;}();
cpp_int mod(cpp_int a){a%=L; if(a<0)a+=L; return a;}
P enc(P p){return {mod(p[0]+p[1]),mod(p[1]+p[2]),mod(p[0]+p[1]+p[2])};}
P dec(P q){return {mod(q[2]-q[1]),mod(q[0]+q[1]-q[2]),mod(q[2]-q[0])};}
P expand(const array<S,1000>& a){P p{};for(auto d:a)for(int j=0;j<3;j++){need(d[j]<1000,"digit");p[j]=p[j]*1000+d[j];}return p;}
array<S,1000> contract(P p){array<S,1000>a{};for(auto v:p)need(v>=0&&v<L,"coordinate");for(int i=999;i>=0;i--)for(int j=0;j<3;j++){a[i][j]=(p[j]%1000).convert_to<U>();p[j]/=1000;}return a;}
constexpr U N=10000000000ULL;
S e3(S p){return {(p[0]+p[1])%N,(p[1]+p[2])%N,(p[0]+p[1]+p[2])%N};}
S d3(S q){return {(q[2]+N-q[1])%N,(q[0]+q[1]+N-q[2])%N,(q[2]+N-q[0])%N};}
// Network: fixed linear encoder z=(q0,q1-q0), trained linear 2->8 decoder.
struct ANN{array<array<int32_t,2>,8>w{};Q predict(int32_t a,int32_t b)const{Q q{};for(int j=0;j<8;j++){int64_t v=int64_t(w[j][0])*a+int64_t(w[j][1])*b;need(v>=INT32_MIN&&v<=INT32_MAX,"prediction bound");q[j]=int32_t(v);}return q;}};
Q sample(int group,int k){Q q{};int a=6+4*(group%97)+11*k,b=1+group%13;for(int j=0;j<8;j++)q[j]=a+j*b; if(group%17==0 && k%11==0)q[7]+=3;return q;}
ANN train(){ // Exact least-squares normal equations, rounded integer coefficients.
 int64_t aa=0,ab=0,bb=0;array<int64_t,8> ay{},by{};
 for(int i=0;i<256;i++){auto q=sample(i,i%31);int64_t a=q[0],b=q[1]-q[0];aa+=a*a;ab+=a*b;bb+=b*b;for(int j=0;j<8;j++){ay[j]+=a*q[j];by[j]+=b*q[j];}}
 int64_t det=aa*bb-ab*ab;need(det>0,"training rank");ANN m;for(int j=0;j<8;j++){m.w[j][0]=int32_t(llround(double(ay[j]*bb-by[j]*ab)/det));m.w[j][1]=int32_t(llround(double(by[j]*aa-ay[j]*ab)/det));}return m;}
void put(Bytes& v,int32_t n){uint32_t u;memcpy(&u,&n,4);for(int i=0;i<4;i++)v.push_back(B(u>>(8*i)));}
int32_t get(const Bytes& v,size_t& i){need(i+4<=v.size(),"truncated payload");uint32_t u=0;for(int j=0;j<4;j++)u|=uint32_t(v[i++])<<(8*j);int32_t n;memcpy(&n,&u,4);return n;}
// mode 0 raw; 1 dense residual; 2 sparse residual. Exact residual, not encryption.
Bytes pack(const ANN&m,const Q&q,int mode){Bytes v;v.reserve(41);v.push_back(B(mode));if(mode==0){for(auto n:q)put(v,n);return v;}need(mode==1||mode==2,"codec");int a=q[0],b=q[1]-q[0];put(v,a);put(v,b);auto p=m.predict(a,b);B mask=0;Q r{};for(int j=0;j<8;j++){r[j]=q[j]-p[j];if(r[j])mask|=B(1<<j);}if(mode==2)v.push_back(mask);for(int j=0;j<8;j++)if(mode==1||(mask&(1<<j)))put(v,r[j]);return v;}
Q unpack(const ANN&m,const Bytes&v){need(!v.empty(),"empty payload");int mode=v[0];size_t i=1;Q q{};if(mode==0){for(auto&n:q)n=get(v,i);}else{need(mode==1||mode==2,"codec tag");int a=get(v,i),b=get(v,i);q=m.predict(a,b);B mask=255;if(mode==2){need(i<v.size(),"missing mask");mask=v[i++];}for(int j=0;j<8;j++)if(mask&(1<<j)){int64_t n=int64_t(q[j])+get(v,i);need(n>=INT32_MIN&&n<=INT32_MAX,"decode overflow");q[j]=int32_t(n);}}need(i==v.size(),"trailing payload");return q;}
struct Bench{int mode;U bytes;double ms;};
Bench bench(const ANN&m,int mode,const vector<Q>& data){vector<double> t;U bytes=0;for(int r=0;r<5;r++){U n=0;auto start=Clock::now();for(auto&q:data){auto v=pack(m,q,mode);need(unpack(m,v)==q,"codec mismatch");n+=v.size();}t.push_back(chrono::duration<double,milli>(Clock::now()-start).count());bytes=n;}sort(t.begin(),t.end());return {mode,bytes,t[2]};}
// fixed 8-byte instructions; canonical program is the external ROM whitelist.
Bytes rom(){Bytes b;for(B op:{B(1),B(4),B(0x10),B(0x11),B(7),B(8),B(9),B(255)}){b.push_back(op);for(int i=1;i<8;i++)b.push_back(0);}return b;}
Bytes load(const char*path){ifstream f(path,ios::binary);need(bool(f),"ROM open");Bytes b(64);f.read(reinterpret_cast<char*>(b.data()),64);need(f.gcount()==64&&f.peek()==EOF&&b==rom(),"ROM validation");return b;}
struct Result{Q q{};unsigned k=0;U adds=0,ins=0,bytes=0;bool halted=false;};
// Independent oracle uses the initial lane value + integer 11*k. All values exact quarter-grid.
Result run(const Bytes& code,const ANN&m,int mode,int group,int fault=-1,int faultStep=0){need(code==rom(),"ROM validation");Result s;Q start=sample(group,0),cand{},back{};Bytes payload;S p{},q{};unsigned seq=0,pc=0;bool checked=false;while(s.ins<7005){B op=code[8*pc];++pc;++s.ins;switch(op){case 1:s.q=start;break;case 4:{checked=false;for(int j=0;j<8;j++){float x=float(s.q[j])*0.25f;float y=x+2.75f;cand[j]=int32_t(y*4.0f);need(float(cand[j])*0.25f==y,"quarter grid");++s.adds;}p={U(group),U(s.k),U(group)*1000+s.k};q=e3(p);seq=s.k+1;break;}case 0x10:payload=pack(m,cand,mode);if(int(s.k)==faultStep){if(fault>=0&&fault<256){size_t pos=size_t(fault)/8;if(pos<payload.size())payload[pos]^=B(1<<(fault%8));else return s;}else if(fault==256)q[0]=(q[0]+1)%N;else if(fault==257)++seq;}s.bytes+=payload.size();break;case 0x11:try{back=unpack(m,payload);}catch(const exception&){return s;}break;case 7:checked=(seq==s.k+1&&d3(q)==p&&back==cand);for(int j=0;j<8;j++)checked=checked&&back[j]==start[j]+11*int(seq);break;case 8:if(!checked)return s;s.q=back;s.k=seq;break;case 9:if(s.k<1000)pc=1;break;case 255:need(s.k==1000&&checked,"completion");s.halted=true;return s;default:throw runtime_error("opcode");}}throw runtime_error("budget");}
int main(int argc,char**argv){try{need(argc==2,"usage: jx_ann ROM");auto code=load(argv[1]);mt19937_64 rng(42);for(int n=0;n<128;n++){array<S,1000>a{};for(auto& d:a)for(auto&j:d)j=rng()%1000;if(n==0)for(auto&d:a)d={999,999,999};if(n==1)for(auto&d:a)d={0,0,0};auto p=expand(a);need(contract(p)==a&&dec(enc(p))==p,"hypergeometry");}cout<<"AXIS_BITS="<<boost::multiprecision::msb(L-1)+1<<"\nFULL_ADDRESS_ROUNDTRIPS=128\n";auto m=train();cout<<"TRAINING_SAMPLES=256\nDECODER_WEIGHTS=";for(auto w:m.w)cout<<w[0]<<":"<<w[1]<<" ";cout<<"\n";vector<Q> data;for(int i=256;i<456;i++)for(int k=0;k<100;k++)data.push_back(sample(i,k));vector<Bench> b;for(int mode=0;mode<3;mode++){b.push_back(bench(m,mode,data));auto x=b.back();cout<<"MODE="<<mode<<" BYTES="<<x.bytes<<" MEDIAN_MS="<<x.ms<<"\n";} // Explicit size-first optimizer, timing tie-break, all candidates must reconstruct.
 // Full VM candidate benchmarks on the same held-out workload. No training samples reused.
 for(int mode=0;mode<3;mode++){vector<double> times; U nbytes=0;for(int trial=0;trial<5;trial++){U nb=0;auto begin=Clock::now();for(int g=1000;g<1125;g++){auto r=run(code,m,mode,g);need(r.halted&&r.k==1000&&r.adds==8000,"candidate VM");nb+=r.bytes;}times.push_back(chrono::duration<double,milli>(Clock::now()-begin).count());nbytes=nb;}sort(times.begin(),times.end());cout<<"VM_MODE="<<mode<<" BYTES="<<nbytes<<" MEDIAN_MS="<<times[2]<<"\n";}
 auto best=*min_element(b.begin(),b.end(),[](auto a,auto b){return a.bytes!=b.bytes?a.bytes<b.bytes:a.ms<b.ms;});cout<<"SELECTED_MODE="<<best.mode<<"\n";U adds=0,ins=0,bytes=0;auto t=Clock::now();for(int g=1000;g<1125;g++){auto s=run(code,m,best.mode,g);need(s.halted&&s.k==1000,"execution");adds+=s.adds;ins+=s.ins;bytes+=s.bytes;}cout<<"FORWARD_ADDS="<<adds<<"\nVM_INSTRUCTIONS="<<ins<<"\nVERIFIED_TRANSACTIONS="<<125000<<"\nPAYLOAD_BYTES="<<bytes<<"\nEXEC_MS="<<chrono::duration<double,milli>(Clock::now()-t).count()<<"\n";unsigned rejected=0,semantic_equiv=0;for(int k:{0,499,999}){int g=1001;auto a=sample(g,0);for(auto&v:a)v+=11*(k+1);int bits=int(pack(m,a,best.mode).size()*8);for(int f=0;f<bits;f++){auto s=run(code,m,best.mode,g,f,k);if(s.halted)++semantic_equiv;else{need(s.k==unsigned(k),"rollback step");for(int j=0;j<8;j++)need(s.q[j]==sample(g,0)[j]+11*k,"rollback value");++rejected;}}for(int f:{256,257}){auto s=run(code,m,best.mode,g,f,k);need(!s.halted&&s.k==unsigned(k),"metadata rollback");++rejected;}}cout<<"CORRUPTIONS_REJECTED="<<rejected<<"\nSEMANTICALLY_EQUIVALENT_MUTATIONS="<<semantic_equiv<<"\n";auto bad=code;bad[0]=255;bool rejected_rom=false;try{run(bad,m,best.mode,1000);}catch(const exception&){rejected_rom=true;}need(rejected_rom,"malformed ROM");cout<<"EARLY_HALT_ROM_REJECTED=1\nSTATUS=PASS\n";}catch(const exception&e){cerr<<e.what()<<'\n';return 1;}}
