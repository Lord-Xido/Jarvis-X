#include <array>
#include <boost/multiprecision/cpp_int.hpp>
#include <unordered_map>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <chrono>
#include <stdexcept>
#include <iomanip>
#include <string>
#include <algorithm>
#include <vector>
#include <sstream>
#include <cstring>
#include <openssl/sha.h>
#include <limits>
using U=uint64_t; using X=__uint128_t; using W=boost::multiprecision::uint256_t; using V=uint8_t;
constexpr X N=X(1000000000000ULL)*1000000000000ULL; constexpr int T=8,P=17,L=4; constexpr U STEPS=1000000;
std::string dec(X a){if(!a)return "0";std::string s;while(a){s+=char('0'+a%10);a/=10;}std::reverse(s.begin(),s.end());return s;}
struct Pos{X x,y,z; bool operator==(const Pos& b)const{return x==b.x&&y==b.y&&z==b.z;}};
U mix(U x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
U hashx(X a){return mix(U(a)^mix(U(a>>64)));}
struct Hash{size_t operator()(const Pos&p)const{return hashx(p.x)^mix(hashx(p.y)+1)^mix(hashx(p.z)+2);}};
W wide(X a){return (W(U(a>>64))<<64)|U(a);} X narrow(W a){return (X(U(a>>64))<<64)|U(a);}
W pack(Pos p){return wide(p.x)|(wide(p.y)<<80)|(wide(p.z)<<160);} Pos unpack(W a){W m=(W(1)<<80)-1;return {narrow(a&m),narrow((a>>80)&m),narrow((a>>160)&m)};}
W linear(Pos p){return (wide(p.z)*wide(N)+wide(p.y))*wide(N)+wide(p.x);} Pos unlinear(W a){W n=wide(N);X x=narrow(a%n);a/=n;X y=narrow(a%n);return {x,y,narrow(a/n)};}
void check(bool v){if(!v)throw std::runtime_error("verification failed");}
int mod(int a){a%=P;return a<0?a+P:a;} U rng(U&s){s^=s>>12;s^=s<<25;s^=s>>27;return s*2685821657736338717ULL;}
struct Page{std::array<V,64>a{},b{},c{};};
int dot(const Page&p,int i,int j){int s=0;for(int k=0;k<8;k++)s+=p.a[8*i+k]*p.b[8*k+j];return s%P;}
void verify(const Page&p){for(int i=0;i<8;i++)for(int j=0;j<8;j++)check(p.c[8*i+j]==dot(p,i,j));}
Page init(U seed){Page p;if(!seed)seed=1;for(int k=0;k<64;k++){p.a[k]=rng(seed)%P;p.b[k]=rng(seed)%P;}for(int i=0;i<8;i++)for(int j=0;j<8;j++)p.c[i*8+j]=dot(p,i,j);return p;}
using RGB=std::array<V,192>;
RGB encode(const Page& p){RGB rgb{};for(int k=0;k<64;k++){rgb[3*k]=p.a[k];rgb[3*k+1]=p.b[k];rgb[3*k+2]=p.c[k];}return rgb;}
Page decode(const RGB& rgb){Page p;for(int k=0;k<64;k++){p.a[k]=rgb[3*k];p.b[k]=rgb[3*k+1];p.c[k]=rgb[3*k+2];}return p;}
bool equal(const Page&a,const Page&b){return a.a==b.a&&a.b==b.b&&a.c==b.c;}
void pixel_update(RGB& rgb,int i,int j,int signal){int k=i*8+j,old=rgb[3*k];int val=mod(old+rgb[3*k+2]+signal);rgb[3*k]=val;for(int m=0;m<8;m++)rgb[3*(i*8+m)+2]=mod(rgb[3*(i*8+m)+2]+(val-old)*rgb[3*(j*8+m)+1]);}
bool accept(const Page& before,const Page& after,int i,int j,int signal){Page expected=before;expected.a[8*i+j]=mod(before.a[8*i+j]+before.c[8*i+j]+signal);for(int k=0;k<8;k++)expected.c[8*i+k]=dot(expected,i,k);return equal(expected,after);}
struct Lane{Pos p;U r;std::array<int,8>h{};int out=0;};
struct VM{
 std::array<std::unordered_map<Pos,Page,Hash>,4> bank;
 std::array<Lane,4> lanes{{{{N/8,N/4,N/8},42},{{3*N/4,N/8,3*N/8},43},{{N/4,3*N/4,5*N/8},44},{{7*N/8,7*N/8,7*N/8},45}}};
 std::array<int,64>w{},v{}; std::array<U,4>visits{};U steps=0,pages=0,changed=0,rowchecks=0,annchecks=0,dispatch=0;
 int l=0,bk=0,i=0,j=0,old=0,val=0,signal=0; Page*p=nullptr; Pos key{};
 std::array<int,8> input{},prev{},peer{},next{},logits{}; int pred=0; int kernel=0; RGB rgb{}; Page staged{}; U pixelchecks=0;
 VM(){for(int k=0;k<8;k++)w[k*8+k]=1;}
 void walk(){l=steps%4;auto&a=lanes[l];U d;do{d=rng(a.r);}while(d<4);int dir=d%6;X *q=dir<2?&a.p.x:dir<4?&a.p.y:&a.p.z;*q=dir%2?(*q==0?N-1:*q-1):(*q==N-1?0:*q+1);}
 void route(){auto a=lanes[l].p;check(a.x<N&&a.y<N&&a.z<N); // one 8x8 page per exact z plane, no depth alias
 key={a.x/8,a.y/8,a.z};bk=Hash{}(key)&3;auto[it,fresh]=bank[bk].try_emplace(key);if(fresh){it->second=init(Hash{}(key));++pages;}p=&it->second;i=int(a.y%8);j=int(a.x%8);++visits[bk];}
 void neural(){auto&a=lanes[l];prev=a.h;peer=lanes[(l+3)%4].h;for(int k=0;k<8;k++)input[k]=p->c[i*8+k];for(int k=0;k<8;k++){int s=prev[k]/2+peer[k]/4;for(int m=0;m<8;m++)s+=w[k*8+m]*input[m];next[k]=std::clamp(s,0,63);}for(int k=0;k<8;k++){int s=0;for(int m=0;m<8;m++)s+=v[k*8+m]*next[m];logits[k]=s;}pred=int(std::max_element(logits.begin(),logits.end())-logits.begin());signal=mod(logits[pred]);}
 void update(){old=p->a[i*8+j];rgb=encode(*p);check(equal(decode(rgb),*p));if(kernel==0)pixel_update(rgb,i,j,signal);else {Page q=*p;int pos=8*i+j;int d=mod(q.a[pos]+q.c[pos]+signal)-q.a[pos];q.a[pos]+=d;for(int k=0;k<8;k++)q.c[8*i+k]=mod(q.c[8*i+k]+d*q.b[8*j+k]);rgb=encode(q);}}
 void pixel_decode(){staged=decode(rgb);check(encode(staged)==rgb);val=staged.a[i*8+j];++pixelchecks;}
 void commit(){check(accept(*p,staged,i,j,signal));++rowchecks;
 // separate column-major accumulation oracle for neural layers
 std::array<int,8> a{},b{};for(int k=0;k<8;k++)a[k]=prev[k]/2+peer[k]/4;for(int m=0;m<8;m++)for(int k=0;k<8;k++)a[k]+=input[m]*w[k*8+m];for(auto&x:a)x=x<0?0:x>63?63:x;
 for(int m=0;m<8;m++)for(int k=0;k<8;k++)b[k]+=a[m]*v[k*8+m];check(a==next&&b==logits);int winner=0;for(int k=1;k<8;k++)if(b[k]>b[winner])winner=k;check(winner==pred&&mod(b[winner])==signal);++annchecks;
 *p=staged;lanes[l].h=next;lanes[l].out=pred;changed+=old!=val;++steps;}
 void trace(std::ostream&o){auto a=lanes[l].p;check(unpack(pack(a))==a&&unlinear(linear(a))==a);o<<steps<<','<<l<<','<<bk<<','<<pages<<','<<changed<<','<<rowchecks<<','<<annchecks<<','<<i<<','<<j<<','<<old<<','<<val<<','<<pred<<','<<signal;for(auto n:visits)o<<','<<n;for(auto a:lanes)o<<','<<dec(a.p.x)<<','<<dec(a.p.y)<<','<<dec(a.p.z);for(auto a:input)o<<','<<a;for(auto a:next)o<<','<<a;for(auto a:logits)o<<','<<a;for(auto a:p->a)o<<','<<int(a);for(auto a:p->b)o<<','<<int(a);for(auto a:p->c)o<<','<<int(a);o<<'\n';}
};
using Bytes=std::vector<V>;
using Clock=std::chrono::steady_clock;
using Vec=std::array<int,8>;
int winner(const Vec&a){return std::max_element(a.begin(),a.end())-a.begin();}
Vec score(const VM&v,const Vec&h){Vec o{};for(int k=0;k<8;k++)for(int m=0;m<8;m++)o[k]+=v.v[8*k+m]*h[m];return o;}
struct Example{Vec h;int y;};
std::vector<Example> examples(U seed,int n){std::vector<Example> out;Vec h{},peer{};for(int j=0;j<n;j++){Vec r{},next{};for(int k=0;k<8;k++)r[k]=rng(seed)%17;for(int k=0;k<8;k++)next[k]=std::min(63,r[k]+h[k]/2+peer[k]/4);out.push_back({next,winner(r)});peer=h;h=next;}return out;}
int accuracy(const VM&v,const std::vector<Example>&es){int n=0;for(auto&e:es)n+=winner(score(v,e.h))==e.y;return n;}
void learn(VM&v,const Example&e){int pred=winner(score(v,e.h));if(pred!=e.y)for(int k=0;k<8;k++){v.v[8*e.y+k]=std::clamp(v.v[8*e.y+k]+e.h[k],-512,512);v.v[8*pred+k]=std::clamp(v.v[8*pred+k]-e.h[k],-512,512);}}
struct Case{Page p;int i,j,s;};
RGB run_case(const Case&c,int mode){auto p=c.p;RGB a=encode(p);if(mode==0)pixel_update(a,c.i,c.j,c.s);else{int pos=8*c.i+c.j;int d=mod(p.a[pos]+p.c[pos]+c.s)-p.a[pos];p.a[pos]+=d;if(mode==1)for(int k=0;k<8;k++)p.c[8*c.i+k]=mod(p.c[8*c.i+k]+d*p.b[8*c.j+k]);else for(int i=0;i<8;i++)for(int k=0;k<8;k++)p.c[8*i+k]=dot(p,i,k);a=encode(p);}return a;}
int tune(){std::vector<Case> cs;U r=123;for(int i=0;i<8192;i++)cs.push_back({init(rng(r)),i%8,(i/8)%8,i%17});std::ofstream dataset("cases.bin",std::ios::binary);for(auto&c:cs){auto a=encode(c.p);dataset.write((char*)a.data(),192);char args[3]={char(c.i),char(c.j),char(c.s)};dataset.write(args,3);}dataset.close();for(auto&c:cs)check(run_case(c,0)==run_case(c,1)&&run_case(c,0)==run_case(c,2));std::array<double,3> med{};std::ofstream out("kernels.csv");out<<"mode,trial,ns_per_page,checksum\n";for(int m=0;m<3;m++){std::array<double,5> times{};for(int trial=0;trial<5;trial++){U sum=0;auto start=Clock::now();for(int repeat=0;repeat<8;repeat++)for(auto&c:cs){auto a=run_case(c,m);for(auto v:a)sum+=v;}double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count()/(8*cs.size());times[trial]=ns;out<<m<<','<<trial<<','<<ns<<','<<sum<<'\n';}std::sort(times.begin(),times.end());med[m]=times[2];}for(int i=0;i<3;i++)std::cout<<"kernel_"<<i<<"_median_ns="<<med[i]<<'\n';return med[0]<=med[1]?0:1;}
void put(Bytes&b,U v,int n=8){for(int i=0;i<n;i++)b.push_back(V(v>>(8*i)));}
struct Reader{const Bytes&b;size_t p=0;U get(int n=8){check(p+n<=b.size());U v=0;for(int i=0;i<n;i++)v|=U(b[p++])<<(8*i);return v;}};
void posput(Bytes&b,Pos p){W a=pack(p);for(int k=0;k<30;k++)b.push_back(V(a>>(8*k)));}
Pos posget(Reader&r){W a=0;for(int k=0;k<30;k++)a|=W(r.get(1))<<(8*k);auto p=unpack(a);check(p.x<N&&p.y<N&&p.z<N);return p;}
std::string digest(const Bytes&b){unsigned char h[32];SHA256(b.data(),b.size(),h);std::ostringstream o;for(auto x:h)o<<std::hex<<std::setw(2)<<std::setfill('0')<<int(x);return o.str();}
// Instruction [opcode:u8, register:u8, immediate:u64 little endian].
struct Machine{VM vm;Bytes rom;std::array<U,8> reg{};std::array<U,256> ram{};std::vector<U> stack;U pc=0,ops=0;bool halted=false;U training=0;int before=0,after=0;};
Bytes save(const Machine&m){Bytes b{'J','X','3','D',1};put(b,m.rom.size());b.insert(b.end(),m.rom.begin(),m.rom.end());for(U x:{m.pc,m.ops,U(m.halted),m.training,U(m.before),U(m.after)})put(b,x);for(auto x:m.reg)put(b,x);for(auto x:m.ram)put(b,x);put(b,m.stack.size());for(auto x:m.stack)put(b,x);auto&v=m.vm;for(U x:{v.steps,v.pages,v.changed,v.rowchecks,v.annchecks,v.pixelchecks,U(v.kernel)})put(b,x);for(auto x:v.visits)put(b,x);for(auto&a:v.lanes){posput(b,a.p);put(b,a.r);for(auto x:a.h)put(b,x,4);put(b,a.out,4);}for(auto x:v.w)put(b,uint32_t(x),4);for(auto x:v.v)put(b,uint32_t(x),4);std::vector<std::pair<Pos,const Page*>> pages;for(auto&bank:v.bank)for(auto&kv:bank)pages.push_back({kv.first,&kv.second});std::sort(pages.begin(),pages.end(),[](auto&a,auto&b){return pack(a.first)<pack(b.first);});put(b,pages.size());for(auto&kv:pages){posput(b,kv.first);auto rgb=encode(*kv.second);b.insert(b.end(),rgb.begin(),rgb.end());}return b;}
Machine restore(const Bytes&b){Reader r{b};for(V x:Bytes{'J','X','3','D',1})check(r.get(1)==x);Machine m;auto n=r.get();check(n<=4096&&n%10==0);while(n--)m.rom.push_back(r.get(1));m.pc=r.get();m.ops=r.get();m.halted=r.get();m.training=r.get();m.before=r.get();m.after=r.get();for(auto&x:m.reg)x=r.get();for(auto&x:m.ram)x=r.get();n=r.get();check(n<=64);while(n--)m.stack.push_back(r.get());auto&v=m.vm;v.steps=r.get();v.pages=r.get();v.changed=r.get();v.rowchecks=r.get();v.annchecks=r.get();v.pixelchecks=r.get();v.kernel=r.get();for(auto&x:v.visits)x=r.get();for(auto&a:v.lanes){a.p=posget(r);a.r=r.get();for(auto&x:a.h)x=int(r.get(4));a.out=r.get(4);}for(auto&x:v.w)x=int32_t(r.get(4));for(auto&x:v.v)x=int32_t(r.get(4));n=r.get();check(n==v.pages&&n<=b.size()/222);while(n--){auto p=posget(r);RGB rgb;for(auto&x:rgb)x=r.get(1);auto page=decode(rgb);verify(page);check(v.bank[Hash{}(p)&3].emplace(p,page).second);}check(r.p==b.size()&&v.kernel<=1);return m;}
void instr(Bytes&b,int op,int a,U imm){b.push_back(op);b.push_back(a);put(b,imm);}
void execute(Machine&m,std::ostream*trace=nullptr,U stop=std::numeric_limits<U>::max()){auto&v=m.vm;while(!m.halted&&v.steps<stop){check(m.ops<20000000&&m.pc<m.rom.size()/10);Reader r{m.rom,size_t(m.pc*10)};int op=r.get(1),a=r.get(1);U imm=r.get();check(a<8);++m.pc;++m.ops;switch(op){case 1:m.reg[a]=imm;break;case 2:m.reg[a]+=imm;break;case 3:if(m.reg[a])m.pc=imm;break;case 4:check(m.stack.size()<64);m.stack.push_back(m.pc);m.pc=imm;break;case 5:check(!m.stack.empty());m.pc=m.stack.back();m.stack.pop_back();break;case 6:check(imm<256);m.ram[imm]=m.reg[a];break;case 7:check(imm<256);m.reg[a]=m.ram[imm];break;case 8:{v.walk();v.route();v.neural();v.update();v.pixel_decode();v.commit();if(trace&&(v.steps==1||v.steps%2501==0||v.steps==1000000))v.trace(*trace);break;}case 9:{auto train=examples(9123,4096),test=examples(1729,2048);m.before=accuracy(v,test);for(U e=0;e<imm;e++)for(auto&x:train){learn(v,x);m.training++;}m.after=accuracy(v,test);break;}case 255:m.halted=true;break;default:throw std::runtime_error("bad opcode");}}}
void writefile(const char*name,const Bytes&b){std::ofstream f(name,std::ios::binary);f.write((char*)b.data(),b.size());check(bool(f));}
int main(int argc,char**argv){if(argc==3&&std::string(argv[1])=="--resume"){std::ifstream f(argv[2],std::ios::binary);Bytes b(std::istreambuf_iterator<char>(f),{});Machine m=restore(b);execute(m);auto final=save(m);std::cout<<digest(final)<<"\n";return 0;}if(argc==2&&std::string(argv[1])=="--reference"){std::ifstream f("cases.bin",std::ios::binary);std::ofstream out("reference.bin",std::ios::binary);std::array<V,195> b{};while(f.read((char*)b.data(),195)){RGB rgb;std::copy_n(b.begin(),192,rgb.begin());Case c{decode(rgb),b[192],b[193],b[194]};auto a=run_case(c,2);out.write((char*)a.data(),192);}return 0;}std::cout<<std::setprecision(10);Machine m;m.vm.kernel=tune();std::cout<<"selected_kernel="<<m.vm.kernel<<'\n';Bytes program;instr(program,9,0,20);instr(program,1,0,1000000);instr(program,6,0,12);instr(program,7,1,12);instr(program,4,0,8);instr(program,2,1,U(-1));instr(program,3,1,4);instr(program,255,0,0);instr(program,8,0,0);instr(program,5,0,0);writefile("adaptive.bin",program);std::ifstream f("adaptive.bin",std::ios::binary);m.rom=Bytes(std::istreambuf_iterator<char>(f),{});check(m.rom==program);Pos edge{N-1,N-1,N-1};check(unpack(pack(edge))==edge&&unlinear(linear(edge))==edge);std::ofstream tr("trace.csv");auto start=Clock::now();execute(m,&tr,500000);auto mid=Clock::now();Bytes state=save(m);writefile("checkpoint.rgbdata",state);std::string hash=digest(state);Machine restored=restore(state);check(save(restored)==state);auto corrupted=state;corrupted.back()^=1;check(digest(corrupted)!=hash);auto begin=Clock::now();execute(m,&tr);auto end=Clock::now();execute(restored);Bytes final=save(m);check(save(restored)==final);auto audit0=Clock::now();for(auto&bank:m.vm.bank)for(auto&kv:bank)verify(kv.second);auto audit1=Clock::now();check(m.vm.steps==1000000&&m.halted&&m.stack.empty()&&m.reg[1]==0&&m.ram[12]==1000000);writefile("final.rgbdata",final);double secs=std::chrono::duration<double>(mid-start).count()+std::chrono::duration<double>(end-begin).count();std::cout<<"train_examples="<<m.training<<"\nheldout_total=2048\nheldout_before="<<m.before<<"\nheldout_after="<<m.after<<"\nsteps="<<m.vm.steps<<"\nrom_bytes="<<m.rom.size()<<"\nvm_dispatches="<<m.ops<<"\nseconds="<<secs<<"\nsteps_per_second="<<m.vm.steps/secs<<"\nrow_checks="<<m.vm.rowchecks<<"\nann_checks="<<m.vm.annchecks<<"\npixel_checks="<<m.vm.pixelchecks<<"\npages="<<m.vm.pages<<"\npayload_bytes="<<m.vm.pages*192<<"\ncheckpoint_bytes="<<state.size()<<"\nfinal_bytes="<<final.size()<<"\ncheckpoint_sha256="<<hash<<"\nfinal_sha256="<<digest(final)<<"\naudit_seconds="<<std::chrono::duration<double>(audit1-audit0).count()<<"\nresume_exact=PASS\ncorruption_digest=PASS\nstatus=PASS\n";}
