// JARVIS-X Omega^3: virtual 10^18 reversible polynomial operators, C++17.
#define main legacy_codec_main
#include "baseline.cpp"
#undef main
#include <map>
#include <set>
#include <random>
#include <tuple>
namespace fs=std::filesystem;
using U=uint64_t; using P=std::array<uint32_t,3>;
constexpr U SPACE=1000000000000000000ULL;
constexpr unsigned BLOCK=256, MAXD=16;
constexpr int alphabet[10]={0,1,-1,2,-2,3,-3,4,-4,5};
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
U rank3(P p){req(p[0]<N&&p[1]<N&&p[2]<N,"operator coordinates");return (U(p[0])*N+p[1])*N+p[2];}
P unrank3(U r){req(r<SPACE,"operator rank");return {uint32_t(r/(U(N)*N)),uint32_t(r/N%N),uint32_t(r%N)};}
struct Policy{U id=0;unsigned level=0;};
auto key(Policy p){return std::make_pair(p.id,p.level);}
std::array<int,6> coeff(uint32_t q){req(q<N,"axis code");std::array<int,6>a{};for(auto& c:a){c=alphabet[q%10];q/=10;}return a;}
unsigned weight(Policy p){unsigned k=0;for(auto q:unrank3(p.id))for(auto a:coeff(q))k+=a!=0;return k;}
// On each line, I+sum a_j L^j with zero-anchored (non-wrapping) lag.
// Descending forward and ascending inverse preserve the required predecessors.
void axis_poly(B& b,unsigned w,unsigned h,unsigned d,unsigned ax,uint32_t code,bool inv){
 if(!code)return;
 auto c=coeff(code);std::array<unsigned,6> lag{};std::array<int,6> a{};unsigned count=0;
 for(unsigned j=0;j<6;++j)if(c[j]){lag[count]=j+1;a[count++]=c[j];}
 auto line=[&](size_t base,size_t stride,unsigned len){
   auto cell=[&](unsigned k){size_t i=base+size_t(k)*stride;int v=b[i];for(unsigned j=0;j<count;++j)if(k>=lag[j])v+=(inv?-a[j]:a[j])*int(b[i-size_t(lag[j])*stride]);b[i]=uint8_t(v);};
   if(inv){for(unsigned k=1;k<len;++k)cell(k);}else{for(unsigned k=len;k-->1;)cell(k);}
 };
 if(ax==0)for(unsigned y=0;y<h;++y)for(unsigned z=0;z<d;++z)line(size_t(y)*w*d+z,d,w);
 else if(ax==1)for(unsigned x=0;x<w;++x)for(unsigned z=0;z<d;++z)line(size_t(x)*d+z,size_t(w)*d,h);
 else for(size_t i=0;i<b.size();i+=d)line(i,1,d);
}
void transform(B& b,unsigned w,unsigned h,unsigned d,U id,bool inv){auto p=unrank3(id);if(inv){for(int a=2;a>=0;--a)axis_poly(b,w,h,d,a,p[a],true);}else for(unsigned a=0;a<3;++a)axis_poly(b,w,h,d,a,p[a],false);}
void checkpolicy(Policy p){req(p.id<SPACE&&(p.level==0||p.level==3||p.level==6)&&(p.level||p.id==0),"invalid policy");}
B enc(const B& raw,unsigned w,unsigned h,unsigned d,Policy p){checkpolicy(p);if(!p.level)return raw;B b=raw;transform(b,w,h,d,p.id,false);B out(ZSTD_compressBound(b.size()));auto n=ZSTD_compress(out.data(),out.size(),b.data(),b.size(),p.level);req(!ZSTD_isError(n),"zstd encode");out.resize(n);return out;}
B dec(const B& b,unsigned w,unsigned h,unsigned d,Policy p){checkpolicy(p);size_t n=size_t(w)*h*d;B raw=p.level?decompress(b,n):b;req(raw.size()==n,"tile size");transform(raw,w,h,d,p.id,true);return raw;}
U score(size_t n,size_t raw,Policy p){return U(n)*512+U(raw)*(4*weight(p)+p.level);}
struct Shape{unsigned w,h,d;U n;};
void shapecheck(Shape s){req(s.w&&s.h&&s.d&&s.w<N&&s.h<N&&s.d<=MAXD&&s.n==U(s.w)*s.h*s.d,"shape/length");req(U(s.w)*s.d*std::min(BLOCK,s.h)<=64ULL*1024*1024,"band budget");}
struct Tile{B b;unsigned w,h;};
Tile extract4(const B&band,Shape s,unsigned x,unsigned h){unsigned w=std::min(BLOCK,s.w-x);Tile t{B(size_t(w)*h*s.d),w,h};for(unsigned y=0;y<h;++y)memcpy(t.b.data()+size_t(y)*w*s.d,band.data()+(size_t(y)*s.w+x)*s.d,size_t(w)*s.d);return t;}
void insert4(B&band,const Tile&t,Shape s,unsigned x){for(unsigned y=0;y<t.h;++y)memcpy(band.data()+(size_t(y)*s.w+x)*s.d,t.b.data()+size_t(y)*t.w*s.d,size_t(t.w)*s.d);}
std::vector<Tile> sample(std::istream&i,Shape s){std::vector<Tile> v;unsigned w=std::min(64u,s.w),h=std::min(64u,s.h);for(unsigned k=0;k<3;++k){unsigned x=(s.w-w)*U(k)/2,y=(s.h-h)*U(k)/2;Tile t{B(size_t(w)*h*s.d),w,h};for(unsigned j=0;j<h;++j){i.seekg((U(y+j)*s.w+x)*s.d);req(bool(i),"sample seek");read(i,t.b.data()+size_t(j)*w*s.d,size_t(w)*s.d);}v.push_back(std::move(t));}i.clear();i.seekg(0);return v;}
struct Search{U evaluated=0,checks=0,accepted=0;std::vector<Policy> top;};
Search search(const std::vector<Tile>&v,unsigned d,const std::vector<Policy>&memory){Search r;std::map<std::pair<U,unsigned>,U> costs;std::vector<std::pair<U,Policy>> all;
 auto evaluate=[&](Policy p){auto k=key(p);auto it=costs.find(k);if(it!=costs.end())return it->second;U j=0;for(auto&t:v){auto b=enc(t.b,t.w,t.h,d,p);req(dec(b,t.w,t.h,d,p)==t.b,"profile roundtrip");j+=score(b.size(),t.b.size(),p);++r.checks;}costs[k]=j;all.push_back({j,p});++r.evaluated;return j;};
 Policy best{0,0};U min=evaluate(best);auto offer=[&](Policy p){U j=evaluate(p);if(j<min){min=j;best=p;++r.accepted;}};
 for(auto p:memory)offer(p);
 for(unsigned level:{3u,6u}){offer({0,level});offer({rank3({2,2,0}),level});for(unsigned a=0;a<3;++a)for(unsigned code:{2u,14u,256u}){P p{};p[a]=code;offer({rank3(p),level});}}
 // Deterministic global proposals address the entire space; no exhaustive claim.
 std::mt19937_64 rng(0x4A584F5034ULL);for(unsigned j=0;j<24;++j)offer({rng()%SPACE,3});
 unsigned pow10[6]={1,10,100,1000,10000,100000};
 for(unsigned sweep=0;sweep<2;++sweep){U before=min;for(unsigned a=0;a<3;++a)for(unsigned pos=0;pos<6;++pos){auto p=unrank3(best.id);unsigned q=p[a],old=q/pow10[pos]%10;for(unsigned v0=0;v0<10;++v0){if(v0==old)continue;p[a]=q-old*pow10[pos]+v0*pow10[pos];offer({rank3(p),best.level?best.level:3});}}if(min==before)break;}
 std::sort(all.begin(),all.end(),[](auto&a,auto&b){return std::make_tuple(a.first,key(a.second))<std::make_tuple(b.first,key(b.second));});for(auto&v0:all)if(r.top.size()<3)r.top.push_back(v0.second);return r;}
std::vector<Policy> loadmem(const fs::path&path,unsigned d){std::ifstream f(path);std::string magic;unsigned n;req(bool(f>>magic>>n)&&magic=="JXSPACE1"&&n==d,"memory layout");std::vector<Policy> v;Policy p;while(f>>p.id>>p.level){checkpolicy(p);req(v.size()<3,"memory count");v.push_back(p);}req(f.eof()&&!v.empty(),"memory format");return v;}
void head(std::ostream&o,Shape s,Hash h){write(o,"JXOS0001",8);for(auto v:{s.w,s.h,s.d})put(o,v,4);put(o,s.n,8);write(o,h.data(),32);}
std::vector<Policy> encode4(std::istream&i,std::ostream&o,Shape s,const std::vector<Policy>&mem){shapecheck(s);auto t=Clock::now();auto sr=search(sample(i,s),s.d,mem);std::cout<<"profile_seconds="<<seconds(t)<<"\nprograms="<<sr.evaluated<<"\nprofile_checks="<<sr.checks<<"\nprofile_improvements="<<sr.accepted<<'\n';t=Clock::now();
 std::vector<Policy> policies{{0,0},{0,3},{0,6},{rank3({2,2,0}),6}};std::set<std::pair<U,unsigned>> seen;for(auto p:policies)seen.insert(key(p));for(auto p:sr.top)if(seen.insert(key(p)).second)policies.push_back(p);
 head(o,s,Hash{});Digest digest;U tiles=0,checks=0,payload=0,plain=0,xy=0;std::map<std::pair<U,unsigned>,U> counts;
 for(unsigned y=0;y<s.h;y+=BLOCK){unsigned h=std::min(BLOCK,s.h-y);B band(size_t(s.w)*h*s.d);read(i,band.data(),band.size());digest.update(band);for(unsigned x=0;x<s.w;x+=BLOCK){auto tile=extract4(band,s,x,h);B winner;Policy chosen;U best=~U(0);for(auto p:policies){auto b=enc(tile.b,tile.w,h,s.d,p);req(dec(b,tile.w,h,s.d,p)==tile.b,"tile roundtrip");++checks;auto j=score(b.size(),tile.b.size(),p);if(p.id==0&&p.level==6)plain+=b.size();if(p.id==rank3({2,2,0})&&p.level==6)xy+=b.size();if(j<best){best=j;winner=std::move(b);chosen=p;}}
 ++tiles;++counts[key(chosen)];payload+=winner.size();put(o,addr(x,y,0),8);put(o,chosen.id,8);put(o,chosen.level,1);put(o,winner.size(),4);auto hh=hash(tile.b);write(o,hh.data(),32);write(o,winner.data(),winner.size());}}
 req(i.peek()==EOF,"extra input");auto hh=digest.finish();o.seekp(0);head(o,s,hh);o.seekp(0,std::ios::end);req(bool(o),"header update");std::cout<<"tiles="<<tiles<<"\ntile_checks="<<checks<<"\npayload="<<payload<<"\nplain_zstd6_payload="<<plain<<"\nxy_delta6_payload="<<xy<<"\nencode_seconds="<<seconds(t)<<"\nsha256="<<hex(hh)<<'\n';for(auto&v:counts){auto p=unrank3(v.first.first);std::cout<<"chosen="<<p[0]<<','<<p[1]<<','<<p[2]<<" level="<<v.first.second<<" tiles="<<v.second<<'\n';}return sr.top;}
void decode4(std::istream&i,std::ostream&o){char m[8];read(i,m,8);req(!memcmp(m,"JXOS0001",8),"magic");Shape s{unsigned(get(i,4)),unsigned(get(i,4)),unsigned(get(i,4)),get(i,8)};shapecheck(s);Hash expected;read(i,expected.data(),32);Digest digest;U tiles=0;
 for(unsigned y=0;y<s.h;y+=BLOCK){unsigned h=std::min(BLOCK,s.h-y);B band(size_t(s.w)*h*s.d);for(unsigned x=0;x<s.w;x+=BLOCK){unsigned w=std::min(BLOCK,s.w-x);req(get(i,8)==addr(x,y,0),"tile address");Policy p{get(i,8),unsigned(get(i,1))};checkpolicy(p);U n=get(i,4);req(n&&n<=ZSTD_compressBound(size_t(w)*h*s.d),"payload length");Hash hh;read(i,hh.data(),32);B b(n);read(i,b.data(),b.size());Tile t{dec(b,w,h,s.d,p),w,h};req(hash(t.b)==hh,"tile hash");insert4(band,t,s,x);++tiles;}digest.update(band);write(o,band.data(),band.size());}
 req(i.peek()==EOF&&digest.finish()==expected,"frame digest/trailing data");std::cout<<"verified_tiles="<<tiles<<"\nsha256="<<hex(expected)<<'\n';}
void selftest(){std::mt19937_64 rng(72);for(unsigned k=0;k<100000;++k){U r=rng()%SPACE;auto p=unrank3(r);req(rank3(p)==r&&xyz(addr(p[0],p[1],p[2]))==p,"address inverse");}req(rank3({N-1,N-1,N-1})==SPACE-1,"last rank");
 for(unsigned k=0;k<1000;++k){unsigned w=1+rng()%12,h=1+rng()%12,d=1+rng()%12;B raw(w*h*d);for(auto&b:raw)b=uint8_t(rng());U r=rng()%SPACE;B a=raw;transform(a,w,h,d,r,false);transform(a,w,h,d,r,true);req(a==raw,"random inverse");}
 // Distinct axis polynomials are recoverable from the origin impulse on a 7^3 volume.
 for(unsigned k=0;k<1000;++k){U r=rng()%SPACE;auto p=unrank3(r);B b(343);b[0]=1;transform(b,7,7,7,r,false);for(unsigned a=0;a<3;++a){auto c=coeff(p[a]);unsigned stride=a==0?7:a==1?49:1;for(unsigned j=1;j<=6;++j)req(b[j*stride]==uint8_t(c[j-1]),"impulse witness");}}
 // Compare expanded second difference with two consecutive first differences.
 B b(9*8*7);for(auto&v:b)v=uint8_t(rng());B c=b;transform(b,9,8,7,rank3({14,0,0}),false);for(int k=0;k<2;++k)transform(c,9,8,7,rank3({2,0,0}),false);req(b==c,"composition equivalence");
 std::cout<<"100000 address roundtrips; 1000 random 3D operator inverses; 1000 impulse witnesses; second-difference composition PASS\n";}
int v4_main(int argc,char**argv){fs::path tmp,mt;bool own=false,mown=false;try{req(argc>=2,"selftest | encode input ROM W H D memory | decode ROM output");std::string mode=argv[1];if(mode=="selftest"){selftest();return 0;}req((mode=="encode"&&argc==8)||(mode=="decode"&&argc==4),"arguments");fs::path dest=argv[3];tmp=dest.string()+".partial";req(!fs::exists(dest)&&!fs::exists(tmp),"output exists");std::ifstream i(argv[2],std::ios::binary);req(bool(i),"input");auto t=Clock::now();std::vector<Policy> top;unsigned d=0;own=true;{std::ofstream o(tmp,std::ios::binary);req(bool(o),"output");if(mode=="decode")decode4(i,o);else{auto num=[](const char*s){std::string v(s);req(!v.empty()&&v.find_first_not_of("0123456789")==std::string::npos,"dimension syntax");auto n=std::stoull(v);req(n<N,"dimension");return unsigned(n);};d=num(argv[6]);std::vector<Policy> mem;if(fs::exists(argv[7]))mem=loadmem(argv[7],d);top=encode4(i,o,{num(argv[4]),num(argv[5]),d,fs::file_size(argv[2])},mem);}o.close();req(bool(o),"close");}
 if(mode=="encode"){ // independently read back the staged ROM and compare hashes without retaining a second output file.
   auto check=dest.string()+".check";req(!fs::exists(check),"check path exists");try{std::ifstream in(tmp,std::ios::binary);std::ofstream out(check,std::ios::binary);req(bool(in)&&bool(out),"readback open");decode4(in,out);out.close();req(bool(out),"readback close");std::ifstream a(argv[2],std::ios::binary),b(check,std::ios::binary);req(bool(a)&&bool(b),"compare open");B aa(1<<20),bb(1<<20);for(;;){a.read(reinterpret_cast<char*>(aa.data()),aa.size());b.read(reinterpret_cast<char*>(bb.data()),bb.size());req(a.gcount()==b.gcount()&&std::equal(aa.begin(),aa.begin()+a.gcount(),bb.begin()),"readback differs");if(a.eof()&&b.eof())break;req(bool(a)&&bool(b),"compare error");}fs::remove(check);}catch(...){fs::remove(check);throw;}}
 fs::create_hard_link(tmp,dest);fs::remove(tmp);own=false;
 if(mode=="encode"){mt=std::string(argv[7])+".partial";req(!fs::exists(mt),"memory staging exists");mown=true;std::ofstream f(mt);f<<"JXSPACE1 "<<d<<'\n';for(auto p:top)f<<p.id<<' '<<p.level<<'\n';f.close();req(bool(f),"memory write");fs::rename(mt,argv[7]);mown=false;}
 std::cout<<"total_seconds="<<seconds(t)<<'\n';return 0;}catch(const std::exception&e){std::error_code ec;if(own)fs::remove(tmp,ec);if(mown)fs::remove(mt,ec);std::cerr<<e.what()<<'\n';return 1;}}
