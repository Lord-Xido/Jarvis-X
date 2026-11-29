// JARVIS-X Omega-3 restricted geometric bytecode VM, C++17.
#define main legacy_main
#include "omega1000.cpp"
#undef main
#include <filesystem>
namespace fs=std::filesystem;
using Word=uint64_t; using Program=std::vector<Word>;
constexpr Word MASK=(Word(1)<<48)-1, ALL=MASK;
Word op(unsigned o,Word v=0){check(v<=MASK,"immediate width");return Word(o)<<56|v;}
Program assemble(Word n,Word p,Word t,Word m,Word id=ALL){check(n==SMALL||n==LARGE,"profile");addr({p,t,0,0},n);check(m<=4&&(id==ALL||id<NX*NY),"kernel/tile");return {op(1),op(2),op(0x13,n),op(3,p),op(4,t),op(7),op(8),op(9),op(0x14,m),op(0x15,id),op(5),op(6),op(0x0b),op(0x0a),op(0x18),op(0x0c),op(0x0d),op(0x16),op(0x17,10),op(0x0e),op(0x0f),op(0x10),op(0xff)};}
void validate(const Program& p){check(p.size()==23,"program length");check(p==assemble(p[2]&MASK,p[3]&MASK,p[4]&MASK,p[8]&MASK,p[9]&MASK),"opcode/order/flags/branch");}
void append(Bytes& b,Word v,int n){for(int i=0;i<n;i++)b.push_back(U(v>>(8*i)));}
Word take(const Bytes& b,size_t o,int n){check(o<=b.size()&&size_t(n)<=b.size()-o,"truncated");Word v=0;for(int i=0;i<n;i++)v|=Word(b[o+i])<<(8*i);return v;}
Bytes serial(const Program& p){Bytes b;for(auto v:p)append(b,v,8);return b;}
Program parse(const Bytes& b){check(b.size()==184,"bytecode length");Program p;for(size_t i=0;i<b.size();i+=8)p.push_back(take(b,i,8));validate(p);return p;}
Bytes readbin(const fs::path& p){check(fs::file_size(p)==184,"file length");Bytes b(184);std::ifstream f(p,std::ios::binary);f.read((char*)b.data(),184);check(bool(f),"read");return b;}
void writebin(const fs::path& p,const Bytes& b){std::ofstream f(p,std::ios::binary);f.write((const char*)b.data(),b.size());check(bool(f),"write");}
// Fixed affine Q16.16 neuron per colour channel, known geometry as side information.
Bytes predict(const Bytes& g,Rect r){check(g.size()==size_t(r.w)*r.h*3,"prediction size");Bytes b(g.size());for(int y=0;y<r.h;y++)for(int x=0;x<r.w;x++)for(int c=0;c<3;c++){size_t i=(size_t(y)*r.w+x)*3+c;unsigned a=g[i],l=x?g[i-3]:a,u=y?g[i-size_t(r.w)*3]:a;b[i]=U((49152*a+8192*l+8192*u)/65536);}return b;}
// Sparse/dense XOR packet: mode:u8, size:u32 LE, then dense XOR or count:u32 + offset:u32/value:u8 pairs.
Bytes packet(const Bytes& t,const Bytes& p){auto r=encode(t,p);bool sparse=4+5*r.size()<t.size();Bytes b{U(sparse)};append(b,t.size(),4);if(sparse){append(b,r.size(),4);for(auto [i,v]:r){append(b,i,4);b.push_back(v);}}else for(size_t i=0;i<t.size();i++)b.push_back(t[i]^p[i]);return b;}
Residual unpack_packet(const Bytes& b,size_t n){check(b.size()>=5&&n<=S*S*3&&take(b,1,4)==n,"packet size");Residual r;if(b[0]==0){check(b.size()==5+n,"dense size");for(size_t i=0;i<n;i++)if(b[5+i])r.emplace_back(i,b[5+i]);}else{check(b[0]==1&&b.size()>=9,"packet mode");auto count=take(b,5,4);check(count<=n&&b.size()==9+5*count,"sparse size");for(size_t j=0;j<count;j++){size_t i=take(b,9+j*5,4);U v=b[13+j*5];check(i<n&&v&&(r.empty()||i>r.back().first),"offset/order");r.emplace_back(i,v);}}return r;}
struct VM{size_t pc=0;Word steps=0,n=0,p=0,t=0,cur=0,last=0,mode=0,tiles=0,pbytes=0;std::array<Wide,16> R{};bool loaded=false,verified=false,emitted=false,halted=false;Scene f{},ref{};Rect r{},region{};Bytes g,target,pred,pkt,decoded,out;Residual corrections;double raster=0,elapsed=0;std::ostream* trace=nullptr;
 void run(const Program& code,bool perturb=false){auto start=Clock::now();validate(code);while(!halted){check(pc<code.size()&&++steps<=100000,"instruction budget");size_t at=pc;Word w=code[pc++],i=w&MASK;unsigned o=w>>56;switch(o){
 case 1:loaded=true;break; // Host extracts/checks PDF assets; VM binds preloaded bytecode.
 case 2:check(loaded,"load first");validate(code);break;
 case 0x13:n=i;break;case 3:p=i;R[1]=p;break;case 4:t=i;R[2]=t;R[3]=Wide(p)*n+t;break;
 case 7:check(p<PAGES&&t<n,"domain");break;
 case 8:{auto cs=phase(int((t%T+37*p)%T));check(std::abs(cs.first)<=65536&&std::abs(cs.second)<=65536,"rotation");break;}
 case 9:f=scene(p,t,n);check(f.p.size()==208,"topology");break; // combined canonical scene/transform/project kernel
 case 0x14:mode=i;if(mode==2||mode==4)index(f);break;
 case 0x15:cur=i==ALL?0:i;last=i==ALL?NX*NY:cur+1;region=i==ALL?Rect{0,0,W,H}:tile(cur%NX,cur/NX);out.resize(size_t(region.w)*region.h*3);ref=scene(p,t,n);break;
 case 5:r=tile(cur%NX,cur/NX);R[4]=r.x;R[5]=r.y;R[6]=addr({p,t,r.x,r.y},n);R[7]=pack({p,t,r.x,r.y},n);R[8]=cur+Wide(NX)*NY*(Word(R[3])/16);check(eq(inv(R[6],n),{p,t,r.x,r.y})&&eq(unpack(R[7],n),{p,t,r.x,r.y}),"address");break;
 case 6:check(r.w>0&&r.h>0&&r.w<=S&&r.h<=S,"tile bounds");break;
 case 0x0b:{auto a=Clock::now();g=render(f,r,mode);raster+=us(a,Clock::now());target=g;if(perturb)target[(cur*13)%target.size()]^=0x5a;break;}
 case 0x0a:pred=predict(g,r);break;
 case 0x18:pkt=packet(target,pred);pbytes+=pkt.size();break;
 case 0x0c:corrections=unpack_packet(pkt,pred.size());break;
 case 0x0d:decoded=decode(predict(g,r),corrections);check(decoded==target,"codec mismatch");break;
 case 0x16:{auto expected=render(ref,r,0);if(perturb)expected[(cur*13)%expected.size()]^=0x5a;check(decoded==expected,"reference mismatch");for(int y=0;y<r.h;y++){auto off=(size_t(r.y-region.y+y)*region.w+r.x-region.x)*3;std::copy_n(decoded.begin()+size_t(y)*r.w*3,r.w*3,out.begin()+off);}tiles++;break;}
 case 0x17:if(++cur<last)pc=i;break;
 case 0x0e:check(tiles==last-((code[9]&MASK)==ALL?0:code[9]&MASK),"incomplete tiles");if(region.w==W&&region.h==H){auto expected=render(ref,region,0);check(!perturb&&expected==out,"full mismatch");}verified=true;R[14]=1;break;
 case 0x0f:check(verified,"unverified output");emitted=true;break;case 0x10:check(emitted,"emit first");break;case 0xff:check(emitted,"early halt");halted=true;break;default:throw std::runtime_error("opcode");}
 if(trace&&(steps<=19||at>=19))*trace<<steps<<','<<at<<','<<o<<','<<i<<','<<tiles<<'\n';
 }elapsed=us(start,Clock::now());}
};
int main(int argc,char**argv){try{
 if(argc==8&&std::string(argv[1])=="assemble"){auto id=std::string(argv[6])=="all"?ALL:num(argv[6]);writebin(argv[7],serial(assemble(profile(argv[2]),num(argv[3]),num(argv[4]),num(argv[5]),id)));return 0;}
 if(argc==5&&std::string(argv[1])=="run"){auto code=parse(readbin(argv[2]));VM v;std::ofstream tr(argv[4]);check(bool(tr),"trace");tr<<"step,pc,opcode_decimal,operand,committed_tiles\n";v.trace=&tr;v.run(code);save(argv[3],v.region,v.out);std::cout<<"PASS steps="<<v.steps<<" tiles="<<v.tiles<<" rgb_bytes="<<v.out.size()<<" fnv64="<<std::hex<<hash(v.out)<<std::dec<<'\n';return 0;}
 check(argc==3&&std::string(argv[1])=="test","usage: test DIR | assemble N PAGE FRAME MODE TILE_OR_all PROGRAM | run PROGRAM OUT.ppm TRACE.csv");fs::path d=argv[2];fs::create_directories(d);std::mt19937_64 rng(42);double train[5]{},hold[5]{},rt[5]{};int win=0;Word steps=0;int faults=0;std::ofstream tr(d/"vm_tuning.csv");tr<<"iteration,profile,page,frame,tile,phase,mode0_us,mode1_us,mode2_us,mode3_us,mode4_us,selected,all_equal\n";cache();
 for(auto n:{SMALL,LARGE})for(int j=0;j<500000;j++){Coord c{rng()%PAGES,rng()%n,int(rng()%W),int(rng()%H)};check(eq(inv(addr(c,n),n),c)&&eq(unpack(pack(c,n),n),c),"address round trip");}
 for(int k=0;k<1000;k++){Word n=k%2?LARGE:SMALL,p=rng()%PAGES,t=rng()%n,id=k%2?rng()%(NX*NY):(15+rng()%38)*NX+35+rng()%50;double times[5]{};Bytes reference;for(int j=0;j<5;j++){int m=(j+k)%5;VM v;v.run(parse(serial(assemble(n,p,t,m,id))),true);if(reference.empty())reference=v.out;else check(v.out==reference,"candidate mismatch");times[m]=v.elapsed;steps+=v.steps;if(k>=800)rt[m]+=v.raster;}for(int m=0;m<5;m++)(k<800?train:hold)[m]+=times[m];if(k<800)win=std::min_element(train,train+5)-train;tr<<k+1<<','<<n<<','<<p<<','<<t<<','<<id<<','<<(k<800?"tune":"holdout");for(auto v:times)tr<<','<<v;tr<<','<<win<<",1\n";
 auto bad=assemble(n,p,t,0,id);bad[18]^=1;bool reject=false;try{parse(serial(bad));}catch(const std::runtime_error&){reject=true;}check(reject,"bad branch");faults++;Bytes b{1,1,0,0,0,1,0,0,0,1,0,0,0,255};reject=false;try{unpack_packet(b,1);}catch(const std::runtime_error&){reject=true;}check(reject,"bad offset");faults++;}
 std::cout<<"iterations=1000 tune=800 holdout=200 vm_runs=5000 comparisons=4000 address_roundtrips=2000000 fault_rejections="<<faults<<" tuning_instructions="<<steps<<" PASS\n";for(int m=0;m<5;m++)std::cout<<"kernel="<<m<<" tune_vm_us="<<train[m]<<" holdout_vm_us="<<hold[m]<<" holdout_raster_us="<<rt[m]<<'\n';std::cout<<"winner="<<win<<" heldout_vm_speedup="<<hold[0]/hold[win]<<" heldout_raster_speedup="<<rt[0]/rt[win]<<std::endl;
 for(auto spec:std::array<std::array<Word,3>,4>{{{SMALL,0,0},{SMALL,999,35999},{LARGE,500,123456789},{LARGE,999,LARGE-1}}}){auto n=spec[0],p=spec[1],t=spec[2];auto code=assemble(n,p,t,win);VM v;v.run(parse(serial(code)));std::cout<<"frame="<<p<<':'<<t<<" profile="<<n<<" steps="<<v.steps<<" tiles="<<v.tiles<<" rgb_bytes="<<v.out.size()<<" packet_bytes="<<v.pbytes<<" vm_us="<<v.elapsed<<" fnv64="<<std::hex<<hash(v.out)<<std::dec<<" PASS"<<std::endl;if(p==999&&n==LARGE){writebin(d/"final.jxb",serial(code));save((d/"final.ppm").string(),v.region,v.out);}}
 std::cout<<"PASS\n";
 }catch(const std::exception& e){std::cerr<<"FAULT: "<<e.what()<<'\n';return 1;}}
