// JARVIS-X Omega3: C++17 reference VM. No external dependencies.
#include <array>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <limits>
#include <string>
#include <fstream>
#include <iterator>
using U=uint64_t; using B=std::vector<uint8_t>;
constexpr U N=1000000, K=18000000, P=1000000007, EXP=6000000000000ULL;
void ck(bool b,const char* m){if(!b)throw std::runtime_error(m);}
void put(B& b,U x,int n=8){for(int i=0;i<n;i++)b.push_back(uint8_t(x>>(8*i)));}
struct Reader{const B& b;size_t p=0; U get(int n=8){ck(p<=b.size()&&size_t(n)<=b.size()-p,"truncated");U x=0;for(int i=0;i<n;i++)x|=U(b[p++])<<(8*i);return x;} U count(U max){U x=get();ck(x<=max,"count limit");return x;}};
// A canonical sparse radix-N^3 address: (level, x+Ny+N^2z), sorted low to high.
using Addr=std::vector<std::pair<U,U>>;
U digit(U x,U y,U z){ck(x<N&&y<N&&z<N,"coordinate");return x+N*y+N*N*z;}
void valid(const Addr& a){U last=0;bool first=true;for(auto [l,d]:a){ck(l<K&&d>0&&d<N*N*N&&(first||last<l),"address");last=l;first=false;}}
void writeAddr(B& b,const Addr& a){valid(a);put(b,a.size());for(auto [l,d]:a){put(b,l,4);put(b,d);}}
Addr readAddr(Reader& r){Addr a;U n=r.count(std::min<U>(K,(r.b.size()-r.p)/12));while(n--){U l=r.get(4),d=r.get();a.emplace_back(l,d);}valid(a);return a;}
enum Op:uint8_t{LI=1,MOV,ADD,SUB,MUL,DIV,MOD,XOR,AND,OR,SHL,LT,JMP,JNZ,LOAD,STORE,ADDI,XORI,ADDMOD,HALT};
struct Ins{uint8_t op,a=0,b=0,c=0;U imm=0;};
struct State{std::array<U,16> r{};std::vector<Ins> code;std::vector<Addr> addresses;std::map<Addr,U> mem;};
void validate(const State&s){ck(!s.code.empty()&&s.code.size()<=1000000&&s.addresses.size()<=1000000&&s.mem.size()<=1000000,"size");for(const auto&a:s.addresses)valid(a);for(const auto& [a,v]:s.mem){valid(a);ck(v!=0,"noncanonical zero");}for(auto i:s.code){ck(i.op>=LI&&i.op<=HALT&&i.a<16&&i.b<16&&i.c<16,"instruction");if(i.op==JMP||i.op==JNZ)ck(i.imm<s.code.size(),"jump");if(i.op==LOAD||i.op==STORE)ck(i.imm<s.addresses.size(),"address index");}}
B serialize(const State&s){validate(s);B b;put(b,0x31564d584aULL);for(U v:s.r)put(b,v);put(b,s.code.size());for(auto i:s.code){put(b,i.op,1);put(b,i.a,1);put(b,i.b,1);put(b,i.c,1);put(b,i.imm);}put(b,s.addresses.size());for(auto&a:s.addresses)writeAddr(b,a);put(b,s.mem.size());for(auto&[a,v]:s.mem){writeAddr(b,a);put(b,v);}return b;}
State deserialize(const B& b){Reader r{b};ck(r.get()==0x31564d584aULL,"magic");State s;for(auto&v:s.r)v=r.get();U n=r.count(1000000);while(n--){Ins i{};i.op=r.get(1);i.a=r.get(1);i.b=r.get(1);i.c=r.get(1);i.imm=r.get();s.code.push_back(i);}n=r.count(1000000);while(n--)s.addresses.push_back(readAddr(r));n=r.count(1000000);while(n--){auto a=readAddr(r);U v=r.get();ck(s.mem.emplace(a,v).second,"duplicate");}ck(r.p==b.size(),"trailing bytes");validate(s);ck(serialize(s)==b,"noncanonical");return s;}
// 8x8x8 spatial tile. A spanning tree removes x, then y, then z.
// For i=x+8y+64z, parent(i)<i. Encode reverse, decode forward.
size_t parent(size_t i){return (i%8)?i-1:((i/8)%8)?i-8:i-64;}
B encode(const B& in){B out;put(out,in.size());out.insert(out.end(),in.begin(),in.end());for(size_t off=0;off<in.size();off+=512){size_t n=std::min<size_t>(512,in.size()-off);for(size_t i=n;i-->1;)out[8+off+i]^=out[8+off+parent(i)];}return out;}
B decode(const B& in){Reader r{in};U n=r.get();ck(n==in.size()-8,"encoded length");B out(in.begin()+8,in.end());for(size_t off=0;off<out.size();off+=512){size_t m=std::min<size_t>(512,out.size()-off);for(size_t i=1;i<m;i++)out[off+i]^=out[off+parent(i)];}return out;}
void run(State&s,U gas=1000000){validate(s);size_t pc=0;while(gas--){ck(pc<s.code.size(),"PC");auto i=s.code[pc++];U &a=s.r[i.a];U b=s.r[i.b],c=s.r[i.c];switch(i.op){case LI:a=i.imm;break;case MOV:a=b;break;case ADD:a=b+c;break;case SUB:a=b-c;break;case MUL:a=b*c;break;case DIV:ck(c!=0,"divide zero");a=b/c;break;case MOD:ck(c!=0,"mod zero");a=b%c;break;case XOR:a=b^c;break;case AND:a=b&c;break;case OR:a=b|c;break;case SHL:ck(c<64,"shift");a=b<<c;break;case LT:a=b<c;break;case JMP:pc=i.imm;break;case JNZ:if(a)pc=i.imm;break;case LOAD:{auto it=s.mem.find(s.addresses[i.imm]);a=it==s.mem.end()?0:it->second;break;}case STORE:if(a)s.mem[s.addresses[i.imm]]=a;else s.mem.erase(s.addresses[i.imm]);break;case ADDI:a+=i.imm;break;case XORI:a^=i.imm;break;case ADDMOD:a=(a%P+i.imm%P)%P;break;case HALT:return;default:throw std::runtime_error("opcode");}}throw std::runtime_error("gas exhausted");}
// An external trusted reference is required for corruption detection.
State verifiedDecode(const B& e,const B& expected){B raw=decode(e);ck(raw==expected,"reference mismatch");State s=deserialize(raw);ck(encode(serialize(s))==e,"reencode mismatch");return s;}
void transaction(State& s,U gas=1000000,bool corrupt=false){B before=serialize(s);State staged=verifiedDecode(encode(before),before);run(staged,gas);B after=serialize(staged),e=encode(after);if(corrupt)e.back()^=1;State candidate=verifiedDecode(e,after);State reference=s;run(reference,gas);ck(serialize(candidate)==serialize(reference),"replay mismatch");s=std::move(candidate);}
U powmod(U a,U e,U p){U r=1%p;while(e){if(e&1)r=r*a%p;a=a*a%p;e>>=1;}return r;}
// Exact descriptors for finite n or 10^exponent. For the latter, exponent must be >=64.
struct Count{bool power;U n;bool positive()const{return power||n!=0;}U modp()const{return power?powmod(10,n,P):n%P;}U wrap()const{ck(!power||n>=64,"unsupported small power");return power?0:n;}U parity()const{return wrap()&1;}};
// Accept only independent register translations/XOR, once per register, followed by HALT.
// No jumps, memory operations, or mixed transformations on a register.
void fast(State& s,Count t){validate(s);std::array<bool,16> seen{};ck(s.code.back().op==HALT,"missing halt");for(size_t j=0;j+1<s.code.size();j++){auto i=s.code[j];ck((i.op==ADDI||i.op==XORI||i.op==ADDMOD)&&!seen[i.a],"not a certified kernel");seen[i.a]=true;}U w=t.wrap(),p=t.modp(),par=t.parity();if(!t.positive())return;for(size_t j=0;j+1<s.code.size();j++){auto i=s.code[j];U&a=s.r[i.a];if(i.op==ADDI)a+=i.imm*w;else if(i.op==XORI){if(par)a^=i.imm;}else a=(a%P+(i.imm%P)*p%P)%P;}}
void fastTransaction(State&s,Count t){B before=serialize(s);State candidate=verifiedDecode(encode(before),before);fast(candidate,t);B after=serialize(candidate);candidate=verifiedDecode(encode(after),after);s=std::move(candidate);}
U rng(U& x){x^=x<<13;x^=x>>7;x^=x<<17;return x;}
B readFile(const std::string& name){std::ifstream f(name,std::ios::binary|std::ios::ate);ck(bool(f),"open input");auto n=f.tellg();ck(n>=0&&n<=64*1024*1024,"file size limit");B b(static_cast<size_t>(n));f.seekg(0);if(n)ck(bool(f.read(reinterpret_cast<char*>(b.data()),n)),"read input");return b;}
void writeFile(const std::string& name,const B& b){std::ofstream f(name,std::ios::binary|std::ios::trunc);ck(bool(f),"open output");f.write(reinterpret_cast<const char*>(b.data()),b.size());ck(bool(f),"write output");}
State demo(){State s;s.addresses={Addr{},Addr{{K-1,digit(N-1,N-1,N-1)}}};s.code={{LI,0,0,0,7},{LI,1,0,0,9},{MUL,2,0,1},{STORE,2,0,0,1},{LOAD,3,0,0,1},{ADD,4,2,3},{HALT}};return s;}
State kernel(){State k;k.r[0]=123;k.r[1]=456;k.r[2]=789;k.code={{ADDI,0,0,0,17},{XORI,1,0,0,0x55},{ADDMOD,2,0,0,19},{HALT}};return k;}
int main(int argc,char**argv){try{
if(argc>1){std::string cmd=argv[1];if(cmd=="--help"){std::cout<<"--emit-demo OUT | --emit-kernel OUT | --run IN OUT | --fast IN OUT | --inspect IN | --encode RAW OUT | --decode IN RAW\nNo arguments: self-test. Files are canonical encoded VM states; --fast uses T=10^6000000000000. Input files must be trusted.\n";return 0;}if((cmd=="--emit-demo"||cmd=="--emit-kernel")&&argc==3){writeFile(argv[2],encode(serialize(cmd=="--emit-demo"?demo():kernel())));return 0;}if(cmd=="--encode"&&argc==4){B raw=readFile(argv[2]);deserialize(raw);writeFile(argv[3],encode(raw));return 0;}if(cmd=="--decode"&&argc==4){B raw=decode(readFile(argv[2]));deserialize(raw);writeFile(argv[3],raw);return 0;}if(((cmd=="--run"||cmd=="--fast")&&argc==4)||(cmd=="--inspect"&&argc==3)){State s=deserialize(decode(readFile(argv[2])));if(cmd=="--run")transaction(s);if(cmd=="--fast")fastTransaction(s,{true,EXP});if(cmd!="--inspect")writeFile(argv[3],encode(serialize(s)));for(size_t i=0;i<s.r.size();i++)std::cout<<"R"<<i<<"="<<s.r[i]<<" ";std::cout<<"\nallocated_words="<<s.mem.size()<<"\n";return 0;}throw std::runtime_error("invalid command; see --help");}
auto start=std::chrono::steady_clock::now();U seed=0x83abc3456ULL;U addressChecks=0;for(U i=0;i<1000000;i++){U x=rng(seed)%N,y=rng(seed)%N,z=rng(seed)%N,d=digit(x,y,z);ck(d%N==x&&(d/N)%N==y&&d/(N*N)==z,"radix");addressChecks++;}
U codecBytes=0;for(size_t n=0;n<=1024;n++){B b(n);for(auto&v:b)v=rng(seed);ck(decode(encode(b))==b,"codec");codecBytes+=n;}
State s;s.addresses={Addr{},Addr{{K-1,digit(N-1,N-1,N-1)}}};s.code={{LI,0,0,0,7},{LI,1,0,0,9},{MUL,2,0,1},{STORE,2,0,0,1},{LOAD,3,0,0,1},{ADD,4,2,3},{HALT}};transaction(s);ck(s.r[2]==63&&s.r[3]==63&&s.r[4]==126&&s.mem.at(s.addresses[1])==63,"program result");
U faults=0;B snapshot=serialize(s),enc=encode(snapshot);for(size_t j=0;j<enc.size();j++){B bad=enc;bad[j]^=1;bool caught=false;try{verifiedDecode(bad,snapshot);}catch(const std::exception&){caught=true;}ck(caught,"fault missed");faults++;}
try{transaction(s,1000000,true);throw 42;}catch(const std::exception&){ck(serialize(s)==snapshot,"rollback");}
State loop;loop.code={{JMP,0,0,0,0}};B prior=serialize(loop);try{transaction(loop,16);throw 42;}catch(const std::exception&){ck(serialize(loop)==prior,"gas rollback");}
State k;k.r[0]=123;k.r[1]=456;k.r[2]=789;k.code={{ADDI,0,0,0,17},{XORI,1,0,0,0x55},{ADDMOD,2,0,0,19},{HALT}};
U cases=0,iterations=0;for(U j=0;j<256;j++){State a=k,b=k;for(int i=0;i<3;i++)a.r[i]=b.r[i]=rng(seed);U n=rng(seed)%1024;for(U z=0;z<n;z++)run(a);fastTransaction(b,{false,n});ck(serialize(a)==serialize(b),"shortcut equivalence");cases++;iterations+=n;}
State unsupported=s;try{fastTransaction(unsupported,{true,EXP});throw 42;}catch(const std::exception&){ck(serialize(unsupported)==snapshot,"unsupported mutation");}
fastTransaction(k,{true,EXP});ck(k.r[0]==123&&k.r[1]==456&&k.r[2]==(789+19*powmod(10,EXP,P))%P,"huge result");
std::cout<<"address_round_trips="<<addressChecks<<"\ncodec_cases=1025\ncodec_input_bytes="<<codecBytes<<"\nreference_faults_rejected="<<faults<<"\ntransaction_rollback=PASS\ngas_rollback=PASS\nunsupported_shortcut_rejected=PASS\nfinite_equivalence_cases="<<cases<<"\nexplicit_kernel_iterations="<<iterations<<"\nvirtual_iterations=10^"<<EXP<<"\nT_mod_1000000007="<<powmod(10,EXP,P)<<"\nR0="<<k.r[0]<<" R1="<<k.r[1]<<" R2="<<k.r[2]<<"\nspatial_demo_R4="<<s.r[4]<<"\nstatus=PASS\nseconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";

return 0;}catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}catch(...){std::cerr<<"FAIL: expected rejection missing\n";return 1;}}
