// JARVIS-X Omega^3: reference inward verification VM, C++17 + Boost headers.
// Build: g++ -std=c++17 -O2 -Wall -Wextra jarvis_x_inward_vm.cpp -o jarvis_x_vm
#include <boost/multiprecision/cpp_int.hpp>
#include <array>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using boost::multiprecision::cpp_int;
using U = std::uint64_t;
using Bytes = std::vector<std::uint8_t>;
using Pos = std::array<cpp_int,3>;
constexpr unsigned AXIS_BITS=39864, KEY_BYTES=14949;
const cpp_int N=[] { cpp_int n=1; for(int i=0;i<12000;++i)n*=10; return n; }();
void require(bool ok,const char* why){ if(!ok)throw std::runtime_error(why); }
cpp_int wrap(cpp_int n){ n%=N; if(n<0)n+=N; return n; }
// Fixed-width little-endian Morton: output bit 3*i+a = axis a bit i.
Bytes encode_pos(const Pos& p){
    Bytes k(KEY_BYTES,0);
    for(unsigned a=0;a<3;++a){
        require(p[a]>=0 && p[a]<N,"axis range");
        Bytes b; export_bits(p[a],std::back_inserter(b),8,false);
        for(unsigned i=0;i<b.size();++i)for(unsigned j=0;j<8;++j)
            if((b[i]>>j)&1u){ unsigned q=3*(8*i+j)+a; k[q/8]|=std::uint8_t(1u<<(q%8)); }
    }
    return k;
}
Pos decode_pos(const Bytes& k){
    require(k.size()==KEY_BYTES,"key width");
    std::array<Bytes,3> b; for(auto& v:b)v.resize(AXIS_BITS/8);
    for(unsigned i=0;i<k.size();++i)if(k[i])for(unsigned j=0;j<8;++j)if((k[i]>>j)&1u){
        unsigned q=8*i+j, a=q%3, bit=q/3; b[a][bit/8]|=std::uint8_t(1u<<(bit%8));
    }
    Pos p{}; for(unsigned a=0;a<3;++a){ import_bits(p[a],b[a].begin(),b[a].end(),8,false); require(p[a]<N,"invalid Morton axis"); }
    return p;
}
struct State{
    U pc=0; bool halted=false; std::array<U,8> r{}; Pos p{};
    std::map<Bytes,U> mem; // canonical sparse, absent = zero
};
void put(Bytes& b,U x){ for(unsigned i=0;i<8;++i)b.push_back(std::uint8_t(x>>(8*i))); }
struct Reader{
    const Bytes& b; std::size_t i=0;
    std::uint8_t byte(){require(i<b.size(),"truncated");return b[i++];}
    U u64(){ U x=0; for(unsigned j=0;j<8;++j)x|=U(byte())<<(8*j); return x; }
    Bytes take(std::size_t n){require(n<=b.size()-i,"truncated field"); Bytes v(b.begin()+i,b.begin()+i+n); i+=n; return v;}
};
Bytes encode(const State& s){
    Bytes b{'J','X','3','D',1}; put(b,s.pc); b.push_back(s.halted); for(U x:s.r)put(b,x);
    auto k=encode_pos(s.p); b.insert(b.end(),k.begin(),k.end()); put(b,s.mem.size());
    for(const auto& [a,v]:s.mem){require(a.size()==KEY_BYTES && v!=0,"noncanonical memory"); b.insert(b.end(),a.begin(),a.end());put(b,v);}
    return b;
}
State decode(const Bytes& b){
    Reader r{b}; require(r.take(5)==Bytes({'J','X','3','D',1}),"header");
    State s; s.pc=r.u64(); auto h=r.byte(); require(h<=1,"halt flag"); s.halted=h;
    for(auto& x:s.r)x=r.u64();
    s.p=decode_pos(r.take(KEY_BYTES)); U n=r.u64();
    require(n<=(b.size()-r.i)/(KEY_BYTES+8),"memory count");
    Bytes prev; for(U i=0;i<n;++i){auto k=r.take(KEY_BYTES); (void)decode_pos(k); U v=r.u64();
        require(v!=0 && (i==0 || prev<k),"noncanonical memory entry"); s.mem.emplace(k,v);prev=std::move(k);}
    require(r.i==b.size(),"trailing bytes"); return s;
}
enum Op:std::uint8_t{LI,ADD,XOR,MOVE_POS,MOVE_NEG,STORE,LOAD,HALT};
struct Ins{Op op; std::uint8_t a; U imm;};
void check_ins(const Ins& i){
    require(i.op<=HALT && i.a<8,"invalid opcode/register");
    if(i.op==MOVE_POS || i.op==MOVE_NEG)require(i.a<3,"invalid axis");
    if(i.op==LOAD || i.op==STORE)require(i.imm==0,"noncanonical operand");
    if(i.op==HALT)require(i.a==0 && i.imm==0,"noncanonical halt");
}
Bytes program_bytes(const std::vector<Ins>& p){Bytes b; for(auto i:p){check_ins(i);b.push_back(i.op);b.push_back(i.a);put(b,i.imm);}return b;}
std::vector<Ins> read_program(const Bytes& b){require(b.size()%10==0,"program width");Reader r{b};std::vector<Ins> p;while(r.i<b.size()){auto op=r.byte();auto a=r.byte();auto v=r.u64();Ins i{static_cast<Op>(op),a,v};check_ins(i);p.push_back(i);}return p;}
U load(const State& s,const Bytes& k){auto i=s.mem.find(k);return i==s.mem.end()?0:i->second;}
void store(State& s,const Bytes& k,U v){if(v)s.mem[k]=v;else s.mem.erase(k);}
struct Undo{Ins ins; U old=0; U pc=0; bool halted=false;};
Undo forward(State& s,const Ins& i){
    check_ins(i);require(!s.halted && s.pc!=UINT64_MAX,"cannot execute");
    Undo u{i,0,s.pc,s.halted};
    switch(i.op){
      case LI:u.old=s.r[i.a];s.r[i.a]=i.imm;break;
      case ADD:s.r[i.a]+=i.imm;break;
      case XOR:s.r[i.a]^=i.imm;break;
      case MOVE_POS:s.p[i.a]=wrap(s.p[i.a]+i.imm);break;
      case MOVE_NEG:s.p[i.a]=wrap(s.p[i.a]-i.imm);break;
      case STORE:{auto k=encode_pos(s.p);u.old=load(s,k);store(s,k,s.r[i.a]);break;}
      case LOAD:u.old=s.r[i.a];s.r[i.a]=load(s,encode_pos(s.p));break;
      case HALT:s.halted=true;break;
    }
    ++s.pc;return u;
}
void inverse(State& s,const Undo& u){
    const auto& i=u.ins;require(s.pc==u.pc+1,"undo order");
    switch(i.op){
      case LI:case LOAD:s.r[i.a]=u.old;break;
      case ADD:s.r[i.a]-=i.imm;break;
      case XOR:s.r[i.a]^=i.imm;break;
      case MOVE_POS:s.p[i.a]=wrap(s.p[i.a]-i.imm);break;
      case MOVE_NEG:s.p[i.a]=wrap(s.p[i.a]+i.imm);break;
      case STORE:store(s,encode_pos(s.p),u.old);break;
      case HALT:break;
    }
    s.pc=u.pc;s.halted=u.halted;
}
// Trusted reference VM, exact comparison, then inverse and replay. No commit on failure.
Undo transaction(State& committed,const Ins& i,int fault=0){
    const auto before=encode(committed); State candidate=committed;
    auto u=forward(candidate,i); const auto expected=encode(candidate); auto wire=expected;
    if(fault==1)wire[14]^=1; // valid but incorrect register value
    if(fault==2)wire.pop_back(); // malformed frame
    State decoded=decode(wire);
    require(encode(decoded)==expected,"state mismatch");
    State previous=decoded; inverse(previous,u); require(encode(previous)==before,"inverse mismatch");
    forward(previous,i);require(encode(previous)==expected,"replay mismatch");
    committed=std::move(decoded);return u;
}
int selftest(){try{
    require(boost::multiprecision::msb(N-1)+1==AXIS_BITS,"axis bits");
    std::mt19937_64 rng(20261215); unsigned coords=0, tx=0, rejected=0;
    const std::vector<Pos> edges{{0,0,0},{N-1,N-1,N-1},{N-1,0,1},{1,N-1,0}};
    for(auto p:edges){require(decode_pos(encode_pos(p))==p,"edge codec");++coords;}
    for(int j=0;j<32;++j){Pos p{};for(auto& a:p){do{Bytes raw(AXIS_BITS/8);for(auto& b:raw)b=std::uint8_t(rng());import_bits(a,raw.begin(),raw.end(),8,false);}while(a>=N);}require(decode_pos(encode_pos(p))==p,"random codec");++coords;}
    // 3D wrap, arithmetic, memory at a distant corner, overwrite, zero deletion, and halt.
    const std::vector<Ins> source{{MOVE_NEG,0,1},{MOVE_NEG,1,1},{MOVE_NEG,2,1},
      {LI,0,42},{STORE,0,0},{ADD,0,8},{XOR,0,3},{STORE,0,0},{LOAD,1,0},
      {LI,2,0},{STORE,2,0},{LOAD,3,0},{MOVE_POS,0,1},{MOVE_POS,1,1},{MOVE_POS,2,1},
      {LI,4,99},{STORE,4,0},{HALT,0,0}};
    const auto code=program_bytes(source); auto prog=read_program(code);require(program_bytes(prog)==code,"bytecode roundtrip");
    State s;const auto initial=encode(s);std::vector<Undo> journal;
    const auto trace=[&](const char* phase,const Ins& i){ std::cout<<"TRACE "<<phase<<" "<<s.pc<<" "<<unsigned(i.op)<<" "<<unsigned(i.a)<<" "<<i.imm; for(const auto& a:s.p)std::cout<<" "<<(a==0?0:1); std::cout<<" "<<s.r[0]<<" "<<s.r[1]<<" "<<s.mem.size()<<"\n"; };
    for(auto i:prog){journal.push_back(transaction(s,i));++tx;trace("FORWARD",i);}
    require(s.halted && s.pc==18 && s.p==Pos{0,0,0} && s.r[0]==49 && s.r[1]==49 && s.r[3]==0 && s.mem.size()==1 && load(s,encode_pos(s.p))==99,"independent expected final state");
    const auto final=encode(s); std::cout<<"Program bytes: "<<code.size()<<"; final frame bytes: "<<final.size()<<"\n";
    for(auto i=journal.rbegin();i!=journal.rend();++i){inverse(s,*i);trace("REVERSE",i->ins);}
    require(encode(s)==initial,"full unwind");for(auto i:prog)transaction(s,i);require(encode(s)==final,"full replay");
    State t;const auto clean=encode(t);for(int f=1;f<=2;++f){try{transaction(t,{LI,0,42},f);}catch(const std::runtime_error&){++rejected;}require(encode(t)==clean,"fault modified committed state");}require(rejected==2,"fault not rejected");
    std::vector<Undo> random_journal;for(int j=0;j<128;++j){auto op=static_cast<Op>(rng()%7);auto a=std::uint8_t(rng()%8);U v=rng();if(op==MOVE_POS || op==MOVE_NEG)a%=3;if(op==STORE || op==LOAD)v=0;random_journal.push_back(transaction(t,{op,a,v}));++tx;}
    for(auto i=random_journal.rbegin();i!=random_journal.rend();++i){inverse(t,*i);}
    require(encode(t)==clean,"random unwind");
    std::cout<<"Axis bits: "<<AXIS_BITS<<"; Morton bits: "<<3*AXIS_BITS<<"; key bytes: "<<KEY_BYTES<<"\n"
             <<"Coordinate roundtrips: "<<coords<<"/36\nVerified primary transactions: "<<tx<<"/146\n"
             <<"Bytecode roundtrip: PASS\nExpected final state: PASS\nFull unwind/replay: PASS\nRandom unwind: PASS\nInjected faults rejected without commit: "<<rejected<<"/2\nALL CHECKS PASSED\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}

static const Bytes boot_rom{4,0,1,0,0,0,0,0,0,0,4,1,1,0,0,0,0,0,0,0,4,2,1,0,0,0,0,0,0,0,0,0,42,0,0,0,0,0,0,0,5,0,0,0,0,0,0,0,0,0,1,0,8,0,0,0,0,0,0,0,2,0,3,0,0,0,0,0,0,0,5,0,0,0,0,0,0,0,0,0,6,1,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0,5,2,0,0,0,0,0,0,0,0,6,3,0,0,0,0,0,0,0,0,3,0,1,0,0,0,0,0,0,0,3,1,1,0,0,0,0,0,0,0,3,2,1,0,0,0,0,0,0,0,0,4,99,0,0,0,0,0,0,0,5,4,0,0,0,0,0,0,0,0,7,0,0,0,0,0,0,0,0,0};

// Standalone boot loader: default executes embedded ROM, external files opt-in.
constexpr std::size_t MAX_PROGRAM_BYTES = 10000; // 1000 straight-line instructions
Bytes read_file(const std::string& path){
    std::ifstream f(path, std::ios::binary|std::ios::ate);
    require(bool(f),"cannot open bytecode"); auto n=f.tellg();
    require(n>0 && n<=std::streamoff(MAX_PROGRAM_BYTES),"bytecode size limit");
    Bytes b(static_cast<std::size_t>(n)); f.seekg(0);
    require(bool(f.read(reinterpret_cast<char*>(b.data()),n)),"bytecode read failed");return b;
}
int boot(const Bytes& code){
    require(!code.empty() && code.size()<=MAX_PROGRAM_BYTES,"program size");
    auto p=read_program(code);require(p.back().op==HALT,"missing terminal HALT");
    for(std::size_t j=0;j+1<p.size();++j)require(p[j].op!=HALT,"premature HALT");
    require(program_bytes(p)==code,"bytecode roundtrip");
    State s; auto initial=encode(s); std::vector<Undo> journal;
    for(const auto& i:p){journal.push_back(transaction(s,i));}
    require(s.halted && s.pc==p.size(),"execution did not halt correctly");
    const auto final=encode(s);
    if(code==boot_rom){require(s.p==Pos{0,0,0} && s.r==std::array<U,8>{49,49,0,0,99,0,0,0} && s.mem.size()==1 && load(s,encode_pos(s.p))==99,"boot ROM expected result");}
    for(auto it=journal.rbegin();it!=journal.rend();++it)inverse(s,*it);
    require(encode(s)==initial,"full unwind mismatch");
    for(const auto& i:p)transaction(s,i);
    require(encode(s)==final,"full replay mismatch");
    std::cout<<"JARVIS-X Omega^3 standalone boot\n"
             <<"Logical positions: 10^36000\n"
             <<"Bytecode bytes: "<<code.size()<<"\n"
             <<"Committed instructions: "<<s.pc<<"\n"
             <<"Registers:";for(U x:s.r)std::cout<<" "<<x;
    std::cout<<"\nPopulated memory words: "<<s.mem.size()<<"\n"
             <<"Current word: "<<load(s,encode_pos(s.p))<<"\n"
             <<"Canonical final state bytes: "<<final.size()<<"\n"
             <<"Instruction verification: PASS\nFull unwind: PASS\nFull replay: PASS\nHALT: PASS\n";
    return 0;
}
int main(int argc,char** argv){try{
    if(argc==1)return boot(boot_rom);
    std::string arg=argv[1];
    if(argc==2 && arg=="--selftest")return selftest();
    if(argc==3 && arg=="--run")return boot(read_file(argv[2]));
    if(argc==2 && arg=="--help"){std::cout<<"Usage: jarvis_x_autoexec.bin [--selftest | --run FILE | --help]\n";return 0;}
    throw std::runtime_error("invalid arguments; use --help");
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
