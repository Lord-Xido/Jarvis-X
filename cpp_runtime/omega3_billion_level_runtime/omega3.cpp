// JARVIS-X Omega3: billion-level sparse geometric VM, C++17.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic omega3.cpp -o omega3
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using U=std::uint64_t; using B=std::uint8_t;
constexpr U DEPTH=1000000000ULL;
constexpr U VOLUME_EXP=3*DEPTH;
constexpr U MAX_RUNS=1000000, MAX_INS=1000000, MAX_CONST=10000;
void require(bool p,const char* msg){if(!p)throw std::runtime_error(msg);}
struct Run { U n; unsigned d; bool operator==(const Run& r)const{return n==r.n&&d==r.d;} bool operator<(const Run& r)const{return n!=r.n?n<r.n:d<r.d;} };
using Runs=std::vector<Run>;
void push(Runs& r,U n,unsigned d){if(!n)return; if(!r.empty()&&r.back().d==d)r.back().n+=n;else{require(r.size()<MAX_RUNS,"run limit");r.push_back({n,d});}}
void check(const Runs& r,unsigned base){U s=0;unsigned prev=base;for(auto q:r){require(q.n&&q.n<=DEPTH-s&&q.d<base&&q.d!=prev,"invalid RLE");s+=q.n;prev=q.d;}require(s==DEPTH,"wrong depth");}
struct Addr {
 Runs r; // little endian base-1000 digits, canonical RLE, exact full depth
 Addr():r{{DEPTH,0}}{}
 explicit Addr(Runs v):r(std::move(v)){check(r,1000);}
 bool operator==(const Addr& a)const{return r==a.r;}
 bool operator<(const Addr& a)const{return r<a.r;}
 static Addr small(U x,U y,U z){Runs a;U k=0;while(x||y||z){push(a,1,unsigned(x%10+10*(y%10)+100*(z%10)));x/=10;y/=10;z/=10;++k;}push(a,DEPTH-k,0);return Addr(a);}
 static Addr encode(const std::array<Runs,3>& a){for(auto& x:a)check(x,10);std::array<std::size_t,3> i{};std::array<U,3> left{a[0][0].n,a[1][0].n,a[2][0].n};Runs out;U total=0;while(total<DEPTH){U n=std::min({left[0],left[1],left[2]});push(out,n,a[0][i[0]].d+10*a[1][i[1]].d+100*a[2][i[2]].d);total+=n;for(unsigned j=0;j<3;++j){left[j]-=n;if(!left[j]&&total<DEPTH)left[j]=a[j][++i[j]].n;}}return Addr(out);}
 std::array<Runs,3> decode()const{std::array<Runs,3> a;for(auto q:r){push(a[0],q.n,q.d%10);push(a[1],q.n,q.d/10%10);push(a[2],q.n,q.d/100);}return a;}
 Addr shift(unsigned axis,int dir)const{require(axis<3&&(dir==1||dir==-1),"bad shift");unsigned p=axis==0?1:axis==1?10:100;bool carry=true;Runs out;for(auto q:r){if(!carry){push(out,q.n,q.d);continue;}unsigned v=q.d/p%10;if((dir==1&&v==9)||(dir==-1&&v==0)){unsigned w=dir==1?0:9;push(out,q.n,q.d-v*p+w*p);}else{unsigned w=unsigned(int(v)+dir);push(out,1,q.d-v*p+w*p);push(out,q.n-1,q.d);carry=false;}}return Addr(out);}
};
using Mem=std::map<Addr,U>; // absent cells have value zero
U load(const Mem& m,const Addr& a){auto it=m.find(a);return it==m.end()?0:it->second;}
void store(Mem& m,const Addr& a,U v){if(v)m.insert_or_assign(a,v);else m.erase(a);}
enum class Op:B{NOP,LI,MOV,ADD,XOR,MUL,SETA,SHIFT,LOAD,STORE,STENCIL,ASSERT,HALT};
struct Ins{Op op;B a=0,b=0,c=0;U imm=0;}; // 12 bytes on wire, not sizeof(Ins)
struct Program{std::vector<Addr> pool;std::vector<Ins> code;};
using Bytes=std::vector<B>;
void put(Bytes& b,U v,unsigned n){for(unsigned j=0;j<n;++j)b.push_back(B(v>>(8*j)));}
struct Reader{const Bytes& b;std::size_t i=0;U get(unsigned n){require(n<=b.size()-i,"truncated bytecode");U v=0;for(unsigned j=0;j<n;++j)v|=U(b[i++])<<(8*j);return v;}};
void validate(const Program& p){require(p.pool.size()<=MAX_CONST&&p.code.size()<=MAX_INS&&!p.code.empty(),"program limit");require(p.code.back().op==Op::HALT,"missing halt");for(std::size_t j=0;j<p.code.size();++j){auto i=p.code[j];require(unsigned(i.op)<=unsigned(Op::HALT)&&i.a<16&&i.b<16&&i.c<16,"bad opcode/register");if(i.op==Op::SETA)require(i.imm<p.pool.size(),"bad constant");if(i.op==Op::SHIFT)require(i.c<3&&i.imm<=1,"bad shift operand");if(i.op==Op::HALT)require(j+1==p.code.size(),"early halt");}}
Bytes encode(const Program& p){validate(p);Bytes b{'O','M','3',1};put(b,p.pool.size(),4);put(b,p.code.size(),4);for(auto& a:p.pool){put(b,a.r.size(),4);for(auto q:a.r){put(b,q.n,4);put(b,q.d,2);}}for(auto i:p.code){put(b,unsigned(i.op),1);put(b,i.a,1);put(b,i.b,1);put(b,i.c,1);put(b,i.imm,8);}return b;}
Program decode(const Bytes& b){Reader r{b};require(r.get(1)=='O'&&r.get(1)=='M'&&r.get(1)=='3'&&r.get(1)==1,"bad magic/version");U np=r.get(4),ni=r.get(4);require(np<=MAX_CONST&&ni<=MAX_INS,"program limit");Program p;for(U j=0;j<np;++j){U nr=r.get(4);require(nr&&nr<=MAX_RUNS&&nr<=(b.size()-r.i)/6,"bad run count");Runs a;for(U k=0;k<nr;++k){U n=r.get(4);unsigned d=unsigned(r.get(2));a.push_back({n,d});}p.pool.emplace_back(std::move(a));}require(ni<=(b.size()-r.i)/12,"bad instruction count");for(U j=0;j<ni;++j){Ins i;i.op=Op(r.get(1));i.a=B(r.get(1));i.b=B(r.get(1));i.c=B(r.get(1));i.imm=r.get(8);p.code.push_back(i);}require(r.i==b.size(),"trailing bytes");validate(p);return p;}
struct State{Mem m;std::array<U,16> w{};std::array<Addr,16> a{};bool operator==(const State& s)const{return m==s.m&&w==s.w&&a==s.a;}};
struct Result{State s;U instructions=0;};
Result execute(const Program& p,const State& prior){validate(p);Result r{prior,0};auto& w=r.s.w;auto& a=r.s.a;auto& m=r.s.m;for(auto i:p.code){++r.instructions;switch(i.op){
case Op::NOP:break;case Op::LI:w[i.a]=i.imm;break;case Op::MOV:w[i.a]=w[i.b];break;
case Op::ADD:w[i.a]=w[i.b]+w[i.c];break;case Op::XOR:w[i.a]=w[i.b]^w[i.c];break;case Op::MUL:w[i.a]=w[i.b]*w[i.c];break;
case Op::SETA:a[i.a]=p.pool.at(i.imm);break;case Op::SHIFT:a[i.a]=a[i.b].shift(i.c,i.imm?1:-1);break;
case Op::LOAD:w[i.a]=load(m,a[i.b]);break;case Op::STORE:store(m,a[i.a],w[i.b]);break;
case Op::STENCIL:{U v=load(m,a[i.b]);for(unsigned k=0;k<3;++k)for(int d:{-1,1})v^=load(m,a[i.b].shift(k,d));w[i.a]=v;break;}
case Op::ASSERT:require(w[i.a]==i.imm,"VM assertion failed");break;case Op::HALT:return r;}}throw std::runtime_error("no halt");}
// Inward optimizer: eliminate identities and replace arithmetic of known constants.
// Registers persist between epochs, so entry constants are deliberately unknown.
Program optimize(const Program& p){Program q;q.pool=p.pool;std::array<bool,16> known{};std::array<U,16> val{};for(auto i:p.code){if(i.op==Op::NOP||(i.op==Op::MOV&&i.a==i.b))continue;
 if(i.op==Op::ADD||i.op==Op::XOR||i.op==Op::MUL){if(known[i.b]&&known[i.c]){U x=val[i.b],y=val[i.c];i={Op::LI,i.a,0,0,i.op==Op::ADD?x+y:i.op==Op::XOR?x^y:x*y};}else if((i.op==Op::ADD||i.op==Op::XOR)&&known[i.c]&&val[i.c]==0){i={Op::MOV,i.a,i.b,0,0};} }
 switch(i.op){case Op::LI:known[i.a]=true;val[i.a]=i.imm;break;case Op::MOV:known[i.a]=known[i.b];val[i.a]=val[i.b];break;case Op::ADD:case Op::XOR:case Op::MUL:case Op::LOAD:case Op::STENCIL:known[i.a]=false;break;default:break;}
 if(i.op!=Op::MOV||i.a!=i.b)q.code.push_back(i);}validate(q);return q;}
struct Stats{U executed=0,skipped=0,ref_ops=0,opt_ops=0;};
// Exact fixed-point acceleration. No skipped independent work is claimed.
Stats inward(State& committed,const Program& source,U epochs,U budget=1000000){auto wire=encode(source);auto original=decode(wire);require(encode(original)==wire,"program roundtrip");auto candidate=original;for(unsigned k=0;k<32;++k){auto next=optimize(candidate);auto old=encode(candidate),now=encode(next);candidate=decode(now);if(old==now)break;require(k!=31,"optimizer did not converge");}
 Stats t;while(t.executed+t.skipped<epochs){require(t.executed<budget,"epoch budget exceeded");auto ref=execute(original,committed);auto opt=execute(candidate,committed);require(ref.s==opt.s,"CTR mismatch: rollback");for(auto& a:opt.s.a)require(Addr::encode(a.decode())==a,"address roundtrip failed");bool fixed=opt.s==committed;t.ref_ops+=ref.instructions;t.opt_ops+=opt.instructions;++t.executed;committed=std::move(opt.s);if(fixed){t.skipped=epochs-t.executed;break;}}return t;}
// C++ program builder: C++ statements assemble the VM's portable bytecode.
struct Builder{Program p;U address(const Addr& a){p.pool.push_back(a);return p.pool.size()-1;}Builder& emit(Op op,B a=0,B b=0,B c=0,U imm=0){p.code.push_back({op,a,b,c,imm});return *this;}Program finish(){emit(Op::HALT);validate(p);return p;}};
Program demo(){Addr origin;Builder b;U root=b.address(origin);return b.emit(Op::SETA,0,0,0,root).emit(Op::LI,1,0,0,7).emit(Op::LI,2,0,0,0).emit(Op::ADD,3,1,2).emit(Op::NOP).emit(Op::MOV,3,3).emit(Op::STORE,0,3).emit(Op::SHIFT,1,0,0,1).emit(Op::LI,4,0,0,3).emit(Op::STORE,1,4).emit(Op::STENCIL,5,0).emit(Op::ASSERT,5,0,0,4).finish();}
void tests(){unsigned checks=0;auto test=[&](bool v){require(v,"self-test failure");++checks;};Addr origin, maximum({{DEPTH,999}});test(Addr::encode(maximum.decode())==maximum);test(maximum.shift(0,1).shift(1,1).shift(2,1)==origin);test(origin.shift(0,-1).shift(1,-1).shift(2,-1)==maximum);
 for(unsigned d=0;d<1000;++d){Addr a=d?Addr({{1,d},{DEPTH-1,0}}):Addr();test(Addr::encode(a.decode())==a);}std::mt19937_64 rng(20261214);for(int j=0;j<2000;++j){U x=rng()%1000000,y=rng()%1000000,z=rng()%1000000;auto a=Addr::small(x,y,z);test(Addr::encode(a.decode())==a);for(unsigned axis=0;axis<3;++axis){test(a.shift(axis,1).shift(axis,-1)==a);auto p=std::array<U,3>{x,y,z};++p[axis];test(a.shift(axis,1)==Addr::small(p[0],p[1],p[2]));}}
 // Deep carry crosses 999,999,999 compressed digits.
 Addr deep({{DEPTH-1,9},{1,0}});test(deep.shift(0,1)==Addr({{DEPTH-1,0},{1,1}}));
 auto p=demo();
 auto bytes=encode(p);test(encode(decode(bytes))==bytes);for(std::size_t j=0;j<bytes.size();++j){Bytes trunc(bytes.begin(),bytes.begin()+j);bool failed=false;try{(void)decode(trunc);}catch(const std::runtime_error&){failed=true;}test(failed);}
 State s;auto t=inward(s,p,1000000000ULL);test(t.executed==2&&t.skipped==999999998ULL);test(load(s.m,origin)==7&&load(s.m,origin.shift(0,1))==3&&s.w[5]==4);test(t.opt_ops<t.ref_ops);
 // A failing transaction must not change the committed state.
 auto saved=s;Builder bad;auto f=bad.emit(Op::LI,5,0,0,99).emit(Op::STORE,0,5).emit(Op::ASSERT,5,0,0,100).finish();bool failed=false;try{inward(s,f,1);}catch(const std::runtime_error&){failed=true;}test(failed&&s==saved);
 // Non-fixed-point execution must not silently skip work.
 Builder inc;auto ip=inc.emit(Op::LI,1,0,0,1).emit(Op::ADD,0,0,1).finish();State counter;auto it=inward(counter,ip,1000);test(it.executed==1000&&it.skipped==0&&counter.w[0]==1000);
 // Differential tests against original on arbitrary entry register states.
 for(int j=0;j<1000;++j){Builder g;for(int k=0;k<64;++k){B a=B(rng()%16),b1=B(rng()%16),c=B(rng()%16);auto op=std::array<Op,6>{Op::LI,Op::ADD,Op::XOR,Op::MUL,Op::MOV,Op::NOP}[rng()%6];g.emit(op,a,b1,c,rng());}auto gp=g.finish();State st;for(auto& w:st.w)w=rng();test(execute(gp,st).s==execute(optimize(gp),st).s);}
 std::cout<<"PASS "<<checks<<" checks\nGeometry: (10^"<<DEPTH<<")^3 = 10^"<<VOLUME_EXP<<"\n"<<"Requested fixed-point epochs: 1000000000\nExecuted epochs: "<<t.executed<<"\nExactly skipped fixed-point epochs: "<<t.skipped<<"\nReference instructions: "<<t.ref_ops<<"\nOptimized instructions: "<<t.opt_ops<<"\nAllocated nonzero voxels: "<<s.m.size()<<"\nNon-fixed-point epochs executed: "<<it.executed<<"\nRollback: PASS\n";
}
int main(int argc,char** argv){try{
 if(argc==3&&std::string(argv[1])=="--emit-demo"){auto b=encode(demo());std::ofstream f(argv[2],std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),std::streamsize(b.size()));require(bool(f),"cannot write bytecode");std::cout<<"Wrote "<<b.size()<<" bytes\n";return 0;}
 if(argc==4&&std::string(argv[1])=="--run"){std::ifstream f(argv[2],std::ios::binary|std::ios::ate);require(bool(f),"cannot open bytecode");auto size=f.tellg();require(size>=0&&size<=64*1024*1024,"bytecode file limit");f.seekg(0);Bytes b(static_cast<std::size_t>(size));f.read(reinterpret_cast<char*>(b.data()),size);require(bool(f),"cannot read bytecode");std::string arg=argv[3];require(!arg.empty()&&arg.find_first_not_of("0123456789")==std::string::npos,"invalid epoch count");U epochs=std::stoull(arg);State s;auto t=inward(s,decode(b),epochs);std::cout<<"Committed executed="<<t.executed<<" fixed-point-skipped="<<t.skipped<<" nonzero-voxels="<<s.m.size()<<" reference-ops="<<t.ref_ops<<" optimized-ops="<<t.opt_ops<<'\n';for(unsigned i=0;i<16;++i)std::cout<<"r"<<i<<"="<<s.w[i]<<'\n';return 0;}
 require(argc==1||(argc==2&&std::string(argv[1])=="--self-test"),"usage: omega3 [--self-test | --emit-demo FILE | --run FILE EPOCHS]");auto start=std::chrono::steady_clock::now();tests();auto end=std::chrono::steady_clock::now();std::cout<<"Self-test elapsed ms: "<<std::chrono::duration<double,std::milli>(end-start).count()<<'\n';return 0;}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
