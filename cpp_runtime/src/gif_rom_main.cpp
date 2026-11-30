// JARVIS-X GIF-ROM v0.1: bounded native temporal state profile.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <chrono>
#include <thread>
namespace gifrom {
using U=std::uint64_t; using B=std::uint8_t; using Bytes=std::vector<B>;
using Point=std::pair<U,U>;
constexpr U N=1000000000000ULL, MAX_RES=2048, MAX_FRAMES=1200;
constexpr std::size_t MAX_FILE=64U*1024U*1024U;
void require(bool b,const char* m){if(!b) throw std::runtime_error(m);}
U mix(U x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
U hash(const Bytes& v){U h=14695981039346656037ULL;for(B b:v){h^=b;h*=1099511628211ULL;}return h;}
void put(Bytes& b,U n){for(unsigned i=0;i<8;++i)b.push_back(static_cast<B>(n>>(8*i)));}
struct Reader{
 const Bytes& b; std::size_t p=0;
 B get(){require(p<b.size(),"truncated");return b[p++];}
 U u(){U n=0;for(unsigned i=0;i<8;++i)n|=U(get())<<(8*i);return n;}
 void expect(B v){require(get()==v,"unexpected GIF profile byte");}
 void expect(const Bytes& v){for(B x:v)expect(x);}
};
struct State {
 U frame=0,seed=42,dx=0,dy=0; bool inv=false; std::set<Point> residual;
 Point base(U x,U y)const{require(x<N&&y<N,"coordinate");return {(x+N-dx)%N,(y+N-dy)%N};}
 bool at(U x,U y)const{auto p=base(x,y);return ((mix(seed^mix(p.first)^mix(p.second+0x1234ULL))&1)!=0)^inv^(residual.count(p)!=0);}
 void toggle(U x,U y){auto p=base(x,y);if(!residual.erase(p)){require(residual.size()<MAX_RES,"residual budget");residual.insert(p);}}
};
Bytes payload(const State& s){
 require(s.frame<MAX_FRAMES&&s.dx<N&&s.dy<N&&s.residual.size()<=MAX_RES,"state bounds");
 Bytes b={1};put(b,s.frame);put(b,s.seed);put(b,s.dx);put(b,s.dy);b.push_back(static_cast<B>(s.inv));put(b,s.residual.size());
 for(auto p:s.residual){require(p.first<N&&p.second<N,"residual bounds");put(b,p.first);put(b,p.second);}
 put(b,hash(b));return b;
}
State decode(const Bytes& b){
 Reader r{b};r.expect(1);State s;s.frame=r.u();s.seed=r.u();s.dx=r.u();s.dy=r.u();B inv=r.get();require(inv<=1,"flag");s.inv=inv!=0;U n=r.u();
 require(n<=MAX_RES,"residual budget");for(U i=0;i<n;++i){U x=r.u(),y=r.u();require(x<N&&y<N&&s.residual.emplace(x,y).second,"residual coordinate");}
 U checksum=r.u();require(r.p==b.size(),"trailing payload");Bytes prefix(b.begin(),b.end()-8);require(hash(prefix)==checksum,"checksum");require(payload(s)==b,"noncanonical");return s;
}
// Fixed native program: translate, NOT, then a sampled 5-input threshold neuron.
State next(State s){
 require(s.frame+1<MAX_FRAMES,"frame budget");++s.frame;s.dx=(s.dx+17)%N;s.dy=(s.dy+31)%N;s.inv=!s.inv;
 U x=mix(s.frame)%N,y=mix(s.frame+1)%N;
 unsigned sum=unsigned(s.at(x,y))+unsigned(s.at((x+1)%N,y))+unsigned(s.at((x+N-1)%N,y))+unsigned(s.at(x,(y+1)%N))+unsigned(s.at(x,(y+N-1)%N));
 if(s.at(x,y)!=(sum>=3))s.toggle(x,y);
 return s;
}
bool accept(State& current,const Bytes& candidate){
 try{State staged=decode(candidate);if(payload(next(current))!=candidate)return false;current=std::move(staged);return true;}catch(const std::runtime_error&){return false;}
}
// Strict GIF89a subset, 1x1 black/white preview, custom application extension.
// Standard GIF viewers display preview only; runtime consumes extension records.
const Bytes header={'G','I','F','8','9','a',1,0,1,0,0x80,0,0,0,0,0,255,255,255};
const Bytes app={0x21,0xff,11,'J','A','R','V','I','S','X','G','0','0','1'};
const Bytes gce={0x21,0xf9,4,0,2,0,0,0};
const Bytes image={0x2c,0,0,0,0,1,0,1,0,0,2,2};
void append(Bytes& a,const Bytes& b){a.insert(a.end(),b.begin(),b.end());}
void frame(Bytes& gif,const State& s){
 append(gif,app);auto p=payload(s);
 for(std::size_t i=0;i<p.size();){auto n=std::min<std::size_t>(255,p.size()-i);gif.push_back(static_cast<B>(n));for(std::size_t j=0;j<n;++j)gif.push_back(p[i++]);}
 gif.push_back(0);append(gif,gce);append(gif,image);gif.push_back(s.at(0,0)?0x4c:0x44);gif.push_back(1);gif.push_back(0);
}
std::vector<State> replay(const Bytes& gif){
 require(gif.size()<=MAX_FILE,"file budget");Reader r{gif};r.expect(header);std::vector<State> out;State current;
 while(true){
 B marker=r.get();if(marker==0x3b)break;require(out.size()<MAX_FRAMES,"frame budget");r.expect(app[1]);r.expect(Bytes(app.begin()+2,app.end()));require(marker==app[0],"extension");
 Bytes p;for(B n=r.get();n;n=r.get()){require(p.size()+n<=64+16*MAX_RES,"payload budget");for(unsigned i=0;i<n;++i)p.push_back(r.get());}
 if(out.empty()){require(p==payload(current),"genesis mismatch");}else require(accept(current,p),"CTR reject");
 r.expect(gce);r.expect(image);r.expect(current.at(0,0)?0x4c:0x44);r.expect(1);r.expect(0);out.push_back(current);
 }
 require(!out.empty()&&r.p==gif.size(),"invalid stream ending");return out;
}
Bytes run(U count){
 require(count>=1&&count<=MAX_FRAMES,"frame budget");State s;Bytes g=header;frame(g,s);
 for(U i=1;i<count;++i){auto p=payload(next(s));require(accept(s,p),"commit");frame(g,s);}
 g.push_back(0x3b);return g;
}
void tests(){
 State s; auto original=payload(s);auto good=payload(next(s));auto bad=good;bad[2]^=1;
 require(!accept(s,bad)&&payload(s)==original,"rollback corruption");
 State wrong=next(s);wrong.seed++;require(!accept(s,payload(wrong))&&payload(s)==original,"rollback semantic");
 require(accept(s,good),"valid commit");
 State a;a.toggle(N-1,N-1);auto b=a;b.dx=1;b.dy=1;b.inv=true;
 require(b.at(0,0)!=a.at(N-1,N-1),"wrap/invert");require(payload(decode(payload(a)))==payload(a),"exact residual");
 auto g=run(120);auto r=replay(g);require(r.size()==120&&r.back().frame==119,"replay");
 g.pop_back();bool rejected=false;try{(void)replay(g);}catch(const std::runtime_error&){rejected=true;}require(rejected,"truncation");
 std::cout<<"GIF-ROM selftest PASS: 120 frames, roundtrip, wrap, semantic/corrupt rollback, truncated GIF rejection\n";
}
}
int main(int argc,char** argv){
 using namespace gifrom;
 try{
 if(argc==2&&std::string(argv[1])=="--self-test"){tests();return 0;}
 if(argc==4&&std::string(argv[1])=="--emit"){
 std::size_t used=0;std::string arg=argv[2];U n=std::stoull(arg,&used);require(used==arg.size(),"frame count");auto g=run(n);auto states=replay(g);std::ofstream f(argv[3],std::ios::binary);f.write(reinterpret_cast<const char*>(g.data()),static_cast<std::streamsize>(g.size()));f.close();require(bool(f),"write failed");std::cout<<"verified_frames="<<states.size()<<" bytes="<<g.size()<<" logical_bits_per_frame=10^24\n";return 0;}
 if(argc==3&&std::string(argv[1])=="--replay"){
 std::ifstream f(argv[2],std::ios::binary|std::ios::ate);require(bool(f),"open failed");auto n=f.tellg();require(n>=0&&n<=static_cast<std::streamoff>(MAX_FILE),"file budget");f.seekg(0);Bytes g(static_cast<std::size_t>(n));f.read(reinterpret_cast<char*>(g.data()),static_cast<std::streamsize>(g.size()));require(bool(f),"read failed");auto states=replay(g);auto start=std::chrono::steady_clock::now();for(std::size_t i=0;i<states.size();++i){std::this_thread::sleep_until(start+std::chrono::nanoseconds(static_cast<long long>((i+1)*1000000000ULL/120)));}double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();std::cout<<"verified_frames="<<states.size()<<" scheduler_fps="<<static_cast<double>(states.size())/elapsed<<"\n";return 0;}
 std::cerr<<"usage: --self-test | --emit FRAMES FILE.gif | --replay FILE.gif\n";return 2;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
