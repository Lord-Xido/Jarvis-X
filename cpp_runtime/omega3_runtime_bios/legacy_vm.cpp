#include <array>
#include <vector>
#include <map>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <chrono>
#include <openssl/sha.h>
using B=uint8_t; using U=uint64_t; using Tile=std::array<B,512>; using Mem=std::map<U,Tile>; using Rom=std::array<B,1024>;
constexpr U AX=10000, SIDE=1250, PERIOD=2040, BASE=1000000, EXP=1000000;
void check(bool ok,const char* msg){if(!ok) throw std::runtime_error(msg);}
U powmod(U a,U b,U m){U r=1%m;for(;b;b>>=1,a=a*a%m)if(b&1)r=r*a%m;return r;}
U addr(U x,U y,U z){check(x<AX&&y<AX&&z<AX,"coordinate out of bounds");return x+AX*y+AX*AX*z;}
U tilekey(U x,U y,U z){check(x<SIDE&&y<SIDE&&z<SIDE,"tile out of bounds");return x+SIDE*y+SIDE*SIDE*z;}
B gf(B a,B b){B r=0;for(int i=0;i<8;++i){if(b&1)r^=a;b>>=1;bool hi=a&128;a=B(a<<1);if(hi)a^=0x1b;}return r;}
// Independent polynomial product/reduction for oracle.
B gf_ref(B a,B b){unsigned r=0;for(int i=0;i<8;++i)if(b&(1u<<i))r^=unsigned(a)<<i;for(int i=14;i>=8;--i)if(r&(1u<<i))r^=0x11bu<<(i-8);return B(r);}
B gf_pow(B a,U n){B r=1;for(;n;n>>=1,a=gf(a,a))if(n&1)r=gf(r,a);return r;}
Tile step_ref(const Tile& a){Tile b{};for(int z=0;z<8;++z)for(int y=0;y<8;++y)for(int x=0;x<8;++x){int i=x+8*y+64*z;B v=a[i];if(x)v^=a[i-1];if(y)v^=a[i-8];if(z)v^=a[i-64];b[i]=gf_ref(3,v);}return b;}
Tile skip(Tile a,U n){ // Frobenius powers of I+Sx+Sy+Sz, zero-boundary.
 for(int d=1;d<8;d*=2)if(n&d){Tile b{};for(int z=0;z<8;++z)for(int y=0;y<8;++y)for(int x=0;x<8;++x){int i=x+8*y+64*z;B v=a[i];if(x>=d)v^=a[i-d];if(y>=d)v^=a[i-8*d];if(z>=d)v^=a[i-64*d];b[i]=v;}a=b;}
 B factor=gf_pow(3,n%255);for(B&v:a)v=gf(factor,v);return a;
}
void append64(std::vector<B>&b,U n){for(int i=0;i<8;++i)b.push_back(B(n>>(8*i)));}
std::string sha(const std::vector<B>& v){unsigned char h[32];SHA256(v.data(),v.size(),h);std::ostringstream s;for(B x:h)s<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(x);return s.str();}
std::vector<B> serial(const Mem&m){std::vector<B>b;for(auto&kv:m){append64(b,kv.first);b.insert(b.end(),kv.second.begin(),kv.second.end());}return b;}
std::string root(const Mem&m){return sha(serial(m));}
U rng(U& x){x^=x<<13;x^=x>>7;x^=x<<17;return x;}
Mem seed(){Mem m;U r=0xcab123456789abcdULL;for(int j=0;j<64;++j){U k=j==0?0:j==63?tilekey(1249,1249,1249):tilekey((j*17)%1250,(j*71)%1250,(j*131)%1250);Tile t{};for(auto&b:t)b=B(rng(r));m.emplace(k,t);}check(m.size()==64,"seed collision");return m;}
enum Op:B{LOAD=1,HORIZON=2,ADVANCE=3,VERIFY=4,COMMIT=5,HALT=6};
Rom make_rom(){Rom r{};for(int i=0;i<6;++i)r[i*16]=B(i+1); // fixed record sequence, reserved zero bytes
 for(int i=0;i<8;++i){r[16+8+i]=B(BASE>>(8*i));r[32+8+i]=B(EXP>>(8*i));}return r;}
U arg(const Rom&r,int pc){U n=0;for(int i=0;i<8;++i)n|=U(r[pc*16+8+i])<<(8*i);return n;}
void write(const char* p,const std::vector<B>&v){std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size());check(bool(f),"write failure");}
Rom read_rom(const char*p){Rom r{};std::ifstream f(p,std::ios::binary);f.read(reinterpret_cast<char*>(r.data()),r.size());check(f.gcount()==1024&&f.peek()==EOF,"ROM length");check(r==make_rom(),"invalid or unsupported ROM");return r;}
int main(int argc,char**argv){try{
 bool fault=argc==2&&std::string(argv[1])=="--fault";
 if(argc==2&&std::string(argv[1])=="--make-rom"){auto r=make_rom();write("engine.rom",{r.begin(),r.end()});return 0;}
 auto rom=read_rom("engine.rom"); std::cout<<"rom_bytes=1024\nrom_sha256="<<sha({rom.begin(),rom.end()})<<"\n";
 // Tests: field product, exact 255 order, address bounds, literal/skip equality.
 for(int a=0;a<256;++a)for(int b=0;b<256;++b)check(gf(B(a),B(b))==gf_ref(B(a),B(b)),"field mismatch");
 check(gf_pow(3,255)==1&&gf_pow(3,85)!=1&&gf_pow(3,51)!=1&&gf_pow(3,15)!=1,"field order");
 check(addr(9999,9999,9999)==999999999999ULL,"last address");bool rejected=false;try{addr(10000,0,0);}catch(...){rejected=true;}check(rejected,"bounds failure");
 auto testmem=seed();Tile initial=testmem.begin()->second,ref=initial;for(U n=0;n<=256;++n){check(skip(initial,n)==ref,"literal mismatch");ref=step_ref(ref);}check(skip(initial,PERIOD)==initial,"period mismatch");
 std::cout<<"field_pair_tests=65536\nliteral_skip_tests=257\naddress_boundary_test=pass\n";
 Mem committed,candidate;U residue=0;bool valid=false;std::string before;double elapsed=0,verification=0;
 for(int pc=0;pc<64;++pc){switch(rom[pc*16]){
 case LOAD: committed=seed();before=root(committed);break;
 case HORIZON: residue=powmod(arg(rom,pc),arg(rom,pc+1),PERIOD);break;
 case ADVANCE:{auto t=std::chrono::steady_clock::now();for(auto&kv:committed)candidate.emplace(kv.first,skip(kv.second,residue));elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();if(fault)candidate.begin()->second[0]^=1;break;}
 case VERIFY:{auto t=std::chrono::steady_clock::now();valid=candidate.size()==committed.size();for(auto&kv:committed){Tile v=kv.second;for(U j=0;j<residue;++j)v=step_ref(v);auto it=candidate.find(kv.first);valid=valid&&it!=candidate.end()&&v==it->second&&skip(it->second,(PERIOD-residue)%PERIOD)==kv.second;}verification=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();break;}
 case COMMIT: if(valid)committed.swap(candidate);break;
 case HALT: goto done;
 default:throw std::runtime_error("bad opcode");}}
 throw std::runtime_error("no halt");
 done:
 check(valid!=fault,"incorrect gate decision");check(fault?root(committed)==before:root(committed)!=before,"state root unexpected");
 auto output=serial(committed);write(fault?"fault_state.bin":"state.bin",output);
 std::cout<<"logical_bytes=1000000000000\nactive_tiles="<<committed.size()<<"\nactive_payload_bytes="<<committed.size()*512<<"\nperiod="<<PERIOD<<"\nhorizon_mod_period="<<residue<<"\nscalar_factor="<<unsigned(gf_pow(3,residue%255))<<"\nfull_horizon_literal_iterations=0\nreference_tile_steps="<<residue*committed.size()<<"\nskip_ms="<<elapsed<<"\nverification_ms="<<verification<<"\naccepted="<<valid<<"\ninitial_root="<<before<<"\nfinal_root="<<root(committed)<<"\n";
 std::string receipt=before+root(committed)+std::to_string(residue)+std::to_string(valid)+sha({rom.begin(),rom.end()});std::cout<<"receipt_sha256="<<sha({receipt.begin(),receipt.end()})<<"\n";
 return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
