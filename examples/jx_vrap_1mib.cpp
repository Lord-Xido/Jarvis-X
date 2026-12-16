// JARVIS-X VRAP-1MiB: bounded C++17 reference, no external dependencies.
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <algorithm>
using B=std::uint8_t; using U=std::uint64_t;
constexpr U N=U{1}<<23, MASK=N-1;
struct Address { U lo; B hi; };
using XYZ=std::array<U,3>;
void require(bool ok){if(!ok) throw std::runtime_error("verification failed");}
Address encode(XYZ p){for(auto x:p) require(x<N); return {(p[0]<<46)|(p[1]<<23)|p[2],B(p[0]>>18)};}
XYZ decode(Address a){require(a.hi<32);return {(U(a.hi)<<18)|(a.lo>>46),(a.lo>>23)&MASK,a.lo&MASK};}
using Core=std::array<B,1024>; using Payload=std::array<B,256>;
constexpr unsigned C=1024, CTRL=0, CODE=128, WEIGHT=384, DATA=640, META=896;
static_assert(sizeof(Core)*C==1048576);
unsigned id(unsigned x,unsigned y,unsigned z){return ((x&15)*8+(y&7))*8+(z&7);}
std::array<unsigned,6> nbr(unsigned i){unsigned x=i/64,y=i/8%8,z=i%8;return {id(x+1,y,z),id(x-1,y,z),id(x,y+1,z),id(x,y-1,z),id(x,y,z+1),id(x,y,z-1)};}
// 8->4->8 fixed integer linear ANN: encoder averages pairs, decoder replicates.
// Neighbor latent summary biases the predictor; identical context is used to decode.
struct Packet {Payload bytes{}; unsigned size=256; bool raw=true;};
B pred(B z,B context){return B((3u*z+context+2)/4);}
Packet pack(const Payload& x,B context){
 Packet p; unsigned k=160;
 for(unsigned j=0;j<128;++j){B z=B((unsigned(x[2*j])+x[2*j+1])/2);p.bytes[j]=z;
  for(unsigned q=0;q<2;++q){unsigned i=2*j+q;B r=x[i]^pred(z,context);if(r){if(k==256){p.bytes=x;return p;}p.bytes[128+i/8]|=B(1u<<(i%8));p.bytes[k++]=r;}}}
 if(k>=256){p.bytes=x;return p;}p.raw=false;p.size=k;return p;
}
Payload unpack(const Packet& p,B context){
 require(p.size<=256);if(p.raw){require(p.size==256);return p.bytes;}require(p.size>=160&&p.size<256);
 Payload x{};unsigned k=160;for(unsigned i=0;i<256;++i){B r=0;if(p.bytes[128+i/8]&(1u<<(i%8))){require(k<p.size);r=p.bytes[k++];require(r!=0);}x[i]=pred(p.bytes[i/2],context)^r;}require(k==p.size);return x;
}
B summary(const Payload& x){unsigned s=0;for(unsigned j=0;j<128;++j)s+=(unsigned(x[2*j])+x[2*j+1])/2;return B(s/128);}
Payload input(const Core& c){Payload x;std::copy_n(c.begin()+DATA,256,x.begin());return x;}
int main(){try{
 require(decode(encode({N-1,N-1,N-1}))==XYZ{N-1,N-1,N-1});
 require(decode(encode({1,2,3}))==XYZ{1,2,3});
 std::vector<Core> a(C),b(C);U bytes=0,raw=0,updates=0;
 for(unsigned i=0;i<C;++i){auto& c=a[i];c[CTRL]=1; // layout version
  // Reserved ROM and model regions: reference uses compiled fixed predictor.
  c[CODE]=0;c[WEIGHT]=1;
  for(unsigned j=0;j<256;++j)c[DATA+j]=B(i>=512?((i*13+j*73+j*j)&255):64);
  c[META]=summary(input(c));}
 for(unsigned t=0;t<16;++t){for(unsigned i=0;i<C;++i){unsigned s=0;for(auto j:nbr(i))s+=a[j][META];B context=B(s/6);auto x=input(a[i]);auto p=pack(x,context);auto y=unpack(p,context);require(x==y);bytes+=p.size;raw+=p.raw;++updates;b[i]=a[i];b[i][META]=B((3u*summary(y)+context+2)/4);b[i][META+1]=context;}
  a.swap(b); // commit only after every core round-trip succeeds
 }
 Payload x{};x.fill(42);auto p=pack(x,42);require(!p.raw&&p.size==160&&unpack(p,42)==x);p.size=159;bool rejected=false;try{(void)unpack(p,42);}catch(const std::runtime_error&){rejected=true;}require(rejected);
 std::cout<<"PASS: tile_bytes="<<sizeof(Core)*C<<" updates="<<updates<<" raw_packets="<<raw<<" payload_bytes="<<bytes<<" baseline_bytes="<<updates*256<<" malformed_rejected=1\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
