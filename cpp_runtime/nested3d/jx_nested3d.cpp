// JARVIS-X nested 3D reversible bit runtime, bounded reference implementation.
// g++ -O3 -std=c++17 -Wall -Wextra jx_nested3d.cpp -o jx_nested3d
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <chrono>
using U8=std::uint8_t; using U32=std::uint32_t; using U64=std::uint64_t;
using Coord=std::array<U32,3>; using Morton=std::array<U8,12>;
constexpr U32 N=1u<<30; constexpr int S=8; using Tile=std::array<U8,S*S*S>;
void require(bool ok,const char* msg){if(!ok) throw std::runtime_error(msg);}
Morton encode_address(Coord p){
    Morton a{}; for(auto c:p) require(c<N,"coordinate overflow");
    for(unsigned j=0;j<30;++j) for(unsigned k=0;k<3;++k){unsigned b=3*j+k; a[b/8]|=U8(((p[k]>>j)&1u)<<(b%8));}
    return a;
}
Coord decode_address(const Morton& a){
    require((a[11]&0xfcu)==0,"noncanonical address"); Coord p{};
    for(unsigned j=0;j<30;++j) for(unsigned k=0;k<3;++k){unsigned b=3*j+k; p[k]|=U32((a[b/8]>>(b%8))&1u)<<j;}
    return p;
}
constexpr int ix(int x,int y,int z){return (x*S+y)*S+z;}
Tile xor_tiles(const Tile& a,const Tile& b){Tile o{};for(unsigned i=0;i<o.size();++i)o[i]=a[i]^b[i];return o;}
// Zero-boundary, causal shifts; independent 8-bit planes over GF(2).
Tile stage(const Tile& a,int d){Tile b{};
    for(int x=0;x<S;++x)for(int y=0;y<S;++y)for(int z=0;z<S;++z){int i=ix(x,y,z);b[i]=a[i]^(x>=d?a[ix(x-d,y,z)]:0)^(y>=d?a[ix(x,y-d,z)]:0)^(z>=d?a[ix(x,y,z-d)]:0);}
    return b;
}
Tile encode(const Tile& a){return stage(a,1);}
Tile decode(const Tile& a){return stage(stage(stage(a,1),2),4);}
// Independently formulated causal reconstruction.
Tile decode_reference(const Tile& a){Tile b{};for(int x=0;x<S;++x)for(int y=0;y<S;++y)for(int z=0;z<S;++z){int i=ix(x,y,z);b[i]=a[i]^(x?b[ix(x-1,y,z)]:0)^(y?b[ix(x,y-1,z)]:0)^(z?b[ix(x,y,z-1)]:0);}return b;}
U64 mix(U64 x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
Tile seed(Coord p,U64 salt){Tile a{};U64 h=mix(p[0])^mix(U64(p[1])+N)^mix(U64(p[2])+2ULL*N)^salt;for(unsigned i=0;i<a.size();++i)a[i]=U8(mix(h+i));return a;}
Tile flow(const Tile& a,Coord p,U64 t){Tile b=encode(a);Tile m=seed(p,t);for(unsigned i=0;i<b.size();++i){unsigned v=b[i];b[i]=U8(((v<<1)|(v>>7))^m[i]);}return b;}
struct State{Tile prev{},cur{};bool operator==(const State& s)const{return prev==s.prev&&cur==s.cur;}};
struct Engine{
    std::map<Coord,State> active; U64 t=0,committed=0,rejected=0;
    void add(Coord p){require(t==0,"initialisation only");for(auto c:p) require(c<N&&c%S==0,"unaligned tile origin");active.emplace(p,State{seed(p,1),seed(p,2)});}
    bool step(bool inject=false){auto next=active;bool first=true;for(auto& entry:next){auto p=entry.first;auto& s=entry.second;Tile candidate=xor_tiles(s.prev,flow(s.cur,p,t));Tile code=encode(candidate);if(inject&&first)code[0]^=1;first=false;Tile decoded=decode(code);
        if(decoded!=candidate||decode_reference(code)!=candidate||xor_tiles(decoded,flow(s.cur,p,t))!=s.prev){++rejected;return false;}s={s.cur,decoded};}
        active.swap(next);++t;++committed;return true;
    }
    void reverse(){require(t>0,"at genesis");for(auto& entry:active){auto& s=entry.second;Tile old=xor_tiles(s.cur,flow(s.prev,entry.first,t-1));s={old,s.prev};}--t;}
};
int main(){try{
    for(U64 i=0;i<100000;++i){Coord p{U32(mix(i)&(N-1)),U32(mix(i+100000)&(N-1)),U32(mix(i+200000)&(N-1))};require(decode_address(encode_address(p))==p,"address failure");}
    require(decode_address(encode_address({N-1,N-1,N-1}))==Coord{N-1,N-1,N-1},"boundary failure");
    // A linear byte transform: test each spatial/bit basis vector.
    for(unsigned i=0;i<512;++i)for(unsigned bit=0;bit<8;++bit){Tile a{};a[i]=U8(1u<<bit);auto b=encode(a);require(decode(b)==a&&decode_reference(b)==a,"basis failure");}
    Engine e; e.add({0,0,0});e.add({8,0,0});e.add({1024,2048,4096});e.add({N-8,N-8,N-8});auto original=e.active;
    auto start=std::chrono::steady_clock::now();for(int i=0;i<1024;++i)require(e.step(),"commit failure");
    auto terminal=e.active;auto t=e.t;require(!e.step(true)&&e.active==terminal&&e.t==t,"rollback failure");
    for(int i=0;i<1024;++i)e.reverse();
    require(e.active==original&&e.t==0,"reverse failure");
    for(int i=0;i<1024;++i)require(e.step(),"replay failure");
    require(e.active==terminal&&e.t==t,"determinism failure");
    auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    std::cout<<"address_round_trips=100001\ncodec_basis_tests=4096\nactive_tiles="<<e.active.size()<<"\nstate_bytes="<<e.active.size()*2*sizeof(Tile)<<"\nforward_commits="<<e.committed<<"\nreverse_iterations=1024\nrejected_corruption="<<e.rejected<<"\nrollback=PASS\nexact_reconstruction=PASS\ndeterministic_replay=PASS\niteration_test_ms="<<ms<<'\n';
}catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}}
