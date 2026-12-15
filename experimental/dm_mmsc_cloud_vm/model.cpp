#include "spatial.hpp"
#include "fast.hpp"
#include <openssl/sha.h>
#include <iomanip>
#include <future>
using Bytes = std::vector<uint8_t>;
using Digest = std::array<uint8_t,32>;
extern "C" void render(uint8_t*,int,int,int,int,int,int,int);
Digest hash256(const Bytes& b) {
    Digest h{}; SHA256(b.data(),b.size(),h.data()); return h;
}
std::string hex(const Digest& h) {
    std::ostringstream o; for(auto b:h)
        o<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);
    return o.str();
}
void put(Bytes& b,uint64_t v,unsigned n) {
    for(unsigned i=0;i<n;++i) b.push_back(uint8_t(v>>(8*i)));
}
template<class T> void append(Bytes& b,const T& a) {
    b.insert(b.end(),a.begin(),a.end());
}
struct Reader {
    const Bytes& b; size_t p=0;
    uint64_t get(unsigned n) {
        require(n<=8 && n<=b.size()-p,"truncated"); uint64_t x=0;
        for(unsigned i=0;i<n;++i) x|=uint64_t(b[p++])<<(8*i);
        return x;
    }
    Bytes take(size_t n) {
        require(n<=b.size()-p,"truncated");
        Bytes v(b.begin()+p,b.begin()+p+n); p+=n; return v;
    }
    Digest digest() { Digest h{}; for(auto& x:h)x=uint8_t(get(1));return h; }
};
// Unified orchestration ISA. Stage instructions, not unrestricted native code.
enum class Stage:uint8_t { INGEST=1, GENERATE, OPTIMIZE, EXECUTE,
    ANN, MEDIA, ENCODE, VERIFY, COMMIT, HALT=255 };
constexpr std::array<Stage,10> order{Stage::INGEST,Stage::GENERATE,
    Stage::OPTIMIZE,Stage::EXECUTE,Stage::ANN,Stage::MEDIA,
    Stage::ENCODE,Stage::VERIFY,Stage::COMMIT,Stage::HALT};
Bytes program() {
    Bytes b; for(auto s:order) {put(b,uint8_t(s),1);put(b,0,7);put(b,0,8);}
    return b;
}
void validate_program(const Bytes& b) {
    require(b.size()==16*order.size(),"program size"); Reader r{b};
    for(auto op:order) {require(r.get(1)==uint8_t(op),"opcode/order");
        require(r.get(7)==0 && r.get(8)==0,"reserved bits");}
}
struct InputBundle { Bytes text,rgb,pcm; };
Digest ingest(const InputBundle& x) {
    require(x.text.size()<=65536 && x.rgb.size()==3072 &&
        x.pcm.size()>=2 && x.pcm.size()<=32000 && x.pcm.size()%2==0,
        "modal bounds");
    Bytes b; for(auto p:{&x.text,&x.rgb,&x.pcm}){
        put(b,p->size(),8);append(b,*p);}
    return hash256(b);
}
struct State {
    uint64_t version=0; Grid grid; jx::State ann;
    Digest input{},media{},program{},parent{};
};
// Canonical wire format: little endian; no native struct padding.
Bytes encode_state(const State& s) {
    require(s.grid.size()==SIZE && jx::valid(s.ann),"state invariant");
    Bytes b{'D','M','4','0'}; put(b,1,4); put(b,s.version,8);
    append(b,s.input);append(b,s.media);append(b,s.program);append(b,s.parent);
    for(auto x:encode(s.grid)) put(b,x,4);
    append(b,jx::encode(jx::pack(s.ann))); return b;
}
State decode_state(const Bytes& b) {
    require(b.size()==144+4*SIZE+512,"state length"); Reader r{b};
    require(r.take(4)==Bytes({'D','M','4','0'}) && r.get(4)==1,"schema");
    State s; s.version=r.get(8);s.input=r.digest();s.media=r.digest();
    s.program=r.digest();s.parent=r.digest();Grid g(SIZE);
    for(auto& x:g)x=U(r.get(4));s.grid=decode(g);
    auto a=r.take(512);s.ann=jx::unpack(jx::decode(a,452));
    require(jx::valid(s.ann) && jx::encode(jx::pack(s.ann))==a,"ANN tile");
    require(r.p==b.size(),"trailing bytes");return s;
}
struct Media { Bytes rgba,pcm; uint32_t x=0,y=0; };
Media synth(const State& s,unsigned workers) {
    Media m; constexpr int W=64,H=64;
    m.x=s.grid[11]%79937;m.y=s.grid[29]%79937;
    m.rgba.resize(W*H*4);int phase=int((s.ann.tick+s.grid[1]%80)%80);
    auto run=[&](unsigned id){int a=H*id/workers,b=H*(id+1)/workers;
        render(m.rgba.data()+size_t(a)*W*4,W,b-a,m.x,m.y+a,1,1,phase);};
    std::vector<std::future<void>> threads;
    for(unsigned i=1;i<workers;++i)threads.emplace_back(std::async(std::launch::async,run,i));
    run(0);for(auto& t:threads)t.get();
    unsigned f=140+s.grid[31]%540;
    for(unsigned k=0;k<1600;++k){int p=int((k*f)%16000);
        int a=(p<8000?p:16000-p)-4000;put(m.pcm,uint16_t(a*3),2);}
    return m;
}
Digest media_id(const Media& m) {
    Bytes b;put(b,m.x,4);put(b,m.y,4);put(b,m.rgba.size(),8);
    append(b,m.rgba);put(b,m.pcm.size(),8);append(b,m.pcm);return hash256(b);
}
Poly propose(const State& s) {
    return {U(1+s.input[0]+256U*s.media[0]),U(1+s.media[1]%7),
        1,1,2,2,U(1+s.input[1]%5),4};
}
struct Outcome { bool committed=false; std::string reason; };
Outcome tick(State& s,const InputBundle& x,const Bytes& p,
             unsigned workers,bool inject=false) {
    // All candidate effects are private until the final publication point.
    try {
        require(workers>=1 && workers<=8,"worker bound");
        validate_program(p);State c=s;require(s.version<1000000,"epoch quota");
        Code expanded,optimized;Poly coeff{};Bytes wire;Media media;
        bool verified=false;const Bytes prior=encode_state(s);
        for(size_t pc=0;pc<p.size();pc+=16) {
            switch(Stage(p[pc])) {
            case Stage::INGEST: c.input=ingest(x);c.parent=hash256(prior);
                c.version=s.version+1;c.program=hash256(p);break;
            case Stage::GENERATE: expanded=generate(propose(c),2);break;
            case Stage::OPTIMIZE: coeff=normalize(expanded);
                optimized=compact(coeff);
                require(normalize(optimized)==coeff,"affine certificate");
                for(unsigned k=0;k<8;++k){Input a{};if(k)a[k-1]=1;require(vm(expanded,a)==fused(coeff,a) && vm(optimized,a)==fused(coeff,a),"basis certificate");}break;
            case Stage::EXECUTE: {
                auto ref=evolve(s.grid,1,[&](auto a){return vm(expanded,a);});
                c.grid=fast_grid(s.grid,N,coeff,workers);
                require(c.grid==ref,"differential compute");break; }
            case Stage::ANN:
                require(jx::step(c.ann,int((c.input[2]+c.grid[0])%4)).committed,
                        "ANN transaction");break;
            case Stage::MEDIA: {
                media=synth(c,workers);auto ref=synth(c,1);
                require(media.x==ref.x && media.y==ref.y &&
                    media.rgba==ref.rgba && media.pcm==ref.pcm,"media replay");
                c.media=media_id(media);break; }
            case Stage::ENCODE: wire=encode_state(c);
                if(inject)wire[150]^=1;break;
            case Stage::VERIFY: {
                State d=decode_state(wire);auto expected=encode_state(c);
                require(wire==expected && encode_state(d)==expected &&
                    hash256(wire)==hash256(expected),"state verification");
                verified=true;break; }
            case Stage::COMMIT: require(verified,"unverified commit");break;
            case Stage::HALT: require(verified,"unverified halt");
                s=std::move(c);return {true,"commit"};
            }
        }
        return {false,"missing halt"};
    } catch(const std::exception& e) {return {false,e.what()};}
}
State initial(uint64_t seed) {
    State s;s.ann=jx::init(seed);s.grid.resize(SIZE);std::mt19937_64 r(seed);
    for(auto& x:s.grid)x=U(r());return s;
}
int main() {try {
    auto p=program();InputBundle x{{'D','M','4','0'},Bytes(3072),Bytes(3200)};
    for(size_t i=0;i<x.rgb.size();++i)x.rgb[i]=uint8_t(i);
    for(size_t i=0;i<x.pcm.size();++i)x.pcm[i]=uint8_t(i*3);
    auto a=initial(20261215),b=a;unsigned commits=0,rejects=0;
    for(unsigned t=0;t<24;++t){bool fault=t%7==3;auto old=encode_state(a);
        auto u=tick(a,x,p,4,fault),v=tick(b,x,p,1,fault);
        require(u.committed==!fault && v.committed==!fault,"commit result");
        require(encode_state(a)==encode_state(b),"worker replay");
        if(fault){require(encode_state(a)==old,"rollback");++rejects;}
        else ++commits;
    }
    auto wire=encode_state(a);require(encode_state(decode_state(wire))==wire,"codec");
    unsigned rejected=0;
    for(size_t k=0;k<p.size();++k){auto bad=p;bad[k]^=1;
        require(!tick(a,x,bad,1).committed && encode_state(a)==wire,"bad ISA");++rejected;}
    auto altered=x;altered.text.push_back('!');auto c=a,d=a;
    require(tick(c,x,p,1).committed && tick(d,altered,p,1).committed &&
        c.media!=d.media,"input feedback");
    std::cout<<"epochs=24 commits="<<commits<<" rejected="<<rejects
        <<"\ninvalid_programs_rejected="<<rejected
        <<"\nstate_bytes="<<wire.size()<<"\nprogram_bytes="<<p.size()
        <<"\nstate_sha256="<<hex(hash256(wire))
        <<"\nserial_parallel_replay=PASS\ninput_perturbation=PASS\n";
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
