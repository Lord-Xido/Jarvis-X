#include "jarvisx/native_80k_graphics.hpp"
#include <chrono>
#include <iostream>
#include <limits>
#include <set>
#include <string>

namespace {
using namespace jarvisx::native80k;
void require(bool ok,const char* message) {if(!ok) throw std::runtime_error(message);}
template<class F> void must_reject(F fn) {
    bool rejected=false;
    try {fn();} catch(const std::out_of_range&) {rejected=true;}
    require(rejected,"invalid input accepted");
}
void self_test() {
    require(byte_offset({0,0,0,0,0,0})==0,"first byte");
    require(byte_offset({79,44,999,999,999,3})==frame_bytes-1,"last byte");
    std::set<std::uint64_t> origins;
    for(std::uint32_t y=0;y<ny;++y) for(std::uint32_t x=0;x<nx;++x) {
        for(std::uint32_t f: {0U,999U}) for(std::uint32_t u:{0U,999U})
            for(std::uint32_t v:{0U,999U}) for(std::uint32_t c=0;c<channels;++c) {
                const Address a{x,y,f,u,v,c};
                require(from_morton6(morton6(a))==a,"Morton6 roundtrip");
                require(from_offset(byte_offset(a),f)==a,"linear roundtrip");
            }
        require(origins.insert(morton6({x,y,0,0,0,0})).second,"tile key collision");
    }
    require(origins.size()==3600,"tile count");
    must_reject([]{(void)morton6({80,0,0,0,0,0});});
    must_reject([]{(void)from_offset(frame_bytes,0);});
    must_reject([]{(void)from_morton6(1ULL<<60U);});
    must_reject([]{(void)from_morton6(1ULL<<59U);}); // channel=512
    must_reject([]{(void)from_pixel(0,0,1000,0);});
    Engine e;
    require(e.pixel_workspace_bytes()==tile_bytes,"tile workspace");
    require(e.process({0,0,0,0}),"background tile");
    require(e.verified_payload()[3]==255,"opaque alpha");
    const auto prior=*e.last_receipt();
    require(!e.process({40,22,0,0},true),"fault not rejected");
    require(e.last_receipt()->decoded_fnv1a==prior.decoded_fnv1a &&
            e.last_receipt()->tile_key==prior.tile_key,"receipt rollback");
    bool hidden=false;
    try {(void)e.verified_payload();} catch(const std::logic_error&) {hidden=true;}
    require(hidden,"unverified payload exposed");
    require(e.process({40,22,0,0}),"sphere tile");
    const auto hash=e.last_receipt()->decoded_fnv1a;
    require(hash!=prior.decoded_fnv1a,"geometry distinct");
    require(e.process({40,22,0,0})&&e.last_receipt()->decoded_fnv1a==hash,"deterministic replay");
    require(e.process({79,44,999,7}),"last tile");
    require(e.last_receipt()->tile.epoch==7,"epoch binding");
    std::cout<<"{\"self_test\":\"PASS\",\"tile_origins_verified\":3600,"
             <<"\"address_roundtrips\":115200,\"accepted_full_tiles\":4,"
             <<"\"fault_rejected\":true,\"pixel_workspace_bytes\":"<<tile_bytes<<"}\n";
}
std::uint32_t number(const std::string& s,std::uint32_t max) {
    if(s.empty() || s.find_first_not_of("0123456789")!=std::string::npos)
        throw std::invalid_argument("unsigned decimal required");
    const auto n=std::stoull(s);
    if(n>max) throw std::out_of_range("argument limit");
    return static_cast<std::uint32_t>(n);
}
}
int main(int argc,char** argv) {
    using namespace jarvisx::native80k;
    try {
        if(argc==2&&std::string(argv[1])=="--self-test"){self_test();return 0;}
        std::uint32_t count=1,f=0,first=22*nx+40;
        for(int i=1;i<argc;++i) {
            const std::string opt=argv[i];
            if(i+1>=argc) throw std::invalid_argument("missing argument");
            const std::string val=argv[++i];
            if(opt=="--tiles")count=number(val,nx*ny);
            else if(opt=="--frame")f=number(val,frames_per_epoch-1);
            else if(opt=="--first-tile")first=number(val,nx*ny-1);
            else throw std::invalid_argument("unknown option");
        }
        if(count==0||count>nx*ny-first)throw std::invalid_argument("tile range outside frame");
        Engine e;
        const auto start=std::chrono::steady_clock::now();
        std::uint64_t combined=0;
        for(std::uint32_t i=0;i<count;++i) {
            auto index=first+i;
            require(e.process({index%nx,index/nx,f,0}),"tile rejected");
            combined=(combined^e.last_receipt()->decoded_fnv1a)*1099511628211ULL;
        }
        const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::cout<<"{\"profile\":\"native-80k-v1\",\"width\":"<<width<<",\"height\":"<<height
                 <<",\"logical_pixels\":"<<pixels<<",\"logical_rgba8_bytes\":"<<frame_bytes
                 <<",\"tiles_verified\":"<<count<<",\"physical_pixels\":"<<std::uint64_t{count}*edge*edge
                 <<",\"pixel_workspace_bytes\":"<<e.pixel_workspace_bytes()<<",\"mismatches\":0"
                 <<",\"tile_digest_fold\":\""<<combined<<"\",\"elapsed_ms\":"<<elapsed
                 <<",\"full_frame_processed\":"<<(count==nx*ny?"true":"false")
                 <<",\"display_output\":false}\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<"error: "<<e.what()<<"\n";return 2;}
}
