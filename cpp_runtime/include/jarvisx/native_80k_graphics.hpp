#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace jarvisx::native80k {

constexpr std::uint32_t width=80000, height=45000, edge=1000, nx=80, ny=45;
constexpr std::uint32_t channels=4, frames_per_epoch=1000;
constexpr std::uint64_t pixels=std::uint64_t{width}*height;
constexpr std::uint64_t frame_bytes=pixels*channels;
constexpr std::size_t tile_bytes=std::size_t{edge}*edge*channels;
static_assert(nx*edge==width && ny*edge==height && nx*ny==3600);
static_assert(pixels==3600000000ULL && frame_bytes==14400000000ULL);
static_assert(tile_bytes==4000000);

struct Address {
    std::uint32_t tx,ty,f,u,v,c;
    bool operator==(const Address& a) const noexcept {
        return tx==a.tx && ty==a.ty && f==a.f && u==a.u && v==a.v && c==a.c;
    }
};
inline void validate(Address a) {
    if(a.tx>=nx || a.ty>=ny || a.f>=frames_per_epoch ||
       a.u>=edge || a.v>=edge || a.c>=channels)
        throw std::out_of_range("native80k coordinate");
}
inline Address from_pixel(std::uint32_t x,std::uint32_t y,std::uint32_t f,std::uint32_t c) {
    if(x>=width || y>=height) throw std::out_of_range("native80k pixel");
    Address a{x/edge,y/edge,f,x%edge,y%edge,c};
    validate(a); return a;
}
inline std::uint64_t byte_offset(Address a) {
    validate(a);
    return channels*(std::uint64_t{edge*a.ty+a.v}*width+edge*a.tx+a.u)+a.c;
}
inline Address from_offset(std::uint64_t offset,std::uint32_t f) {
    if(offset>=frame_bytes) throw std::out_of_range("native80k byte offset");
    const auto p=offset/channels;
    return from_pixel(static_cast<std::uint32_t>(p%width),static_cast<std::uint32_t>(p/width),
                      f,static_cast<std::uint32_t>(offset%channels));
}
// Six 10-bit axes; distinct key type/domain from three-axis Morton60.
inline std::uint64_t morton6(Address a) {
    validate(a);
    const std::array<std::uint32_t,6> axes{{a.tx,a.ty,a.f,a.u,a.v,a.c}};
    std::uint64_t key=0;
    for(unsigned b=0;b<10;++b)
        for(unsigned d=0;d<6;++d)
            key|=std::uint64_t{(axes[d]>>b)&1U}<<(6*b+d);
    return key;
}
inline Address from_morton6(std::uint64_t key) {
    if(key>>60U) throw std::out_of_range("native80k Morton6 high bits");
    std::array<std::uint32_t,6> a{};
    for(unsigned b=0;b<10;++b)
        for(unsigned d=0;d<6;++d)
            a[d]|=static_cast<std::uint32_t>((key>>(6*b+d))&1ULL)<<b;
    Address result{a[0],a[1],a[2],a[3],a[4],a[5]};
    validate(result); return result;
}

using RGBA=std::array<std::uint8_t,4>;
struct Tile { std::uint32_t tx,ty,f; std::uint64_t epoch; };
inline void validate(Tile t) { validate(Address{t.tx,t.ty,t.f,0,0,0}); }

// Integer square root (floor); deterministic geometry fixture, not a trained ANN.
inline std::uint64_t isqrt(std::uint64_t n) noexcept {
    std::uint64_t root=0, bit=1ULL<<62U;
    while(bit>n) bit>>=2U;
    while(bit) {
        if(n>=root+bit) {n-=root+bit; root=(root>>1U)+bit;}
        else root>>=1U;
        bit>>=2U;
    }
    return root;
}
// Orthographic ray/positive-depth intersection with a moving sphere.
inline RGBA render_pixel(std::uint32_t x,std::uint32_t y,std::uint32_t f) noexcept {
    constexpr std::int64_t radius=14000;
    const std::int64_t dx=static_cast<std::int64_t>(x)-width/2+static_cast<std::int64_t>(f)*8-4000;
    const std::int64_t dy=static_cast<std::int64_t>(y)-height/2;
    const std::int64_t d=dx*dx+dy*dy;
    if(d>radius*radius) return {{7,16,28,255}};
    const auto z=isqrt(static_cast<std::uint64_t>(radius*radius-d));
    return {{static_cast<std::uint8_t>(12U+100U*z/static_cast<std::uint64_t>(radius)),
             static_cast<std::uint8_t>(25U+170U*z/static_cast<std::uint64_t>(radius)),
             static_cast<std::uint8_t>(68U+187U*z/static_cast<std::uint64_t>(radius)),255}};
}
// Coarse deterministic geometry prediction. Exactness requires the XOR residual.
inline RGBA predict_pixel(std::uint32_t x,std::uint32_t y,std::uint32_t f) noexcept {
    return render_pixel((x/16U)*16U,(y/16U)*16U,f);
}
struct Receipt {
    Tile tile;
    std::uint64_t tile_key, decoded_fnv1a, mismatches;
};
class Engine {
    std::vector<std::uint8_t> work_;
    std::optional<Receipt> last_;
    bool valid_payload_=false;
public:
    Engine():work_(tile_bytes) {}
    std::size_t pixel_workspace_bytes() const noexcept {return work_.size();}
    const std::optional<Receipt>& last_receipt() const noexcept {return last_;}
    // Only a verified current payload is exposed. A rejected attempt leaves
    // the previous receipt intact but deliberately invalidates the scratch bytes.
    const std::vector<std::uint8_t>& verified_payload() const {
        if(!valid_payload_) throw std::logic_error("no verified current tile");
        return work_;
    }
    bool process(Tile t,bool inject_fault=false) {
        validate(t);
        valid_payload_=false;
        // Encode a single tile into its own scratch buffer. No dense frame or
        // second raw tile is allocated. Source and predictor are recomputable.
        for(std::uint32_t v=0;v<edge;++v) for(std::uint32_t u=0;u<edge;++u) {
            const auto x=t.tx*edge+u,y=t.ty*edge+v;
            const auto s=render_pixel(x,y,t.f), p=predict_pixel(x,y,t.f);
            const auto i=(std::size_t{v}*edge+u)*channels;
            for(std::size_t c=0;c<channels;++c) work_[i+c]=s[c]^p[c];
        }
        if(inject_fault) work_[0]^=1U;
        std::uint64_t mismatches=0, hash=14695981039346656037ULL;
        // Decode in-place, compare against the procedural source, and compute
        // a deterministic diagnostic hash of the decoded tile (not crypto).
        for(std::uint32_t v=0;v<edge;++v) for(std::uint32_t u=0;u<edge;++u) {
            const auto x=t.tx*edge+u,y=t.ty*edge+v;
            const auto s=render_pixel(x,y,t.f), p=predict_pixel(x,y,t.f);
            const auto i=(std::size_t{v}*edge+u)*channels;
            for(std::size_t c=0;c<channels;++c) {
                const auto decoded=static_cast<std::uint8_t>(work_[i+c]^p[c]);
                work_[i+c]=decoded;
                mismatches+=decoded!=s[c]?1U:0U;
                hash=(hash^decoded)*1099511628211ULL;
            }
        }
        if(mismatches!=0) return false;
        last_=Receipt{t,morton6({t.tx,t.ty,t.f,0,0,0}),hash,mismatches};
        valid_payload_=true;
        return true;
    }
};
} // namespace jarvisx::native80k
