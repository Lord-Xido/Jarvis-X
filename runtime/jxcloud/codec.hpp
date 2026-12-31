#pragma once
// JX3D0002 from the production candidate, with bounded in-memory I/O.
#include <algorithm>
#include <array>
#include <cstdint>
#include <openssl/sha.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>

namespace jx {
using Byte = unsigned char;
using Bytes = std::vector<Byte>;
using Word = std::uint64_t;
constexpr size_t block = 65536;
constexpr size_t limit = 1u << 20;
constexpr size_t max_archive = limit + 4096;  // 16 zlib bounds and record headers
constexpr Word side = 1000;
constexpr Word plane = side * side;
using Point = std::array<Word,3>;

inline void check(bool ok) {
    if (!ok) throw std::runtime_error("invalid JX3D record");
}
inline Point point(Word a) {
    check(a < plane * side);
    return {a % side, (a / side) % side, a / plane};
}
inline Word address(Point p) {
    for (auto c : p) check(c < side);
    return p[0] + side * p[1] + plane * p[2];
}
inline void put(Bytes& dst, Word w) {
    for (int j=0; j<8; j++) dst.push_back(Byte(w >> (8*j)));
}
inline std::string sha(const Bytes& bytes) {
    Byte digest[SHA256_DIGEST_LENGTH];
    check(SHA256(bytes.data(), bytes.size(), digest) != nullptr);
    constexpr char digits[] = "0123456789abcdef";
    std::string s;
    for (auto d : digest) {
        s += digits[d >> 4];
        s += digits[d & 15];
    }
    return s;
}
inline Bytes inflate_exact(const Byte* data, size_t packed, size_t size) {
    check(size && size <= block && packed && packed <= compressBound(size));
    Bytes raw(size);
    uLong src = packed;
    uLongf dst = size;
    check(uncompress2(raw.data(), &dst, data, &src) == Z_OK);
    check(src == packed && dst == size);
    return raw;
}

inline Bytes encode(const Bytes& src) {
    Bytes out{'J','X','3','D','0','0','0','2'};
    put(out, src.size());
    put(out, (src.size()+block-1)/block);
    auto digest = sha(src);
    out.insert(out.end(), digest.begin(), digest.end());
    for (size_t i=0; i<src.size(); i+=block) {
        auto n = std::min(block, src.size()-i);
        uLongf length = compressBound(n);
        Bytes z(length);
        check(compress2(z.data(), &length, src.data()+i, n, Z_BEST_SPEED) == Z_OK);
        Bytes original(src.begin()+i, src.begin()+i+n);
        auto restored = inflate_exact(z.data(), length, n);
        check(restored == original && sha(restored) == sha(original));
        put(out, address(point(i/block)));
        put(out, n);
        put(out, length);
        out.insert(out.end(), z.begin(), z.begin()+length);
    }
    return out;
}

inline Bytes decode(const Bytes& src, size_t ceiling = limit) {
    check(src.size() >= 88 && std::equal(src.begin(), src.begin()+8, "JX3D0002"));
    size_t pos = 8;
    auto take = [&]() {
        check(src.size()-pos >= 8);
        Word w = 0;
        for (int b=0; b<8; ++b) w |= Word(src[pos++]) << (8*b);
        return w;
    };
    Word size = take(), count = take();
    check(size <= ceiling && count == (size+block-1)/block);
    std::string digest(src.begin()+pos, src.begin()+pos+64);
    pos += 64;
    Bytes out;
    out.reserve(size);
    for (Word index=0; index<count; ++index) {
        auto id = take(), raw = take(), packed = take();
        check(id == index && address(point(id)) == index);
        check(raw == std::min<Word>(block, size-out.size()));
        check(packed <= src.size()-pos);
        auto piece = inflate_exact(src.data()+pos, packed, raw);
        out.insert(out.end(), piece.begin(), piece.end());
        pos += packed;
    }
    check(pos == src.size() && out.size() == size && sha(out) == digest);
    return out;
}
} // namespace jx
