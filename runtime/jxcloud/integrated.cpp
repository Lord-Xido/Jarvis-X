// The boot test runs only the fixed, digest-checked program. No user code.
#include "codec.hpp"
#include "program.hpp"
#include <iostream>
#include <unordered_map>
using namespace jx;
using Grid = std::unordered_map<Word, Word>;

static Word neighbor(Word id, int axis, Word delta) {
    auto p = point(id);
    p[axis] = (p[axis]+delta) % side;
    return address(p);
}
static Word value(const Grid& g, Word id) {
    auto i = g.find(id);
    return i == g.end() ? 0 : i->second;
}

// Gather from the six adjacent cells plus the center, modulo 2^64.
static Grid step(const Grid& src) {
    Grid dst;
    for (auto& cell : src) {
        dst.emplace(cell.first, 0);
        for (int d=0; d<3; ++d)
            for (Word k : {Word(1), side-1}) dst.emplace(neighbor(cell.first,d,k),0);
    }
    check(dst.size() <= 200000);
    for (auto& cell : dst) {
        auto id = cell.first;
        cell.second = value(src,id);
        for (int d=0; d<3; ++d)
            for (Word k : {Word(1), side-1}) cell.second += value(src,neighbor(id,d,k));
    }
    return dst;
}

// Independently scatter the previous state using linear strides.
static Grid reference(const Grid& src) {
    Grid dest;
    for (auto [id, v] : src) {
        dest[id] += v;
        for (Word s : {Word(1), side, plane}) {
            Word t = id/s % side;
            dest[t == side-1 ? id-(side-1)*s : id+s] += v;
            dest[t == 0 ? id+(side-1)*s : id-s] += v;
        }
    }
    return dest;
}
static std::string swarm(Word start, bool inject) {
    Grid state{{start, 1}};
    int rejected = 0;
    for (int t=0; t<12; t++) {
        auto proposed = step(state);
        bool fault = inject && t == 6;
        if (fault) proposed[start] ^= 1;
        if (proposed != reference(state)) {
            check(fault);
            ++rejected;
            continue;
        }
        check(!fault);
        state.swap(proposed);
    }
    check(rejected == int(inject));
    check(state.size() == (inject ? 2047 : 2625));
    std::vector<std::pair<Word, Word>> ordered(state.begin(), state.end());
    std::sort(ordered.begin(), ordered.end());
    Bytes b;
    for (auto [id, v] : ordered) { put(b,id); put(b,v); }
    return sha(b);
}

int main() try {
    static_assert(COUNT == 1000000);
    Bytes src;
    src.reserve(COUNT*4);
    for (auto w : instructions) for (int j=0; j<4; ++j) src.push_back(Byte(w >> (j*8)));
    auto archive = encode(src);
    auto decoded = decode(archive, src.size());
    check(src == decoded);
    auto digest = sha(decoded);
    check(digest == "c21ef3b56d454837011e9b389d27207ae41a938ba3e7e5ea3b25818b68ad01ff");
    Word state = 0x123456789abcdef0ULL;
    for (size_t i=0; i<decoded.size(); i+=4) {
        std::uint32_t w = 0;
        for (int j=0; j<4; ++j) w |= std::uint32_t(decoded[i+j]) << (j*8);
        state = apply(state, w);
    }
    check(state == 10469318036826752937ULL);
    archive.back() ^= 1;
    bool rejected = false;
    try { (void)decode(archive, src.size()); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected);

    auto center = address({500,500,500});
    check(swarm(center,false) == "bd837b4ab797e44599f8e12aa3baed60529adb06a0bb6dab7ee350709ea01f79");
    auto rollback = swarm(center,true);
    check(rollback == "f6fc3cef4226f67459256f530cb731b28ab117c891532a2a3b86322540dd8885");
    swarm(0,false); // crosses all three periodic boundaries
    std::cout << "{\"instructions\":" << COUNT << ",\"payload_bytes\":" << src.size()
              << ",\"blocks\":" << (src.size()+block-1)/block
              << ",\"register\":\"" << state << "\",\"sha256\":\"" << digest
              << "\",\"corruption_rejected\":true,\"swarm_commits\":11,"
              << "\"swarm_rollbacks\":1,\"swarm_sha256\":\"" << rollback << "\"}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Fixed program verification failed: " << e.what() << '\n';
    return 1;
}
