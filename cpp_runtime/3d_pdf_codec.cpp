// JARVIS-X: bounded, reversible binary/PDF roundtrip verifier.
// PDF is treated as opaque bytes; no PDF parsing or bytecode execution.
// Build: c++ -std=c++17 -O2 -Wall -Wextra 3d_pdf_codec.cpp -lz -lcrypto -o 3d_pdf_codec
// Run: ./3d_pdf_codec input.pdf restored.pdf
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>
#include <openssl/sha.h>

using Bytes = std::vector<unsigned char>;
using u64 = std::uint64_t;
constexpr u64 N = 1000, V = N*N*N;
constexpr std::size_t LIMIT = 64u * 1024u * 1024u;
struct XYZ { u64 x, y, z; };

XYZ xyz(u64 i) {
    if (i >= V) throw std::runtime_error("address out of range");
    return {i%N, (i/N)%N, i/(N*N)};
}
u64 linear(XYZ p) {
    if (p.x>=N || p.y>=N || p.z>=N)
        throw std::runtime_error("coordinate out of range");
    return p.x + N*p.y + N*N*p.z;
}
Bytes read_file(const std::string& name) {
    std::ifstream f(name, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("input open failed");
    auto n = f.tellg();
    if (n <= 0 || static_cast<u64>(n) > LIMIT)
        throw std::runtime_error("invalid input size");
    f.seekg(0);
    Bytes b(static_cast<std::size_t>(n));
    f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size()));
    if (!f) throw std::runtime_error("input read failed");
    return b;
}
std::array<unsigned char, SHA256_DIGEST_LENGTH> digest(const Bytes& b) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> h{};
    SHA256(b.data(), b.size(), h.data());
    return h;
}
Bytes encode(const Bytes& b) {
    uLongf n = compressBound(static_cast<uLong>(b.size()));
    Bytes out(n);
    if (compress2(out.data(), &n, b.data(), static_cast<uLong>(b.size()),
                  Z_BEST_SPEED) != Z_OK)
        throw std::runtime_error("compression failed");
    out.resize(n);
    return out;
}
Bytes decode(const Bytes& b, std::size_t expected) {
    if (expected == 0 || expected > LIMIT)
        throw std::runtime_error("decode size outside bounds");
    Bytes out(expected);
    uLongf n = static_cast<uLongf>(expected);
    if (uncompress(out.data(), &n, b.data(), static_cast<uLong>(b.size())) != Z_OK
        || n != expected)
        throw std::runtime_error("decompression failed");
    return out;
}
void save_file(const std::string& path, const Bytes& b) {
    // No in-place writes; avoid accidental source destruction.
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("output open failed");
    f.write(reinterpret_cast<const char*>(b.data()),
            static_cast<std::streamsize>(b.size()));
    f.flush();
    if (!f) throw std::runtime_error("output write failed");
}
int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cerr << "usage: 3d_pdf_codec input.pdf restored.pdf\n";
            return 1;
        }
        const auto in = std::filesystem::absolute(argv[1]).lexically_normal();
        const auto out = std::filesystem::absolute(argv[2]).lexically_normal();
        if (in == out || (std::filesystem::exists(in) &&
                          std::filesystem::exists(out) &&
                          std::filesystem::equivalent(in, out)))
            throw std::runtime_error("input and output must differ");
        Bytes input = read_file(argv[1]);
        for (u64 i = 0; i < input.size(); ++i)
            if (linear(xyz(i)) != i)
                throw std::runtime_error("3D inverse failure");
        const auto hash = digest(input);
        const Bytes compressed = encode(input);
        const Bytes restored = decode(compressed, input.size());
        if (restored != input || digest(restored) != hash)
            throw std::runtime_error("roundtrip mismatch");
        Bytes faulty = compressed;
        faulty[0] ^= 0x80;
        bool rejected = false;
        try {
            const Bytes bad = decode(faulty, input.size());
            rejected = (bad != input || digest(bad) != hash);
        } catch (const std::exception&) {
            rejected = true;
        }
        if (!rejected) throw std::runtime_error("corruption accepted");
        save_file(argv[2], restored);
        std::cout << "PASS bytes=" << input.size()
                  << " compressed=" << compressed.size()
                  << " geometry=" << input.size()
                  << " fault=rejected\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "REJECT: " << e.what() << '\n';
        return 2;
    }
}
