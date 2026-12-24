// The v1 state and v2 evaluation use signed little-endian 32-bit fields.
#pragma once
#include "catechism6d.hpp"

namespace tutor {
inline void put(Bytes& bytes, I x) {
    auto u = static_cast<std::uint32_t>(x);
    for (int j = 0; j < 4; ++j) bytes.push_back(std::uint8_t(u >> (8 * j)));
}

struct Reader {
    const Bytes& data;
    std::size_t at = 0;

    I get() {
        require(at + 4 <= data.size(), "truncated snapshot");
        std::uint32_t v = 0;
        for (int j = 0; j < 4; ++j) v |= std::uint32_t(data[at++]) << (8 * j);
        return I(v <= 0x7fffffffu ? std::int64_t(v) : std::int64_t(v) - 0x100000000LL);
    }
};

inline void append_state(Bytes& bytes, const State& s) {
    put(bytes, 1);
    put(bytes, s.tick);
    for (const auto& row : s.net.w) for (I w : row) put(bytes, w);
    for (I b : s.net.b) put(bytes, b);
    for (I v : s.net.v) put(bytes, v);
    put(bytes, s.net.o);
    for (const auto& q : s.q) {
        for (I x : {q.mastery, q.recall, q.error, q.seen, q.correct, q.last}) put(bytes, x);
    }
}

inline Bytes serialize(const State& s) {
    Bytes bytes;
    bytes.reserve(STATE_BYTES);
    append_state(bytes, s);
    require(bytes.size() == STATE_BYTES, "learner state length");
    return bytes;
}

inline State read_state(Reader& r) {
    require(r.get() == 1, "snapshot version");
    State s;
    s.tick = r.get();
    for (auto& row : s.net.w) for (I& w : row) w = r.get();
    for (I& b : s.net.b) b = r.get();
    for (I& v : s.net.v) v = r.get();
    s.net.o = r.get();
    for (auto& q : s.q) q = {r.get(), r.get(), r.get(), r.get(), r.get(), r.get()};
    invariant(s);
    return s;
}

inline State deserialize(const Bytes& bytes) {
    Reader r{bytes};
    auto s = read_state(r);
    require(r.at == bytes.size(), "trailing state bytes");
    return s;
}

// Pack each 4x4x4 tile in Morton order. Keep the zero-filled tail canonical.
constexpr std::size_t morton_slot(std::size_t i) {
    std::size_t m = 0;
    for (int j = 0; j < 3; ++j)
        for (int b = 0; b < 2; ++b) m |= ((i >> (2 * j + b)) & 1) << (3 * b + j);
    return (i & ~std::size_t(63)) + m;
}

inline Bytes lift(const Bytes& input) {
    Bytes result((input.size() + 63) / 64 * 64);
    for (std::size_t i = 0; i < input.size(); ++i) result[morton_slot(i)] = input[i];
    return result;
}

inline Bytes unlift(const Bytes& input, std::size_t length) {
    require(input.size() == (length + 63) / 64 * 64, "tile length");
    Bytes result(length);
    for (std::size_t i = 0; i < length; ++i) result[i] = input[morton_slot(i)];
    for (std::size_t i = length; i < input.size(); ++i)
        require(input[morton_slot(i)] == 0, "nonzero tile padding");
    return result;
}

inline Bytes read_exact(const std::string& path, std::size_t length) {
    std::ifstream f(path, std::ios::binary);
    require(bool(f), "cannot open snapshot");
    Bytes b(length);
    f.read(reinterpret_cast<char*>(b.data()), std::streamsize(b.size()));
    require(f.gcount() == std::streamsize(length) && f.peek() == std::char_traits<char>::eof()
            && !f.bad(), "snapshot length");
    return b;
}

inline std::ofstream output(const std::string& path) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    return file;
}

inline void write_binary(const std::string& path, const Bytes& bytes) {
    auto f = output(path);
    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    f.close();
}
}  // namespace tutor
