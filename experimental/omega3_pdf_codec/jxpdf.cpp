// JARVIS-X Omega3 / JXPDF001. See README.md for the byte layout and limits.
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <openssl/sha.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <zlib.h>

namespace {
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
using Hash = std::array<uint8_t, 32>;
using Axes = std::array<std::string, 3>;
constexpr uint32_t MAX_PDF = 32u << 20, MAX_ARCHIVE = 64u << 20;
constexpr unsigned SIDE = 512, TILE = 32, DEPTH = 4, MAX_PAGES = 16;
constexpr unsigned BRICK = TILE * TILE * DEPTH * 3;
constexpr std::string_view MAGIC = "JXPDF001";

void need(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

unsigned number(std::string_view text) {
    unsigned value = 0;
    auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    need(result.ec == std::errc{} && result.ptr == end, "invalid unsigned number");
    return value;
}

Bytes readFile(const fs::path& path, size_t cap) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    need(bool(file), "cannot open input");
    const auto n = file.tellg();
    need(n >= 0 && uint64_t(n) <= cap, "file size limit");
    Bytes data(static_cast<size_t>(n));
    file.seekg(0);
    if (!data.empty()) file.read(reinterpret_cast<char*>(data.data()), n);
    need(bool(file), "read failed");
    return data;
}

// Exclusive temporary file in the output directory. Commit only after close.
void publish(const fs::path& path, const Bytes& data) {
    std::string tmp = path.string() + ".tmp.XXXXXX";
    int fd = mkstemp(tmp.data());
    need(fd >= 0, "cannot create temporary output");
    try {
        for (size_t i = 0; i < data.size();) {
            const auto n = ::write(fd, data.data() + i, data.size() - i);
            if (n < 0 && errno == EINTR) continue;
            need(n > 0, "write failed");
            i += size_t(n);
        }
        need(::close(std::exchange(fd, -1)) == 0, "close failed");
        fs::rename(tmp, path);
    } catch (...) {
        if (fd >= 0) ::close(fd);
        ::unlink(tmp.c_str());
        throw;
    }
}

Hash hash(const uint8_t* data, size_t size) {
    Hash h{};
    need(SHA256(data, size, h.data()) != nullptr, "SHA-256 failed");
    return h;
}

Hash hash(const Bytes& b) { return hash(b.data(), b.size()); }

std::string hex(const Hash& h) {
    std::ostringstream s;
    s << std::hex << std::setfill('0');
    for (auto x : h) s << std::setw(2) << unsigned(x);
    return s.str();
}

template<class Range>
void append(Bytes& out, const Range& data) {
    out.insert(out.end(), data.begin(), data.end());
}

void u32(Bytes& b, uint32_t x) {
    for (unsigned i = 0; i < 4; ++i) b.push_back(uint8_t(x >> (8 * i)));
}

struct Reader {
    const Bytes& data;
    size_t end;
    size_t pos = 0;

    const uint8_t* take(size_t n) {
        need(n <= end - pos, "truncated archive");
        auto start = data.data() + pos;
        pos += n;
        return start;
    }

    uint32_t get() {
        auto b = take(4);
        uint32_t x = 0;
        for (unsigned i = 0; i < 4; ++i) x |= uint32_t(b[i]) << (8 * i);
        return x;
    }

    Hash digest() {
        Hash h{};
        std::copy_n(take(h.size()), h.size(), h.begin());
        return h;
    }

    std::string text(size_t n) {
        return std::string(reinterpret_cast<const char*>(take(n)), n);
    }
};

Bytes zip(const Bytes& b) {
    uLongf n = compressBound(b.size());
    Bytes out(n);
    need(compress2(out.data(), &n, b.data(), b.size(), Z_BEST_SPEED) == Z_OK,
         "zlib encode failed");
    out.resize(n);
    return out;
}

Bytes unzip(const Bytes& b, size_t n) {
    need(n > 0 && n <= MAX_PDF, "invalid expanded size");
    Bytes out(n);
    uLongf size = n;
    uLong used = b.size();
    int status = uncompress2(out.data(), &size, b.data(), &used);
    need(status == Z_OK && size == n && used == b.size(), "invalid zlib block");
    return out;
}

// One 3,000-decimal-digit index, interleaved in groups of three digits.
std::string canon(std::string s) {
    need(!s.empty() && s.size() <= 3000, "page address length");
    need(s.find_first_not_of("0123456789") == std::string::npos, "nondecimal page address");
    auto first = s.find_first_not_of('0');
    return first == std::string::npos ? "0" : s.substr(first);
}

Axes mapPage(const std::string& page) {
    auto s = canon(page);
    s.insert(0, 3000 - s.size(), '0');
    Axes axes;
    for (int i = 999; i >= 0; --i) axes[i % 3].append(s, 2997 - 3 * i, 3);
    for (auto& axis : axes) axis = canon(axis);
    return axes;
}

std::string unmapPage(Axes axes) {
    for (unsigned i = 0; i < 3; ++i) {
        const unsigned width = i == 0 ? 1002 : 999;
        axes[i] = canon(axes[i]);
        need(axes[i].size() <= width, "axis out of range");
        axes[i].insert(0, width - axes[i].size(), '0');
    }
    std::string s;
    for (int i = 999; i >= 0; --i) {
        const auto& axis = axes[i % 3];
        s.append(axis, axis.size() - 3 * (i / 3 + 1), 3);
    }
    return canon(s);
}

void checkRange(const std::string& base, uint32_t total) {
    need(total > 0, "empty page range");
    uint64_t carry = total - 1;
    for (auto i = base.rbegin(); i != base.rend() && carry; ++i)
        carry = (carry + unsigned(*i - '0')) / 10;
    for (size_t i = base.size(); i < 3000 && carry; ++i) carry /= 10;
    need(carry == 0, "virtual page range overflow");
}

struct TempDir {
    fs::path path;
    TempDir() {
        char pattern[] = "/tmp/jxpdf-XXXXXX";
        auto dir = mkdtemp(pattern);
        need(dir != nullptr, "mkdtemp failed");
        path = dir;
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void runPoppler(const std::vector<std::string>& args, const fs::path& out) {
    std::vector<char*> argv;
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    auto pid = fork();
    need(pid >= 0, "fork failed");
    if (pid == 0) {
        const rlimit cpu{30, 30}, mem{768u << 20, 768u << 20}, file{64u << 20, 64u << 20};
        if (setrlimit(RLIMIT_CPU, &cpu) || setrlimit(RLIMIT_AS, &mem) ||
            setrlimit(RLIMIT_FSIZE, &file) || !freopen(out.c_str(), "wb", stdout) ||
            !freopen("/dev/null", "wb", stderr) || setenv("LC_ALL", "C", 1))
            _exit(125);
        alarm(45);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    need(waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
         "Poppler failed (check PDF, limits and poppler-utils)");
}

struct Page {
    unsigned w, h;
    Bytes rgb;
};

Page ppm(const Bytes& b) {
    size_t i = 0;
    auto space = [](uint8_t ch) { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; };
    auto token = [&]() {
        while (i < b.size() && (space(b[i]) || b[i] == '#')) {
            if (b[i] == '#') {
                while (i < b.size() && b[i] != '\n') ++i;
            } else ++i;
        }
        auto start = i;
        while (i < b.size() && !space(b[i])) ++i;
        need(i > start, "missing PPM field");
        return std::string(b.begin() + start, b.begin() + i);
    };
    need(token() == "P6", "PPM type");
    auto w = number(token());
    auto h = number(token());
    need(token() == "255" && w && h && w <= SIDE && h <= SIDE, "PPM dimensions");
    need(i < b.size() && space(b[i]), "PPM separator");
    ++i;  // The first RGB byte can itself be whitespace.
    need(b.size() - i == w * h * 3, "PPM size");
    return {w, h, Bytes(b.begin() + i, b.end())};
}

Bytes makePPM(const Page& p) {
    std::string header = "P6\n" + std::to_string(p.w) + " " + std::to_string(p.h) + "\n255\n";
    Bytes b(header.begin(), header.end());
    append(b, p.rgb);
    return b;
}

struct Rendered {
    unsigned total = 0;
    std::vector<Page> pages;
};

Rendered render(const Bytes& pdf, unsigned limit, const std::string& base) {
    TempDir tmp;
    auto input = tmp.path / "input.pdf", info = tmp.path / "info";
    publish(input, pdf);
    runPoppler({"pdfinfo", input.string()}, info);
    auto bytes = readFile(info, 1u << 20);
    std::istringstream lines(std::string(bytes.begin(), bytes.end()));
    Rendered result;
    std::string line;
    while (std::getline(lines, line)) {
        if (line.rfind("Pages:", 0) != 0) continue;
        std::istringstream rest(line.substr(6));
        std::string count;
        rest >> count;
        result.total = number(count);
    }
    checkRange(base, result.total);
    for (unsigned p = 1; p <= std::min(result.total, limit); ++p) {
        const auto prefix = (tmp.path / "r").string();
        runPoppler({"pdftoppm", "-f", std::to_string(p), "-l", std::to_string(p),
                    "-scale-to", std::to_string(SIDE), "-singlefile", input.string(), prefix},
                   tmp.path / "stdout");
        result.pages.push_back(ppm(readFile(prefix + ".ppm", SIDE * SIDE * 3 + 1024)));
    }
    return result;
}

using Weight = std::array<unsigned, 3>;
constexpr std::array<Weight, 7> W = {{
    {4, 0, 0}, {0, 4, 0}, {0, 0, 4}, {2, 2, 0}, {2, 1, 1}, {1, 1, 2}, {1, 2, 1}
}};

size_t indexOf(unsigned x, unsigned y, unsigned z, unsigned c) {
    return ((z * TILE + y) * TILE + x) * 3 + c;
}

// At decode time each predictor can only see previously restored samples.
Bytes neural(const Bytes& in, unsigned mode, bool reverse) {
    need(in.size() == BRICK && mode < W.size(), "bad predictor mode");
    Bytes out(in.size());
    const auto& ref = reverse ? out : in;
    const auto& w = W[mode];
    for (unsigned z = 0; z < DEPTH; ++z)
        for (unsigned y = 0; y < TILE; ++y)
            for (unsigned x = 0; x < TILE; ++x)
                for (unsigned c = 0; c < 3; ++c) {
                    auto i = indexOf(x, y, z, c);
                    unsigned left = x ? ref[i - 3] : 255;
                    unsigned up = y ? ref[i - TILE * 3] : 255;
                    unsigned prev = z ? ref[i - TILE * TILE * 3] : 255;
                    unsigned pred = (w[0] * left + w[1] * up + w[2] * prev + 2) / 4;
                    out[i] = uint8_t(reverse ? in[i] + pred : in[i] - pred);
                }
    return out;
}

struct Block {
    unsigned mode;
    Bytes payload;
};

Block choose(const Bytes& raw, bool brick, uint64_t& proposals) {
    Block best{0, raw};
    auto z = zip(raw);
    ++proposals;
    if (z.size() < best.payload.size() && unzip(z, raw.size()) == raw)
        best = {1, std::move(z)};
    if (!brick) return best;
    for (unsigned j = 0; j < W.size(); ++j) {
        auto q = zip(neural(raw, j, false));
        ++proposals;
        if (q.size() < best.payload.size() && neural(unzip(q, raw.size()), j, true) == raw)
            best = {j + 2, std::move(q)};
    }
    return best;
}

void blockWrite(Bytes& a, const Bytes& raw, bool brick, uint64_t& proposals) {
    auto block = choose(raw, brick, proposals);
    u32(a, block.mode);
    u32(a, raw.size());
    u32(a, block.payload.size());
    append(a, hash(raw));
    append(a, block.payload);
}

Bytes blockRead(Reader& r, size_t expect, bool brick) {
    auto mode = r.get(), raw = r.get(), n = r.get();
    need(raw == expect && raw && n && n <= raw && mode <= (brick ? W.size() + 1 : 1),
         "invalid block header");
    need(mode || n == raw, "invalid raw size");
    auto h = r.digest();
    const auto* start = r.take(n);
    Bytes b(start, start + n);
    if (mode) b = unzip(b, raw);
    if (mode >= 2) b = neural(b, mode - 2, true);
    need(hash(b) == h, "block SHA-256 mismatch");
    return b;
}

constexpr unsigned across = SIDE / TILE;

unsigned brickCount(unsigned pages) {
    return across * across * ((pages + DEPTH - 1) / DEPTH);
}

// One canonical traversal for gathering and scattering rows. Padding stays white.
template<class Pages, class Copy>
void visitRows(Pages& pages, unsigned block, Copy copy) {
    const unsigned x0 = block % across * TILE;
    const unsigned y0 = (block / across) % across * TILE;
    const unsigned z0 = block / (across * across) * DEPTH;
    for (unsigned z = 0; z < DEPTH && z0 + z < pages.size(); ++z) {
        auto& page = pages[z0 + z];
        if (x0 >= page.w) continue;
        const unsigned bytes = 3 * std::min(TILE, page.w - x0);
        for (unsigned y = 0; y < TILE && y0 + y < page.h; ++y) {
            auto offset = ((y0 + y) * page.w + x0) * 3;
            copy(page.rgb.data() + offset, indexOf(0, y, z, 0), bytes);
        }
    }
}

struct Decoded {
    Bytes pdf;
    std::vector<Page> pages;
    unsigned total;
    std::string base;
};

bool pdfHeader(const Bytes& b) {
    return b.size() >= 5 && std::equal(b.begin(), b.begin() + 5, "%PDF-");
}

Decoded decode(const Bytes& archive) {
    need(archive.size() >= 40 && archive.size() <= MAX_ARCHIVE, "archive size");
    Reader r{archive, archive.size() - Hash{}.size()};
    auto digest = hash(archive.data(), r.end);
    need(std::equal(digest.begin(), digest.end(), archive.begin() + r.end),
         "archive SHA-256 mismatch");
    need(r.text(MAGIC.size()) == MAGIC, "format magic");
    auto pdfSize = r.get(), total = r.get(), n = r.get(), length = r.get();
    need(pdfSize && pdfSize <= MAX_PDF && n && n <= MAX_PAGES && n <= total &&
         length && length <= 3000, "header bounds");
    auto base = r.text(length);
    need(canon(base) == base && unmapPage(mapPage(base)) == base, "invalid page address");
    checkRange(base, total);
    Decoded d{blockRead(r, pdfSize, false), {}, total, base};
    need(pdfHeader(d.pdf), "decoded PDF magic");
    std::vector<Hash> hashes;
    for (unsigned k = 0; k < n; ++k) {
        auto w = r.get(), h = r.get();
        need(w && h && w <= SIDE && h <= SIDE, "raster bounds");
        hashes.push_back(r.digest());
        d.pages.push_back({w, h, Bytes(w * h * 3, 255)});
    }
    auto count = r.get();
    need(count == brickCount(n), "brick count");
    for (unsigned b = 0; b < count; ++b) {
        auto block = blockRead(r, BRICK, true);
        visitRows(d.pages, b, [&](uint8_t* row, size_t i, size_t len) {
            std::copy_n(block.data() + i, len, row);
        });
    }
    need(r.pos == r.end, "trailing bytes");
    for (unsigned i = 0; i < n; ++i)
        need(hash(d.pages[i].rgb) == hashes[i], "page SHA-256 mismatch");
    return d;
}

Bytes encode(const Bytes& pdf, unsigned limit, const std::string& base,
             uint64_t& proposals, Decoded& verified) {
    need(pdfHeader(pdf), "expected a PDF");
    auto source = render(pdf, limit, base);
    Bytes a(MAGIC.begin(), MAGIC.end());
    u32(a, pdf.size());
    u32(a, source.total);
    u32(a, source.pages.size());
    u32(a, base.size());
    append(a, base);
    blockWrite(a, pdf, false, proposals);
    for (const auto& page : source.pages) {
        u32(a, page.w);
        u32(a, page.h);
        append(a, hash(page.rgb));
    }
    unsigned count = brickCount(source.pages.size());
    u32(a, count);
    for (unsigned b = 0; b < count; ++b) {
        Bytes block(BRICK, 255);
        visitRows(source.pages, b, [&](const uint8_t* row, size_t i, size_t len) {
            std::copy_n(row, len, block.data() + i);
        });
        blockWrite(a, block, true, proposals);
    }
    append(a, hash(a));
    verified = decode(a);
    need(verified.pdf == pdf && verified.base == base && verified.total == source.total &&
         verified.pages.size() == source.pages.size(), "document round trip failed");
    for (size_t i = 0; i < source.pages.size(); ++i) {
        const auto& got = verified.pages[i];
        const auto& original = source.pages[i];
        need(got.w == original.w && got.h == original.h && got.rgb == original.rgb,
             "raster round trip failed");
    }
    return a;
}

void report(const Decoded& d, size_t size, uint64_t proposals = 0) {
    std::cout << "{\"verified\":true,\"pdf_bytes\":" << d.pdf.size()
              << ",\"archive_bytes\":" << size << ",\"pdf_pages\":" << d.total
              << ",\"raster_pages\":" << d.pages.size()
              << ",\"bricks\":" << brickCount(d.pages.size())
              << ",\"codec_proposals\":" << proposals
              << ",\"pdf_sha256\":\"" << hex(hash(d.pdf))
              << "\",\"virtual_base\":\"" << d.base << "\"}\n";
}

// Four native depth-buffered projections of a 64^3 Mandelbulb sample.
struct Vec { double x, y, z; };

bool bulb(Vec p) {
    Vec v = p;
    for (int i = 0; i < 12; ++i) {
        double r = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        if (r > 2) return false;
        if (r < 1e-12) {
            v = p;
            continue;
        }
        double t = 8 * std::acos(std::clamp(v.z / r, -1., 1.));
        double f = 8 * std::atan2(v.y, v.x), q = std::pow(r, 8);
        v = {q * std::sin(t) * std::cos(f) + p.x,
             q * std::sin(t) * std::sin(f) + p.y, q * std::cos(t) + p.z};
    }
    return true;
}

std::vector<Vec> surface() {
    constexpr int n = 64;
    auto idx = [](int x, int y, int z) { return (z * n + y) * n + x; };
    auto c = [](int x) { return 3.0 * x / (n - 1) - 1.5; };
    Bytes field(n * n * n);
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
                field[idx(x, y, z)] = bulb({c(x), c(y), c(z)});

    std::vector<Vec> points;
    for (int z = 1; z < n - 1; ++z)
        for (int y = 1; y < n - 1; ++y)
            for (int x = 1; x < n - 1; ++x) {
                int i = idx(x, y, z);
                if (field[i] && (!field[i - 1] || !field[i + 1] ||
                    !field[i - n] || !field[i + n] ||
                    !field[i - n * n] || !field[i + n * n]))
                    points.push_back({c(x), c(y), c(z)});
            }
    return points;
}

Bytes projection(const std::vector<Vec>& points, int view) {
    constexpr int side = 384;
    Bytes pix(side * side * 3);
    for (size_t i = 0; i < pix.size(); i += 3) {
        pix[i] = 8;
        pix[i + 1] = 17;
        pix[i + 2] = 29;
    }
    std::vector<double> depth(side * side, -1e10);
    double angle = .25 + view * .7, co = std::cos(angle), si = std::sin(angle);
    for (auto p : points) {
        double x = co * p.x - si * p.z, z = si * p.x + co * p.z;
        double y = .96 * p.y - .28 * z;
        z = .28 * p.y + .96 * z;
        double scale = 420 / (3.9 - z);
        int u = int(side / 2 + x * scale), v = int(side / 2 - y * scale);
        double l = std::clamp((z + 1.2) / 2.4, 0., 1.);
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                int xx = u + dx, yy = v + dy;
                if (xx < 0 || yy < 0 || xx >= side || yy >= side) continue;
                size_t j = yy * side + xx;
                if (z <= depth[j]) continue;
                depth[j] = z;
                pix[j * 3] = uint8_t(35 + 184 * l);
                pix[j * 3 + 1] = uint8_t(100 + 140 * l);
                pix[j * 3 + 2] = uint8_t(125 + 80 * l);
            }
    }
    return pix;
}

Bytes fractalPDF() {
    auto points = surface();
    Bytes out;
    auto put = [&](const std::string& s) { append(out, s); };
    put("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
    std::array<size_t, 15> offsets{};
    auto start = [&](int k) {
        offsets[k] = out.size();
        put(std::to_string(k) + " 0 obj\n");
    };
    auto end = [&]() { put("\nendobj\n"); };
    start(1);
    put("<< /Type /Catalog /Pages 2 0 R >>");
    end();
    start(2);
    put("<< /Type /Pages /Count 4 /Kids [3 0 R 6 0 R 9 0 R 12 0 R] >>");
    end();
    for (int view = 0; view < 4; ++view) {
        int page = 3 + 3 * view, img = page + 1, content = page + 2;
        start(page);
        put("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 384 384] "
            "/Resources << /XObject << /Fr " + std::to_string(img) +
            " 0 R >> >> /Contents " + std::to_string(content) + " 0 R >>");
        end();
        auto packed = zip(projection(points, view));
        start(img);
        put("<< /Type /XObject /Subtype /Image /Width 384 /Height 384 "
            "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length "
            + std::to_string(packed.size()) + " >>\nstream\n");
        append(out, packed);
        put("\nendstream");
        end();
        std::string cmd = "q 384 0 0 384 0 0 cm /Fr Do Q\n";
        start(content);
        put("<< /Length " + std::to_string(cmd.size()) + " >>\nstream\n" + cmd + "endstream");
        end();
    }
    std::ostringstream ss;
    ss << "xref\n0 15\n0000000000 65535 f \n";
    for (int i = 1; i <= 14; ++i)
        ss << std::setw(10) << std::setfill('0') << offsets[i] << " 00000 n \n";
    ss << "trailer\n<< /Size 15 /Root 1 0 R >>\nstartxref\n" << out.size() << "\n%%EOF\n";
    put(ss.str());
    return out;
}

void selftest() {
    uint64_t checks = 0, seed = 1234567;
    auto rng = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    for (unsigned i = 0; i < 1000; ++i) {
        std::string s;
        unsigned len = 1 + rng() % 3000;
        for (unsigned j = 0; j < len; ++j) s += char('0' + rng() % 10);
        s = canon(s);
        need(unmapPage(mapPage(s)) == s, "map test");
        ++checks;
    }
    for (unsigned i = 0; i < 16; ++i) {
        Bytes b(BRICK);
        for (auto& v : b) v = uint8_t(rng());
        for (unsigned mode = 0; mode < W.size(); ++mode) {
            need(neural(neural(b, mode, false), mode, true) == b, "predictor test");
            ++checks;
        }
    }
    std::cout << "{\"selftest_checks\":" << checks << ",\"passed\":true}\n";
}

void distinctPaths(const fs::path& input, const fs::path& output) {
    need(!fs::exists(output) || !fs::equivalent(input, output), "output aliases input");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        need(argc >= 2, "usage: encode|decode|verify|page|map|fractal|selftest");
        std::string op = argv[1];
        if (op == "fractal") {
            need(argc == 3, "fractal out.pdf");
            auto b = fractalPDF();
            publish(argv[2], b);
            std::cout << "{\"fractal_pages\":4,\"sha256\":\"" << hex(hash(b)) << "\"}\n";
        } else if (op == "map") {
            need(argc == 3, "map PAGE");
            auto s = canon(argv[2]);
            auto a = mapPage(s);
            need(unmapPage(a) == s, "mapping mismatch");
            std::cout << "{\"x\":\"" << a[0] << "\",\"y\":\"" << a[1]
                      << "\",\"z\":\"" << a[2] << "\",\"roundtrip\":true}\n";
        } else if (op == "encode") {
            need(argc >= 4 && argc <= 6, "encode input.pdf out.jxpdf [pages=4] [virtual_base=0]");
            unsigned n = argc >= 5 ? number(argv[4]) : 4;
            need(n >= 1 && n <= MAX_PAGES, "pages must be 1..16");
            distinctPaths(argv[2], argv[3]);
            auto base = canon(argc == 6 ? argv[5] : "0");
            auto pdf = readFile(argv[2], MAX_PDF);
            uint64_t tries = 0;
            Decoded d;
            auto a = encode(pdf, n, base, tries, d);
            publish(argv[3], a);
            report(d, a.size(), tries);
        } else if (op == "verify" || op == "decode" || op == "page") {
            need((op == "verify" && argc == 3) || (op == "decode" && argc == 4) ||
                 (op == "page" && argc == 5),
                 "verify archive | decode archive output.pdf | page archive index output.ppm");
            if (op != "verify") distinctPaths(argv[2], argv[argc - 1]);
            auto a = readFile(argv[2], MAX_ARCHIVE);
            auto d = decode(a);
            if (op == "decode") publish(argv[3], d.pdf);
            if (op == "page") {
                unsigned n = number(argv[3]);
                need(n < d.pages.size(), "page not cached");
                publish(argv[4], makePPM(d.pages[n]));
            }
            report(d, a.size());
        } else {
            need(op == "selftest" && argc == 2, "unknown command or arguments");
            selftest();
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "JXPDF: " << e.what() << "\n";
        return 1;
    }
}
