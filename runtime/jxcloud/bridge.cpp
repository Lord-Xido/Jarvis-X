// Stable, bounded C interface to the existing Morton96 VM and binary codec.
#include "codec.hpp"
#include <cstring>
#include <new>

std::string process(const std::string&, const std::string&, const std::string&, int&, bool);

extern "C" int vm_call(const char* method, const char* route, const char* json,
                       int authorized, char* out, size_t capacity) noexcept {
    try {
        int code = 500;
        auto response = process(method, route, json, code, authorized == 1);
        if (response.size() >= capacity) return 500;
        std::memcpy(out, response.c_str(), response.size()+1);
        return code;
    } catch (...) {
        return 500;
    }
}

extern "C" int codec_call(int decode, const jx::Byte* input, size_t length,
                          jx::Byte* out, size_t capacity) noexcept {
    try {
        if (length > (decode ? jx::max_archive : jx::limit)) return -413;
        jx::Bytes src(input, input+length);
        auto result = decode ? jx::decode(src) : jx::encode(src);
        if (result.size() > capacity) return -413;
        if (!result.empty()) std::memcpy(out, result.data(), result.size());
        return static_cast<int>(result.size());
    } catch (const std::bad_alloc&) {
        return -503;
    } catch (const std::runtime_error&) {
        return -422;
    } catch (...) {
        return -500;
    }
}
