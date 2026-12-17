#pragma once
#include "edt_common.cuh"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Image = std::vector<short>;

inline Image initImage(int n, double percent, std::uint32_t seed) {
    Image a(std::size_t(n)*n, EMPTY);
    std::mt19937 rng(seed);
    const auto threshold = static_cast<std::uint64_t>((percent / 100.) * 4294967296.);
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x)
            if (rng() < threshold) a[y*n+x] = static_cast<short>(x);
    return a;
}

// Small, self-contained PGM loader replacing the unavailable mypgm.h.
// It consumes the header separator once so a dark first binary sample
// (including 0x0A or '#') is never skipped as whitespace or a comment.
inline int pgm_number(std::istream &in) {
    for (;;) {
        in >> std::ws;
        if (in.peek() != '#') break;
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    int v;
    if (!(in >> v)) throw std::runtime_error("Invalid or truncated PGM");
    return v;
}

inline Image load_image_data(const std::string &path, int &n) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    std::string type;
    in >> type;
    if (type != "P5" && type != "P2") throw std::runtime_error("Expected a P5 or P2 PGM");
    const int w = pgm_number(in), h = pgm_number(in), level = pgm_number(in);
    if (w != h || w < 1 || w > MAX_SIDE || level < 1 || level > 65535)
        throw std::runtime_error("Expected a square PGM of side 1..16384 and maxval 1..65535");
    if (type == "P5") {
        const int separator = in.get();
        if (separator == EOF || !std::isspace(static_cast<unsigned char>(separator)))
            throw std::runtime_error("Missing PGM header separator");
        if (separator == '\r' && in.peek() == '\n') in.get();
    }
    n = w;
    Image a(std::size_t(n)*n, EMPTY);
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            int v;
            if (type == "P2") v = pgm_number(in);
            else {
                v = in.get();
                if (level > 255) {
                    const int low = in.get();
                    if (low == EOF) throw std::runtime_error("Truncated PGM raster");
                    v = v * 256 + low;
                }
            }
            if (v < 0 || v > level) throw std::runtime_error("Invalid or missing PGM sample");
            if (v * 255 < 127 * level) a[y*n+x] = static_cast<short>(x);
        }
    }
    return a;
}

template<class T>
inline void save_distances(const std::string &path, const std::vector<T> &data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot open output " + path);
    out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size()*sizeof(T)));
    out.close();
    if (!out) throw std::runtime_error("Output write failed for " + path);
}
