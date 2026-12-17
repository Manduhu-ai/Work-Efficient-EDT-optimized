#pragma once
#include "Init.cuh"
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <type_traits>
#include <utility>

// Independent CPU checks only. No part of this file participates in the
// CUDA transform or the timing interval.
namespace reference {

inline std::vector<int> brute_force(const Image &a, int n) {
    std::vector<std::pair<int,int>> sites;
    for (int i = 0; i < n*n; ++i)
        if (a[i] != EMPTY) sites.emplace_back(i/n, i%n);
    std::vector<int> out(a.size(), INT_MAX);
    for (int k = 0; k < n*n; ++k) {
        for (const auto &p : sites) {
            const int dx = k%n - p.second, dy = k/n - p.first;
            out[k] = std::min(out[k], dx*dx + dy*dy);
        }
    }
    return out;
}

// The index of the best source row is monotone down a column. Search
// all allowed source rows at the midpoint, then narrow each half.
// No stacks, intersection arithmetic or CUDA scan code is reused here.
inline void solve_column(const int *cost, int *dest, int stride, int first,
                         int last, int lo, int hi) {
    if (first > last) return;
    const int mid = (first + last) / 2;
    int best = INT_MAX, arg = lo;
    for (int k = lo; k <= hi; ++k) {
        if (cost[k] == INT_MAX) continue;
        const int v = cost[k] + (mid - k)*(mid - k);
        if (v < best) { best = v; arg = k; }
    }
    dest[mid*stride] = best;
    solve_column(cost, dest, stride, first, mid-1, lo, arg);
    solve_column(cost, dest, stride, mid+1, last, arg, hi);
}

inline std::vector<int> squared(const Image &a, int n) {
    if (n <= 33) return brute_force(a, n);
    std::vector<int> d(a.size(), INT_MAX);
    bool any = false;
    for (int y = 0; y < n; ++y) {
        int last = -1;
        for (int x = 0; x < n; ++x) {
            if (a[y*n+x] != EMPTY) { last = x; any = true; }
            if (last >= 0) d[y*n+x] = (x-last)*(x-last);
        }
        last = n;
        for (int x = n-1; x >= 0; --x) {
            if (a[y*n+x] != EMPTY) last = x;
            if (last < n) d[y*n+x] = std::min(d[y*n+x], (last-x)*(last-x));
        }
    }
    if (!any) return d;
    std::vector<int> cost(n);
    for (int x = 0; x < n; ++x) {
        for (int y = 0; y < n; ++y) cost[y] = d[y*n+x];
        solve_column(cost.data(), d.data()+x, n, 0, n-1, 0, n-1);
    }
    return d;
}

template<class T>
inline void compare(const std::vector<T> &got, const std::vector<int> &expected, int n) {
    if (got.size() != expected.size()) throw std::runtime_error("Incorrect output length");
    std::size_t bad = 0;
    std::ostringstream first;
    for (std::size_t i = 0; i < got.size(); ++i) {
        T correct;
        if constexpr (std::is_same<T,int>::value) correct = expected[i];
        else correct = expected[i] == INT_MAX ? std::numeric_limits<float>::infinity()
                                               : float(std::sqrt(double(expected[i])));
        if (got[i] != correct) {
            if (!bad) {
                first.precision(10);
                first << (std::is_same<T,int>::value ? "squared" : "FP32")
                      << " at (x=" << i%n << ", y=" << i/n << ") expected "
                      << correct << ", got " << got[i];
            }
            ++bad;
        }
    }
    if (bad) throw std::runtime_error(std::to_string(bad) + " mismatches, first " + first.str());
}

template<class Test>
inline void cases(Test test) {
    test(1, "no features", Image(1, EMPTY));
    test(1, "one feature", Image(1, 0));
    for (const int n : {2, 3, 7, 31, 32, 33, 63, 65, 127, 128, 129, 255, 257, 511,
                        512, 513, 1023, 1024, 1025, 1537, 2048, 2049}) {
        test(n, "random", initImage(n, n <= 33 ? 35. : 1., 16));
    }
    for (const int n : {512, 1024}) {
        Image a(n*n, EMPTY);
        test(n, "empty", a);
        a[0] = 0;
        test(n, "one corner", a);
        a[n*n-1] = short(n-1);
        test(n, "opposite corners and ties", a);
        test(n, "all features", initImage(n, 100., 0));
        test(n, "dense", initImage(n, 55., 42));
        a.assign(n*n, EMPTY);
        for (int y = 0; y < n; ++y) {
            a[y*n] = 0; a[y*n+100] = 100; a[y*n+n-1] = short(n-1);
        }
        test(n, "columns 0,100,last", a);
        a.assign(n*n, EMPTY);
        for (int y = 0; y < n; ++y) {
            if (y%8 != 4 && y%8 != 5) a[y*n] = 0;
            if (y%8 != 2 && y%8 != 3) a[y*n+n-1] = short(n-1);
        }
        test(n, "repeating edge pattern", a);
    }
    Image a(2049*2049, EMPTY);
    for (int y : {0, 31, 32, 1023, 1024, 2048})
        for (int x : {0, 32, 1023, 1025, 2048}) a[y*2049+x] = short(x);
    test(2049, "sparse tile and warp boundaries", a);
    // A long gap and unequal horizontal distances create clipped intervals.
    a.assign(2049*2049, EMPTY);
    a[2048] = 2048; a[2049] = 0; a[2048*2049] = 0;
    test(2049, "clipped intersections", a);
}
} // namespace reference
