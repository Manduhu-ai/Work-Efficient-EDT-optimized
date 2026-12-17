#pragma once
#include "stack_creation.cuh"
#include <cmath>
#include <type_traits>
#include <math_constants.h>

// First integer u in [0,n) at which b strictly beats a. An exact tie
// belongs to the earlier centre. n denotes an interval outside the image.
__device__ __forceinline__ int dev_intersection(short2 a, short2 b, int n) {
    const int numerator = q(b) - q(a);
    if (numerator < 0) return 0;
    const int first = numerator / (2 * (int(b.x)-a.x)) + 1;
    return first < n ? first : n;
}

template<class T> struct StoreDistance {
    const short2 *sites;
    T *row;
    __device__ __forceinline__ void operator()(int u, int id) const {
        if (id == EMPTY) {
            if constexpr (std::is_same<T,int>::value)
                row[u] = INT_MAX;
            else
                row[u] = CUDART_INF_F;
            return;
        }
        const short2 p = sites[id];
        const int dy = u - p.x;
        const int d2 = dy*dy + int(p.y)*p.y;
        if constexpr (std::is_same<T,int>::value) {
            row[u] = d2;
        } else {
            // Above 2^24 converting d2 to float first can lose a unit.
            row[u] = d2 <= 16777216 ? sqrtf(static_cast<float>(d2))
                                     : static_cast<float>(sqrt(static_cast<double>(d2)));
        }
    }
};
