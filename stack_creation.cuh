#pragma once
#include "edt_common.cuh"

// q(p) is the constant term in (u-p.x)^2 + p.y^2.
__device__ __forceinline__ int q(short2 p) {
    return int(p.x)*p.x + int(p.y)*p.y;
}

// Rule 1. Three centres are ordered a.x < b.x < c.x. Retain b iff
// intersection(a,b) < intersection(b,c). Cross-products need 64 bits
// even where every squared distance fits in 32 bits. Equal integer
// interval starts from different real intersections are handled in step 3.
__device__ __forceinline__ bool pop_middle(short2 a, short2 b, short2 c) {
    const int ab = q(b) - q(a), bc = q(c) - q(b);
    return static_cast<long long>(ab) * (c.x - b.x)
        >= static_cast<long long>(bc) * (b.x - a.x);
}
