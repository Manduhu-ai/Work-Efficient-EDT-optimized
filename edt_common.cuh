#pragma once

#include <cuda_runtime.h>
#include <climits>

// A row pixel is its column number for a feature, EMPTY otherwise.
// A candidate short2 stores (original row, absolute horizontal distance).
constexpr short EMPTY = SHRT_MAX;
constexpr int STACKS = 128;
constexpr int MAX_SIDE = 16384;
constexpr unsigned FULL_WARP = 0xffffffffu;
static_assert(CHAR_BIT == 8 && sizeof(short) == 2 && sizeof(int) == 4);
static_assert(MAX_SIDE < EMPTY && 2LL * (MAX_SIDE-1) * (MAX_SIDE-1) < INT_MAX);

inline int band_width(int n) { return (n + STACKS - 1) / STACKS; }
