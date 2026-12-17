#pragma once
#include "stack_creation.cuh"

// A band has inclusive bottom (.x) and top (.y) in the row of d_stack.
// Empty iff bottom > top. The ranges always remain in their own bands.
__device__ __forceinline__ int prev_band(const short2 *r, int i, int lo) {
    while (i >= lo && r[i].x > r[i].y) --i;
    return i;
}
__device__ __forceinline__ int next_band(const short2 *r, int i, int hi) {
    while (i < hi && r[i].x > r[i].y) ++i;
    return i;
}

// Rule 3. Treat the first right site as a tentative push on the left.
// It may pop the left top, or itself be popped by the next right site.
// Once both right sites survive, the rest is already ordered. Moving
// the two endpoints has the same effect as pushing/popping those sites
// without writing past a full band or physically copying the suffix.
__device__ __forceinline__ void dev_stack_merge(const short2 *s, short2 *r,
                                                int lo, int mid, int hi) {
    int l = prev_band(r, mid-1, lo);
    int h = next_band(r, mid, hi);
    while (l >= lo && h < hi) {
        const int a = r[l].y, b = r[h].x;
        const short2 left = s[a], right = s[b];
        int prev = a-1;
        if (a == r[l].x) {
            const int p = prev_band(r, l-1, lo);
            prev = p >= lo ? int(r[p].y) : -1;
        }
        if (prev >= 0 && pop_middle(s[prev], left, right)) {
            --r[l].y;
            l = prev_band(r, l, lo);
            continue;
        }
        int next = b+1;
        if (b == r[h].y) {
            const int p = next_band(r, h+1, hi);
            next = p < hi ? int(r[p].x) : -1;
        }
        if (next >= 0 && pop_middle(left, right, s[next])) {
            ++r[h].x;
            h = next_band(r, h, hi);
            continue;
        }
        break;
    }
}
