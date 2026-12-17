#pragma once
#include "step_3.cuh"
#include "stack_merge.cuh"

// Three scan levels. A word represents 32 pixels.
// Each group of 32 words (1024 pixels) gets another 32-bit mask.
// Lanes beyond the right edge contribute zeros to the ballot.
struct EdtBits {
    unsigned words[MAX_SIDE / 32];
    unsigned groups[MAX_SIDE / 1024];
};
union EdtScratch {
    short2 ranges[STACKS];
    EdtBits bits;  // the ranges are dead before the marker scan begins
};

__device__ __forceinline__ unsigned below_bit(int bit) {
    return (1u << bit) - 1u;
}
__device__ __forceinline__ unsigned above_bit(int bit) {
    return (FULL_WARP << bit) << 1;
}

// The inclusive forward and backward scans both consult the same ballots.
// The source may be a feature row or the array of interval-start markers.
__device__ __forceinline__ unsigned build_bits(const short *src, int n, EdtBits &bits) {
    const int t = threadIdx.x, lane = t & 31;
    const int words = (n+31) >> 5, groups = (n+1023) >> 10;
    for (int w = t >> 5; w < words; w += int(blockDim.x) >> 5) {
        const int k = 32*w + lane;
        const unsigned mask = __ballot_sync(FULL_WARP, k < n && src[k] != EMPTY);
        if (lane == 0) bits.words[w] = mask;
    }
    __syncthreads();
    for (int g = t >> 5; g < groups; g += int(blockDim.x) >> 5) {
        const int w = 32*g + lane;
        const unsigned nonempty = __ballot_sync(FULL_WARP, w < words && bits.words[w] != 0u);
        if (lane == 0) bits.groups[g] = nonempty;
    }
    __syncthreads();
    return __ballot_sync(FULL_WARP, lane < groups && bits.groups[lane] != 0u);
}

template<bool Right>
__device__ __forceinline__ int end_bit(unsigned value) {
    if constexpr (Right) return __ffs(value) - 1;
    else return 31 - __clz(value);
}

// Compute the closest occupied position in the chosen direction. No
// shuffle or barrier occurs inside this possibly divergent routine.
template<bool Right>
__device__ __forceinline__ int scan_position(const EdtBits &b, unsigned active, int k) {
    int w = k >> 5;
    const int lane = k & 31;
    const unsigned local = b.words[w] &
        (Right ? (FULL_WARP << lane) : (FULL_WARP >> (31-lane)));
    if (local) return 32*w + end_bit<Right>(local);

    int g = w >> 5;
    unsigned available = b.groups[g] &
        (Right ? above_bit(w & 31) : below_bit(w & 31));
    if (!available) {
        const unsigned other = active & (Right ? above_bit(g) : below_bit(g));
        if (!other) return -1;
        g = end_bit<Right>(other);
        available = b.groups[g];
    }
    w = 32*g + end_bit<Right>(available);
    return 32*w + end_bit<Right>(b.words[w]);
}

// Step 1. In the encoded input a feature at x has the value x.
// Fuse the two directions and minimum selection with one global read.
__global__ void fused_rows(const short *input, short *dist, int n) {
    __shared__ EdtBits bits;
    const int base = blockIdx.x * n;
    const unsigned active = build_bits(input+base, n, bits);
    for (int x = threadIdx.x; x < n; x += blockDim.x) {
        const int a = scan_position<false>(bits, active, x);
        const int b = scan_position<true>(bits, active, x);
        const int dl = a < 0 ? int(EMPTY) : x-a;
        const int dr = b < 0 ? int(EMPTY) : b-x;
        dist[base+x] = static_cast<short>(dl < dr ? dl : dr);
    }
}

inline int column_bytes(int n) {
    return STACKS * (band_width(n) | 1) * int(sizeof(short2)) + n * int(sizeof(short));
}

// Steps 2 and 3 share a block for one transposed row. Only the first
// STACKS threads own bands. All threads load, propagate and write back.
template<class T>
__global__ void fused_columns(const short *input, T *dist, int n) {
    extern __shared__ short2 candidates[];
    __shared__ EdtScratch scratch;
    const int t = threadIdx.x, base = blockIdx.x*n;
    const int width = (n+STACKS-1)/STACKS;
    const int pitch = width | 1;  // odd band stride in 32-bit shared words
    short *starts = reinterpret_cast<short *>(candidates + STACKS*pitch);
    short2 *r = scratch.ranges;
    const int shift = 31 - __clz(unsigned(width));
    const bool power2 = (width & (width-1)) == 0;

    // Adjacent lanes fetch adjacent input samples even for long bands.
    for (int p = t; p < n; p += blockDim.x) {
        const int pad = pitch == width ? 0 : (power2 ? p >> shift : p/width);
        candidates[p+pad] = make_short2(static_cast<short>(p), input[base+p]);
        starts[p] = EMPTY;
    }
    __syncthreads();

    if (t < STACKS) {
        const int bottom = t*pitch, origin = t*width;
        int count = 0;
        for (int k = 0; k < width && origin+k < n; ++k) {
            const short2 v = candidates[bottom+k];
            if (v.y == EMPTY) continue;
            // In-place stack creation. The next push cannot overwrite
            // any candidate which has not yet been read by its owner.
            while (count >= 2 && pop_middle(candidates[bottom+count-2],
                                            candidates[bottom+count-1], v))
                --count;
            candidates[bottom+count] = v;
            ++count;
        }
        r[t] = make_short2(static_cast<short>(bottom), static_cast<short>(bottom+count-1));
    }
    __syncthreads();
    for (int step = 2; step <= STACKS; step *= 2) {
        if (t < STACKS/step) {
            const int lo = t*step;
            dev_stack_merge(candidates, r, lo, lo + step/2, lo + step);
        }
        __syncthreads();
    }

    // The bands are already ordered. Keep their original indices as
    // labels. No global compaction is required. Within each band the
    // preceding interval's end becomes the next start.
    if (t < STACKS && r[t].x <= r[t].y) {
        const int first = r[t].x, last = r[t].y;
        const int before = prev_band(r, t-1, 0);
        const int after = next_band(r, t+1, STACKS);
        int lo = before < 0 ? 0 :
            dev_intersection(candidates[r[before].y], candidates[first], n);
        for (int j = first; j <= last; ++j) {
            const int next = j < last ? j+1 : (after < STACKS ? int(r[after].x) : -1);
            const int hi = next < 0 ? n : dev_intersection(candidates[j], candidates[next], n);
            if (lo < hi) starts[lo] = static_cast<short>(j);
            lo = hi;
        }
    }
    __syncthreads();  // all readers of ranges finished, markers complete
    const unsigned active = build_bits(starts, n, scratch.bits);
    const StoreDistance<T> write{candidates, dist+base};
    for (int u = t; u < n; u += blockDim.x) {
        const int pos = scan_position<false>(scratch.bits, active, u);
        write(u, pos < 0 ? int(EMPTY) : int(starts[pos]));
    }
}
