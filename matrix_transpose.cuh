#pragma once
#include "edt_common.cuh"

// Original diagonal block order and padded tile. Both images are square.
// The row and column bounds also handle a partial tile on either edge.
template<class T>
__global__ void Kernel_matrix_transpose(T *A, const T *B, int size) {
    __shared__ T tem[32][33];
    const int by = blockIdx.x;
    const int bx = (blockIdx.x + blockIdx.y) % gridDim.x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x = bx * 32 + tx, y = by * 32 + ty;
    #pragma unroll
    for (int i = 0; i < 32; i += 4) {
        if (x < size && y + i < size) tem[ty + i][tx] = B[(y+i)*size + x];
    }
    __syncthreads();
    const int ox = by * 32 + tx, oy = bx * 32 + ty;
    #pragma unroll
    for (int i = 0; i < 32; i += 4) {
        if (ox < size && oy + i < size) A[(oy+i)*size + ox] = tem[tx][ty+i];
    }
}
