#pragma once
#include "device_call.cuh"
#include "fused_kernels.cuh"
#include <algorithm>

constexpr int FUSED_STAGES = 4;
inline constexpr const char *FUSED_LABELS[FUSED_STAGES] = {
    "1  two scans + minimum", "   transpose in",
    "2+3 stacks + intervals + EDT", "   transpose out"
};

template<class T> class FusedWorkspace {
    static_assert(std::is_same<T,float>::value || std::is_same<T,int>::value);
    static_assert(sizeof(T)==4);
    const int n, nt, scratch_bytes;
    const std::size_t pixels;
    DeviceBuffer<short> input;
    DeviceBuffer<T> temp, result;
    int static_bytes = 0;

    static void mark(cudaEvent_t *events, int stage, bool check) {
        if (check && stage) edt_check_cuda(cudaGetLastError(), FUSED_LABELS[stage-1]);
        if (events) EDT_CUDA(cudaEventRecord(events[stage]));
    }

public:
    explicit FusedWorkspace(int size, int threads = 256)
        : n(checked_side(size)), nt(threads), scratch_bytes(column_bytes(n)),
          pixels(std::size_t(n)*n), input(pixels), temp(pixels), result(pixels) {
        if (nt != 128 && nt != 256 && nt != 512)
            throw std::invalid_argument("Expected a block size of 128, 256 or 512");
        cudaFuncAttributes attr{};
        EDT_CUDA(cudaFuncGetAttributes(&attr, fused_columns<T>));
        static_bytes = int(attr.sharedSizeBytes);
        if (scratch_bytes + static_bytes > 48*1024) {
            int device = 0, max_shared = 0;
            EDT_CUDA(cudaGetDevice(&device));
            EDT_CUDA(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
            if (scratch_bytes + static_bytes > max_shared) {
                throw std::runtime_error("Fused column kernel needs " +
                    std::to_string(scratch_bytes + static_bytes) + " shared bytes per block, limit " +
                    std::to_string(max_shared) + ". Try a smaller image.");
            }
            EDT_CUDA(cudaFuncSetAttribute(fused_columns<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                     std::min(column_bytes(MAX_SIDE), max_shared - static_bytes)));
        }
    }
    int column_shared_bytes() const { return static_bytes + scratch_bytes; }
    int blocks_per_sm() const {
        int blocks = 0;
        EDT_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, fused_columns<T>, nt, scratch_bytes));
        return blocks;
    }
    void upload(const short *a) {
        EDT_CUDA(cudaMemcpy(input.p, a, pixels*sizeof(short), cudaMemcpyHostToDevice));
    }
    void download(T *out) const {
        EDT_CUDA(cudaMemcpy(out, result.p, pixels*sizeof(T), cudaMemcpyDeviceToHost));
    }
    const T *device_output() const { return result.p; }

    void launch(cudaEvent_t *events = nullptr, bool check = true) {
        const dim3 grid((n+31)/32, (n+31)/32), threads(32,4);
        // The two 32-bit scratch allocations initially hold 16-bit
        // intermediates. Each view is dead before the wider store. The
        // input stays intact for repeated launches. Total = 10*N*N bytes.
        auto *horizontal = reinterpret_cast<short *>(temp.p);
        auto *transposed = reinterpret_cast<short *>(result.p);
        mark(events, 0, check);
        fused_rows<<<n,nt>>>(input.p, horizontal, n);
        mark(events, 1, check);
        Kernel_matrix_transpose<short><<<grid,threads>>>(transposed,horizontal,n);
        mark(events, 2, check);
        fused_columns<T><<<n,nt,scratch_bytes>>>(transposed,temp.p,n);
        mark(events, 3, check);
        Kernel_matrix_transpose<T><<<grid,threads>>>(result.p,temp.p,n);
        mark(events, 4, check);
        if (!check) EDT_CUDA(cudaGetLastError());
    }
};

template<class T>
inline int compute_fused_GPU(const short *A, T *B, int size, int threads = 256) {
    FusedWorkspace<T> work(size, threads);
    work.upload(A);
    work.launch();
    work.download(B);
    return 0;
}
