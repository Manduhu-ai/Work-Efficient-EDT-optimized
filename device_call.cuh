#pragma once

#include "matrix_transpose.cuh"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

inline void edt_check_cuda(cudaError_t status, const char *action) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(action) + " failed (" +
                                 cudaGetErrorName(status) + ") " + cudaGetErrorString(status));
}
#define EDT_CUDA(call) edt_check_cuda((call), #call)

inline int checked_side(int size) {
    if (size < 1 || size > MAX_SIDE)
        throw std::invalid_argument("Square image side must be between 1 and 16384");
    return size;
}

template<class T> struct DeviceBuffer {
    T *p = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        EDT_CUDA(cudaMalloc(reinterpret_cast<void **>(&p), count*sizeof(T)));
    }
    ~DeviceBuffer() { if (p) cudaFree(p); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};
