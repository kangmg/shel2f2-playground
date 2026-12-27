#pragma once

#include <cuda_runtime.h>

namespace shellff_cuda {

// RAII guard that binds the current thread to `device` (when >= 0) and restores
// the previous CUDA device on scope exit.
struct DeviceGuard {
    int prev = -1;
    bool switched = false;
    int err = 0;

    explicit DeviceGuard(int device) {
        if (device < 0) return;
        cudaError_t rc = cudaGetDevice(&prev);
        if (rc != cudaSuccess) {
            err = int(rc);
            return;
        }
        if (prev != device) {
            rc = cudaSetDevice(device);
            if (rc != cudaSuccess) {
                err = int(rc);
                return;
            }
            switched = true;
        }
    }

    ~DeviceGuard() {
        if (switched && prev >= 0) {
            cudaSetDevice(prev);
        }
    }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

}  // namespace shellff_cuda
