#pragma once

#include <cufft.h>
#include "pbc_ewald_types.cuh"

#define CUDA_OK(call) do { if (auto status = (call); status != cudaSuccess) return int(status); } while (0)
#define FFT_OK(call) do { if (auto status = (call); status != CUFFT_SUCCESS) return 10000 + int(status); } while (0)

struct StreamGuard {
    cudaStream_t stream;
    ~StreamGuard() { if (stream) cudaStreamSynchronize(stream); }
};

template <class T>
struct Buffer {
    T* data = nullptr;
    std::size_t capacity = 0;

    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (data) cudaFree(data); }

    int reserve(std::size_t count) {
        if (count <= capacity) return 0;
        if (data) {
            const auto rc = cudaFree(data);
            data = nullptr;
            capacity = 0;
            CUDA_OK(rc);
        }
        // Leave room for pair-count variation between frames.
        const auto size = count + count / 8;
        CUDA_OK(cudaMalloc(&data, size * sizeof(T)));
        capacity = size;
        return 0;
    }

    cudaError_t upload(const T* source, std::size_t count, cudaStream_t stream) {
        if (!count) return cudaSuccess;
        return cudaMemcpyAsync(data, source, count * sizeof(T), cudaMemcpyHostToDevice, stream);
    }

    cudaError_t download(T* destination, std::size_t count, cudaStream_t stream) const {
        if (!count) return cudaSuccess;
        return cudaMemcpyAsync(destination, data, count * sizeof(T), cudaMemcpyDeviceToHost, stream);
    }
};

using Vector = double[3];
struct EwaldVirial {
    double value[3][3];

    __device__ EwaldVirial operator+(const EwaldVirial& other) const {
        EwaldVirial result;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) result.value[a][b] = value[a][b] + other.value[a][b];
        return result;
    }
};

struct Spline {
    int idx[3][6];
    double m0[3][6], m1[3][6];
};

struct MeshShape {
    int dims[3];
    int order;
    double k_hinv[3][3];
};

struct MeshInput {
    MeshShape shape;
    double recip[3][3], prefactor, inv_4k2;
    int has_mu, has_quad, has_formal;
};
static_assert(sizeof(MeshInput) == 192);

struct HigherSpline {
    double m2[3][6], m3[3][6];
};

// Orthorhombic mixed water path. Each axis stores its linear grid offset
// and the value and first three Cartesian derivatives at each knot.
struct WaterSpline {
    float4 coeff[3][6];
    int offset[3][6];
};

// One stream and plan pair cover setup, every PCG iteration and both force passes.
struct DeviceMesh {
    MeshInput input{};
    bool influence_ready = false;
    // The mesh influence depends on the lattice, damping and B-spline
    // discretization. Reuse across positions and charge configurations.
    bool same_influence(const MeshInput& next) const {
        if (!influence_ready || input.shape.order != next.shape.order ||
            input.prefactor != next.prefactor || input.inv_4k2 != next.inv_4k2) return false;
        for (int a = 0; a < 3; ++a) {
            if (input.shape.dims[a] != next.shape.dims[a]) return false;
            for (int b = 0; b < 3; ++b)
                if (input.recip[a][b] != next.recip[a][b]) return false;
        }
        return true;
    }
    // Optional packed [potential(n), dipole gradient(3n)] for an XL trial.
    double* trial_fields = nullptr;
    // Force-only XL uses the sum of formal-charge and permanent-dipole fields.
    bool merge_reference = false;
    cudaStream_t stream = nullptr;
    cufftHandle forward = 0, inverse = 0;
    int fft_dims[3] = {};
    int nr = 0, nf = 0;
    Buffer<Spline> splines;
    Buffer<HigherSpline> higher;
    Buffer<double> moduli, influence, grid, quad_grid;
    Buffer<cufftDoubleComplex> frequency, quad_frequency;
    Buffer<WaterSpline> water_splines;
    Buffer<float> water_grid;
    Buffer<cufftComplex> water_spectrum;
    int water_forces(const MeshInput& mesh, const EwaldAtom* atoms, int n, const double* q,
                     const Vector* total, EwaldSummary* output, EwaldDerivatives* deriv,
                     double* out_fields, bool fast_reciprocal);

    ~DeviceMesh() {
        if (forward) cufftDestroy(forward);
        if (inverse) cufftDestroy(inverse);
    }

    int prepare(const MeshInput& mesh, const EwaldAtom* atoms,
                int n, EwaldSummary* output);
    int gradients(const EwaldAtom* atoms, int n, const double* charge, const Vector* total,
                  bool polarize, EwaldDerivatives* out, EwaldVirial* virial);
};

const DeviceMesh& shellff_cuda_ewald_mesh(const void* handle);
