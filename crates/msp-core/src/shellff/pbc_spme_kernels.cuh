#pragma once

#include <cuda_runtime.h>
#include <cufft.h>
#include <cub/block/block_reduce.cuh>

#include "pbc_mesh.cuh"

__device__ inline double warp_sum(double x) {
    for (int delta = 16; delta > 0; delta /= 2)
        x += __shfl_down_sync(0xffffffff, x, delta);
    return x;
}

// A warp handles one atom. Each lane spreads a subset of its p^3 grid points.
template <int P>
__global__ void spread_mesh(
    const Spline* splines, const double* q, const double* mu, MeshShape shape,
    int atoms, bool dipoles, double* grid
) {
    const int atom = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (atom >= atoms) return;
    const auto& s = splines[atom];
    double mu_u[3] = {};
    if (dipoles) {
        for (int k = 0; k < 3; ++k) {
            mu_u[k] = shape.k_hinv[0][k] * mu[3 * atom] +
                      shape.k_hinv[1][k] * mu[3 * atom + 1] +
                      shape.k_hinv[2][k] * mu[3 * atom + 2];
        }
    }
    const double charge = q[atom];
    if (charge == 0.0 && mu_u[0] == 0.0 && mu_u[1] == 0.0 && mu_u[2] == 0.0) return;
    for (int point = threadIdx.x % 32; point < P * P * P; point += 32) {
        const int a = point / (P * P), b = (point / P) % P, c = point % P;
        const int index = (s.idx[0][a] * shape.dims[1] + s.idx[1][b]) * shape.dims[2] + s.idx[2][c];
        const double w0 = s.m0[0][a], w1 = s.m0[1][b], w2 = s.m0[2][c];
        const double v = (charge * (w0 * w1) + mu_u[0] * (s.m1[0][a] * w1) +
                          mu_u[1] * (w0 * s.m1[1][b])) * w2 +
                          mu_u[2] * (w0 * w1) * s.m1[2][c];
        atomicAdd(grid + index, v);
    }
}

__global__ void apply_influence(cufftDoubleComplex* frequency, const double* influence, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        double c = influence[idx];
        frequency[idx].x *= c;
        frequency[idx].y *= c;
    }
}

template <int P>
__global__ void gather_mesh(
    const Spline* splines, const double* grid, MeshShape shape, int atoms, bool dipoles,
    double* potential, double* out_mu
) {
    const int atom = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (atom >= atoms) return;
    const auto& s = splines[atom];
    double value = 0.0, grad[3] = {};
    const int lane = threadIdx.x % 32;
    for (int point = lane; point < P * P * P; point += 32) {
        const int a = point / (P * P), b = (point / P) % P, c = point % P;
        const int index = (s.idx[0][a] * shape.dims[1] + s.idx[1][b]) * shape.dims[2] + s.idx[2][c];
        const double phi = grid[index];
        const double w0 = s.m0[0][a], w1 = s.m0[1][b], w2 = s.m0[2][c];
        value += phi * (w0 * w1 * w2);
        if (dipoles) {
            grad[0] += phi * (s.m1[0][a] * w1 * w2);
            grad[1] += phi * (w0 * s.m1[1][b] * w2);
            grad[2] += phi * (w0 * w1 * s.m1[2][c]);
        }
    }
    value = warp_sum(value);
    if (dipoles)
        for (double& v : grad) v = warp_sum(v);
    if (lane == 0) {
        potential[atom] += value;
        if (dipoles) {
            for (int c = 0; c < 3; ++c)
                out_mu[3 * atom + c] += shape.k_hinv[c][0] * grad[0] +
                    shape.k_hinv[c][1] * grad[1] + shape.k_hinv[c][2] * grad[2];
        }
    }
}

template <int BlockSize>
__global__ void spectral_virial(
    cufftDoubleComplex* left, const cufftDoubleComplex* right, const double* influence, int count,
    MeshInput shape, EwaldVirial* virial
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    EwaldVirial local{};
    if (idx < count) {
        const double c = influence[idx];
        const auto a = left[idx];
        auto b = a;
        if (right) b = right[idx];
        left[idx] = {c * a.x, c * a.y};

        if (c != 0.0) {
            const int half = shape.shape.dims[2] / 2 + 1;
            const int z = idx % half;
            int mx = idx / half / shape.shape.dims[1], my = (idx / half) % shape.shape.dims[1];
            if (mx > shape.shape.dims[0] / 2) mx -= shape.shape.dims[0];
            if (my > shape.shape.dims[1] / 2) my -= shape.shape.dims[1];
            double k[3];
            for (int j = 0; j < 3; ++j)
                k[j] = mx * shape.recip[0][j] + my * shape.recip[1][j] + z * shape.recip[2][j];
            const double kk = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
            // Interior positive z planes represent both members of a Hermitian pair.
            const double weight = (z == 0 || z == shape.shape.dims[2] / 2) ? 1.0 : 2.0;
            const double e = weight * (right ? c : 0.5 * c) * (a.x * b.x + a.y * b.y);
            const double bv = 2.0 * (1.0 / kk + shape.inv_4k2);
            for (int j = 0; j < 3; ++j)
                for (int l = 0; l < 3; ++l) local.value[j][l] = e * (bv * k[j] * k[l] - (j == l));
        }
    }
    using Reduce = cub::BlockReduce<EwaldVirial, BlockSize>;
    __shared__ typename Reduce::TempStorage storage;
    const auto block = Reduce(storage).Sum(local);
    if (threadIdx.x == 0) {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) atomicAdd(&virial->value[a][b], block.value[a][b]);
    }
}
