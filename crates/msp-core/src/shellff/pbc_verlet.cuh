#pragma once

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <climits>
#include <cmath>
#include <memory>
#include <new>
#include "pbc_mesh.cuh"

struct CandidateRows {
    const int64_t* offsets;
    const int* neighbors;
};

namespace verlet {

constexpr double skin = 1.5;  // bohr
constexpr int lanes = 64;

struct Bins {
    int dims[3];
    double h[3][3], radius2;
    const int* offsets;
    const int* ids;

    __host__ __device__ int coordinate(double s, int axis) const {
        const int bin = int(s * dims[axis]);
        return bin < 0 ? 0 : (bin >= dims[axis] ? dims[axis] - 1 : bin);
    }
    __host__ __device__ int index(int x, int y, int z) const {
        return (x * dims[1] + y) * dims[2] + z;
    }
    __device__ int adjacent(int center, int delta, int axis) const {
        const int c = center + delta;
        return c < 0 ? c + dims[axis] : (c >= dims[axis] ? c - dims[axis] : c);
    }
};

template <class Atom, bool Half, bool Fill>
__global__ void candidates(
    const Atom* atoms, Bins bins, int64_t* counts, const int64_t* offsets, int* neighbors
) {
    const int i = blockIdx.x, lane = threadIdx.x;
    const auto& a = atoms[i];
    // With two bins per axis the two adjacent cells have the same ID.
    int center[3];
    for (int k = 0; k < 3; ++k) center[k] = bins.coordinate(a.fractional[k], k);
    int count = 0;
    __shared__ int next;
    if constexpr (Fill) {
        if (lane == 0) next = int(offsets[i]);
        __syncthreads();
    }
    for (int dx = -1; dx <= int(bins.dims[0] > 2); ++dx)
    for (int dy = -1; dy <= int(bins.dims[1] > 2); ++dy)
    for (int dz = -1; dz <= int(bins.dims[2] > 2); ++dz) {
        const int bin = bins.index(bins.adjacent(center[0], dx, 0), bins.adjacent(center[1], dy, 1),
                                   bins.adjacent(center[2], dz, 2));
        for (int slot = bins.offsets[bin] + lane; slot < bins.offsets[bin + 1]; slot += lanes) {
            const int j = bins.ids[slot];
            if (Half ? j <= i : j == i) continue;
            const auto& b = atoms[j];
            double image[3];
            for (int k = 0; k < 3; ++k) image[k] = nearbyint(a.fractional[k] - b.fractional[k]);
            double r2 = 0.0;
            for (int k = 0; k < 3; ++k) {
                // Count and fill must make identical decisions at the list radius.
                const double shift = __dadd_rn(__dadd_rn(__dmul_rn(image[0], bins.h[0][k]),
                    __dmul_rn(image[1], bins.h[1][k])), __dmul_rn(image[2], bins.h[2][k]));
                const double d = a.position[k] - (b.position[k] + shift);
                r2 = __dadd_rn(r2, __dmul_rn(d, d));
            }
            if (r2 < bins.radius2) {
                if constexpr (Fill) neighbors[atomicAdd(&next, 1)] = j;
                else ++count;
            }
        }
    }
    if constexpr (!Fill) {
        using Reduce = cub::BlockReduce<int, lanes>;
        __shared__ typename Reduce::TempStorage temp;
        const int sum = Reduce(temp).Sum(count);
        if (lane == 0) counts[i] = sum;
    }
}

struct Site {
    double position[3], fractional[3];
};

// Each CUDA workspace owns its own reference geometry. Reuse depends only on
// positions and the lattice. Fragment rules and weights are applied on every visit.
struct List {
    std::unique_ptr<Site[]> reference;
    int size = 0;
    double cutoff2 = 0.0, h[3][3] = {};
    Buffer<int> bin_offsets, ids, neighbors;
    Buffer<int64_t> counts, offsets;
    Buffer<unsigned char> scratch;

    template <class Atom, class Geometry>
    bool valid(const Atom* atoms, int n, const Geometry& geo) const {
        if (n != size || cutoff2 != geo.cutoff2) return false;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) if (geo.h[a][b] != h[a][b]) return false;
        for (int i = 0; i < n; ++i) {
            double r2 = 0;
            for (int k = 0; k < 3; ++k) {
                const double d = atoms[i].position[k] - reference[i].position[k];
                r2 += d * d;
            }
            if (r2 < 0.25 * skin * skin) continue;
            double image[3];
            for (int k = 0; k < 3; ++k)
                image[k] = std::round(atoms[i].fractional[k] - reference[i].fractional[k]);
            r2 = 0;
            for (int k = 0; k < 3; ++k) {
                const double shift = image[0]*h[0][k] + image[1]*h[1][k] + image[2]*h[2][k];
                const double d = atoms[i].position[k] - reference[i].position[k] - shift;
                r2 += d * d;
            }
            if (r2 >= 0.25 * skin * skin) return false;
        }
        return true;
    }

    template <bool Half, class Atom, class Geometry>
    int prepare(const Atom* host, const Atom* device, int n, const Geometry& geo,
                cudaStream_t stream, CandidateRows& rows) {
        if (n < 128) return 0;
        const double cutoff = std::sqrt(geo.cutoff2);
        const double radius = cutoff + skin;
        Bins bins{};
        for (int k = 0; k < 3; ++k) {
            const double reach = geo.reach[k] * (radius / cutoff);
            // Inside half the perpendicular width, a contacting image must
            // be obtained by rounding all three fractional separations.
            if (!(reach > 0.0 && reach < 0.5)) return 0;
            bins.dims[k] = int(std::fmin(64.0, 1.0 / reach));
        }
        if (!valid(host, n, geo)) {
            size = 0;
            const int nb = bins.dims[0] * bins.dims[1] * bins.dims[2];
            std::unique_ptr<int[]> starts(new (std::nothrow) int[nb + 1]{});
            std::unique_ptr<int[]> order(new (std::nothrow) int[n]);
            reference.reset(new (std::nothrow) Site[n]);
            if (!starts || !order || !reference) return int(cudaErrorMemoryAllocation);
            auto bin_id = [&](int i) {
                const auto& f = host[i].fractional;
                return bins.index(bins.coordinate(f[0], 0), bins.coordinate(f[1], 1), bins.coordinate(f[2], 2));
            };
            for (int i = 0; i < n; ++i) {
                for (int k = 0; k < 3; ++k) {
                    reference[i].position[k] = host[i].position[k];
                    reference[i].fractional[k] = host[i].fractional[k];
                }
                ++starts[bin_id(i)];
            }
            for (int b = 1; b < nb; ++b) starts[b] += starts[b-1];
            starts[nb] = n;
            for (int i = n - 1; i >= 0; --i) order[--starts[bin_id(i)]] = i;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) bins.h[a][b] = h[a][b] = geo.h[a][b];
            bins.radius2 = radius * radius;
            if (int rc = bin_offsets.reserve(nb + 1)) return rc;
            if (int rc = ids.reserve(n)) return rc;
            if (int rc = counts.reserve(n + 1)) return rc;
            if (int rc = offsets.reserve(n + 1)) return rc;
            bins.offsets = bin_offsets.data;
            bins.ids = ids.data;
            std::size_t bytes = 0;
            CUDA_OK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts.data, offsets.data, n + 1, stream));
            if (int rc = scratch.reserve(bytes ? bytes : 1)) return rc;
            int64_t count = 0;
            // Finish transfers before releasing host storage, including on errors.
            StreamGuard guard{stream};
            CUDA_OK(bin_offsets.upload(starts.get(), nb + 1, stream));
            CUDA_OK(ids.upload(order.get(), n, stream));
            CUDA_OK(cudaMemsetAsync(counts.data + n, 0, sizeof(int64_t), stream));
            candidates<Atom, Half, false><<<n, lanes, 0, stream>>>(
                device, bins, counts.data, nullptr, nullptr);
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cub::DeviceScan::ExclusiveSum(scratch.data, bytes, counts.data, offsets.data, n + 1, stream));
            CUDA_OK(cudaMemcpyAsync(&count, offsets.data + n, sizeof(count), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            guard.stream = nullptr;
            if (count < 0 || count > INT_MAX - lanes) return 0;
            if (int rc = neighbors.reserve(count)) return rc;
            candidates<Atom, Half, true><<<n, lanes, 0, stream>>>(
                device, bins, nullptr, offsets.data, neighbors.data);
            CUDA_OK(cudaGetLastError());
            size = n;
            cutoff2 = geo.cutoff2;
        }
        rows = {offsets.data, neighbors.data};
        return 0;
    }
};

}  // namespace verlet
