#pragma once
#include "water_forces.cuh"

namespace water_md {

// Reuse the pair row sizes as temporary slots until the final rebuild.
__global__ void count_bins(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!d.scratch->rebuild || i >= c.n) return;
    const auto& g = d.grid;
    const auto& a = d.atoms[i];
    const int id = g.index(g.coordinate(a, 0), g.coordinate(a, 1), g.coordinate(a, 2));
    d.outer[i] = id;
    d.degree[i] = atomicAdd(g.counts + id, 1);
}

__global__ void bin_atoms(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (d.scratch->rebuild && i < c.n) d.grid.ids[d.grid.starts[d.outer[i]] + d.degree[i]] = i;
}

// Only rebuild after an atom moves half the skin. The decision, spatial
// bins, sparse contact topology and reference positions stay on the GPU.
template <bool Binned> __global__ void neighbors(Data d, Config c) {
    if (!d.scratch->rebuild) return;
    const int i = blockIdx.x;
    __shared__ int np, nc, inner, outer;
    if (!threadIdx.x) {
        np = inner = outer = 0;
        nc = 0;
    }
    __syncthreads();
    const double cutoff = fmax(c.rc, c.rd) + buffer_skin, ct = c.r_off + buffer_skin;
    const double polar = c.rc + buffer_skin;
    const bool split = d.packed != nullptr;
    const auto& grid = d.grid;
    const int hx = Binned && grid.dims[0] > 1 ? 2 : 0;
    const int hy = Binned && grid.dims[1] > 1 ? 2 : 0;
    const int hz = Binned && grid.dims[2] > 1 ? 2 : 0;
    for (int dx = -hx; dx <= hx; ++dx)
        for (int dy = -hy; dy <= hy; ++dy)
            for (int dz = -hz; dz <= hz; ++dz) {
                int begin = 0, end = c.n;
                if constexpr (Binned) {
                    const auto& a = d.atoms[i];
                    int id = grid.index(grid.shifted(grid.coordinate(a, 0), dx, 0),
                                        grid.shifted(grid.coordinate(a, 1), dy, 1),
                                        grid.shifted(grid.coordinate(a, 2), dz, 2));
                    begin = grid.starts[id];
                    end = grid.starts[id + 1];
                }
                for (int entry = begin + threadIdx.x; entry < end; entry += blockDim.x) {
                    const int j = Binned ? grid.ids[entry] : entry;
                    // The mixed single-image path handles covalent pairs in
                    // home_pairs, even for strongly stretched water molecules.
                    if (split && d.positions[i].fragment == d.positions[j].fragment) continue;
                    if (!c.mixed && j < i && d.sites[i].kind != 1) continue;
                    const V delta = between(d, c, i, j);
                    const double r2 = dot(delta, delta);
                    if ((c.mixed ? i != j : j >= i) && r2 < cutoff * cutoff) {
                        const int k = atomicAdd(&np, 1);
                        // Grow disjoint inner and outer segments from opposite ends.
                        // Reserve capacity before either write, including on overflow.
                        if (k < c.capacity) {
                            int slot = k;
                            if (split)
                                slot = r2 < polar * polar ? atomicAdd(&inner, 1)
                                                          : c.capacity - 1 - atomicAdd(&outer, 1);
                            d.neighbors[i * c.capacity + slot] = j;
                        }
                    }
                    if (r2 < ct * ct && d.sites[i].kind == 1 && d.sites[j].kind == -1 &&
                        d.sites[i].fragment != d.sites[j].fragment) {
                        const int k = atomicAdd(&nc, 1);
                        if (k < ct_capacity) {
                            d.contacts[i * ct_capacity + k] = j;
                            atomicAdd(d.ct_count + j, 1);
                        }
                    }
                }
            }
    __syncthreads();
    if (!threadIdx.x) {
        if (np > c.capacity || nc > ct_capacity) atomicExch(&d.scratch->invalid, 2);
        d.reference[i] = load(d.atoms[i].position);
        d.degree[i] = min(np, c.capacity) - outer;
        d.outer[i] = outer;
        if (d.sites[i].kind == 1) {
            const int oxygen = c.mol_active ? -1 : d.sites[i].oxygen;
            d.ct_count[i] = min(nc, ct_capacity) + (oxygen >= 0);
            if (oxygen >= 0) atomicAdd(d.ct_count + oxygen, 1);
        }
    }
}

// The same scan builds cell offsets and charge-transfer offsets.
// Donors and acceptors are disjoint, so in the latter case each row
// contributes to only one of the two 32-bit counts.
// Each total is bounded by n * (ct_capacity + 1), well below 2^32.
constexpr int scan_threads = 256;
template <bool Bins> __global__ void row_offsets(Data d, Config c) {
    const int n = Bins ? d.grid.size : c.n;
    if (!d.scratch->rebuild) return;
    using Count = unsigned long long;
    using Scan = cub::BlockScan<Count, scan_threads>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ Count carry;
    if (!threadIdx.x) carry = 0;
    __syncthreads();
    for (int base = 0; base <= n; base += scan_threads) {
        const int i = base + threadIdx.x;
        Count count = 0;
        if (i < n) {
            if constexpr (Bins)
                count = d.grid.counts[i];
            else
                count = Count(d.ct_count[i]) << (d.sites[i].kind == 1 ? 0 : 32);
        }
        const Count start = carry;
        __syncthreads();
        Count prefix;
        Scan(temp).ExclusiveSum(count, prefix);
        prefix += start;
        if constexpr (Bins) {
            if (i <= n) d.grid.starts[i] = int(prefix);
        } else {
            if (i <= n) d.rows[i] = {int(prefix & 0xffffffffULL), int(prefix >> 32)};
            if (i < n) d.ct_count[i] = 0;
        }
        if (threadIdx.x == scan_threads - 1) carry = prefix + count;
        __syncthreads();
    }
}

__global__ void index_contacts(Data d, Config c) {
    if (!d.scratch->rebuild) return;
    const int i = blockIdx.x;
    const int begin = d.rows[i].send, end = d.rows[i + 1].send;
    const int oxygen = c.mol_active ? -1 : d.sites[i].oxygen;
    for (int k = threadIdx.x; k < end - begin; k += blockDim.x) {
        // Keep the covalent edge first so the water chain rule can find it.
        const int j = oxygen >= 0 && k == 0 ? oxygen : d.contacts[i * ct_capacity + k - (oxygen >= 0)];
        const int edge = begin + k;
        d.edges[edge].j = j;
        d.reverse[d.rows[j].receive + atomicAdd(d.ct_count + j, 1)] = edge;
    }
}

} // namespace water_md
