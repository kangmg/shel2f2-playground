#pragma once

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include "pbc_ewald_radial.cuh"
#include "pbc_ewald_gradient.cuh"
#include "pbc_verlet.cuh"

constexpr int ewald_threads = 64;

__device__ inline uint32_t near_depth(const NearPair* near, int start, int end, uint32_t j) {
    const int limit = end;
    while (start < end) {
        const int mid = start + (end - start) / 2;
        if (near[mid].atom < j) start = mid + 1;
        else end = mid;
    }
    return start < limit && near[start].atom == j ? near[start].depth : 255;
}

__device__ inline void displacement(
    const EwaldAtom& a, const EwaldAtom& b, const EwaldGeometry& geo,
    int nx, int ny, int nz, double (&d)[3]
) {
    for (int k = 0; k < 3; ++k) {
        const double shift = __dadd_rn(__dadd_rn(__dmul_rn(nx, geo.h[0][k]),
            __dmul_rn(ny, geo.h[1][k])), __dmul_rn(nz, geo.h[2][k]));
        d[k] = a.position[k] - (b.position[k] + shift);
    }
}

__device__ inline double distance_squared(const double (&d)[3]) {
    return __dadd_rn(__dadd_rn(__dmul_rn(d[0], d[0]), __dmul_rn(d[1], d[1])),
                     __dmul_rn(d[2], d[2]));
}

__device__ inline void permanent_source(
    EwaldSummary& out, const EwaldAtom& source, const RealPair& p, double direction, double scale
) {
    if (source.has_q) {
        double qd[3];
        ewald_matrix_vec(source.quadrupole, p.d, qd);
        atomicAdd(&out.quad_phi, scale * (p.t5_pol / 3.0) * ewald_dot(p.d, qd));
    }
    if (source.has_mu) {
        const double projection = ewald_dot(source.permanent, p.d);
        if (direction != 0.0) atomicAdd(&out.dipole_phi, direction * p.t3_pol * projection);
        for (int ax = 0; ax < 3; ++ax) {
            atomicAdd(out.dipole_field + ax,
                scale * (p.t5_pol * p.d[ax] * projection - p.t3_pol * source.permanent[ax]));
        }
    }
}

__device__ inline void add_summary(
    EwaldSummary* out, const EwaldAtom& a, const EwaldAtom& b, const RealPair& p, Penetration pen
) {
    auto& left = out[p.i];
    auto& right = out[p.j];
    if (pen.i != 0.0) atomicAdd(&left.core_phi, b.core * pen.i);
    if (pen.j != 0.0) atomicAdd(&right.core_phi, a.core * pen.j);
    if (pen.energy != 0.0) atomicAdd(&left.core_energy, a.core * b.core * pen.energy);
    if (p.self_img) {
        permanent_source(left, a, p, 0.0, 2.0);
        if (a.formal != 0.0) atomicAdd(&left.formal_phi, 2.0 * p.coul * a.formal);
    } else {
        permanent_source(left, b, p, 1.0, 1.0);
        permanent_source(right, a, p, -1.0, 1.0);
        if (b.formal != 0.0) {
            atomicAdd(&left.formal_phi, p.coul * b.formal);
            for (int k = 0; k < 3; ++k) atomicAdd(left.formal_gradient + k, -p.t3_pol * b.formal * p.d[k]);
        }
        if (a.formal != 0.0) {
            atomicAdd(&right.formal_phi, p.coul * a.formal);
            for (int k = 0; k < 3; ++k) atomicAdd(right.formal_gradient + k, p.t3_pol * a.formal * p.d[k]);
        }
    }
}

struct Trial {
    const EwaldAtom* atoms;
    const double* q;
    const Vector* induced;
    const Vector* total;
    double* phi;
    double* out_mu;
    EwaldDerivatives* derivatives;
    EwaldVirial* virial;
};

template <bool Fill, bool Fused>
__device__ void emit_pair(
    int i, int j, const EwaldAtom& a, const EwaldAtom& b, const double (&d)[3], double r2,
    bool excluded, double weight, const EwaldGeometry& geo, RealPair* pairs, int64_t& cursor,
    EwaldSummary* summaries, int* invalid, Trial trial, EwaldVirial& local
) {
    if (r2 == 0.0) {
        if (!Fill || Fused) atomicExch(invalid, 1);
        return;
    }
    if constexpr (Fill) {
        RealPair p{};
        p.i = i;
        p.j = j;
        p.self_img = i == j;
        for (int k = 0; k < 3; ++k) p.d[k] = d[k];
        const auto penetration = radial_pair(p, r2, a, b, geo, excluded, weight);
        add_summary(summaries, a, b, p, penetration);
        if constexpr (Fused) {
            add_pair_field(p, trial.q, &trial.induced[0][0], true, trial.phi, trial.out_mu);
            pair_derivatives(p, trial.atoms, trial.q, trial.induced, trial.total, true, trial.derivatives, local);
        } else {
            pairs[cursor] = p;
        }
    }
    if constexpr (!Fused) ++cursor;
}

template <bool Fill, bool Fused = false>
__global__ void prepare_pairs(
    const EwaldAtom* atoms, EwaldGeometry geo, int n, const int* near_offsets,
    const NearPair* near, int64_t* row_counts, int64_t* thread_counts, const int64_t* row_starts,
    RealPair* pairs, EwaldSummary* summaries, int* invalid, CandidateRows candidates, Trial trial = {}
) {
    using Scan = cub::BlockScan<int64_t, ewald_threads>;
    using Reduce = cub::BlockReduce<int64_t, ewald_threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ typename Reduce::TempStorage reduce;
    const int i = blockIdx.x, lane = threadIdx.x;
    const int slot = i * ewald_threads + lane;
    int64_t cursor = 0;
    EwaldVirial local{};
    if constexpr (Fill && !Fused) {
        Scan(scan).ExclusiveSum(thread_counts[slot], cursor);
        cursor += row_starts[i];
    }
    const auto& a = atoms[i];
    const bool listed = candidates.offsets != nullptr;
    const int begin = listed ? int(candidates.offsets[i]) : i;
    const int end = listed ? int(candidates.offsets[i + 1]) : n;
    for (int slot = begin + lane; slot < end; slot += ewald_threads) {
        const int j = listed ? candidates.neighbors[slot] : slot;
        const auto& b = atoms[j];
        int lo[3], hi[3];
        for (int k = 0; k < 3; ++k) {
            const double delta = a.fractional[k] - b.fractional[k];
            if (listed) lo[k] = hi[k] = __double2int_rn(delta);
            else {
                lo[k] = __double2int_ru(delta - geo.reach[k]);
                hi[k] = __double2int_rd(delta + geo.reach[k]);
            }
        }
        const bool self = i == j;
        const bool same_fragment = !self && a.fragment == b.fragment;
        const uint32_t depth = same_fragment && geo.v3 ? near_depth(near, near_offsets[i], near_offsets[i + 1], j) : 255;
        const bool bond_exclusion = same_fragment && (!geo.v3 || depth <= 3);
        const double bond_weight = geo.v3 && depth == 3 ? geo.pen14 : 0.0;
        int shift[3] = {};
        if (same_fragment) {
            for (int k = 0; k < 3; ++k) shift[k] = b.shift[k] - a.shift[k];
        }
        for (int x = lo[0]; x <= hi[0]; ++x)
        for (int y = lo[1]; y <= hi[1]; ++y)
        for (int z = lo[2]; z <= hi[2]; ++z) {
            if (self && !(x > 0 || (x == 0 && (y > 0 || (y == 0 && z > 0))))) continue;
            double d[3];
            displacement(a, b, geo, x, y, z, d);
            const double r2 = distance_squared(d);
            if (r2 >= geo.cutoff2) continue;
            const bool excluded = bond_exclusion && x == shift[0] && y == shift[1] && z == shift[2];
            emit_pair<Fill, Fused>(i, j, a, b, d, r2, excluded, excluded ? bond_weight : 1.0,
                            geo, pairs, cursor, summaries, invalid, trial, local);
        }
        // Outside the real cutoff, exclusions still subtract the smooth reciprocal part.
        if (!listed && bond_exclusion && geo.polarize) {
            double d[3];
            displacement(a, b, geo, shift[0], shift[1], shift[2], d);
            const double r2 = distance_squared(d);
            if (r2 >= geo.cutoff2)
                emit_pair<Fill, Fused>(i, j, a, b, d, r2, true, 0.0, geo, pairs, cursor, summaries, invalid, trial, local);
        }
    }
    // Long intramolecular exclusions need the smooth subtraction even
    // if their pair never entered the geometric Verlet list.
    if (listed && geo.polarize) {
        for (int k = near_offsets[i] + lane; k < near_offsets[i + 1]; k += ewald_threads) {
            const auto edge = near[k];
            if (edge.atom <= i || edge.atom >= n || edge.depth > 3) continue;
            const auto& b = atoms[edge.atom];
            if (a.fragment != b.fragment) continue;
            double d[3];
            displacement(a, b, geo, b.shift[0] - a.shift[0], b.shift[1] - a.shift[1],
                         b.shift[2] - a.shift[2], d);
            const double r2 = distance_squared(d);
            if (r2 >= geo.cutoff2)
                emit_pair<Fill, Fused>(i, edge.atom, a, b, d, r2, true, 0.0, geo, pairs, cursor, summaries, invalid, trial, local);
        }
    }
    if constexpr (Fused) reduce_virial<ewald_threads>(local, trial.virial);
    if constexpr (!Fill) {
        thread_counts[slot] = cursor;
        const int64_t row_count = Reduce(reduce).Sum(cursor);
        if (lane == 0) row_counts[i] = row_count;
    }
}
