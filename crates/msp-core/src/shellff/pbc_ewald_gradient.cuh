#pragma once

#include <cub/block/block_reduce.cuh>
#include "pbc_mesh.cuh"

constexpr int gradient_threads = 128;
__device__ inline void quadrupole_force(
    const EwaldAtom& source, const RealPair& p, double q, double* g, EwaldDerivatives& deriv
) {
    if (!source.has_q) return;
    double qd[3];
    ewald_matrix_vec(source.quadrupole, p.d, qd);
    const double t5 = q * (p.t5_pol / 3.0), t7 = q * (p.t7_pol / 3.0);
    const double dqd = ewald_dot(p.d, qd);
    for (int a = 0; a < 3; ++a) {
        g[a] += 2.0 * t5 * qd[a] - t7 * dqd * p.d[a];
        for (int b = 0; b < 3; ++b) atomicAdd(&deriv.quadrupole[a][b], t5 * p.d[a] * p.d[b]);
    }
}

__device__ inline void pair_derivatives(
    const RealPair& p, const EwaldAtom* atoms, const double* charge,
    const Vector* induced, const Vector* total, bool polarize,
    EwaldDerivatives* derivatives, EwaldVirial& local
) {
    const auto i = p.i, j = p.j;
    const double qi = charge[i], qj = charge[j], zi = atoms[i].core, zj = atoms[j].core;
    const double radial = (qi*qj*p.dcoul + qi*zj*p.dpen_i + qj*zi*p.dpen_j + zi*zj*p.dcore) / p.r;
    double g[3] = {radial * p.d[0], radial * p.d[1], radial * p.d[2]};
    if (polarize) {
        const auto& mi = induced[i];
        const auto& mj = induced[j];
        const auto& ti = total[i];
        const auto& tj = total[j];
        const double di = ewald_dot(mi, p.d), dj = ewald_dot(mj, p.d);
        const double dti = ewald_dot(ti, p.d), dtj = ewald_dot(tj, p.d);
        const double mij = ewald_dot(mi, mj);
        const double mm = p.t7_mm * di * dj - p.t5_mm * mij;
        for (int a = 0; a < 3; ++a) {
            if (!p.self_img) g[a] += (qi * tj[a] - qj * ti[a]) * p.t3_pol
                + (qj * dti - qi * dtj) * p.t5_pol * p.d[a];
            g[a] += mm * p.d[a] - p.t5_mm * (di * mj[a] + dj * mi[a]);
        }
        if (atoms[i].has_mu || atoms[j].has_mu) {
            const double mp = p.t7_pol * (dti * dtj - di * dj) - p.t5_pol * (ewald_dot(ti, tj) - mij);
            for (int a = 0; a < 3; ++a) {
                const double cross = (dti * tj[a] + dtj * ti[a]) - (di * mj[a] + dj * mi[a]);
                g[a] += mp * p.d[a] - p.t5_pol * cross;
                const double field_i = p.t5_pol * p.d[a] * dtj - p.t3_pol * tj[a];
                if (p.self_img) {
                    atomicAdd(derivatives[i].dipole + a, -2.0 * field_i);
                } else {
                    if (atoms[i].has_mu)
                        atomicAdd(derivatives[i].dipole + a, -p.t3_pol * p.d[a] * qj - field_i);
                    if (atoms[j].has_mu)
                        atomicAdd(derivatives[j].dipole + a, p.t3_pol * p.d[a] * qi
                            - (p.t5_pol * p.d[a] * dti - p.t3_pol * ti[a]));
                }
            }
        }
        if (p.self_img) {
            quadrupole_force(atoms[i], p, 2.0 * qi, g, derivatives[i]);
        } else {
            quadrupole_force(atoms[j], p, qi, g, derivatives[j]);
            quadrupole_force(atoms[i], p, qj, g, derivatives[i]);
        }
    }
    for (int a = 0; a < 3; ++a) {
        if (!p.self_img) {
            atomicAdd(derivatives[i].gradient + a, g[a]);
            atomicAdd(derivatives[j].gradient + a, -g[a]);
        }
        for (int b = 0; b < 3; ++b) local.value[a][b] += g[a] * p.d[b];
    }
}

template <int Threads>
__device__ inline void reduce_virial(EwaldVirial local, EwaldVirial* virial) {
    using Reduce = cub::BlockReduce<EwaldVirial, Threads>;
    __shared__ typename Reduce::TempStorage storage;
    const auto block = Reduce(storage).Sum(local);
    if (threadIdx.x == 0) {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) atomicAdd(&virial->value[a][b], block.value[a][b]);
    }
}

__global__ void real_derivatives(
    const RealPair* pairs, int count, const EwaldAtom* atoms, const double* charge,
    const double (*induced)[3], const double (*total)[3], bool polarize,
    EwaldDerivatives* derivatives, EwaldVirial* virial
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    EwaldVirial local{};
    if (k < count)
        pair_derivatives(pairs[k], atoms, charge, induced, total, polarize, derivatives, local);
    reduce_virial<gradient_threads>(local, virial);
}
