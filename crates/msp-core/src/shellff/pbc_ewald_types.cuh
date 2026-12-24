#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// Mirrors the CPU reference pair type in pbc.rs.
struct RealPair {
    uint32_t i, j;
    uint8_t self_img;
    double d[3], r, coul, dcoul, dpen_i, dpen_j, dcore;
    double t3_mm, t5_mm, t7_mm, t3_pol, t5_pol, t7_pol;
};

struct EwaldAtom {
    double position[3], fractional[3], slater, inv_sqrt_alpha, core, formal;
    double permanent[3], quadrupole[3][3];
    int32_t shift[3];
    uint32_t fragment;
    int32_t has_mu, has_q;
};

struct NearPair {
    uint32_t atom, depth;
};

struct EwaldGeometry {
    double h[3][3], reach[3], cutoff2, kappa, thole, pen14;
    int32_t slater, penetrate, polarize, v3;
};

struct EwaldSummary {
    double core_phi, core_energy, quad_phi, dipole_phi, dipole_field[3];
    double formal_phi, formal_gradient[3];
};

struct EwaldDerivatives {
    double gradient[3], dipole[3], quadrupole[3][3];
};

__device__ inline double ewald_dot(const double* a, const double* b) {
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}

__device__ inline void ewald_matrix_vec(const double (&m)[3][3], const double* d, double* out) {
    for (int k = 0; k < 3; ++k) out[k] = ewald_dot(m[k], d);
}

static_assert(sizeof(RealPair) == 136 && offsetof(RealPair, d) == 16 && offsetof(RealPair, t3_pol) == 112);
static_assert(sizeof(EwaldAtom) == 200 && sizeof(NearPair) == 8 && sizeof(EwaldGeometry) == 144);
static_assert(sizeof(EwaldSummary) == 88 && sizeof(EwaldDerivatives) == 120);

// The XL evaluator consumes a pair while its radial coefficients are still
// in registers. The PCG path applies the same operator to stored pairs.
__device__ inline void add_pair_field(
    const RealPair& pair, const double* q, const double* mu, bool dipoles,
    double* phi, double* out_mu
) {
    const int i = pair.i, j = pair.j;
    const double qi = q[i], qj = q[j];
    double left = pair.coul * qj, right = pair.coul * qi;
    if (dipoles) {
        const double* mi = mu + 3*i;
        const double* mj = mu + 3*j;
        const double di = ewald_dot(mi, pair.d), dj = ewald_dot(mj, pair.d);
        // For a self image, the two even terms add and the odd terms cancel.
        const double t = i == j ? 0.0 : pair.t3_pol;
        left += t * dj;
        right -= t * di;
        for (int a = 0; a < 3; ++a) {
            atomicAdd(out_mu + 3*i+a, pair.t3_mm * mj[a] - (pair.t5_mm * dj + t * qj) * pair.d[a]);
            atomicAdd(out_mu + 3*j+a, pair.t3_mm * mi[a] - (pair.t5_mm * di - t * qi) * pair.d[a]);
        }
    }
    atomicAdd(phi + i, left);
    atomicAdd(phi + j, right);
}
