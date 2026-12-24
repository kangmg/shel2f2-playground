#pragma once

#include "pbc_ewald_types.cuh"
#include "pbc_spme_kernels.cuh"

struct SplitEdge {
    int i, j;
    double root;
};

struct Dots {
    double rr, rz;
    __host__ __device__ Dots operator+(const Dots& b) const { return {rr + b.rr, rz + b.rz}; }
};

enum PcgStatus { running, converged, step_limit, indefinite };

struct PcgState {
    double rz, previous_rz, beta, step;
    int iterations;
    PcgStatus status;
};

__global__ void count_rows(const RealPair* pairs, int count, int* degree) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
        atomicAdd(degree + pairs[k].i, 1);
        if (pairs[k].i != pairs[k].j) atomicAdd(degree + pairs[k].j, 1);
    }
}

// Pack only the coefficients needed by PCG, in directed CSR order. Each
// iteration streams contiguous rows without chasing indices into RealPair.
struct alignas(16) Radial {
    double x, y, z, coul;
};

struct alignas(16) Polar {
    double mm3, mm5, pol3;
    int neighbor;
};

__global__ void pack_rows(
    const RealPair* pairs, int count, int* next, Radial* radial, Polar* polar
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const auto& p = pairs[k];
    const bool self = p.i == p.j;
    const double weight = self ? 2.0 : 1.0;
    const int left = atomicAdd(next + p.i, 1);
    const Radial entry{p.d[0], p.d[1], p.d[2], weight * p.coul};
    radial[left] = entry;
    polar[left] = {weight * p.t3_mm, weight * p.t5_mm, self ? 0.0 : p.t3_pol, int(p.j)};
    if (!self) {
        const int right = atomicAdd(next + p.j, 1);
        radial[right] = entry;
        polar[right] = {p.t3_mm, p.t5_mm, -p.t3_pol, int(p.i)};
    }
}

__global__ void spread_split(const SplitEdge* edges, const double* z, int count, double* q) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
        const auto& edge = edges[k];
        const double value = edge.root * z[k];
        atomicAdd(q + edge.i, value);
        atomicAdd(q + edge.j, -value);
    }
}

__global__ void gather_split(
    const SplitEdge* edges, const double* z, const double* potential, int count, double* out
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
        const auto& edge = edges[k];
        out[k] = z[k] + edge.root * (potential[edge.i] - potential[edge.j]);
    }
}

// A propagated state needs just one real-space pass. Start with the
// diagonal and use the Ewald pair table directly, without building CSR.
__global__ void field_diagonal(
    const double* diag_q, const double* diag_mu, const double* q, const double* mu,
    int atoms, bool dipoles, double* phi, double* out_mu
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= atoms) return;
    phi[i] = diag_q[i] * q[i];
    if (dipoles) {
        for (int k = 0; k < 3; ++k) out_mu[3*i+k] = diag_mu[i] * mu[3*i+k];
    }
}

__global__ void field_pairs(
    const RealPair* pairs, int count, const double* q, const double* mu,
    bool dipoles, double* phi, double* out_mu
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const auto& pair = pairs[k];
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

__global__ void real_matvec(
    const Radial* radial, const Polar* polar, const int* offsets,
    const double* diag_q, const double* diag_mu, const double* q, const double* mu,
    int atoms, bool dipoles, double* potential, double* out_mu
) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= atoms) return;
    const int lane = threadIdx.x % 32;
    double val = 0, m[3] = {};
    for (int row = offsets[i] + lane; row < offsets[i + 1]; row += 32) {
        const auto d = radial[row];
        const auto t = polar[row];
        const double qj = q[t.neighbor];
        val += d.coul * qj;
        if (dipoles) {
            const double* mj = mu + 3 * t.neighbor;
            const double dot = d.x * mj[0] + d.y * mj[1] + d.z * mj[2];
            val += t.pol3 * dot;
            const double a = t.mm5 * dot + t.pol3 * qj;
            m[0] += t.mm3 * mj[0] - a * d.x;
            m[1] += t.mm3 * mj[1] - a * d.y;
            m[2] += t.mm3 * mj[2] - a * d.z;
        }
    }
    val = warp_sum(val);
    if (dipoles)
        for (double& x : m) x = warp_sum(x);
    if (lane == 0) {
        potential[i] = val + diag_q[i] * q[i];
        if (dipoles) {
            for (int k = 0; k < 3; ++k)
                out_mu[3 * i + k] = m[k] + diag_mu[i] * mu[3 * i + k];
        }
    }
}

__global__ void start_pcg(
    const double* b, const double* ax, const double* inv_diag, int n,
    double* r, double* z, double* p
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        r[i] = b[i] - ax[i];
        p[i] = z[i] = inv_diag[i] * r[i];
    }
}

__global__ void assess_residual(PcgState* state, const Dots* norm, double target, int max_steps) {
    if (state->status != running) return;
    if (sqrt(norm->rr) <= target) state->status = converged;
    else if (state->iterations == max_steps) state->status = step_limit;
    else {
        state->rz = norm->rz;
        state->beta = state->iterations == 0 ? 0.0 : norm->rz / state->previous_rz;
    }
}

__global__ void choose_step(PcgState* state, const Dots* curv) {
    if (state->status != running) return;
    if (curv->rr <= 0.0 || isnan(curv->rr)) {
        state->status = indefinite;
        return;
    }
    state->step = state->rz / curv->rr;
    state->previous_rz = state->rz;
    ++state->iterations;
}

// The electrostatic operator is linear at fixed geometry. Carry its atomic
// outputs along with x += step * p to save the final real-space and FFT pass.
__global__ void accumulate_fields(
    const double* phi, const double* mu, const PcgState* state, int atoms, bool dipoles,
    double* saved_phi, double* saved_mu
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= atoms || state->status != running) return;
    saved_phi[i] += state->step * phi[i];
    if (dipoles) {
        for (int k = 3 * i; k < 3 * i + 3; ++k) saved_mu[k] += state->step * mu[k];
    }
}

__global__ void update_pcg(
    const double* p, const double* ap, const double* inv_diag, const PcgState* state, int n,
    double* x, double* r, double* z
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && state->status == running) {
        x[i] += state->step * p[i];
        r[i] -= state->step * ap[i];
        z[i] = inv_diag[i] * r[i];
    }
}

__global__ void search_direction(const double* z, const PcgState* state, int n, double* p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && state->status == running) p[i] = z[i] + state->beta * p[i];
}
