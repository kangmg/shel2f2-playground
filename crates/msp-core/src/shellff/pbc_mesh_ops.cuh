#pragma once

#include "pbc_spme_kernels.cuh"

// The same splines and influence function serve the permanent fields, PCG,
// stationary forces, multipole torques and all terms of the triclinic virial.
namespace {

__global__ void make_influence(MeshInput mesh, const double* moduli, int nf, double* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nf) return;
    const int* d = mesh.shape.dims;
    const int half = d[2] / 2 + 1;
    const int x = idx / half / d[1], y = (idx / half) % d[1], z = idx % half;
    if (idx == 0 || x == d[0] / 2 || y == d[1] / 2 || z == d[2] / 2) {
        out[idx] = 0.0;
        return;
    }
    const int mx = x > d[0] / 2 ? x - d[0] : x;
    const int my = y > d[1] / 2 ? y - d[1] : y;
    double k[3];
    for (int j = 0; j < 3; ++j)
        k[j] = mx * mesh.recip[0][j] + my * mesh.recip[1][j] + z * mesh.recip[2][j];
    const double kk = ewald_dot(k, k);
    out[idx] = mesh.prefactor / kk * exp(-kk * mesh.inv_4k2) *
        moduli[x] * moduli[d[0] + y] * moduli[d[0] + d[1] + z];
}

template <int P>
__device__ __forceinline__ void spline_derivatives(double w, double (&m)[4][P]) {
    double weights[P] = {1.0};
    // Each lower order supplies the finite differences for one derivative.
    #pragma unroll
    for (int order = 1; order <= P; ++order) {
        if (order > 1) {
            const double inv = 1.0 / (order - 1);
            #pragma unroll
            for (int j = P - 1; j > 0; --j) {
                if (j < order)
                    weights[j] = ((w + j) * weights[j] + (order - j - w) * weights[j - 1]) * inv;
            }
            weights[0] *= w * inv;
        }
        #pragma unroll
        for (int j = 0; j < P; ++j) {
            const double prev = j ? weights[j - 1] : 0.0;
            const double prev2 = j >= 2 ? weights[j - 2] : 0.0;
            const double prev3 = j >= 3 ? weights[j - 3] : 0.0;
            if (order == P - 3) m[3][j] = weights[j] - 3 * prev + 3 * prev2 - prev3;
            if (order == P - 2) m[2][j] = weights[j] - 2 * prev + prev2;
            if (order == P - 1) m[1][j] = weights[j] - prev;
            if (order == P) m[0][j] = weights[j];
        }
    }
}

template <int P>
__global__ void make_splines(
    const EwaldAtom* atoms, int n, MeshShape mesh, Spline* splines, HigherSpline* high
) {
    const int axis = blockIdx.x * blockDim.x + threadIdx.x;
    if (axis >= 3 * n) return;
    const int i = axis / 3, a = axis % 3, dim = mesh.dims[a];
    const double s = atoms[i].fractional[a];
    const double u = (s - floor(s)) * dim;
    const int base = int(floor(u));
    const double w = u - base;
    double m[4][P];
    spline_derivatives<P>(w, m);
    #pragma unroll
    for (int j = 0; j < P; ++j) {
        const int k = base - j;
        splines[i].idx[a][j] = k < 0 ? k + dim : (k == dim ? 0 : k);
        splines[i].m0[a][j] = m[0][j];
        splines[i].m1[a][j] = m[1][j];
        high[i].m2[a][j] = m[2][j];
        high[i].m3[a][j] = m[3][j];
    }
}

__device__ inline void to_mesh(const MeshShape& mesh, const double* cart, double* grid) {
    for (int a = 0; a < 3; ++a)
        grid[a] = mesh.k_hinv[0][a] * cart[0] + mesh.k_hinv[1][a] * cart[1] + mesh.k_hinv[2][a] * cart[2];
}

__device__ inline void tensor_to_mesh(
    const MeshShape& mesh, const EwaldAtom& atom, double (&q)[3][3]
) {
    double tmp[3][3];
    for (int a = 0; a < 3; ++a) to_mesh(mesh, atom.quadrupole[a], tmp[a]);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            q[a][b] = (mesh.k_hinv[0][a] * tmp[0][b] + mesh.k_hinv[1][a] * tmp[1][b]
                + mesh.k_hinv[2][a] * tmp[2][b]) / 3.0;
}

struct Stencil {
    int index;
    double m[3], d[3], h[3], t[3];

    template <int P, int Derivative>
    __device__ void load(const Spline& s, const HigherSpline& high, const MeshShape& mesh, int point) {
        const int j[3] = {point / (P * P), (point / P) % P, point % P};
        index = (s.idx[0][j[0]] * mesh.dims[1] + s.idx[1][j[1]]) * mesh.dims[2] + s.idx[2][j[2]];
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            m[a] = s.m0[a][j[a]];
            if constexpr (Derivative >= 1) d[a] = s.m1[a][j[a]];
            if constexpr (Derivative >= 2) h[a] = high.m2[a][j[a]];
            if constexpr (Derivative >= 3) t[a] = high.m3[a][j[a]];
        }
    }

    __device__ double quad(const double (&q)[3][3]) const {
        return q[0][0] * h[0] * m[1] * m[2] + q[1][1] * m[0] * h[1] * m[2]
             + q[2][2] * m[0] * m[1] * h[2] + 2.0 * (q[0][1] * d[0] * d[1] * m[2]
             + q[0][2] * d[0] * m[1] * d[2] + q[1][2] * m[0] * d[1] * d[2]);
    }
};

enum class Source { permanent, quadrupole, formal, reference };

template <int P, Source Kind>
__global__ void spread_source(
    const EwaldAtom* atoms, int n, const Spline* splines, const HigherSpline* high,
    MeshShape mesh, double* grid
) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    const auto& atom = atoms[i];
    double mu[3], q[3][3];
    if constexpr (Kind == Source::permanent || Kind == Source::reference) {
        if (!atom.has_mu && (Kind != Source::reference || atom.formal == 0.0)) return;
        to_mesh(mesh, atom.permanent, mu);
    } else if constexpr (Kind == Source::quadrupole) {
        if (!atom.has_q) return;
        tensor_to_mesh(mesh, atom, q);
    } else if (atom.formal == 0.0) return;

    for (int point = threadIdx.x % 32; point < P * P * P; point += 32) {
        Stencil s;
        s.load<P, Kind == Source::quadrupole ? 2 : 1>(splines[i], high[i], mesh, point);
        double value;
        if constexpr (Kind == Source::quadrupole) value = s.quad(q);
        else if constexpr (Kind == Source::formal) value = atom.formal * s.m[0] * s.m[1] * s.m[2];
        else value = mu[0] * s.d[0] * s.m[1] * s.m[2] + mu[1] * s.m[0] * s.d[1] * s.m[2]
                   + mu[2] * s.m[0] * s.m[1] * s.d[2];
        if constexpr (Kind == Source::reference)
            value += atom.formal * s.m[0] * s.m[1] * s.m[2];
        atomicAdd(grid + s.index, value);
    }
}

template <int P, Source Kind>
__global__ void gather_source(
    int n, const Spline* splines, const HigherSpline* high, MeshShape mesh,
    const double* grid, EwaldSummary* out, double* trial_fields
) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    double value = 0.0, gu[3] = {};
    for (int point = threadIdx.x % 32; point < P * P * P; point += 32) {
        Stencil s;
        s.load<P, 1>(splines[i], high[i], mesh, point);
        const double phi = grid[s.index];
        value += phi * s.m[0] * s.m[1] * s.m[2];
        if constexpr (Kind != Source::quadrupole)
            for (int a = 0; a < 3; ++a) gu[a] += phi * s.d[a] * s.m[(a+1)%3] * s.m[(a+2)%3];
    }
    value = warp_sum(value);
    if constexpr (Kind != Source::quadrupole)
        for (double& v : gu) v = warp_sum(v);
    if (threadIdx.x % 32) return;
    if constexpr (Kind == Source::permanent || Kind == Source::reference) {
        out[i].dipole_phi += value;
        // Subtract the same source from the trial field. Adding the
        // reference back in response() leaves the total force grid and
        // separately gives the formal-state residual normalization.
        if (trial_fields) trial_fields[i] -= value;
        for (int a = 0; a < 3; ++a) {
            const double grad = ewald_dot(mesh.k_hinv[a], gu);
            out[i].dipole_field[a] -= grad;
            if (trial_fields) trial_fields[n + 3*i + a] -= grad;
        }
    } else if constexpr (Kind == Source::formal) {
        out[i].formal_phi += value;
        for (int a = 0; a < 3; ++a) out[i].formal_gradient[a] += ewald_dot(mesh.k_hinv[a], gu);
    } else out[i].quad_phi += value;
}

template <int P, Source Kind>
int add_source(DeviceMesh& w, const EwaldAtom* atoms, int n, EwaldSummary* output) {
    const auto stream = w.stream;
    double* grid = Kind == Source::quadrupole ? w.quad_grid.data : w.grid.data;
    CUDA_OK(cudaMemsetAsync(grid, 0, w.nr * sizeof(double), stream));
    spread_source<P, Kind><<<warp_blocks(n), threads, 0, stream>>>(
        atoms, n, w.splines.data, w.higher.data, w.input.shape, grid);
    CUDA_OK(cudaGetLastError());
    FFT_OK(cufftExecD2Z(w.forward, grid, w.frequency.data));
    // Retain both the raw spectrum and the potential for the q-Q cross derivatives.
    if constexpr (Kind == Source::quadrupole) {
        if (!w.merge_reference) CUDA_OK(cudaMemcpyAsync(w.quad_frequency.data, w.frequency.data,
            w.nf * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice, stream));
    }
    apply_influence<<<blocks(w.nf), threads, 0, stream>>>(w.frequency.data, w.influence.data, w.nf);
    FFT_OK(cufftExecZ2D(w.inverse, w.frequency.data, grid));
    gather_source<P, Kind><<<warp_blocks(n), threads, 0, stream>>>(
        n, w.splines.data, w.higher.data, w.input.shape, grid, output, w.trial_fields);
    return cudaGetLastError();
}

template <int P>
int prepare_sources(DeviceMesh& w, const EwaldAtom* atoms, int n, EwaldSummary* output) {
    make_splines<P><<<blocks(3*n), threads, 0, w.stream>>>(
        atoms, n, w.input.shape, w.splines.data, w.higher.data);
    CUDA_OK(cudaGetLastError());
    if (w.merge_reference) {
        if (int rc = add_source<P, Source::reference>(w, atoms, n, output)) return rc;
    } else if (w.input.has_mu) {
        if (int rc = add_source<P, Source::permanent>(w, atoms, n, output)) return rc;
    }
    if (w.input.has_quad) {
        if (int rc = add_source<P, Source::quadrupole>(w, atoms, n, output)) return rc;
    }
    if (!w.merge_reference && w.input.has_formal) return add_source<P, Source::formal>(w, atoms, n, output);
    return 0;
}

}  // namespace

int DeviceMesh::prepare(
    const MeshInput& mesh, const EwaldAtom* atoms,
    int n, EwaldSummary* output
) {
    const bool reuse = same_influence(mesh);
    input = mesh;
    const auto* d = input.shape.dims;
    nr = d[0] * d[1] * d[2];
    nf = d[0] * d[1] * (d[2] / 2 + 1);
    if (int rc = prepare_fft(*this, d)) return rc;
    if (int rc = splines.reserve(n)) return rc;
    if (int rc = higher.reserve(n)) return rc;
    if (int rc = influence.reserve(nf)) return rc;
    if (int rc = grid.reserve(nr)) return rc;
    if (int rc = frequency.reserve(nf)) return rc;
    if (input.has_quad) {
        if (int rc = quad_grid.reserve(nr)) return rc;
        if (!merge_reference) {
            if (int rc = quad_frequency.reserve(nf)) return rc;
        }
    }
    if (!reuse) {
        make_influence<<<blocks(nf), threads, 0, stream>>>(input, moduli.data, nf, influence.data);
        CUDA_OK(cudaGetLastError());
        influence_ready = true;
    }
    return mesh.shape.order == 4 ? prepare_sources<4>(*this, atoms, n, output)
                                 : prepare_sources<6>(*this, atoms, n, output);
}

namespace {

// Total field gives q grad(phi) + H(phi) mu. The cross pass uses the stored
// quadrupole potential at charges and third derivatives of the charge potential.
template <int P, bool Cross>
__global__ void gather_force(
    const EwaldAtom* atoms, int n, const double* charge, const Vector* total, bool polarize,
    const Spline* splines, const HigherSpline* high, MeshShape mesh,
    const double* grid, const double* quad_grid, EwaldDerivatives* out, EwaldVirial* virial,
    double* trial_fields
) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    const auto& atom = atoms[i];
    double value = 0.0;
    double gu[3] = {}, fu[3] = {}, hu[3][3] = {}, mu[3] = {}, q[3][3] = {};
    if constexpr (Cross) {
        if (atom.has_q) tensor_to_mesh(mesh, atom, q);
    } else if (polarize) to_mesh(mesh, total[i], mu);

    for (int point = threadIdx.x % 32; point < P * P * P; point += 32) {
        Stencil s;
        s.load<P, Cross ? 3 : 2>(splines[i], high[i], mesh, point);
        const double phi = grid[s.index];
        const double at_charge = Cross ? quad_grid[s.index] : phi;
        if (!Cross && trial_fields) value += phi * s.m[0] * s.m[1] * s.m[2];
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            const int b = (a+1)%3, c = (a+2)%3;
            const double dw = s.d[a] * s.m[b] * s.m[c];
            const double haa = s.h[a] * s.m[b] * s.m[c];
            const double hab = s.d[a] * s.d[b] * s.m[c];
            fu[a] += charge[i] * at_charge * dw;
            if constexpr (Cross) {
                if (atom.has_q) {
                    hu[a][a] += phi * haa;
                    hu[a][b] += phi * hab;
                    // Differentiate the contracted Hessian once along axis a.
                    auto third = s;
                    third.m[a] = s.d[a];
                    third.d[a] = s.h[a];
                    third.h[a] = s.t[a];
                    fu[a] += phi * third.quad(q);
                }
            } else if (polarize) {
                gu[a] += phi * dw;
                fu[a] += phi * (mu[a] * haa + mu[b] * hab + mu[c] * s.d[a] * s.m[b] * s.d[c]);
            }
        }
    }
    for (int a = 0; a < 3; ++a) {
        fu[a] = warp_sum(fu[a]);
        if constexpr (Cross) {
            const int b = (a+1)%3;
            hu[a][a] = warp_sum(hu[a][a]);
            hu[b][a] = hu[a][b] = warp_sum(hu[a][b]);
        } else gu[a] = warp_sum(gu[a]);
    }
    if (!Cross && trial_fields) value = warp_sum(value);
    if (threadIdx.x % 32) return;
    if (!Cross && trial_fields) trial_fields[i] += value;
    for (int a = 0; a < 3; ++a) {
        out[i].gradient[a] += ewald_dot(mesh.k_hinv[a], fu);
        if constexpr (Cross) {
            if (atom.has_q) {
                double tmp[3], gq[3];
                for (int b = 0; b < 3; ++b) tmp[b] = ewald_dot(hu[b], mesh.k_hinv[a]);
                for (int b = 0; b < 3; ++b) {
                    gq[b] = ewald_dot(tmp, mesh.k_hinv[b]) / 3.0;
                    out[i].quadrupole[a][b] += gq[b];
                }
                if (virial) for (int b = 0; b < 3; ++b)
                    atomicAdd(&virial->value[a][b], -2.0 * ewald_dot(gq, atom.quadrupole[b]));
            }
        } else if (polarize) {
            const double gm = ewald_dot(mesh.k_hinv[a], gu);
            if (trial_fields) trial_fields[n + 3*i + a] += gm;
            if (atom.has_mu) out[i].dipole[a] += gm;
            if (virial) for (int b = 0; b < 3; ++b) atomicAdd(&virial->value[a][b], -gm * total[i][b]);
        }
    }
}

template <int P, bool Cross>
int mesh_derivatives(
    DeviceMesh& w, const EwaldAtom* atoms, int n, const double* q, const Vector* total,
    bool polarize, EwaldDerivatives* out, EwaldVirial* virial
) {
    const auto stream = w.stream;
    CUDA_OK(cudaMemsetAsync(w.grid.data, 0, w.nr * sizeof(double), stream));
    spread_mesh<P><<<warp_blocks(n), threads, 0, stream>>>(
        w.splines.data, q, polarize ? &total[0][0] : nullptr,
        w.input.shape, n, polarize && !Cross, w.grid.data);
    CUDA_OK(cudaGetLastError());
    FFT_OK(cufftExecD2Z(w.forward, w.grid.data, w.frequency.data));
    if (virial) {
        spectral_virial<threads><<<blocks(w.nf), threads, 0, stream>>>(
            w.frequency.data, Cross ? w.quad_frequency.data : nullptr,
            w.influence.data, w.nf, w.input, virial);
    } else {
        apply_influence<<<blocks(w.nf), threads, 0, stream>>>(
            w.frequency.data, w.influence.data, w.nf);
    }
    CUDA_OK(cudaGetLastError());
    FFT_OK(cufftExecZ2D(w.inverse, w.frequency.data, w.grid.data));
    gather_force<P, Cross><<<warp_blocks(n), threads, 0, stream>>>(
        atoms, n, q, total, polarize, w.splines.data, w.higher.data, w.input.shape,
        w.grid.data, w.quad_grid.data, out, virial, w.trial_fields);
    return cudaGetLastError();
}

template <int P>
int add_mesh_derivatives(
    DeviceMesh& w, const EwaldAtom* atoms, int n, const double* q, const Vector* total,
    bool polarize, EwaldDerivatives* out, EwaldVirial* virial
) {
    if (int rc = mesh_derivatives<P, false>(w, atoms, n, q, total, polarize, out, virial)) return rc;
    if (w.input.has_quad)
        return mesh_derivatives<P, true>(w, atoms, n, q, total, polarize, out, virial);
    return 0;
}

}  // namespace

int DeviceMesh::gradients(
    const EwaldAtom* atoms, int n, const double* charge, const Vector* total,
    bool polarize, EwaldDerivatives* out, EwaldVirial* virial
) {
    if (input.shape.order == 4)
        return add_mesh_derivatives<4>(*this, atoms, n, charge, total, polarize, out, virial);
    return add_mesh_derivatives<6>(*this, atoms, n, charge, total, polarize, out, virial);
}
#include "water_mesh.cuh"
