#pragma once

// Orthorhombic mixed-precision SPME path for ShellffCudaMD.
// Supports both sixth-order (P=6) and fourth-order (P=4) B-splines, and both:
//   - FastRecip=false: full 4-grid reciprocal sources (q, q+mu_tot, Q, formal+mu_perm)
//   - FastRecip=true : 1-grid dipole-only reciprocal source (q+mu_tot), 4x less cuFFT & bandwidth
//                      (exact quadrupoles remain in real space; strictly conservative forces).
// Writes directly (=) to dedicated output buffers so SPME can execute concurrently on a
// second CUDA stream inside the captured CUDA Graph while real-space kernels run on stream 0.
namespace {

template <int P>
__global__ void make_water_splines(const EwaldAtom* atoms, int n, MeshShape mesh, WaterSpline* splines) {
    const int axis = blockIdx.x * blockDim.x + threadIdx.x;
    if (axis >= 3 * n) return;
    const int i = axis / 3, a = axis % 3, dim = mesh.dims[a];
    const int stride = a == 0 ? mesh.dims[1] * mesh.dims[2] : (a == 1 ? mesh.dims[2] : 1);
    const double s = atoms[i].fractional[a];
    const double u = (s - floor(s)) * dim;
    const int base = int(floor(u));
    double m[4][P];
    spline_derivatives<P>(u - base, m);
    const float scale = mesh.k_hinv[a][a];
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int k = base - j;
        splines[i].offset[a][j] = (k < 0 ? k + dim : (k == dim ? 0 : k)) * stride;
        splines[i].coeff[a][j] =
            make_float4(float(m[0][j]), float(m[1][j]) * scale, float(m[2][j]) * scale * scale,
                        float(m[3][j]) * scale * scale * scale);
    }
}

template <int P>
struct WaterStencil {
    int idx;
    float m[3], d[3], h[3], t[3];

    __device__ WaterStencil(const WaterSpline& s, int pt) {
        const int j[3] = {pt / (P * P), (pt / P) % P, pt % P};
        idx = s.offset[0][j[0]] + s.offset[1][j[1]] + s.offset[2][j[2]];
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const float4 v = s.coeff[a][j[a]];
            m[a] = v.x;
            d[a] = v.y;
            h[a] = v.z;
            t[a] = v.w;
        }
    }
    __device__ float contract(const EwaldAtom& atom) const {
        const auto& q = atom.quadrupole;
        return (float(q[0][0]) * h[0] * m[1] * m[2] + float(q[1][1]) * m[0] * h[1] * m[2] +
                float(q[2][2]) * m[0] * m[1] * h[2] +
                2 * (float(q[0][1]) * d[0] * d[1] * m[2] + float(q[0][2]) * d[0] * m[1] * d[2] +
                     float(q[1][2]) * m[0] * d[1] * d[2])) /
               3;
    }
};

template <int P, bool FastRecip>
__global__ void water_spread(const EwaldAtom* atoms, int n, const double* charge, const Vector* total,
                             const WaterSpline* splines, float* grid, int nr) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    const auto& atom = atoms[i];
    const float qi = float(charge[i]);
    const float ti0 = float(total[i][0]), ti1 = float(total[i][1]), ti2 = float(total[i][2]);
    for (int pt = threadIdx.x % 32; pt < P * P * P; pt += 32) {
        WaterStencil<P> s(splines[i], pt);
        const float weight = s.m[0] * s.m[1] * s.m[2];
        const float q = qi * weight;
        float source = q + ti0 * (s.d[0] * s.m[1] * s.m[2])
                         + ti1 * (s.m[0] * s.d[1] * s.m[2])
                         + ti2 * (s.m[0] * s.m[1] * s.d[2]);
        if constexpr (FastRecip) {
            atomicAdd(grid + s.idx, source);
        } else {
            float ref = float(atom.formal) * weight
                      + float(atom.permanent[0]) * (s.d[0] * s.m[1] * s.m[2])
                      + float(atom.permanent[1]) * (s.m[0] * s.d[1] * s.m[2])
                      + float(atom.permanent[2]) * (s.m[0] * s.m[1] * s.d[2]);
            atomicAdd(grid + s.idx, q);
            atomicAdd(grid + nr + s.idx, source);
            if (atom.has_q) atomicAdd(grid + 2 * nr + s.idx, s.contract(atom));
            if (atom.has_mu || atom.formal != 0) atomicAdd(grid + 3 * nr + s.idx, ref);
        }
    }
}

template <int Batches>
__global__ void water_influence(cufftComplex* f, const double* coef, int nf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) return;
    const float w = coef[i];
#pragma unroll
    for (int k = 0; k < Batches; ++k) {
        auto& a = f[k * nf + i];
        a.x *= w;
        a.y *= w;
    }
}

template <int GroupSize>
__device__ inline double group_sum(double v) {
    const unsigned mask = (GroupSize == 16)
        ? ((threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu)
        : 0xffffffffu;
#pragma unroll
    for (int offset = GroupSize / 2; offset > 0; offset >>= 1)
        v += __shfl_down_sync(mask, v, offset, GroupSize);
    return v;
}

template <int P, bool FastRecip>
__global__ void water_gather(const EwaldAtom* atoms, int n, const double* charge, const Vector* total,
                             const WaterSpline* splines, const float* grid, int nr, EwaldSummary* out,
                             EwaldDerivatives* g, double* fields) {
    // For P=4, P*P = 16 columns: pack 2 atoms per warp (GroupSize=16) for 100% active lanes!
    // For P=6, P*P = 36 columns: 1 atom per warp (GroupSize=32).
    constexpr int G = (P == 4) ? 16 : 32;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid / G;
    if (i >= n) return;
    const int glane = tid & (G - 1);
    const auto& atom = atoms[i];
    const float qi = float(charge[i]);
    const float ti[3] = {float(total[i][0]), float(total[i][1]), float(total[i][2])};
    double phi = 0, rhs = 0, mu[3] = {}, ref[3] = {}, grad[3] = {}, diag[3] = {}, off[3] = {};
    const auto& spline = splines[i];
    for (int col = glane; col < P * P; col += G) {
        const WaterStencil<P> yz(spline, col);
        const int offset = spline.offset[1][col / P] + spline.offset[2][col % P];
        if constexpr (FastRecip) {
            float3 sx{};
#pragma unroll
            for (int j = 0; j < P; ++j) {
                const int idx = spline.offset[0][j] + offset;
                const float4 coeff = spline.coeff[0][j];
                const float src = grid[idx];
                sx.x += src * coeff.x;
                sx.y += src * coeff.y;
                sx.z += src * coeff.z;
            }
            auto src = yz;
            src.m[0] = sx.x;
            src.d[0] = sx.y;
            src.h[0] = sx.z;
            phi += sx.x * yz.m[1] * yz.m[2];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                const int b = (a + 1) % 3, c = (a + 2) % 3;
                const float dw = src.d[a] * src.m[b] * src.m[c];
                mu[a] += dw;
                const float aa = src.h[a] * src.m[b] * src.m[c], ab = src.d[a] * src.d[b] * src.m[c],
                            ac = src.d[a] * src.m[b] * src.d[c];
                grad[a] += qi * dw + ti[a] * aa + ti[b] * ab + ti[c] * ac;
            }
        } else {
            float4 qx{};
            float3 sx{};
            float2 qdx{}, bx{};
#pragma unroll
            for (int j = 0; j < P; ++j) {
                const int idx = spline.offset[0][j] + offset;
                const float4 coeff = spline.coeff[0][j];
                const float m = coeff.x, d = coeff.y, h = coeff.z, t = coeff.w;
                const float q = grid[idx], src = grid[nr + idx], quad = grid[2 * nr + idx],
                            base = grid[3 * nr + idx];
                qx.x += q * m;
                qx.y += q * d;
                qx.z += q * h;
                qx.w += q * t;
                sx.x += src * m;
                sx.y += src * d;
                sx.z += src * h;
                qdx.x += quad * m;
                qdx.y += quad * d;
                bx.x += base * m;
                bx.y += base * d;
            }
            auto q = yz, src = yz, quad = yz, base = yz;
            q.m[0] = qx.x;
            q.d[0] = qx.y;
            q.h[0] = qx.z;
            q.t[0] = qx.w;
            src.m[0] = sx.x;
            src.d[0] = sx.y;
            src.h[0] = sx.z;
            quad.m[0] = qdx.x;
            quad.d[0] = qdx.y;
            base.m[0] = bx.x;
            base.d[0] = bx.y;
            phi += (sx.x + qdx.x) * yz.m[1] * yz.m[2];
            rhs += (bx.x + qdx.x) * yz.m[1] * yz.m[2];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                const int b = (a + 1) % 3, c = (a + 2) % 3;
                const float dw = src.d[a] * src.m[b] * src.m[c];
                mu[a] += dw;
                ref[a] += base.d[a] * base.m[b] * base.m[c];
                auto third = q;
                third.m[a] = q.d[a];
                third.d[a] = q.h[a];
                third.h[a] = q.t[a];
                const float aa = src.h[a] * src.m[b] * src.m[c], ab = src.d[a] * src.d[b] * src.m[c],
                            ac = src.d[a] * src.m[b] * src.d[c];
                grad[a] += qi * (dw + quad.d[a] * quad.m[b] * quad.m[c])
                         + (atom.has_q ? third.contract(atom) : 0.0f)
                         + ti[a] * aa + ti[b] * ab + ti[c] * ac;
                diag[a] += q.h[a] * q.m[b] * q.m[c];
                off[a] += q.d[a] * q.d[b] * q.m[c];
            }
        }
    }
    phi = group_sum<G>(phi);
    if constexpr (!FastRecip) rhs = group_sum<G>(rhs);
    for (int a = 0; a < 3; ++a) {
        mu[a] = group_sum<G>(mu[a]);
        grad[a] = group_sum<G>(grad[a]);
        if constexpr (!FastRecip) {
            ref[a] = group_sum<G>(ref[a]);
            diag[a] = group_sum<G>(diag[a]);
            off[a] = group_sum<G>(off[a]);
        }
    }
    if (glane) return;
    // Direct stores into dedicated mesh output buffers (zero race with real-space stream).
    fields[i] = phi;
    out[i].formal_phi = FastRecip ? 0.0 : rhs;
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3;
        fields[n + 3 * i + a] = mu[a];
        out[i].formal_gradient[a] = FastRecip ? 0.0 : ref[a];
        g[i].gradient[a] = grad[a];
        g[i].dipole[a] = mu[a];
        g[i].quadrupole[a][a] = FastRecip ? 0.0 : diag[a] / 3;
        g[i].quadrupole[a][b] = g[i].quadrupole[b][a] = FastRecip ? 0.0 : off[a] / 3;
    }
}
} // namespace

int DeviceMesh::water_forces(const MeshInput& mesh, const EwaldAtom* atoms, int n, const double* q,
                             const Vector* total, EwaldSummary* output, EwaldDerivatives* deriv,
                             double* out_fields, bool fast_reciprocal) {
    const int batches = fast_reciprocal ? 1 : 4;
    if (!influence_ready) {
        input = mesh;
        auto* dims = input.shape.dims;
        nr = dims[0] * dims[1] * dims[2];
        nf = dims[0] * dims[1] * (dims[2] / 2 + 1);
        if (nr > INT_MAX / batches || nf > INT_MAX / batches ||
            (input.shape.order != 4 && input.shape.order != 6))
            return int(cudaErrorInvalidValue);
        if (int rc = water_splines.reserve(n)) return rc;
        if (int rc = influence.reserve(nf)) return rc;
        if (int rc = water_grid.reserve(size_t(batches) * nr)) return rc;
        if (int rc = water_spectrum.reserve(size_t(batches) * nf)) return rc;
        FFT_OK(cufftPlanMany(&forward, 3, dims, nullptr, 1, nr, nullptr, 1, nf, CUFFT_R2C, batches));
        FFT_OK(cufftPlanMany(&inverse, 3, dims, nullptr, 1, nf, nullptr, 1, nr, CUFFT_C2R, batches));
        FFT_OK(cufftSetStream(forward, stream));
        FFT_OK(cufftSetStream(inverse, stream));
        make_influence<<<blocks(nf), threads, 0, stream>>>(input, moduli.data, nf, influence.data);
        CUDA_OK(cudaGetLastError());
        influence_ready = true;
    }
    const bool ord4 = input.shape.order == 4;
    if (ord4)
        make_water_splines<4><<<blocks(3 * n), threads, 0, stream>>>(atoms, n, input.shape, water_splines.data);
    else
        make_water_splines<6><<<blocks(3 * n), threads, 0, stream>>>(atoms, n, input.shape, water_splines.data);
    CUDA_OK(cudaMemsetAsync(water_grid.data, 0, size_t(batches) * nr * sizeof(float), stream));
    if (fast_reciprocal) {
        if (ord4)
            water_spread<4, true><<<warp_blocks(n), threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                                          water_grid.data, nr);
        else
            water_spread<6, true><<<warp_blocks(n), threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                                          water_grid.data, nr);
    } else {
        if (ord4)
            water_spread<4, false><<<warp_blocks(n), threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                                           water_grid.data, nr);
        else
            water_spread<6, false><<<warp_blocks(n), threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                                           water_grid.data, nr);
    }
    CUDA_OK(cudaGetLastError());
    FFT_OK(cufftExecR2C(forward, water_grid.data, water_spectrum.data));
    if (fast_reciprocal)
        water_influence<1><<<blocks(nf), threads, 0, stream>>>(water_spectrum.data, influence.data, nf);
    else
        water_influence<4><<<blocks(nf), threads, 0, stream>>>(water_spectrum.data, influence.data, nf);
    CUDA_OK(cudaGetLastError());
    FFT_OK(cufftExecC2R(inverse, water_spectrum.data, water_grid.data));
    const int gather4_blocks = (16 * n + threads - 1) / threads;
    if (fast_reciprocal) {
        if (ord4)
            water_gather<4, true><<<gather4_blocks, threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                                           water_grid.data, nr, output, deriv,
                                                                           out_fields);
        else
            water_gather<6, true><<<warp_blocks(n), threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                                          water_grid.data, nr, output, deriv,
                                                                          out_fields);
    } else {
        if (ord4)
            water_gather<4, false><<<gather4_blocks, threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                                            water_grid.data, nr, output, deriv,
                                                                            out_fields);
        else
            water_gather<6, false><<<warp_blocks(n), threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                                           water_grid.data, nr, output, deriv,
                                                                           out_fields);
    }
    return cudaGetLastError();
}
