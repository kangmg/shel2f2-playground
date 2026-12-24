#pragma once

// Four independent reciprocal sources share the same sixth-order stencil:
// charge, charge + total dipole, quadrupole and the formal reference.
// The two cross derivatives are q * grad(phi_Q) and Q : D^3(phi_q) / 3.
// The grid and FFTs use float, with double precision in the final warp reductions.
namespace {
// Bake the diagonal-cell transformation into the spline once. The spread
// and gather kernels reuse the same coefficients and periodic grid offsets.
__global__ void make_water_splines(const EwaldAtom* atoms, int n, MeshShape mesh, WaterSpline* splines) {
    const int axis = blockIdx.x * blockDim.x + threadIdx.x;
    if (axis >= 3 * n) return;
    const int i = axis / 3, a = axis % 3, dim = mesh.dims[a];
    const int stride = a == 0 ? mesh.dims[1] * mesh.dims[2] : (a == 1 ? mesh.dims[2] : 1);
    const double s = atoms[i].fractional[a];
    const double u = (s - floor(s)) * dim;
    const int base = int(floor(u));
    double m[4][6];
    spline_derivatives<6>(u - base, m);
    const float scale = mesh.k_hinv[a][a];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int k = base - j;
        splines[i].offset[a][j] = (k < 0 ? k + dim : (k == dim ? 0 : k)) * stride;
        splines[i].coeff[a][j] =
            make_float4(float(m[0][j]), float(m[1][j]) * scale, float(m[2][j]) * scale * scale,
                        float(m[3][j]) * scale * scale * scale);
    }
}

struct WaterStencil {
    int idx;
    float m[3], d[3], h[3], t[3];

    __device__ WaterStencil(const WaterSpline& s, int pt) {
        const int j[3] = {pt / 36, (pt / 6) % 6, pt % 6};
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

__global__ void water_spread(const EwaldAtom* atoms, int n, const double* charge, const Vector* total,
                             const WaterSpline* splines, float* grid, int nr) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    const auto& atom = atoms[i];
    for (int pt = threadIdx.x % 32; pt < 216; pt += 32) {
        WaterStencil s(splines[i], pt);
        const float weight = s.m[0] * s.m[1] * s.m[2];
        const float q = float(charge[i]) * weight;
        float source = q, ref = float(atom.formal) * weight;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const float dw = s.d[a] * s.m[(a + 1) % 3] * s.m[(a + 2) % 3];
            source += float(total[i][a]) * dw;
            ref += float(atom.permanent[a]) * dw;
        }
        atomicAdd(grid + s.idx, q);
        atomicAdd(grid + nr + s.idx, source);
        if (atom.has_q) atomicAdd(grid + 2 * nr + s.idx, s.contract(atom));
        if (atom.has_mu || atom.formal != 0) atomicAdd(grid + 3 * nr + s.idx, ref);
    }
}

__global__ void water_influence(cufftComplex* f, const double* coef, int nf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf) return;
    const float w = coef[i];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        auto& a = f[k * nf + i];
        a.x *= w;
        a.y *= w;
    }
}

__global__ void water_gather(const EwaldAtom* atoms, int n, const double* charge, const Vector* total,
                             const WaterSpline* splines, const float* grid, int nr, EwaldSummary* out,
                             EwaldDerivatives* g, double* fields) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    const auto& atom = atoms[i];
    double phi = 0, rhs = 0, mu[3] = {}, ref[3] = {}, grad[3] = {}, diag[3] = {}, off[3] = {};
    // Contract x before applying y and z. A warp visits 36 columns, with
    // neighboring lanes reading neighboring z values. Each of the four
    // grids needs only the x derivatives used in its own force terms.
    const auto& spline = splines[i];
    for (int col = threadIdx.x % 32; col < 36; col += 32) {
        const WaterStencil yz(spline, col);
        const int offset = spline.offset[1][col / 6] + spline.offset[2][col % 6];
        float4 qx{};
        float3 sx{};
        float2 qdx{}, bx{};
#pragma unroll
        for (int j = 0; j < 6; ++j) {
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
        // The remaining products are the same Cartesian derivatives as
        // for one point, with its x spline replaced by the contracted line.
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
            grad[a] += float(charge[i]) * (dw + quad.d[a] * quad.m[b] * quad.m[c]) + third.contract(atom) +
                       float(total[i][a]) * aa + float(total[i][b]) * ab + float(total[i][c]) * ac;
            diag[a] += q.h[a] * q.m[b] * q.m[c];
            off[a] += q.d[a] * q.d[b] * q.m[c];
        }
    }
    phi = warp_sum(phi);
    rhs = warp_sum(rhs);
    for (int a = 0; a < 3; ++a) {
        mu[a] = warp_sum(mu[a]);
        ref[a] = warp_sum(ref[a]);
        grad[a] = warp_sum(grad[a]);
        diag[a] = warp_sum(diag[a]);
        off[a] = warp_sum(off[a]);
    }
    if (threadIdx.x % 32) return;
    fields[i] += phi;
    out[i].formal_phi += rhs;
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3;
        fields[n + 3 * i + a] += mu[a];
        out[i].formal_gradient[a] += ref[a];
        g[i].gradient[a] += grad[a];
        g[i].dipole[a] += mu[a];
        g[i].quadrupole[a][a] += diag[a] / 3;
        g[i].quadrupole[a][b] += off[a] / 3;
        g[i].quadrupole[b][a] += off[a] / 3;
    }
}
} // namespace

int DeviceMesh::water_forces(const MeshInput& mesh, const EwaldAtom* atoms, int n, const double* q,
                             const Vector* total, EwaldSummary* output, EwaldDerivatives* deriv) {
    if (!influence_ready) {
        input = mesh;
        auto* dims = input.shape.dims;
        nr = dims[0] * dims[1] * dims[2];
        nf = dims[0] * dims[1] * (dims[2] / 2 + 1);
        if (nr > INT_MAX / 4 || nf > INT_MAX / 4 || input.shape.order != 6) return int(cudaErrorInvalidValue);
        if (int rc = water_splines.reserve(n)) return rc;
        if (int rc = influence.reserve(nf)) return rc;
        if (int rc = water_grid.reserve(4 * nr)) return rc;
        if (int rc = water_spectrum.reserve(4 * nf)) return rc;
        FFT_OK(cufftPlanMany(&forward, 3, dims, nullptr, 1, nr, nullptr, 1, nf, CUFFT_R2C, 4));
        FFT_OK(cufftPlanMany(&inverse, 3, dims, nullptr, 1, nf, nullptr, 1, nr, CUFFT_C2R, 4));
        FFT_OK(cufftSetStream(forward, stream));
        FFT_OK(cufftSetStream(inverse, stream));
        make_influence<<<blocks(nf), threads, 0, stream>>>(input, moduli.data, nf, influence.data);
        CUDA_OK(cudaGetLastError());
        influence_ready = true;
    }
    make_water_splines<<<blocks(3 * n), threads, 0, stream>>>(atoms, n, input.shape, water_splines.data);
    CUDA_OK(cudaMemsetAsync(water_grid.data, 0, 4 * nr * sizeof(float), stream));
    water_spread<<<warp_blocks(n), threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                         water_grid.data, nr);
    CUDA_OK(cudaGetLastError());
    FFT_OK(cufftExecR2C(forward, water_grid.data, water_spectrum.data));
    water_influence<<<blocks(nf), threads, 0, stream>>>(water_spectrum.data, influence.data, nf);
    CUDA_OK(cudaGetLastError());
    FFT_OK(cufftExecC2R(inverse, water_spectrum.data, water_grid.data));
    water_gather<<<warp_blocks(n), threads, 0, stream>>>(atoms, n, q, total, water_splines.data,
                                                         water_grid.data, nr, output, deriv, trial_fields);
    return cudaGetLastError();
}
