#pragma once
// GPU-resident kernels for arbitrary covalent/organic molecules in ShellffCudaMD:
//   - Local multipole frames (cn = 1, 2, 3+) and exact chain-rule torque forces
//   - Covalent SSQE charge-transfer edges + bond-flux / angle-flux / bond-bond cross-flux
//   - Intramolecular Ewald/Thole/core-penetration pairs (1-2, 1-3, 1-4, 1-5+)
//   - Full IntraParams valence + 1-4/1-5+ nonbonded + electrostatic/flux exclusions + intra-HB
//   - General polar H-bond donor softening (any D-H donor, not just water)
//   - General r-RESPA multi-timestep inner integrator + optional GPU SHAKE/RATTLE X-H constraints
//
// Mirrors `intra.rs`, `ssqe.rs::build_local_frames` / `apply_frame_torques`, and `pbc.rs`.
#include "water_forces.cuh"

namespace water_md {

// C-ABI structs shared with water_md.rs (all 8-byte aligned, static_asserted).
struct CovEdge {
    int i, j;
    double sigma, flux, r0;
};
struct AngleFlux {
    int i, j, k, bond_ij, bond_kj, pad;
    double sin0, cos0, flux, bb_flux, sign_ij, sign_kj;
};
struct MolEwaldPair {
    int i, j, excluded, pad;
    double pen_w;
};
struct MolBond {
    int i, j;
    double r0, k, de;
};
struct MolAngle {
    int i, j, k, linear;
    double sin0, cos0, k_theta;
};
struct MolUB {
    int i, k;
    double r0, k_ub;
};
struct MolSB {
    int i, j, k, pad;
    double r_ij0, r_kj0, sin0, cos0, k_sb;
};
struct MolTorsion {
    int i, j, k, l, n, pad;
    double v, sign;
};
struct MolImproper {
    int centre, a, b, c;
    double k, wag_k;
};
struct MolWeightedPair {
    int i, j;
    double weight;
};
struct MolPair {
    int i, j;
};
struct MolCfExcl {
    int i, j;
    double r0, flux, p0;
};
struct MolAfExcl {
    int i, j, k, pad;
    double sin0, cos0, flux, p0_sum;
};
struct MolDonor {
    int d, h;
    double r0;
};
struct MolXhCluster {
    int heavy, n_h;
    int h[4];
    double r0[4];  // equilibrium X-H bond lengths in Angstrom (for trial.r in Angstrom)
};

struct MolFrameState {
    V u;
    double inv_snorm;
};

struct MolExtension {
    int active;
    int n_adj;
    int n_cov, n_af, n_ewald;
    int n_bonds, n_angles, n_ub, n_sb, n_torsions, n_impropers;
    int n_nb, n_hb, n_es_excl, n_cf_excl, n_af_excl, n_donors, n_xh;
    double ub_anharm, intra_hb_amp, intra_hb_x0, intra_hb_sigma;
    const int* adj_off;               // n + 1
    const int* adj_nbr;               // n_adj
    const CovEdge* cov_edges;         // n_cov
    const AngleFlux* angle_fluxes;    // n_af
    const MolEwaldPair* ewald_pairs;  // n_ewald
    const MolBond* bonds;             // n_bonds
    const MolAngle* angles;           // n_angles
    const MolUB* ub;                  // n_ub
    const MolSB* sb;                  // n_sb
    const MolTorsion* torsions;       // n_torsions
    const MolImproper* impropers;     // n_impropers
    const MolWeightedPair* nb_pairs;  // n_nb
    const MolPair* hb_pairs;          // n_hb
    const MolWeightedPair* es_excl;   // n_es_excl
    const MolCfExcl* cf_excl;         // n_cf_excl
    const MolAfExcl* af_excl;         // n_af_excl
    const MolDonor* donors;           // n_donors
    const MolXhCluster* xh_clusters;  // n_xh
};

struct MolScratch {
    MolFrameState* frame;  // n
    V* cov_d;              // n_cov
    double* cov_r;         // n_cov
    double* cov_bias;      // n_cov
    double* cov_split;     // n_cov
};

static_assert(sizeof(CovEdge) == 32 && sizeof(AngleFlux) == 72 && sizeof(MolEwaldPair) == 24);
static_assert(sizeof(MolBond) == 32 && sizeof(MolAngle) == 40 && sizeof(MolUB) == 24);
static_assert(sizeof(MolSB) == 56 && sizeof(MolTorsion) == 40 && sizeof(MolImproper) == 32);
static_assert(sizeof(MolWeightedPair) == 16 && sizeof(MolPair) == 8);
static_assert(sizeof(MolCfExcl) == 32 && sizeof(MolAfExcl) == 48 && sizeof(MolDonor) == 16);
static_assert(sizeof(MolXhCluster) == 56 && sizeof(MolExtension) == 248);

__device__ inline V cross3(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// Minimum-image displacement r_a - r_b in bohr directly from trial.r (Angstrom).
__device__ inline V trial_delta_bohr(Data d, Config c, int a, int b) {
    return image((d.trial[a].r - d.trial[b].r) * c.ang_to_bohr, c.box);
}

// Atomic gradient accumulation target: either d.deriv[i].gradient or d.fast[i].
template <bool ToFast>
__device__ inline void add_grad(Data d, int i, V g) {
    if constexpr (ToFast) {
        atomicAdd(&d.fast[i].x, g.x);
        atomicAdd(&d.fast[i].y, g.y);
        atomicAdd(&d.fast[i].z, g.z);
    } else {
        g.add(d.deriv[i].gradient);
    }
}

template <bool ToFast>
__device__ inline void add_pair_grad(Data d, int i, int j, V g) {
    add_grad<ToFast>(d, i, g);
    add_grad<ToFast>(d, j, g * -1.0);
}

// ---------------------------------------------------------------------------
// 1. Local Multipole Frames (ssqe.rs::build_local_frames) & Torques
// ---------------------------------------------------------------------------
__global__ void mol_frames(Data d, Config c, MolExtension m, MolScratch ms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n) return;
    const int start = m.adj_off[i], end = m.adj_off[i + 1];
    const int cn = end - start;
    const Site& p = d.sites[i];
    auto& a = d.atoms[i];
    if (cn == 0) {
        ms.frame[i] = {{}, 0.0};
        a.has_mu = 0;
        a.has_q = 0;
        for (int ax = 0; ax < 3; ++ax) {
            a.permanent[ax] = 0.0;
            d.total[i][ax] = d.mu[i][ax];
            for (int bx = 0; bx < 3; ++bx) a.quadrupole[ax][bx] = 0.0;
        }
        return;
    }
    V s{};
    V bhat[3]{};
    for (int slot = 0; slot < cn; ++slot) {
        const int j = m.adj_nbr[start + slot];
        const V v = between(d, c, j, i);  // r_j - r_i
        const double r = sqrt(dot(v, v));
        if (!(r > 1e-12)) {
            atomicExch(&d.scratch->invalid, 1);
            return;
        }
        const V bh = v * (1.0 / r);
        s = s - bh;
        if (slot < 3) bhat[slot] = bh;
    }
    const double inv_s = 1.0 / sqrt(dot(s, s) + c.axis_eps * c.axis_eps);
    const V u = s * inv_s;
    ms.frame[i] = {u, inv_s};
    const bool has_mu = p.mu != 0.0;
    const bool has_q = (p.qz != 0.0 && cn >= 1 && cn <= 3) || (p.qoo != 0.0 && cn == 2);
    a.has_mu = has_mu ? 1 : 0;
    a.has_q = has_q ? 1 : 0;
    const V perm = has_mu ? (u * p.mu) : V{};
    perm.store(a.permanent);
    (perm + load(d.mu[i])).store(d.total[i]);
    double qt[3][3] = {};
    if (p.qz != 0.0 && cn >= 1 && cn <= 3) {
        if (cn == 1) {
            double b0[3];
            bhat[0].store(b0);
            for (int r = 0; r < 3; ++r)
                for (int col = 0; col < 3; ++col)
                    qt[r][col] = p.qz * (1.5 * b0[r] * b0[col] + (r == col ? -0.5 : 0.0));
        } else if (cn == 2) {
            double uv[3];
            u.store(uv);
            const double u2 = dot(u, u);
            for (int r = 0; r < 3; ++r)
                for (int col = 0; col < 3; ++col)
                    qt[r][col] = p.qz * (1.5 * uv[r] * uv[col] + (r == col ? -0.5 * u2 : 0.0));
        } else {
            double b0[3], b1[3], b2[3];
            bhat[0].store(b0);
            bhat[1].store(b1);
            bhat[2].store(b2);
            for (int r = 0; r < 3; ++r)
                for (int col = 0; col < 3; ++col) {
                    const double mac = b0[r] * b0[col] + b1[r] * b1[col] + b2[r] * b2[col];
                    qt[r][col] = p.qz * ((r == col ? 1.0 : 0.0) - mac);
                }
        }
    }
    if (cn == 2 && p.qoo != 0.0) {
        double b0[3], b1[3];
        bhat[0].store(b0);
        bhat[1].store(b1);
        for (int r = 0; r < 3; ++r)
            for (int col = 0; col < 3; ++col)
                qt[r][col] += p.qoo * ((r == col ? 2.0 / 3.0 : 0.0) - b0[r] * b0[col] - b1[r] * b1[col]);
    }
    for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col) a.quadrupole[r][col] = qt[r][col];
}

__global__ void mol_frame_torques(Data d, Config c, MolExtension m, MolScratch ms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n || d.scratch->invalid) return;
    const int start = m.adj_off[i], end = m.adj_off[i + 1];
    const int cn = end - start;
    if (cn == 0) return;
    const Site& p = d.sites[i];
    const auto& g = d.deriv[i];
    const MolFrameState fs = ms.frame[i];
    V g_u = p.mu != 0.0 ? load(g.dipole) * p.mu : V{};
    if (p.qz != 0.0) {
        if (cn == 1) {
            const int j = m.adj_nbr[start];
            const V v = between(d, c, j, i);
            const double inv_r = 1.0 / sqrt(dot(v, v));
            const V bh = v * inv_r;
            const V w = mul(g.quadrupole, bh) * (3.0 * p.qz);
            pair_gradient(d, j, i, project(w, bh) * inv_r);
        } else if (cn == 2) {
            const double tr = g.quadrupole[0][0] + g.quadrupole[1][1] + g.quadrupole[2][2];
            g_u = g_u + (mul(g.quadrupole, fs.u) * 3.0 - fs.u * tr) * p.qz;
        } else if (cn == 3) {
            for (int slot = 0; slot < 3; ++slot) {
                const int j = m.adj_nbr[start + slot];
                const V v = between(d, c, j, i);
                const double inv_r = 1.0 / sqrt(dot(v, v));
                const V bh = v * inv_r;
                const V w = mul(g.quadrupole, bh) * (-2.0 * p.qz);
                pair_gradient(d, j, i, project(w, bh) * inv_r);
            }
        }
    }
    if (cn == 2 && p.qoo != 0.0) {
        for (int slot = 0; slot < 2; ++slot) {
            const int j = m.adj_nbr[start + slot];
            const V v = between(d, c, j, i);
            const double inv_r = 1.0 / sqrt(dot(v, v));
            const V bh = v * inv_r;
            const V w = mul(g.quadrupole, bh) * (-2.0 * p.qoo);
            pair_gradient(d, j, i, project(w, bh) * inv_r);
        }
    }
    if (dot(g_u, g_u) > 0.0) {
        const V g_s = project(g_u, fs.u) * fs.inv_snorm;
        for (int slot = 0; slot < cn; ++slot) {
            const int j = m.adj_nbr[start + slot];
            const V v = between(d, c, j, i);
            const double inv_r = 1.0 / sqrt(dot(v, v));
            const V bh = v * inv_r;
            pair_gradient(d, j, i, project(g_s, bh) * (-inv_r));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Polar Donor Bonds (for 3-body Intermolecular H-Bond Softening)
// ---------------------------------------------------------------------------
__global__ void mol_donor_bonds(Data d, Config c, MolExtension m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m.n_donors) return;
    const MolDonor dn = m.donors[idx];
    const V u = between(d, c, dn.h, dn.d);  // r_h - r_d
    const double r = sqrt(dot(u, u));
    if (!(r > 1e-12)) return;
    const V uhat = u * (1.0 / r);
    const double y = tanh((r - dn.r0) / 0.25);
    d.bond[dn.h] = {uhat, r, 0.5 * c.hb_k * 0.25 * 0.25 * y * y, c.hb_k * 0.25 * y * (1.0 - y * y)};
}

// ---------------------------------------------------------------------------
// 3. Covalent SSQE Edges + Angle Fluxes + Moment Packing
// ---------------------------------------------------------------------------
__global__ void mol_cov_bonds(Data d, Config c, MolExtension m, MolScratch ms) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= m.n_cov) return;
    const CovEdge e = m.cov_edges[b];
    const V dv = between(d, c, e.i, e.j);
    const double r = sqrt(dot(dv, dv));
    if (!(r > 1e-12)) {
        atomicExch(&d.scratch->invalid, 1);
        return;
    }
    double bias = -dot(c.field, dv);
    if (e.flux != 0.0) {
        const double t = tanh((r - e.r0) / c.bond_width);
        bias += e.flux * c.bond_width * t;
    }
    ms.cov_d[b] = dv;
    ms.cov_r[b] = r;
    ms.cov_bias[b] = bias;
}

__global__ void mol_angle_flux_bias(Data d, Config c, MolExtension m, MolScratch ms) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m.n_af) return;
    const AngleFlux af = m.angle_fluxes[idx];
    if (af.bb_flux != 0.0) {
        const CovEdge b1 = m.cov_edges[af.bond_ij];
        const CovEdge b2 = m.cov_edges[af.bond_kj];
        const double t1 = tanh((ms.cov_r[af.bond_ij] - b1.r0) / c.bond_width);
        const double t2 = tanh((ms.cov_r[af.bond_kj] - b2.r0) / c.bond_width);
        atomicAdd(&ms.cov_bias[af.bond_ij], af.sign_ij * af.bb_flux * c.bond_width * t2);
        atomicAdd(&ms.cov_bias[af.bond_kj], af.sign_kj * af.bb_flux * c.bond_width * t1);
    }
    if (af.flux != 0.0) {
        const V u = between(d, c, af.i, af.j);
        const V v = between(d, c, af.k, af.j);
        const double ru = sqrt(dot(u, u)), rv = sqrt(dot(v, v));
        const double cs = fmin(1.0, fmax(-1.0, dot(u, v) / (ru * rv)));
        const double t = tanh(-(cs - af.cos0) / (c.angle_width * af.sin0));
        const double delta = af.flux * c.angle_width * t;
        atomicAdd(&ms.cov_bias[af.bond_ij], af.sign_ij * delta);
        atomicAdd(&ms.cov_bias[af.bond_kj], af.sign_kj * delta);
    }
}

__global__ void mol_cov_transfers(Data d, Config c, MolExtension m, MolScratch ms) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= m.n_cov) return;
    const CovEdge e = m.cov_edges[b];
    const double split = -e.sigma * (trial_potential(d, e.i) - trial_potential(d, e.j) + ms.cov_bias[b]);
    ms.cov_split[b] = split;
    atomicAdd(&d.q[e.i], split);
    atomicAdd(&d.q[e.j], -split);
}

__global__ void mol_pack_moments(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n || !d.moments) return;
    const auto& a = d.atoms[i];
    const auto& mt = d.total[i];
    const auto& p = a.permanent;
    const auto& Q = a.quadrupole;
    d.moments[i] = {make_float4(mt[0], mt[1], mt[2], d.q[i]), make_float4(p[0], p[1], p[2], a.formal),
                    make_float4(Q[0][0], Q[1][1], Q[2][2], Q[0][1]), make_float2(Q[0][2], Q[1][2])};
}

__global__ void mol_cov_gradients(Data d, Config c, MolExtension m, MolScratch ms) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    double r2_l = 0.0, b2_l = 0.0;
    if (b < m.n_cov) {
        const CovEdge e = m.cov_edges[b];
        const double bias = ms.cov_bias[b];
        const double h = trial_potential(d, e.i) - trial_potential(d, e.j) + bias;
        const double g = d.response[e.i].a - d.response[e.j].a + bias;
        const double rhs = d.rhs[e.i] - d.rhs[e.j] + bias;
        r2_l = e.sigma * (g - h) * (g - h);
        b2_l = e.sigma * rhs * rhs;
        const double pb = -e.sigma * g;
        ms.cov_split[b] = pb;
        V e_tot = c.field;
        if (c.slab_axis >= 0) {
            const double se = c.slab_alpha * d.scratch->moment;
            if (c.slab_axis == 0) e_tot.x -= se;
            else if (c.slab_axis == 1) e_tot.y -= se;
            else e_tot.z -= se;
        }
        V force = e_tot * (e.sigma * g);
        if (e.flux != 0.0) {
            const double r = ms.cov_r[b];
            const double t = tanh((r - e.r0) / c.bond_width);
            const double dbias = e.flux * (1.0 - t * t);
            force = force + ms.cov_d[b] * (pb * dbias / r);
        }
        if (dot(force, force) > 0.0) pair_gradient(d, e.i, e.j, force);
    }
    r2_l = reduce(r2_l);
    b2_l = reduce(b2_l);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&d.scratch->r2, r2_l);
        atomicAdd(&d.scratch->b2, b2_l);
    }
}

__global__ void mol_angle_flux_gradients(Data d, Config c, MolExtension m, MolScratch ms) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m.n_af) return;
    const AngleFlux af = m.angle_fluxes[idx];
    const double p1 = ms.cov_split[af.bond_ij];
    const double p2 = ms.cov_split[af.bond_kj];
    if (af.bb_flux != 0.0) {
        const CovEdge b1 = m.cov_edges[af.bond_ij];
        const CovEdge b2 = m.cov_edges[af.bond_kj];
        const double r1 = ms.cov_r[af.bond_ij], r2 = ms.cov_r[af.bond_kj];
        const double t1 = tanh((r1 - b1.r0) / c.bond_width);
        const double t2 = tanh((r2 - b2.r0) / c.bond_width);
        const double s1 = (p2 * af.sign_kj * af.bb_flux * (1.0 - t1 * t1)) / r1;
        const double s2 = (p1 * af.sign_ij * af.bb_flux * (1.0 - t2 * t2)) / r2;
        pair_gradient(d, b1.i, b1.j, ms.cov_d[af.bond_ij] * s1);
        pair_gradient(d, b2.i, b2.j, ms.cov_d[af.bond_kj] * s2);
    }
    if (af.flux != 0.0) {
        const V u = between(d, c, af.i, af.j);
        const V v = between(d, c, af.k, af.j);
        const double ru = sqrt(dot(u, u)), rv = sqrt(dot(v, v));
        const double cs = fmin(1.0, fmax(-1.0, dot(u, v) / (ru * rv)));
        const double t = tanh(-(cs - af.cos0) / (c.angle_width * af.sin0));
        const double ddelta_dc = -(af.flux / af.sin0) * (1.0 - t * t);
        const double coeff = af.sign_ij * p1 + af.sign_kj * p2;
        const double f = coeff * ddelta_dc;
        const double inv_rurv = 1.0 / (ru * rv);
        const V fi = (v * inv_rurv - u * (cs / (ru * ru))) * f;
        const V fk = (u * inv_rurv - v * (cs / (rv * rv))) * f;
        fi.add(d.deriv[af.i].gradient);
        fk.add(d.deriv[af.k].gradient);
        ((fi + fk) * -1.0).add(d.deriv[af.j].gradient);
    }
}

// ---------------------------------------------------------------------------
// 4. Same-Fragment Ewald / Thole / Core-Penetration Pairs (1-2, 1-3, 1-4, 1-5+)
// ---------------------------------------------------------------------------
__global__ void mol_ewald_pairs(Data d, Config c, MolExtension m, EwaldGeometry geo) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m.n_ewald) return;
    const MolEwaldPair ep = m.ewald_pairs[idx];
    const V v = between(d, c, ep.i, ep.j);
    const double r2 = dot(v, v);
    if (!(r2 > 0.0)) return;
    const bool excluded = ep.excluded != 0;
    if (!excluded && r2 >= geo.cutoff2) return;
    RealPair p{};
    p.i = ep.i;
    p.j = ep.j;
    v.store(p.d);
    const auto& a = d.atoms[ep.i];
    const auto& b = d.atoms[ep.j];
    const auto pen = radial_pair(p, r2, a, b, geo, excluded, ep.pen_w);
    add_summary(d.summary, a, b, p, pen);
    add_pair_field(p, d.q, &d.mu[0][0], true, d.fields, d.fields + c.n);
    EwaldVirial unused{};
    pair_derivatives(p, d.atoms, d.q, d.mu, d.total, true, d.deriv, unused);
}

// ---------------------------------------------------------------------------
// 5. Intramolecular Bonded, Exclusion, and 1-4 / 1-5+ Non-Bonded Kernels
//    (Mirrors intra.rs::IntraParams::evaluate verbatim!)
// ---------------------------------------------------------------------------
template <bool ToFast>
__global__ void mol_intra_bonds(Data d, Config c, MolExtension m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m.n_bonds) {
        const MolBond b = m.bonds[idx];
        const V dv = trial_delta_bohr(d, c, b.i, b.j);
        const double r = sqrt(dot(dv, dv));
        if (!(r > 1e-12)) {
            atomicExch(&d.scratch->invalid, 1);
            return;
        }
        const double beta = sqrt(b.k / (2.0 * b.de));
        const double e = exp(-beta * (r - b.r0));
        const double radial = 2.0 * b.de * beta * e * (1.0 - e) / r;
        add_pair_grad<ToFast>(d, b.i, b.j, dv * radial);
    }
    if (idx < m.n_cf_excl) {
        const MolCfExcl cf = m.cf_excl[idx];
        const V dv = trial_delta_bohr(d, c, cf.i, cf.j);
        const double r = sqrt(dot(dv, dv));
        if (r > 1e-12) {
            const double t = tanh((r - cf.r0) / c.bond_width);
            const double radial = -cf.p0 * cf.flux * (1.0 - t * t) / r;
            add_pair_grad<ToFast>(d, cf.i, cf.j, dv * radial);
        }
    }
    if (idx < m.n_ub) {
        const MolUB ub = m.ub[idx];
        const V dv = trial_delta_bohr(d, c, ub.i, ub.k);
        const double r = sqrt(dot(dv, dv));
        if (r > 1e-12) {
            const double dr = r - ub.r0;
            const double radial = m.ub_anharm > 0.0
                ? (ub.k_ub * dr / (sqrt(1.0 + m.ub_anharm * dr * dr) * r))
                : (ub.k_ub * dr / r);
            add_pair_grad<ToFast>(d, ub.i, ub.k, dv * radial);
        }
    }
}

template <bool ToFast>
__global__ void mol_intra_angles(Data d, Config c, MolExtension m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m.n_angles) {
        const MolAngle a = m.angles[idx];
        const V u = trial_delta_bohr(d, c, a.i, a.j);
        const V v = trial_delta_bohr(d, c, a.k, a.j);
        const double ru = sqrt(dot(u, u)), rv = sqrt(dot(v, v));
        const double cs = dot(u, v) / (ru * rv);
        double de_dc;
        if (a.linear) {
            if (c.angle_anharm > 0.0) {
                const double w = fmax(0.0, 2.0 * (1.0 + cs));
                de_dc = a.k_theta / sqrt(1.0 + c.angle_anharm * w);
            } else {
                de_dc = a.k_theta;
            }
        } else {
            if (c.angle_anharm > 0.0) {
                const double dc = cs - a.cos0;
                const double u2 = (dc * dc) / (a.sin0 * a.sin0);
                de_dc = (a.k_theta / (a.sin0 * a.sin0)) * dc / sqrt(1.0 + c.angle_anharm * u2);
            } else {
                de_dc = (a.k_theta / (a.sin0 * a.sin0)) * (cs - a.cos0);
            }
        }
        const double inv_rurv = 1.0 / (ru * rv);
        const V gi = (v * inv_rurv - u * (cs / (ru * ru))) * de_dc;
        const V gk = (u * inv_rurv - v * (cs / (rv * rv))) * de_dc;
        add_grad<ToFast>(d, a.i, gi);
        add_grad<ToFast>(d, a.k, gk);
        add_grad<ToFast>(d, a.j, (gi + gk) * -1.0);
    }
    if (idx < m.n_sb) {
        const MolSB sb = m.sb[idx];
        const V u = trial_delta_bohr(d, c, sb.i, sb.j);
        const V v = trial_delta_bohr(d, c, sb.k, sb.j);
        const double ru = sqrt(dot(u, u)), rv = sqrt(dot(v, v));
        const double cs = dot(u, v) / (ru * rv);
        const double sr = (ru - sb.r_ij0) + (rv - sb.r_kj0);
        const double dth = -(cs - sb.cos0) / sb.sin0;
        const double g_rad = sb.k_sb * dth;
        const double de_dc = -sb.k_sb * sr / sb.sin0;
        const double inv_rurv = 1.0 / (ru * rv);
        const V gi = u * (g_rad / ru) + (v * inv_rurv - u * (cs / (ru * ru))) * de_dc;
        const V gk = v * (g_rad / rv) + (u * inv_rurv - v * (cs / (rv * rv))) * de_dc;
        add_grad<ToFast>(d, sb.i, gi);
        add_grad<ToFast>(d, sb.k, gk);
        add_grad<ToFast>(d, sb.j, (gi + gk) * -1.0);
    }
    if (idx < m.n_af_excl) {
        const MolAfExcl af = m.af_excl[idx];
        const V u = trial_delta_bohr(d, c, af.i, af.j);
        const V v = trial_delta_bohr(d, c, af.k, af.j);
        const double ru = sqrt(dot(u, u)), rv = sqrt(dot(v, v));
        const double cs = fmin(1.0, fmax(-1.0, dot(u, v) / (ru * rv)));
        const double t = tanh(-(cs - af.cos0) / (c.angle_width * af.sin0));
        const double de_dc = af.p0_sum * (af.flux / af.sin0) * (1.0 - t * t);
        const double inv_rurv = 1.0 / (ru * rv);
        const V gi = (v * inv_rurv - u * (cs / (ru * ru))) * de_dc;
        const V gk = (u * inv_rurv - v * (cs / (rv * rv))) * de_dc;
        add_grad<ToFast>(d, af.i, gi);
        add_grad<ToFast>(d, af.k, gk);
        add_grad<ToFast>(d, af.j, (gi + gk) * -1.0);
    }
}

template <bool ToFast>
__global__ void mol_intra_torsions(Data d, Config c, MolExtension m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m.n_torsions) {
        const MolTorsion t = m.torsions[idx];
        const V b1 = trial_delta_bohr(d, c, t.j, t.i);
        const V b2 = trial_delta_bohr(d, c, t.k, t.j);
        const V b3 = trial_delta_bohr(d, c, t.l, t.k);
        const V mv = cross3(b1, b2);
        const V nv = cross3(b2, b3);
        const double m2 = dot(mv, mv), n2 = dot(nv, nv), b22 = dot(b2, b2);
        const double tiny = 1.0e-18 * b22 * b22;
        if (m2 > tiny * fmax(dot(b1, b1), 1.0) && n2 > tiny * fmax(dot(b3, b3), 1.0)) {
            const double b2n = sqrt(b22);
            const double phi = atan2(b2n * dot(b1, nv), dot(mv, nv));
            const double nf = double(t.n);
            const double de_dphi = -0.5 * t.v * t.sign * nf * sin(nf * phi);
            const V gi = mv * (-b2n / m2);
            const V gl = nv * (b2n / n2);
            const double s1 = dot(b1, b2) / b22, s3 = dot(b3, b2) / b22;
            const V gj = gi * -(1.0 + s1) + gl * s3;
            const V gk = gi * s1 - gl * (1.0 + s3);
            add_grad<ToFast>(d, t.i, gi * de_dphi);
            add_grad<ToFast>(d, t.j, gj * de_dphi);
            add_grad<ToFast>(d, t.k, gk * de_dphi);
            add_grad<ToFast>(d, t.l, gl * de_dphi);
        }
    }
    if (idx < m.n_impropers) {
        const MolImproper t = m.impropers[idx];
        const int atoms[3] = {t.a, t.b, t.c};
        V u[3];
        double len[3];
        for (int k = 0; k < 3; ++k) {
            const V dv = trial_delta_bohr(d, c, atoms[k], t.centre);
            len[k] = sqrt(dot(dv, dv));
            u[k] = dv * (1.0 / len[k]);
        }
        const double s = dot(cross3(u[0], u[1]), u[2]);
        constexpr double wag_s0 = 0.35;
        const double tw = tanh(s / wag_s0);
        const double de_ds = t.k * s + t.wag_k * wag_s0 * tw * (1.0 - tw * tw);
        const V ds_du[3] = {cross3(u[1], u[2]), cross3(u[2], u[0]), cross3(u[0], u[1])};
        for (int k = 0; k < 3; ++k) {
            const V g = project(ds_du[k], u[k]) * (de_ds / len[k]);
            add_pair_grad<ToFast>(d, atoms[k], t.centre, g);
        }
    }
}

// Un-tapered Slater XR + Tang-Toennies C6/C8 dispersion radial derivative matching pairwise::pair_energy.
__device__ inline double intra_nb_radial(const Site& a, const Site& b, Config c, double r) {
    const double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
    const double inv_r6 = inv_r2 * inv_r2 * inv_r2, inv_r8 = inv_r6 * inv_r2;
    const double width = sqrt(a.slater * b.slater);
    const double x = width * r;
    const double c6_pair = a.sqrt_c6 * b.sqrt_c6;
    const double c6 = c.s6 * c6_pair;
    const double c8 = c.s8 * 3.0 * c6_pair * a.sqrt_q * b.sqrt_q;
    if (x > 44.0) return 6.0 * c6 * inv_r6 * inv_r + 8.0 * c8 * inv_r8 * inv_r;
    const double ex = exp(-x);
    double term = 1.0, prefix = 1.0, p6 = 0.0, t6 = 0.0, t7 = 0.0;
#pragma unroll
    for (int k = 1; k <= 8; ++k) {
        term *= x / double(k);
        prefix += term;
        if (k == 6) { t6 = term; p6 = prefix; }
        if (k == 7) t7 = term;
    }
    const double t8 = term;
    const double df6 = ex * t6, df8 = ex * t8;
    double f6, f8;
    if (x < 2.0) {
        double tail = 0.0, k = 8.0;
        do {
            term *= x / ++k;
            tail += term;
        } while (term > tail * 1e-17);
        f6 = ex * (t7 + t8 + tail);
        f8 = ex * tail;
    } else {
        f6 = 1.0 - ex * p6;
        f8 = 1.0 - ex * prefix;
    }
    const double ds_dx = -(x / 3.0) * (1.0 + x) * ex;
    double radial = (a.rep * b.rep) * ds_dx * width;
    radial -= (df6 * width - 6.0 * f6 * inv_r) * c6 * inv_r6
            + (df8 * width - 8.0 * f8 * inv_r) * c8 * inv_r8;
    return radial;
}

template <bool ToFast>
__global__ void mol_intra_pairs(Data d, Config c, MolExtension m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m.n_es_excl) {
        const MolWeightedPair p = m.es_excl[idx];
        const V dv = trial_delta_bohr(d, c, p.i, p.j);
        const double r = sqrt(dot(dv, dv));
        if (r > 1e-12) {
            const Site& a = d.sites[p.i];
            const Site& b = d.sites[p.j];
            double val[3], dval[3];
            slater_values(a.slater, b.slater, r, 1.0 / r, val, dval);
            const double scale = -p.weight * a.ref * b.ref * dval[0] / r;
            add_pair_grad<ToFast>(d, p.i, p.j, dv * scale);
        }
    }
    if (idx < m.n_nb) {
        const MolWeightedPair p = m.nb_pairs[idx];
        const V dv = trial_delta_bohr(d, c, p.i, p.j);
        const double r = sqrt(dot(dv, dv));
        if (r > 1e-12) {
            const double rad = intra_nb_radial(d.sites[p.i], d.sites[p.j], c, r);
            add_pair_grad<ToFast>(d, p.i, p.j, dv * (p.weight * rad / r));
        }
    }
    if (idx < m.n_hb && m.intra_hb_amp > 0.0) {
        const MolPair p = m.hb_pairs[idx];
        const Site& a = d.sites[p.i];
        const Site& b = d.sites[p.j];
        if (a.kind * b.kind == -1) {
            const double amp = m.intra_hb_amp * a.ct * b.ct;
            if (amp != 0.0) {
                const V dv = trial_delta_bohr(d, c, p.i, p.j);
                const double r = sqrt(dot(dv, dv));
                if (r > 1e-12) {
                    const double width = sqrt(a.slater * b.slater);
                    const double dx = (width * r - m.intra_hb_x0) / m.intra_hb_sigma;
                    const double e_hb = -amp * exp(-0.5 * dx * dx);
                    const double de_dr = -e_hb * (dx / m.intra_hb_sigma) * width;
                    add_pair_grad<ToFast>(d, p.i, p.j, dv * (de_dr / r));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. General r-RESPA Helpers & Optional GPU SHAKE/RATTLE X-H Constraints
// ---------------------------------------------------------------------------
__global__ void mol_respa_init(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n) return;
    auto a = d.state[i];
    if (d.sites[i].fixed) {
        a.v = {};
    } else {
        a.v = a.v + a.f * (0.5 * c.dt / d.sites[i].mass);
    }
    d.trial[i] = a;
}

__global__ void mol_zero_fast(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.n) d.fast[i] = {};
}

template <bool Bath>
__global__ void mol_respa_kick_drift(Data d, Config c, int k, bool is_end) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n || d.sites[i].fixed) return;
    auto a = d.trial[i];
    const double m = d.sites[i].mass;
    const double dt = c.dt / c.inner_steps;
    const double scale = ((k == 0 || is_end) ? 0.5 * (dt - c.dt) : dt) * c.force_scale;
    a.v = a.v + d.fast[i] * (scale / m);
    if (!is_end) {
        if constexpr (Bath) {
            a.r = a.r + a.v * (0.5 * dt);
            curandStatePhilox4_32_10_t rng;
            curand_init(c.seed, i, 8 * (d.status->step * c.inner_steps + k), &rng);
            const auto xy = curand_normal2_double(&rng), zw = curand_normal2_double(&rng);
            a.v = a.v * c.decay + V{xy.x, xy.y, zw.x} * (c.noise / sqrt(m));
            a.r = a.r + a.v * (0.5 * dt);
        } else {
            a.r = a.r + a.v * dt;
        }
    }
    d.trial[i] = a;
}

__global__ void mol_add_fast(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.n) d.fast[i].add(d.deriv[i].gradient);
}

// Independent-cluster GPU SHAKE for X-H bond constraints (1 thread per heavy atom with 1..4 H's).
// Runs after position drift (trial.r vs state.r, in Angstrom) and updates both trial.r and trial.v.
__global__ void mol_shake(Data d, Config c, MolExtension m, double dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m.n_xh) return;
    const MolXhCluster cl = m.xh_clusters[idx];
    const int hc = cl.heavy;
    const double inv_mh = d.sites[hc].fixed ? 0.0 : (1.0 / d.sites[hc].mass);
    V rh_old = d.state[hc].r;
    V rh = d.trial[hc].r;
    V r_old[4], r_cur[4], d_old[4];
    double inv_m[4], r02[4];
    const V box_a = c.box * (1.0 / c.ang_to_bohr);
    for (int k = 0; k < cl.n_h; ++k) {
        const int hi = cl.h[k];
        inv_m[k] = d.sites[hi].fixed ? 0.0 : (1.0 / d.sites[hi].mass);
        r_old[k] = d.state[hi].r;
        r_cur[k] = d.trial[hi].r;
        d_old[k] = image(r_old[k] - rh_old, box_a);
        r02[k] = cl.r0[k] * cl.r0[k];
    }
    for (int it = 0; it < 24; ++it) {
        bool done = true;
        for (int k = 0; k < cl.n_h; ++k) {
            const V dv = image(r_cur[k] - rh, box_a);
            const double diff = r02[k] - dot(dv, dv);
            if (fabs(diff) <= 1.0e-12 * r02[k]) continue;
            done = false;
            const double denom = 2.0 * (inv_mh + inv_m[k]) * dot(dv, d_old[k]);
            if (fabs(denom) < 1e-18) continue;
            const double g = diff / denom;
            r_cur[k] = r_cur[k] + d_old[k] * (g * inv_m[k]);
            rh = rh - d_old[k] * (g * inv_mh);
        }
        if (done) break;
    }
    const double inv_dt = 1.0 / dt;
    if (inv_mh > 0.0) {
        const V dr = rh - d.trial[hc].r;
        d.trial[hc].r = rh;
        d.trial[hc].v = d.trial[hc].v + dr * inv_dt;
    }
    for (int k = 0; k < cl.n_h; ++k) {
        const int hi = cl.h[k];
        if (inv_m[k] > 0.0) {
            const V dr = r_cur[k] - d.trial[hi].r;
            d.trial[hi].r = r_cur[k];
            d.trial[hi].v = d.trial[hi].v + dr * inv_dt;
        }
    }
}

// Independent-cluster GPU RATTLE velocity projection after commit half-kick.
__global__ void mol_rattle(Data d, Config c, MolExtension m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m.n_xh || d.status->error) return;
    const MolXhCluster cl = m.xh_clusters[idx];
    const int hc = cl.heavy;
    const double inv_mh = d.sites[hc].fixed ? 0.0 : (1.0 / d.sites[hc].mass);
    const V rh = d.state[hc].r;
    V vh = d.state[hc].v;
    V dv_r[4], v_cur[4];
    double inv_m[4], r2[4];
    const V box_a = c.box * (1.0 / c.ang_to_bohr);
    for (int k = 0; k < cl.n_h; ++k) {
        const int hi = cl.h[k];
        inv_m[k] = d.sites[hi].fixed ? 0.0 : (1.0 / d.sites[hi].mass);
        dv_r[k] = image(d.state[hi].r - rh, box_a);
        r2[k] = dot(dv_r[k], dv_r[k]);
        v_cur[k] = d.state[hi].v;
    }
    for (int it = 0; it < 24; ++it) {
        bool done = true;
        for (int k = 0; k < cl.n_h; ++k) {
            const double rv = dot(v_cur[k] - vh, dv_r[k]);
            if (fabs(rv) <= 1.0e-12 * r2[k]) continue;
            done = false;
            const double denom = (inv_mh + inv_m[k]) * r2[k];
            if (denom < 1e-18) continue;
            const double g = -rv / denom;
            v_cur[k] = v_cur[k] + dv_r[k] * (g * inv_m[k]);
            vh = vh - dv_r[k] * (g * inv_mh);
        }
        if (done) break;
    }
    if (inv_mh > 0.0) d.state[hc].v = vh;
    for (int k = 0; k < cl.n_h; ++k) {
        if (inv_m[k] > 0.0) d.state[cl.h[k]].v = v_cur[k];
    }
}

// ---------------------------------------------------------------------------
// 7. GPU-Resident SC-XL-BOMD Corrector (damped Jacobi on potentials & dipoles)
// ---------------------------------------------------------------------------
__global__ void init_diag_a_zero(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.n) d.diag_a[i] = 1.0;
}

__global__ void init_diag_a_cov(Data d, MolExtension m) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= m.n_cov) return;
    const CovEdge e = m.cov_edges[b];
    double val[3], dval[3];
    slater_values(d.sites[e.i].slater, d.sites[e.j].slater, e.r0, 1.0 / e.r0, val, dval);
    const double j_ij = val[0];
    const double di = fmax(0.05, d.sites[e.i].eta - j_ij);
    const double dj = fmax(0.05, d.sites[e.j].eta - j_ij);
    atomicAdd(&d.diag_a[e.i], di * e.sigma);
    atomicAdd(&d.diag_a[e.j], dj * e.sigma);
}

__global__ void init_diag_a_water(Data d, Config c) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c.waters) return;
    const Water w = d.water[idx];
    for (int k = 0; k < 2; ++k) {
        const int h = w.h[k];
        double val[3], dval[3];
        slater_values(d.sites[h].slater, d.sites[w.o].slater, w.b[k].r0, 1.0 / w.b[k].r0, val, dval);
        const double j_ij = val[0];
        atomicAdd(&d.diag_a[h], fmax(0.05, d.sites[h].eta - j_ij) * w.b[k].sigma);
        atomicAdd(&d.diag_a[w.o], fmax(0.05, d.sites[w.o].eta - j_ij) * w.b[k].sigma);
    }
}

// Fused SC-XL relaxation + scratch reset for one GPU corrector pass.
// Reads electrostatic fields from d (leaving d.deriv untouched; corrector writes to corr_deriv).
__global__ void xl_relax_step(Data d, Config c, EwaldDerivatives* corr_deriv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n) return;
    const auto& p = d.sites[i];
    const auto& s = d.summary[i];
    double field_phi = d.fields[i];
    double field_mu[3] = {d.fields[c.n + 3 * i], d.fields[c.n + 3 * i + 1], d.fields[c.n + 3 * i + 2]};
    if (d.mesh_fields) {
        field_phi += d.mesh_fields[i];
        for (int a = 0; a < 3; ++a) field_mu[a] += d.mesh_fields[c.n + 3 * i + a];
    }
    const double self_q = 1.1283791670955125739 * c.kappa;
    const double self_mu = (2.0 / 3.0) * self_q * c.kappa * c.kappa;
    const double chi = p.chi + s.core_phi + s.quad_phi + s.dipole_phi;
    double pot = chi + field_phi + (p.eta - self_q) * d.q[i];
    V e_tot = c.field;
    if (c.slab_axis >= 0) {
        double rb[3];
        (d.trial[i].r * c.ang_to_bohr).store(rb);
        const double se = c.slab_alpha * d.scratch->moment;
        pot += se * rb[c.slab_axis];
        if (c.slab_axis == 0) e_tot.x -= se;
        else if (c.slab_axis == 1) e_tot.y -= se;
        else e_tot.z -= se;
    }
    const V ext = load(s.dipole_field) + load(d.atoms[i].permanent) * self_mu + e_tot;
    const V g_mu = load(field_mu) + load(d.mu[i]) * (1.0 / p.alpha - self_mu) - ext;

    // Damped Jacobi step on (corr.a, corr.mu) with bond-screened diagonal preconditioner
    const double omega_a = 0.85 / d.diag_a[i];
    const double a_new = d.corr[i].a + omega_a * (pot - trial_potential(d, i));
    const V mu_new = d.corr[i].mu - g_mu * (0.85 * p.alpha);
    d.corr[i] = {a_new, mu_new};
    mu_new.store(d.mu[i]);
    (load(d.atoms[i].permanent) + mu_new).store(d.total[i]);

    // Reset electrostatic accumulators for next pass (leaving d.deriv intact!)
    d.summary[i] = {};
    corr_deriv[i] = {};
    d.fields[i] = 0.0;
    d.fields[c.n + 3 * i] = 0.0;
    d.fields[c.n + 3 * i + 1] = 0.0;
    d.fields[c.n + 3 * i + 2] = 0.0;
}

// Recompute split transfers on cached edges (CT edges, and water covalent edges when !mol_active).
__global__ void recompute_ct_split(Data d, Config c) {
    const int i = blockIdx.x;
    if (d.sites[i].kind != 1) return;
    const int start = d.rows[i].send;
    const int end = d.rows[i + 1].send;
    for (int k = start + threadIdx.x; k < end; k += blockDim.x) {
        const auto& e = d.edges[k];
        d.split[k] = e.sigma != 0.0 ? transfer(d, i, e) : 0.0;
    }
}

}  // namespace water_md
