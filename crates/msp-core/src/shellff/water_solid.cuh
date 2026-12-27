#pragma once
// GPU-resident terms for bond-free solid sites (`shellff-solid-overlay-1`) and the
// Yeh-Berkowitz slab correction. Mirrors `CompiledSolidOverlay::eval_pbc` and the slab
// branch of `eval_model_pbc_with_dynamics` in atomic units. The overlay neighbor list uses
// the minimum image only. The host enforces every diagonal cell length > 2 * (cutoff + skin).
#include "water_forces.cuh"

namespace water_md {

constexpr int overlay_radial = 12;
constexpr int overlay_angular = 6;

// Layouts shared with water_md.rs.
struct OverlayPair {
    double a, inv_rho, c6, r0_6, morse_d, morse_beta, morse_r0, r_on, r_cut, radial_alpha;
    double coeffs[overlay_radial];
    int n_radial, active, replace_base, pad;
};
struct OverlaySw3 {
    double lambda, cos0, gamma1, rcut1, gamma2, rcut2;
    double ang[overlay_angular];
    int n_ang, active;
};
struct OverlayEmbed {
    double c1, c2, c3, d1, d2, d3, c12, eps;
    int has_ch1, active;
};
struct OverlayDensity {
    double weight, gamma, rcut;
    int channel, active;
};
struct Range {
    int start, count;
};
struct Extension {
    double cutoff;      // largest overlay cutoff (bohr), 0 without an overlay
    double sw3_cutoff;  // largest 3-body SW cutoff (bohr), 0 without sw3
    int kinds;          // overlay kinds, 0 without an overlay
    int has_pairs, has_sw3, has_eam, capacity;
    int n_sw3_terms, n_densities, pad;
    const int* atom_kind;  // n entries, -1 = not in the overlay
    const OverlayPair* pairs;        // kinds^2
    const Range* sw3_ranges;         // kinds^3
    const OverlaySw3* sw3_terms;
    const OverlayEmbed* embed;       // kinds
    const Range* density_ranges;     // kinds^2
    const OverlayDensity* densities;
};
static_assert(sizeof(OverlayPair) == 192 && sizeof(OverlaySw3) == 104 && sizeof(OverlayEmbed) == 72);
static_assert(sizeof(OverlayDensity) == 32 && sizeof(Extension) == 104);

template <typename Real>
__device__ inline void taper_t(Real r, Real on, Real off, Real& s, Real& ds) {
    s = Real(1);
    ds = Real(0);
    if (r <= on) return;
    if (r >= off) {
        s = Real(0);
        return;
    }
    const Real inv_w = Real(1) / (off - on), t = (r - on) * inv_w, u = Real(1) - t;
    s = u * u * u * (Real(1) + Real(3) * t + Real(6) * t * t);
    ds = Real(-30) * t * t * u * u * inv_w;
}

__device__ inline void taper(double r, double on, double off, double& s, double& ds) {
    taper_t<double>(r, on, off, s, ds);
}

// eval_solid_pair: damped Buckingham + shifted Morse (tapered) + Chebyshev radial basis.
// Templated on Real (float in mixed mode for 64x Ada ALU throughput, double in FP64 mode).
template <typename Real>
__device__ inline void solid_pair_t(const OverlayPair& p, Real r, Real& e, Real& de) {
    e = de = Real(0);
    const Real rc = Real(p.r_cut);
    if (!p.active || r >= rc || r < Real(1e-6)) return;
    Real raw = Real(0), draw = Real(0);
    if (p.a != 0) {
        const Real a = Real(p.a), ir = Real(p.inv_rho);
        const Real ex = exp(-r * ir);
        raw += a * ex;
        draw -= a * ir * ex;
    }
    if (p.c6 != 0) {
        const Real c6 = Real(p.c6), r06 = Real(p.r0_6);
        const Real r2 = r * r, r4 = r2 * r2, inv = Real(1) / (r4 * r2 + r06);
        raw -= c6 * inv;
        draw += Real(6) * c6 * r4 * r * inv * inv;
    }
    if (p.morse_d != 0) {
        const Real md = Real(p.morse_d), mb = Real(p.morse_beta), mr0 = Real(p.morse_r0);
        const Real em = exp(-mb * (r - mr0)), u = Real(1) - em;
        raw += md * (u * u - Real(1));
        draw += Real(2) * md * mb * em * u;
    }
    Real s, ds;
    taper_t<Real>(r, Real(p.r_on), rc, s, ds);
    e = s * raw;
    de = ds * raw + s * draw;
    if (p.n_radial > 0) {
        const Real inv_rc = Real(1) / rc, u = r * inv_rc, om = Real(1) - u;
        const Real w = om * om * om, dw = Real(-3) * om * om * inv_rc;
        const Real alpha = Real(p.radial_alpha);
        const Real e0 = exp(-alpha), inv_d0 = Real(1) / (Real(1) - e0), eu = exp(-alpha * u);
        const Real xi = Real(2) * (eu - e0) * inv_d0 - Real(1);
        const Real dxi = Real(-2) * alpha * eu * inv_d0 * inv_rc;
        Real t2 = Real(1), dt2 = Real(0), sv = Real(p.coeffs[0]), ds_dxi = Real(0);
        if (p.n_radial > 1) {
            Real t1 = xi, dt1 = Real(1);
            sv += Real(p.coeffs[1]) * t1;
            ds_dxi += Real(p.coeffs[1]);
            for (int m = 2; m < p.n_radial; ++m) {
                const Real tm = Real(2) * xi * t1 - t2, dtm = Real(2) * t1 + Real(2) * xi * dt1 - dt2;
                const Real cm = Real(p.coeffs[m]);
                sv += cm * tm;
                ds_dxi += cm * dtm;
                t2 = t1;
                dt2 = dt1;
                t1 = tm;
                dt1 = dtm;
            }
        }
        e += w * sv;
        de += dw * sv + w * dxi * ds_dxi;
    }
}

template <typename Real>
__device__ inline void sw_cutoff_t(Real r, Real gamma, Real rcut, Real& g, Real& dg) {
    g = dg = Real(0);
    const Real dr = r - rcut;
    if (dr >= Real(-1e-6)) return;
    const Real inv = Real(1) / dr, arg = gamma * inv;
    if (arg < Real(-80)) return;
    g = exp(arg);
    dg = -g * gamma * inv * inv;
}

__device__ inline void sw_cutoff(double r, double gamma, double rcut, double& g, double& dg) {
    sw_cutoff_t<double>(r, gamma, rcut, g, dg);
}

// Rebuilt with the main lists. Rows hold every overlay atom within cutoff + skin
// (minimum image, any fragment). Pair terms skip the home fragment at evaluation.
__global__ void overlay_list(Data d, Config c, Extension x, int* list, int* degree) {
    if (!d.scratch->rebuild) return;
    const int i = blockIdx.x, lane = threadIdx.x;
    if (x.atom_kind[i] < 0) {
        if (!lane) degree[i] = 0;
        return;
    }
    const V ri = d.positions[i].r;
    const double cut = x.cutoff + buffer_skin, cut2 = cut * cut;
    const unsigned lower = (1u << lane) - 1;
    int count = 0;
    for (int base = 0; base < c.n; base += 32) {
        const int j = base + lane;
        bool take = false;
        if (j < c.n && j != i && x.atom_kind[j] >= 0) {
            const V dr = image(d.positions[j].r - ri, c.box);
            take = dot(dr, dr) < cut2;
        }
        const unsigned mask = __ballot_sync(0xffffffff, take);
        if (take) {
            const int slot = count + __popc(mask & lower);
            if (slot < x.capacity) list[i * x.capacity + slot] = j;
        }
        count += __popc(mask);
    }
    if (!lane) {
        if (count > x.capacity) atomicExch(&d.scratch->invalid, 2);
        degree[i] = min(count, x.capacity);
    }
}

// Pure-FP32 base short-range (Slater exchange + Tang-Toennies D3 dispersion + quintic taper)
// for `replace_base` subtraction in Mixed=true mode: zero virial, zero FP64 fallback, zero register spill.
__device__ inline void base_short_pair_f(const Site& a, const Site& b, const Geometry& geo, float r,
                                         float& eb, float& deb) {
    const float width = sqrtf(float(a.slater * b.slater));
    const float x = width * r;
    const float e = expf(-x);
    float f6 = 1.0f, f8 = 1.0f, df6 = 0.0f, df8 = 0.0f;
    if (x < 80.0f) {
        float term = 1.0f, prefix = 1.0f, p6 = 0.0f, t6 = 0.0f, t7 = 0.0f;
#pragma unroll
        for (int k = 1; k <= 8; ++k) {
            term *= x * (1.0f / float(k));
            prefix += term;
            if (k == 6) { t6 = term; p6 = prefix; }
            if (k == 7) t7 = term;
        }
        const float t8 = term;
        df6 = e * t6;
        df8 = e * t8;
        if (x < 6.0f) {
            float tail = 0.0f, k = 8.0f;
            do {
                term *= x / ++k;
                tail += term;
            } while (term > tail * 1e-7f);
            f6 = e * (t7 + t8 + tail);
            f8 = e * tail;
        } else {
            f6 = 1.0f - e * p6;
            f8 = 1.0f - e * prefix;
        }
    }
    float sw = 1.0f, dsw = 0.0f;
    const float sw_on = float(geo.switch_on), cut = float(geo.cutoff);
    if (r > sw_on) {
        const float inv_w = 1.0f / (cut - sw_on);
        const float t = (r - sw_on) * inv_w, u = 1.0f - t;
        sw = u * u * u * (1.0f + 3.0f * t + 6.0f * t * t);
        dsw = -30.0f * t * t * u * u * inv_w;
    }
    float ex = 0.0f, dex = 0.0f, ed = 0.0f, ded = 0.0f;
    if (x < 42.0f) {
        const float amp = float(a.rep * b.rep);
        ex = amp * (1.0f + x + x * x * (1.0f / 3.0f)) * e;
        dex = -amp * (x * (1.0f / 3.0f)) * (1.0f + x) * e * width;
    }
    const float c6 = float(a.sqrt_c6 * b.sqrt_c6);
    if (c6 > 0.0f) {
        const float inv_r = 1.0f / r;
        const float c8 = 3.0f * c6 * float(a.sqrt_q * b.sqrt_q);
        const float inv_r2 = inv_r * inv_r;
        const float inv_r6 = inv_r2 * inv_r2 * inv_r2;
        const float inv_r8 = inv_r6 * inv_r2;
        const float s6 = float(geo.s6), s8 = float(geo.s8);
        ed = -(s6 * f6 * c6 * inv_r6 + s8 * f8 * c8 * inv_r8);
        ded = -(s6 * c6 * inv_r6 * (df6 * width - 6.0f * f6 * inv_r)
              + s8 * c8 * inv_r8 * (df8 * width - 8.0f * f8 * inv_r));
    }
    eb = (ex + ed) * sw;
    deb = (dex + ded) * sw + (ex + ed) * dsw;
}

// EAM pass 1: embedding derivatives dF/drho for both channels.
template <bool Mixed>
__global__ void overlay_density(Data d, Config c, Extension x, const int* list, const int* degree, double2* fp) {
    using Real = std::conditional_t<Mixed, float, double>;
    const int i = blockIdx.x, lane = threadIdx.x;
    const int ki = x.atom_kind[i];
    if (ki < 0 || !x.embed[ki].active) {
        if (!lane) fp[i] = {0, 0};
        return;
    }
    const V ri = d.positions[i].r;
    double rho0 = 0, rho1 = 0;
    for (int k = lane; k < degree[i]; k += 32) {
        const int j = list[i * x.capacity + k];
        const V v = image(d.positions[j].r - ri, c.box);
        const Real r = Mixed ? Real(sqrtf(float(dot(v, v)))) : Real(sqrt(dot(v, v)));
        const Range rg = x.density_ranges[ki * x.kinds + x.atom_kind[j]];
        for (int t = rg.start; t < rg.start + rg.count; ++t) {
            const auto& dn = x.densities[t];
            if (!dn.active || r >= Real(dn.rcut)) continue;
            Real g, dg;
            sw_cutoff_t<Real>(r, Real(dn.gamma), Real(dn.rcut), g, dg);
            (dn.channel ? rho1 : rho0) += dn.weight * double(g);
        }
    }
    rho0 = reduce(rho0);
    rho1 = reduce(rho1);
    if (lane) return;
    const auto& e = x.embed[ki];
    const double s0 = sqrt(rho0 + e.eps * e.eps);
    double df0 = 0.5 * e.c1 / s0 + e.c2 + 2 * e.c3 * rho0, df1 = 0;
    if (e.has_ch1) {
        const double s1 = sqrt(rho1 + e.eps * e.eps);
        df0 += e.c12 * rho1;
        df1 = 0.5 * e.d1 / s1 + e.d2 + 2 * e.d3 * rho1 + e.c12 * rho0;
    }
    fp[i] = {df0, df1};
}

template <bool Mixed>
__device__ inline double density_slope_t(const Extension& x, int a, int b, double r, double2 f) {
    using Real = std::conditional_t<Mixed, float, double>;
    const Range rg = x.density_ranges[a * x.kinds + b];
    double s = 0;
    for (int t = rg.start; t < rg.start + rg.count; ++t) {
        const auto& dn = x.densities[t];
        if (!dn.active || r >= dn.rcut) continue;
        const double w = dn.channel ? f.y : f.x;
        if (w == 0) continue;
        Real g, dg;
        sw_cutoff_t<Real>(Real(r), Real(dn.gamma), Real(dn.rcut), g, dg);
        s += w * dn.weight * double(dg);
    }
    return s;
}

constexpr int sw3_shared_cap = 96;

// Pair overrides and EAM are gathered per atom (each row is complete). The
// three-body terms of centre i pre-filter neighbors inside sw3_cutoff into shared
// memory during the pair loop (cutting O(N_pair^2) ~11,000 triplets to ~66!).
// Compile-time Mixed specialization eliminates register spilling and uses FP32
// radial/base-subtraction/SW3 math (64x Ada ALU throughput) with FP64 force accumulation.
template <bool Mixed>
__global__ void overlay_forces(Data d, Config c, Extension x, Geometry disp, const int* list, const int* degree,
                               const double2* fp) {
    using Real = std::conditional_t<Mixed, float, double>;
    const int i = blockIdx.x, lane = threadIdx.x;
    const int ki = x.atom_kind[i];
    if (ki < 0) return;
    __shared__ int sw3_idx[sw3_shared_cap];
    __shared__ int sw3_kind[sw3_shared_cap];
    __shared__ Real sw3_ux[sw3_shared_cap], sw3_uy[sw3_shared_cap], sw3_uz[sw3_shared_cap];
    __shared__ Real sw3_r[sw3_shared_cap];
    __shared__ int sw3_n;
    if (x.has_sw3 && !lane) sw3_n = 0;
    __syncwarp();

    const V ri = d.positions[i].r;
    const int fi = d.positions[i].fragment;
    const int* row = list + i * x.capacity;
    const int count = degree[i];
    const double2 fpi = x.has_eam ? fp[i] : double2{0, 0};
    const double sw3_cut2 = x.sw3_cutoff * x.sw3_cutoff;
    V g{};
    for (int k = lane; k < count; k += 32) {
        const int j = row[k];
        const int kj = x.atom_kind[j];
        const V v = ri - d.positions[j].r;
        const V dlt = image(v, c.box);  // r_i - r_j
        const double r2 = dot(dlt, dlt);
        if (r2 < 1e-20) continue;
        const Real r = Mixed ? Real(sqrtf(float(r2))) : Real(sqrt(r2));
        const Real inv_r = Real(1) / r;
        if (x.has_sw3 && r2 < sw3_cut2) {
            const int slot = atomicAdd(&sw3_n, 1);
            if (slot < sw3_shared_cap) {
                sw3_idx[slot] = j;
                sw3_kind[slot] = kj;
                // v_ij = r_j - r_i = -dlt, unit vector u = -dlt / r
                sw3_ux[slot] = Real(-dlt.x) * inv_r;
                sw3_uy[slot] = Real(-dlt.y) * inv_r;
                sw3_uz[slot] = Real(-dlt.z) * inv_r;
                sw3_r[slot] = r;
            } else {
                atomicExch(&d.scratch->invalid, 2);
            }
        }
        double slope = 0;
        if (x.has_pairs && d.positions[j].fragment != fi) {
            const auto& p = x.pairs[ki * x.kinds + kj];
            if (p.active && r < Real(p.r_cut)) {
                Real e, de;
                solid_pair_t<Real>(p, r, e, de);
                if (p.replace_base && r < Real(c.rd)) {
                    if constexpr (Mixed) {
                        float eb, deb, s, ds;
                        base_short_pair_f(d.sites[i], d.sites[j], disp, r, eb, deb);
                        taper_t<float>(r, float(p.r_on), float(p.r_cut), s, ds);
                        de -= ds * eb + s * deb;
                    } else {
                        PairSum sr{};
                        const double dd[3] = {dlt.x, dlt.y, dlt.z};
                        evaluate_pair<double>(short_atom(d.sites[i]), short_atom(d.sites[j]), disp, dd, r2, false, sr);
                        const double eb = 2 * (sr.exchange + sr.dispersion);
                        const double deb = (sr.gradient[0] * dlt.x + sr.gradient[1] * dlt.y + sr.gradient[2] * dlt.z) * inv_r;
                        double s, ds;
                        taper(r, p.r_on, p.r_cut, s, ds);
                        de -= ds * eb + s * deb;
                    }
                }
                slope += double(de);
            }
        }
        if (x.has_eam)
            slope += density_slope_t<Mixed>(x, ki, kj, double(r), fpi) +
                     density_slope_t<Mixed>(x, kj, ki, double(r), fp[j]);
        g = g + dlt * (slope * double(inv_r));
    }
    if (x.has_sw3) {
        __syncwarp();
        const int m = min(sw3_n, sw3_shared_cap);
        const int pairs = m * (m - 1) / 2;
        for (int t = lane; t < pairs; t += 32) {
            const float fm = float(2 * m - 1);
            int a = int((fm - sqrtf(fmaxf(0.0f, fm * fm - 8.0f * float(t)))) * 0.5f);
            while (a > 0 && a * (2 * m - a - 1) / 2 > t) --a;
            while ((a + 1) * (2 * m - a - 2) / 2 <= t) ++a;
            const int b = t - a * (2 * m - a - 1) / 2 + a + 1;
            const Range rg = x.sw3_ranges[(ki * x.kinds + sw3_kind[a]) * x.kinds + sw3_kind[b]];
            if (!rg.count) continue;
            const Real r1 = sw3_r[a], r2 = sw3_r[b];
            const Real u1x = sw3_ux[a], u1y = sw3_uy[a], u1z = sw3_uz[a];
            const Real u2x = sw3_ux[b], u2y = sw3_uy[b], u2z = sw3_uz[b];
            const Real cs = fmin(Real(1), fmax(Real(-1), u1x * u2x + u1y * u2y + u1z * u2z));
            Real g1x = 0, g1y = 0, g1z = 0, g2x = 0, g2y = 0, g2z = 0;
            const Real inv_r1 = Real(1) / r1, inv_r2 = Real(1) / r2;
            for (int q = rg.start; q < rg.start + rg.count; ++q) {
                const auto& p = x.sw3_terms[q];
                if (!p.active || r1 >= Real(p.rcut1) || r2 >= Real(p.rcut2)) continue;
                Real ga, dga, gb, dgb;
                sw_cutoff_t<Real>(r1, Real(p.gamma1), Real(p.rcut1), ga, dga);
                sw_cutoff_t<Real>(r2, Real(p.gamma2), Real(p.rcut2), gb, dgb);
                if (ga == Real(0) || gb == Real(0)) continue;
                const Real dc = cs - Real(p.cos0);
                Real f = Real(p.lambda) * dc * dc, df = Real(2) * Real(p.lambda) * dc;
                if (p.n_ang > 0) {
                    Real pm2 = Real(1), pm1 = cs, dpm1 = Real(1);
                    f += Real(p.ang[0]) * pm1;
                    df += Real(p.ang[0]) * dpm1;
                    for (int l = 2; l <= p.n_ang; ++l) {
                        const Real pl = (Real(2 * l - 1) * cs * pm1 - Real(l - 1) * pm2) / Real(l);
                        const Real dpl = cs * dpm1 + Real(l) * pm1;
                        f += Real(p.ang[l - 1]) * pl;
                        df += Real(p.ang[l - 1]) * dpl;
                        pm2 = pm1;
                        pm1 = pl;
                        dpm1 = dpl;
                    }
                }
                const Real p1 = dga * gb * f, p2 = ga * dgb * f, pc = ga * gb * df;
                const Real c1 = pc * inv_r1, c2 = pc * inv_r2;
                g1x += u1x * p1 + (u2x - u1x * cs) * c1;
                g1y += u1y * p1 + (u2y - u1y * cs) * c1;
                g1z += u1z * p1 + (u2z - u1z * cs) * c1;
                g2x += u2x * p2 + (u1x - u2x * cs) * c2;
                g2y += u2y * p2 + (u1y - u2y * cs) * c2;
                g2z += u2z * p2 + (u1z - u2z * cs) * c2;
            }
            if (g1x * g1x + g1y * g1y + g1z * g1z + g2x * g2x + g2y * g2y + g2z * g2z == Real(0)) continue;
            const V g1{double(g1x), double(g1y), double(g1z)};
            const V g2{double(g2x), double(g2y), double(g2z)};
            g1.add(d.deriv[sw3_idx[a]].gradient);
            g2.add(d.deriv[sw3_idx[b]].gradient);
            g = g - g1 - g2;
        }
    }
    g = {reduce(g.x), reduce(g.y), reduce(g.z)};
    if (!lane) g.add(d.deriv[i].gradient);
}

// Total and fixed cell dipoles along the slab normal from the trial state:
// M = sum_i q_i z_i + sum_i mu_tot,i . n, M0 = sum_i q0_i z_i + sum_i mu_perm,i . n
// with z from the caller's continuous (unwrapped) coordinates, as on the CPU.
__global__ void slab_moment(Data d, Config c) {
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ typename Reduce::TempStorage temp;
    const int axis = c.slab_axis;
    double m = 0, m0 = 0;
    for (int i = threadIdx.x; i < c.n; i += 256) {
        double r[3];
        (d.trial[i].r * c.ang_to_bohr).store(r);
        const double z = r[axis];
        m += d.q[i] * z + d.total[i][axis];
        m0 += d.atoms[i].formal * z + d.atoms[i].permanent[axis];
    }
    m = Reduce(temp).Sum(m);
    __syncthreads();
    m0 = Reduce(temp).Sum(m0);
    if (!threadIdx.x) {
        d.scratch->moment = m;
        d.scratch->moment0 = m0;
    }
}

}  // namespace water_md
