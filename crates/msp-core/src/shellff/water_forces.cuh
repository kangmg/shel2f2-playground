#pragma once

// Fixed-topology ShellFF water and monatomic ions. Distances and gradients
// in this file are in atomic units. The MD state uses ASE units.
#include "pbc_short_pair.cuh"

namespace water_md {

struct V {
    double x, y, z;
    __device__ V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    __device__ V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    __device__ V operator*(double f) const { return {f * x, f * y, f * z}; }
    __device__ void store(double* p) const {
        p[0] = x;
        p[1] = y;
        p[2] = z;
    }
    __device__ void add(double* p) const {
        atomicAdd(p, x);
        atomicAdd(p + 1, y);
        atomicAdd(p + 2, z);
    }
};
__device__ inline V load(const double* p) {
    return {p[0], p[1], p[2]};
}
__device__ inline double dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ inline V project(V g, V u) {
    return g - u * dot(g, u);
}
__device__ inline V mul(const double m[3][3], V v) {
    return {dot(load(m[0]), v), dot(load(m[1]), v), dot(load(m[2]), v)};
}
// Both endpoints (including the Verlet reference) are wrapped into
// [0,L). One shift is sufficient, even for unwrapped MD trajectories.
__device__ inline double wrap_delta(double x, double L) {
    return fabs(x) > 0.5 * L ? x - copysign(L, x) : x;
}
__device__ inline V image(V d, V box) {
    return {wrap_delta(d.x, box.x), wrap_delta(d.y, box.y), wrap_delta(d.z, box.z)};
}

// Layout shared with water_md.rs. All coefficients come from the loaded model.
struct Config {
    V box, field;
    double dt, decay, noise, tolerance, xl, ang_to_bohr, force_scale;
    double r_on, r_off, hb_k, ion_amp, thole, kappa, rc, rd, s6, s8;
    double bond_width, angle_width, axis_eps, angle_anharm, slab_alpha, b2_ref;
    unsigned long long seed;
    int n, waters, mixed, capacity, inner_steps, water_predictor;
    int n_species, table_size, fast_reciprocal, slab_axis;
    int mol_active, corrector_steps;
};
struct Site {
    double mass, formal, core, slater, chi, eta, alpha, ct, bias;
    double rep, sqrt_c6, sqrt_q, mu, qz, qoo, ref, donor_r0;
    int fragment, kind, oxygen, species, fixed, mono_anion;
};
struct Bond {
    double sigma, flux, r0, angle_sign, k, de, r_eq, counter;
};
struct Water {
    int o, h[2], pad;
    Bond b[2];
    double sin0, cos0, flux, cross, angle_counter, bend, stretch;
};
struct BondState {
    V unit;
    double length, chi, dchi;
};
struct Aux {
    double a;
    V mu;
};
struct Particle {
    V r, v, f;
    double q;
};
struct Status {
    unsigned long long step;
    double last, maximum;
    int error, age;
};
struct Scratch {
    double r2, b2, moment, moment0;
    int invalid, rebuild;
};
struct Edge {
    int j;
    double sigma, dsigma, bias;
    V d;
};
struct alignas(16) Position {
    V r;
    int species, fragment;
};
// Per-atom inputs for the two right-hand sides of each sparse 3x3
// polarization block. Store the six independent quadrupole entries once.
struct Moments {
    float4 total_q, permanent_q0;
    float4 diag_xy;
    float2 xz_yz;
};
struct Offsets {
    int send, receive;
};
constexpr int ct_capacity = 128;
constexpr double buffer_skin = 1.5;

// Bins are at least half a search radius wide. Visit two bins on each
// side. Collapsing short axes avoids duplicate images in small cells.
struct Grid {
    int dims[3], size;
    int *counts, *starts, *ids;

    void configure(Config c) {
        const double width = 0.5 * (fmax(c.rc, c.rd) + buffer_skin) * (1.0 + 1e-12);
        const double box[] = {c.box.x, c.box.y, c.box.z};
        for (int a = 0; a < 3; ++a) {
            const int n = int(fmin(double(c.n), floor(box[a] / width)));
            dims[a] = n < 6 ? 1 : n;
        }
        // Bound scratch allocation even for a nearly empty large box.
        while (int64_t(dims[0]) * dims[1] * dims[2] > c.n) {
            int ax = dims[0] > dims[1] ? 0 : 1;
            if (dims[2] > dims[ax]) ax = 2;
            dims[ax] = dims[ax] >= 12 ? dims[ax] / 2 : 1;
        }
        size = dims[0] * dims[1] * dims[2];
        if (size == 1) size = 0;
    }

    __device__ int index(int x, int y, int z) const { return (x * dims[1] + y) * dims[2] + z; }
    __device__ int coordinate(const EwaldAtom& a, int axis) const {
        return min(dims[axis] - 1, int(a.fractional[axis] * dims[axis]));
    }
    __device__ int shifted(int x, int delta, int axis) const {
        const int id = x + delta;
        return id < 0 ? id + dims[axis] : (id >= dims[axis] ? id - dims[axis] : id);
    }
};
struct Data {
    const Site* sites;
    const Water* water;
    Particle *state, *trial;
    V* fast;
    double* local;
    Aux *aux, *corr, *recent, *response;
    double* diag_a;
    Status* status;
    Scratch* scratch;
    V* reference;
    BondState* bond;
    Grid grid;
    int *degree, *outer, *neighbors, *contacts, *ct_count;
    Position* positions;
    uint4* packed;
    Moments* moments;
    // One edge record per transfer. Incoming rows index the same records.
    Offsets* rows;
    int* reverse;
    Edge* edges;
    double* split;
    V* edge_force;
    EwaldAtom* atoms;
    EwaldSummary* summary;
    EwaldDerivatives* deriv;
    double *q, *fields, *rhs;
    EwaldSummary* mesh_summary;
    EwaldDerivatives* mesh_deriv;
    double* mesh_fields;
    Vector *mu, *total;
};
static_assert(sizeof(Config) == 288 && sizeof(Site) == 160 && sizeof(Bond) == 64);
static_assert(sizeof(Water) == 200 && sizeof(Aux) == 32 && sizeof(Particle) == 80 && sizeof(Status) == 32);

__device__ inline void pair_gradient(Data d, int i, int j, V g) {
    g.add(d.deriv[i].gradient);
    (g * -1.0).add(d.deriv[j].gradient);
}

__device__ inline V between(Data d, Config c, int i, int j) {
    return image(d.positions[i].r - d.positions[j].r, c.box);
}

__device__ inline double reduce(double x) {
    for (int k = 16; k; k /= 2) x += __shfl_down_sync(0xffffffff, x, k);
    return x;
}

// Apply the signed incidence matrix without storing its +/-1 entries.
// Bp gives per-atom charge transfer, and the same B maps edge gradients.
template <bool Gradient> __global__ void gather_transfers(Data d) {
    const int i = blockIdx.x;
    const auto row = d.rows[i], next = d.rows[i + 1];
    const bool donor = d.sites[i].kind == 1;
    const int begin = donor ? row.send : row.receive;
    const int end = donor ? next.send : next.receive;
    V acc{};
    for (int k = begin + threadIdx.x; k < end; k += 32) {
        const int e = donor ? k : d.reverse[k];
        if constexpr (Gradient)
            acc = acc + d.edge_force[e];
        else
            acc.x += d.split[e];
    }
    const double sign = donor ? 1.0 : -1.0;
    if constexpr (Gradient) {
        acc = {reduce(acc.x), reduce(acc.y), reduce(acc.z)};
        if (!threadIdx.x) (load(d.deriv[i].gradient) + acc * sign).store(d.deriv[i].gradient);
    } else {
        const double charge = reduce(acc.x);
        if (threadIdx.x) return;
        const auto& a = d.atoms[i];
        d.q[i] = a.formal + sign * charge;
        if (d.moments) {
            const auto& m = d.total[i];
            const auto& p = a.permanent;
            const auto& Q = a.quadrupole;
            d.moments[i] = {make_float4(m[0], m[1], m[2], d.q[i]), make_float4(p[0], p[1], p[2], a.formal),
                            make_float4(Q[0][0], Q[1][1], Q[2][2], Q[0][1]), make_float2(Q[0][2], Q[1][2])};
        }
    }
}

__device__ inline void multipoles(Data d, int i, V s, V b, V t, bool oxygen, double eps) {
    const Site& p = d.sites[i];
    auto& a = d.atoms[i];
    const V u = s * (1.0 / sqrt(dot(s, s) + eps * eps));
    (u * p.mu).store(a.permanent);
    (u * p.mu + load(d.mu[i])).store(d.total[i]);
    double axis[3], v[3], w[3];
    (oxygen ? u : b).store(axis);
    b.store(v);
    t.store(w);
    const double trace = oxygen ? dot(u, u) : 1.0;
    for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k) {
            a.quadrupole[j][k] = p.qz * (1.5 * axis[j] * axis[k] - (j == k ? 0.5 * trace : 0.0));
            if (oxygen) a.quadrupole[j][k] += p.qoo * ((j == k ? 2.0 / 3.0 : 0.0) - v[j] * v[k] - w[j] * w[k]);
        }
}

__device__ inline double trial_potential(Data d, int i) {
    return d.corr[i].a + (d.local ? d.local[i] : 0.);
}

__device__ inline double transfer(Data d, int i, const Edge& e) {
    return -e.sigma * (trial_potential(d, i) - trial_potential(d, e.j) + e.bias);
}

// Same intramolecular gradient for the full force and r-RESPA. The
// reference-charge exclusions belong to the fast Hamiltonian as in Intra.
__device__ inline double exclusion(const Site& a, const Site& b, double r) {
    double val[3], dv[3];
    slater_values(a.slater, b.slater, r, 1 / r, val, dv);
    return -a.ref * b.ref * dv[0];
}

__device__ inline bool valid_bond(double r, Config c) {
    return r > 1e-8 && r < 0.25 * fmin(c.box.x, fmin(c.box.y, c.box.z));
}

__device__ inline bool intra_gradient(Data d, Config c, const Water& w, const V* u, const V* b, const double* r,
                                      const double* t, V* g) {
    const double cosine = fmin(1., fmax(-1., dot(b[0], b[1])));
    const double angle = -(cosine - w.cos0) / w.sin0;
    const double bend = tanh(angle / c.angle_width);
    const double sr = (r[0] - w.b[0].r_eq) + (r[1] - w.b[1].r_eq);
    const double dc = (-w.bend * angle / sqrt(1 + c.angle_anharm * angle * angle) - w.stretch * sr +
                       w.angle_counter * (1 - bend * bend)) /
                      w.sin0;
    const V hh = u[0] - u[1];
    const double length = sqrt(dot(hh, hh));
    if (!(length > 1e-8)) return false;
    const V ghh = hh * (exclusion(d.sites[w.h[0]], d.sites[w.h[1]], length) / length);
    for (int k = 0; k < 2; ++k) {
        const Bond& term = w.b[k];
        const double beta = sqrt(term.k / (2 * term.de)), e = exp(-beta * (r[k] - term.r_eq));
        const double dr =
            2 * term.de * beta * e * (1 - e) + w.stretch * angle - term.counter * (1 - t[k] * t[k]);
        g[k] = b[k] * (dr + exclusion(d.sites[w.o], d.sites[w.h[k]], r[k])) +
               project(b[1 - k], b[k]) * (dc / r[k]) + ghh * (k ? -1.0 : 1.0);
    }
    return true;
}

__device__ inline double bond_bias(Config c, const Water& w, int k, const double* t, double bend, V u) {
    const Bond& term = w.b[k];
    return term.flux * c.bond_width * t[k] +
           term.angle_sign * (w.flux * c.angle_width * bend + w.cross * c.bond_width * t[1 - k]) -
           dot(c.field, u);
}

// One thread per water handles its local axes, both bond fluxes, the
// angle flux and the full intramolecular gradient, including exclusions.
__global__ void water_geometry(Data d, Config c) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c.waters) return;
    const Water& w = d.water[idx];
    V u[2], b[2];
    double r[2], t[2];
    for (int k = 0; k < 2; ++k) {
        u[k] = between(d, c, w.h[k], w.o);
        r[k] = sqrt(dot(u[k], u[k]));
        if (!valid_bond(r[k], c)) {
            atomicExch(&d.scratch->invalid, 1);
            return;
        }
        b[k] = u[k] * (1 / r[k]);
        t[k] = tanh((r[k] - w.b[k].r0) / c.bond_width);
        // All acceptors of this H share one OH frame and stretch response.
        const double y = tanh((r[k] - d.sites[w.h[k]].donor_r0) / 0.25);
        d.bond[w.h[k]] = {b[k], r[k], 0.5 * c.hb_k * 0.25 * 0.25 * y * y, c.hb_k * 0.25 * y * (1 - y * y)};
    }
    multipoles(d, w.o, (b[0] + b[1]) * (-1), b[0], b[1], true, c.axis_eps);
    const double cosine = fmin(1., fmax(-1., dot(b[0], b[1])));
    const double angle = -(cosine - w.cos0) / w.sin0;
    const double bend = tanh(angle / c.angle_width);
    for (int k = 0; k < 2; ++k) {
        const int h = w.h[k];
        const Bond& term = w.b[k];
        multipoles(d, h, b[k], b[k] * (-1), {}, false, c.axis_eps);
        const double bias = bond_bias(c, w, k, t, bend, u[k]);
        const Edge edge{w.o, term.sigma, 0, bias, u[k]};
        const int idx = d.rows[h].send;
        d.edges[idx] = edge;
        d.split[idx] = transfer(d, h, edge);
    }
    V g[2];
    if (c.inner_steps > 1) {
        g[0] = d.fast[w.h[0]];
        g[1] = d.fast[w.h[1]];
    } else if (!intra_gradient(d, c, w, u, b, r, t, g)) {
        atomicExch(&d.scratch->invalid, 1);
        return;
    }
    // Each site has a unique owner before the intermolecular kernels.
    g[0].store(d.deriv[w.h[0]].gradient);
    g[1].store(d.deriv[w.h[1]].gradient);
    ((g[0] + g[1]) * -1).store(d.deriv[w.o].gradient);
}

// 1 warp per atom handles ~30..60 donor-acceptor contacts in parallel.
// Compile-time Mixed specialization eliminates register spilling and computes
// radial overlap, quintic switch, and H-bond angular terms in FP32 with FP64 accumulation.
template <bool Mixed>
__global__ void contacts(Data d, Config c) {
    using Real = std::conditional_t<Mixed, float, double>;
    const int i = blockIdx.x, lane = threadIdx.x;
    const auto& donor = d.sites[i];
    if (donor.kind != 1) return;
    const bool water_cov = !c.mol_active && donor.oxygen >= 0;
    const int start = d.rows[i].send + water_cov;
    const int end = d.rows[i + 1].send;
    const Real r_on = Real(c.r_on), r_off = Real(c.r_off);
    const Real inv_w = Real(1) / (r_off - r_on);
    const bool has_hb = donor.oxygen >= 0 && c.hb_k > 0;
    const auto bond = has_hb ? d.bond[i] : BondState{};
    V oh{};
    for (int k = start + lane; k < end; k += blockDim.x) {
        auto& edge = d.edges[k];
        d.edge_force[k] = {};
        const int j = edge.j;
        const auto& acceptor = d.sites[j];
        const V delta = between(d, c, i, j);
        const double r2 = dot(delta, delta);
        if (r2 >= c.r_off * c.r_off || r2 <= 1e-12) {
            edge.sigma = 0;
            d.split[k] = 0;
            continue;
        }
        const Real r = Mixed ? Real(sqrtf(float(r2))) : Real(sqrt(r2));
        const Real inv_r = Real(1) / r;
        const Real width = Mixed ? Real(sqrtf(float(donor.slater * acceptor.slater)))
                                 : Real(sqrt(donor.slater * acceptor.slater));
        const Real x = width * r;
        const Real ex = exp(-x);
        const Real overlap = (Real(1) + x + x * x * (Real(1) / Real(3))) * ex;
        const Real deriv = -(x * (Real(1) / Real(3))) * (Real(1) + x) * ex * width;
        Real sw = Real(1), dsw = Real(0);
        if (r > r_on) {
            const Real t = (r - r_on) * inv_w, u = Real(1) - t;
            sw = u * u * u * (Real(1) + Real(3) * t + Real(6) * t * t);
            dsw = Real(-30) * t * t * u * u * inv_w;
        }
        const Real amp = Real(donor.ct * acceptor.ct);
        edge = {j, double(amp * overlap * sw), double(amp * (deriv * sw + overlap * dsw)),
                donor.bias - acceptor.bias - dot(c.field, delta), delta};
        d.split[k] = transfer(d, i, edge);
        if (!has_hb) continue;
        const Real ux = Real(bond.unit.x), uy = Real(bond.unit.y), uz = Real(bond.unit.z);
        const Real vx = Real(-delta.x) * inv_r, vy = Real(-delta.y) * inv_r, vz = Real(-delta.z) * inv_r;
        const Real cs = ux * vx + uy * vy + uz * vz;
        if (cs <= Real(0)) continue;
        const Real chi = Real(bond.chi);
        const Real r_amp = amp * (Real(1) / Real(0.12));
        const Real cc = amp / (Mixed ? Real(sqrtf(1.0f + float(r_amp * r_amp))) : Real(sqrt(1.0 + double(r_amp * r_amp))));
        Real term = cc * overlap, slope = cc * deriv;
        if (acceptor.mono_anion && acceptor.formal < 0 && c.ion_amp > 0) {
            const Real rr = r * (Real(1) / Real(4.6)), rr3 = rr * rr * rr, den = Real(1) + rr3 * rr;
            const Real ion = Real(-c.ion_amp * acceptor.formal);
            term += ion / den;
            slope -= ion * Real(4) * rr3 / (Real(4.6) * den * den);
        }
        const Real rad = sw * term, dr = dsw * term + sw * slope;
        const Real cs3 = cs * cs * cs, cs4 = cs3 * cs, dc = Real(-4) * chi * rad * cs3;
        const Real f_rad = chi * dr * cs4, f_ang = dc * inv_r;
        d.edge_force[k] = {
            double(vx * f_rad - (ux - vx * cs) * f_ang),
            double(vy * f_rad - (uy - vy * cs) * f_ang),
            double(vz * f_rad - (uz - vz * cs) * f_ang),
        };
        const Real oh_rad = Real(-bond.dchi) * rad * cs4;
        const Real oh_ang = dc / Real(bond.length);
        oh.x += double(ux * oh_rad + (vx - ux * cs) * oh_ang);
        oh.y += double(uy * oh_rad + (vy - uy * cs) * oh_ang);
        oh.z += double(uz * oh_rad + (vz - uz * cs) * oh_ang);
    }
    if (donor.oxygen >= 0) {
        oh = {reduce(oh.x), reduce(oh.y), reduce(oh.z)};
        if (!lane) {
            if (c.mol_active)
                pair_gradient(d, i, donor.oxygen, oh);
            else
                d.edge_force[start - 1] = oh;
        }
    }
}

__device__ inline Atom short_atom(const Site& s) {
    Atom a{};
    a.sqrt_width = sqrt(s.slater);
    a.repulsion = s.rep;
    a.sqrt_c6 = s.sqrt_c6;
    a.sqrt_q = s.sqrt_q;
    return a;
}

// The same half list covers both real-space kernels. Small boxes include
// every periodic image. Only the home image has covalent exclusions.
template <bool Multiple> __global__ void pairs(Data d, Config c, EwaldGeometry geo, Geometry disp) {
    const int i = blockIdx.x;
    const auto& a = d.atoms[i];
    const double L[3] = {c.box.x, c.box.y, c.box.z};
    const double cutoff = fmax(c.rc, c.rd);
    for (int k = threadIdx.x; k < d.degree[i]; k += blockDim.x) {
        const int j = d.neighbors[i * c.capacity + k];
        if (!Multiple && i == j) continue;
        const auto& b = d.atoms[j];
        const V nearest = between(d, c, i, j);
        double v[3];
        nearest.store(v);
        int lo[3] = {}, hi[3] = {};
        if constexpr (Multiple) {
            for (int ax = 0; ax < 3; ++ax) {
                lo[ax] = __double2int_ru((v[ax] - cutoff) / L[ax]);
                hi[ax] = __double2int_rd((v[ax] + cutoff) / L[ax]);
            }
        }
        for (int x = lo[0]; x <= hi[0]; ++x)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int z = lo[2]; z <= hi[2]; ++z) {
                    if (i == j && !(x > 0 || (x == 0 && (y > 0 || (y == 0 && z > 0))))) continue;
                    double delta[3] = {v[0] - x * L[0], v[1] - y * L[1], v[2] - z * L[2]};
                    const double r2 = distance_squared(delta);
                    const bool home = a.fragment == b.fragment && x == 0 && y == 0 && z == 0;
                    if (c.mol_active && home) continue;
                    if (r2 == 0) {
                        atomicExch(&d.scratch->invalid, 1);
                        continue;
                    }
                    if (!home && i != j && r2 < disp.cutoff2 && r2 > 1e-12) {
                        PairSum sr{};
                        evaluate_pair<double>(short_atom(d.sites[i]), short_atom(d.sites[j]), disp, delta, r2,
                                              false, sr);
                        pair_gradient(d, i, j, load(sr.gradient));
                    }
                    if (r2 >= geo.cutoff2 && !home) continue;
                    RealPair p{};
                    p.i = i;
                    p.j = j;
                    p.self_img = i == j;
                    for (int ax = 0; ax < 3; ++ax) p.d[ax] = delta[ax];
                    const auto pen = radial_pair(p, r2, a, b, geo, home, home ? 0. : 1.);
                    add_summary(d.summary, a, b, p, pen);
                    add_pair_field(p, d.q, &d.mu[0][0], true, d.fields, d.fields + c.n);
                    EwaldVirial unused{};
                    pair_derivatives(p, d.atoms, d.q, d.mu, d.total, true, d.deriv, unused);
                }
    }
}

__global__ void response(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double r2_l = 0, b2_l = 0;
    if (i < c.n) {
        const auto& p = d.sites[i];
        const auto& s = d.summary[i];
        auto& deriv = d.deriv[i];
        double field_phi = d.fields[i];
        double field_mu[3] = {d.fields[c.n + 3 * i], d.fields[c.n + 3 * i + 1], d.fields[c.n + 3 * i + 2]};
        double formal_phi = s.formal_phi;
        double formal_grad[3] = {s.formal_gradient[0], s.formal_gradient[1], s.formal_gradient[2]};
        if (d.mesh_fields) {
            const auto& ms = d.mesh_summary[i];
            const auto& md = d.mesh_deriv[i];
            field_phi += d.mesh_fields[i];
            formal_phi += ms.formal_phi;
            for (int a = 0; a < 3; ++a) {
                field_mu[a] += d.mesh_fields[c.n + 3 * i + a];
                formal_grad[a] += ms.formal_gradient[a];
                deriv.gradient[a] += md.gradient[a];
                deriv.dipole[a] += md.dipole[a];
                for (int b = 0; b < 3; ++b) deriv.quadrupole[a][b] += md.quadrupole[a][b];
            }
        }
        const double self_q = 1.1283791670955125739 * c.kappa;
        const double self_mu = (2.0 / 3.0) * self_q * c.kappa * c.kappa;
        const double chi = p.chi + s.core_phi + s.quad_phi + s.dipole_phi;
        double pot = chi + field_phi + (p.eta - self_q) * d.q[i];
        double rhs_i = chi + (p.eta - self_q) * p.formal + formal_phi;
        V e_tot = c.field;
        V e_tot0 = c.field;
        if (c.slab_axis >= 0) {
            double rb[3];
            (d.trial[i].r * c.ang_to_bohr).store(rb);
            const double z_i = rb[c.slab_axis];
            const double se = c.slab_alpha * d.scratch->moment;
            const double se0 = c.slab_alpha * d.scratch->moment0;
            pot += se * z_i;
            rhs_i += se0 * z_i;
            if (c.slab_axis == 0) { e_tot.x -= se; e_tot0.x -= se0; }
            else if (c.slab_axis == 1) { e_tot.y -= se; e_tot0.y -= se0; }
            else { e_tot.z -= se; e_tot0.z -= se0; }
        }
        const V ext = load(s.dipole_field) + load(d.atoms[i].permanent) * self_mu + e_tot;
        const V ext0 = load(s.dipole_field) + load(d.atoms[i].permanent) * self_mu + e_tot0;
        const V g = load(field_mu) + load(d.mu[i]) * (1 / p.alpha - self_mu) - ext;
        d.response[i] = {pot, g};
        d.rhs[i] = rhs_i;
        const V b = ext0 - load(formal_grad);
        r2_l = dot(g, g);
        b2_l = dot(b, b);
        (load(deriv.dipole) - e_tot - load(d.total[i]) * self_mu).store(deriv.dipole);
        (load(deriv.gradient) - e_tot * p.formal).store(deriv.gradient);
    }
    r2_l = reduce(r2_l);
    b2_l = reduce(b2_l);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&d.scratch->r2, r2_l);
        atomicAdd(&d.scratch->b2, b2_l);
    }
}

__device__ inline double relaxed_split(Data d, int i, const Edge& e) {
    return -e.sigma * (d.response[i].a - d.response[e.j].a + e.bias);
}

__global__ void edge_gradients(Data d, Config c) {
    const int i = blockIdx.x;
    if (d.sites[i].kind != 1) return;
    V e_tot = c.field;
    if (c.slab_axis >= 0) {
        const double se = c.slab_alpha * d.scratch->moment;
        if (c.slab_axis == 0) e_tot.x -= se;
        else if (c.slab_axis == 1) e_tot.y -= se;
        else e_tot.z -= se;
    }
    double r2 = 0, b2 = 0;
    for (int k = d.rows[i].send + threadIdx.x; k < d.rows[i + 1].send; k += blockDim.x) {
        const auto& e = d.edges[k];
        if (e.sigma == 0) continue;
        const double h = trial_potential(d, i) - trial_potential(d, e.j) + e.bias;
        const double g = d.response[i].a - d.response[e.j].a + e.bias;
        const double rhs = d.rhs[i] - d.rhs[e.j] + e.bias;
        r2 += e.sigma * (g - h) * (g - h);
        b2 += e.sigma * rhs * rhs;
        const double slope = h * (0.5 * h - g) * e.dsigma;
        d.edge_force[k] = d.edge_force[k] + e.d * (slope / sqrt(dot(e.d, e.d))) + e_tot * (e.sigma * g);
    }
    r2 = reduce(r2);
    b2 = reduce(b2);
    if (!threadIdx.x) {
        atomicAdd(&d.scratch->r2, r2);
        atomicAdd(&d.scratch->b2, b2);
    }
}

// Chain rule through local multipole frames and the coupled OH/HOH biases.
__global__ void water_gradients(Data d, Config c) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c.waters || d.scratch->invalid) return;
    const auto& w = d.water[idx];
    const auto& o = d.sites[w.o];
    const auto& go = d.deriv[w.o];
    double r[2], split[2];
    V b[2];
    for (int k = 0; k < 2; ++k) {
        const int h = w.h[k];
        r[k] = d.bond[h].length;
        b[k] = d.bond[h].unit;
        split[k] = relaxed_split(d, h, d.edges[d.rows[h].send]);
    }
    const V s = (b[0] + b[1]) * (-1);
    const double eps2 = c.axis_eps * c.axis_eps;
    const double inv = 1 / sqrt(dot(s, s) + eps2);
    const V u = s * inv;
    const double trace = go.quadrupole[0][0] + go.quadrupole[1][1] + go.quadrupole[2][2];
    const V gu = load(go.dipole) * o.mu + (mul(go.quadrupole, u) * 3 - u * trace) * o.qz;
    const V gs = project(gu, u) * inv;
    const double angle = -(dot(b[0], b[1]) - w.cos0) / w.sin0;
    const double ta = tanh(angle / c.angle_width);
    const double dc =
        -(w.b[0].angle_sign * split[0] + w.b[1].angle_sign * split[1]) * w.flux * (1 - ta * ta) / w.sin0;
    for (int k = 0; k < 2; ++k) {
        const int h = w.h[k];
        const auto& gh = d.deriv[h];
        const auto& site = d.sites[h];
        const V axis = b[k] * (1 / sqrt(1 + eps2));
        const V hydrogen = project(load(gh.dipole) * site.mu, axis) * (1 / sqrt(1 + eps2)) +
                           mul(gh.quadrupole, b[k]) * (3 * site.qz);
        const V gb = hydrogen - gs - mul(go.quadrupole, b[k]) * (2 * o.qoo) + b[1 - k] * dc;
        const double t = tanh((r[k] - w.b[k].r0) / c.bond_width);
        const double radial =
            (split[k] * w.b[k].flux + split[1 - k] * w.b[1 - k].angle_sign * w.cross) * (1 - t * t);
        pair_gradient(d, h, w.o, b[k] * radial + project(gb, b[k]) * (1 / r[k]));
    }
}
} // namespace water_md
