#pragma once
#include <curand_kernel.h>
#include "water_forces.cuh"
#include "water_neighbors.cuh"
#include "water_mixed.cuh"
#include "water_solid.cuh"
#include "water_organic.cuh"

namespace water_md {

// Fused per-step zeroing replaces 4 separate cudaMemsetAsync nodes in the CUDA graph.
__global__ void zero_step(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) *d.scratch = {};
    if (i >= c.n) return;
    d.deriv[i] = {};
    d.summary[i] = {};
    d.fields[i] = 0;
    d.fields[c.n + 3 * i] = 0;
    d.fields[c.n + 3 * i + 1] = 0;
    d.fields[c.n + 3 * i + 2] = 0;
}

// Philox is addressed by atom and accepted inner step. A PCG retry
// reproduces every thermostat kick of the rejected outer interval.
template <bool Bath>
__device__ inline void move_particle(Particle& a, Config c, int i, double m, double dt,
                                     unsigned long long step) {
    if constexpr (Bath) {
        a.r = a.r + a.v * (0.5 * dt);
        curandStatePhilox4_32_10_t rng;
        curand_init(c.seed, i, 8 * step, &rng);
        const auto xy = curand_normal2_double(&rng), zw = curand_normal2_double(&rng);
        a.v = a.v * c.decay + V{xy.x, xy.y, zw.x} * (c.noise / sqrt(m));
        a.r = a.r + a.v * (0.5 * dt);
    } else {
        a.r = a.r + a.v * dt;
    }
}

// With r-RESPA, ions and solid sites have no fast force. The water kernel owns O and H.
__global__ void drift(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n || (c.inner_steps > 1 && d.sites[i].species < 2)) return;
    auto a = d.state[i];
    if (d.sites[i].fixed) {
        a.v = {};
        d.trial[i] = a;
        return;
    }
    const double m = d.sites[i].mass;
    a.v = a.v + a.f * (0.5 * c.dt / m);
    if (c.decay == 1)
        a.r = a.r + a.v * c.dt;
    else
        for (int k = 0; k < c.inner_steps; ++k)
            move_particle<true>(a, c, i, m, c.dt / c.inner_steps, d.status->step * c.inner_steps + k);
    d.trial[i] = a;
}

// Fast FP32 Slater Coulomb integral J0(r) matching slater_values() for local_potential in Mixed=true mode.
__device__ inline float slater_j0_f(float a, float b, float r) {
    const float inv_r = 1.0f / r;
    const float mean = 0.5f * (a + b);
    if (fabsf(a - b) < 1.0e-2f * mean) {
        const float x = mean * r, e = expf(-x);
        const float delta = (a - b) / (a + b), t = delta * delta;
        const float p = 1.0f + x * (11.0f / 16.0f + x * (3.0f / 16.0f + x * (1.0f / 48.0f))) +
            t * x * (3.0f / 8.0f + x * (3.0f / 8.0f + x * (5.0f / 32.0f + x * (1.0f / 32.0f + x * (1.0f / 480.0f)))));
        return (1.0f - p * e) * inv_r;
    }
    const float xa = a * r, xb = b * r;
    const float ea = expf(-xa), eb = expf(-xb);
    const float a2 = a * a, b2 = b * b, d = a2 - b2;
    const float ca = a2 / d, cb = -b2 / d;
    const float ta = cb * cb * (1.0f + 2.0f * ca + 0.5f * xa);
    const float tb = ca * ca * (1.0f + 2.0f * cb + 0.5f * xb);
    return (1.0f - ta * ea - tb * eb) * inv_r;
}

// Solve the two covalent transfer equations of an isolated water at its
// current geometry. This gives a coordinate-dependent reference potential,
// not the charges used for forces. The full residual still includes all
// neighbors, mutual polarization, the field and the periodic mesh.
template <bool Mixed>
__device__ inline void local_potential(Data d, Config c, const Water& w, const V* u, const V* b,
                                       const double* r, const double* t, double* out) {
    const Site& o = d.sites[w.o];
    const double angle = -(dot(b[0], b[1]) - w.cos0) / w.sin0;
    const double bend = Mixed ? double(tanhf(float(angle / c.angle_width))) : tanh(angle / c.angle_width);
    const V hh = u[0] - u[1];
    double vhh, v[2];
    if constexpr (Mixed) {
        const float len = sqrtf(float(dot(hh, hh)));
        vhh = double(slater_j0_f(float(d.sites[w.h[0]].slater), float(d.sites[w.h[1]].slater), len));
        v[0] = double(slater_j0_f(float(o.slater), float(d.sites[w.h[0]].slater), float(r[0])));
        v[1] = double(slater_j0_f(float(o.slater), float(d.sites[w.h[1]].slater), float(r[1])));
    } else {
        const double length = sqrt(dot(hh, hh));
        double val[3], dv[3];
        slater_values(d.sites[w.h[0]].slater, d.sites[w.h[1]].slater, length, 1 / length, val, dv);
        vhh = val[0];
        for (int k = 0; k < 2; ++k) {
            slater_values(o.slater, d.sites[w.h[k]].slater, r[k], 1 / r[k], val, dv);
            v[k] = val[0];
        }
    }
    double diag[2], rhs[2];
    for (int k = 0; k < 2; ++k) {
        const Site& h = d.sites[w.h[k]];
        diag[k] = 1 / w.b[k].sigma + h.eta + o.eta - 2 * v[k];
        rhs[k] = o.chi - h.chi - bond_bias(c, w, k, t, bend, u[k]);
    }
    const double off = o.eta + vhh - v[0] - v[1];
    const double inv = 1 / (diag[0] * diag[1] - off * off);
    const double q0 = (diag[1] * rhs[0] - off * rhs[1]) * inv;
    const double q1 = (diag[0] * rhs[1] - off * rhs[0]) * inv;
    const double qo = -q0 - q1;
    out[w.o] = o.eta * qo + v[0] * q0 + v[1] * q1;
    out[w.h[0]] = d.sites[w.h[0]].eta * q0 + v[0] * qo + vhh * q1;
    out[w.h[1]] = d.sites[w.h[1]].eta * q1 + v[1] * qo + vhh * q0;
}

// Transform both PCG startup frames and their linear extrapolation into
// the same moving coordinates used by the following XL steps.
__global__ void seed_reference(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n) return;
    const double current = d.local[i], previous = d.local[c.n + i];
    d.recent[i].a -= current;
    d.recent[c.n + i].a -= previous;
    d.aux[i].a -= 2 * current - previous;
}

// A thread keeps the triplet local for the complete inner interval. Bond
// displacements are periodic, while the original atom images never change.
template <bool Bath, bool Mixed> __global__ void respa_water(Data d, Config c) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c.waters) return;
    const Water& w = d.water[idx];
    const int id[] = {w.o, w.h[0], w.h[1]};
    const double dt = c.dt / c.inner_steps;
    Particle a[3];
    double mass[3];
    for (int j = 0; j < 3; ++j) {
        mass[j] = d.sites[id[j]].mass;
        a[j] = d.state[id[j]];
        a[j].v = a[j].v + a[j].f * (0.5 * c.dt / mass[j]);
    }
    for (int k = 0;; ++k) {
        const bool end = k == c.inner_steps;
        V g[2];
        // Reuse the preceding endpoint only after a successful step.
        // A rejected graph may have overwritten the scratch gradient.
        if (k == 0 && d.status->age >= 2 && !d.status->error) {
            for (int j = 0; j < 2; ++j) g[j] = d.fast[w.h[j]];
        } else {
            V u[2], b[2];
            double r[2], t[2];
            bool valid = true;
            for (int j = 0; j < 2; ++j) {
                V v = (a[j + 1].r - a[0].r) * c.ang_to_bohr;
                v.x -= nearbyint(v.x / c.box.x) * c.box.x;
                v.y -= nearbyint(v.y / c.box.y) * c.box.y;
                v.z -= nearbyint(v.z / c.box.z) * c.box.z;
                u[j] = v;
                r[j] = sqrt(dot(v, v));
                valid &= valid_bond(r[j], c);
                b[j] = v * (1 / r[j]);
                t[j] = tanh((r[j] - w.b[j].r0) / c.bond_width);
            }
            if (!valid || !intra_gradient(d, c, w, u, b, r, t, g)) {
                // Both prepare() and the host PCG startup check nonfinite positions.
                a[0].r.x = NAN;
                d.fast[w.h[0]] = d.fast[w.h[1]] = {};
                break;
            }
            if (d.local && (end || (k == 0 && d.status->age < 2)))
                local_potential<Mixed>(d, c, w, u, b, r, t, d.local + (end ? 0 : c.n));
        }
        // The outer full half kicks already include the fast endpoints.
        const double scale = ((k == 0 || end) ? 0.5 * (dt - c.dt) : dt) * c.force_scale;
        a[0].v = a[0].v - (g[0] + g[1]) * (scale / mass[0]);
        for (int j = 0; j < 2; ++j) a[j + 1].v = a[j + 1].v + g[j] * (scale / mass[j + 1]);
        if (end) {
            for (int j = 0; j < 2; ++j) d.fast[w.h[j]] = g[j];
            break;
        }
        for (int j = 0; j < 3; ++j)
            move_particle<Bath>(a[j], c, id[j], mass[j], dt, d.status->step * c.inner_steps + k);
    }
    for (int j = 0; j < 3; ++j) d.trial[id[j]] = a[j];
}

__global__ void prepare(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n) return;
    const auto& s = d.sites[i];
    EwaldAtom a{};
    double r[3], box[3];
    (d.trial[i].r * c.ang_to_bohr).store(r);
    c.box.store(box);
    for (int k = 0; k < 3; ++k) {
        const double f = r[k] / box[k];
        if (!isfinite(f)) atomicExch(&d.scratch->invalid, 1);
        a.fractional[k] = isfinite(f) ? f - floor(f) : 0;
        a.position[k] = a.fractional[k] * box[k];
    }
    const V delta = image(load(a.position) - d.reference[i], c.box);
    if (!(dot(delta, delta) < 0.25 * buffer_skin * buffer_skin)) atomicExch(&d.scratch->rebuild, 1);
    a.slater = s.slater;
    a.inv_sqrt_alpha = 1 / sqrt(s.alpha);
    a.core = s.core;
    a.formal = s.formal;
    a.fragment = s.fragment;
    a.has_mu = s.mu != 0;
    a.has_q = s.qz != 0 || s.qoo != 0;
    d.atoms[i] = a;
    d.positions[i] = {load(a.position), s.species, s.fragment};
    // One length of the periodic cell spans 2^32 ticks. Differences wrap
    // in unsigned arithmetic, including a rounded coordinate at exactly L.
    if (d.packed) {
        d.packed[i] = make_uint4((unsigned)__double2ull_rn(a.fractional[0] * 0x1p32),
                                 (unsigned)__double2ull_rn(a.fractional[1] * 0x1p32),
                                 (unsigned)__double2ull_rn(a.fractional[2] * 0x1p32), s.species);
    }
    d.ct_count[i] = 0;
    if (i < d.grid.size) d.grid.counts[i] = 0;
    if (c.corrector_steps > 0) d.corr[i] = d.aux[i];
    d.corr[i].mu.store(d.mu[i]);
    d.corr[i].mu.store(d.total[i]);
}

__global__ void validate(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n) return;
    const V g = load(d.deriv[i].gradient);
    if (!isfinite(dot(g, g))) atomicExch(&d.scratch->invalid, 1);
}

__global__ void decide(Data d, Config c) {
    auto& s = *d.status;
    if (s.error) return;
    const auto& w = *d.scratch;
    const double denom = (c.fast_reciprocal && c.b2_ref > 0) ? c.b2_ref : (w.b2 == 0 ? 1 : w.b2);
    const double r = sqrt(w.r2 / denom);
    if (w.invalid == 3)
        s.error = 1;
    else if (w.invalid || !isfinite(r) || !isfinite(denom))
        s.error = w.invalid == 2 ? 3 : 2;
    else if (r > c.tolerance)
        s.error = 1;
    else {
        s.last = r;
        s.maximum = fmax(s.maximum, r);
    }
}

__global__ void commit(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n || d.status->error) return;
    auto a = d.trial[i];
    a.f = load(d.deriv[i].gradient) * c.force_scale;
    if (d.sites[i].fixed) {
        a.v = {};
    } else {
        a.v = a.v + a.f * (0.5 * c.dt / d.sites[i].mass);
    }
    a.q = d.q[i];
    d.state[i] = a;

    // Same six-frame dissipative Verlet recurrence as xl::History (or SC-XL-BOMD when corrector_steps > 0).
    const Aux y = d.aux[i], prev = d.recent[i], response = d.response[i];
    Aux next;
    if (c.corrector_steps > 0) {
        const double omega_a = 0.85 / d.diag_a[i];
        const double a_star = d.corr[i].a + omega_a * (response.a - trial_potential(d, i));
        const V mu_star = d.corr[i].mu - response.mu * (0.85 * d.sites[i].alpha);
        next = {y.a + (y.a - prev.a) + c.xl * (a_star - y.a),
                y.mu + (y.mu - prev.mu) + (mu_star - y.mu) * c.xl};
    } else {
        // The local reference removes the stiff OH charge response. Give the
        // dipoles a separate auxiliary frequency. During the three unfiltered
        // startup steps compensate for missing curvature in the PCG seed.
        const double mu_gain = c.xl * (d.local ? (d.status->age < 5 ? 3.0 : 2.25) : 1.0);
        next = {y.a + (y.a - prev.a) + c.xl * (response.a - trial_potential(d, i)),
                y.mu + (y.mu - prev.mu) - response.mu * (mu_gain * d.sites[i].alpha)};
    }
    if (d.status->age == 5) {
        const Aux u = d.recent[c.n + i], v = d.recent[2 * c.n + i], w = d.recent[3 * c.n + i],
                  x = d.recent[4 * c.n + i];
        const double damping = d.local ? 0.009 : 0.018;
        next.a += damping * (-6 * y.a + 14 * prev.a - 8 * u.a - 3 * v.a + 4 * w.a - x.a);
        next.mu = next.mu + (y.mu * (-6) + prev.mu * 14 - u.mu * 8 - v.mu * 3 + w.mu * 4 - x.mu) * damping;
    }
    for (int k = 4; k >= 1; --k) d.recent[k * c.n + i] = d.recent[(k - 1) * c.n + i];
    d.recent[i] = y;
    d.aux[i] = next;
}

__global__ void finish(Data d) {
    if (!d.status->error) {
        ++d.status->step;
        d.status->age = min(5, d.status->age + 1);
    }
}

struct Engine {
    int device = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t mesh_stream = nullptr;
    cudaEvent_t ev_ready = nullptr;
    cudaEvent_t ev_mesh_done = nullptr;
    cudaGraphExec_t graph = nullptr;
    Data d{};
    Config c{};
    Extension x{};
    MeshInput input{};
    DeviceMesh mesh;
    Buffer<Site> sites;
    Buffer<TableEntry> table;
    Buffer<float4> dispersion;
    EwaldGeometry geo{};
    Geometry disp{};
    Buffer<Water> water;
    Buffer<Particle> state, trial;
    Buffer<Aux> aux, corr_buf, recent, resp;
    Buffer<double> diag_a_buf;
    Buffer<EwaldDerivatives> corr_deriv;
    Buffer<Status> stat;
    Buffer<Scratch> scratch;
    Buffer<V> reference, fast;
    Buffer<BondState> bond;
    Buffer<Position> positions;
    Buffer<uint4> packed;
    Buffer<Moments> moments;
    Buffer<int> degree, outer, list, ct, counts;
    Buffer<Offsets> rows;
    Buffer<int> bin_count, bin_starts, bin_ids;
    Buffer<int> reverse;
    Buffer<Edge> edges;
    Buffer<double> split, local;
    Buffer<V> edge_force;
    Buffer<EwaldAtom> atoms;
    Buffer<EwaldSummary> summary, mesh_summary;
    Buffer<EwaldDerivatives> deriv, mesh_deriv;
    Buffer<double> q, fields, mesh_fields, rhs;
    Buffer<Vector> mu, total;
    // Optional GPU-resident solid overlay buffers
    Buffer<int> ov_atom_kind, ov_list, ov_degree;
    Buffer<OverlayPair> ov_pairs;
    Buffer<Range> ov_sw3_ranges, ov_density_ranges;
    Buffer<OverlaySw3> ov_sw3_terms;
    Buffer<OverlayEmbed> ov_embed;
    Buffer<OverlayDensity> ov_densities;
    Buffer<double2> ov_fp;
    // Optional GPU-resident general covalent/organic molecule buffers
    MolExtension mol{};
    MolScratch ms{};
    Buffer<int> m_adj_off, m_adj_nbr;
    Buffer<CovEdge> m_cov_edges;
    Buffer<AngleFlux> m_angle_fluxes;
    Buffer<MolEwaldPair> m_ewald_pairs;
    Buffer<MolBond> m_bonds;
    Buffer<MolAngle> m_angles;
    Buffer<MolUB> m_ub;
    Buffer<MolSB> m_sb;
    Buffer<MolTorsion> m_torsions;
    Buffer<MolImproper> m_impropers;
    Buffer<MolWeightedPair> m_nb_pairs, m_es_excl;
    Buffer<MolPair> m_hb_pairs;
    Buffer<MolCfExcl> m_cf_excl;
    Buffer<MolAfExcl> m_af_excl;
    Buffer<MolDonor> m_donors;
    Buffer<MolXhCluster> m_xh;
    Buffer<MolFrameState> m_frame;
    Buffer<V> m_cov_d;
    Buffer<double> m_cov_r, m_cov_bias, m_cov_split;

    int check_device() const {
        int dev;
        CUDA_OK(cudaGetDevice(&dev));
        return dev == device ? 0 : int(cudaErrorInvalidDevice);
    }

    int init(const Site* s, const Water* w, const double* moduli, const Particle* start,
             const Extension* host_ext, const MolExtension* host_mol) {
        CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_OK(cudaStreamCreateWithFlags(&mesh_stream, cudaStreamNonBlocking));
        CUDA_OK(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming));
        CUDA_OK(cudaEventCreateWithFlags(&ev_mesh_done, cudaEventDisableTiming));
        StreamGuard guard{stream};
        const size_t n = c.n;
#define ALLOC(member, storage, count)                                                                          \
    do {                                                                                                       \
        if (int rc = storage.reserve(count)) return rc;                                                        \
        d.member = storage.data;                                                                               \
    } while (0)
        ALLOC(sites, sites, n);
        ALLOC(water, water, c.waters);
        ALLOC(state, state, n);
        ALLOC(trial, trial, n);
        if (c.inner_steps > 1) ALLOC(fast, fast, n);
        if (c.water_predictor) {
            ALLOC(local, local, 2 * n);
            CUDA_OK(cudaMemsetAsync(d.local, 0, 2 * n * sizeof(double), stream));
        }
        ALLOC(aux, aux, n);
        if (c.corrector_steps > 0) {
            ALLOC(corr, corr_buf, n);
            ALLOC(diag_a, diag_a_buf, n);
            if (int rc = corr_deriv.reserve(n)) return rc;
            CUDA_OK(cudaMemsetAsync(corr_deriv.data, 0, n * sizeof(EwaldDerivatives), stream));
        } else {
            d.corr = d.aux;
            d.diag_a = nullptr;
        }
        ALLOC(recent, recent, 5 * n);
        ALLOC(response, resp, n);
        ALLOC(status, stat, 1);
        ALLOC(scratch, scratch, 1);
        ALLOC(reference, reference, n);
        ALLOC(bond, bond, n);
        ALLOC(degree, degree, n);
        ALLOC(outer, outer, n);
        ALLOC(positions, positions, n);
        if (c.mixed) {
            ALLOC(moments, moments, n);
            ALLOC(mesh_summary, mesh_summary, n);
            ALLOC(mesh_deriv, mesh_deriv, n);
            ALLOC(mesh_fields, mesh_fields, 4 * n);
            // Bound the coordinate quantization error to 2^-22 bohr per axis.
            if (fmin(c.box.x, fmin(c.box.y, c.box.z)) >= 2 * c.rd &&
                fmax(c.box.x, fmax(c.box.y, c.box.z)) <= 1024)
                ALLOC(packed, packed, n);
        }
        ALLOC(neighbors, list, n * c.capacity);
        ALLOC(contacts, ct, n * ct_capacity);
        ALLOC(ct_count, counts, n);
        size_t donors = 0;
        for (int i = 0; i < c.n; ++i) donors += s[i].kind == 1;
        // Each donor connects to at most one edge per acceptor plus its OH bond.
        const size_t acceptors = n - donors;
        const size_t max_edges = donors * (acceptors < ct_capacity ? acceptors : ct_capacity) + 2 * c.waters;
        d.grid.configure(c);
        if (d.grid.size) {
            ALLOC(grid.counts, bin_count, d.grid.size);
            ALLOC(grid.starts, bin_starts, d.grid.size + 1);
            ALLOC(grid.ids, bin_ids, n);
        }
        ALLOC(rows, rows, n + 1);
        ALLOC(reverse, reverse, max_edges);
        ALLOC(edges, edges, max_edges);
        ALLOC(split, split, max_edges);
        ALLOC(edge_force, edge_force, max_edges);
        ALLOC(atoms, atoms, n);
        ALLOC(summary, summary, n);
        ALLOC(deriv, deriv, n);
        ALLOC(q, q, n);
        ALLOC(fields, fields, 4 * n);
        ALLOC(rhs, rhs, n);
        ALLOC(mu, mu, n);
        ALLOC(total, total, n);
#undef ALLOC
        CUDA_OK(cudaMemsetAsync(d.status, 0, sizeof(Status), stream));
        CUDA_OK(cudaMemsetAsync(d.recent, 0, 5 * n * sizeof(Aux), stream));
        CUDA_OK(cudaMemsetAsync(d.bond, 0, n * sizeof(BondState), stream));
        CUDA_OK(cudaMemsetAsync(d.edges, 0, max_edges * sizeof(Edge), stream));
        CUDA_OK(cudaMemsetAsync(d.split, 0, max_edges * sizeof(double), stream));
        CUDA_OK(sites.upload(s, n, stream));
        CUDA_OK(water.upload(w, c.waters, stream));
        CUDA_OK(state.upload(start, n, stream));
        if (host_ext && host_ext->kinds > 0) {
            x = *host_ext;
            const size_t k = x.kinds;
            if (int rc = ov_atom_kind.reserve(n)) return rc;
            if (int rc = ov_list.reserve(n * size_t(x.capacity))) return rc;
            if (int rc = ov_degree.reserve(n)) return rc;
            CUDA_OK(ov_atom_kind.upload(host_ext->atom_kind, n, stream));
            x.atom_kind = ov_atom_kind.data;
            if (x.has_pairs) {
                if (int rc = ov_pairs.reserve(k * k)) return rc;
                CUDA_OK(ov_pairs.upload(host_ext->pairs, k * k, stream));
                x.pairs = ov_pairs.data;
            }
            if (x.has_sw3) {
                if (int rc = ov_sw3_ranges.reserve(k * k * k)) return rc;
                CUDA_OK(ov_sw3_ranges.upload(host_ext->sw3_ranges, k * k * k, stream));
                x.sw3_ranges = ov_sw3_ranges.data;
                if (x.n_sw3_terms > 0) {
                    if (int rc = ov_sw3_terms.reserve(x.n_sw3_terms)) return rc;
                    CUDA_OK(ov_sw3_terms.upload(host_ext->sw3_terms, x.n_sw3_terms, stream));
                    x.sw3_terms = ov_sw3_terms.data;
                }
            }
            if (x.has_eam) {
                if (int rc = ov_embed.reserve(k)) return rc;
                if (int rc = ov_density_ranges.reserve(k * k)) return rc;
                if (int rc = ov_fp.reserve(n)) return rc;
                CUDA_OK(ov_embed.upload(host_ext->embed, k, stream));
                CUDA_OK(ov_density_ranges.upload(host_ext->density_ranges, k * k, stream));
                x.embed = ov_embed.data;
                x.density_ranges = ov_density_ranges.data;
                if (x.n_densities > 0) {
                    if (int rc = ov_densities.reserve(x.n_densities)) return rc;
                    CUDA_OK(ov_densities.upload(host_ext->densities, x.n_densities, stream));
                    x.densities = ov_densities.data;
                }
            }
        }
        if (host_mol && host_mol->active) {
            mol = *host_mol;
#define UP_MOL(field, buf, count)                                                                              \
    do {                                                                                                       \
        if ((count) > 0) {                                                                                     \
            if (int rc = buf.reserve(size_t(count))) return rc;                                                \
            CUDA_OK(buf.upload(host_mol->field, size_t(count), stream));                                       \
            mol.field = buf.data;                                                                              \
        } else {                                                                                               \
            mol.field = nullptr;                                                                               \
        }                                                                                                      \
    } while (0)
            UP_MOL(adj_off, m_adj_off, n + 1);
            UP_MOL(adj_nbr, m_adj_nbr, mol.n_adj);
            UP_MOL(cov_edges, m_cov_edges, mol.n_cov);
            UP_MOL(angle_fluxes, m_angle_fluxes, mol.n_af);
            UP_MOL(ewald_pairs, m_ewald_pairs, mol.n_ewald);
            UP_MOL(bonds, m_bonds, mol.n_bonds);
            UP_MOL(angles, m_angles, mol.n_angles);
            UP_MOL(ub, m_ub, mol.n_ub);
            UP_MOL(sb, m_sb, mol.n_sb);
            UP_MOL(torsions, m_torsions, mol.n_torsions);
            UP_MOL(impropers, m_impropers, mol.n_impropers);
            UP_MOL(nb_pairs, m_nb_pairs, mol.n_nb);
            UP_MOL(hb_pairs, m_hb_pairs, mol.n_hb);
            UP_MOL(es_excl, m_es_excl, mol.n_es_excl);
            UP_MOL(cf_excl, m_cf_excl, mol.n_cf_excl);
            UP_MOL(af_excl, m_af_excl, mol.n_af_excl);
            UP_MOL(donors, m_donors, mol.n_donors);
            UP_MOL(xh_clusters, m_xh, mol.n_xh);
#undef UP_MOL
            if (int rc = m_frame.reserve(n)) return rc;
            ms.frame = m_frame.data;
            if (mol.n_cov > 0) {
                if (int rc = m_cov_d.reserve(mol.n_cov)) return rc;
                if (int rc = m_cov_r.reserve(mol.n_cov)) return rc;
                if (int rc = m_cov_bias.reserve(mol.n_cov)) return rc;
                if (int rc = m_cov_split.reserve(mol.n_cov)) return rc;
                ms.cov_d = m_cov_d.data;
                ms.cov_r = m_cov_r.data;
                ms.cov_bias = m_cov_bias.data;
                ms.cov_split = m_cov_split.data;
            }
        }
        if (c.corrector_steps > 0) {
            init_diag_a_zero<<<(c.n + 127) / 128, 128, 0, stream>>>(d, c);
            if (mol.active && mol.n_cov > 0)
                init_diag_a_cov<<<(mol.n_cov + 127) / 128, 128, 0, stream>>>(d, mol);
            else if (c.waters > 0)
                init_diag_a_water<<<(c.waters + 127) / 128, 128, 0, stream>>>(d, c);
            CUDA_OK(cudaGetLastError());
        }
        geo.cutoff2 = c.rc * c.rc;
        geo.kappa = c.kappa;
        geo.thole = c.thole;
        geo.slater = geo.penetrate = geo.polarize = geo.v3 = 1;
        disp.cutoff = c.rd;
        disp.cutoff2 = c.rd * c.rd;
        disp.switch_on = fmax(c.rd - 3, c.rd * 0.5);
        disp.s6 = c.s6;
        disp.s8 = c.s8;
        if (c.mixed) {
            if (c.n_species < 1 || c.n_species > max_species || c.table_size < 16)
                return int(cudaErrorInvalidValue);
            Examples types{};
            for (int t = 0; t < max_species; ++t) types.idx[t] = -1;
            for (int i = 0; i < c.n; ++i) {
                const Site& a = s[i];
                if (a.species < 0 || a.species >= c.n_species) return int(cudaErrorInvalidValue);
                int& index = types.idx[a.species];
                if (index < 0) index = i;
                const Site& b = s[index];
                if (a.slater != b.slater || a.core != b.core || a.alpha != b.alpha || a.rep != b.rep ||
                    a.sqrt_c6 != b.sqrt_c6 || a.sqrt_q != b.sqrt_q)
                    return int(cudaErrorInvalidValue);
            }
            const int n_pairs = c.n_species * c.n_species;
            if (int rc = table.reserve(size_t(n_pairs) * c.table_size)) return rc;
            if (int rc = dispersion.reserve(size_t(n_pairs) * c.table_size)) return rc;
            tabulate<<<dim3((c.table_size + 127) / 128, n_pairs), 128, 0, stream>>>(
                d, types, c.n_species, c.table_size, geo, disp, table.data);
            dispersion_table<<<dim3((c.table_size + 127) / 128, n_pairs), 128, 0, stream>>>(
                types, c.n_species, c.table_size, table.data, dispersion.data);
            CUDA_OK(cudaGetLastError());
        }
        mesh.stream = c.mixed ? mesh_stream : stream;
        mesh.trial_fields = d.fields;
        mesh.merge_reference = true;
        const auto& m = input.shape.dims;
        const size_t count = m[0] + m[1] + m[2];
        if (int rc = mesh.moduli.reserve(count)) return rc;
        CUDA_OK(mesh.moduli.upload(moduli, count, mesh.stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamSynchronize(mesh_stream));
        return 0;
    }

    template <bool ToFast>
    void launch_mol_intra() {
        const int nb = max(mol.n_bonds, max(mol.n_cf_excl, mol.n_ub));
        if (nb > 0) mol_intra_bonds<ToFast><<<(nb + 127) / 128, 128, 0, stream>>>(d, c, mol);
        const int na = max(mol.n_angles, max(mol.n_sb, mol.n_af_excl));
        if (na > 0) mol_intra_angles<ToFast><<<(na + 127) / 128, 128, 0, stream>>>(d, c, mol);
        const int nt = max(mol.n_torsions, mol.n_impropers);
        if (nt > 0) mol_intra_torsions<ToFast><<<(nt + 127) / 128, 128, 0, stream>>>(d, c, mol);
        const int np = max(mol.n_es_excl, max(mol.n_nb, mol.n_hb));
        if (np > 0) mol_intra_pairs<ToFast><<<(np + 127) / 128, 128, 0, stream>>>(d, c, mol);
    }

    void launch_drift() {
        const int blocks = (c.n + 127) / 128;
        if (mol.active) {
            if (c.inner_steps == 1) {
                drift<<<blocks, 128, 0, stream>>>(d, c);
                if (mol.n_xh > 0) mol_shake<<<(mol.n_xh + 127) / 128, 128, 0, stream>>>(d, c, mol, c.dt);
            } else {
                mol_respa_init<<<blocks, 128, 0, stream>>>(d, c);
                for (int k = 0; k <= c.inner_steps; ++k) {
                    const bool is_end = k == c.inner_steps;
                    mol_zero_fast<<<blocks, 128, 0, stream>>>(d, c);
                    launch_mol_intra<true>();
                    if (c.decay == 1)
                        mol_respa_kick_drift<false><<<blocks, 128, 0, stream>>>(d, c, k, is_end);
                    else
                        mol_respa_kick_drift<true><<<blocks, 128, 0, stream>>>(d, c, k, is_end);
                }
            }
            return;
        }
        drift<<<blocks, 128, 0, stream>>>(d, c);
        if (c.inner_steps == 1 || c.waters == 0) {
            if (mol.n_xh > 0) mol_shake<<<(mol.n_xh + 127) / 128, 128, 0, stream>>>(d, c, mol, c.dt);
            return;
        }
        // Spread FP64 water integration across all SMs (Ada has 142 SMs × 2 FP64 pipes each).
        const int tp = c.waters <= 2048 ? 8 : 32;
        const int nw = (c.waters + tp - 1) / tp;
        if (c.decay == 1) {
            if (c.mixed)
                respa_water<false, true><<<nw, tp, 0, stream>>>(d, c);
            else
                respa_water<false, false><<<nw, tp, 0, stream>>>(d, c);
        } else {
            if (c.mixed)
                respa_water<true, true><<<nw, tp, 0, stream>>>(d, c);
            else
                respa_water<true, false><<<nw, tp, 0, stream>>>(d, c);
        }
    }

    int record() {
        const int n = c.n, blocks = (n + 127) / 128;
        const int wtp = c.waters <= 2048 ? 8 : 32;
        const int nw = (c.waters + wtp - 1) / wtp;
        const int htp = (3 * c.waters) <= 2048 ? 8 : ((3 * c.waters) <= 4096 ? 16 : 32);
        const int nhp = (3 * c.waters + htp - 1) / htp;
        zero_step<<<blocks, 128, 0, stream>>>(d, c);
        launch_drift();
        prepare<<<blocks, 128, 0, stream>>>(d, c);
        if (d.packed && n <= 4096 && c.r_off <= c.rc) {
            packed_neighbors<<<n, 32, 0, stream>>>(d, c);
        } else if (d.grid.size) {
            count_bins<<<blocks, 128, 0, stream>>>(d, c);
            row_offsets<true><<<1, scan_threads, 0, stream>>>(d, c);
            bin_atoms<<<blocks, 128, 0, stream>>>(d, c);
            neighbors<true><<<n, 64, 0, stream>>>(d, c);
        } else {
            neighbors<false><<<n, 64, 0, stream>>>(d, c);
        }
        if (x.kinds > 0) overlay_list<<<n, 32, 0, stream>>>(d, c, x, ov_list.data, ov_degree.data);
        row_offsets<false><<<1, scan_threads, 0, stream>>>(d, c);
        index_contacts<<<n, 32, 0, stream>>>(d, c);
        if (mol.active) {
            mol_frames<<<blocks, 128, 0, stream>>>(d, c, mol, ms);
            if (mol.n_donors > 0) mol_donor_bonds<<<(mol.n_donors + 127) / 128, 128, 0, stream>>>(d, c, mol);
            if (mol.n_cov > 0) mol_cov_bonds<<<(mol.n_cov + 127) / 128, 128, 0, stream>>>(d, c, mol, ms);
            if (mol.n_af > 0) mol_angle_flux_bias<<<(mol.n_af + 127) / 128, 128, 0, stream>>>(d, c, mol, ms);
        } else if (c.waters > 0) {
            water_geometry<<<nw, wtp, 0, stream>>>(d, c);
        }
        if (c.mixed)
            contacts<true><<<n, 32, 0, stream>>>(d, c);
        else
            contacts<false><<<n, 32, 0, stream>>>(d, c);
        gather_transfers<false><<<n, 32, 0, stream>>>(d);
        if (mol.active) {
            if (mol.n_cov > 0) mol_cov_transfers<<<(mol.n_cov + 127) / 128, 128, 0, stream>>>(d, c, mol, ms);
            if (d.moments) mol_pack_moments<<<blocks, 128, 0, stream>>>(d, c);
        }
        if (c.slab_axis >= 0) slab_moment<<<1, 256, 0, stream>>>(d, c);
        const bool multi = fmin(c.box.x, fmin(c.box.y, c.box.z)) < 2 * fmax(c.rc, c.rd);
        // Optional GPU-resident SC-XL-BOMD corrector iterations (100% inside CUDA Graph).
        if (c.corrector_steps > 0) {
            Data dc = d;
            dc.deriv = corr_deriv.data;
            for (int it = 0; it < c.corrector_steps; ++it) {
                if (c.mixed) {
                    CUDA_OK(cudaEventRecord(ev_ready, stream));
                    CUDA_OK(cudaStreamWaitEvent(mesh_stream, ev_ready, 0));
                    if (int rc = mesh.water_forces(input, d.atoms, n, d.q, d.total, d.mesh_summary,
                                                   d.mesh_deriv, d.mesh_fields, c.fast_reciprocal != 0))
                        return rc;
                    CUDA_OK(cudaEventRecord(ev_mesh_done, mesh_stream));
                    if (!d.packed)
                        directed<true><<<n, 32, 0, stream>>>(dc, c, table.data);
                    else
                        directed<false><<<n, 32, 0, stream>>>(dc, c, table.data);
                    if (mol.active) {
                        if (mol.n_ewald > 0)
                            mol_ewald_pairs<<<(mol.n_ewald + 31) / 32, 32, 0, stream>>>(dc, c, mol, geo);
                    } else if (c.waters > 0) {
                        home_pairs<<<nhp, htp, 0, stream>>>(dc, c, geo);
                    }
                    CUDA_OK(cudaStreamWaitEvent(stream, ev_mesh_done, 0));
                } else {
                    if (multi)
                        pairs<true><<<n, 64, 0, stream>>>(dc, c, geo, disp);
                    else
                        pairs<false><<<n, 64, 0, stream>>>(dc, c, geo, disp);
                    if (mol.active && mol.n_ewald > 0)
                        mol_ewald_pairs<<<(mol.n_ewald + 31) / 32, 32, 0, stream>>>(dc, c, mol, geo);
                    if (int rc = mesh.prepare(input, d.atoms, n, d.summary)) return rc;
                    if (int rc = mesh.gradients(d.atoms, n, d.q, d.total, true, corr_deriv.data, nullptr))
                        return rc;
                }
                xl_relax_step<<<blocks, 128, 0, stream>>>(d, c, corr_deriv.data);
                recompute_ct_split<<<n, 32, 0, stream>>>(d, c);
                gather_transfers<false><<<n, 32, 0, stream>>>(d);
                if (mol.active) {
                    if (mol.n_cov > 0)
                        mol_cov_transfers<<<(mol.n_cov + 127) / 128, 128, 0, stream>>>(d, c, mol, ms);
                    if (d.moments) mol_pack_moments<<<blocks, 128, 0, stream>>>(d, c);
                }
                if (c.slab_axis >= 0) slab_moment<<<1, 256, 0, stream>>>(d, c);
            }
        }
        if (c.mixed) {
            // Fork reciprocal SPME onto mesh_stream to execute concurrently with real-space + intra + overlay!
            CUDA_OK(cudaEventRecord(ev_ready, stream));
            CUDA_OK(cudaStreamWaitEvent(mesh_stream, ev_ready, 0));
            if (int rc = mesh.water_forces(input, d.atoms, n, d.q, d.total, d.mesh_summary, d.mesh_deriv,
                                           d.mesh_fields, c.fast_reciprocal != 0))
                return rc;
            CUDA_OK(cudaEventRecord(ev_mesh_done, mesh_stream));

            if (!d.packed)
                directed<true><<<n, 32, 0, stream>>>(d, c, table.data);
            else {
                directed<false><<<n, 32, 0, stream>>>(d, c, table.data);
                if (c.rd > c.rc) outer_forces<<<n, 32, 0, stream>>>(d, c, dispersion.data);
            }
            if (mol.active) {
                if (mol.n_ewald > 0)
                    mol_ewald_pairs<<<(mol.n_ewald + 31) / 32, 32, 0, stream>>>(d, c, mol, geo);
                if (c.inner_steps > 1)
                    mol_add_fast<<<blocks, 128, 0, stream>>>(d, c);
                else
                    launch_mol_intra<false>();
            } else if (c.waters > 0) {
                home_pairs<<<nhp, htp, 0, stream>>>(d, c, geo);
            }
            if (x.kinds > 0) {
                if (x.has_eam)
                    overlay_density<true><<<n, 32, 0, stream>>>(d, c, x, ov_list.data, ov_degree.data, ov_fp.data);
                overlay_forces<true><<<n, 32, 0, stream>>>(d, c, x, disp, ov_list.data, ov_degree.data, ov_fp.data);
            }
            CUDA_OK(cudaStreamWaitEvent(stream, ev_mesh_done, 0));
        } else {
            if (multi)
                pairs<true><<<n, 64, 0, stream>>>(d, c, geo, disp);
            else
                pairs<false><<<n, 64, 0, stream>>>(d, c, geo, disp);
            if (mol.active) {
                if (mol.n_ewald > 0)
                    mol_ewald_pairs<<<(mol.n_ewald + 31) / 32, 32, 0, stream>>>(d, c, mol, geo);
                if (c.inner_steps > 1)
                    mol_add_fast<<<blocks, 128, 0, stream>>>(d, c);
                else
                    launch_mol_intra<false>();
            }
            if (x.kinds > 0) {
                if (x.has_eam)
                    overlay_density<false><<<n, 32, 0, stream>>>(d, c, x, ov_list.data, ov_degree.data, ov_fp.data);
                overlay_forces<false><<<n, 32, 0, stream>>>(d, c, x, disp, ov_list.data, ov_degree.data, ov_fp.data);
            }
            CUDA_OK(cudaGetLastError());
            if (int rc = mesh.prepare(input, d.atoms, n, d.summary)) return rc;
            if (int rc = mesh.gradients(d.atoms, n, d.q, d.total, true, d.deriv, nullptr)) return rc;
        }
        response<<<blocks, 128, 0, stream>>>(d, c);
        edge_gradients<<<n, 32, 0, stream>>>(d, c);
        gather_transfers<true><<<n, 32, 0, stream>>>(d);
        if (mol.active) {
            if (mol.n_cov > 0) mol_cov_gradients<<<(mol.n_cov + 127) / 128, 128, 0, stream>>>(d, c, mol, ms);
            if (mol.n_af > 0) mol_angle_flux_gradients<<<(mol.n_af + 127) / 128, 128, 0, stream>>>(d, c, mol, ms);
            mol_frame_torques<<<blocks, 128, 0, stream>>>(d, c, mol, ms);
        } else if (c.waters > 0) {
            water_gradients<<<nw, wtp, 0, stream>>>(d, c);
        }
        validate<<<blocks, 128, 0, stream>>>(d, c);
        decide<<<1, 1, 0, stream>>>(d, c);
        commit<<<blocks, 128, 0, stream>>>(d, c);
        if (mol.n_xh > 0) mol_rattle<<<(mol.n_xh + 127) / 128, 128, 0, stream>>>(d, c, mol);
        finish<<<1, 1, 0, stream>>>(d);
        CUDA_OK(cudaGetLastError());
        return 0;
    }

    int run(int count, Status* out) {
        if (int rc = check_device()) return rc;
        if (!graph) {
            // Prime all cuFFT plans and scratch buffers before graph capture.
            if (int rc = record()) return rc;
            --count;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            const int rc = record();
            cudaGraph_t captured = nullptr;
            const auto end = cudaStreamEndCapture(stream, &captured);
            if (rc || end != cudaSuccess) {
                if (captured) cudaGraphDestroy(captured);
                return rc ? rc : int(end);
            }
            const auto result = cudaGraphInstantiate(&graph, captured, nullptr, nullptr, 0);
            cudaGraphDestroy(captured);
            CUDA_OK(result);
        }
        for (int k = 0; k < count; ++k) CUDA_OK(cudaGraphLaunch(graph, stream));
        CUDA_OK(stat.download(out, 1, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        return 0;
    }
};

struct Release {
    void operator()(Engine* e) const {
        if (!e) return;
        int dev = e->device;
        const bool have_prev = (cudaGetDevice(&dev) == cudaSuccess);
        if (have_prev && dev != e->device) cudaSetDevice(e->device);
        const auto stream = e->stream;
        const auto mstream = e->mesh_stream;
        const auto ev1 = e->ev_ready;
        const auto ev2 = e->ev_mesh_done;
        if (stream) cudaStreamSynchronize(stream);
        if (mstream) cudaStreamSynchronize(mstream);
        if (e->graph) cudaGraphExecDestroy(e->graph);
        const int engine_dev = e->device;
        delete e;
        if (ev1) cudaEventDestroy(ev1);
        if (ev2) cudaEventDestroy(ev2);
        if (mstream) cudaStreamDestroy(mstream);
        if (stream) cudaStreamDestroy(stream);
        if (have_prev && dev != engine_dev) cudaSetDevice(dev);
    }
};

extern "C" int shellff_water_create(const Config* config, const Site* sites, const Water* water,
                                    const MeshInput* input, const double* moduli, const Particle* initial,
                                    const Extension* ext, const MolExtension* mol_ext, int device, void** handle) {
    shellff_cuda::DeviceGuard guard(device);
    if (guard.err) return guard.err;
    int dev = device;
    if (dev < 0) CUDA_OK(cudaGetDevice(&dev));
    std::unique_ptr<Engine, Release> e(new (std::nothrow) Engine);
    if (!e) return int(cudaErrorMemoryAllocation);
    e->device = dev;
    e->c = *config;
    e->input = *input;
    if (int rc = e->init(sites, water, moduli, initial, ext, mol_ext)) return rc;
    *handle = e.release();
    return 0;
}

extern "C" void shellff_water_destroy(Engine* e) {
    Release{}(e);
}

extern "C" int shellff_water_advance(Engine* e, int count, Status* out) {
    shellff_cuda::DeviceGuard guard(e->device);
    if (guard.err) return guard.err;
    return e->run(count, out);
}

extern "C" int shellff_water_read(Engine* e, int half_step, Particle* out) {
    shellff_cuda::DeviceGuard guard(e->device);
    if (guard.err) return guard.err;
    if (int rc = e->check_device()) return rc;
    const auto stream = e->stream;
    if (half_step) e->launch_drift();
    CUDA_OK(cudaGetLastError());
    CUDA_OK((half_step ? e->trial : e->state).download(out, e->c.n, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    return 0;
}

extern "C" int shellff_water_seed(Engine* e, const Particle* state, const Aux* aux, const Aux* recent,
                                  const Status* s) {
    shellff_cuda::DeviceGuard dev_guard(e->device);
    if (dev_guard.err) return dev_guard.err;
    if (int rc = e->check_device()) return rc;
    const auto stream = e->stream;
    StreamGuard guard{stream};
    const int n = e->c.n;
    CUDA_OK(e->state.upload(state, n, stream));
    CUDA_OK(e->stat.upload(s, 1, stream));
    if (aux) {
        CUDA_OK(e->aux.upload(aux, n, stream));
        CUDA_OK(e->recent.upload(recent, 2 * n, stream));
        if (e->d.local) seed_reference<<<(n + 127) / 128, 128, 0, stream>>>(e->d, e->c);
        CUDA_OK(cudaMemsetAsync(e->d.reference, 255, n * sizeof(V), stream));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    return 0;
}
} // namespace water_md
