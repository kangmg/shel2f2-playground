#pragma once
#include <curand_kernel.h>
#include "water_forces.cuh"
#include "water_neighbors.cuh"
#include "water_mixed.cuh"

namespace water_md {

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

// With r-RESPA, ions have no fast force. The water kernel owns O and H.
__global__ void drift(Data d, Config c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n || (c.inner_steps > 1 && d.sites[i].species < 2)) return;
    auto a = d.state[i];
    const double m = d.sites[i].mass;
    a.v = a.v + a.f * (0.5 * c.dt / m);
    if (c.decay == 1)
        a.r = a.r + a.v * c.dt;
    else
        for (int k = 0; k < c.inner_steps; ++k)
            move_particle<true>(a, c, i, m, c.dt / c.inner_steps, d.status->step * c.inner_steps + k);
    d.trial[i] = a;
}

// Solve the two covalent transfer equations of an isolated water at its
// current geometry. This gives a coordinate-dependent reference potential,
// not the charges used for forces. The full residual still includes all
// neighbors, mutual polarization, the field and the periodic mesh.
__device__ inline void local_potential(Data d, Config c, const Water& w, const V* u, const V* b,
                                       const double* r, const double* t, double* out) {
    const Site& o = d.sites[w.o];
    const double angle = -(dot(b[0], b[1]) - w.cos0) / w.sin0;
    const double bend = tanh(angle / c.angle_width);
    const V hh = u[0] - u[1];
    const double length = sqrt(dot(hh, hh));
    double val[3], dv[3];
    slater_values(d.sites[w.h[0]].slater, d.sites[w.h[1]].slater, length, 1 / length, val, dv);
    const double vhh = val[0];
    double v[2], diag[2], rhs[2];
    for (int k = 0; k < 2; ++k) {
        const Site& h = d.sites[w.h[k]];
        slater_values(o.slater, h.slater, r[k], 1 / r[k], val, dv);
        v[k] = val[0];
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
template <bool Bath> __global__ void respa_water(Data d, Config c) {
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
                local_potential(d, c, w, u, b, r, t, d.local + (end ? 0 : c.n));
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
    d.aux[i].mu.store(d.mu[i]);
    d.aux[i].mu.store(d.total[i]);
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
    const double r = sqrt(w.r2 / (w.b2 == 0 ? 1 : w.b2));
    if (w.invalid == 3)
        s.error = 1;
    else if (w.invalid || !isfinite(r) || !isfinite(w.b2))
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
    a.v = a.v + a.f * (0.5 * c.dt / d.sites[i].mass);
    a.q = d.q[i];
    d.state[i] = a;

    // Same six-frame dissipative Verlet recurrence as xl::History.
    const Aux y = d.aux[i], prev = d.recent[i], response = d.response[i];
    // The local reference removes the stiff OH charge response. Give the
    // dipoles a separate auxiliary frequency. During the three unfiltered
    // startup steps compensate for missing curvature in the PCG seed.
    const double mu_gain = c.xl * (d.local ? (d.status->age < 5 ? 3.0 : 2.25) : 1.0);
    Aux next{y.a + (y.a - prev.a) + c.xl * (response.a - trial_potential(d, i)),
             y.mu + (y.mu - prev.mu) - response.mu * (mu_gain * d.sites[i].alpha)};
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
    cudaGraphExec_t graph = nullptr;
    Data d{};
    Config c{};
    MeshInput input{};
    DeviceMesh mesh;
    Buffer<Site> sites;
    Buffer<TableEntry> table;
    Buffer<float4> dispersion;
    EwaldGeometry geo{};
    Geometry disp{};
    Buffer<Water> water;
    Buffer<Particle> state, trial;
    Buffer<Aux> aux, recent, resp;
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
    Buffer<EwaldSummary> summary;
    Buffer<EwaldDerivatives> deriv;
    Buffer<double> q, fields, rhs;
    Buffer<Vector> mu, total;

    int check_device() const {
        int dev;
        CUDA_OK(cudaGetDevice(&dev));
        return dev == device ? 0 : int(cudaErrorInvalidDevice);
    }

    int init(const Site* s, const Water* w, const double* moduli, const Particle* start) {
        CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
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
            if (c.rd != 22 || c.rc != 16) return int(cudaErrorInvalidValue);
            Examples types{{-1, -1, -1, -1}};
            for (int i = 0; i < c.n; ++i) {
                const Site& a = s[i];
                int& index = types.idx[a.species];
                if (index < 0) index = i;
                const Site& b = s[index];
                if (a.slater != b.slater || a.core != b.core || a.alpha != b.alpha || a.rep != b.rep ||
                    a.sqrt_c6 != b.sqrt_c6 || a.sqrt_q != b.sqrt_q)
                    return int(cudaErrorInvalidValue);
            }
            if (int rc = table.reserve(16 * table_size)) return rc;
            if (int rc = dispersion.reserve(16 * table_size)) return rc;
            tabulate<<<dim3((table_size + 127) / 128, 16), 128, 0, stream>>>(d, types, geo, disp, table.data);
            dispersion_table<<<dim3((table_size + 127) / 128, 16), 128, 0, stream>>>(types, table.data,
                                                                                     dispersion.data);
            CUDA_OK(cudaGetLastError());
        }
        mesh.stream = stream;
        mesh.trial_fields = d.fields;
        mesh.merge_reference = true;
        const auto& m = input.shape.dims;
        const size_t count = m[0] + m[1] + m[2];
        if (int rc = mesh.moduli.reserve(count)) return rc;
        CUDA_OK(mesh.moduli.upload(moduli, count, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        return 0;
    }

    void launch_drift() {
        drift<<<(c.n + 127) / 128, 128, 0, stream>>>(d, c);
        if (c.inner_steps == 1) return;
        const int nw = (c.waters + 31) / 32;
        if (c.decay == 1)
            respa_water<false><<<nw, 32, 0, stream>>>(d, c);
        else
            respa_water<true><<<nw, 32, 0, stream>>>(d, c);
    }

    int record() {
        const int n = c.n, blocks = (n + 127) / 128, nw = (c.waters + 127) / 128;
        CUDA_OK(cudaMemsetAsync(d.scratch, 0, sizeof(Scratch), stream));
        CUDA_OK(cudaMemsetAsync(d.deriv, 0, n * sizeof(EwaldDerivatives), stream));
        CUDA_OK(cudaMemsetAsync(d.summary, 0, n * sizeof(EwaldSummary), stream));
        CUDA_OK(cudaMemsetAsync(d.fields, 0, 4 * n * sizeof(double), stream));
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
        row_offsets<false><<<1, scan_threads, 0, stream>>>(d, c);
        index_contacts<<<n, 32, 0, stream>>>(d);
        water_geometry<<<nw, 128, 0, stream>>>(d, c);
        contacts<<<n, 32, 0, stream>>>(d, c);
        gather_transfers<false><<<n, 32, 0, stream>>>(d);
        const bool multi = fmin(c.box.x, fmin(c.box.y, c.box.z)) < 2 * fmax(c.rc, c.rd);
        if (c.mixed) {
            if (!d.packed)
                directed<true><<<n, 32, 0, stream>>>(d, c, table.data);
            else {
                directed<false><<<n, 32, 0, stream>>>(d, c, table.data);
                outer_forces<<<n, 32, 0, stream>>>(d, c, dispersion.data);
            }
            home_pairs<<<(3 * c.waters + 127) / 128, 128, 0, stream>>>(d, c, geo);
        } else if (multi)
            pairs<true><<<n, 64, 0, stream>>>(d, c, geo, disp);
        else
            pairs<false><<<n, 64, 0, stream>>>(d, c, geo, disp);
        CUDA_OK(cudaGetLastError());
        if (c.mixed) {
            if (int rc = mesh.water_forces(input, d.atoms, n, d.q, d.total, d.summary, d.deriv)) return rc;
        } else {
            if (int rc = mesh.prepare(input, d.atoms, n, d.summary)) return rc;
            if (int rc = mesh.gradients(d.atoms, n, d.q, d.total, true, d.deriv, nullptr)) return rc;
        }
        response<<<blocks, 128, 0, stream>>>(d, c);
        edge_gradients<<<n, 32, 0, stream>>>(d, c);
        gather_transfers<true><<<n, 32, 0, stream>>>(d);
        water_gradients<<<nw, 128, 0, stream>>>(d, c);
        validate<<<blocks, 128, 0, stream>>>(d, c);
        decide<<<1, 1, 0, stream>>>(d, c);
        commit<<<blocks, 128, 0, stream>>>(d, c);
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
        cudaGetDevice(&dev);
        if (dev != e->device) cudaSetDevice(e->device);
        const auto stream = e->stream;
        if (stream) cudaStreamSynchronize(stream);
        if (e->graph) cudaGraphExecDestroy(e->graph);
        delete e;
        if (stream) cudaStreamDestroy(stream);
        cudaSetDevice(dev);
    }
};

extern "C" int shellff_water_create(const Config* config, const Site* sites, const Water* water,
                                    const MeshInput* input, const double* moduli, const Particle* initial,
                                    void** handle) {
    int dev;
    CUDA_OK(cudaGetDevice(&dev));
    std::unique_ptr<Engine, Release> e(new (std::nothrow) Engine);
    if (!e) return int(cudaErrorMemoryAllocation);
    e->device = dev;
    e->c = *config;
    e->input = *input;
    if (int rc = e->init(sites, water, moduli, initial)) return rc;
    *handle = e.release();
    return 0;
}

extern "C" void shellff_water_destroy(Engine* e) {
    Release{}(e);
}

extern "C" int shellff_water_advance(Engine* e, int count, Status* out) {
    return e->run(count, out);
}

extern "C" int shellff_water_read(Engine* e, int half_step, Particle* out) {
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
