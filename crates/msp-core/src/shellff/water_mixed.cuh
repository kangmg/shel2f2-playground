#pragma once
#include <type_traits>
// Up to max_species ShellFF site types give n_species^2 ordered radial curves.
// Tabulate them from the loaded model in double precision, then interpolate in float.
// Keep the home molecule exact: its exclusions change the polarization tensor.
namespace water_md {
constexpr int samples_per_bohr = 64;
constexpr int max_species = 64;
struct TableEntry {
    float4 coulomb, tensor;
    float4 penetration;
};
struct Examples {
    int idx[max_species];
};

__global__ void tabulate(Data d, Examples types, int n_species, int table_size, EwaldGeometry geo, Geometry disp,
                         TableEntry* table) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= table_size) return;
    const int i = types.idx[blockIdx.y / n_species], j = types.idx[blockIdx.y % n_species];
    if (i < 0 || j < 0) return;
    const auto& a = d.sites[i];
    const auto& b = d.sites[j];
    EwaldAtom left{}, right{};
    left.slater = a.slater;
    right.slater = b.slater;
    left.inv_sqrt_alpha = 1 / sqrt(a.alpha);
    right.inv_sqrt_alpha = 1 / sqrt(b.alpha);
    // Extend each smooth piece across the interpolation stencil. The actual
    // cutoffs are applied at the continuous distance, before lookup.
    geo.cutoff2 = 1e6;
    const double r = double(max(1, k)) / samples_per_bohr;
    const double axis[3] = {r, 0, 0};
    RealPair p{};
    const auto pen = radial_pair(p, r * r, left, right, geo, false, 1.);
    PairSum sr{};
    evaluate_pair<double>(short_atom(a), short_atom(b), disp, axis, r * r, false, sr);
    auto& out = table[blockIdx.y * table_size + k];
    out.coulomb = make_float4(p.coul, p.dcoul / r, p.dpen_i * b.core / r, p.dpen_j * a.core / r);
    out.tensor = make_float4(p.t3_mm, p.t5_mm, p.t7_mm, sr.gradient[0] / r);
    out.penetration = make_float4(b.core * pen.i, p.dcore * a.core * b.core / r, 0, 0);
}

// Cache one contiguous interpolation stencil per radius for the outer
// shell. The full table also contains charge and dipole coefficients.
__global__ void dispersion_table(Examples types, int n_species, int table_size, const TableEntry* table,
                                 float4* out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < 1 || k + 2 >= table_size || types.idx[blockIdx.y / n_species] < 0 ||
        types.idx[blockIdx.y % n_species] < 0)
        return;
    const int idx = blockIdx.y * table_size + k;
    out[idx] = make_float4(table[idx - 1].tensor.w, table[idx].tensor.w, table[idx + 1].tensor.w,
                           table[idx + 2].tensor.w);
}

__device__ inline float4 weights(float t) {
    const float u = 1 - t;
    return make_float4(-t * u * (2 - t) / 6, (1 + t) * u * (2 - t) / 2, (1 + t) * t * (2 - t) / 2,
                       -(1 + t) * t * u / 6);
}

__device__ inline float cubic(float a, float b, float c, float d, float4 w) {
    return a * w.x + b * w.y + c * w.z + d * w.w;
}
__device__ inline float4 interp(float4 a, float4 b, float4 c, float4 d, float4 w) {
    return make_float4(cubic(a.x, b.x, c.x, d.x, w), cubic(a.y, b.y, c.y, d.y, w), cubic(a.z, b.z, c.z, d.z, w),
                       cubic(a.w, b.w, c.w, d.w, w));
}

struct F {
    float x, y, z;
    __device__ F operator+(F b) const { return {x + b.x, y + b.y, z + b.z}; }
    __device__ F operator-(F b) const { return {x - b.x, y - b.y, z - b.z}; }
    __device__ F operator*(float f) const { return {x * f, y * f, z * f}; }
};
__device__ inline F xyz(float4 a) {
    return {a.x, a.y, a.z};
}
__device__ inline float dot(F a, F b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ inline F quad(const Moments& a, F v) {
    const float4 s = a.diag_xy;
    const float2 t = a.xz_yz;
    return {dot(F{s.x, s.w, t.x}, v), dot(F{s.w, s.y, t.y}, v), dot(F{t.x, t.y, s.z}, v)};
}

// Apply (t3 I - t5 vv^T) mu - t3 q v directly. The block is shared by
// the current and formal states and never written to global memory.
__device__ inline F apply_block(float t3, float t5, F v, F mu, float projection, float q) {
    return mu * t3 - v * (t5 * projection + t3 * q);
}

// A lane visits only a fraction of the row. Keep those partial sums in
// registers, converting to double before combining all 32 lanes.
template <class Partial> struct Accumulator {
    Partial phi, rhs, grad[3], mu[3], field[3], tensor[6];
    __device__ void gradient(F g) {
        grad[0] += g.x;
        grad[1] += g.y;
        grad[2] += g.z;
    }
    __device__ void flush(Data d, int i, int n) {
        const double potential = reduce(phi), formal = reduce(rhs);
        double gsum[3], msum[3], fsum[3], qsum[6];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            gsum[k] = reduce(grad[k]);
            msum[k] = reduce(mu[k]);
            fsum[k] = reduce(field[k]);
        }
#pragma unroll
        for (int k = 0; k < 6; ++k) qsum[k] = reduce(tensor[k]);
        if (threadIdx.x % 32) return;
        // Each warp owns an entire directed row. Molecule-local contributions
        // use the reference half-pair code in a separate ordered kernel.
        auto& g = d.deriv[i];
        d.fields[i] = potential;
        auto& s = d.summary[i];
        s.formal_phi = formal;
        for (int k = 0; k < 3; ++k) {
            g.gradient[k] += gsum[k];
            g.dipole[k] = msum[k];
            d.fields[n + 3 * i + k] = msum[k];
            s.formal_gradient[k] = fsum[k];
            g.quadrupole[k][k] = qsum[k];
            g.quadrupole[k][(k + 1) % 3] = g.quadrupole[(k + 1) % 3][k] = qsum[k + 3];
        }
    }
};

// The sign bit of a wrapped difference picks the nearest periodic image.
// Subtract before converting to float to preserve precision at cell faces.
__device__ inline F displacement(uint4 a, uint4 b, V box) {
    return {float(int(a.x - b.x)) * float(box.x * 0x1p-32), float(int(a.y - b.y)) * float(box.y * 0x1p-32),
            float(int(a.z - b.z)) * float(box.z * 0x1p-32)};
}

// The mixed fast path rounds distances. Use the original positions for
// cutoff decisions within a guard band larger than the worst rounding error.
__device__ inline bool inside(Data d, Config c, int i, int j, float r2, double radius) {
    const float cutoff = float(radius * radius);
    if (fabsf(r2 - cutoff) > 0.001f) return r2 < cutoff;
    const V dr = between(d, c, i, j);
    return dot(dr, dr) < radius * radius;
}

// For a compact cell the stencil visits most bins. A warp instead streams
// consecutive packed sites and compacts each 32-site tile with ballots.
// The rows are sorted by atom index and use no shared counters. Keep the
// spatial bins for larger systems, where a full sweep scales poorly.
__global__ void packed_neighbors(Data d, Config c) {
    if (!d.scratch->rebuild) return;
    const int i = blockIdx.x, lane = threadIdx.x;
    const uint4 a = d.packed[i];
    const int fragment = d.positions[i].fragment;
    const bool donor = d.sites[i].kind == 1;
    const unsigned lower = (1u << lane) - 1;
    int inner = 0, outer = 0, contacts = 0;
    for (int base = 0; base < c.n; base += 32) {
        const int j = base + lane;
        const uint4 b = j < c.n ? d.packed[j] : a;
        const F delta = displacement(a, b, c.box);
        const float r2 = dot(delta, delta);
        const bool pair =
            j < c.n && d.positions[j].fragment != fragment && inside(d, c, i, j, r2, c.rd + buffer_skin);
        const bool polar = pair && inside(d, c, i, j, r2, c.rc + buffer_skin);
        const bool transfer =
            donor && pair && d.sites[j].kind == -1 && inside(d, c, i, j, r2, c.r_off + buffer_skin);
        const unsigned near_mask = __ballot_sync(0xffffffff, polar);
        const unsigned far_mask = __ballot_sync(0xffffffff, pair && !polar);
        const unsigned ct_mask = __ballot_sync(0xffffffff, transfer);
        const int next_inner = inner + __popc(near_mask);
        const int next_outer = outer + __popc(far_mask);
        if (pair && next_inner + next_outer <= c.capacity) {
            const int slot =
                polar ? inner + __popc(near_mask & lower) : c.capacity - 1 - outer - __popc(far_mask & lower);
            d.neighbors[i * c.capacity + slot] = j;
        }
        if (transfer) {
            const int slot = contacts + __popc(ct_mask & lower);
            if (slot < ct_capacity) {
                d.contacts[i * ct_capacity + slot] = j;
                atomicAdd(d.ct_count + j, 1);
            }
        }
        inner = next_inner;
        outer = next_outer;
        contacts += __popc(ct_mask);
    }
    if (!lane) {
        const bool overflow = inner + outer > c.capacity || contacts > ct_capacity;
        if (overflow) atomicExch(&d.scratch->invalid, 2);
        d.reference[i] = load(d.atoms[i].position);
        d.degree[i] = overflow ? 0 : inner;
        d.outer[i] = overflow ? 0 : outer;
        if (donor) {
            const int o = c.mol_active ? -1 : d.sites[i].oxygen;
            d.ct_count[i] = min(contacts, ct_capacity) + (o >= 0);
            if (o >= 0) atomicAdd(d.ct_count + o, 1);
        }
    }
}

template <class Partial>
__device__ inline void accumulate(Accumulator<Partial>& sum, Data d, int i, int j, F v, bool polar,
                                  const TableEntry* tab, float4 w) {
    const float4 b = interp(tab[-1].tensor, tab[0].tensor, tab[1].tensor, tab[2].tensor, w);
    if (!polar) {
        sum.gradient(v * b.w);
        return;
    }
    const float4 a = interp(tab[-1].coulomb, tab[0].coulomb, tab[1].coulomb, tab[2].coulomb, w);
    const float4 p = interp(tab[-1].penetration, tab[0].penetration, tab[1].penetration, tab[2].penetration, w);
    const auto& left = d.moments[i];
    const auto& right = d.moments[j];
    const float qi = left.total_q.w, qj = right.total_q.w, q0 = right.permanent_q0.w;
    const F ti = xyz(left.total_q), tj = xyz(right.total_q), perm = xyz(right.permanent_q0);
    const float di = dot(ti, v), dj = dot(tj, v), dp = dot(perm, v);
    const F li = quad(left, v), lj = quad(right, v);
    const float vi = dot(v, li), vj = dot(v, lj);
    // Intermolecular Thole tensors coincide for induced and permanent
    // dipoles. Contract the total moments once. Keep a second field for
    // normalization of the XL residual at the formal charges.
    const float offset = p.x + b.y * vj / 3;
    sum.phi += a.x * qj + b.x * dj + offset;
    sum.rhs += a.x * q0 + b.x * dp + offset;
    const F gm = apply_block(b.x, b.y, v, tj, dj, qj);
    const F field = apply_block(b.x, b.y, v, perm, dp, q0);
    sum.mu[0] += gm.x;
    sum.mu[1] += gm.y;
    sum.mu[2] += gm.z;
    sum.field[0] += field.x;
    sum.field[1] += field.y;
    sum.field[2] += field.z;
    const float radial = qi * qj * a.y + qi * a.z + qj * a.w + p.y + b.w +
                         b.y * (qj * di - qi * dj - dot(ti, tj)) + b.z * (di * dj - (qi * vj + qj * vi) / 3);
    sum.gradient(v * radial + (tj * qi - ti * qj) * b.x - (tj * di + ti * dj) * b.y +
                 (li * qj + lj * qi) * (2 * b.y / 3));
    const float h = qj * b.y / 3;
    sum.tensor[0] += h * v.x * v.x;
    sum.tensor[1] += h * v.y * v.y;
    sum.tensor[2] += h * v.z * v.z;
    sum.tensor[3] += h * v.x * v.y;
    sum.tensor[4] += h * v.y * v.z;
    sum.tensor[5] += h * v.z * v.x;
}

template <class Partial>
__device__ inline void full_pair(Accumulator<Partial>& sum, Data d, Config c, int i, int j, V delta,
                                 const TableEntry* table) {
    const double r2 = dot(delta, delta);
    if (r2 >= c.rd * c.rd) return;
    if (r2 < 0.25) {
        atomicExch(&d.scratch->invalid, 3);
        return;
    }
    const double x = sqrt(r2) * samples_per_bohr;
    const int k = int(x);
    const auto* tab = table + (c.n_species * d.positions[i].species + d.positions[j].species) * c.table_size + k;
    accumulate(sum, d, i, j, {float(delta.x), float(delta.y), float(delta.z)}, r2 < c.rc * c.rc, tab,
               weights(float(x - k)));
}

// Outside rc + skin at rebuild, no pair can enter rc before the next
// rebuild. Only repulsion and dispersion remain, with the usual exact rd
// test. Never approximate the electric field by dropping a small coefficient.
__global__ void outer_forces(Data d, Config c, const float4* table) {
    const int i = blockIdx.x;
    const int count = d.outer[i];
    const auto* row = d.neighbors + (i + 1) * c.capacity - count;
    const auto a = d.packed[i];
    V sum{};
    for (int idx = threadIdx.x; idx < count; idx += 32) {
        const int j = row[idx];
        const auto b = d.packed[j];
        const F v = displacement(a, b, c.box);
        const float r2 = dot(v, v);
        if (!inside(d, c, i, j, r2, c.rd)) continue;
        const float x = sqrtf(r2) * samples_per_bohr;
        const int k = int(x);
        const float4 p = table[(c.n_species * a.w + b.w) * c.table_size + k];
        const float f = cubic(p.x, p.y, p.z, p.w, weights(x - k));
        sum = sum + V{v.x * f, v.y * f, v.z * f};
    }
    sum = {reduce(sum.x), reduce(sum.y), reduce(sum.z)};
    if (!threadIdx.x) (load(d.deriv[i].gradient) + sum).store(d.deriv[i].gradient);
}

template <bool Multiple> __global__ void directed(Data d, Config c, const TableEntry* table) {
    const int i = blockIdx.x;
    Accumulator<std::conditional_t<Multiple, double, float>> sum{};
    const auto a = Multiple ? uint4{} : d.packed[i];
    for (int k = threadIdx.x; k < d.degree[i]; k += 32) {
        const int j = d.neighbors[i * c.capacity + k];
        if constexpr (!Multiple) {
            const auto b = d.packed[j];
            const F delta = displacement(a, b, c.box);
            const float r2 = dot(delta, delta);
            // Inner rows end at rc + skin. No pair can reach rd before
            // the next rebuild. Keep the exact path for very close contacts.
            if (r2 < 4.f || r2 >= float(c.rd * c.rd)) {
                full_pair(sum, d, c, i, j, between(d, c, i, j), table);
                continue;
            }
            const float x = sqrtf(r2) * samples_per_bohr;
            const int bin = int(x);
            const auto* tab = table + (c.n_species * a.w + b.w) * c.table_size + bin;
            accumulate(sum, d, i, j, delta, inside(d, c, i, j, r2, c.rc), tab, weights(x - bin));
        } else {
            const V v = between(d, c, i, j);
            const bool home = d.positions[i].fragment == d.positions[j].fragment;
            const V l = c.box;
            for (int x = __double2int_ru((v.x - c.rd) / l.x); x <= __double2int_rd((v.x + c.rd) / l.x); ++x)
                for (int y = __double2int_ru((v.y - c.rd) / l.y); y <= __double2int_rd((v.y + c.rd) / l.y); ++y)
                    for (int z = __double2int_ru((v.z - c.rd) / l.z); z <= __double2int_rd((v.z + c.rd) / l.z);
                         ++z) {
                        if (home && x == 0 && y == 0 && z == 0) continue;
                        full_pair(sum, d, c, i, j, {v.x - x * l.x, v.y - y * l.y, v.z - z * l.z}, table);
                    }
        }
    }
    sum.flush(d, i, c.n);
}

__global__ void home_pairs(Data d, Config c, EwaldGeometry geo) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * c.waters) return;
    const auto& w = d.water[idx / 3];
    const int i = idx % 3 == 2 ? w.h[0] : w.o, j = w.h[idx % 3 == 0 ? 0 : 1];
    const V v = between(d, c, i, j);
    const double r2 = dot(v, v);
    if (!(r2 > 0)) return;
    RealPair p{};
    p.i = i;
    p.j = j;
    v.store(p.d);
    const auto& a = d.atoms[i];
    const auto& b = d.atoms[j];
    const auto pen = radial_pair(p, r2, a, b, geo, true, 0.);
    add_summary(d.summary, a, b, p, pen);
    add_pair_field(p, d.q, &d.mu[0][0], true, d.fields, d.fields + c.n);
    EwaldVirial unused{};
    pair_derivatives(p, d.atoms, d.q, d.mu, d.total, true, d.deriv, unused);
}
} // namespace water_md
