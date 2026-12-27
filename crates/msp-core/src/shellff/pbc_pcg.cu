#include <cub/cub.cuh>
#include <cmath>
#include <cstddef>
#include <memory>
#include <new>
#include <unordered_map>

#include "cuda_device.cuh"
#include "pbc_pcg_kernels.cuh"

struct SolveInput {
    int atoms, real_pairs, edges, dipoles, max_steps, corrector;
    double tolerance;
    const void* ewald;
    const SplitEdge* split;
    const double* diag_q;
    const double* diag_mu;
    const double* rhs;
    const double* inv_diag;
    const double* formal;
};

struct SolveOutput {
    int iterations, converged;
};

static_assert(sizeof(MeshShape) == 88 && sizeof(Spline) == 360);
static_assert(sizeof(RealPair) == 136 && offsetof(RealPair, d) == 16 && offsetof(RealPair, t3_pol) == 112);
static_assert(sizeof(SplitEdge) == 16);
static_assert(sizeof(SolveInput) == 88 && sizeof(SolveOutput) == 8);

extern "C" const RealPair* shellff_cuda_ewald_pairs(const void* handle);
extern "C" int shellff_cuda_ewald_device(const void* handle);

namespace {

constexpr int threads = 128;
int blocks(int n) { return (n + threads - 1) / threads; }
int warp_blocks(int n) { return blocks(32 * n); }

struct DotTerms {
    const double* a;
    const double* b;
    const double* c;
    __host__ __device__ Dots operator()(int i) const { return {a[i] * b[i], a[i] * c[i]}; }
};
using DotIterator = cub::TransformInputIterator<Dots, DotTerms, cub::CountingInputIterator<int>>;

struct Work {
    int device = -1;
    cudaStream_t stream = nullptr;
    cufftHandle forward = 0, inverse = 0;
    MeshShape mesh;
    unsigned char* storage = nullptr;
    void* cub_storage = nullptr;
    std::size_t offset = 0, capacity = 0, cub_bytes = 0;
    Spline* splines;
    const RealPair* pairs;
    SplitEdge* edges;
    int *offsets, *degree;
    Radial* radial;
    Polar* polar;
    double *influence, *grid, *diag_q, *diag_mu, *q, *potential;
    double *b, *inv_diag, *x, *h, *r, *z, *p;
    double *saved_phi, *saved_mu;
    cufftDoubleComplex* frequency;
    Dots* dots;
    PcgState* state;
    PcgState* host_state = nullptr;

    ~Work() {
        if (device < 0) return;
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
        if (storage) cudaFree(storage);
        if (cub_storage) cudaFree(cub_storage);
        if (host_state) cudaFreeHost(host_state);
        if (previous != device) cudaSetDevice(previous);
    }

    template <class T> T* slice(std::size_t count) {
        const auto alignment = alignof(T);
        offset = (offset + alignment - 1) & ~(alignment - 1);
        auto* ptr = reinterpret_cast<T*>(storage + offset);
        offset += sizeof(T) * count;
        return ptr;
    }

    template <class T> cudaError_t upload(T* dst, const T* src, std::size_t count) {
        if (count == 0) return cudaSuccess;
        return cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyHostToDevice, stream);
    }
};

int select_work(int device, Work*& active) {
    thread_local std::unordered_map<int, std::unique_ptr<Work>> cached_by_device;
    auto& slot = cached_by_device[device];
    if (!slot) {
        slot.reset(new (std::nothrow) Work);
        if (!slot) return int(cudaErrorMemoryAllocation);
        slot->device = device;
    }
    active = slot.get();
    return 0;
}

template <class T> int reserve(T*& data, std::size_t& capacity, std::size_t bytes) {
    if (bytes <= capacity) return 0;
    if (data) {
        const auto rc = cudaFree(data);
        data = nullptr;
        capacity = 0;
        CUDA_OK(rc);
    }
    CUDA_OK(cudaMalloc(&data, bytes));
    capacity = bytes;
    return 0;
}

int prepare_fft(DeviceMesh& w, const int* d) {
    if (w.fft_dims[0] == d[0] && w.fft_dims[1] == d[1] && w.fft_dims[2] == d[2]) return 0;
    w.fft_dims[0] = w.fft_dims[1] = w.fft_dims[2] = 0;
    if (w.forward) {
        FFT_OK(cufftDestroy(w.forward));
        w.forward = 0;
    }
    if (w.inverse) {
        FFT_OK(cufftDestroy(w.inverse));
        w.inverse = 0;
    }
    FFT_OK(cufftPlan3d(&w.forward, d[0], d[1], d[2], CUFFT_D2Z));
    FFT_OK(cufftPlan3d(&w.inverse, d[0], d[1], d[2], CUFFT_Z2D));
    FFT_OK(cufftSetStream(w.forward, w.stream));
    FFT_OK(cufftSetStream(w.inverse, w.stream));
    for (int i = 0; i < 3; ++i) w.fft_dims[i] = d[i];
    return 0;
}

int allocate(Work& w, const SolveInput& v, int n, const double* guess) {
    const std::size_t a = v.atoms, p = v.max_steps ? v.real_pairs : 0, e = v.edges;
    const auto bytes = e * sizeof(SplitEdge) +
        (a + 1) * 2 * sizeof(int) + p * 2 * (sizeof(Radial) + sizeof(Polar)) +
        (a * (v.corrector ? 8 : 4) + n * std::size_t(7)) * sizeof(double) +
        sizeof(Dots) + sizeof(PcgState) + 512;  // Typed slice alignment.
    if (!w.host_state) CUDA_OK(cudaMallocHost(&w.host_state, sizeof(PcgState)));
    if (int rc = reserve(w.storage, w.capacity, bytes > w.capacity ? bytes + bytes / 8 : bytes)) return rc;
    w.offset = 0;

    w.pairs = shellff_cuda_ewald_pairs(v.ewald);
    w.edges = w.slice<SplitEdge>(e);
    w.offsets = w.slice<int>(a + 1);
    w.degree = w.slice<int>(a + 1);
    w.radial = w.slice<Radial>(p * 2);
    w.polar = w.slice<Polar>(p * 2);
    w.diag_q = w.slice<double>(a);
    w.diag_mu = w.slice<double>(a);
    w.q = w.slice<double>(a);
    w.potential = w.slice<double>(a);
    w.b = w.slice<double>(n);
    w.inv_diag = w.slice<double>(n);
    w.x = w.slice<double>(n);
    w.h = w.slice<double>(n);
    w.r = w.slice<double>(n);
    w.z = w.slice<double>(n);
    w.p = w.slice<double>(n);
    if (v.corrector) {
        w.saved_phi = w.slice<double>(a);
        w.saved_mu = w.slice<double>(3 * a);
    }
    w.dots = w.slice<Dots>(1);
    w.state = w.slice<PcgState>(1);

    CUDA_OK(w.upload(w.edges, v.split, e));
    CUDA_OK(w.upload(w.diag_q, v.diag_q, a));
    if (v.dipoles) CUDA_OK(w.upload(w.diag_mu, v.diag_mu, a));
    CUDA_OK(w.upload(w.x, guess, n));
    if (!v.max_steps) return 0;

    std::size_t scan_bytes = 0, dot_bytes = 0;
    DotIterator terms(cub::CountingInputIterator<int>(0), DotTerms{w.r, w.r, w.z});
    CUDA_OK(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, w.degree, w.offsets, a + 1, w.stream));
    CUDA_OK(cub::DeviceReduce::Sum(nullptr, dot_bytes, terms, w.dots, n ? n : 1, w.stream));
    const auto cub_bytes = scan_bytes > dot_bytes ? scan_bytes : dot_bytes;
    if (int rc = reserve(w.cub_storage, w.cub_bytes, cub_bytes ? cub_bytes : 1)) return rc;

    CUDA_OK(w.upload(w.b, v.rhs, n));
    CUDA_OK(w.upload(w.inv_diag, v.inv_diag, n));

    CUDA_OK(cudaMemsetAsync(w.degree, 0, (a + 1) * sizeof(int), w.stream));
    if (p) count_rows<<<blocks(v.real_pairs), threads, 0, w.stream>>>(w.pairs, v.real_pairs, w.degree);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cub::DeviceScan::ExclusiveSum(w.cub_storage, w.cub_bytes, w.degree, w.offsets, a + 1, w.stream));
    CUDA_OK(cudaMemcpyAsync(w.degree, w.offsets, a * sizeof(int), cudaMemcpyDeviceToDevice, w.stream));
    if (p) pack_rows<<<blocks(v.real_pairs), threads, 0, w.stream>>>(w.pairs, v.real_pairs, w.degree, w.radial, w.polar);
    return cudaGetLastError();
}

int apply_atoms(Work& w, const SolveInput& v, const double* mu, int nr, int nf) {
    double* out_mu = w.h + v.edges;
    const int atom_blocks = warp_blocks(v.atoms);
    if (v.max_steps == 0) {
        field_diagonal<<<blocks(v.atoms), threads, 0, w.stream>>>(
            w.diag_q, w.diag_mu, w.q, mu, v.atoms, v.dipoles, w.potential, out_mu);
        if (v.real_pairs) field_pairs<<<blocks(v.real_pairs), threads, 0, w.stream>>>(
            w.pairs, v.real_pairs, w.q, mu, v.dipoles, w.potential, out_mu);
    } else {
        real_matvec<<<atom_blocks, threads, 0, w.stream>>>(w.radial, w.polar, w.offsets,
            w.diag_q, w.diag_mu, w.q, mu, v.atoms, v.dipoles, w.potential, out_mu);
    }
    CUDA_OK(cudaMemsetAsync(w.grid, 0, nr * sizeof(double), w.stream));
    if (w.mesh.order == 4) {
        spread_mesh<4><<<atom_blocks, threads, 0, w.stream>>>(w.splines, w.q, mu, w.mesh, v.atoms, v.dipoles, w.grid);
    } else {
        spread_mesh<6><<<atom_blocks, threads, 0, w.stream>>>(w.splines, w.q, mu, w.mesh, v.atoms, v.dipoles, w.grid);
    }
    CUDA_OK(cudaGetLastError());
    // The influence is real and even. This forward/inverse convention and lack
    // of normalization produce the same convolution as the Rust inverse/forward pair.
    FFT_OK(cufftExecD2Z(w.forward, w.grid, w.frequency));
    apply_influence<<<blocks(nf), threads, 0, w.stream>>>(w.frequency, w.influence, nf);
    FFT_OK(cufftExecZ2D(w.inverse, w.frequency, w.grid));
    if (w.mesh.order == 4) {
        gather_mesh<4><<<atom_blocks, threads, 0, w.stream>>>(w.splines, w.grid, w.mesh, v.atoms, v.dipoles, w.potential, out_mu);
    } else {
        gather_mesh<6><<<atom_blocks, threads, 0, w.stream>>>(w.splines, w.grid, w.mesh, v.atoms, v.dipoles, w.potential, out_mu);
    }
    return cudaGetLastError();
}

int apply(Work& w, const SolveInput& v, const double* vector, int nr, int nf) {
    CUDA_OK(cudaMemsetAsync(w.q, 0, v.atoms * sizeof(double), w.stream));
    if (v.edges) spread_split<<<blocks(v.edges), threads, 0, w.stream>>>(w.edges, vector, v.edges, w.q);
    if (int rc = apply_atoms(w, v, vector + v.edges, nr, nf)) return rc;
    if (v.edges) gather_split<<<blocks(v.edges), threads, 0, w.stream>>>(w.edges, vector, w.potential, v.edges, w.h);
    return cudaGetLastError();
}

int reduce_dots(Work& work, int n, DotTerms dot) {
    DotIterator terms(cub::CountingInputIterator<int>(0), dot);
    return cub::DeviceReduce::Sum(work.cub_storage, work.cub_bytes, terms, work.dots, n, work.stream);
}

int prepare_direction(Work& w, int n, double target, int max_steps) {
    if (int rc = reduce_dots(w, n, {w.r, w.r, w.z})) return rc;
    assess_residual<<<1, 1, 0, w.stream>>>(w.state, w.dots, target, max_steps);
    search_direction<<<blocks(n), threads, 0, w.stream>>>(w.z, w.state, n, w.p);
    return cudaGetLastError();
}

int solve(const SolveInput& v, double* x, SolveOutput& out, double* potential, double* out_mu) {
    const int n = v.edges + (v.dipoles ? 3 * v.atoms : 0);
    // An extended-dynamics frame only needs the fields at the supplied state.
    // Keep its input intact even for a vanishing right-hand side.
    const bool fields_only = v.max_steps == 0;
    double b2 = 0.0;
    if (!fields_only) {
        for (int i = 0; i < n; ++i) b2 += v.rhs[i] * v.rhs[i];
    }
    if (v.atoms == 0) {
        out = {0, 1};
        return 0;
    }
    if (!fields_only && b2 == 0.0) {
        for (int i = 0; i < n; ++i) x[i] = 0.0;
        if (v.corrector) {
            for (int i = 0; i < v.atoms; ++i) potential[i] = 0.0;
            if (v.dipoles) for (int i = 0; i < 3 * v.atoms; ++i) out_mu[i] = 0.0;
            out = {0, 1};
            return 0;
        }
    }
    const double target = v.tolerance * std::sqrt(b2);
    const int device = shellff_cuda_ewald_device(v.ewald);
    shellff_cuda::DeviceGuard dev_guard(device);
    if (dev_guard.err) return dev_guard.err;
    auto& mesh = shellff_cuda_ewald_mesh(v.ewald);
    const int nr = mesh.nr, nf = mesh.nf;
    Work* active = nullptr;
    if (int rc = select_work(device, active)) return rc;
    Work& w = *active;
    w.stream = mesh.stream;
    w.forward = mesh.forward;
    w.inverse = mesh.inverse;
    w.mesh = mesh.input.shape;
    w.grid = mesh.grid.data;
    w.frequency = mesh.frequency.data;
    w.influence = mesh.influence.data;
    w.splines = mesh.splines.data;
    // Complete transfers before Rust releases its slices, including on errors.
    const StreamGuard guard{w.stream};
    if (int rc = allocate(w, v, n, x)) return rc;
    out = {0, int(!fields_only)};
    if (b2 != 0.0) {
        if (int rc = apply(w, v, w.x, nr, nf)) return rc;
        if (v.corrector) {
            CUDA_OK(cudaMemcpyAsync(w.saved_phi, w.potential, v.atoms * sizeof(double), cudaMemcpyDeviceToDevice, w.stream));
            if (v.dipoles) CUDA_OK(cudaMemcpyAsync(w.saved_mu, w.h + v.edges, 3 * v.atoms * sizeof(double), cudaMemcpyDeviceToDevice, w.stream));
        }
        CUDA_OK(cudaMemsetAsync(w.state, 0, sizeof(PcgState), w.stream));
        start_pcg<<<blocks(n), threads, 0, w.stream>>>(w.b, w.h, w.inv_diag, n, w.r, w.z, w.p);
        if (int rc = prepare_direction(w, n, target, v.max_steps)) return rc;

        // The GPU checks the residual every iteration and stops modifying state
        // immediately. Polling in pairs amortizes host synchronization.
        int submitted = 0;
        do {
            for (int step = 0; step < 2 && submitted < v.max_steps; ++step, ++submitted) {
                if (int rc = apply(w, v, w.p, nr, nf)) return rc;
                if (int rc = reduce_dots(w, n, {w.p, w.h, w.h})) return rc;
                choose_step<<<1, 1, 0, w.stream>>>(w.state, w.dots);
                if (v.corrector) {
                    accumulate_fields<<<blocks(v.atoms), threads, 0, w.stream>>>(
                        w.potential, w.h + v.edges, w.state, v.atoms, v.dipoles, w.saved_phi, w.saved_mu);
                }
                update_pcg<<<blocks(n), threads, 0, w.stream>>>(w.p, w.h, w.inv_diag, w.state, n, w.x, w.r, w.z);
                if (int rc = prepare_direction(w, n, target, v.max_steps)) return rc;
            }
            CUDA_OK(cudaMemcpyAsync(w.host_state, w.state, sizeof(PcgState), cudaMemcpyDeviceToHost, w.stream));
            if (v.corrector && submitted == v.max_steps) break;
            CUDA_OK(cudaStreamSynchronize(w.stream));
        } while (w.host_state->status == running);
    }
    if (!v.corrector) {
        CUDA_OK(w.upload(w.q, v.formal, v.atoms));
        if (v.edges) spread_split<<<blocks(v.edges), threads, 0, w.stream>>>(w.edges, w.x, v.edges, w.q);
        if (int rc = apply_atoms(w, v, w.x + v.edges, nr, nf)) return rc;
    }
    if (n && !fields_only) CUDA_OK(cudaMemcpyAsync(x, w.x, n * sizeof(double), cudaMemcpyDeviceToHost, w.stream));
    CUDA_OK(cudaMemcpyAsync(potential, v.corrector ? w.saved_phi : w.potential, v.atoms * sizeof(double), cudaMemcpyDeviceToHost, w.stream));
    if (v.dipoles) CUDA_OK(cudaMemcpyAsync(out_mu, v.corrector ? w.saved_mu : w.h + v.edges, 3 * v.atoms * sizeof(double), cudaMemcpyDeviceToHost, w.stream));
    CUDA_OK(cudaStreamSynchronize(w.stream));
    if (b2 != 0.0) out = {w.host_state->iterations, int(w.host_state->status == converged)};
    return 0;
}

}  // namespace

extern "C" int shellff_cuda_solve_pcg(
    const SolveInput* input, double* x, SolveOutput* output, double* potential, double* out_mu
) {
    return solve(*input, x, *output, potential, out_mu);
}

#include "pbc_mesh_ops.cuh"
