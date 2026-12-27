#include <cub/device/device_scan.cuh>
#include <climits>
#include <memory>
#include <new>
#include <unordered_map>
#include "cuda_device.cuh"
#include "pbc_ewald_setup.cuh"
#include "pbc_ewald_gradient.cuh"

namespace {
struct Buffers {
    Buffer<EwaldAtom> atoms;
    Buffer<NearPair> near;
    Buffer<int> near_offsets, invalid;
    Buffer<int64_t> counts, starts, thread_counts;
    Buffer<unsigned char> scan;
    Buffer<RealPair> pairs;
    Buffer<EwaldSummary> summaries;
    Buffer<double> charge, trial, fields;
    Buffer<Vector> induced, total;
    Buffer<EwaldDerivatives> derivatives;
    Buffer<EwaldVirial> virial;
};

struct Work {
    int device;
    int n = 0, pair_count = 0;
    bool polarize = false;
    cudaStream_t stream = nullptr;
    Buffers buffers;
    DeviceMesh mesh;
    verlet::List candidates;

    explicit Work(int dev) : device(dev) {}
};

struct DeleteWork {
    void operator()(Work* w) const {
        if (!w) return;
        int previous = w->device;
        const bool have_prev = (cudaGetDevice(&previous) == cudaSuccess);
        if (have_prev && previous != w->device) cudaSetDevice(w->device);
        if (w->stream) cudaStreamSynchronize(w->stream);
        const auto stream = w->stream;
        const int dev = w->device;
        delete w;
        if (stream) cudaStreamDestroy(stream);
        if (have_prev && previous != dev) cudaSetDevice(previous);
    }
};

using WorkPtr = std::unique_ptr<Work, DeleteWork>;
thread_local std::unordered_map<int, WorkPtr> cached_by_device;

int build(
    Work& w, const EwaldGeometry& geo, const MeshInput& mesh, const double* moduli,
    const EwaldAtom* atoms, int n,
    const int* near_offsets, const NearPair* near, int near_count, const double* trial
) {
    w.n = n;
    w.mesh.trial_fields = nullptr;
    w.polarize = geo.polarize;
    w.pair_count = 0;
    if (!n) return 0;
    if (!w.stream) CUDA_OK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
    auto& b = w.buffers;
    const auto stream = w.stream;

    if (int rc = b.atoms.reserve(n)) return rc;
    if (int rc = b.near_offsets.reserve(n + 1)) return rc;
    if (int rc = b.near.reserve(near_count)) return rc;
    if (int rc = b.invalid.reserve(1)) return rc;
    if (int rc = b.summaries.reserve(n)) return rc;
    const auto* dims = mesh.shape.dims;
    const int moduli_count = dims[0] + dims[1] + dims[2];
    if (!w.mesh.same_influence(mesh)) {
        if (int rc = w.mesh.moduli.reserve(moduli_count)) return rc;
        CUDA_OK(w.mesh.moduli.upload(moduli, moduli_count, stream));
    }
    CUDA_OK(b.atoms.upload(atoms, n, stream));
    CandidateRows candidates{};
    if (geo.v3 || !geo.polarize) {
        if (int rc = w.candidates.prepare<true>(atoms, b.atoms.data, n, geo, stream, candidates)) return rc;
    }
    CUDA_OK(b.near_offsets.upload(near_offsets, n + 1, stream));
    CUDA_OK(b.near.upload(near, near_count, stream));
    CUDA_OK(cudaMemsetAsync(b.invalid.data, 0, sizeof(int), stream));
    w.mesh.stream = stream;
    if (trial) {
        // q, induced dipoles and total dipoles are known before evaluating an
        // XL candidate. No pair count readback, global pair table or CSR pass.
        if (int rc = b.trial.reserve(7*n)) return rc;
        if (int rc = b.fields.reserve(4*n)) return rc;
        if (int rc = b.derivatives.reserve(n)) return rc;
        if (int rc = b.virial.reserve(1)) return rc;
        CUDA_OK(b.trial.upload(trial, 7*n, stream));
        CUDA_OK(cudaMemsetAsync(b.fields.data, 0, 4*n*sizeof(double), stream));
        CUDA_OK(cudaMemsetAsync(b.derivatives.data, 0, n*sizeof(EwaldDerivatives), stream));
        CUDA_OK(cudaMemsetAsync(b.virial.data, 0, sizeof(EwaldVirial), stream));
        CUDA_OK(cudaMemsetAsync(b.summaries.data, 0, n*sizeof(EwaldSummary), stream));
        Trial state{b.atoms.data, b.trial.data, reinterpret_cast<const Vector*>(b.trial.data + n),
                    reinterpret_cast<const Vector*>(b.trial.data + 4*n), b.fields.data,
                    b.fields.data + n, b.derivatives.data, b.virial.data};
        prepare_pairs<true, true><<<n, ewald_threads, 0, stream>>>(
            b.atoms.data, geo, n, b.near_offsets.data, b.near.data, nullptr,
            nullptr, nullptr, nullptr, b.summaries.data, b.invalid.data, candidates, state);
        CUDA_OK(cudaGetLastError());
        w.mesh.trial_fields = b.fields.data;
        if (int rc = w.mesh.prepare(mesh, b.atoms.data, n, b.summaries.data)) return rc;
        return w.mesh.gradients(b.atoms.data, n, state.q, state.total, true,
                                state.derivatives, state.virial);
    }
    if (int rc = b.counts.reserve(n + 1)) return rc;
    if (int rc = b.starts.reserve(n + 1)) return rc;
    if (int rc = b.thread_counts.reserve(std::size_t(n) * ewald_threads)) return rc;
    std::size_t scan_size = 0;
    CUDA_OK(cub::DeviceScan::ExclusiveSum(nullptr, scan_size, b.counts.data, b.starts.data, n + 1, stream));
    if (int rc = b.scan.reserve(scan_size ? scan_size : 1)) return rc;

    CUDA_OK(cudaMemsetAsync(b.counts.data + n, 0, sizeof(int64_t), stream));
    prepare_pairs<false><<<n, ewald_threads, 0, stream>>>(
        b.atoms.data, geo, n, b.near_offsets.data, b.near.data, b.counts.data,
        b.thread_counts.data, nullptr, nullptr, nullptr, b.invalid.data, candidates);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cub::DeviceScan::ExclusiveSum(b.scan.data, scan_size, b.counts.data, b.starts.data, n + 1, stream));
    int64_t count = 0;
    int invalid = 0;
    StreamGuard guard{stream};
    CUDA_OK(cudaMemcpyAsync(&count, b.starts.data + n, sizeof(count), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(b.invalid.download(&invalid, 1, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    guard.stream = nullptr;
    if (invalid) return -1;
    if (count < 0 || count > (INT_MAX - 128) / 2) return -2;

    w.pair_count = int(count);
    if (int rc = b.pairs.reserve(count)) return rc;
    CUDA_OK(cudaMemsetAsync(b.summaries.data, 0, n * sizeof(EwaldSummary), stream));
    if (count) prepare_pairs<true><<<n, ewald_threads, 0, stream>>>(
        b.atoms.data, geo, n, b.near_offsets.data, b.near.data, nullptr,
        b.thread_counts.data, b.starts.data, b.pairs.data, b.summaries.data, nullptr, candidates);
    CUDA_OK(cudaGetLastError());
    // All borrowed inputs completed at the pair-count fence. Leave the GPU
    // evaluating the fields while the host builds the split-charge graph.
    return w.mesh.prepare(mesh, b.atoms.data, n, b.summaries.data);
}

int differentiate(
    Work& w, const double* q, const Vector* induced, const Vector* total,
    EwaldDerivatives* derivatives, EwaldVirial* virial
) {
    if (!w.n) return 0;
    const auto stream = w.stream;
    const StreamGuard sync{stream};
    auto& b = w.buffers;
    if (w.mesh.trial_fields) {
        // A rejected trial is rebuilt through the ordinary solver before this call.
        CUDA_OK(b.derivatives.download(derivatives, w.n, stream));
        CUDA_OK(b.virial.download(virial, 1, stream));
        return cudaStreamSynchronize(stream);
    }
    if (int rc = b.charge.reserve(w.n)) return rc;
    if (int rc = b.derivatives.reserve(w.n)) return rc;
    if (int rc = b.virial.reserve(1)) return rc;
    CUDA_OK(b.charge.upload(q, w.n, stream));
    if (w.polarize) {
        if (int rc = b.induced.reserve(w.n)) return rc;
        if (int rc = b.total.reserve(w.n)) return rc;
        CUDA_OK(b.induced.upload(induced, w.n, stream));
        CUDA_OK(b.total.upload(total, w.n, stream));
    }
    CUDA_OK(cudaMemsetAsync(b.derivatives.data, 0, w.n * sizeof(EwaldDerivatives), stream));
    CUDA_OK(cudaMemsetAsync(b.virial.data, 0, sizeof(EwaldVirial), stream));
    const int blocks = (w.pair_count + gradient_threads - 1) / gradient_threads;
    if (blocks) real_derivatives<<<blocks, gradient_threads, 0, stream>>>(
        b.pairs.data, w.pair_count, b.atoms.data, b.charge.data, b.induced.data,
        b.total.data, w.polarize, b.derivatives.data, b.virial.data);
    CUDA_OK(cudaGetLastError());
    if (int rc = w.mesh.gradients(b.atoms.data, w.n, b.charge.data, b.total.data, w.polarize,
                                  b.derivatives.data, b.virial.data)) return rc;
    CUDA_OK(b.derivatives.download(derivatives, w.n, stream));
    CUDA_OK(b.virial.download(virial, 1, stream));
    return cudaStreamSynchronize(stream);
}
}  // namespace

extern "C" int shellff_cuda_ewald_build(
    const EwaldGeometry* geo, const MeshInput* mesh, const double* moduli,
    const EwaldAtom* atoms, int n, const int* near_offsets,
    const NearPair* near, int near_count, const double* trial, int device, void** handle, int* count
) {
    shellff_cuda::DeviceGuard guard(device);
    if (guard.err) return guard.err;
    int dev = device;
    if (dev < 0) CUDA_OK(cudaGetDevice(&dev));
    WorkPtr work;
    auto it = cached_by_device.find(dev);
    if (it != cached_by_device.end() && it->second) {
        work = std::move(it->second);
    } else {
        work.reset(new (std::nothrow) Work(dev));
    }
    if (!work) return int(cudaErrorMemoryAllocation);
    if (int rc = build(*work, *geo, *mesh, moduli, atoms, n, near_offsets, near, near_count, trial)) return rc;
    *count = work->pair_count;
    *handle = work.release();
    return 0;
}

extern "C" int shellff_cuda_ewald_finish(void* handle, EwaldSummary* summary, double* fields) {
    auto& w = *static_cast<Work*>(handle);
    shellff_cuda::DeviceGuard guard(w.device);
    if (guard.err) return guard.err;
    if (!w.n) return 0;
    int invalid = 0;
    StreamGuard sync{w.stream};
    CUDA_OK(w.buffers.summaries.download(summary, w.n, w.stream));
    if (w.mesh.trial_fields) {
        if (!fields) return cudaErrorInvalidValue;
        CUDA_OK(w.buffers.fields.download(fields, 4*w.n, w.stream));
        CUDA_OK(w.buffers.invalid.download(&invalid, 1, w.stream));
    }
    CUDA_OK(cudaStreamSynchronize(w.stream));
    sync.stream = nullptr;
    return invalid ? -1 : 0;
}

const DeviceMesh& shellff_cuda_ewald_mesh(const void* handle) {
    return static_cast<const Work*>(handle)->mesh;
}

extern "C" int shellff_cuda_ewald_device(const void* handle) {
    return static_cast<const Work*>(handle)->device;
}

extern "C" const RealPair* shellff_cuda_ewald_pairs(const void* handle) {
    return static_cast<const Work*>(handle)->buffers.pairs.data;
}

extern "C" int shellff_cuda_ewald_gradient(
    void* handle, const double* q, const Vector* induced, const Vector* total,
    EwaldDerivatives* derivatives, EwaldVirial* virial
) {
    auto& w = *static_cast<Work*>(handle);
    shellff_cuda::DeviceGuard guard(w.device);
    if (guard.err) return guard.err;
    return differentiate(w, q, induced, total, derivatives, virial);
}

extern "C" void shellff_cuda_ewald_release(void* handle) {
    if (!handle) return;
    WorkPtr job(static_cast<Work*>(handle));
    const int dev = job->device;
    shellff_cuda::DeviceGuard guard(dev);
    if (!guard.err && (!job->stream || cudaStreamSynchronize(job->stream) == cudaSuccess)) {
        cached_by_device[dev] = std::move(job);
    }
}

#include "water_md.cuh"
