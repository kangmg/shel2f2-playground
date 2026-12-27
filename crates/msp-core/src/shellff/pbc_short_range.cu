#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <memory>
#include <new>
#include <unordered_map>
#include "cuda_device.cuh"
#include "pbc_verlet.cuh"

#include "pbc_short_pair.cuh"

constexpr int block_size = 64;

template <typename Real>
__global__ void short_range(const Atom* atoms, int size, Geometry geo, PairSum* output, CandidateRows candidates) {
    using Reduce = cub::BlockReduce<PairSum, block_size>;
    __shared__ Reduce::TempStorage temp;
    const int i = blockIdx.x;
    const Atom a = atoms[i];
    PairSum sum{};
    const bool listed = candidates.offsets != nullptr;
    const int start = listed ? int(candidates.offsets[i]) : 0;
    const int end = listed ? int(candidates.offsets[i + 1]) : size;
    for (int slot = start + threadIdx.x; slot < end; slot += block_size) {
        const int j = listed ? candidates.neighbors[slot] : slot;
        const Atom& b = atoms[j];
        int lo[3], hi[3];
        // The a/b/c fractional projection of a displacement of length <= cutoff
        // cannot exceed cutoff / perpendicular cell width on that axis.
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const double delta = a.fractional[k] - b.fractional[k];
            if (listed) lo[k] = hi[k] = __double2int_rn(delta);
            else {
                lo[k] = __double2int_ru(delta - geo.reach[k]);
                hi[k] = __double2int_rd(delta + geo.reach[k]);
            }
        }
        const bool self_image = i == j;
        const bool same_fragment = a.fragment == b.fragment;
        for (int nx = lo[0]; nx <= hi[0]; ++nx)
        for (int ny = lo[1]; ny <= hi[1]; ++ny)
        for (int nz = lo[2]; nz <= hi[2]; ++nz) {
            if ((self_image && nx == 0 && ny == 0 && nz == 0) ||
                (same_fragment && nx == int64_t(b.shift[0]) - a.shift[0]
                               && ny == int64_t(b.shift[1]) - a.shift[1]
                               && nz == int64_t(b.shift[2]) - a.shift[2])) continue;
            double d[3];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const double shift = nx * geo.h[0][k] + ny * geo.h[1][k] + nz * geo.h[2][k];
                d[k] = a.position[k] - (b.position[k] + shift);
            }
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (r2 < geo.cutoff2 && (self_image || r2 > 1.0e-12))
                evaluate_pair<Real>(a, b, geo, d, r2, self_image, sum);
        }
    }
    const PairSum total = Reduce(temp).Sum(sum);
    if (threadIdx.x == 0) output[i] = total;
}

namespace {
struct ShortRangeJob {
    int device = -1;
    Buffer<Atom> atoms;
    Buffer<PairSum> output;
    verlet::List candidates;
    cudaStream_t stream = nullptr;
    int count = 0;
};

struct DeleteJob {
    void operator()(ShortRangeJob* job) const {
        if (!job) return;
        int previous = job->device;
        const bool have_prev = (cudaGetDevice(&previous) == cudaSuccess);
        if (have_prev && previous != job->device) cudaSetDevice(job->device);
        if (job->stream) {
            cudaStreamSynchronize(job->stream);
            cudaStreamDestroy(job->stream);
        }
        const int device = job->device;
        delete job;
        if (have_prev && previous != device) cudaSetDevice(previous);
    }
};

using JobPtr = std::unique_ptr<ShortRangeJob, DeleteJob>;
thread_local std::unordered_map<int, JobPtr> cached_by_device;
}  // namespace

extern "C" int shellff_cuda_device_count() {
    int count = 0;
    const cudaError_t rc = cudaGetDeviceCount(&count);
    if (rc != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count;
}

extern "C" int shellff_cuda_short_range_submit(
    const Atom* atoms, int size, const Geometry* geo, int mixed, int device, void** handle
) {
    shellff_cuda::DeviceGuard guard(device);
    if (guard.err) return guard.err;
    int dev = device;
    if (dev < 0) CUDA_OK(cudaGetDevice(&dev));
    JobPtr job;
    auto it = cached_by_device.find(dev);
    if (it != cached_by_device.end() && it->second) {
        job = std::move(it->second);
    } else {
        job.reset(new (std::nothrow) ShortRangeJob);
    }
    if (!job) return cudaErrorMemoryAllocation;
    job->device = dev;
    job->count = size;
    if (!job->stream) CUDA_OK(cudaStreamCreateWithFlags(&job->stream, cudaStreamNonBlocking));
    if (int rc = job->atoms.reserve(size)) return rc;
    if (int rc = job->output.reserve(size)) return rc;
    CUDA_OK(job->atoms.upload(atoms, size, job->stream));
    CandidateRows rows{};
    if (int rc = job->candidates.prepare<false>(atoms, job->atoms.data, size, *geo, job->stream, rows)) return rc;
    if (mixed)
        short_range<float><<<size, block_size, 0, job->stream>>>(job->atoms.data, size, *geo, job->output.data, rows);
    else
        short_range<double><<<size, block_size, 0, job->stream>>>(job->atoms.data, size, *geo, job->output.data, rows);
    CUDA_OK(cudaGetLastError());
    *handle = job.release();
    return cudaSuccess;
}

extern "C" int shellff_cuda_short_range_wait(void* handle, PairSum* output) {
    auto& job = *static_cast<ShortRangeJob*>(handle);
    shellff_cuda::DeviceGuard guard(job.device);
    if (guard.err) return guard.err;
    CUDA_OK(job.output.download(output, job.count, job.stream));
    return cudaStreamSynchronize(job.stream);
}

extern "C" void shellff_cuda_short_range_destroy(void* handle) {
    if (!handle) return;
    JobPtr job(static_cast<ShortRangeJob*>(handle));
    const int dev = job->device;
    shellff_cuda::DeviceGuard guard(dev);
    if (!guard.err && cudaStreamSynchronize(job->stream) == cudaSuccess) {
        cached_by_device[dev] = std::move(job);
    }
}
