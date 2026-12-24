#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <memory>
#include <new>
#include "pbc_verlet.cuh"

struct Atom {
    double position[3], fractional[3], sqrt_width, repulsion, sqrt_c6, sqrt_q;
    int32_t shift[3];
    uint32_t fragment;
};

struct Geometry {
    double h[3][3], reach[3], cutoff2, switch_on, cutoff, s6, s8;
};

struct PairSum {
    double exchange, dispersion, gradient[3], virial[3][3];

    __device__ PairSum operator+(const PairSum& rhs) const {
        PairSum sum{exchange + rhs.exchange, dispersion + rhs.dispersion, {}, {}};
        for (int a = 0; a < 3; ++a) {
            sum.gradient[a] = gradient[a] + rhs.gradient[a];
            for (int b = 0; b < 3; ++b)
                sum.virial[a][b] = virial[a][b] + rhs.virial[a][b];
        }
        return sum;
    }
};

static_assert(sizeof(Atom) == 96 && sizeof(Geometry) == 136 && sizeof(PairSum) == 112);

template <typename Real>
__device__ void evaluate_pair(
    const Atom& a, const Atom& b, const Geometry& geo, const double (&d)[3],
    double r2, bool self_image, PairSum& sum
) {
    if constexpr (std::is_same_v<Real, float>) {
        // FP32 inverse powers can overflow before damping at extreme overlap.
        if (r2 < 1.0e-8) {
            evaluate_pair<double>(a, b, geo, d, r2, self_image, sum);
            return;
        }
    }
    const double r = sqrt(r2);
    // Round the exponential argument only once. Rounding both per-type
    // widths first produces a systematic stress bias in repeated cells.
    const double pair_width = a.sqrt_width * b.sqrt_width;
    const Real width = Real(pair_width);
    const Real x = Real(pair_width * r);
    const Real e = exp(-x);
    Real f6 = 1, f8 = 1, df6 = 0, df8 = 0;
    // Beyond 80, the missing Tang-Toennies tail is below FP32 precision.
    if (x < Real(80) || std::is_same_v<Real, double>) {
        Real term = 1, prefix = 1, p6 = 0, t6 = 0, t7 = 0;
        #pragma unroll
        for (int k = 1; k <= 8; ++k) {
            term *= x * (Real(1) / Real(k));
            prefix += term;
            if (k == 6) {
                t6 = term;
                p6 = prefix;
            }
            if (k == 7) t7 = term;
        }
        const Real t8 = term;
        df6 = e * t6;
        df8 = e * t8;
        // Use a positive series where subtracting from one loses precision.
        constexpr Real threshold = std::is_same_v<Real, float> ? Real(6) : Real(2);
        if (x < threshold) {
            Real tail = 0, k = 8;
            constexpr Real tol = std::is_same_v<Real, float> ? Real(1e-9) : Real(1e-17);
            do {
                term *= x / ++k;
                tail += term;
            } while (term > tail * tol);
            f6 = e * (t7 + t8 + tail);
            f8 = e * tail;
        } else {
            f6 = Real(1) - e * p6;
            f8 = Real(1) - e * prefix;
        }
    }

    double sw = 1.0, dsw = 0.0;
    if (r > geo.switch_on) {
        const double w = geo.cutoff - geo.switch_on;
        const double t = (r - geo.switch_on) / w;
        const double u = 1.0 - t;
        sw = u * u * u * (1.0 + 3.0 * t + 6.0 * t * t);
        dsw = -30.0 * t * t * u * u / w;
    }

    Real ex = 0, dex = 0, ed = 0, ded = 0;
    if (x < Real(42)) {
        const Real amp = Real(a.repulsion * b.repulsion);
        ex = amp * (Real(1) + x + x * x * (Real(1) / Real(3))) * e;
        dex = -amp * (x * (Real(1) / Real(3))) * (Real(1) + x) * e * width;
    }
    const Real c6 = Real(a.sqrt_c6 * b.sqrt_c6);
    const Real inv_r = Real(1) / Real(r);
    if (c6 > Real(0)) {
        const Real c8 = Real(3) * c6 * Real(a.sqrt_q) * Real(b.sqrt_q);
        const Real inv_r2 = inv_r * inv_r;
        const Real inv_r6 = inv_r2 * inv_r2 * inv_r2;
        const Real inv_r8 = inv_r6 * inv_r2;
        ed = -(Real(geo.s6) * f6 * c6 * inv_r6 + Real(geo.s8) * f8 * c8 * inv_r8);
        ded = -(Real(geo.s6) * c6 * inv_r6 * (df6 * width - Real(6) * f6 * inv_r)
              + Real(geo.s8) * c8 * inv_r8 * (df8 * width - Real(8) * f8 * inv_r));
    }

    // A directed list sees each pair twice, including opposite self images.
    sum.exchange += 0.5 * ex * sw;
    sum.dispersion += 0.5 * ed * sw;
    const double scale = ((double(dex) + double(ded)) * sw + (double(ex) + double(ed)) * dsw) / r;
    for (int k = 0; k < 3; ++k) {
        const double gradient = scale * d[k];
        if (!self_image) sum.gradient[k] += gradient;
        for (int l = 0; l < 3; ++l) sum.virial[k][l] += 0.5 * gradient * d[l];
    }
}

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
        cudaGetDevice(&previous);
        if (previous != job->device) cudaSetDevice(job->device);
        if (job->stream) {
            cudaStreamSynchronize(job->stream);
            cudaStreamDestroy(job->stream);
        }
        const int device = job->device;
        delete job;
        if (previous != device) cudaSetDevice(previous);
    }
};

using JobPtr = std::unique_ptr<ShortRangeJob, DeleteJob>;
thread_local JobPtr cached;
}  // namespace

extern "C" int shellff_cuda_short_range_submit(
    const Atom* atoms, int size, const Geometry* geo, int mixed, void** handle
) {
    int device;
    CUDA_OK(cudaGetDevice(&device));
    JobPtr job = cached && cached->device == device ? std::move(cached) : JobPtr(new (std::nothrow) ShortRangeJob);
    if (!job) return cudaErrorMemoryAllocation;
    job->device = device;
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
    CUDA_OK(job.output.download(output, job.count, job.stream));
    return cudaStreamSynchronize(job.stream);
}

extern "C" void shellff_cuda_short_range_destroy(void* handle) {
    JobPtr job(static_cast<ShortRangeJob*>(handle));
    if (cudaStreamSynchronize(job->stream) == cudaSuccess) cached = std::move(job);
}
