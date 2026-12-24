#pragma once

#include <type_traits>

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
