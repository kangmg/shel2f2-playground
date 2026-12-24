#pragma once

#include "pbc_ewald_types.cuh"

struct Penetration {
    double i, j, energy;
};

__device__ inline void slater_values(
    double a, double b, double r, double inv_r, double* val, double* derivative
) {
    const double xa = a * r, xb = b * r;
    const double ea = exp(-xa), eb = a == b ? ea : exp(-xb);
    const double fp = 1.0 - (1.0 + 0.5 * xa) * ea;
    const double fq = 1.0 - (1.0 + 0.5 * xb) * eb;
    val[1] = fp * inv_r;
    val[2] = fq * inv_r;
    const double inv_r2 = inv_r * inv_r;
    derivative[1] = (0.5 * xa * ea * (1.0 + xa) - fp) * inv_r2;
    derivative[2] = (0.5 * xb * eb * (1.0 + xb) - fq) * inv_r2;

    const double mean = 0.5 * (a + b);
    double f, df;
    if (fabs(a - b) < 1.0e-2 * mean) {
        const double x = mean * r, e = a == b ? ea : exp(-x);
        const double delta = (a - b) / (a + b), t = delta * delta;
        const double p = 1.0 + x * (11.0 / 16.0 + x * (3.0 / 16.0 + x / 48.0)) +
            t * x * (3.0 / 8.0 + x * (3.0 / 8.0 + x * (5.0 / 32.0 + x * (1.0 / 32.0 + x / 480.0))));
        const double dp = 11.0 / 16.0 + x * (3.0 / 8.0 + x / 16.0) +
            t * (3.0 / 8.0 + x * (3.0 / 4.0 + x * (15.0 / 32.0 + x * (1.0 / 8.0 + x / 96.0))));
        f = 1.0 - p * e;
        df = -mean * (dp - p) * e;
    } else {
        const double ca = (a * a) / (a * a - b * b);
        const double cb = (b * b) / (b * b - a * a);
        const double ta = cb * cb * (1.0 + 2.0 * ca + 0.5 * xa);
        const double tb = ca * ca * (1.0 + 2.0 * cb + 0.5 * xb);
        f = 1.0 - ta * ea - tb * eb;
        df = -(0.5 * cb * cb * a - a * ta) * ea - (0.5 * ca * ca * b - b * tb) * eb;
    }
    val[0] = f * inv_r;
    derivative[0] = (df * r - f) * inv_r2;
}

__device__ inline Penetration radial_pair(
    RealPair& p, double r2, const EwaldAtom& a, const EwaldAtom& b,
    const EwaldGeometry& geo, bool excluded, double pen_weight
) {
    constexpr double two_over_sqrt_pi = 1.1283791670955125739;
    const bool in_cutoff = r2 < geo.cutoff2;
    p.r = sqrt(r2);
    const double inv_r = 1.0 / p.r, inv_r2 = inv_r * inv_r;
    const double kr = geo.kappa * p.r, k2 = geo.kappa * geo.kappa;
    const double g = two_over_sqrt_pi * geo.kappa * exp(-kr * kr);
    const double b0 = erfc(kr) * inv_r;
    const double b1 = (b0 + g) * inv_r2;
    const double b2 = (3.0 * b1 + 2.0 * k2 * g) * inv_r2;
    const double b3 = (5.0 * b2 + 4.0 * k2 * k2 * g) * inv_r2;
    Penetration contribution{};
    if (in_cutoff) {
        double val[3] = {inv_r, 0.0, 0.0};
        double dv[3] = {-inv_r2, 0.0, 0.0};
        const bool far = geo.slater && fmin(a.slater, b.slater) * p.r > 42.0;
        if (!far) {
            if (geo.slater) {
                slater_values(a.slater, b.slater, p.r, inv_r, val, dv);
            } else {
                const double gamma = (a.slater * b.slater) / sqrt(a.slater * a.slater + b.slater * b.slater);
                const double x = gamma * p.r;
                const double f = erf(x);
                val[0] = f * inv_r;
                dv[0] = (two_over_sqrt_pi * gamma * exp(-x * x) * p.r - f) * inv_r2;
            }
        }
        if (!far && geo.penetrate && pen_weight > 0.0) {
            contribution.i = pen_weight * (val[1] - val[0]);
            contribution.j = pen_weight * (val[2] - val[0]);
            contribution.energy = pen_weight * (inv_r - val[1] - val[2] + val[0]);
            p.dpen_i = pen_weight * (dv[1] - dv[0]);
            p.dpen_j = pen_weight * (dv[2] - dv[0]);
            p.dcore = pen_weight * (-inv_r2 - dv[1] - dv[2] + dv[0]);
        }
        p.coul = b0 + (val[0] - inv_r);
        p.dcoul = -p.r * b1 + (dv[0] + inv_r2);
    }
    if (geo.polarize) {
        const double inv3 = inv_r2 * inv_r, inv5 = inv3 * inv_r2, inv7 = inv5 * inv_r2;
        if (in_cutoff) {
            const double x = geo.thole * r2 * p.r * a.inv_sqrt_alpha * b.inv_sqrt_alpha;
            if (x > 42.0) {
                p.t3_mm = b1; p.t5_mm = b2; p.t7_mm = b3;
            } else {
                const double e = exp(-x);
                p.t3_mm = b1 - e * inv3;
                p.t5_mm = b2 - 3.0 * (1.0 + x) * e * inv5;
                p.t7_mm = b3 - 15.0 * (1.0 + x + 0.6 * x * x) * e * inv7;
            }
        }
        p.t3_pol = excluded ? b1 - inv3 : p.t3_mm;
        p.t5_pol = excluded ? b2 - 3.0 * inv5 : p.t5_mm;
        p.t7_pol = excluded ? b3 - 15.0 * inv7 : p.t7_mm;
    }
    return contribution;
}
