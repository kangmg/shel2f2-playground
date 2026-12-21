//! Radial kernels of the shellff functional. Every kernel returns `(value, d value / d r)`
//! in atomic units unless stated otherwise; all are smooth for r > 0.

use std::f64::consts::PI;

/// Relative exponent difference below which the Slater-Slater Coulomb integral is evaluated
/// with the expansion about the mean exponent to second order in `a - b`. The
/// unequal-exponent closed form loses digits as `(a - b) -> 0` (measured relative error
/// 3e-10 at delta = 1e-2, 1e-7 at 1e-3, 6e-6 at 3e-4, 1e-4 at 1e-4); the integral is symmetric
/// in (a, b), so the second-order expansion is accurate to O(delta^4) (3e-10 at 1e-2, 3e-14
/// at 1e-3). The two errors cross near delta = 1e-2, where both are ~3e-10. (Lowering the
/// threshold of the plain equal-exponent form instead makes the worst case larger, because
/// the roundoff of the general form grows faster than the truncation error falls.)
pub const EQUAL_EXPONENT_REL_TOL: f64 = 1.0e-2;

/// Polynomial `p(x)` and `dp/dx` of the expansion `f2 = 1 - p(x) exp(-x)`, `x = mean r`,
/// about the mean exponent to second order in `t = ((a - b) / (a + b))^2`.
fn near_equal_polynomials(x: f64, a: f64, b: f64) -> (f64, f64) {
    let t = ((a - b) / (a + b)).powi(2);
    let p = 1.0
        + x * (11.0 / 16.0 + x * (3.0 / 16.0 + x / 48.0))
        + t * x * (3.0 / 8.0 + x * (3.0 / 8.0 + x * (5.0 / 32.0 + x * (1.0 / 32.0 + x / 480.0))));
    let dp = 11.0 / 16.0
        + x * (3.0 / 8.0 + x / 16.0)
        + t * (3.0 / 8.0 + x * (3.0 / 4.0 + x * (15.0 / 32.0 + x * (1.0 / 8.0 + x / 96.0))));
    (p, dp)
}

/// `f1(a r) / r`: potential of a unit Slater density (exponent `a`) at distance `r`.
pub fn slater_point(a: f64, r: f64) -> (f64, f64) {
    let x = a * r;
    let e = (-x).exp();
    let f = 1.0 - (1.0 + 0.5 * x) * e;
    let df = 0.5 * a * e * (1.0 + x);
    (f / r, (df * r - f) / (r * r))
}

/// `f2(a, b, r) / r`: Coulomb integral of two unit Slater densities (shielded Coulomb J_ij).
pub fn slater_slater(a: f64, b: f64, r: f64) -> (f64, f64) {
    let mean = 0.5 * (a + b);
    let (f, df) = if (a - b).abs() < EQUAL_EXPONENT_REL_TOL * mean {
        let x = mean * r;
        let e = (-x).exp();
        let (p, dp) = near_equal_polynomials(x, a, b);
        (1.0 - p * e, -mean * (dp - p) * e)
    } else {
        let ca = a * a / (a * a - b * b);
        let cb = b * b / (b * b - a * a);
        let ea = (-a * r).exp();
        let eb = (-b * r).exp();
        let ta = cb * cb * (1.0 + 2.0 * ca + 0.5 * a * r);
        let tb = ca * ca * (1.0 + 2.0 * cb + 0.5 * b * r);
        (
            1.0 - ta * ea - tb * eb,
            -(0.5 * cb * cb * a - a * ta) * ea - (0.5 * ca * ca * b - b * tb) * eb,
        )
    };
    (f / r, (df * r - f) / (r * r))
}

/// Shielded Coulomb and both core-penetration potentials of one pair, sharing the two
/// exponentials: `[J, dJ/dr, f1(a r)/r, d/dr, f1(b r)/r, d/dr]`. Agrees with
/// [`slater_slater`] and [`slater_point`] to rounding.
pub fn slater_pair(a: f64, b: f64, r: f64) -> [f64; 6] {
    let ea = (-a * r).exp();
    let eb = if a == b { ea } else { (-b * r).exp() };
    let point = |c: f64, e: f64| {
        let x = c * r;
        let f = 1.0 - (1.0 + 0.5 * x) * e;
        let df = 0.5 * c * e * (1.0 + x);
        (f / r, (df * r - f) / (r * r))
    };
    let (pa, dpa) = point(a, ea);
    let (pb, dpb) = point(b, eb);
    let mean = 0.5 * (a + b);
    let (f, df) = if (a - b).abs() < EQUAL_EXPONENT_REL_TOL * mean {
        let x = mean * r;
        let e = if a == b { ea } else { (-x).exp() };
        let (p, dp) = near_equal_polynomials(x, a, b);
        (1.0 - p * e, -mean * (dp - p) * e)
    } else {
        let ca = a * a / (a * a - b * b);
        let cb = b * b / (b * b - a * a);
        let ta = cb * cb * (1.0 + 2.0 * ca + 0.5 * a * r);
        let tb = ca * ca * (1.0 + 2.0 * cb + 0.5 * b * r);
        (
            1.0 - ta * ea - tb * eb,
            -(0.5 * cb * cb * a - a * ta) * ea - (0.5 * ca * ca * b - b * tb) * eb,
        )
    };
    [f / r, (df * r - f) / (r * r), pa, dpa, pb, dpb]
}

/// `erf(g r) / r` with `g = a b / sqrt(a^2 + b^2)`: EEQ-style Gaussian-shielded Coulomb.
pub fn erf_coulomb(a: f64, b: f64, r: f64) -> (f64, f64) {
    let g = a * b / (a * a + b * b).sqrt();
    let f = erf(g * r);
    let df = 2.0 * g / PI.sqrt() * (-(g * r) * (g * r)).exp();
    (f / r, (df * r - f) / (r * r))
}

/// Error function to double precision (Kummer series; all terms share one sign, so there is
/// no cancellation). `|x| >= 6` returns +-1 (erfc(6) ~ 2e-17).
pub fn erf(x: f64) -> f64 {
    let ax = x.abs();
    if ax >= 6.0 {
        return x.signum();
    }
    let x2 = ax * ax;
    let mut term = ax;
    let mut sum = ax;
    let mut n = 0.0_f64;
    while term > sum * 1.0e-17 {
        n += 1.0;
        term *= 2.0 * x2 / (2.0 * n + 1.0);
        sum += term;
    }
    (2.0 / PI.sqrt() * (-x2).exp() * sum).copysign(x)
}

/// Complementary error function `erfc(x) = 1 - erf(x)` to full double precision for `x >= 0`.
/// Uses `1 - erf(x)` for `x <= 1.5` and the exact Lentz continued fraction for `x > 1.5` so
/// there is zero catastrophic cancellation in Ewald tails (`x = 2..10`).
pub fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x <= 1.5 {
        return 1.0 - erf(x);
    }
    if x >= 27.0 {
        return 0.0;
    }
    // Continued fraction: erfc(x) = (exp(-x^2) / sqrt(pi)) * (1 / (x + (1/2) / (x + 1 / (x + (3/2) / ...))))
    // Evaluated via modified Lentz algorithm.
    let mut b = x;
    let mut c = 1.0e30;
    let mut d = 1.0 / b;
    let mut h = d;
    for n in 1..120 {
        let an = 0.5 * (n as f64);
        b = x;
        d = b + an * d;
        if d.abs() < 1.0e-30 {
            d = 1.0e-30;
        }
        c = b + an / c;
        if c.abs() < 1.0e-30 {
            c = 1.0e-30;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1.0e-16 {
            break;
        }
    }
    (-x * x).exp() * h / PI.sqrt()
}

/// AMOEBA-style exponential Thole factors `[lambda3, lambda5, lambda7]`.
pub fn thole(r: f64, alpha_i: f64, alpha_j: f64, a_thole: f64) -> [f64; 3] {
    let x = a_thole * r * r * r / (alpha_i * alpha_j).sqrt();
    let e = (-x).exp();
    [
        1.0 - e,
        1.0 - (1.0 + x) * e,
        1.0 - (1.0 + x + 0.6 * x * x) * e,
    ]
}

/// Slater density-overlap shape `S(x) = (1 + x + x^2/3) e^{-x}` and `dS/dx`.
pub fn overlap(x: f64) -> (f64, f64) {
    let e = (-x).exp();
    ((1.0 + x + x * x / 3.0) * e, -(x / 3.0) * (1.0 + x) * e)
}

/// C2 quintic switch: 1 for `r <= r_on`, 0 for `r >= r_off`.
pub fn switch(r: f64, r_on: f64, r_off: f64) -> (f64, f64) {
    if r <= r_on {
        (1.0, 0.0)
    } else if r >= r_off {
        (0.0, 0.0)
    } else {
        let w = r_off - r_on;
        let t = (r - r_on) / w;
        let u = 1.0 - t;
        let u2 = u * u;
        (
            u2 * u * (1.0 + 3.0 * t + 6.0 * t * t),
            -30.0 * t * t * u2 / w,
        )
    }
}

/// Tang-Toennies damping `f_n(x) = 1 - e^{-x} sum_{k<=n} x^k/k!` and `df_n/dx = e^{-x} x^n/n!`.
/// For small `x` the complementary series `e^{-x} sum_{k>n} x^k/k!` avoids cancellation.
pub fn tang_toennies(n: u32, x: f64) -> (f64, f64) {
    let e = (-x).exp();
    let mut term = 1.0_f64;
    let mut partial = 1.0_f64;
    for k in 1..=n {
        term *= x / f64::from(k);
        partial += term;
    }
    let df = e * term;
    if x >= 2.0 {
        return (1.0 - e * partial, df);
    }
    let mut tail = 0.0_f64;
    let mut k = f64::from(n);
    loop {
        k += 1.0;
        term *= x / k;
        tail += term;
        if term <= tail * 1.0e-17 {
            break;
        }
    }
    (e * tail, df)
}

/// Fused `(overlap(x), tang_toennies(6, x), tang_toennies(8, x))` sharing a single `exp(-x)`
/// and polynomial prefix evaluation. Matches separate calls to machine precision.
#[inline]
pub fn overlap_and_tt68(x: f64) -> ((f64, f64), (f64, f64), (f64, f64)) {
    let e = (-x).exp();
    let s = (1.0 + x + x * x * (1.0 / 3.0)) * e;
    let ds = -(x * (1.0 / 3.0)) * (1.0 + x) * e;

    let t1 = x;
    let t2 = t1 * x * (1.0 / 2.0);
    let t3 = t2 * x * (1.0 / 3.0);
    let t4 = t3 * x * (1.0 / 4.0);
    let t5 = t4 * x * (1.0 / 5.0);
    let t6 = t5 * x * (1.0 / 6.0);
    let t7 = t6 * x * (1.0 / 7.0);
    let t8 = t7 * x * (1.0 / 8.0);
    let df6 = e * t6;
    let df8 = e * t8;

    if x >= 2.0 {
        let p6 = 1.0 + t1 + t2 + t3 + t4 + t5 + t6;
        let p8 = p6 + t7 + t8;
        return ((s, ds), (1.0 - e * p6, df6), (1.0 - e * p8, df8));
    }

    let mut term = t8;
    let mut tail8 = 0.0_f64;
    let mut k = 8.0_f64;
    loop {
        k += 1.0;
        term *= x / k;
        tail8 += term;
        if term <= tail8 * 1.0e-17 {
            break;
        }
    }
    let f8 = e * tail8;
    let f6 = e * (t7 + t8 + tail8);
    ((s, ds), (f6, df6), (f8, df8))
}
