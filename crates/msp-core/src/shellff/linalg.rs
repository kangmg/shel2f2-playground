//! Minimal dense linear algebra for the charge/dipole equations: LU with partial pivoting,
//! a Cholesky definiteness test and a Jacobi-preconditioned conjugate-gradient solver. Kept
//! local so the crate gains no dependency.

/// A pivot smaller than this fraction of the largest matrix entry counts as zero. Rounding
/// leaves pivots of order `1e-16 scale` in an exactly singular matrix (for example the bond
/// Laplacian of a disconnected fragment), which an exact-zero test would accept.
pub const RELATIVE_PIVOT_TOLERANCE: f64 = 1.0e-12;

/// Solve `A x = b` in place (`a` is row-major `n x n` and is overwritten by its LU factors;
/// `b` is overwritten by the solution). Returns `false` if the matrix is singular to
/// working precision (a pivot below [`RELATIVE_PIVOT_TOLERANCE`] times the largest entry)
/// or contains non-finite numbers.
pub fn lu_solve(a: &mut [f64], n: usize, b: &mut [f64]) -> bool {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(b.len(), n);
    let scale = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if !scale.is_finite() {
        return false;
    }
    let floor = RELATIVE_PIVOT_TOLERANCE * scale;
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best <= floor || !best.is_finite() {
            return false;
        }
        if piv != k {
            for c in 0..n {
                a.swap(k * n + c, piv * n + c);
            }
            b.swap(k, piv);
        }
        let inv = 1.0 / a[k * n + k];
        for r in (k + 1)..n {
            let f = a[r * n + k] * inv;
            if f == 0.0 {
                continue;
            }
            a[r * n + k] = f;
            for c in (k + 1)..n {
                a[r * n + c] -= f * a[k * n + c];
            }
            b[r] -= f * b[k];
        }
    }
    for k in (0..n).rev() {
        let mut s = b[k];
        for c in (k + 1)..n {
            s -= a[k * n + c] * b[c];
        }
        b[k] = s / a[k * n + k];
    }
    true
}

/// `true` if the symmetric matrix `a` (row-major `n x n`, lower triangle read, overwritten)
/// is positive definite to working precision: a Cholesky factorisation in which every pivot
/// stays above [`RELATIVE_PIVOT_TOLERANCE`] times the largest diagonal entry.
pub fn is_positive_definite(a: &mut [f64], n: usize) -> bool {
    debug_assert_eq!(a.len(), n * n);
    let scale = (0..n).fold(0.0_f64, |m, i| m.max(a[i * n + i].abs()));
    if !scale.is_finite() {
        return false;
    }
    let floor = RELATIVE_PIVOT_TOLERANCE * scale;
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d.is_nan() || d <= floor {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in (j + 1)..n {
            let (head, tail) = a.split_at_mut(i * n);
            let row_j = &head[j * n..j * n + j];
            let row_i = &mut tail[..=j];
            let mut s = row_i[j];
            for k in 0..j {
                s -= row_i[k] * row_j[k];
            }
            row_i[j] = s / d;
        }
    }
    true
}

/// Outcome of a conjugate-gradient solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcgOutcome {
    pub iterations: usize,
    pub converged: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Preconditioned CG for a symmetric positive-definite operator. `apply(x, out)` writes
/// `H x`; `inv_diag` is the inverse of the (Jacobi) preconditioner diagonal; `x` holds the
/// initial guess on entry and the solution on exit. Converged when `|r| <= tol |b|`.
pub fn pcg(
    mut apply: impl FnMut(&[f64], &mut [f64]),
    inv_diag: &[f64],
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
) -> PcgOutcome {
    let n = b.len();
    let b_norm = dot(b, b).sqrt();
    if b_norm == 0.0 {
        x.fill(0.0);
        return PcgOutcome {
            iterations: 0,
            converged: true,
        };
    }
    let mut hx = vec![0.0; n];
    apply(x, &mut hx);
    let mut r: Vec<f64> = b.iter().zip(&hx).map(|(bi, hi)| bi - hi).collect();
    let mut z: Vec<f64> = r.iter().zip(inv_diag).map(|(ri, di)| ri * di).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for it in 0..max_iter {
        if dot(&r, &r).sqrt() <= tol * b_norm {
            return PcgOutcome {
                iterations: it,
                converged: true,
            };
        }
        apply(&p, &mut hx);
        let curvature = dot(&p, &hx);
        if curvature <= 0.0 || curvature.is_nan() {
            return PcgOutcome {
                iterations: it,
                converged: false,
            };
        }
        let step = rz / curvature;
        for i in 0..n {
            x[i] += step * p[i];
            r[i] -= step * hx[i];
            z[i] = r[i] * inv_diag[i];
        }
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    PcgOutcome {
        iterations: max_iter,
        converged: dot(&r, &r).sqrt() <= tol * b_norm,
    }
}
