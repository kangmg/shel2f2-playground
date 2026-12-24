#![allow(clippy::needless_range_loop)]
//! Smooth Particle Mesh Ewald (SPME) with pure-Rust mixed-radix 3D FFT (`O(N log N)`).
//!
//! Supports arbitrary triclinic cells, charges `q`, induced + permanent dipoles `mu`, and
//! traceless permanent quadrupoles `Q`, with exact analytical forces, multipole torques, and
//! triclinic virial/stress matching direct Ewald (`RecipTable`) while scaling as `O(N log N)`.
//!
//! Includes a self-contained Stockham mixed-radix (`2^a 3^b 5^c`) complex 1D/3D FFT
//! and order-4 / order-6 cardinal B-spline interpolation. The optional CUDA backend
//! uses cuFFT for reciprocal-space convolutions.

use std::f64::consts::PI;

use super::pbc::Cell;
use super::ssqe::LocalAtomFrame;
/// Pick the smallest smooth integer `>= min_n.max(8)` of the form `2^a * 3^b * 5^c` (even, so
/// real-grid Hermitian symmetry is clean and mixed-radix FFT runs in `O(K log K)`).
pub(crate) fn next_smooth_even(min_n: usize) -> usize {
    let mut n = min_n.max(8);
    if n % 2 == 1 {
        n += 1;
    }
    loop {
        let mut x = n;
        while x.is_multiple_of(2) {
            x /= 2;
        }
        while x.is_multiple_of(3) {
            x /= 3;
        }
        while x.is_multiple_of(5) {
            x /= 5;
        }
        if x == 1 {
            return n;
        }
        n += 2;
    }
}

/// Pure-Rust Stockham mixed-radix (2, 3, 5) 1D complex FFT.
///
/// * `inverse == false`: `X[k] = sum_j x[j] * exp(-2*pi*i * j * k / N)`
/// * `inverse == true`:  `X[k] = sum_j x[j] * exp(+2*pi*i * j * k / N)` (unnormalized)
pub(crate) fn fft_1d(data: &mut [(f64, f64)], scratch: &mut [(f64, f64)], inverse: bool) {
    let n = data.len();
    if n <= 1 {
        return;
    }
    debug_assert_eq!(scratch.len(), n);
    let sign = if inverse { 1.0 } else { -1.0 };

    // Factorize n into radices (prefer 2, then 3, then 5)
    let mut radices = [0usize; 32];
    let mut n_stages = 0usize;
    let mut rem = n;
    for r in [2usize, 3, 5] {
        while rem.is_multiple_of(r) {
            radices[n_stages] = r;
            n_stages += 1;
            rem /= r;
        }
    }
    debug_assert_eq!(rem, 1, "fft_1d requires 2^a * 3^b * 5^c length, got {n}");

    // Stockham auto-sort ping-pong between `data` and `scratch`
    let mut in_data = true;
    let mut m = 1usize; // size of already-transformed sub-DFTs
    for &r in &radices[..n_stages] {
        let l = n / (r * m); // number of sub-problems
        let (src, dst) = if in_data {
            (&*data, &mut *scratch)
        } else {
            (&*scratch, &mut *data)
        };
        let angle_step = sign * 2.0 * PI / (r * m) as f64;
        match r {
            2 => {
                for j in 0..m {
                    let (ws, wc) = (angle_step * j as f64).sin_cos();
                    for k in 0..l {
                        let a = src[k * m + j];
                        let b_raw = src[(k + l) * m + j];
                        let b = (b_raw.0 * wc - b_raw.1 * ws, b_raw.0 * ws + b_raw.1 * wc);
                        let base = k * 2 * m + j;
                        dst[base] = (a.0 + b.0, a.1 + b.1);
                        dst[base + m] = (a.0 - b.0, a.1 - b.1);
                    }
                }
            }
            3 => {
                let c3 = -0.5_f64;
                let s3 = sign * 0.866_025_403_784_438_6_f64; // sign * sqrt(3)/2
                for j in 0..m {
                    let th = angle_step * j as f64;
                    let (w1s, w1c) = th.sin_cos();
                    let (w2s, w2c) = (2.0 * th).sin_cos();
                    for k in 0..l {
                        let x0 = src[k * m + j];
                        let y1 = src[(k + l) * m + j];
                        let y2 = src[(k + 2 * l) * m + j];
                        let x1 = (y1.0 * w1c - y1.1 * w1s, y1.0 * w1s + y1.1 * w1c);
                        let x2 = (y2.0 * w2c - y2.1 * w2s, y2.0 * w2s + y2.1 * w2c);
                        let t1 = (x1.0 + x2.0, x1.1 + x2.1);
                        let t2 = (x0.0 + c3 * t1.0, x0.1 + c3 * t1.1);
                        let t3 = (s3 * (x1.0 - x2.0), s3 * (x1.1 - x2.1));
                        let base = k * 3 * m + j;
                        dst[base] = (x0.0 + t1.0, x0.1 + t1.1);
                        dst[base + m] = (t2.0 - t3.1, t2.1 + t3.0);
                        dst[base + 2 * m] = (t2.0 + t3.1, t2.1 - t3.0);
                    }
                }
            }
            5 => {
                let c1 = (2.0 * PI / 5.0).cos();
                let s1 = sign * (2.0 * PI / 5.0).sin();
                let c2 = (4.0 * PI / 5.0).cos();
                let s2 = sign * (4.0 * PI / 5.0).sin();
                for j in 0..m {
                    let th = angle_step * j as f64;
                    let (w1s, w1c) = th.sin_cos();
                    let (w2s, w2c) = (2.0 * th).sin_cos();
                    let (w3s, w3c) = (3.0 * th).sin_cos();
                    let (w4s, w4c) = (4.0 * th).sin_cos();
                    for k in 0..l {
                        let x0 = src[k * m + j];
                        let r1 = src[(k + l) * m + j];
                        let r2 = src[(k + 2 * l) * m + j];
                        let r3 = src[(k + 3 * l) * m + j];
                        let r4 = src[(k + 4 * l) * m + j];
                        let x1 = (r1.0 * w1c - r1.1 * w1s, r1.0 * w1s + r1.1 * w1c);
                        let x2 = (r2.0 * w2c - r2.1 * w2s, r2.0 * w2s + r2.1 * w2c);
                        let x3 = (r3.0 * w3c - r3.1 * w3s, r3.0 * w3s + r3.1 * w3c);
                        let x4 = (r4.0 * w4c - r4.1 * w4s, r4.0 * w4s + r4.1 * w4c);
                        let t1 = (x1.0 + x4.0, x1.1 + x4.1);
                        let t2 = (x2.0 + x3.0, x2.1 + x3.1);
                        let t3 = (x1.0 - x4.0, x1.1 - x4.1);
                        let t4 = (x2.0 - x3.0, x2.1 - x3.1);
                        let m1 = (x0.0 + c1 * t1.0 + c2 * t2.0, x0.1 + c1 * t1.1 + c2 * t2.1);
                        let m2 = (x0.0 + c2 * t1.0 + c1 * t2.0, x0.1 + c2 * t1.1 + c1 * t2.1);
                        let n1 = (s1 * t3.0 + s2 * t4.0, s1 * t3.1 + s2 * t4.1);
                        let n2 = (s2 * t3.0 - s1 * t4.0, s2 * t3.1 - s1 * t4.1);
                        let base = k * 5 * m + j;
                        dst[base] = (x0.0 + t1.0 + t2.0, x0.1 + t1.1 + t2.1);
                        dst[base + m] = (m1.0 - n1.1, m1.1 + n1.0);
                        dst[base + 2 * m] = (m2.0 - n2.1, m2.1 + n2.0);
                        dst[base + 3 * m] = (m2.0 + n2.1, m2.1 - n2.0);
                        dst[base + 4 * m] = (m1.0 + n1.1, m1.1 - n1.0);
                    }
                }
            }
            _ => unreachable!(),
        }
        m *= r;
        in_data = !in_data;
    }
    if !in_data {
        data.copy_from_slice(scratch);
    }
}

/// In-place 3D complex FFT on row-major `[k0 * (K1 * K2) + k1 * K2 + k2]`.
pub(crate) fn fft_3d(grid: &mut [(f64, f64)], dims: [usize; 3], inverse: bool) {
    let [k0, k1, k2] = dims;
    let k12 = k1 * k2;
    // Axis 2 (contiguous rows of length k2)
    #[cfg(feature = "rayon")]
    if k0 * k12 >= 16384 {
        use rayon::prelude::*;
        crate::run_in_rayon_pool(|| {
            grid.par_chunks_exact_mut(k2).for_each(|row| {
                let mut scr = vec![(0.0, 0.0); k2];
                fft_1d(row, &mut scr, inverse);
            });
        });
    } else {
        let mut scr = vec![(0.0, 0.0); k2];
        for row in grid.chunks_exact_mut(k2) {
            fft_1d(row, &mut scr, inverse);
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut scr = vec![(0.0, 0.0); k2];
        for row in grid.chunks_exact_mut(k2) {
            fft_1d(row, &mut scr, inverse);
        }
    }

    // Axis 1 (slabs of k1 * k2)
    #[cfg(feature = "rayon")]
    if k0 * k12 >= 16384 {
        use rayon::prelude::*;
        crate::run_in_rayon_pool(|| {
            grid.par_chunks_exact_mut(k12).for_each(|slab| {
                let mut line = vec![(0.0, 0.0); k1];
                let mut scr = vec![(0.0, 0.0); k1];
                for i2 in 0..k2 {
                    for i1 in 0..k1 {
                        line[i1] = slab[i1 * k2 + i2];
                    }
                    fft_1d(&mut line, &mut scr, inverse);
                    for i1 in 0..k1 {
                        slab[i1 * k2 + i2] = line[i1];
                    }
                }
            });
        });
    } else {
        let mut line = vec![(0.0, 0.0); k1];
        let mut scr = vec![(0.0, 0.0); k1];
        for slab in grid.chunks_exact_mut(k12) {
            for i2 in 0..k2 {
                for i1 in 0..k1 {
                    line[i1] = slab[i1 * k2 + i2];
                }
                fft_1d(&mut line, &mut scr, inverse);
                for i1 in 0..k1 {
                    slab[i1 * k2 + i2] = line[i1];
                }
            }
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut line = vec![(0.0, 0.0); k1];
        let mut scr = vec![(0.0, 0.0); k1];
        for slab in grid.chunks_exact_mut(k12) {
            for i2 in 0..k2 {
                for i1 in 0..k1 {
                    line[i1] = slab[i1 * k2 + i2];
                }
                fft_1d(&mut line, &mut scr, inverse);
                for i1 in 0..k1 {
                    slab[i1 * k2 + i2] = line[i1];
                }
            }
        }
    }

    // Axis 0 (columns along k0, stride k12)
    #[cfg(feature = "rayon")]
    if k0 * k12 >= 16384 {
        use rayon::prelude::*;
        // Gather columns in parallel into temporary column slices or transpose-free chunks
        let cols: Vec<Vec<(f64, f64)>> = crate::run_in_rayon_pool(|| {
            (0..k12)
                .into_par_iter()
                .map(|ij| {
                    let mut line = vec![(0.0, 0.0); k0];
                    let mut scr = vec![(0.0, 0.0); k0];
                    for i0 in 0..k0 {
                        line[i0] = grid[i0 * k12 + ij];
                    }
                    fft_1d(&mut line, &mut scr, inverse);
                    line
                })
                .collect()
        });
        for (ij, line) in cols.into_iter().enumerate() {
            for i0 in 0..k0 {
                grid[i0 * k12 + ij] = line[i0];
            }
        }
    } else {
        let mut line = vec![(0.0, 0.0); k0];
        let mut scr = vec![(0.0, 0.0); k0];
        for ij in 0..k12 {
            for i0 in 0..k0 {
                line[i0] = grid[i0 * k12 + ij];
            }
            fft_1d(&mut line, &mut scr, inverse);
            for i0 in 0..k0 {
                grid[i0 * k12 + ij] = line[i0];
            }
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut line = vec![(0.0, 0.0); k0];
        let mut scr = vec![(0.0, 0.0); k0];
        for ij in 0..k12 {
            for i0 in 0..k0 {
                line[i0] = grid[i0 * k12 + ij];
            }
            fft_1d(&mut line, &mut scr, inverse);
            for i0 in 0..k0 {
                grid[i0 * k12 + ij] = line[i0];
            }
        }
    }
}

/// Maximum supported B-spline order (fixed stack array size).
pub(crate) const MAX_SPLINE_ORDER: usize = 6;

/// Evaluate cardinal B-spline `M_p(w + l)` and its 1st, 2nd, 3rd derivatives w.r.t. `u = n0 + w`
/// for `l = 0..p` (`w in [0, 1)`), supporting `p = 4` or `p = 6`.
#[inline]
pub(crate) fn bspline_and_derivs(
    w: f64,
    p: usize,
) -> (
    [f64; MAX_SPLINE_ORDER],
    [f64; MAX_SPLINE_ORDER],
    [f64; MAX_SPLINE_ORDER],
    [f64; MAX_SPLINE_ORDER],
) {
    debug_assert!(p == 4 || p == 6);
    // Build M_2, M_3, ..., M_p in place, saving M_{p-3}, M_{p-2}, M_{p-1}.
    let mut a = [0.0; MAX_SPLINE_ORDER];
    let mut b_p3 = [0.0; MAX_SPLINE_ORDER];
    let mut b_p2 = [0.0; MAX_SPLINE_ORDER];
    let mut b_p1 = [0.0; MAX_SPLINE_ORDER];

    // Order 1 (needed if p == 4 -> M_{p-3} = M_1)
    a[0] = 1.0;
    if p == 4 {
        b_p3 = a;
    }
    // Order 2: M_2(w) = w, M_2(w+1) = 1 - w
    a[1] = 1.0 - w;
    a[0] = w;
    if p == 4 {
        b_p2 = a;
    }
    for k in 3..=p {
        let inv = 1.0 / (k - 1) as f64;
        a[k - 1] = ((1.0 - w) * inv) * a[k - 2];
        for l in (1..(k - 1)).rev() {
            a[l] = ((w + l as f64) * a[l] + (k as f64 - l as f64 - w) * a[l - 1]) * inv;
        }
        a[0] *= w * inv;
        if k + 3 == p {
            b_p3 = a;
        } else if k + 2 == p {
            b_p2 = a;
        } else if k + 1 == p {
            b_p1 = a;
        }
    }

    let get = |arr: &[f64; MAX_SPLINE_ORDER], idx: isize| -> f64 {
        if idx >= 0 && (idx as usize) < MAX_SPLINE_ORDER {
            arr[idx as usize]
        } else {
            0.0
        }
    };
    let mut d1 = [0.0; MAX_SPLINE_ORDER];
    let mut d2 = [0.0; MAX_SPLINE_ORDER];
    let mut d3 = [0.0; MAX_SPLINE_ORDER];
    for l in 0..p {
        let li = l as isize;
        d1[l] = get(&b_p1, li) - get(&b_p1, li - 1);
        d2[l] = get(&b_p2, li) - 2.0 * get(&b_p2, li - 1) + get(&b_p2, li - 2);
        d3[l] = get(&b_p3, li)
            - 3.0 * get(&b_p3, li - 1)
            + 3.0 * get(&b_p3, li - 2)
            - get(&b_p3, li - 3);
    }
    (a, d1, d2, d3)
}

/// Compute `|b(m)|^2` for `m = 0..k_dim` for cardinal B-spline order `p`.
pub(super) fn bspline_moduli_sq(k_dim: usize, p: usize) -> Vec<f64> {
    // M_p(j + 1) for j = 0..p-1 (at w = 0, a[j+1] = M_p(j+1))
    let (m0, _, _, _) = bspline_and_derivs(0.0, p);
    let mut mod_sq = vec![0.0; k_dim];
    for (m, slot) in mod_sq.iter_mut().enumerate() {
        let mut re = 0.0;
        let mut im = 0.0;
        let base = 2.0 * PI * m as f64 / k_dim as f64;
        for j in 0..(p - 1) {
            let (s, c) = (base * j as f64).sin_cos();
            re += m0[j + 1] * c;
            im += m0[j + 1] * s;
        }
        let mag2 = re * re + im * im;
        *slot = if mag2 > 1.0e-12 { 1.0 / mag2 } else { 0.0 };
    }
    mod_sq
}

pub(super) fn mesh_dimensions(cell: &Cell, grid_spacing: f64) -> [usize; 3] {
    cell.perp_widths.map(|width| next_smooth_even((width / grid_spacing).ceil() as usize))
}

/// Per-atom precomputed B-spline weights and grid indices.
#[derive(Clone, Debug)]
struct AtomSpline {
    idx: [[usize; MAX_SPLINE_ORDER]; 3],
    m0: [[f64; MAX_SPLINE_ORDER]; 3],
    m1: [[f64; MAX_SPLINE_ORDER]; 3],
    m2: [[f64; MAX_SPLINE_ORDER]; 3],
    m3: [[f64; MAX_SPLINE_ORDER]; 3],
}

/// Precomputed SPME reciprocal-space table (`O(N + K^3)` memory, `O(N log N)` per matvec).
#[derive(Clone, Debug)]
pub(crate) struct SpmeTable {
    dims: [usize; 3],
    order: usize,
    /// `K_alpha * H^{-1}_{beta, alpha}`: transforms Cartesian gradient/dipole to grid-fractional.
    /// `u_alpha = sum_beta r_beta * k_hinv[beta][alpha]`.
    k_hinv: [[f64; 3]; 3],
    /// Precomputed influence function `C(m) = (4*pi / (V k^2)) exp(-k^2 / (4 kappa^2)) |b(m)|^2`.
    c_grid: Vec<f64>,
    /// Reciprocal wavevector `k` and virial coefficient `b_vir` per grid point for stress.
    k_grid: Vec<[f64; 3]>,
    b_vir_grid: Vec<f64>,
    splines: Vec<AtomSpline>,
    n: usize,
}

impl SpmeTable {
    pub(crate) fn build(
        cell: &Cell,
        p_box: &[[f64; 3]],
        kappa: f64,
        grid_spacing: f64,
        spline_order: usize,
    ) -> Self {
        let p = if spline_order <= 4 { 4 } else { 6 };
        let dims = mesh_dimensions(cell, grid_spacing);
        let [k0, k1, k2] = dims;
        let ng = k0 * k1 * k2;
        let b0 = bspline_moduli_sq(k0, p);
        let b1 = bspline_moduli_sq(k1, p);
        let b2 = bspline_moduli_sq(k2, p);

        let inv_4k2 = 1.0 / (4.0 * kappa * kappa);
        let pref = 4.0 * PI / cell.volume;
        let mut c_grid = vec![0.0; ng];
        let mut k_grid = vec![[0.0; 3]; ng];
        let mut b_vir_grid = vec![0.0; ng];

        let signed = |i: usize, k: usize| -> i32 {
            if i <= k / 2 {
                i as i32
            } else {
                i as i32 - k as i32
            }
        };

        for i0 in 0..k0 {
            let m0 = signed(i0, k0);
            let nyq0 = k0 % 2 == 0 && i0 == k0 / 2;
            for i1 in 0..k1 {
                let m1 = signed(i1, k1);
                let nyq1 = k1 % 2 == 0 && i1 == k1 / 2;
                for i2 in 0..k2 {
                    let idx = (i0 * k1 + i1) * k2 + i2;
                    let nyq2 = k2 % 2 == 0 && i2 == k2 / 2;
                    if (i0 == 0 && i1 == 0 && i2 == 0) || nyq0 || nyq1 || nyq2 {
                        continue;
                    }
                    let m2 = signed(i2, k2);
                    let kv = [
                        m0 as f64 * cell.recip[0][0]
                            + m1 as f64 * cell.recip[1][0]
                            + m2 as f64 * cell.recip[2][0],
                        m0 as f64 * cell.recip[0][1]
                            + m1 as f64 * cell.recip[1][1]
                            + m2 as f64 * cell.recip[2][1],
                        m0 as f64 * cell.recip[0][2]
                            + m1 as f64 * cell.recip[1][2]
                            + m2 as f64 * cell.recip[2][2],
                    ];
                    let k2_val = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2];
                    if k2_val > 0.0 {
                        let a_k = (pref / k2_val) * (-k2_val * inv_4k2).exp();
                        c_grid[idx] = a_k * b0[i0] * b1[i1] * b2[i2];
                        k_grid[idx] = kv;
                        b_vir_grid[idx] = 2.0 * (1.0 / k2_val + inv_4k2);
                    }
                }
            }
        }

        let mut k_hinv = [[0.0; 3]; 3];
        for beta in 0..3 {
            for alpha in 0..3 {
                k_hinv[beta][alpha] = cell.h_inv[beta][alpha] * dims[alpha] as f64;
            }
        }

        let n = p_box.len();
        let mut splines = Vec::with_capacity(n);
        for &r in p_box {
            let s = cell.cart_to_frac(r);
            let mut idx_a = [[0usize; MAX_SPLINE_ORDER]; 3];
            let mut m0_a = [[0.0; MAX_SPLINE_ORDER]; 3];
            let mut m1_a = [[0.0; MAX_SPLINE_ORDER]; 3];
            let mut m2_a = [[0.0; MAX_SPLINE_ORDER]; 3];
            let mut m3_a = [[0.0; MAX_SPLINE_ORDER]; 3];
            for ax in 0..3 {
                let kd = dims[ax] as i64;
                let u = s[ax].rem_euclid(1.0) * kd as f64;
                let n0 = u.floor() as i64;
                let w = u - n0 as f64;
                let (v0, v1, v2, v3) = bspline_and_derivs(w, p);
                for l in 0..p {
                    idx_a[ax][l] = (n0 - l as i64).rem_euclid(kd) as usize;
                }
                m0_a[ax] = v0;
                m1_a[ax] = v1;
                m2_a[ax] = v2;
                m3_a[ax] = v3;
            }
            splines.push(AtomSpline {
                idx: idx_a,
                m0: m0_a,
                m1: m1_a,
                m2: m2_a,
                m3: m3_a,
            });
        }

        Self {
            dims,
            order: p,
            k_hinv,
            c_grid,
            k_grid,
            b_vir_grid,
            splines,
            n,
        }
    }

    #[inline]
    fn cart_vec_to_grid(&self, v: [f64; 3]) -> [f64; 3] {
        [
            v[0] * self.k_hinv[0][0] + v[1] * self.k_hinv[1][0] + v[2] * self.k_hinv[2][0],
            v[0] * self.k_hinv[0][1] + v[1] * self.k_hinv[1][1] + v[2] * self.k_hinv[2][1],
            v[0] * self.k_hinv[0][2] + v[1] * self.k_hinv[1][2] + v[2] * self.k_hinv[2][2],
        ]
    }

    #[inline]
    fn grid_grad_to_cart(&self, g_u: [f64; 3]) -> [f64; 3] {
        [
            self.k_hinv[0][0] * g_u[0] + self.k_hinv[0][1] * g_u[1] + self.k_hinv[0][2] * g_u[2],
            self.k_hinv[1][0] * g_u[0] + self.k_hinv[1][1] * g_u[1] + self.k_hinv[1][2] * g_u[2],
            self.k_hinv[2][0] * g_u[0] + self.k_hinv[2][1] * g_u[1] + self.k_hinv[2][2] * g_u[2],
        ]
    }

    #[inline]
    fn cart_quad_to_grid(&self, q_cart: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        // q_grid[a][b] = sum_{c,d} k_hinv[c][a] * q_cart[c][d] * k_hinv[d][b]
        let mut tmp = [[0.0; 3]; 3];
        for c in 0..3 {
            for b in 0..3 {
                tmp[c][b] = q_cart[c][0] * self.k_hinv[0][b]
                    + q_cart[c][1] * self.k_hinv[1][b]
                    + q_cart[c][2] * self.k_hinv[2][b];
            }
        }
        let mut out = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                out[a][b] = self.k_hinv[0][a] * tmp[0][b]
                    + self.k_hinv[1][a] * tmp[1][b]
                    + self.k_hinv[2][a] * tmp[2][b];
            }
        }
        out
    }

    #[inline]
    fn grid_hess_to_cart(&self, h_u: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        // h_cart[c][d] = sum_{a,b} k_hinv[c][a] * h_u[a][b] * k_hinv[d][b]
        let mut tmp = [[0.0; 3]; 3];
        for a in 0..3 {
            for d in 0..3 {
                tmp[a][d] = h_u[a][0] * self.k_hinv[d][0]
                    + h_u[a][1] * self.k_hinv[d][1]
                    + h_u[a][2] * self.k_hinv[d][2];
            }
        }
        let mut out = [[0.0; 3]; 3];
        for c in 0..3 {
            for d in 0..3 {
                out[c][d] = self.k_hinv[c][0] * tmp[0][d]
                    + self.k_hinv[c][1] * tmp[1][d]
                    + self.k_hinv[c][2] * tmp[2][d];
            }
        }
        out
    }

    /// Spread charges `q` (optional) and Cartesian dipoles `mu` (optional, flat `3*n`) onto a
    /// complex 3D grid `(re, 0.0)`.
    fn spread_q_mu(&self, q: Option<&[f64]>, mu_flat: Option<&[f64]>) -> Vec<(f64, f64)> {
        let [k0, k1, k2] = self.dims;
        let ng = k0 * k1 * k2;
        let p = self.order;
        let mut grid = vec![(0.0, 0.0); ng];
        for i in 0..self.n {
            let sp = &self.splines[i];
            let qi = q.map_or(0.0, |v| v[i]);
            let mu_u = mu_flat.map_or([0.0; 3], |m| {
                self.cart_vec_to_grid([m[3 * i], m[3 * i + 1], m[3 * i + 2]])
            });
            let has_m = mu_flat.is_some() && (mu_u[0] != 0.0 || mu_u[1] != 0.0 || mu_u[2] != 0.0);
            if qi == 0.0 && !has_m {
                continue;
            }
            for l0 in 0..p {
                let g0 = sp.idx[0][l0] * k1;
                let a0 = sp.m0[0][l0];
                let d0 = sp.m1[0][l0];
                for l1 in 0..p {
                    let g01 = (g0 + sp.idx[1][l1]) * k2;
                    let a1 = sp.m0[1][l1];
                    let d1 = sp.m1[1][l1];
                    let a01 = a0 * a1;
                    let c01 = qi * a01 + mu_u[0] * (d0 * a1) + mu_u[1] * (a0 * d1);
                    let m2_coef = mu_u[2] * a01;
                    for l2 in 0..p {
                        let g = g01 + sp.idx[2][l2];
                        grid[g].0 += c01 * sp.m0[2][l2] + m2_coef * sp.m1[2][l2];
                    }
                }
            }
        }
        grid
    }

    /// Spread permanent quadrupoles `+(1/3) sum_{a,b} Q_grid[a][b] d_a d_b M` onto a complex 3D grid.
    fn spread_quadrupoles(&self, frames: &[LocalAtomFrame]) -> Vec<(f64, f64)> {
        let [k0, k1, k2] = self.dims;
        let ng = k0 * k1 * k2;
        let p = self.order;
        let mut grid = vec![(0.0, 0.0); ng];
        for (i, f) in frames.iter().enumerate() {
            if !f.has_q {
                continue;
            }
            let qu = self.cart_quad_to_grid(&f.q_tens);
            let third = 1.0 / 3.0;
            let q00 = third * qu[0][0];
            let q11 = third * qu[1][1];
            let q22 = third * qu[2][2];
            let q01 = (2.0 * third) * qu[0][1];
            let q02 = (2.0 * third) * qu[0][2];
            let q12 = (2.0 * third) * qu[1][2];
            let sp = &self.splines[i];
            for l0 in 0..p {
                let g0 = sp.idx[0][l0] * k1;
                let (a0, b0, c0) = (sp.m0[0][l0], sp.m1[0][l0], sp.m2[0][l0]);
                for l1 in 0..p {
                    let g01 = (g0 + sp.idx[1][l1]) * k2;
                    let (a1, b1, c1) = (sp.m0[1][l1], sp.m1[1][l1], sp.m2[1][l1]);
                    let t_m0 = q00 * (c0 * a1) + q11 * (a0 * c1) + q01 * (b0 * b1);
                    let t_m1 = q02 * (b0 * a1) + q12 * (a0 * b1);
                    let t_m2 = q22 * (a0 * a1);
                    for l2 in 0..p {
                        let g = g01 + sp.idx[2][l2];
                        grid[g].0 += t_m0 * sp.m0[2][l2] + t_m1 * sp.m1[2][l2] + t_m2 * sp.m2[2][l2];
                    }
                }
            }
        }
        grid
    }

    /// Convolve real-space source grid `G` with influence function `C`:
    /// `Phi = FFT( C * IFFT(G) )`. Returns real part of `Phi`.
    fn convolve(&self, mut g_grid: Vec<(f64, f64)>) -> Vec<f64> {
        fft_3d(&mut g_grid, self.dims, true);
        for (slot, &c) in g_grid.iter_mut().zip(&self.c_grid) {
            slot.0 *= c;
            slot.1 *= c;
        }
        fft_3d(&mut g_grid, self.dims, false);
        g_grid.into_iter().map(|z| z.0).collect()
    }

    /// Gather potential `phi` and grid-fractional gradient `d phi / du` at atom `i` from `phi_grid`.
    #[inline]
    fn gather_val_grad(&self, phi_grid: &[f64], i: usize) -> (f64, [f64; 3]) {
        let [_, k1, k2] = self.dims;
        let p = self.order;
        let sp = &self.splines[i];
        let mut val = 0.0;
        let mut g0_acc = 0.0;
        let mut g1_acc = 0.0;
        let mut g2_acc = 0.0;
        for l0 in 0..p {
            let g0 = sp.idx[0][l0] * k1;
            let (a0, d0) = (sp.m0[0][l0], sp.m1[0][l0]);
            for l1 in 0..p {
                let g01 = (g0 + sp.idx[1][l1]) * k2;
                let (a1, d1) = (sp.m0[1][l1], sp.m1[1][l1]);
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                for l2 in 0..p {
                    let phi = phi_grid[g01 + sp.idx[2][l2]];
                    s0 += phi * sp.m0[2][l2];
                    s1 += phi * sp.m1[2][l2];
                }
                val += a0 * a1 * s0;
                g0_acc += d0 * a1 * s0;
                g1_acc += a0 * d1 * s0;
                g2_acc += a0 * a1 * s1;
            }
        }
        (val, [g0_acc, g1_acc, g2_acc])
    }

    /// Gather 2nd grid-fractional derivatives `H[a][b] = d^2 phi / (du_a du_b)` at atom `i`.
    #[inline]
    fn gather_hess(&self, phi_grid: &[f64], i: usize) -> [[f64; 3]; 3] {
        let [_, k1, k2] = self.dims;
        let p = self.order;
        let sp = &self.splines[i];
        let (mut h00, mut h11, mut h22, mut h01, mut h02, mut h12) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for l0 in 0..p {
            let g0 = sp.idx[0][l0] * k1;
            let (a0, b0, c0) = (sp.m0[0][l0], sp.m1[0][l0], sp.m2[0][l0]);
            for l1 in 0..p {
                let g01 = (g0 + sp.idx[1][l1]) * k2;
                let (a1, b1, c1) = (sp.m0[1][l1], sp.m1[1][l1], sp.m2[1][l1]);
                let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
                for l2 in 0..p {
                    let phi = phi_grid[g01 + sp.idx[2][l2]];
                    s0 += phi * sp.m0[2][l2];
                    s1 += phi * sp.m1[2][l2];
                    s2 += phi * sp.m2[2][l2];
                }
                h00 += c0 * a1 * s0;
                h11 += a0 * c1 * s0;
                h22 += a0 * a1 * s2;
                h01 += b0 * b1 * s0;
                h02 += b0 * a1 * s1;
                h12 += a0 * b1 * s1;
            }
        }
        [[h00, h01, h02], [h01, h11, h12], [h02, h12, h22]]
    }

    /// Gather 3rd grid-fractional derivatives contracted with symmetric `q_u`:
    /// `f_u[a] = (1/3) sum_{b,c} q_u[b][c] d^3 phi / (du_a du_b du_c)`.
    #[inline]
    fn gather_quad_force_u(&self, phi_grid: &[f64], i: usize, qu: &[[f64; 3]; 3]) -> [f64; 3] {
        let [_, k1, k2] = self.dims;
        let p = self.order;
        let sp = &self.splines[i];
        let third = 1.0 / 3.0;
        let q00 = third * qu[0][0];
        let q11 = third * qu[1][1];
        let q22 = third * qu[2][2];
        let q01 = (2.0 * third) * qu[0][1];
        let q02 = (2.0 * third) * qu[0][2];
        let q12 = (2.0 * third) * qu[1][2];

        let mut f0 = 0.0;
        let mut f1 = 0.0;
        let mut f2 = 0.0;
        for l0 in 0..p {
            let g0 = sp.idx[0][l0] * k1;
            let (a0, b0, c0, e0) = (sp.m0[0][l0], sp.m1[0][l0], sp.m2[0][l0], sp.m3[0][l0]);
            for l1 in 0..p {
                let g01 = (g0 + sp.idx[1][l1]) * k2;
                let (a1, b1, c1, e1) = (sp.m0[1][l1], sp.m1[1][l1], sp.m2[1][l1], sp.m3[1][l1]);
                let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                for l2 in 0..p {
                    let phi = phi_grid[g01 + sp.idx[2][l2]];
                    s0 += phi * sp.m0[2][l2];
                    s1 += phi * sp.m1[2][l2];
                    s2 += phi * sp.m2[2][l2];
                    s3 += phi * sp.m3[2][l2];
                }
                // d/du0 of (q00 c0 a1 s0 + q11 a0 c1 s0 + q22 a0 a1 s2 + q01 b0 b1 s0 + q02 b0 a1 s1 + q12 a0 b1 s1)
                f0 += q00 * (e0 * a1 * s0)
                    + q11 * (b0 * c1 * s0)
                    + q22 * (b0 * a1 * s2)
                    + q01 * (c0 * b1 * s0)
                    + q02 * (c0 * a1 * s1)
                    + q12 * (b0 * b1 * s1);
                // d/du1
                f1 += q00 * (c0 * b1 * s0)
                    + q11 * (a0 * e1 * s0)
                    + q22 * (a0 * b1 * s2)
                    + q01 * (b0 * c1 * s0)
                    + q02 * (b0 * b1 * s1)
                    + q12 * (a0 * c1 * s1);
                // d/du2
                f2 += q00 * (c0 * a1 * s1)
                    + q11 * (a0 * c1 * s1)
                    + q22 * (a0 * a1 * s3)
                    + q01 * (b0 * b1 * s1)
                    + q02 * (b0 * a1 * s2)
                    + q12 * (a0 * b1 * s2);
            }
        }
        [f0, f1, f2]
    }

    /// Add SPME reciprocal-space coupled operator action:
    /// `w += +dE_rec/dq`, `out_mu += +dE_rec/dmu`.
    pub(crate) fn add_coupled(&self, q: &[f64], mu: &[f64], w: &mut [f64], out_mu: &mut [f64]) {
        let with_mu = !mu.is_empty();
        let g = self.spread_q_mu(Some(q), with_mu.then_some(mu));
        let phi = self.convolve(g);
        for i in 0..self.n {
            let (val, gu) = self.gather_val_grad(&phi, i);
            w[i] += val;
            if with_mu {
                let gc = self.grid_grad_to_cart(gu);
                out_mu[3 * i] += gc[0];
                out_mu[3 * i + 1] += gc[1];
                out_mu[3 * i + 2] += gc[2];
            }
        }
    }

    /// Add SPME reciprocal-space permanent-multipole potentials and fields:
    /// `phi_q` (from permanent quadrupoles), `phi_mu_perm` (from permanent dipoles),
    /// `field_mu_perm = -dE_rec/dmu_ind` (from permanent dipoles).
    pub(crate) fn add_perm_multipoles(
        &self,
        frames: &[LocalAtomFrame],
        phi_q: &mut [f64],
        phi_mu_perm: &mut [f64],
        field_mu_perm: &mut [f64],
    ) {
        let any_mu = frames.iter().any(|f| f.has_mu);
        if any_mu {
            let mut mu_perm_flat = vec![0.0; 3 * self.n];
            for (i, f) in frames.iter().enumerate() {
                if f.has_mu {
                    mu_perm_flat[3 * i] = f.mu_perm[0];
                    mu_perm_flat[3 * i + 1] = f.mu_perm[1];
                    mu_perm_flat[3 * i + 2] = f.mu_perm[2];
                }
            }
            let g_mu = self.spread_q_mu(None, Some(&mu_perm_flat));
            let phi_mu = self.convolve(g_mu);
            for i in 0..self.n {
                let (val, gu) = self.gather_val_grad(&phi_mu, i);
                phi_mu_perm[i] += val;
                // field_mu_perm = -dE/dmu_ind = -grad_cart(phi_mu)
                let gc = self.grid_grad_to_cart(gu);
                field_mu_perm[3 * i] -= gc[0];
                field_mu_perm[3 * i + 1] -= gc[1];
                field_mu_perm[3 * i + 2] -= gc[2];
            }
        }
        let any_q = frames.iter().any(|f| f.has_q);
        if any_q {
            let g_q = self.spread_quadrupoles(frames);
            let phi_quad = self.convolve(g_q);
            for i in 0..self.n {
                let (val, _) = self.gather_val_grad(&phi_quad, i);
                phi_q[i] += val;
            }
        }
    }

    /// Exact SPME reciprocal-space analytical gradients (`grad`, `g_mu_perm`, `g_q_tens`) and
    /// triclinic virial tensor at stationary `(q, mu_tot)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_grad_and_virial(
        &self,
        q: &[f64],
        mu_tot: &[[f64; 3]],
        frames: &[LocalAtomFrame],
        has_mp: bool,
        grad: &mut [[f64; 3]],
        g_mu_perm: &mut [[f64; 3]],
        g_q_tens: &mut [[[f64; 3]; 3]],
        virial: &mut [[f64; 3]; 3],
    ) {
        let with_mu = !mu_tot.is_empty();
        let mu_flat: Vec<f64> = if with_mu {
            mu_tot.iter().flat_map(|m| *m).collect()
        } else {
            Vec::new()
        };
        let any_q = has_mp && frames.iter().any(|f| f.has_q);

        // 1. Charge + total dipole grid -> k-space S_tot(m)
        let mut s_tot = self.spread_q_mu(Some(q), with_mu.then_some(mu_flat.as_slice()));
        fft_3d(&mut s_tot, self.dims, true);

        // Virial from dA(k)/depsilon_ab on 0.5 * C(m) * |S_tot(m)|^2
        let ng = s_tot.len();
        let mut phi_tot_c = vec![(0.0, 0.0); ng];
        for idx in 0..ng {
            let c = self.c_grid[idx];
            if c == 0.0 {
                continue;
            }
            let (sr, si) = s_tot[idx];
            let e_k = 0.5 * c * (sr * sr + si * si);
            let kv = self.k_grid[idx];
            let bv = self.b_vir_grid[idx];
            for (a, vrow) in virial.iter_mut().enumerate() {
                vrow[a] -= e_k;
                let ka = e_k * bv * kv[a];
                for (vb, &kb) in vrow.iter_mut().zip(&kv) {
                    *vb += ka * kb;
                }
            }
            phi_tot_c[idx] = (c * sr, c * si);
        }
        fft_3d(&mut phi_tot_c, self.dims, false);
        let phi_tot: Vec<f64> = phi_tot_c.into_iter().map(|z| z.0).collect();

        // Atomic forces + permanent dipole torque + dipole strain virial from phi_tot
        for i in 0..self.n {
            let (_, gu) = self.gather_val_grad(&phi_tot, i);
            let mut fu = [q[i] * gu[0], q[i] * gu[1], q[i] * gu[2]];
            if with_mu {
                let mu_u = self.cart_vec_to_grid(mu_tot[i]);
                let hu = self.gather_hess(&phi_tot, i);
                for a in 0..3 {
                    fu[a] += mu_u[0] * hu[a][0] + mu_u[1] * hu[a][1] + mu_u[2] * hu[a][2];
                }
                // g_mu_i = +dE_rec/dmu_i = grid_grad_to_cart(gu)
                let gm = self.grid_grad_to_cart(gu);
                // Virial from d(k . mu_tot_i)/depsilon_ab = -k_a * mu_tot_i,b => -gm[a] * mu_tot[i][b]
                for a in 0..3 {
                    for b in 0..3 {
                        virial[a][b] -= gm[a] * mu_tot[i][b];
                    }
                }
                if has_mp && frames[i].has_mu {
                    g_mu_perm[i][0] += gm[0];
                    g_mu_perm[i][1] += gm[1];
                    g_mu_perm[i][2] += gm[2];
                }
            }
            let fc = self.grid_grad_to_cart(fu);
            grad[i][0] += fc[0];
            grad[i][1] += fc[1];
            grad[i][2] += fc[2];
        }

        // 2. Charge-quadrupole reciprocal cross term: sum_m C(m) Re(S_q(m) * conj(S_Q(m)))
        if any_q {
            let mut s_q = self.spread_q_mu(Some(q), None);
            fft_3d(&mut s_q, self.dims, true);
            let mut s_quad = self.spread_quadrupoles(frames);
            fft_3d(&mut s_quad, self.dims, true);

            let mut phi_q_c = vec![(0.0, 0.0); ng];
            let mut phi_quad_c = vec![(0.0, 0.0); ng];
            for idx in 0..ng {
                let c = self.c_grid[idx];
                if c == 0.0 {
                    continue;
                }
                let (qr, qi) = s_q[idx];
                let (tr, ti) = s_quad[idx];
                let e_k = c * (qr * tr + qi * ti);
                let kv = self.k_grid[idx];
                let bv = self.b_vir_grid[idx];
                for (a, vrow) in virial.iter_mut().enumerate() {
                    vrow[a] -= e_k;
                    let ka = e_k * bv * kv[a];
                    for (vb, &kb) in vrow.iter_mut().zip(&kv) {
                        *vb += ka * kb;
                    }
                }
                phi_q_c[idx] = (c * qr, c * qi);
                phi_quad_c[idx] = (c * tr, c * ti);
            }
            fft_3d(&mut phi_q_c, self.dims, false);
            fft_3d(&mut phi_quad_c, self.dims, false);
            let phi_q: Vec<f64> = phi_q_c.into_iter().map(|z| z.0).collect();
            let phi_quad: Vec<f64> = phi_quad_c.into_iter().map(|z| z.0).collect();

            for (i, f) in frames.iter().enumerate() {
                // Force on charge q_i from quadrupole potential phi_quad
                let (_, gu_quad) = self.gather_val_grad(&phi_quad, i);
                let fc_q = self.grid_grad_to_cart([
                    q[i] * gu_quad[0],
                    q[i] * gu_quad[1],
                    q[i] * gu_quad[2],
                ]);
                grad[i][0] += fc_q[0];
                grad[i][1] += fc_q[1];
                grad[i][2] += fc_q[2];

                if f.has_q {
                    let qu = self.cart_quad_to_grid(&f.q_tens);
                    // Force on quadrupole Q_i from charge potential phi_q
                    let fu_q = self.gather_quad_force_u(&phi_q, i, &qu);
                    let fc_t = self.grid_grad_to_cart(fu_q);
                    grad[i][0] += fc_t[0];
                    grad[i][1] += fc_t[1];
                    grad[i][2] += fc_t[2];

                    // dE_rec/dQ_ab = +(1/3) d^2 phi_q / (dr_a dr_b)
                    let hu_q = self.gather_hess(&phi_q, i);
                    let hc_q = self.grid_hess_to_cart(&hu_q);
                    let mut gq_i = [[0.0; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            gq_i[a][b] = (1.0 / 3.0) * hc_q[a][b];
                            g_q_tens[i][a][b] += gq_i[a][b];
                        }
                    }
                    // Virial from d(-1/3 k^T Q_i k)/depsilon_ab = +(2/3) k_a (Q_i k)_b = -2 sum_c gq_i[a][c] Q_i[c][b]
                    for a in 0..3 {
                        for b in 0..3 {
                            let mut s = 0.0;
                            for c in 0..3 {
                                s += gq_i[a][c] * f.q_tens[c][b];
                            }
                            virial[a][b] -= 2.0 * s;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_3d_roundtrip_mixed_radix() {
        let dims = [12, 10, 15]; // 2^2*3, 2*5, 3*5
        let n = dims[0] * dims[1] * dims[2];
        let orig: Vec<(f64, f64)> = (0..n)
            .map(|i| (((i as f64) * 0.37).sin(), ((i as f64) * 0.71).cos()))
            .collect();
        let mut buf = orig.clone();
        fft_3d(&mut buf, dims, false);
        fft_3d(&mut buf, dims, true);
        let scale = 1.0 / n as f64;
        let max_err = orig
            .iter()
            .zip(&buf)
            .map(|(&(ar, ai), &(br, bi))| (ar - br * scale).hypot(ai - bi * scale))
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1.0e-12, "3D mixed-radix FFT roundtrip error {max_err}");
    }

    #[test]
    fn bspline_derivatives_match_finite_difference() {
        let eps = 1.0e-6;
        for &p in &[4usize, 6usize] {
            for &w in &[0.13, 0.5, 0.87] {
                let (m0, m1, m2, m3) = bspline_and_derivs(w, p);
                let sum: f64 = m0[..p].iter().sum();
                assert!((sum - 1.0).abs() < 1.0e-14, "partition of unity failed for p={p}");
                let (p0, p1, p2, _) = bspline_and_derivs(w + eps, p);
                let (n0, n1, n2, _) = bspline_and_derivs(w - eps, p);
                for l in 0..p {
                    let fd1 = (p0[l] - n0[l]) / (2.0 * eps);
                    let fd2 = (p1[l] - n1[l]) / (2.0 * eps);
                    let fd3 = (p2[l] - n2[l]) / (2.0 * eps);
                    assert!((m1[l] - fd1).abs() < 1.0e-8, "p={p} l={l} d1 mismatch: {} vs {fd1}", m1[l]);
                    assert!((m2[l] - fd2).abs() < 1.0e-7, "p={p} l={l} d2 mismatch: {} vs {fd2}", m2[l]);
                    assert!((m3[l] - fd3).abs() < 1.0e-6, "p={p} l={l} d3 mismatch: {} vs {fd3}", m3[l]);
                }
            }
        }
    }
}
