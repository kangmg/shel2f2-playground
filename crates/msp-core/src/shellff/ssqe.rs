//! Switched split-charge equilibration (SQE) with Thole induced dipoles.
//!
//! Unknowns are split charges `p_b` on edges (covalent bonds and donor-acceptor contacts)
//! and induced dipoles `mu_i`; atomic charges follow as `q = q^f + T p`, so every fragment
//! keeps its formal (integer) charge by construction. The functional is quadratic, its
//! stationarity conditions are linear, and at the solution the energy is variational, so
//! the gradient needs no response terms (`dq/dR`, `dmu/dR`).

use std::collections::HashMap;

use super::kernels::{erf_coulomb, overlap, slater_pair, slater_slater, switch, thole};
use super::linalg::{is_positive_definite, lu_solve, pcg};
use super::params::{
    check_positions, coincident_atoms, CoulombKernel, ShellOptions, ShellSystem, ShellffError,
    Solver, ANGLE_FLUX_WIDTH, CHARGE_FLUX_WIDTH,
};

/// One edge of the charge-flow graph; `p > 0` moves charge from atom `j` to atom `i`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub i: usize,
    pub j: usize,
    /// Softness sigma_b and its radial derivative (zero for covalent edges).
    pub sigma: f64,
    pub dsigma: f64,
    /// Bias Delta_b: saturating charge-flux bias for covalent edges, or
    /// `(delta_i - v0_i) - (delta_j - v0_j)` for intermolecular edges.
    pub bias: f64,
    /// Radial derivative `d Delta_b / d r` (non-zero only for covalent edges with `flux != 0`).
    pub dbias: f64,
    pub inter: bool,
}

/// Geometry-dependent quantities of an atom pair `i < j`, with `d = r_i - r_j`.
#[derive(Clone, Copy, Debug)]
struct Pair {
    i: usize,
    j: usize,
    inter: bool,
    d: [f64; 3],
    r: f64,
    /// Shielded Coulomb J_ij and dJ/dr.
    coul: f64,
    dcoul: f64,
    /// Core penetration: potential at q_i per unit Z_j, at q_j per unit Z_i, and the
    /// charge-independent core-core factor, each with its radial derivative.
    pen_i: f64,
    dpen_i: f64,
    pen_j: f64,
    dpen_j: f64,
    core: f64,
    dcore: f64,
    /// Thole-damped radial factors lambda3/r^3, 3 lambda5/r^5, 15 lambda7/r^7.
    t3: f64,
    t5: f64,
    t7: f64,
}

/// The part of a [`Pair`] that the matrix-vector products need, packed into one cache line.
/// `t3c` is `t3` for pairs of different fragments and zero otherwise (charge-dipole coupling
/// acts between fragments only).
#[derive(Clone, Copy, Debug)]
struct MatPair {
    i: u32,
    j: u32,
    coul: f64,
    t3: f64,
    t3c: f64,
    t5: f64,
    d: [f64; 3],
}

#[derive(Clone, Debug)]
struct PairTable {
    pairs: Vec<Pair>,
    mat: Vec<MatPair>,
    /// Core-penetration potential phi_i^core at every atom.
    phi_core: Vec<f64>,
    e_core: f64,
}

/// Which linear solver produced a solution, with convergence diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolveStats {
    /// `true` if the dense LU path was used (directly or as PCG fallback).
    pub dense: bool,
    /// PCG iterations (0 on the direct dense path).
    pub pcg_iterations: usize,
    /// `true` if PCG was tried and failed (no convergence or non-positive curvature) and the
    /// result comes from the dense fallback.
    pub pcg_failed: bool,
    /// Number of intermolecular (donor-acceptor) edges at this geometry.
    pub inter_edges: usize,
    /// Intermolecular edges whose driving force `g_b` opposes the type bias
    /// `delta_i - delta_j`; non-zero flags a structure outside the fitted regime.
    pub ct_sign_violations: usize,
}

type AngleFluxGrad = ([f64; 3], [f64; 3]);

/// Compact PCG warm-start state (`O(N + E)` memory, excluding the `O(N^2)` pair table).
#[derive(Clone, Debug)]
pub struct WarmGuess {
    pub n_atoms: usize,
    pub edge_p: Vec<(usize, usize, f64)>,
    pub mu: Vec<[f64; 3]>,
}

/// Stationary point of the charge functional at one geometry.
#[derive(Clone, Debug)]
pub struct SsqeSolution {
    pub q: Vec<f64>,
    pub mu: Vec<[f64; 3]>,
    /// Atomic chemical potentials `v_i = dE/dq_i`.
    pub v: Vec<f64>,
    pub edges: Vec<Edge>,
    /// Edge driving forces `g_b = v_i - v_j + Delta_b` and split charges `p_b = -sigma_b g_b`.
    pub g: Vec<f64>,
    pub p: Vec<f64>,
    /// Value of the charge functional (hartree), including the core-core penetration term.
    pub energy: f64,
    pub stats: SolveStats,
    table: PairTable,
    angle_grads: Vec<AngleFluxGrad>,
}

impl SsqeSolution {
    /// Extract a lightweight `O(N + E)` warm-start guess for a subsequent nearby geometry.
    pub fn warm_guess(&self) -> WarmGuess {
        WarmGuess {
            n_atoms: self.q.len(),
            edge_p: self
                .edges
                .iter()
                .zip(&self.p)
                .map(|(e, &p)| (e.i, e.j, p))
                .collect(),
            mu: self.mu.clone(),
        }
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn shielded_coulomb(
    sys: &ShellSystem,
    opts: &ShellOptions,
    i: usize,
    j: usize,
    r: f64,
) -> (f64, f64) {
    match opts.kernel {
        CoulombKernel::Slater => slater_slater(sys.slater_a[i], sys.slater_a[j], r),
        CoulombKernel::Erf => erf_coulomb(sys.slater_a[i], sys.slater_a[j], r),
    }
}

/// Pairs, packed matrix pairs, core-penetration potential and core-core energy of one row range.
type PairRows = (Vec<Pair>, Vec<MatPair>, Vec<f64>, f64);

fn build_pairs_range(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    r0: usize,
    r1: usize,
) -> Result<PairRows, ShellffError> {
    let n = sys.n_atoms();
    let with_core = opts.core_penetration && opts.kernel == CoulombKernel::Slater;
    let cap: usize = (r0..r1).map(|i| n - 1 - i).sum();
    let mut pairs = Vec::with_capacity(cap);
    let mut mat = Vec::with_capacity(cap);
    let mut phi_core = vec![0.0; n];
    let mut e_core = 0.0;
    for i in r0..r1 {
        for j in (i + 1)..n {
            let d = sub(pos[i], pos[j]);
            let r = dot3(d, d).sqrt();
            if r == 0.0 {
                return Err(coincident_atoms(i, j));
            }
            let inter = sys.frag[i] != sys.frag[j];
            let inv_r = 1.0 / r;
            let inv_r2 = inv_r * inv_r;
            let a_min = sys.slater_a[i].min(sys.slater_a[j]);
            let slater_far = opts.kernel == CoulombKernel::Slater && a_min * r > 42.0;
            let slater = (!slater_far && inter && with_core)
                .then(|| slater_pair(sys.slater_a[i], sys.slater_a[j], r));
            let (coul, dcoul) = if slater_far {
                (inv_r, -inv_r2)
            } else {
                match slater {
                    Some(k) => (k[0], k[1]),
                    None => shielded_coulomb(sys, opts, i, j, r),
                }
            };
            let mut pair = Pair {
                i,
                j,
                inter,
                d,
                r,
                coul,
                dcoul,
                pen_i: 0.0,
                dpen_i: 0.0,
                pen_j: 0.0,
                dpen_j: 0.0,
                core: 0.0,
                dcore: 0.0,
                t3: 0.0,
                t5: 0.0,
                t7: 0.0,
            };
            if let Some([_, _, f1i, d1i, f1j, d1j]) = slater {
                pair.pen_i = f1i - coul;
                pair.dpen_i = d1i - dcoul;
                pair.pen_j = f1j - coul;
                pair.dpen_j = d1j - dcoul;
                pair.core = inv_r - f1i - f1j + coul;
                pair.dcore = -inv_r2 - d1i - d1j + dcoul;
                phi_core[i] += sys.z_val[j] * pair.pen_i;
                phi_core[j] += sys.z_val[i] * pair.pen_j;
                e_core += sys.z_val[i] * sys.z_val[j] * pair.core;
            }
            if opts.dipoles {
                let r2 = r * r;
                let r3 = r2 * r;
                let x_thole = opts.a_thole * r3 / (sys.alpha[i] * sys.alpha[j]).sqrt();
                let [l3, l5, l7] = if x_thole > 42.0 {
                    [1.0, 1.0, 1.0]
                } else {
                    thole(r, sys.alpha[i], sys.alpha[j], opts.a_thole)
                };
                let inv_r3 = inv_r2 * inv_r;
                pair.t3 = l3 * inv_r3;
                pair.t5 = 3.0 * l5 * inv_r3 * inv_r2;
                pair.t7 = 15.0 * l7 * inv_r3 * inv_r2 * inv_r2;
            }
            mat.push(MatPair {
                i: i as u32,
                j: j as u32,
                coul,
                t3: pair.t3,
                t3c: if inter { pair.t3 } else { 0.0 },
                t5: pair.t5,
                d,
            });
            pairs.push(pair);
        }
    }
    Ok((pairs, mat, phi_core, e_core))
}

fn build_pairs(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
) -> Result<PairTable, ShellffError> {
    let n = sys.n_atoms();
    #[cfg(feature = "rayon")]
    if n >= 256 {
        use rayon::prelude::*;
        let n_pairs = n * n.saturating_sub(1) / 2;
        // Partition rows into ~16 work-balanced ranges
        let target = n_pairs.div_ceil(16).max(1);
        let mut ranges = Vec::with_capacity(16);
        let mut r0 = 0usize;
        let mut acc = 0usize;
        for i in 0..n {
            acc += n - 1 - i;
            if acc >= target || i + 1 == n {
                ranges.push((r0, i + 1));
                r0 = i + 1;
                acc = 0;
            }
        }
        let chunks: Vec<Result<PairRows, ShellffError>> =
            crate::run_in_rayon_pool(|| {
                ranges
                    .into_par_iter()
                    .map(|(a, b)| build_pairs_range(sys, pos, opts, a, b))
                    .collect()
            });
        let mut pairs = Vec::with_capacity(n_pairs);
        let mut mat = Vec::with_capacity(n_pairs);
        let mut phi_core = vec![0.0; n];
        let mut e_core = 0.0;
        for item in chunks {
            let (mut cp, mut cm, cphi, ce) = item?;
            pairs.append(&mut cp);
            mat.append(&mut cm);
            for (dst, &src) in phi_core.iter_mut().zip(&cphi) {
                *dst += src;
            }
            e_core += ce;
        }
        return Ok(PairTable {
            pairs,
            mat,
            phi_core,
            e_core,
        });
    }

    let (pairs, mat, phi_core, e_core) = build_pairs_range(sys, pos, opts, 0, n)?;
    Ok(PairTable {
        pairs,
        mat,
        phi_core,
        e_core,
    })
}

/// Index of the pair `i < j` in the row-ordered pair list of `n` atoms.
fn pair_index(n: usize, i: usize, j: usize) -> usize {
    i * (2 * n - i - 1) / 2 + (j - i - 1)
}

fn build_edges(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    table: &PairTable,
    opts: &ShellOptions,
) -> (Vec<Edge>, Vec<AngleFluxGrad>) {
    let n = sys.n_atoms();
    let mut edges: Vec<Edge> = sys
        .bonds
        .iter()
        .map(|b| {
            let (bias, dbias) = if b.flux == 0.0 {
                (0.0, 0.0)
            } else {
                let (lo, hi) = if b.i < b.j { (b.i, b.j) } else { (b.j, b.i) };
                let r = table.pairs[pair_index(n, lo, hi)].r;
                let t = ((r - b.r0) / CHARGE_FLUX_WIDTH).tanh();
                (b.flux * CHARGE_FLUX_WIDTH * t, b.flux * (1.0 - t * t))
            };
            Edge {
                i: b.i,
                j: b.j,
                sigma: b.sigma,
                dsigma: 0.0,
                bias,
                dbias,
                inter: false,
            }
        })
        .collect();
    let mut angle_grads = Vec::with_capacity(sys.angle_fluxes.len());
    for af in &sys.angle_fluxes {
        if af.bb_flux != 0.0 {
            let b1 = &sys.bonds[af.bond_ij];
            let b2 = &sys.bonds[af.bond_kj];
            let (lo1, hi1) = if b1.i < b1.j { (b1.i, b1.j) } else { (b1.j, b1.i) };
            let (lo2, hi2) = if b2.i < b2.j { (b2.i, b2.j) } else { (b2.j, b2.i) };
            let r1 = table.pairs[pair_index(n, lo1, hi1)].r;
            let r2 = table.pairs[pair_index(n, lo2, hi2)].r;
            let t1 = ((r1 - b1.r0) / CHARGE_FLUX_WIDTH).tanh();
            let t2 = ((r2 - b2.r0) / CHARGE_FLUX_WIDTH).tanh();
            edges[af.bond_ij].bias += af.sign_ij * af.bb_flux * CHARGE_FLUX_WIDTH * t2;
            edges[af.bond_kj].bias += af.sign_kj * af.bb_flux * CHARGE_FLUX_WIDTH * t1;
        }
        if af.flux == 0.0 {
            angle_grads.push(([0.0; 3], [0.0; 3]));
            continue;
        }
        let u = sub(pos[af.i], pos[af.j]);
        let v = sub(pos[af.k], pos[af.j]);
        let (ru, rv) = (dot3(u, u).sqrt(), dot3(v, v).sqrt());
        let c = (dot3(u, v) / (ru * rv)).clamp(-1.0, 1.0);
        let (s0, c0) = af.theta0.sin_cos();
        let x = -(c - c0) / (ANGLE_FLUX_WIDTH * s0);
        let t = x.tanh();
        let delta = af.flux * ANGLE_FLUX_WIDTH * t;
        edges[af.bond_ij].bias += af.sign_ij * delta;
        edges[af.bond_kj].bias += af.sign_kj * delta;
        let ddelta_dc = -(af.flux / s0) * (1.0 - t * t);
        let mut gdi = [0.0; 3];
        let mut gdk = [0.0; 3];
        for ax in 0..3 {
            gdi[ax] = ddelta_dc * (v[ax] / (ru * rv) - c * u[ax] / (ru * ru));
            gdk[ax] = ddelta_dc * (u[ax] / (ru * rv) - c * v[ax] / (rv * rv));
        }
        angle_grads.push((gdi, gdk));
    }
    if !opts.inter_ct {
        return (edges, angle_grads);
    }
    for pair in &table.pairs {
        let (i, j) = (pair.i, pair.j);
        let amplitude = sys.ct_c[i] * sys.ct_c[j];
        // Donor-acceptor contacts only: same-class pairs would carry nothing but the
        // electrostatically driven (wrong-direction) flow.
        if !pair.inter
            || sys.ct_class[i] * sys.ct_class[j] != -1
            || amplitude == 0.0
            || pair.r >= opts.r_off
        {
            continue;
        }
        let width = (sys.slater_a[i] * sys.slater_a[j]).sqrt();
        let (s, ds_dx) = overlap(width * pair.r);
        let (f, df) = switch(pair.r, opts.r_on, opts.r_off);
        edges.push(Edge {
            i,
            j,
            sigma: amplitude * s * f,
            dsigma: amplitude * (ds_dx * width * f + s * df),
            bias: (sys.ct_delta[i] - sys.v0[i]) - (sys.ct_delta[j] - sys.v0[j]),
            dbias: 0.0,
            inter: true,
        });
    }
    (edges, angle_grads)
}

/// Matrix-free action of the blocks of the functional's Hessian.
struct Operators<'a> {
    sys: &'a ShellSystem,
    table: &'a PairTable,
}

impl Operators<'_> {
    /// `out = A q`, with `A_ii = eta_i` and `A_ij = J_ij`.
    fn hardness(&self, q: &[f64], out: &mut [f64]) {
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.sys.eta[i] * q[i];
        }
        for p in &self.table.mat {
            let (i, j) = (p.i as usize, p.j as usize);
            out[i] += p.coul * q[j];
            out[j] += p.coul * q[i];
        }
    }

    /// `out = G q`: Thole-damped field of the charges of *other* fragments at each dipole.
    fn charge_field(&self, q: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for p in &self.table.mat {
            let (i, j) = (p.i as usize, p.j as usize);
            for k in 0..3 {
                let e = p.t3c * p.d[k];
                out[3 * i + k] += e * q[j];
                out[3 * j + k] -= e * q[i];
            }
        }
    }

    /// `out = G^T mu`: potential of the dipoles at the charges of other fragments.
    fn dipole_potential(&self, mu: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for p in &self.table.mat {
            let (i, j) = (p.i as usize, p.j as usize);
            let mi = [mu[3 * i], mu[3 * i + 1], mu[3 * i + 2]];
            let mj = [mu[3 * j], mu[3 * j + 1], mu[3 * j + 2]];
            out[j] += p.t3c * dot3(mi, p.d);
            out[i] -= p.t3c * dot3(mj, p.d);
        }
    }

    /// `out = (alpha^-1 - T^Thole) mu` (dipole-dipole coupling within and between fragments).
    fn dipole_stiffness(&self, mu: &[f64], out: &mut [f64]) {
        for (k, o) in out.iter_mut().enumerate() {
            *o = mu[k] / self.sys.alpha[k / 3];
        }
        for p in &self.table.mat {
            let (i, j) = (p.i as usize, p.j as usize);
            let mi = [mu[3 * i], mu[3 * i + 1], mu[3 * i + 2]];
            let mj = [mu[3 * j], mu[3 * j + 1], mu[3 * j + 2]];
            let (di, dj) = (dot3(mi, p.d), dot3(mj, p.d));
            for k in 0..3 {
                out[3 * i + k] -= p.t5 * p.d[k] * dj - p.t3 * mj[k];
                out[3 * j + k] -= p.t5 * p.d[k] * di - p.t3 * mi[k];
            }
        }
    }

    /// One pass over the pairs for the coupled product used by the iterative solver:
    /// `w = A q - G^T mu` and `out_mu = (alpha^-1 - T) mu - G q`.
    fn coupled(&self, q: &[f64], mu: &[f64], w: &mut [f64], out_mu: &mut [f64]) {
        for (i, o) in w.iter_mut().enumerate() {
            *o = self.sys.eta[i] * q[i];
        }
        for (k, o) in out_mu.iter_mut().enumerate() {
            *o = mu[k] / self.sys.alpha[k / 3];
        }
        #[cfg(feature = "rayon")]
        if self.table.mat.len() >= 32768 {
            use rayon::prelude::*;
            let n = w.len();
            let chunk_sz = (self.table.mat.len() / 16).max(4096);
            let parts: Vec<(Vec<f64>, Vec<f64>)> = crate::run_in_rayon_pool(|| {
                self.table
                    .mat
                    .par_chunks(chunk_sz)
                    .map(|slice| {
                        let mut lw = vec![0.0; n];
                        let mut lmu = vec![0.0; 3 * n];
                        for p in slice {
                            let (i, j) = (p.i as usize, p.j as usize);
                            let (qi, qj) = (q[i], q[j]);
                            let mi = [mu[3 * i], mu[3 * i + 1], mu[3 * i + 2]];
                            let mj = [mu[3 * j], mu[3 * j + 1], mu[3 * j + 2]];
                            let (di, dj) = (dot3(mi, p.d), dot3(mj, p.d));
                            lw[i] += p.coul * qj + p.t3c * dj;
                            lw[j] += p.coul * qi - p.t3c * di;
                            let (ai, aj) = (p.t5 * dj + p.t3c * qj, p.t5 * di - p.t3c * qi);
                            for k in 0..3 {
                                lmu[3 * i + k] -= ai * p.d[k] - p.t3 * mj[k];
                                lmu[3 * j + k] -= aj * p.d[k] - p.t3 * mi[k];
                            }
                        }
                        (lw, lmu)
                    })
                    .collect()
            });
            for (lw, lmu) in parts {
                for (dst, &src) in w.iter_mut().zip(&lw) {
                    *dst += src;
                }
                for (dst, &src) in out_mu.iter_mut().zip(&lmu) {
                    *dst += src;
                }
            }
            return;
        }
        for p in &self.table.mat {
            let (i, j) = (p.i as usize, p.j as usize);
            let (qi, qj) = (q[i], q[j]);
            let mi = [mu[3 * i], mu[3 * i + 1], mu[3 * i + 2]];
            let mj = [mu[3 * j], mu[3 * j + 1], mu[3 * j + 2]];
            let (di, dj) = (dot3(mi, p.d), dot3(mj, p.d));
            w[i] += p.coul * qj + p.t3c * dj;
            w[j] += p.coul * qi - p.t3c * di;
            let (ai, aj) = (p.t5 * dj + p.t3c * qj, p.t5 * di - p.t3c * qi);
            for k in 0..3 {
                out_mu[3 * i + k] -= ai * p.d[k] - p.t3 * mj[k];
                out_mu[3 * j + k] -= aj * p.d[k] - p.t3 * mi[k];
            }
        }
    }
}

/// Dense LU on the non-symmetric `(q, mu)` system
/// `[I + L A, -L G^T; -G, alpha^-1 - T] [q; mu] = [q^f - L chi~ - T S Delta; 0]`.
fn solve_dense(
    sys: &ShellSystem,
    table: &PairTable,
    edges: &[Edge],
    chi_eff: &[f64],
    dipoles: bool,
    check_definite: bool,
) -> Result<(Vec<f64>, Vec<f64>), ShellffError> {
    let n = sys.n_atoms();
    let m = if dipoles { 4 * n } else { n };
    if check_definite {
        // Hessian of the functional in (q, mu): [A, -G^T; -G, alpha^-1 - T]. Positive
        // definiteness of this block is sufficient for the split-charge problem to have a
        // unique minimum (the edge terms only add p^2 / (2 sigma) >= 0).
        let mut hess = vec![0.0; m * m];
        for i in 0..n {
            hess[i * m + i] = sys.eta[i];
        }
        for p in &table.pairs {
            hess[p.j * m + p.i] = p.coul;
            if !dipoles {
                continue;
            }
            for k in 0..3 {
                if p.inter {
                    hess[(n + 3 * p.i + k) * m + p.j] = -p.t3 * p.d[k];
                    hess[(n + 3 * p.j + k) * m + p.i] = p.t3 * p.d[k];
                }
                for l in 0..3 {
                    let t = p.t5 * p.d[k] * p.d[l] - if k == l { p.t3 } else { 0.0 };
                    hess[(n + 3 * p.j + k) * m + n + 3 * p.i + l] = -t;
                }
            }
        }
        if dipoles {
            for a in 0..3 * n {
                hess[(n + a) * m + n + a] = 1.0 / sys.alpha[a / 3];
            }
        }
        if !is_positive_definite(&mut hess, m) {
            return Err(ShellffError::SingularSystem(
                "charge/dipole Hessian is not positive definite (polarization catastrophe: \
                 atoms too close for the Thole/Slater damping, or invalid parameters); the \
                 stationary point would be a saddle, not a minimum"
                    .into(),
            ));
        }
    }
    let mut hard = vec![0.0; n * n];
    for i in 0..n {
        hard[i * n + i] = sys.eta[i];
    }
    for p in &table.pairs {
        hard[p.i * n + p.j] = p.coul;
        hard[p.j * n + p.i] = p.coul;
    }
    let mut lap = vec![0.0; n * n];
    let mut rhs = vec![0.0; m];
    rhs[..n].copy_from_slice(&sys.q_formal);
    for e in edges {
        lap[e.i * n + e.i] += e.sigma;
        lap[e.j * n + e.j] += e.sigma;
        lap[e.i * n + e.j] -= e.sigma;
        lap[e.j * n + e.i] -= e.sigma;
        rhs[e.i] -= e.sigma * e.bias;
        rhs[e.j] += e.sigma * e.bias;
    }
    let mut mat = vec![0.0; m * m];
    for i in 0..n {
        mat[i * m + i] = 1.0;
        for k in 0..n {
            let l = lap[i * n + k];
            if l == 0.0 {
                continue;
            }
            rhs[i] -= l * chi_eff[k];
            for j in 0..n {
                mat[i * m + j] += l * hard[k * n + j];
            }
        }
    }
    if dipoles {
        // field[(3 a + k) * n + b] = G: field component k at atom a per unit charge on b.
        let mut field = vec![0.0; 3 * n * n];
        for p in table.pairs.iter().filter(|p| p.inter) {
            for k in 0..3 {
                field[(3 * p.i + k) * n + p.j] = p.t3 * p.d[k];
                field[(3 * p.j + k) * n + p.i] = -p.t3 * p.d[k];
            }
        }
        for a in 0..3 * n {
            let row = n + a;
            mat[row * m + row] = 1.0 / sys.alpha[a / 3];
            for b in 0..n {
                let g = field[a * n + b];
                if g == 0.0 {
                    continue;
                }
                mat[row * m + b] = -g;
                for i in 0..n {
                    mat[i * m + row] -= lap[i * n + b] * g;
                }
            }
        }
        for p in &table.pairs {
            for k in 0..3 {
                for l in 0..3 {
                    let t = p.t5 * p.d[k] * p.d[l] - if k == l { p.t3 } else { 0.0 };
                    mat[(n + 3 * p.i + k) * m + n + 3 * p.j + l] = -t;
                    mat[(n + 3 * p.j + k) * m + n + 3 * p.i + l] = -t;
                }
            }
        }
    }
    if !lu_solve(&mut mat, m, &mut rhs) {
        return Err(ShellffError::SingularSystem(
            "charge/dipole matrix is singular to working precision".into(),
        ));
    }
    let mu = if dipoles {
        rhs[n..].to_vec()
    } else {
        vec![0.0; 3 * n]
    };
    rhs.truncate(n);
    Ok((rhs, mu))
}

/// Jacobi-preconditioned CG on the symmetric positive-definite system in
/// `(u = S^-1/2 p, mu)`. Returns `None` if the iteration does not converge.
fn solve_pcg(
    sys: &ShellSystem,
    table: &PairTable,
    edges: &[Edge],
    chi_eff: &[f64],
    opts: &ShellOptions,
    guess: Option<&WarmGuess>,
) -> Option<(Vec<f64>, Vec<f64>, usize)> {
    let n = sys.n_atoms();
    let ne = edges.len();
    let nd = if opts.dipoles { 3 * n } else { 0 };
    let ops = Operators { sys, table };
    let root: Vec<f64> = edges.iter().map(|e| e.sigma.sqrt()).collect();
    // q' = T S^1/2 u
    let spread = |u: &[f64], q: &mut [f64]| {
        q.fill(0.0);
        for (b, e) in edges.iter().enumerate() {
            q[e.i] += root[b] * u[b];
            q[e.j] -= root[b] * u[b];
        }
    };

    let mut pot = vec![0.0; n];
    ops.hardness(&sys.q_formal, &mut pot);
    let mut rhs = vec![0.0; ne + nd];
    for (b, e) in edges.iter().enumerate() {
        rhs[b] = -root[b] * (chi_eff[e.i] + pot[e.i] - chi_eff[e.j] - pot[e.j] + e.bias);
    }
    if opts.dipoles {
        ops.charge_field(&sys.q_formal, &mut rhs[ne..]);
    }

    let mut inv_diag = vec![0.0; ne + nd];
    for (b, e) in edges.iter().enumerate() {
        let (lo, hi) = if e.i < e.j { (e.i, e.j) } else { (e.j, e.i) };
        let coul = table.pairs[pair_index(n, lo, hi)].coul;
        inv_diag[b] = 1.0 / (1.0 + e.sigma * (sys.eta[e.i] + sys.eta[e.j] - 2.0 * coul));
    }
    for k in 0..nd {
        inv_diag[ne + k] = sys.alpha[k / 3];
    }

    let mut x = vec![0.0; ne + nd];
    if let Some(prev) = guess.filter(|g| g.n_atoms == n) {
        let n_cov = sys.bonds.len().min(ne).min(prev.edge_p.len());
        let mut prefix_ok = true;
        for b in 0..n_cov {
            let (pi, pj, p) = prev.edge_p[b];
            if pi == edges[b].i && pj == edges[b].j {
                if root[b] > 0.0 {
                    x[b] = p / root[b];
                }
            } else {
                prefix_ok = false;
                break;
            }
        }
        if !prefix_ok || ne > n_cov {
            let start = if prefix_ok { n_cov } else { 0 };
            let old: HashMap<(usize, usize), f64> = prev.edge_p[start..]
                .iter()
                .map(|&(i, j, p)| ((i, j), p))
                .collect();
            for (b, e) in edges.iter().enumerate().skip(start) {
                if let Some(&p) = old.get(&(e.i, e.j)) {
                    if root[b] > 0.0 {
                        x[b] = p / root[b];
                    }
                }
            }
        }
        for (k, slot) in x[ne..].iter_mut().enumerate() {
            *slot = prev.mu[k / 3][k % 3];
        }
    }

    let mut q = vec![0.0; n];
    let mut w = vec![0.0; n];
    let outcome = pcg(
        |z, out| {
            let (u, mu) = z.split_at(ne);
            spread(u, &mut q);
            let (out_u, out_mu) = out.split_at_mut(ne);
            if nd > 0 {
                ops.coupled(&q, mu, &mut w, out_mu);
            } else {
                ops.hardness(&q, &mut w);
            }
            for (b, e) in edges.iter().enumerate() {
                out_u[b] = u[b] + root[b] * (w[e.i] - w[e.j]);
            }
        },
        &inv_diag,
        &rhs,
        &mut x,
        opts.pcg_tol,
        opts.pcg_max_iter,
    );
    if !outcome.converged {
        return None;
    }
    let mut dq = vec![0.0; n];
    spread(&x[..ne], &mut dq);
    let q_out: Vec<f64> = sys.q_formal.iter().zip(&dq).map(|(a, b)| a + b).collect();
    let mu = if nd > 0 {
        x[ne..].to_vec()
    } else {
        vec![0.0; 3 * n]
    };
    Some((q_out, mu, outcome.iterations))
}

/// Solve the stationarity equations at `pos` (bohr). `guess` warm-starts the PCG solver
/// with the solution of a nearby geometry.
pub fn solve(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    guess: Option<&SsqeSolution>,
) -> Result<SsqeSolution, ShellffError> {
    let warm = guess.map(SsqeSolution::warm_guess);
    solve_with_warm(sys, pos, opts, warm.as_ref())
}

/// [`solve`] taking a compact [`WarmGuess`] instead of a full [`SsqeSolution`].
pub fn solve_with_warm(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    guess: Option<&WarmGuess>,
) -> Result<SsqeSolution, ShellffError> {
    let n = sys.n_atoms();
    check_positions(pos, n)?;
    let table = build_pairs(sys, pos, opts)?;
    let (edges, angle_grads) = build_edges(sys, pos, &table, opts);
    let chi_eff: Vec<f64> = sys
        .chi
        .iter()
        .zip(&table.phi_core)
        .map(|(c, p)| c + p)
        .collect();

    let unknowns = if opts.dipoles { 4 * n } else { n };
    let try_pcg = match opts.solver {
        Solver::Dense => false,
        Solver::Pcg => true,
        Solver::Auto => unknowns > opts.dense_max_unknowns,
    };
    let iterative = if try_pcg {
        solve_pcg(sys, &table, &edges, &chi_eff, opts, guess)
    } else {
        None
    };
    let pcg_failed = try_pcg && iterative.is_none();
    let (q, mu_flat, dense, pcg_iterations) = match iterative {
        Some((q, mu, iterations)) => (q, mu, false, iterations),
        None if opts.solver == Solver::Pcg => {
            return Err(ShellffError::SingularSystem(
                "PCG did not converge (matrix not positive definite or iteration cap hit)".into(),
            ))
        }
        None if pcg_failed && unknowns > opts.dense_fallback_max_unknowns => {
            return Err(ShellffError::SingularSystem(format!(
                "PCG did not converge (matrix not positive definite or iteration cap hit) and \
                 the system has {unknowns} unknowns, more than dense_fallback_max_unknowns = {}",
                opts.dense_fallback_max_unknowns
            )))
        }
        None => {
            let (q, mu) = solve_dense(
                sys,
                &table,
                &edges,
                &chi_eff,
                opts.dipoles,
                opts.check_definite,
            )?;
            (q, mu, true, 0)
        }
    };

    let ops = Operators { sys, table: &table };
    let mut v = vec![0.0; n];
    ops.hardness(&q, &mut v);
    let mut energy = table.e_core;
    for i in 0..n {
        energy += q[i] * (chi_eff[i] + 0.5 * v[i]);
        v[i] += chi_eff[i];
    }
    if opts.dipoles {
        let mut pot = vec![0.0; n];
        ops.dipole_potential(&mu_flat, &mut pot);
        let mut stiff = vec![0.0; 3 * n];
        ops.dipole_stiffness(&mu_flat, &mut stiff);
        for i in 0..n {
            v[i] -= pot[i];
            energy -= q[i] * pot[i];
        }
        energy += 0.5 * mu_flat.iter().zip(&stiff).map(|(a, b)| a * b).sum::<f64>();
    }
    let mut g = Vec::with_capacity(edges.len());
    let mut p = Vec::with_capacity(edges.len());
    let mut ct_sign_violations = 0;
    for e in &edges {
        let gb = v[e.i] - v[e.j] + e.bias;
        let pb = -e.sigma * gb;
        energy += e.bias * pb + 0.5 * e.sigma * gb * gb;
        if e.inter && gb * (sys.ct_delta[e.i] - sys.ct_delta[e.j]) < 0.0 {
            ct_sign_violations += 1;
        }
        g.push(gb);
        p.push(pb);
    }
    if !energy.is_finite() {
        return Err(ShellffError::SingularSystem(
            "charge functional is not finite at the solution".into(),
        ));
    }
    let inter_edges = edges.iter().filter(|e| e.inter).count();
    Ok(SsqeSolution {
        q,
        mu: mu_flat
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect(),
        v,
        edges,
        g,
        p,
        energy,
        stats: SolveStats {
            dense,
            pcg_iterations,
            pcg_failed,
            inter_edges,
            ct_sign_violations,
        },
        table,
        angle_grads,
    })
}

/// Variational gradient `dE/dR` (hartree/bohr) of the charge functional at a solution:
/// fixed-charge Coulomb and penetration forces, fixed-dipole forces and the switching term
/// `-1/2 g_b^2 dsigma_b/dR` of the intermolecular edges.
pub fn gradient(sys: &ShellSystem, sol: &SsqeSolution) -> Vec<[f64; 3]> {
    let (q, mu) = (&sol.q, &sol.mu);
    let n = sys.n_atoms();
    let mut grad = vec![[0.0; 3]; n];
    #[cfg(feature = "rayon")]
    if sol.table.pairs.len() >= 32768 {
        use rayon::prelude::*;
        let chunk_sz = (sol.table.pairs.len() / 16).max(4096);
        let parts: Vec<Vec<[f64; 3]>> = crate::run_in_rayon_pool(|| {
            sol.table
                .pairs
                .par_chunks(chunk_sz)
                .map(|slice| {
                    let mut lg = vec![[0.0; 3]; n];
                    for p in slice {
                        let (i, j) = (p.i, p.j);
                        let radial = q[i] * q[j] * p.dcoul
                            + q[i] * sys.z_val[j] * p.dpen_i
                            + q[j] * sys.z_val[i] * p.dpen_j
                            + sys.z_val[i] * sys.z_val[j] * p.dcore;
                        let (mi, mj) = (mu[i], mu[j]);
                        let (mir, mjr) = (dot3(mi, p.d), dot3(mj, p.d));
                        let cd = if p.inter { 1.0 } else { 0.0 };
                        let along = radial / p.r
                            + cd * p.t5 * (q[j] * mir - q[i] * mjr)
                            + p.t7 * mir * mjr
                            - p.t5 * dot3(mi, mj);
                        for k in 0..3 {
                            let gk = along * p.d[k]
                                + cd * p.t3 * (q[i] * mj[k] - q[j] * mi[k])
                                - p.t5 * (mi[k] * mjr + mj[k] * mir);
                            lg[i][k] += gk;
                            lg[j][k] -= gk;
                        }
                    }
                    lg
                })
                .collect()
        });
        for lg in parts {
            for (g, src) in grad.iter_mut().zip(&lg) {
                g[0] += src[0];
                g[1] += src[1];
                g[2] += src[2];
            }
        }
    } else {
        for p in &sol.table.pairs {
            let (i, j) = (p.i, p.j);
            let radial = q[i] * q[j] * p.dcoul
                + q[i] * sys.z_val[j] * p.dpen_i
                + q[j] * sys.z_val[i] * p.dpen_j
                + sys.z_val[i] * sys.z_val[j] * p.dcore;
            let (mi, mj) = (mu[i], mu[j]);
            let (mir, mjr) = (dot3(mi, p.d), dot3(mj, p.d));
            let cd = if p.inter { 1.0 } else { 0.0 };
            let along = radial / p.r + cd * p.t5 * (q[j] * mir - q[i] * mjr) + p.t7 * mir * mjr
                - p.t5 * dot3(mi, mj);
            for k in 0..3 {
                let gk = along * p.d[k] + cd * p.t3 * (q[i] * mj[k] - q[j] * mi[k])
                    - p.t5 * (mi[k] * mjr + mj[k] * mir);
                grad[i][k] += gk;
                grad[j][k] -= gk;
            }
        }
    }
    #[cfg(not(feature = "rayon"))]
    for p in &sol.table.pairs {
        let (i, j) = (p.i, p.j);
        let radial = q[i] * q[j] * p.dcoul
            + q[i] * sys.z_val[j] * p.dpen_i
            + q[j] * sys.z_val[i] * p.dpen_j
            + sys.z_val[i] * sys.z_val[j] * p.dcore;
        let (mi, mj) = (mu[i], mu[j]);
        let (mir, mjr) = (dot3(mi, p.d), dot3(mj, p.d));
        // Charge-dipole: U = -q_j t3 (mu_i.d) + q_i t3 (mu_j.d), other fragments only.
        let cd = if p.inter { 1.0 } else { 0.0 };
        let along = radial / p.r + cd * p.t5 * (q[j] * mir - q[i] * mjr) + p.t7 * mir * mjr
            - p.t5 * dot3(mi, mj);
        for k in 0..3 {
            let gk = along * p.d[k] + cd * p.t3 * (q[i] * mj[k] - q[j] * mi[k])
                - p.t5 * (mi[k] * mjr + mj[k] * mir);
            grad[i][k] += gk;
            grad[j][k] -= gk;
        }
    }
    for ((e, &gb), &pb) in sol.edges.iter().zip(&sol.g).zip(&sol.p) {
        if e.dsigma == 0.0 && e.dbias == 0.0 {
            continue;
        }
        let (lo, hi) = if e.i < e.j { (e.i, e.j) } else { (e.j, e.i) };
        let p = &sol.table.pairs[pair_index(n, lo, hi)];
        let scale = (-0.5 * gb * gb * e.dsigma + pb * e.dbias) / p.r;
        for (k, dk) in p.d.iter().enumerate() {
            grad[lo][k] += scale * dk;
            grad[hi][k] -= scale * dk;
        }
    }
    for (af, &(gdi, gdk)) in sys.angle_fluxes.iter().zip(&sol.angle_grads) {
        if af.bb_flux != 0.0 {
            let b1 = &sys.bonds[af.bond_ij];
            let b2 = &sys.bonds[af.bond_kj];
            let (lo1, hi1) = if b1.i < b1.j { (b1.i, b1.j) } else { (b1.j, b1.i) };
            let (lo2, hi2) = if b2.i < b2.j { (b2.i, b2.j) } else { (b2.j, b2.i) };
            let p1 = &sol.table.pairs[pair_index(n, lo1, hi1)];
            let p2 = &sol.table.pairs[pair_index(n, lo2, hi2)];
            let t1 = ((p1.r - b1.r0) / CHARGE_FLUX_WIDTH).tanh();
            let t2 = ((p2.r - b2.r0) / CHARGE_FLUX_WIDTH).tanh();
            let s1 = (af.sign_kj * sol.p[af.bond_kj] * af.bb_flux * (1.0 - t1 * t1)) / p1.r;
            let s2 = (af.sign_ij * sol.p[af.bond_ij] * af.bb_flux * (1.0 - t2 * t2)) / p2.r;
            for (ax, (&d1, &d2)) in p1.d.iter().zip(&p2.d).enumerate() {
                grad[lo1][ax] += s1 * d1;
                grad[hi1][ax] -= s1 * d1;
                grad[lo2][ax] += s2 * d2;
                grad[hi2][ax] -= s2 * d2;
            }
        }
        if af.flux == 0.0 {
            continue;
        }
        let p_sum = af.sign_ij * sol.p[af.bond_ij] + af.sign_kj * sol.p[af.bond_kj];
        for ax in 0..3 {
            grad[af.i][ax] += p_sum * gdi[ax];
            grad[af.k][ax] += p_sum * gdk[ax];
            grad[af.j][ax] -= p_sum * (gdi[ax] + gdk[ax]);
        }
    }
    grad
}

/// Intermolecular electrostatics of frozen charges `q` (no dipoles, no charge flow):
/// `sum_{inter pairs} q_i J_ij q_j + q_i phi_i^core + core-core`. With isolated-fragment
/// charges this is the E_elst component.
pub fn frozen_electrostatics(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    q: &[f64],
) -> Result<f64, ShellffError> {
    check_positions(pos, sys.n_atoms())?;
    let table = build_pairs(sys, pos, opts)?;
    Ok(table
        .pairs
        .iter()
        .filter(|p| p.inter)
        .map(|p| {
            q[p.i] * q[p.j] * p.coul
                + q[p.i] * sys.z_val[p.j] * p.pen_i
                + q[p.j] * sys.z_val[p.i] * p.pen_j
                + sys.z_val[p.i] * sys.z_val[p.j] * p.core
        })
        .sum())
}
