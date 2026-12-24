//! Switched split-charge equilibration (SQE) with Thole induced dipoles.
//!
//! Unknowns are split charges `p_b` on edges (covalent bonds and donor-acceptor contacts)
//! and induced dipoles `mu_i`; atomic charges follow as `q = q^f + T p`, so every fragment
//! keeps its formal (integer) charge by construction. The functional is quadratic, its
//! stationarity conditions are linear, and at the solution the energy is variational, so
//! the gradient needs no response terms (`dq/dR`, `dmu/dR`).

use std::collections::HashMap;

use super::fast_large::{build_large_fast, LargeFastTable};
use super::kernels::{erf_coulomb, overlap, slater_pair, slater_slater, switch};
use super::linalg::{is_positive_definite, lu_solve, pcg};
use super::params::{
    check_positions, coincident_atoms, CoulombKernel, FarFieldMode, ShellOptions, ShellSystem,
    ShellffError, Solver, ANGLE_FLUX_WIDTH, CHARGE_FLUX_WIDTH,
};

/// Smoothing regularizer for local-frame symmetry axis `u_i = s_i / sqrt(|s_i|^2 + eps^2)`.
pub const LOCAL_AXIS_EPS: f64 = 0.15;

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
/// Packed to 128 bytes (2 cache lines) for dense pair-table throughput.
#[derive(Clone, Copy, Debug)]
struct Pair {
    i: u32,
    j: u32,
    /// Weight for charge-dipole and multipole coupling (`1.0` inter / intra 1-5+, `0.0` otherwise).
    pol_w: f64,
    d: [f64; 3],
    r: f64,
    /// Shielded Coulomb J_ij and dJ/dr.
    coul: f64,
    dcoul: f64,
    /// Radial derivatives of core penetration (already scaled by `pen_w`).
    dpen_i: f64,
    dpen_j: f64,
    dcore: f64,
    /// Thole-damped radial factors lambda3/r^3, 3 lambda5/r^5, 15 lambda7/r^7.
    t3: f64,
    t5: f64,
    t7: f64,
}

/// The part of a [`Pair`] that the matrix-vector products need, packed into one 64-byte cache line.
/// `t3c` is `pol_w * t3` (active on inter-fragment and v3 intra 1-5+ pairs).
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

/// Local-frame permanent dipole and traceless quadrupole geometry of one atom.
#[derive(Clone, Debug)]
pub(crate) struct LocalAtomFrame {
    /// Inline bonded neighbours `(j, b_hat = (r_j - r_i)/r_ij, inv_r_ij)` (up to 6 inline; zero heap alloc).
    pub(crate) nb: [(usize, [f64; 3], f64); 6],
    pub(crate) cn: usize,
    /// Overflow neighbours only if coordination number > 6.
    pub(crate) nb_extra: Vec<(usize, [f64; 3], f64)>,
    /// Smooth normalized symmetry axis `u = s / sqrt(|s|^2 + eps^2)` and `1 / sqrt(|s|^2 + eps^2)`.
    pub(crate) u: [f64; 3],
    pub(crate) inv_snorm: f64,
    /// Permanent dipole `mu_par * u` (e bohr).
    pub(crate) mu_perm: [f64; 3],
    /// Traceless symmetric quadrupole tensor `Q` (e bohr^2).
    pub(crate) q_tens: [[f64; 3]; 3],
    pub(crate) has_mu: bool,
    pub(crate) has_q: bool,
}

impl LocalAtomFrame {
    #[inline]
    pub(crate) fn iter_nb(&self) -> impl Iterator<Item = (usize, [f64; 3], f64)> + '_ {
        let inline_n = self.cn.min(6);
        self.nb[..inline_n]
            .iter()
            .copied()
            .chain(self.nb_extra.iter().copied())
    }
}

/// Directional halogen sigma-hole CT edge gradient metadata (for `Edge` at `edge_idx`).
#[derive(Clone, Copy, Debug)]
struct SigmaEdgeGrad {
    edge_idx: usize,
    r_parent: usize,
    x_hal: usize,
    b_don: usize,
    uhat: [f64; 3],
    vhat: [f64; 3],
    r_rx: f64,
    r_xb: f64,
    cpsi: f64,
    t_val: f64,
    dt_dr: f64,
}

#[derive(Clone, Debug)]
struct PairTable {
    pairs: Vec<Pair>,
    mat: Vec<MatPair>,
    /// Stage-3 compact `O(N)` SoA + cell-list delta table (`Some` for large PCG systems `n >= 384`).
    large: Option<LargeFastTable>,
    /// Core-penetration potential phi_i^core at every atom.
    phi_core: Vec<f64>,
    /// Charge-quadrupole potential phi_i^Q at every atom (v3).
    phi_q: Vec<f64>,
    e_core: f64,
    /// Local-frame multipoles (empty when `!sys.has_multipoles()`).
    frames: Vec<LocalAtomFrame>,
    /// Permanent-dipole electric field `T_pol mu_perm` (`3 * n`, empty when `!sys.has_multipoles()`).
    field_mu_perm: Vec<f64>,
    /// Permanent-dipole potential at charges `-G_pol^T mu_perm` (`n`, empty when `!sys.has_multipoles()`).
    phi_mu_perm: Vec<f64>,
    /// `-1/2 mu_perm^T T_pol mu_perm`.
    e_mu_perm_perm: f64,
}

impl PairTable {
    /// Lookup `(r, d = r_lo - r_hi, coul)` for pair `lo < hi` (works on both dense and `large` paths).
    fn pair_rdc(&self, n: usize, lo: usize, hi: usize) -> (f64, [f64; 3], f64) {
        if let Some(ref lg) = self.large {
            if let Some(&idx) = lg.sr_map.get(&(lo, hi)) {
                let p = &lg.sr[idx];
                return (p.r, p.d, p.coul);
            }
            let d = [lg.px[lo] - lg.px[hi], lg.py[lo] - lg.py[hi], lg.pz[lo] - lg.pz[hi]];
            let r = dot3(d, d).sqrt();
            return (r, d, 1.0 / r);
        }
        let p = &self.pairs[pair_index(n, lo, hi)];
        (p.r, p.d, p.coul)
    }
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

// Sorted contact lists can be joined with one forward pass. Retain the
// last value for repeated periodic images, as in the general hash lookup.
pub(super) enum EdgeLookup<'a> {
    Ordered(&'a [(usize, usize, f64)]),
    Indexed(HashMap<(usize, usize), f64>),
}

impl<'a> EdgeLookup<'a> {
    pub(super) fn new(edges: &'a [(usize, usize, f64)], ordered_queries: bool) -> Self {
        if ordered_queries && edges.iter().map(|e| (e.0, e.1)).is_sorted() {
            Self::Ordered(edges)
        } else {
            Self::Indexed(edges.iter().map(|&(i, j, p)| ((i, j), p)).collect())
        }
    }

    pub(super) fn lookup(&mut self, key: (usize, usize)) -> Option<f64> {
        match self {
            Self::Indexed(values) => values.get(&key).copied(),
            Self::Ordered(edges) => {
                while edges.len() > 1 && (edges[1].0, edges[1].1) <= key {
                    *edges = &edges[1..];
                }
                edges.first().filter(|e| (e.0, e.1) == key).map(|e| e.2)
            }
        }
    }
}

/// Ring buffer of recent [`WarmGuess`] solutions for multi-step MD warm-start extrapolation
/// (Lagrange / Kolafa ASPC predictor for induced dipoles and covalent split charges).
#[derive(Clone, Debug, Default)]
pub(crate) struct AspcHistory {
    /// Newest first (`frames[0]` is `t`, `frames[1]` is `t - dt`, ...), capped at 6 entries.
    frames: std::collections::VecDeque<WarmGuess>,
    // The periodic predictor uses per-atom chemical potentials and induced
    // dipoles. No contact indices or periodic image matching are required.
    atomic: std::collections::VecDeque<AtomicGuess>,
    pub(super) predicted_steps: usize,
    pub(super) xl: Option<super::xl::History>,
}

#[derive(Clone, Debug)]
pub(super) struct AtomicGuess {
    pub potential: Vec<f64>,
    pub mu: Vec<[f64; 3]>,
}

fn extrapolation_coefficients(k: usize) -> &'static [f64] {
    match k {
        1 => &[1.0],
        2 => &[2.0, -1.0],
        3 => &[3.0, -3.0, 1.0],
        4 => &[4.0, -6.0, 4.0, -1.0],
        5 => &[5.0, -10.0, 10.0, -5.0, 1.0],
        _ => &[6.0, -15.0, 20.0, -15.0, 6.0, -1.0],
    }
}

impl AspcHistory {
    pub(crate) fn clear(&mut self) {
        self.xl = None;
        self.frames.clear();
        self.atomic.clear();
        self.predicted_steps = 0;
    }

    pub(super) fn push_atomic(&mut self, guess: AtomicGuess, accepted: bool) {
        self.xl = None;
        self.frames.clear();
        self.predicted_steps = if accepted { self.predicted_steps + 1 } else { 0 };
        self.atomic.push_front(guess);
        self.atomic.truncate(6);
    }

    pub(super) fn predict_atomic(&self, n: usize, order: usize) -> Option<AtomicGuess> {
        if self.atomic.len() < order {
            return None;
        }
        let mut potential = vec![0.0; n];
        let mut mu = vec![[0.0; 3]; n];
        for (frame, &c) in self.atomic.iter().zip(extrapolation_coefficients(order)) {
            if frame.potential.len() != n || frame.mu.len() != n {
                return None;
            }
            for (value, old) in potential.iter_mut().zip(&frame.potential) {
                *value += c * old;
            }
            for (value, old) in mu.iter_mut().zip(&frame.mu) {
                for a in 0..3 {
                    value[a] += c * old[a];
                }
            }
        }
        Some(AtomicGuess { potential, mu })
    }

    pub(crate) fn push(&mut self, guess: WarmGuess) {
        self.xl = None;
        self.atomic.clear();
        self.predicted_steps = 0;
        if self.frames.front().is_some_and(|f| f.n_atoms != guess.n_atoms) {
            self.frames.clear();
        }
        self.frames.push_front(guess);
        while self.frames.len() > 6 {
            self.frames.pop_back();
        }
    }

    /// Predict the next `(edge_p, mu)` guess using `order` (`1` = previous step, `2..=6` = multi-step
    /// extrapolation). When `damped == true` (for loose / truncated CG), uses Kolafa's Always-Stable
    /// Predictor-Corrector (ASPC) coefficients; otherwise exact polynomial extrapolation.
    pub(crate) fn predict(&self, order: usize, n_cov: usize, damped: bool) -> Option<WarmGuess> {
        let latest = self.frames.front()?;
        let k = order.clamp(1, 6).min(self.frames.len());
        if k <= 1 {
            return Some(latest.clone());
        }
        let coeffs: &[f64] = if damped {
            match k {
                2 => &[2.0, -1.0],
                3 => &[2.5, -2.0, 0.5],
                4 => &[2.8, -2.8, 1.2, -0.2],
                5 => &[3.0, -3.428_571_428_571_428_4, 1.928_571_428_571_428_6, -0.571_428_571_428_571_4, 0.071_428_571_428_571_42],
                _ => &[
                    22.0 / 7.0,
                    -55.0 / 14.0,
                    55.0 / 21.0,
                    -22.0 / 21.0,
                    5.0 / 21.0,
                    -1.0 / 42.0,
                ],
            }
        } else {
            extrapolation_coefficients(k)
        };
        let n = latest.n_atoms;
        let mut mu = vec![[0.0; 3]; n];
        for (idx, &c) in coeffs.iter().enumerate() {
            let fm = &self.frames[idx].mu;
            if fm.len() != n {
                return Some(latest.clone());
            }
            for i in 0..n {
                mu[i][0] += c * fm[i][0];
                mu[i][1] += c * fm[i][1];
                mu[i][2] += c * fm[i][2];
            }
        }
        let mut edge_p = latest.edge_p.clone();
        let nc = n_cov.min(edge_p.len());
        let cov_ok = (0..k).all(|idx| {
            let fe = &self.frames[idx].edge_p;
            fe.len() >= nc
                && (0..nc).all(|b| fe[b].0 == edge_p[b].0 && fe[b].1 == edge_p[b].1)
        });
        if cov_ok {
            for (b, slot) in edge_p.iter_mut().enumerate().take(nc) {
                let mut acc = 0.0;
                for (idx, &c) in coeffs.iter().enumerate() {
                    acc += c * self.frames[idx].edge_p[b].2;
                }
                slot.2 = acc;
            }
        }
        // Also extrapolate persistent intermolecular CT edges `(i, j)` present across all `k` frames
        if edge_p.len() > nc {
            let ordered = edge_p[nc..].iter().map(|e| (e.0, e.1)).is_sorted();
            let mut maps: Vec<_> = (1..k)
                .map(|idx| {
                    let fe = &self.frames[idx].edge_p;
                    EdgeLookup::new(&fe[nc.min(fe.len())..], ordered)
                })
                .collect();
            for slot in &mut edge_p[nc..] {
                let key = (slot.0, slot.1);
                let mut acc = coeffs[0] * slot.2;
                let mut all_present = true;
                for (m_idx, map) in maps.iter_mut().enumerate() {
                    if let Some(p_old) = map.lookup(key) {
                        acc += coeffs[m_idx + 1] * p_old;
                    } else {
                        all_present = false;
                        break;
                    }
                }
                if all_present {
                    slot.2 = acc;
                }
            }
        }
        Some(WarmGuess {
            n_atoms: n,
            edge_p,
            mu,
        })
    }
}

/// Stationary point of the charge functional at one geometry.
#[derive(Clone, Debug)]
pub struct SsqeSolution {
    pub q: Vec<f64>,
    /// Total atomic dipoles `mu_ind + mu_perm` (e bohr).
    pub mu: Vec<[f64; 3]>,
    /// Induced atomic dipoles `mu_ind` (e bohr).
    pub mu_ind: Vec<[f64; 3]>,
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
    sigma_grads: Vec<SigmaEdgeGrad>,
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
            mu: self.mu_ind.clone(),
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

#[inline]
fn mat3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(crate) fn build_local_frames(sys: &ShellSystem, pos: &[[f64; 3]]) -> Result<Vec<LocalAtomFrame>, ShellffError> {
    let n = sys.n_atoms();
    // Build flat CSR covalent adjacency in O(N + B) without Vec<Vec<usize>> per-atom heap allocs.
    let mut deg = vec![0usize; n];
    for b in &sys.bonds {
        deg[b.i] += 1;
        deg[b.j] += 1;
    }
    let mut off = vec![0usize; n + 1];
    for i in 0..n {
        off[i + 1] = off[i] + deg[i];
    }
    let mut adj = vec![0usize; off[n]];
    let mut cur = off[..n].to_vec();
    for b in &sys.bonds {
        adj[cur[b.i]] = b.j;
        cur[b.i] += 1;
        adj[cur[b.j]] = b.i;
        cur[b.j] += 1;
    }
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        let nbrs = &adj[off[i]..off[i + 1]];
        let cn = nbrs.len();
        let mut nb = [(0usize, [0.0; 3], 0.0); 6];
        let mut nb_extra = if cn > 6 { Vec::with_capacity(cn - 6) } else { Vec::new() };
        let mut s = [0.0; 3];
        for (slot, &j) in nbrs.iter().enumerate() {
            let v = sub(pos[j], pos[i]);
            let r = dot3(v, v).sqrt();
            if r == 0.0 {
                return Err(coincident_atoms(i.min(j), i.max(j)));
            }
            let inv_r = 1.0 / r;
            let bhat = [v[0] * inv_r, v[1] * inv_r, v[2] * inv_r];
            s[0] -= bhat[0];
            s[1] -= bhat[1];
            s[2] -= bhat[2];
            if slot < 6 {
                nb[slot] = (j, bhat, inv_r);
            } else {
                nb_extra.push((j, bhat, inv_r));
            }
        }
        let (u, inv_snorm) = if cn >= 1 {
            let inv_s = 1.0 / (dot3(s, s) + LOCAL_AXIS_EPS * LOCAL_AXIS_EPS).sqrt();
            ([s[0] * inv_s, s[1] * inv_s, s[2] * inv_s], inv_s)
        } else {
            ([0.0; 3], 0.0)
        };
        let mp = sys.mu_par.get(i).copied().unwrap_or(0.0);
        let has_mu = cn >= 1 && mp != 0.0;
        let mu_perm = if has_mu {
            [mp * u[0], mp * u[1], mp * u[2]]
        } else {
            [0.0; 3]
        };
        let qz = sys.q_zz.get(i).copied().unwrap_or(0.0);
        let qoo = sys.q_oo.get(i).copied().unwrap_or(0.0);
        let has_q = (qz != 0.0 && (1..=3).contains(&cn)) || (qoo != 0.0 && cn == 2);
        let mut q_tens = [[0.0; 3]; 3];
        if qz != 0.0 && (1..=3).contains(&cn) {
            match cn {
                1 => {
                    let b = nb[0].1;
                    for a in 0..3 {
                        for c in 0..3 {
                            let diag = if a == c { -0.5 } else { 0.0 };
                            q_tens[a][c] = qz * (1.5 * b[a] * b[c] + diag);
                        }
                    }
                }
                2 => {
                    let u2 = dot3(u, u);
                    for a in 0..3 {
                        for c in 0..3 {
                            let diag = if a == c { -0.5 * u2 } else { 0.0 };
                            q_tens[a][c] = qz * (1.5 * u[a] * u[c] + diag);
                        }
                    }
                }
                3 => {
                    for a in 0..3 {
                        for c in 0..3 {
                            let mut m_ac = 0.0;
                            for &(_, b, _) in nb.iter().take(3) {
                                m_ac += b[a] * b[c];
                            }
                            let eye = if a == c { 1.0 } else { 0.0 };
                            q_tens[a][c] = qz * (eye - m_ac);
                        }
                    }
                }
                _ => {}
            }
        }
        if cn == 2 && qoo != 0.0 {
            for (a, row) in q_tens.iter_mut().enumerate() {
                for (c, slot) in row.iter_mut().enumerate() {
                    let m_ac = nb[0].1[a] * nb[0].1[c] + nb[1].1[a] * nb[1].1[c];
                    let diag = if a == c { 2.0 / 3.0 } else { 0.0 };
                    *slot += qoo * (diag - m_ac);
                }
            }
        }
        frames.push(LocalAtomFrame {
            nb,
            cn,
            nb_extra,
            u,
            inv_snorm,
            mu_perm,
            q_tens,
            has_mu,
            has_q,
        });
    }
    Ok(frames)
}

/// Pairs, packed matrix pairs, core-penetration and multipole potentials of one row range.
type PairRows = (Vec<Pair>, Vec<MatPair>, Vec<f64>, f64, Vec<f64>, Vec<f64>, Vec<f64>);

fn build_pairs_range(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    need_thole: bool,
    frames: &[LocalAtomFrame],
    r0: usize,
    r1: usize,
) -> Result<PairRows, ShellffError> {
    let n = sys.n_atoms();
    let with_core = opts.core_penetration && opts.kernel == CoulombKernel::Slater;
    let has_mp = !frames.is_empty();
    let cap: usize = (r0..r1).map(|i| n - 1 - i).sum();
    let mut pairs = Vec::with_capacity(cap);
    let mut mat = Vec::with_capacity(cap);
    let mut phi_core = vec![0.0; n];
    let mut e_core = 0.0;
    let mut phi_q = if has_mp { vec![0.0; n] } else { Vec::new() };
    let mut phi_mu_perm = if has_mp { vec![0.0; n] } else { Vec::new() };
    let mut field_mu_perm = if has_mp { vec![0.0; 3 * n] } else { Vec::new() };
    let v3 = sys.v3_physics;
    let empty_near: &[(u32, u8)] = &[];
    let inv_sqrt_alpha: Vec<f64> = if need_thole {
        sys.alpha.iter().map(|&a| 1.0 / a.sqrt()).collect()
    } else {
        Vec::new()
    };
    for i in r0..r1 {
        let near = if v3 {
            sys.intra_near.get(i).map_or(empty_near, Vec::as_slice)
        } else {
            empty_near
        };
        let mut cur = 0usize;
        let fi_frag = sys.frag[i];
        let pi = pos[i];
        let ai = sys.slater_a[i];
        let zi = sys.z_val[i];
        let isai = if need_thole { inv_sqrt_alpha[i] } else { 0.0 };
        let fi_mp = if has_mp { Some(&frames[i]) } else { None };
        let mut phi_core_i = 0.0;
        let mut phi_q_i = 0.0;
        let mut phi_mu_i = 0.0;
        let (mut fmx_i, mut fmy_i, mut fmz_i) = (0.0, 0.0, 0.0);
        for j in (i + 1)..n {
            let d = sub(pi, pos[j]);
            let r2 = dot3(d, d);
            if r2 == 0.0 {
                return Err(coincident_atoms(i, j));
            }
            let r = r2.sqrt();
            let inter = fi_frag != sys.frag[j];
            let (pen_w, pol_w) = if inter {
                (1.0, 1.0)
            } else if v3 {
                while cur < near.len() && (near[cur].0 as usize) < j {
                    cur += 1;
                }
                if cur < near.len() && (near[cur].0 as usize) == j {
                    if near[cur].1 == 3 {
                        (sys.intra_pen_14, 0.0)
                    } else {
                        (0.0, 0.0)
                    }
                } else {
                    (1.0, 1.0)
                }
            } else {
                (0.0, 0.0)
            };
            let inv_r = 1.0 / r;
            let inv_r2 = inv_r * inv_r;
            let aj = sys.slater_a[j];
            let a_min = ai.min(aj);
            let slater_far = opts.kernel == CoulombKernel::Slater && a_min * r > 42.0;
            let slater = (!slater_far && pen_w > 0.0 && with_core)
                .then(|| slater_pair(ai, aj, r));
            let (coul, dcoul) = if slater_far {
                (inv_r, -inv_r2)
            } else {
                match slater {
                    Some(k) => (k[0], k[1]),
                    None => shielded_coulomb(sys, opts, i, j, r),
                }
            };
            let (mut dpen_i, mut dpen_j, mut dcore) = (0.0, 0.0, 0.0);
            if let Some([_, _, f1i, d1i, f1j, d1j]) = slater {
                let pen_i = pen_w * (f1i - coul);
                dpen_i = pen_w * (d1i - dcoul);
                let pen_j = pen_w * (f1j - coul);
                dpen_j = pen_w * (d1j - dcoul);
                let core = pen_w * (inv_r - f1i - f1j + coul);
                dcore = pen_w * (-inv_r2 - d1i - d1j + dcoul);
                phi_core_i += sys.z_val[j] * pen_i;
                phi_core[j] += zi * pen_j;
                e_core += zi * sys.z_val[j] * core;
            }
            let (t3, t5, t7) = if need_thole {
                let x_thole = opts.a_thole * r2 * r * isai * inv_sqrt_alpha[j];
                let [l3, l5, l7] = if x_thole > 42.0 {
                    [1.0, 1.0, 1.0]
                } else {
                    let e = (-x_thole).exp();
                    [
                        1.0 - e,
                        1.0 - (1.0 + x_thole) * e,
                        1.0 - (1.0 + x_thole + 0.6 * x_thole * x_thole) * e,
                    ]
                };
                let inv_r3 = inv_r2 * inv_r;
                (l3 * inv_r3, 3.0 * l5 * inv_r3 * inv_r2, 15.0 * l7 * inv_r3 * inv_r2 * inv_r2)
            } else {
                (0.0, 0.0, 0.0)
            };
            let t3c = pol_w * t3;
            if let Some(fi) = fi_mp {
                if pol_w > 0.0 {
                    let fj = &frames[j];
                    if fi.has_q || fj.has_q {
                        let t5_3 = (pol_w * t5) * (1.0 / 3.0);
                        if fj.has_q {
                            let qj_d = mat3_vec(&fj.q_tens, d);
                            phi_q_i += t5_3 * dot3(d, qj_d);
                        }
                        if fi.has_q {
                            let qi_d = mat3_vec(&fi.q_tens, d);
                            phi_q[j] += t5_3 * dot3(d, qi_d);
                        }
                    }
                    if fi.has_mu || fj.has_mu {
                        let t5c = pol_w * t5;
                        if fi.has_mu {
                            let mi = fi.mu_perm;
                            let di = dot3(mi, d);
                            phi_mu_perm[j] -= t3c * di;
                            for k in 0..3 {
                                field_mu_perm[3 * j + k] += t5c * d[k] * di - t3c * mi[k];
                            }
                        }
                        if fj.has_mu {
                            let mj = fj.mu_perm;
                            let dj = dot3(mj, d);
                            phi_mu_i += t3c * dj;
                            fmx_i += t5c * d[0] * dj - t3c * mj[0];
                            fmy_i += t5c * d[1] * dj - t3c * mj[1];
                            fmz_i += t5c * d[2] * dj - t3c * mj[2];
                        }
                    }
                }
            }
            mat.push(MatPair {
                i: i as u32,
                j: j as u32,
                coul,
                t3,
                t3c,
                t5,
                d,
            });
            pairs.push(Pair {
                i: i as u32,
                j: j as u32,
                pol_w,
                d,
                r,
                coul,
                dcoul,
                dpen_i,
                dpen_j,
                dcore,
                t3,
                t5,
                t7,
            });
        }
        phi_core[i] += phi_core_i;
        if has_mp {
            phi_q[i] += phi_q_i;
            phi_mu_perm[i] += phi_mu_i;
            field_mu_perm[3 * i] += fmx_i;
            field_mu_perm[3 * i + 1] += fmy_i;
            field_mu_perm[3 * i + 2] += fmz_i;
        }
    }
    Ok((pairs, mat, phi_core, e_core, phi_q, phi_mu_perm, field_mu_perm))
}

fn build_pairs(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
) -> Result<PairTable, ShellffError> {
    let n = sys.n_atoms();
    let need_thole = opts.dipoles || sys.has_multipoles();
    let frames = if sys.has_multipoles() {
        build_local_frames(sys, pos)?
    } else {
        Vec::new()
    };
    let has_mp = !frames.is_empty();
    #[cfg(feature = "rayon")]
    if n >= 384 {
        use rayon::prelude::*;
        let n_pairs = n * n.saturating_sub(1) / 2;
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
        let chunks: Vec<Result<PairRows, ShellffError>> = crate::run_in_rayon_pool(|| {
            ranges
                .into_par_iter()
                .map(|(a, b)| build_pairs_range(sys, pos, opts, need_thole, &frames, a, b))
                .collect()
        });
        let mut pairs = Vec::with_capacity(n_pairs);
        let mut mat = Vec::with_capacity(n_pairs);
        let mut phi_core = vec![0.0; n];
        let mut e_core = 0.0;
        let mut phi_q = if has_mp { vec![0.0; n] } else { Vec::new() };
        let mut phi_mu_perm = if has_mp { vec![0.0; n] } else { Vec::new() };
        let mut field_mu_perm = if has_mp { vec![0.0; 3 * n] } else { Vec::new() };
        for item in chunks {
            let (mut cp, mut cm, cphi, ce, cpq, cpm, cfm) = item?;
            pairs.append(&mut cp);
            mat.append(&mut cm);
            for (dst, &src) in phi_core.iter_mut().zip(&cphi) {
                *dst += src;
            }
            e_core += ce;
            if has_mp {
                for (dst, &src) in phi_q.iter_mut().zip(&cpq) {
                    *dst += src;
                }
                for (dst, &src) in phi_mu_perm.iter_mut().zip(&cpm) {
                    *dst += src;
                }
                for (dst, &src) in field_mu_perm.iter_mut().zip(&cfm) {
                    *dst += src;
                }
            }
        }
        let e_mu_perm_perm = if has_mp {
            let mut e = 0.0;
            for (i, f) in frames.iter().enumerate() {
                if f.has_mu {
                    e -= 0.5
                        * (f.mu_perm[0] * field_mu_perm[3 * i]
                            + f.mu_perm[1] * field_mu_perm[3 * i + 1]
                            + f.mu_perm[2] * field_mu_perm[3 * i + 2]);
                }
            }
            e
        } else {
            0.0
        };
        return Ok(PairTable {
            pairs,
            mat,
            large: None,
            phi_core,
            phi_q,
            e_core,
            frames,
            field_mu_perm,
            phi_mu_perm,
            e_mu_perm_perm,
        });
    }

    let (pairs, mat, phi_core, e_core, phi_q, phi_mu_perm, field_mu_perm) =
        build_pairs_range(sys, pos, opts, need_thole, &frames, 0, n)?;
    let e_mu_perm_perm = if has_mp {
        let mut e = 0.0;
        for (i, f) in frames.iter().enumerate() {
            if f.has_mu {
                e -= 0.5
                    * (f.mu_perm[0] * field_mu_perm[3 * i]
                        + f.mu_perm[1] * field_mu_perm[3 * i + 1]
                        + f.mu_perm[2] * field_mu_perm[3 * i + 2]);
            }
        }
        e
    } else {
        0.0
    };
    Ok(PairTable {
        pairs,
        mat,
        large: None,
        phi_core,
        phi_q,
        e_core,
        frames,
        field_mu_perm,
        phi_mu_perm,
        e_mu_perm_perm,
    })
}

fn build_pairs_large(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
) -> Result<PairTable, ShellffError> {
    let need_thole = opts.dipoles || sys.has_multipoles();
    let (lg, phi_core, e_core) = build_large_fast(sys, pos, opts, need_thole)?;
    let (frames, phi_q, field_mu_perm, phi_mu_perm, e_mu_perm_perm) = if sys.has_multipoles() {
        let frames = build_local_frames(sys, pos)?;
        let mu_perm: Vec<[f64; 3]> = frames.iter().map(|f| f.mu_perm).collect();
        let q_tens: Vec<[[f64; 3]; 3]> = frames.iter().map(|f| f.q_tens).collect();
        let (pq, fm, pm, epp) = lg.multipole_potentials(&mu_perm, &q_tens);
        (frames, pq, fm, pm, epp)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0)
    };
    Ok(PairTable {
        pairs: Vec::new(),
        mat: Vec::new(),
        large: Some(lg),
        phi_core,
        phi_q,
        e_core,
        frames,
        field_mu_perm,
        phi_mu_perm,
        e_mu_perm_perm,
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
) -> (Vec<Edge>, Vec<AngleFluxGrad>, Vec<SigmaEdgeGrad>) {
    let n = sys.n_atoms();
    let mut edges: Vec<Edge> = sys
        .bonds
        .iter()
        .map(|b| {
            let (bias, dbias) = if b.flux == 0.0 {
                (0.0, 0.0)
            } else {
                let (lo, hi) = if b.i < b.j { (b.i, b.j) } else { (b.j, b.i) };
                let r = table.pair_rdc(n, lo, hi).0;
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
            let r1 = table.pair_rdc(n, lo1, hi1).0;
            let r2 = table.pair_rdc(n, lo2, hi2).0;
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
    let mut sigma_grads = Vec::new();
    if !opts.inter_ct {
        return (edges, angle_grads, sigma_grads);
    }
    if let Some(ref lg) = table.large {
        for pair in &lg.sr {
            let (i, j) = (pair.i as usize, pair.j as usize);
            let amplitude = sys.ct_c[i] * sys.ct_c[j];
            if !pair.inter
                || !super::params::ct_pair_allowed(sys.ct_class[i], sys.ct_class[j])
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
    } else {
        for pair in &table.pairs {
            if pair.r >= opts.r_off {
                continue;
            }
            let (i, j) = (pair.i as usize, pair.j as usize);
            let amplitude = sys.ct_c[i] * sys.ct_c[j];
            // Donor-acceptor contacts only: same-class pairs would carry nothing but the
            // electrostatically driven (wrong-direction) flow.
            if sys.frag[i] == sys.frag[j]
                || !super::params::ct_pair_allowed(sys.ct_class[i], sys.ct_class[j])
                || amplitude == 0.0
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
    }
    // Directional halogen sigma-hole CT acceptor edges (v3): X (1-coord Clc/Brc/Ic) accepts
    // charge from inter-fragment Lewis-base donor B (ct_class == -1) along R-X...B axis.
    if sys.v3_physics && !sys.sigma_holes.is_empty() && !sys.sigma_c.is_empty() {
        for &(r_parent, x_hal) in &sys.sigma_holes {
            let cs = sys.sigma_c[x_hal];
            if cs <= 0.0 {
                continue;
            }
            let u = sub(pos[x_hal], pos[r_parent]);
            let r_rx = dot3(u, u).sqrt();
            if r_rx <= 1.0e-12 {
                continue;
            }
            let uhat = [u[0] / r_rx, u[1] / r_rx, u[2] / r_rx];
            let fx = sys.frag[x_hal];
            let ax = sys.slater_a[x_hal];
            // Acceptor bias for X: mirror donor ct_delta sign (+0.5 * ct_gap); for neutral-class
            // pnictogen/tetrel sigma-hole donors (ct_delta == 0), use |ct_delta[b_don]| = 0.5 * ct_gap.
            let delta_x_abs = sys.ct_delta[x_hal].abs();
            for b_don in 0..n {
                if sys.frag[b_don] == fx || sys.ct_class[b_don] != -1 || sys.ct_c[b_don] <= 0.0 {
                    continue;
                }
                let delta_acc_x = if delta_x_abs > 0.0 {
                    delta_x_abs
                } else {
                    sys.ct_delta[b_don].abs()
                };
                let v = sub(pos[b_don], pos[x_hal]);
                let r_xb2 = dot3(v, v);
                if r_xb2 >= opts.r_off * opts.r_off || r_xb2 <= 1.0e-12 {
                    continue;
                }
                let r_xb = r_xb2.sqrt();
                let vhat = [v[0] / r_xb, v[1] / r_xb, v[2] / r_xb];
                let cpsi = dot3(uhat, vhat);
                if cpsi <= 0.0 {
                    continue;
                }
                let c4 = cpsi * cpsi * cpsi * cpsi;
                let amp = cs * sys.ct_c[b_don];
                let width = (ax * sys.slater_a[b_don]).sqrt();
                let (s, ds_dx) = overlap(width * r_xb);
                let (f, df) = switch(r_xb, opts.r_on, opts.r_off);
                let t_val = amp * s * f;
                let dt_dr = amp * (ds_dx * width * f + s * df);
                let edge_idx = edges.len();
                edges.push(Edge {
                    i: x_hal,
                    j: b_don,
                    sigma: t_val * c4,
                    // Handled via sigma_grads (exact radial + angular gradient on R, X, B)
                    dsigma: 0.0,
                    bias: (delta_acc_x - sys.v0[x_hal]) - (sys.ct_delta[b_don] - sys.v0[b_don]),
                    dbias: 0.0,
                    inter: true,
                });
                sigma_grads.push(SigmaEdgeGrad {
                    edge_idx,
                    r_parent,
                    x_hal,
                    b_don,
                    uhat,
                    vhat,
                    r_rx,
                    r_xb,
                    cpsi,
                    t_val,
                    dt_dr,
                });
            }
        }
    }
    (edges, angle_grads, sigma_grads)
}

/// Matrix-free action of the blocks of the functional's Hessian.
struct Operators<'a> {
    sys: &'a ShellSystem,
    table: &'a PairTable,
}

impl Operators<'_> {
    /// `out = A q`, with `A_ii = eta_i` and `A_ij = J_ij`.
    fn hardness(&self, q: &[f64], out: &mut [f64]) {
        if let Some(lg) = &self.table.large {
            lg.hardness(self.sys, q, out);
            return;
        }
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
        if let Some(lg) = &self.table.large {
            lg.charge_field(q, out);
            return;
        }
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
        if let Some(lg) = &self.table.large {
            lg.dipole_potential(mu, out);
            return;
        }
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
        if let Some(lg) = &self.table.large {
            lg.dipole_stiffness(self.sys, mu, out);
            return;
        }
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

    /// One pass over the pairs for the coupled product used by the iterative solver, reusing
    /// caller-supplied `(mx, my, mz)` scratch buffers on the large SoA path.
    #[allow(clippy::too_many_arguments)]
    fn coupled_with_scratch(
        &self,
        q: &[f64],
        mu: &[f64],
        w: &mut [f64],
        out_mu: &mut [f64],
        mx: &mut [f64],
        my: &mut [f64],
        mz: &mut [f64],
    ) {
        if let Some(lg) = &self.table.large {
            lg.coupled_with_scratch(self.sys, q, mu, w, out_mu, mx, my, mz);
            return;
        }
        self.coupled(q, mu, w, out_mu);
    }

    /// One pass over the pairs for the coupled product used by the iterative solver:
    /// `w = A q - G^T mu` and `out_mu = (alpha^-1 - T) mu - G q`.
    fn coupled(&self, q: &[f64], mu: &[f64], w: &mut [f64], out_mu: &mut [f64]) {
        if let Some(lg) = &self.table.large {
            lg.coupled(self.sys, q, mu, w, out_mu);
            return;
        }
        for (i, o) in w.iter_mut().enumerate() {
            *o = self.sys.eta[i] * q[i];
        }
        for (k, o) in out_mu.iter_mut().enumerate() {
            *o = mu[k] / self.sys.alpha[k / 3];
        }
        #[cfg(feature = "rayon")]
        if self.table.mat.len() >= 90000 {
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
        // Row-register accumulation: `table.mat` is strictly ordered by outer row `i = 0..n`,
        // inner `j = (i+1)..n`, so keeping `(qi, mi, wi_acc, omi_acc)` in registers halves loads/stores!
        let n = w.len();
        let mat = &self.table.mat;
        let mut idx = 0usize;
        for i in 0..n {
            let qi = q[i];
            let (mix, miy, miz) = (mu[3 * i], mu[3 * i + 1], mu[3 * i + 2]);
            let mut wi_acc = w[i];
            let (mut omx, mut omy, mut omz) = (out_mu[3 * i], out_mu[3 * i + 1], out_mu[3 * i + 2]);
            let row_len = n - 1 - i;
            for p in &mat[idx..idx + row_len] {
                let j = p.j as usize;
                let qj = q[j];
                let (mjx, mjy, mjz) = (mu[3 * j], mu[3 * j + 1], mu[3 * j + 2]);
                let (dx, dy, dz) = (p.d[0], p.d[1], p.d[2]);
                let di = mix * dx + miy * dy + miz * dz;
                let dj = mjx * dx + mjy * dy + mjz * dz;
                wi_acc += p.coul * qj + p.t3c * dj;
                w[j] += p.coul * qi - p.t3c * di;
                let ai = p.t5 * dj + p.t3c * qj;
                let aj = p.t5 * di - p.t3c * qi;
                omx -= ai * dx - p.t3 * mjx;
                omy -= ai * dy - p.t3 * mjy;
                omz -= ai * dz - p.t3 * mjz;
                out_mu[3 * j] -= aj * dx - p.t3 * mix;
                out_mu[3 * j + 1] -= aj * dy - p.t3 * miy;
                out_mu[3 * j + 2] -= aj * dz - p.t3 * miz;
            }
            w[i] = wi_acc;
            out_mu[3 * i] = omx;
            out_mu[3 * i + 1] = omy;
            out_mu[3 * i + 2] = omz;
            idx += row_len;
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
            let (pi, pj) = (p.i as usize, p.j as usize);
            hess[pj * m + pi] = p.coul;
            if !dipoles {
                continue;
            }
            for k in 0..3 {
                if p.pol_w > 0.0 {
                    hess[(n + 3 * pi + k) * m + pj] = -p.pol_w * p.t3 * p.d[k];
                    hess[(n + 3 * pj + k) * m + pi] = p.pol_w * p.t3 * p.d[k];
                }
                for l in 0..3 {
                    let t = p.t5 * p.d[k] * p.d[l] - if k == l { p.t3 } else { 0.0 };
                    hess[(n + 3 * pj + k) * m + n + 3 * pi + l] = -t;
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
        let (pi, pj) = (p.i as usize, p.j as usize);
        hard[pi * n + pj] = p.coul;
        hard[pj * n + pi] = p.coul;
    }
    let mut mat = vec![0.0; m * m];
    let mut rhs = vec![0.0; m];
    for i in 0..n {
        mat[i * m + i] = 1.0;
        rhs[i] = sys.q_formal[i];
    }
    // Sparse O(E * n) assembly of `(I + L A)` and `q^f - L chi_eff - T S Delta`
    for e in edges {
        let s = e.sigma;
        let dchi = chi_eff[e.i] - chi_eff[e.j];
        rhs[e.i] -= s * (dchi + e.bias);
        rhs[e.j] += s * (dchi + e.bias);
        let ri = e.i * m;
        let rj = e.j * m;
        let hi = e.i * n;
        let hj = e.j * n;
        for j in 0..n {
            let dh = s * (hard[hi + j] - hard[hj + j]);
            mat[ri + j] += dh;
            mat[rj + j] -= dh;
        }
    }
    if dipoles {
        // Sparse O(E * 3n) assembly of `-L G^T` and `-G`
        if !table.field_mu_perm.is_empty() {
            rhs[n..(n + 3 * n)].copy_from_slice(&table.field_mu_perm[..(3 * n)]);
        }
        for a in 0..3 * n {
            let row = n + a;
            mat[row * m + row] = 1.0 / sys.alpha[a / 3];
        }
        for p in table.pairs.iter().filter(|p| p.pol_w > 0.0) {
            let (pi, pj) = (p.i as usize, p.j as usize);
            let t3c = p.pol_w * p.t3;
            for k in 0..3 {
                let g = t3c * p.d[k];
                mat[(n + 3 * pi + k) * m + pj] = -g;
                mat[(n + 3 * pj + k) * m + pi] = g;
            }
        }
        for e in edges {
            let s = e.sigma;
            let ri = e.i * m + n;
            let rj = e.j * m + n;
            for a in 0..3 * n {
                // `mat[(n + a) * m + b] == -G[a, b]`, so `G[a, e.i] - G[a, e.j] = -mat[...] + mat[...]`
                let dg = s * (mat[(n + a) * m + e.i] - mat[(n + a) * m + e.j]);
                mat[ri + a] += dg;
                mat[rj + a] -= dg;
            }
        }
        for p in &table.pairs {
            let (pi, pj) = (p.i as usize, p.j as usize);
            for k in 0..3 {
                for l in 0..3 {
                    let t = p.t5 * p.d[k] * p.d[l] - if k == l { p.t3 } else { 0.0 };
                    mat[(n + 3 * pi + k) * m + n + 3 * pj + l] = -t;
                    mat[(n + 3 * pj + k) * m + n + 3 * pi + l] = -t;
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
    let mut rhs = vec![0.0; ne + nd];
    let nz_qf: Vec<(usize, f64)> = sys
        .q_formal
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v != 0.0).then_some((i, v)))
        .collect();
    if !nz_qf.is_empty() {
        if table.large.is_none() && nz_qf.len() * 4 <= n {
            // Sparse O(nnz * n) combined hardness + charge_field for ionic/electrolyte systems
            for &(a, qa) in &nz_qf {
                pot[a] += sys.eta[a] * qa;
                for j in 0..a {
                    let p = &table.mat[pair_index(n, j, a)];
                    pot[j] += p.coul * qa;
                    if opts.dipoles && p.t3c != 0.0 {
                        rhs[ne + 3 * j] += p.t3c * p.d[0] * qa;
                        rhs[ne + 3 * j + 1] += p.t3c * p.d[1] * qa;
                        rhs[ne + 3 * j + 2] += p.t3c * p.d[2] * qa;
                    }
                }
                let row_start = pair_index(n, a, a + 1);
                let row_len = n - 1 - a;
                for p in &table.mat[row_start..row_start + row_len] {
                    let j = p.j as usize;
                    pot[j] += p.coul * qa;
                    if opts.dipoles && p.t3c != 0.0 {
                        rhs[ne + 3 * j] -= p.t3c * p.d[0] * qa;
                        rhs[ne + 3 * j + 1] -= p.t3c * p.d[1] * qa;
                        rhs[ne + 3 * j + 2] -= p.t3c * p.d[2] * qa;
                    }
                }
            }
        } else {
            ops.hardness(&sys.q_formal, &mut pot);
            if opts.dipoles {
                ops.charge_field(&sys.q_formal, &mut rhs[ne..]);
            }
        }
    }
    for (b, e) in edges.iter().enumerate() {
        rhs[b] = -root[b] * (chi_eff[e.i] + pot[e.i] - chi_eff[e.j] - pot[e.j] + e.bias);
    }
    if opts.dipoles && !table.field_mu_perm.is_empty() {
        for k in 0..nd {
            rhs[ne + k] += table.field_mu_perm[k];
        }
    }

    let mut inv_diag = vec![0.0; ne + nd];
    for (b, e) in edges.iter().enumerate() {
        let (lo, hi) = if e.i < e.j { (e.i, e.j) } else { (e.j, e.i) };
        let (_, _, coul) = table.pair_rdc(n, lo, hi);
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
    let mut mx = if table.large.is_some() && nd > 0 { vec![0.0; n] } else { Vec::new() };
    let mut my = if table.large.is_some() && nd > 0 { vec![0.0; n] } else { Vec::new() };
    let mut mz = if table.large.is_some() && nd > 0 { vec![0.0; n] } else { Vec::new() };
    let max_it = if opts.tcg_steps > 0 {
        opts.tcg_steps
    } else {
        opts.pcg_max_iter
    };
    let outcome = pcg(
        |z, out| {
            let (u, mu) = z.split_at(ne);
            spread(u, &mut q);
            let (out_u, out_mu) = out.split_at_mut(ne);
            if nd > 0 {
                ops.coupled_with_scratch(&q, mu, &mut w, out_mu, &mut mx, &mut my, &mut mz);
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
        max_it,
    );
    if !outcome.converged && opts.tcg_steps == 0 {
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
    let unknowns = if opts.dipoles { 4 * n } else { n };
    let try_pcg = match opts.solver {
        Solver::Dense => false,
        Solver::Pcg => true,
        Solver::Auto => unknowns > opts.dense_max_unknowns || opts.far_field != FarFieldMode::Exact,
    };
    let use_large = (n >= 512 || opts.far_field != FarFieldMode::Exact)
        && try_pcg
        && opts.kernel == CoulombKernel::Slater;
    let mut table = if use_large {
        build_pairs_large(sys, pos, opts)?
    } else {
        build_pairs(sys, pos, opts)?
    };
    let (edges, angle_grads, sigma_grads) = build_edges(sys, pos, &table, opts);
    let has_mp = !table.frames.is_empty();
    let chi_eff: Vec<f64> = (0..n)
        .map(|i| {
            let mut c = sys.chi[i] + table.phi_core[i];
            if has_mp {
                c += table.phi_q[i] + table.phi_mu_perm[i];
            }
            c
        })
        .collect();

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
            if table.large.is_some() {
                table = build_pairs(sys, pos, opts)?;
            }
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
    let mut energy = table.e_core + table.e_mu_perm_perm;
    if opts.dipoles {
        // Single fused pass computes w = A q - G^T mu and out_mu = (alpha^-1 - T) mu - G q.
        // Note: 0.5 * (q^T w + mu^T out_mu) = 0.5 q^T A q - q^T G^T mu + 0.5 mu^T (alpha^-1 - T) mu.
        let mut out_mu = vec![0.0; 3 * n];
        ops.coupled(&q, &mu_flat, &mut v, &mut out_mu);
        for i in 0..n {
            energy += q[i] * (chi_eff[i] + 0.5 * v[i]);
            v[i] += chi_eff[i];
        }
        energy += 0.5 * mu_flat.iter().zip(&out_mu).map(|(a, b)| a * b).sum::<f64>();
        if !table.field_mu_perm.is_empty() {
            energy -= mu_flat
                .iter()
                .zip(&table.field_mu_perm)
                .map(|(a, b)| a * b)
                .sum::<f64>();
        }
    } else {
        ops.hardness(&q, &mut v);
        for i in 0..n {
            energy += q[i] * (chi_eff[i] + 0.5 * v[i]);
            v[i] += chi_eff[i];
        }
    }
    let mut g = Vec::with_capacity(edges.len());
    let mut p = Vec::with_capacity(edges.len());
    let mut ct_sign_violations = 0;
    for e in &edges {
        let gb = v[e.i] - v[e.j] + e.bias;
        let pb = -e.sigma * gb;
        energy += e.bias * pb + 0.5 * e.sigma * gb * gb;
        if e.inter && gb * e.bias < 0.0 && (sys.ct_delta[e.i] - sys.ct_delta[e.j]) != 0.0 {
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
    let mu_ind: Vec<[f64; 3]> = mu_flat
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let mu: Vec<[f64; 3]> = if has_mp {
        mu_ind
            .iter()
            .zip(&table.frames)
            .map(|(mi, f)| {
                [
                    mi[0] + f.mu_perm[0],
                    mi[1] + f.mu_perm[1],
                    mi[2] + f.mu_perm[2],
                ]
            })
            .collect()
    } else {
        mu_ind.clone()
    };
    Ok(SsqeSolution {
        q,
        mu,
        mu_ind,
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
        sigma_grads,
    })
}

/// Chain-rule torque forces (and optional virial `W_ab = sum_bond f_j,a * (r_j - r_i)_b`) from
/// local-frame permanent dipoles and traceless quadrupoles.
pub(crate) fn apply_frame_torques(
    sys: &ShellSystem,
    frames: &[LocalAtomFrame],
    g_mu_perm: &[[f64; 3]],
    g_q_tens: &[[[f64; 3]; 3]],
    grad: &mut [[f64; 3]],
    mut virial: Option<&mut [[f64; 3]; 3]>,
) {
    for (i, frame) in frames.iter().enumerate() {
        let cn = frame.cn;
        if cn == 0 {
            continue;
        }
        let mp = sys.mu_par.get(i).copied().unwrap_or(0.0);
        let qz = sys.q_zz.get(i).copied().unwrap_or(0.0);
        let qoo = sys.q_oo.get(i).copied().unwrap_or(0.0);
        let mut g_u = if mp != 0.0 {
            [
                mp * g_mu_perm[i][0],
                mp * g_mu_perm[i][1],
                mp * g_mu_perm[i][2],
            ]
        } else {
            [0.0; 3]
        };
        if qz != 0.0 {
            let gq = &g_q_tens[i];
            match cn {
                1 => {
                    let (j, bhat, inv_r) = frame.nb[0];
                    let gb = mat3_vec(gq, bhat);
                    let w = [3.0 * qz * gb[0], 3.0 * qz * gb[1], 3.0 * qz * gb[2]];
                    let wb = dot3(w, bhat);
                    let mut fj = [0.0; 3];
                    for ax in 0..3 {
                        fj[ax] = inv_r * (w[ax] - wb * bhat[ax]);
                        grad[j][ax] += fj[ax];
                        grad[i][ax] -= fj[ax];
                    }
                    if let Some(ref mut vir) = virial {
                        let r_ij = 1.0 / inv_r;
                        for a in 0..3 {
                            for b in 0..3 {
                                vir[a][b] += fj[a] * (bhat[b] * r_ij);
                            }
                        }
                    }
                }
                2 => {
                    let gu_q = mat3_vec(gq, frame.u);
                    let tr = gq[0][0] + gq[1][1] + gq[2][2];
                    for ax in 0..3 {
                        g_u[ax] += qz * (3.0 * gu_q[ax] - tr * frame.u[ax]);
                    }
                }
                3 => {
                    for (j, bhat, inv_r) in frame.iter_nb() {
                        let gb = mat3_vec(gq, bhat);
                        let w = [-2.0 * qz * gb[0], -2.0 * qz * gb[1], -2.0 * qz * gb[2]];
                        let wb = dot3(w, bhat);
                        let mut fj = [0.0; 3];
                        for ax in 0..3 {
                            fj[ax] = inv_r * (w[ax] - wb * bhat[ax]);
                            grad[j][ax] += fj[ax];
                            grad[i][ax] -= fj[ax];
                        }
                        if let Some(ref mut vir) = virial {
                            let r_ij = 1.0 / inv_r;
                            for a in 0..3 {
                                for b in 0..3 {
                                    vir[a][b] += fj[a] * (bhat[b] * r_ij);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if cn == 2 && qoo != 0.0 {
            let gq = &g_q_tens[i];
            for (j, bhat, inv_r) in frame.iter_nb() {
                let gb = mat3_vec(gq, bhat);
                let w = [-2.0 * qoo * gb[0], -2.0 * qoo * gb[1], -2.0 * qoo * gb[2]];
                let wb = dot3(w, bhat);
                let mut fj = [0.0; 3];
                for ax in 0..3 {
                    fj[ax] = inv_r * (w[ax] - wb * bhat[ax]);
                    grad[j][ax] += fj[ax];
                    grad[i][ax] -= fj[ax];
                }
                if let Some(ref mut vir) = virial {
                    let r_ij = 1.0 / inv_r;
                    for a in 0..3 {
                        for b in 0..3 {
                            vir[a][b] += fj[a] * (bhat[b] * r_ij);
                        }
                    }
                }
            }
        }
        if dot3(g_u, g_u) > 0.0 {
            let gu_u = dot3(g_u, frame.u);
            let g_s = [
                frame.inv_snorm * (g_u[0] - gu_u * frame.u[0]),
                frame.inv_snorm * (g_u[1] - gu_u * frame.u[1]),
                frame.inv_snorm * (g_u[2] - gu_u * frame.u[2]),
            ];
            for (j, bhat, inv_r) in frame.iter_nb() {
                let sb = dot3(g_s, bhat);
                let mut fj = [0.0; 3];
                for ax in 0..3 {
                    fj[ax] = -inv_r * (g_s[ax] - sb * bhat[ax]);
                    grad[j][ax] += fj[ax];
                    grad[i][ax] -= fj[ax];
                }
                if let Some(ref mut vir) = virial {
                    let r_ij = 1.0 / inv_r;
                    for a in 0..3 {
                        for b in 0..3 {
                            vir[a][b] += fj[a] * (bhat[b] * r_ij);
                        }
                    }
                }
            }
        }
    }
}

/// Variational gradient `dE/dR` (hartree/bohr) of the charge functional at a solution:
/// fixed-charge Coulomb and penetration forces, fixed-dipole & quadrupole forces + torques,
/// and the switching/angular terms `-1/2 g_b^2 dsigma_b/dR` of intermolecular & sigma-hole edges.
pub fn gradient(sys: &ShellSystem, sol: &SsqeSolution) -> Vec<[f64; 3]> {
    let (q, mu_tot, mu_ind) = (&sol.q, &sol.mu, &sol.mu_ind);
    let n = sys.n_atoms();
    let has_mp = !sol.table.frames.is_empty();
    let mut grad = vec![[0.0; 3]; n];
    let mut g_mu_perm = if has_mp { vec![[0.0; 3]; n] } else { Vec::new() };
    let mut g_q_tens = if has_mp { vec![[[0.0; 3]; 3]; n] } else { Vec::new() };

    let accum_pair = |p: &Pair,
                      lg: &mut [[f64; 3]],
                      lg_mu: &mut [[f64; 3]],
                      lg_q: &mut [[[f64; 3]; 3]]| {
        let (i, j) = (p.i as usize, p.j as usize);
        let radial = q[i] * q[j] * p.dcoul
            + q[i] * sys.z_val[j] * p.dpen_i
            + q[j] * sys.z_val[i] * p.dpen_j
            + sys.z_val[i] * sys.z_val[j] * p.dcore;
        let cd = p.pol_w;
        // For pol_w == 1: dipole-dipole uses mu_tot (ind+perm); for pol_w == 0: mu_ind only.
        let (mi, mj) = if cd > 0.5 {
            (mu_tot[i], mu_tot[j])
        } else {
            (mu_ind[i], mu_ind[j])
        };
        let (mir, mjr) = (dot3(mi, p.d), dot3(mj, p.d));
        let mut along = radial / p.r
            + cd * p.t5 * (q[j] * mir - q[i] * mjr)
            + p.t7 * mir * mjr
            - p.t5 * dot3(mi, mj);
        let mut extra = [0.0; 3];
        if has_mp && cd > 0.0 {
            let fi = &sol.table.frames[i];
            let fj = &sol.table.frames[j];
            if fi.has_q || fj.has_q {
                let t5_3 = (cd * p.t5) / 3.0;
                let t7_3 = (cd * p.t7) / 3.0;
                if fi.has_q {
                    let qi_d = mat3_vec(&fi.q_tens, p.d);
                    along -= t7_3 * q[j] * dot3(p.d, qi_d);
                    for k in 0..3 {
                        extra[k] += 2.0 * t5_3 * q[j] * qi_d[k];
                    }
                    let w_qi = q[j] * t5_3;
                    for (a, &da) in p.d.iter().enumerate() {
                        for (b, &db) in p.d.iter().enumerate() {
                            lg_q[i][a][b] += w_qi * da * db;
                        }
                    }
                }
                if fj.has_q {
                    let qj_d = mat3_vec(&fj.q_tens, p.d);
                    along -= t7_3 * q[i] * dot3(p.d, qj_d);
                    for k in 0..3 {
                        extra[k] += 2.0 * t5_3 * q[i] * qj_d[k];
                    }
                    let w_qj = q[i] * t5_3;
                    for (a, &da) in p.d.iter().enumerate() {
                        for (b, &db) in p.d.iter().enumerate() {
                            lg_q[j][a][b] += w_qj * da * db;
                        }
                    }
                }
            }
            if fi.has_mu || fj.has_mu {
                let t3c = cd * p.t3;
                let t5c = cd * p.t5;
                if fi.has_mu {
                    for k in 0..3 {
                        lg_mu[i][k] -= q[j] * t3c * p.d[k] + (t5c * mjr * p.d[k] - t3c * mj[k]);
                    }
                }
                if fj.has_mu {
                    for k in 0..3 {
                        lg_mu[j][k] -= -q[i] * t3c * p.d[k] + (t5c * mir * p.d[k] - t3c * mi[k]);
                    }
                }
            }
        }
        for k in 0..3 {
            let gk = along * p.d[k]
                + cd * p.t3 * (q[i] * mj[k] - q[j] * mi[k])
                - p.t5 * (mi[k] * mjr + mj[k] * mir)
                + extra[k];
            lg[i][k] += gk;
            lg[j][k] -= gk;
        }
    };

    if let Some(lg) = &sol.table.large {
        if has_mp {
            let q_tens: Vec<[[f64; 3]; 3]> =
                sol.table.frames.iter().map(|f| f.q_tens).collect();
            lg.gradient_pairs_mp(
                sys,
                q,
                mu_tot,
                mu_ind,
                &q_tens,
                &mut grad,
                &mut g_mu_perm,
                &mut g_q_tens,
            );
        } else {
            lg.gradient_pairs_no_mp(sys, q, mu_ind, &mut grad);
        }
    } else {
        #[cfg(feature = "rayon")]
        if sol.table.pairs.len() >= 90000 {
            use rayon::prelude::*;
            let chunk_sz = (sol.table.pairs.len() / 16).max(4096);
            type GradPart = (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[[f64; 3]; 3]>);
            let parts: Vec<GradPart> =
                crate::run_in_rayon_pool(|| {
                    sol.table
                        .pairs
                        .par_chunks(chunk_sz)
                        .map(|slice| {
                            let mut lg = vec![[0.0; 3]; n];
                            let mut lg_mu = if has_mp { vec![[0.0; 3]; n] } else { Vec::new() };
                            let mut lg_q = if has_mp { vec![[[0.0; 3]; 3]; n] } else { Vec::new() };
                            for p in slice {
                                accum_pair(p, &mut lg, &mut lg_mu, &mut lg_q);
                            }
                            (lg, lg_mu, lg_q)
                        })
                        .collect()
                });
            for (lg, lg_mu, lg_q) in parts {
                for (g, src) in grad.iter_mut().zip(&lg) {
                    g[0] += src[0];
                    g[1] += src[1];
                    g[2] += src[2];
                }
                if has_mp {
                    for (dst, src) in g_mu_perm.iter_mut().zip(&lg_mu) {
                        dst[0] += src[0];
                        dst[1] += src[1];
                        dst[2] += src[2];
                    }
                    for (dst, src) in g_q_tens.iter_mut().zip(&lg_q) {
                        for a in 0..3 {
                            for b in 0..3 {
                                dst[a][b] += src[a][b];
                            }
                        }
                    }
                }
            }
        } else {
            for p in &sol.table.pairs {
                accum_pair(p, &mut grad, &mut g_mu_perm, &mut g_q_tens);
            }
        }
        #[cfg(not(feature = "rayon"))]
        for p in &sol.table.pairs {
            accum_pair(p, &mut grad, &mut g_mu_perm, &mut g_q_tens);
        }
    }

    // Chain-rule torque forces from local-frame permanent dipoles and traceless quadrupoles.
    if has_mp {
        apply_frame_torques(sys, &sol.table.frames, &g_mu_perm, &g_q_tens, &mut grad, None);
    }

    for ((e, &gb), &pb) in sol.edges.iter().zip(&sol.g).zip(&sol.p) {
        if e.dsigma == 0.0 && e.dbias == 0.0 {
            continue;
        }
        let (lo, hi) = if e.i < e.j { (e.i, e.j) } else { (e.j, e.i) };
        let (r, d, _) = sol.table.pair_rdc(n, lo, hi);
        let scale = (-0.5 * gb * gb * e.dsigma + pb * e.dbias) / r;
        for (k, dk) in d.iter().enumerate() {
            grad[lo][k] += scale * dk;
            grad[hi][k] -= scale * dk;
        }
    }
    // Directional sigma-hole CT edge radial + angular gradients: dE/dR = -1/2 g_b^2 d(sigma_b)/dR.
    for sg in &sol.sigma_grads {
        let gb = sol.g[sg.edge_idx];
        let coeff = -0.5 * gb * gb;
        let c3 = sg.cpsi * sg.cpsi * sg.cpsi;
        let c4 = c3 * sg.cpsi;
        let rad = coeff * sg.dt_dr * c4;
        let ang = coeff * sg.t_val * 4.0 * c3;
        for (ax, (&uh, &vh)) in sg.uhat.iter().zip(&sg.vhat).enumerate() {
            let gu = ang * (vh - sg.cpsi * uh) / sg.r_rx;
            let gv = rad * vh + ang * (uh - sg.cpsi * vh) / sg.r_xb;
            grad[sg.x_hal][ax] += gu - gv;
            grad[sg.r_parent][ax] -= gu;
            grad[sg.b_don][ax] += gv;
        }
    }
    for (af, &(gdi, gdk)) in sys.angle_fluxes.iter().zip(&sol.angle_grads) {
        if af.bb_flux != 0.0 {
            let b1 = &sys.bonds[af.bond_ij];
            let b2 = &sys.bonds[af.bond_kj];
            let (lo1, hi1) = if b1.i < b1.j { (b1.i, b1.j) } else { (b1.j, b1.i) };
            let (lo2, hi2) = if b2.i < b2.j { (b2.i, b2.j) } else { (b2.j, b2.i) };
            let (r1, d1_vec, _) = sol.table.pair_rdc(n, lo1, hi1);
            let (r2, d2_vec, _) = sol.table.pair_rdc(n, lo2, hi2);
            let t1 = ((r1 - b1.r0) / CHARGE_FLUX_WIDTH).tanh();
            let t2 = ((r2 - b2.r0) / CHARGE_FLUX_WIDTH).tanh();
            let s1 = (af.sign_kj * sol.p[af.bond_kj] * af.bb_flux * (1.0 - t1 * t1)) / r1;
            let s2 = (af.sign_ij * sol.p[af.bond_ij] * af.bb_flux * (1.0 - t2 * t2)) / r2;
            for (ax, (&d1, &d2)) in d1_vec.iter().zip(&d2_vec).enumerate() {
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

/// Effective electrostatic potential `dE/dq - chi` at fixed charges `q` on a single fragment
/// (used by [`super::reference::invert_chi_geom`] for exact v3 electronegativity inversion):
/// `A q + phi_core + phi_q + phi_mu_perm - G^T mu_ind(q)` where `(alpha^-1 - T) mu_ind = G q + T_pol mu_perm`.
pub(crate) fn fixed_charge_potential(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    q: &[f64],
    opts: &ShellOptions,
) -> Result<Vec<f64>, ShellffError> {
    let n = sys.n_atoms();
    check_positions(pos, n)?;
    let use_dip = opts.dipoles && sys.has_intra_pol();
    let eff_opts = ShellOptions {
        dipoles: use_dip,
        inter_ct: false,
        ..*opts
    };
    let use_large = n >= 640 && eff_opts.kernel == CoulombKernel::Slater;
    let table = if use_large {
        build_pairs_large(sys, pos, &eff_opts)?
    } else {
        build_pairs(sys, pos, &eff_opts)?
    };
    let ops = Operators { sys, table: &table };
    let mut pot = vec![0.0; n];
    ops.hardness(q, &mut pot);
    let has_mp = !table.frames.is_empty();
    for (i, pot_i) in pot.iter_mut().enumerate() {
        *pot_i += table.phi_core[i];
        if has_mp {
            *pot_i += table.phi_q[i] + table.phi_mu_perm[i];
        }
    }
    if use_dip {
        let nd = 3 * n;
        let mut rhs = vec![0.0; nd];
        ops.charge_field(q, &mut rhs);
        if !table.field_mu_perm.is_empty() {
            for (r, &f) in rhs.iter_mut().zip(&table.field_mu_perm) {
                *r += f;
            }
        }
        let mut mu_ind = vec![0.0; nd];
        let inv_diag: Vec<f64> = (0..nd).map(|k| sys.alpha[k / 3]).collect();
        let outcome = pcg(
            |x, out| ops.dipole_stiffness(x, out),
            &inv_diag,
            &rhs,
            &mut mu_ind,
            opts.pcg_tol.min(1.0e-12),
            opts.pcg_max_iter,
        );
        if !outcome.converged {
            // Fallback to dense LU on `(alpha^-1 - T) mu_ind = rhs` if small enough.
            if nd <= opts.dense_fallback_max_unknowns {
                let dense_table = if table.large.is_some() {
                    build_pairs(sys, pos, &eff_opts)?
                } else {
                    table.clone()
                };
                let mut mat = vec![0.0; nd * nd];
                for a in 0..nd {
                    mat[a * nd + a] = 1.0 / sys.alpha[a / 3];
                }
                for p in &dense_table.pairs {
                    let (pi, pj) = (p.i as usize, p.j as usize);
                    for k in 0..3 {
                        for l in 0..3 {
                            let t = p.t5 * p.d[k] * p.d[l] - if k == l { p.t3 } else { 0.0 };
                            mat[(3 * pi + k) * nd + 3 * pj + l] = -t;
                            mat[(3 * pj + k) * nd + 3 * pi + l] = -t;
                        }
                    }
                }
                mu_ind = rhs;
                if !lu_solve(&mut mat, nd, &mut mu_ind) {
                    return Err(ShellffError::SingularSystem(
                        "dipole stiffness matrix is singular during reference charge inversion".into(),
                    ));
                }
            } else {
                return Err(ShellffError::SingularSystem(
                    "dipole PCG failed during reference charge inversion".into(),
                ));
            }
        }
        let mut dip_pot = vec![0.0; n];
        ops.dipole_potential(&mu_ind, &mut dip_pot);
        for i in 0..n {
            pot[i] -= dip_pot[i];
        }
    }
    Ok(pot)
}

/// Intermolecular electrostatics of frozen charges `q` and permanent multipoles (no induced
/// dipoles, no charge flow): `sum_{inter pairs} [q_i J_ij q_j + core penetration + q-Q +
/// q-mu_perm + mu_perm-mu_perm]`. With isolated-fragment charges this is the E_elst component.
pub fn frozen_electrostatics(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    q: &[f64],
) -> Result<f64, ShellffError> {
    check_positions(pos, sys.n_atoms())?;
    let table = build_pairs(sys, pos, opts)?;
    let has_mp = !table.frames.is_empty();
    let with_core = opts.core_penetration && opts.kernel == CoulombKernel::Slater;
    Ok(table
        .pairs
        .iter()
        .filter(|p| sys.frag[p.i as usize] != sys.frag[p.j as usize])
        .map(|p| {
            let (pi, pj) = (p.i as usize, p.j as usize);
            let mut e = q[pi] * q[pj] * p.coul;
            if with_core {
                let a_min = sys.slater_a[pi].min(sys.slater_a[pj]);
                if a_min * p.r <= 42.0 {
                    let [coul, _, f1i, _, f1j, _] =
                        slater_pair(sys.slater_a[pi], sys.slater_a[pj], p.r);
                    let pen_i = f1i - coul;
                    let pen_j = f1j - coul;
                    let core = 1.0 / p.r - f1i - f1j + coul;
                    e += q[pi] * sys.z_val[pj] * pen_i
                        + q[pj] * sys.z_val[pi] * pen_j
                        + sys.z_val[pi] * sys.z_val[pj] * core;
                }
            }
            if has_mp {
                let fi = &table.frames[pi];
                let fj = &table.frames[pj];
                let qi_d = mat3_vec(&fi.q_tens, p.d);
                let qj_d = mat3_vec(&fj.q_tens, p.d);
                e += (p.t5 / 3.0) * (q[pi] * dot3(p.d, qj_d) + q[pj] * dot3(p.d, qi_d));
                let mi = fi.mu_perm;
                let mj = fj.mu_perm;
                let (di, dj) = (dot3(mi, p.d), dot3(mj, p.d));
                e += p.t3 * (q[pi] * dj - q[pj] * di);
                e -= p.t5 * di * dj - p.t3 * dot3(mi, mj);
            }
            e
        })
        .sum())
}

#[cfg(test)]
mod large_fast_tests {
    use super::*;
    use crate::shellff::params::{Bond, ShellOptions, ShellSystem};

    #[test]
    fn ordered_warm_start_matches_indexed_lookup_with_images_and_gaps() {
        let edges = [(1, 2, 0.1), (1, 2, 0.2), (1, 4, -0.1), (3, 5, 0.3)];
        let mut ordered = EdgeLookup::new(&edges, true);
        let mut indexed = EdgeLookup::new(&edges, false);
        for key in [(0, 1), (1, 2), (1, 2), (1, 3), (1, 4), (2, 3), (3, 5), (4, 5)] {
            assert_eq!(ordered.lookup(key), indexed.lookup(key));
        }
        let unsorted = [edges[2], edges[0], edges[1]];
        let mut fallback = EdgeLookup::new(&unsorted, true);
        assert_eq!(fallback.lookup((1, 2)), Some(0.2));
        assert_eq!(fallback.lookup((1, 4)), Some(-0.1));
    }

    fn empty_sys(n: usize, v3: bool) -> ShellSystem {
        ShellSystem {
            z_val: vec![1.0; n],
            frag: vec![0; n],
            q_formal: vec![0.0; n],
            chi: vec![0.0; n],
            eta: vec![0.5; n],
            slater_a: vec![1.5; n],
            alpha: vec![3.0; n],
            ct_class: vec![0; n],
            ct_c: vec![0.0; n],
            ct_delta: vec![0.0; n],
            v0: vec![0.0; n],
            rep_k: vec![0.0; n],
            c6: vec![0.0; n],
            sqrt_q: vec![0.0; n],
            bonds: Vec::new(),
            angle_fluxes: Vec::new(),
            donor_bonds: Vec::new(),
            inter_hb_soft_k2: 0.0,
            inter_hb_ion_amp: 0.145,
            v3_physics: v3,
            intra_pen_14: if v3 { 0.5 } else { 0.0 },
            intra_near: Vec::new(),
            mu_par: if v3 { vec![0.0; n] } else { Vec::new() },
            q_zz: if v3 { vec![0.0; n] } else { Vec::new() },
            q_oo: if v3 { vec![0.0; n] } else { Vec::new() },
            sigma_c: Vec::new(),
            sigma_holes: Vec::new(),
            solid_overlay: None,
            solid_atom_mask: Vec::new(),
        }
    }

    fn make_water_cluster(n_mol: usize, v3: bool) -> (ShellSystem, Vec<[f64; 3]>) {
        let mut sys = empty_sys(3 * n_mol, v3);
        let mut pos = Vec::with_capacity(3 * n_mol);
        let side = (n_mol as f64).cbrt().ceil() as usize;
        for m in 0..n_mol {
            let ix = m % side;
            let iy = (m / side) % side;
            let iz = m / (side * side);
            let ox = ix as f64 * 6.0 + ((m * 17) % 11) as f64 * 0.08;
            let oy = iy as f64 * 6.0 + ((m * 31) % 13) as f64 * 0.08;
            let oz = iz as f64 * 6.0 + ((m * 7) % 9) as f64 * 0.08;
            let base = 3 * m;
            // O
            sys.frag[base] = m as u32;
            sys.z_val[base] = 6.0;
            sys.chi[base] = 0.25;
            sys.eta[base] = 0.55;
            sys.slater_a[base] = 1.6;
            sys.alpha[base] = 5.5;
            sys.ct_class[base] = -1;
            sys.ct_c[base] = 0.5;
            sys.ct_delta[base] = -0.15;
            // H1, H2
            for h in 1..=2 {
                let idx = base + h;
                sys.frag[idx] = m as u32;
                sys.z_val[idx] = 1.0;
                sys.chi[idx] = 0.14;
                sys.eta[idx] = 0.65;
                sys.slater_a[idx] = 1.3;
                sys.alpha[idx] = 2.0;
                sys.ct_class[idx] = 1;
                sys.ct_c[idx] = 0.4;
                sys.ct_delta[idx] = 0.15;
                sys.bonds.push(Bond {
                    i: base,
                    j: idx,
                    sigma: 8.0,
                    r0: 1.81,
                    flux: 0.02,
                });
            }
            if v3 {
                sys.mu_par[base] = 0.18;
                sys.q_zz[base] = -0.25;
                sys.mu_par[base + 1] = 0.03;
                sys.q_zz[base + 1] = 0.08;
                sys.mu_par[base + 2] = 0.03;
                sys.q_zz[base + 2] = 0.08;
            }
            // Slightly varied orientations
            let th = (m as f64) * 0.37;
            let (s, c) = th.sin_cos();
            pos.push([ox, oy, oz]);
            pos.push([ox + 1.43 * c - 0.3 * s, oy + 1.43 * s + 0.3 * c, oz + 1.11]);
            pos.push([ox - 1.43 * c - 0.2 * s, oy - 1.43 * s + 0.2 * c, oz + 1.11]);
        }
        sys.rebuild_intra_near();
        (sys, pos)
    }

    fn compare_dense_vs_large(sys: &ShellSystem, pos: &[[f64; 3]]) {
        let opts = ShellOptions {
            solver: Solver::Pcg,
            pcg_tol: 1.0e-12,
            ..Default::default()
        };
        let t_ref = build_pairs(sys, pos, &opts).unwrap();
        let t_lg = build_pairs_large(sys, pos, &opts).unwrap();

        let n = sys.n_atoms();
        assert!((t_ref.e_core - t_lg.e_core).abs() < 1.0e-12, "e_core mismatch");
        assert!(
            (t_ref.e_mu_perm_perm - t_lg.e_mu_perm_perm).abs() < 1.0e-11,
            "e_mu_perm_perm mismatch: {} vs {}",
            t_ref.e_mu_perm_perm,
            t_lg.e_mu_perm_perm
        );
        for i in 0..n {
            assert!((t_ref.phi_core[i] - t_lg.phi_core[i]).abs() < 1.0e-12);
            if !t_ref.frames.is_empty() {
                assert!((t_ref.phi_q[i] - t_lg.phi_q[i]).abs() < 1.0e-11);
                assert!((t_ref.phi_mu_perm[i] - t_lg.phi_mu_perm[i]).abs() < 1.0e-11);
                for k in 0..3 {
                    assert!(
                        (t_ref.field_mu_perm[3 * i + k] - t_lg.field_mu_perm[3 * i + k]).abs()
                            < 1.0e-11
                    );
                }
            }
        }

        let (e_ref, a_ref, s_ref) = build_edges(sys, pos, &t_ref, &opts);
        let (e_lg, a_lg, s_lg) = build_edges(sys, pos, &t_lg, &opts);
        assert_eq!(e_ref.len(), e_lg.len());
        let has_mp = !t_ref.frames.is_empty();
        let mk_chi = |t: &PairTable| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    sys.chi[i]
                        + t.phi_core[i]
                        + if has_mp {
                            t.phi_q[i] + t.phi_mu_perm[i]
                        } else {
                            0.0
                        }
                })
                .collect()
        };
        let chi_ref = mk_chi(&t_ref);
        let chi_lg = mk_chi(&t_lg);
        let (q_ref, mu_ref, _) = solve_pcg(sys, &t_ref, &e_ref, &chi_ref, &opts, None).unwrap();
        let (q_lg, mu_lg, _) = solve_pcg(sys, &t_lg, &e_lg, &chi_lg, &opts, None).unwrap();
        let max_dq = q_ref
            .iter()
            .zip(&q_lg)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_dmu = mu_ref
            .iter()
            .zip(&mu_lg)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_dq < 1.0e-10, "max_dq={max_dq}");
        assert!(max_dmu < 1.0e-10, "max_dmu={max_dmu}");

        // Build full SsqeSolution objects and compare gradients
        let build_sol = |table: PairTable,
                         edges: Vec<Edge>,
                         angle_grads: Vec<([f64; 3], [f64; 3])>,
                         sigma_grads: Vec<SigmaEdgeGrad>,
                         chi_eff: Vec<f64>,
                         q: Vec<f64>,
                         mu_flat: Vec<f64>| {
            let ops = Operators { sys, table: &table };
            let mut v = vec![0.0; n];
            ops.hardness(&q, &mut v);
            let mut energy = table.e_core + table.e_mu_perm_perm;
            for i in 0..n {
                energy += q[i] * (chi_eff[i] + 0.5 * v[i]);
                v[i] += chi_eff[i];
            }
            let mut pot = vec![0.0; n];
            ops.dipole_potential(&mu_flat, &mut pot);
            let mut stiff = vec![0.0; 3 * n];
            ops.dipole_stiffness(&mu_flat, &mut stiff);
            for i in 0..n {
                v[i] -= pot[i];
                energy -= q[i] * pot[i];
            }
            energy += 0.5 * mu_flat.iter().zip(&stiff).map(|(a, b)| a * b).sum::<f64>();
            if !table.field_mu_perm.is_empty() {
                energy -= mu_flat
                    .iter()
                    .zip(&table.field_mu_perm)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
            }
            let mut g = Vec::with_capacity(edges.len());
            let mut p = Vec::with_capacity(edges.len());
            for e in &edges {
                let gb = v[e.i] - v[e.j] + e.bias;
                let pb = -e.sigma * gb;
                energy += e.bias * pb + 0.5 * e.sigma * gb * gb;
                g.push(gb);
                p.push(pb);
            }
            let mu_ind: Vec<[f64; 3]> =
                mu_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            let mu: Vec<[f64; 3]> = if has_mp {
                mu_ind
                    .iter()
                    .zip(&table.frames)
                    .map(|(mi, f)| {
                        [
                            mi[0] + f.mu_perm[0],
                            mi[1] + f.mu_perm[1],
                            mi[2] + f.mu_perm[2],
                        ]
                    })
                    .collect()
            } else {
                mu_ind.clone()
            };
            SsqeSolution {
                q,
                mu,
                mu_ind,
                v,
                edges,
                g,
                p,
                energy,
                stats: SolveStats {
                    dense: false,
                    pcg_iterations: 0,
                    pcg_failed: false,
                    inter_edges: 0,
                    ct_sign_violations: 0,
                },
                table,
                angle_grads,
                sigma_grads,
            }
        };
        let sol_ref = build_sol(t_ref, e_ref, a_ref, s_ref, chi_ref, q_ref, mu_ref);
        let sol_lg = build_sol(t_lg, e_lg, a_lg, s_lg, chi_lg, q_lg, mu_lg);
        assert!(
            (sol_ref.energy - sol_lg.energy).abs() < 1.0e-10,
            "energy mismatch: {} vs {}",
            sol_ref.energy,
            sol_lg.energy
        );
        let g_ref = gradient(sys, &sol_ref);
        let g_lg = gradient(sys, &sol_lg);
        let max_dg = g_ref
            .iter()
            .zip(&g_lg)
            .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
            .fold(0.0_f64, f64::max);
        assert!(max_dg < 1.0e-9, "max_dg={max_dg}");
    }

    #[test]
    fn large_fast_matches_dense_v2_and_v3_waters() {
        let (sys_v2, pos_v2) = make_water_cluster(130, false);
        compare_dense_vs_large(&sys_v2, &pos_v2);
        let (sys_v3, pos_v3) = make_water_cluster(130, true);
        compare_dense_vs_large(&sys_v3, &pos_v3);
    }

    #[test]
    fn large_fast_matches_dense_single_frag_intra_v3() {
        // 30-atom folded polymer chain: exercises intra 1-2/1-3/1-4/1-5+ pen_w & pol_w + multipoles
        let n = 30;
        let mut sys = empty_sys(n, true);
        let mut pos = Vec::with_capacity(n);
        for i in 0..n {
            sys.frag[i] = 0;
            sys.z_val[i] = if i % 3 == 0 { 6.0 } else { 4.0 };
            sys.chi[i] = 0.15 + 0.03 * ((i % 3) as f64);
            sys.eta[i] = 0.50;
            sys.slater_a[i] = 1.4;
            sys.alpha[i] = 4.5;
            sys.mu_par[i] = if i % 3 == 0 { 0.12 } else { -0.05 };
            sys.q_zz[i] = if i % 2 == 0 { 0.15 } else { -0.10 };
            let t = i as f64 * 0.45;
            pos.push([4.0 * t.cos(), 4.0 * t.sin(), 1.8 * (i as f64)]);
            if i > 0 {
                sys.bonds.push(Bond {
                    i: i - 1,
                    j: i,
                    sigma: 6.0,
                    r0: 2.8,
                    flux: 0.01,
                });
            }
        }
        sys.rebuild_intra_near();
        compare_dense_vs_large(&sys, &pos);
    }

    #[test]
    fn large_fast_extreme_coords_and_sigma_hole_match_dense() {
        // 10 pairs of R-X...B halogen-bonded dimers (30 atoms) + 2 dimers at 1e12 bohr away
        let n_dim = 12;
        let n = 3 * n_dim;
        let mut sys = empty_sys(n, true);
        sys.sigma_c = vec![0.0; n];
        let mut pos = Vec::with_capacity(n);
        for d in 0..n_dim {
            let base = 3 * d;
            let shift = if d >= 10 {
                [1.0e12, (d - 10) as f64 * 12.0, 0.0]
            } else {
                [(d % 4) as f64 * 9.0, (d / 4) as f64 * 9.0, 0.0]
            };
            // R(0)-X(1) ... B(2)
            sys.frag[base] = (2 * d) as u32;
            sys.frag[base + 1] = (2 * d) as u32;
            sys.frag[base + 2] = (2 * d + 1) as u32;
            sys.z_val[base] = 4.0;
            sys.z_val[base + 1] = 7.0;
            sys.z_val[base + 2] = 6.0;
            sys.chi[base] = 0.14;
            sys.chi[base + 1] = 0.22;
            sys.chi[base + 2] = 0.25;
            sys.eta[base] = 0.55;
            sys.eta[base + 1] = 0.52;
            sys.eta[base + 2] = 0.58;
            sys.slater_a[base] = 1.6;
            sys.slater_a[base + 1] = 1.4;
            sys.slater_a[base + 2] = 1.7;
            sys.alpha[base] = 5.0;
            sys.alpha[base + 1] = 8.0;
            sys.alpha[base + 2] = 4.5;
            sys.ct_class[base + 2] = -1;
            sys.ct_c[base + 2] = 0.6;
            sys.ct_delta[base + 1] = -0.5;
            sys.ct_delta[base + 2] = -0.5;
            sys.mu_par[base + 1] = -0.15;
            sys.q_zz[base + 1] = 0.65;
            sys.sigma_c[base + 1] = 0.55;
            sys.sigma_holes.push((base, base + 1));
            sys.bonds.push(Bond {
                i: base,
                j: base + 1,
                sigma: 4.0,
                r0: 3.4,
                flux: 0.0,
            });
            pos.push([shift[0], shift[1], shift[2]]);
            pos.push([shift[0] + 3.4, shift[1], shift[2]]);
            pos.push([shift[0] + 8.6, shift[1] + 0.3, shift[2] - 0.2]);
        }
        sys.rebuild_intra_near();
        compare_dense_vs_large(&sys, &pos);
    }

    #[test]
    fn large_fast_pcg_failure_falls_back_to_dense_lu() {
        // 16 waters with pcg_max_iter=1 and dense_max_unknowns=0: exercises Auto -> PCG fail -> Dense fallback
        let (sys, pos) = make_water_cluster(16, true);
        let opts_fb = ShellOptions {
            solver: Solver::Auto,
            dense_max_unknowns: 0,
            pcg_max_iter: 1,
            dense_fallback_max_unknowns: 1024,
            ..ShellOptions::default()
        };
        let opts_dn = ShellOptions {
            solver: Solver::Dense,
            ..ShellOptions::default()
        };
        let sol_fb = solve(&sys, &pos, &opts_fb, None).unwrap();
        let sol_dn = solve(&sys, &pos, &opts_dn, None).unwrap();
        assert!(sol_fb.stats.dense && sol_fb.stats.pcg_failed);
        assert!((sol_fb.energy - sol_dn.energy).abs() < 1.0e-12);
    }

    #[test]
    fn frozen_electrostatics_includes_permanent_multipoles_v3() {
        // Two fragments: F-C(0)-X(1) with axial Q_zz > 0 and mu_par, facing single-atom probe B(2) with q = -0.5
        let mut sys = empty_sys(3, true);
        sys.frag = vec![0, 0, 1];
        sys.z_val = vec![4.0, 7.0, 6.0];
        sys.q_formal = vec![0.0, 0.0, 0.0];
        sys.slater_a = vec![1.6, 1.4, 1.7];
        sys.alpha = vec![5.0, 8.0, 4.5];
        sys.mu_par = vec![0.0, 0.25, 0.0];
        sys.q_zz = vec![0.0, 0.80, 0.0];
        sys.bonds.push(Bond {
            i: 0,
            j: 1,
            sigma: 4.0,
            r0: 3.4,
            flux: 0.0,
        });
        sys.rebuild_intra_near();
        let pos = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 3.4], [0.0, 0.0, 9.0]];
        let q = [0.2, -0.2, -0.5];
        let opts = ShellOptions {
            dipoles: false,
            inter_ct: false,
            ..ShellOptions::default()
        };
        let e_mp = frozen_electrostatics(&sys, &pos, &opts, &q).unwrap();
        let mut sys_nomp = sys.clone();
        sys_nomp.mu_par.fill(0.0);
        sys_nomp.q_zz.fill(0.0);
        let e_nomp = frozen_electrostatics(&sys_nomp, &pos, &opts, &q).unwrap();
        // Positive sigma-hole Q_zz > 0 + mu_par along +z facing negative charge q[2] = -0.5 must be strongly stabilizing!
        assert!(
            e_mp < e_nomp - 1.0e-3,
            "frozen_electrostatics missed permanent multipoles: e_mp={e_mp}, e_nomp={e_nomp}"
        );
    }
}
