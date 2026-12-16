//! Stage 1-2 `rust_qdock_lite` hot kernel:
//! - Dual-probe (He 1.40 A + Kr 2.02 A) x {0, +0.1e, -0.1e} 6-channel accessible space
//! - Multi-basin local minima extraction
//! - STO-4G radial overlap splines (v1, v2, v_ee, S_ab)
//! - Deterministic SO(3) Hopf rotations + beam growth rigid placement
//!
//! Extracted from multi-step-reactions-harness `crates/microsolv-core/src/qdock.rs` (MIT) for
//! microsolvation-playground; the 6-DOF embedding refine / trajectory-band section is dropped.

use crate::embed::EMBED_BETA_REP;
use crate::multipole_gk::{
    compute_pi_and_cation_topology, covalent_radius, is_acceptor_z, is_metal_z,
    multipole_gk_eval, vdw_radius, COULOMB_EV_A,
};

const BOHR_TO_ANGSTROM: f64 = 0.529177210903;
const ANGSTROM_TO_BOHR: f64 = 1.0 / BOHR_TO_ANGSTROM;
const BOHR3_TO_A3: f64 = BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
const HARTREE_TO_EV: f64 = 27.211386245988;
const EV_TO_KCAL_MOL: f64 = 23.06054783061903;
const CLASH_ENERGY_THRESHOLD_EV: f64 = 500.0;
const PTMC_CHAIN_SEED_STRIDE: u64 = 0x9E3779B97F4A7C15;
const AUTO_C_VDW: f64 = 0.88;
const AUTO_GAMMA_COOP: f64 = 0.18;
const AUTO_LAM_GB: f64 = 0.22;
const AUTO_MIN_CLEAR_CUT: f64 = 1.25;
const OBC2_SURFACE_TENSION: f64 = 0.00031;
const VDW_REP_BETA: f64 = EMBED_BETA_REP;
const VDW_BJ_FACTOR: f64 = 0.72;
const EPS_SCREEN_R0: f64 = 5.2;
const EPS_SCREEN_SLOPE: f64 = 0.9;

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn matmul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_class_params_topo(
    za: i32,
    qa: f64,
    a_is_pi_c: bool,
    a_cat_frag: bool,
    zb: i32,
    qb: f64,
    b_is_pi_c: bool,
    b_cat_frag: bool,
    rca: f64,
    rcb: f64,
    rva: f64,
    rvb: f64,
) -> (f64, f64, f64) {
    let rc_sum = (rca + rcb).max(0.4);
    let rv_sum = rva + rvb;
    let is_hb = (za == 1 && qa >= 0.15 && is_acceptor_z(zb, qb) && qb <= -0.15)
        || (zb == 1 && qb >= 0.15 && is_acceptor_z(za, qa) && qa <= -0.15);
    if is_hb {
        let r_min = 0.95_f64.max(1.38 * rc_sum).max(0.54 * rv_sum);
        let heavy_acc = za >= 17 || zb >= 17;
        if heavy_acc {
            return (r_min, (0.74 * rv_sum).max(r_min + 0.12), 0.0150);
        }
        return (r_min, (0.66 * rv_sum).max(r_min + 0.05), 0.0120);
    }
    // Cationic / open-site Lewis-acidic metal coordination (q_metal >= 0.04 covers pi-backbonding
    // complexes like fac-[Mn(CO)3(bpy)]+ under multipole descriptors while excluding anionic [Mn]-)
    let is_met = (is_metal_z(za) && qa >= 0.04 && is_acceptor_z(zb, qb) && qb <= -0.15)
        || (is_metal_z(zb) && qb >= 0.04 && is_acceptor_z(za, qa) && qa <= -0.15);
    if is_met {
        let q_met = if is_metal_z(za) && qa >= 0.04 { qa } else { qb };
        let met_scale = if q_met >= 1.25 { 0.72 } else { 0.68 };
        let r_eq = (met_scale * rv_sum).max(0.97);
        let r_min = 0.85_f64.max(0.86 * rc_sum).min(r_eq - 0.12);
        return (r_min, r_eq.max(r_min + 0.08), 0.0192);
    }
    let is_sigma_hole = |z_don: i32, q_don: f64| matches!(z_don, 17 | 35 | 53) && q_don > 0.0;
    let is_lewis = (((za != 1 && qa >= 0.20) || is_sigma_hole(za, qa))
        && is_acceptor_z(zb, qb)
        && qb <= -0.15)
        || (((zb != 1 && qb >= 0.20) || is_sigma_hole(zb, qb))
            && is_acceptor_z(za, qa)
            && qa <= -0.15);
    if is_lewis {
        let r_min = 0.95_f64.max(1.32 * rc_sum).max(0.60 * rv_sum);
        return (r_min, (0.70 * rv_sum).max(r_min + 0.08), 0.0144);
    }
    // Cationic-fragment / neutral-or-cationic metal ... topological sp2/sp aromatic pi-acceptor contact
    // (excludes deg==4 sp3 carbons and neutral protic solvents like water/alcohols)
    let b_pi_donor = (is_metal_z(zb) && qb >= -0.05) || (b_cat_frag && qb >= 0.15);
    let a_pi_donor = (is_metal_z(za) && qa >= -0.05) || (a_cat_frag && qa >= 0.15);
    let is_pi = (a_is_pi_c && qa <= 0.14 && b_pi_donor) || (b_is_pi_c && qb <= 0.14 && a_pi_donor);
    if is_pi {
        let is_metal_pair = is_metal_z(za) || is_metal_z(zb);
        let pi_rc_scale = if is_metal_pair { 0.92 } else { 1.18 };
        let pi_rv_floor = if is_metal_pair {
            0.58 * rv_sum
        } else {
            0.62 * rv_sum
        };
        let r_min = 0.95_f64.max(pi_rc_scale * rc_sum).max(pi_rv_floor);
        return (r_min, (0.78 * rv_sum).max(r_min + 0.08), 0.0132);
    }
    if za == 1 && zb == 1 {
        let r_min = 0.95_f64.max(1.38 * rc_sum).max(0.78 * rv_sum);
        return (r_min, (0.86 * rv_sum).max(r_min + 0.05), 0.0132);
    }
    let r_min = 0.95_f64.max(1.36 * rc_sum).max(0.72 * rv_sum);
    (r_min, (0.86 * rv_sum).max(r_min + 0.05), 0.0132)
}

#[cfg(test)]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_class_params(
    za: i32,
    qa: f64,
    zb: i32,
    qb: f64,
    rca: f64,
    rcb: f64,
    rva: f64,
    rvb: f64,
) -> (f64, f64, f64) {
    pair_class_params_topo(
        za,
        qa,
        za == 6 && qa <= 0.14,
        za != 1 && qa >= 0.45,
        zb,
        qb,
        zb == 6 && qb <= 0.14,
        zb != 1 && qb >= 0.45,
        rca,
        rcb,
        rva,
        rvb,
    )
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if !m.is_finite() || m == 0.0 {
        return m;
    }
    let x = a[0] / m;
    let y = a[1] / m;
    let z = a[2] / m;
    m * (x * x + y * y + z * z).sqrt()
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn point_to_segment_dist(pt: [f64; 3], seg_a: [f64; 3], seg_b: [f64; 3]) -> f64 {
    let ab = [seg_b[0] - seg_a[0], seg_b[1] - seg_a[1], seg_b[2] - seg_a[2]];
    let ab2 = dot3(ab, ab);
    if ab2 < 1e-12 {
        return dist3(pt, seg_a);
    }
    let ap = [pt[0] - seg_a[0], pt[1] - seg_a[1], pt[2] - seg_a[2]];
    let t = (dot3(ap, ab) / ab2).clamp(0.0, 1.0);
    let closest = [seg_a[0] + t * ab[0], seg_a[1] + t * ab[1], seg_a[2] + t * ab[2]];
    dist3(pt, closest)
}

fn corridor_penalty(coords: &[[f64; 3]], segments: &[([f64; 3], [f64; 3])], radius: f64) -> f64 {
    if segments.is_empty() || radius <= 0.0 {
        return 0.0;
    }
    let mut pen = 0.0;
    for &(a, b) in segments {
        for &pt in coords {
            let d = point_to_segment_dist(pt, a, b);
            if d < radius {
                let ov = radius - d;
                pen += 12.0 * ov * ov;
            }
        }
    }
    pen
}

fn outer_wall_penalty(coords: &[[f64; 3]], solute_pos: &[[f64; 3]], max_shell_radius: f64) -> f64 {
    if solute_pos.is_empty() || max_shell_radius <= 0.0 {
        return 0.0;
    }
    let mut pen = 0.0;
    for &pt in coords {
        let mut d_min = f64::INFINITY;
        for &sp in solute_pos {
            let d = dist3(pt, sp);
            if d < d_min {
                d_min = d;
            }
        }
        if d_min > max_shell_radius {
            let ex = d_min - max_shell_radius;
            pen += 3.0 * ex * ex;
        }
    }
    pen
}

/// Zero-dependency SplitMix64 generator used to expand 64-bit seeds into Xoshiro256++ state.
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(PTMC_CHAIN_SEED_STRIDE);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

/// Zero-dependency deterministic Xoshiro256++ PRNG for parallel PT-MC chains.
struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }

    #[inline]
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn rodrigues_rotation(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if norm < 1e-12 || angle.abs() < 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let ux = axis[0] / norm;
    let uy = axis[1] / norm;
    let uz = axis[2] / norm;
    let c = angle.cos();
    let s = angle.sin();
    let omc = 1.0 - c;
    [
        [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
        [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
        [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
    ]
}

/// Evaluate STO-4G overlap S_ab & electron-electron damping v_ee.
#[inline]
pub fn eval_spline(r_a: f64, exp_a: f64, exp_b: f64) -> (f64, f64) {
    let r_bohr = (r_a * ANGSTROM_TO_BOHR).max(0.05);
    let zeta = (exp_a * exp_b).max(0.25).sqrt();
    let x = (zeta * r_bohr).clamp(0.01, 25.0);
    let emx = (-x).exp();
    let s_ab = (1.0 + x + x * x / 3.0) * emx;
    let v_ee = 1.0 - (1.0 + 0.625 * x + 0.1875 * x * x) * emx;
    (v_ee, s_ab)
}

/// Generate `n_rot` quasi-uniform 3x3 rotation matrices on SO(3) via Hopf fibration.
pub fn hopf_rotations(n_rot: usize) -> Vec<[[f64; 3]; 3]> {
    let n = n_rot.max(8);
    let n_psi = (((n as f64).cbrt() * 1.35).round() as usize).max(4);
    let n_s2 = ((n as f64) / (n_psi as f64)).ceil().max(4.0) as usize;
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut mats = Vec::with_capacity(n);

    for i in 0..n_s2 {
        let cos_t = (1.0 - 2.0 * (i as f64 + 0.5) / (n_s2 as f64)).clamp(-1.0, 1.0);
        let theta = cos_t.acos();
        let phi = (golden * (i as f64)) % (2.0 * std::f64::consts::PI);
        let ht = 0.5 * theta;
        let st = ht.sin();
        let ct = ht.cos();
        for j in 0..n_psi {
            if mats.len() >= n {
                break;
            }
            let psi = 2.0 * std::f64::consts::PI * (j as f64 + 0.5) / (n_psi as f64);
            let w = ct * (0.5 * psi).cos();
            let x = st * (phi + 0.5 * psi).cos();
            let y = st * (phi + 0.5 * psi).sin();
            let z = ct * (0.5 * psi).sin();
            mats.push([
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            ]);
        }
    }
    mats
}

fn rotate_translate(base: &[[f64; 3]], r: &[[f64; 3]; 3], t: [f64; 3]) -> Vec<[f64; 3]> {
    base.iter()
        .map(|p| {
            [
                dot3(r[0], *p) + t[0],
                dot3(r[1], *p) + t[1],
                dot3(r[2], *p) + t[2],
            ]
        })
        .collect()
}

/// Borrowed rigid fragment view used for Stage 1b-Fast pair interaction scoring.
#[derive(Debug, Clone, Copy)]
pub struct RigidFragment<'a> {
    pub pos: &'a [[f64; 3]],
    pub z: &'a [i32],
    pub q: &'a [f64],
    pub c6: &'a [f64],
    pub exp: &'a [f64],
}

type BeamEntry = (f64, Vec<Vec<[f64; 3]>>);

#[inline]
fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn mean_pos(coords: &[[f64; 3]]) -> [f64; 3] {
    if coords.is_empty() {
        return [0.0; 3];
    }
    let mut sum = [0.0; 3];
    for p in coords {
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    let inv = 1.0 / (coords.len() as f64);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn cluster_coms(placed: &[Vec<[f64; 3]>]) -> Vec<[f64; 3]> {
    placed.iter().map(|m| mean_pos(m)).collect()
}

#[inline]
fn octant_index(pt: [f64; 3], center: [f64; 3]) -> usize {
    let ox = usize::from(pt[0] >= center[0]);
    let oy = usize::from(pt[1] >= center[1]);
    let oz = usize::from(pt[2] >= center[2]);
    ox | (oy << 1) | (oz << 2)
}

/// L2-normalized 8-octant occupancy signature relative to the solute center of mass.
pub fn quadrant_signature(sol_com: [f64; 3], coms: &[[f64; 3]]) -> [f64; 8] {
    let mut sig = [0.0_f64; 8];
    for &c in coms {
        sig[octant_index(c, sol_com)] += 1.0;
    }
    let norm = sig.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for v in &mut sig {
            *v /= norm;
        }
    }
    sig
}

#[inline]
fn quadrant_cosine(a: &[f64; 8], b: &[f64; 8]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Exact O(k^3) Hungarian (Kuhn-Munkres) minimum-weight bipartite assignment on a square cost matrix.
fn hungarian_min_cost(cost: &[Vec<f64>]) -> f64 {
    let n = cost.len();
    if n == 0 {
        return 0.0;
    }
    if cost
        .iter()
        .any(|row| row.len() != n || row.iter().any(|v| !v.is_finite()))
    {
        return f64::INFINITY;
    }
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if j1 == 0 || !delta.is_finite() {
                return f64::INFINITY;
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut total = 0.0;
    for j in 1..=n {
        if p[j] > 0 {
            total += cost[p[j] - 1][j - 1];
        }
    }
    total
}

/// Permutation-invariant RMSD (Angstrom) between two sets of solvent centers of mass.
pub fn cluster_com_rmsd(coms_a: &[[f64; 3]], coms_b: &[[f64; 3]]) -> f64 {
    let k = coms_a.len();
    if k != coms_b.len() {
        return f64::INFINITY;
    }
    if k == 0 {
        return 0.0;
    }
    if k == 1 {
        return dist3(coms_a[0], coms_b[0]);
    }
    let cost: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| dist2(coms_a[i], coms_b[j])).collect())
        .collect();
    (hungarian_min_cost(&cost) / (k as f64)).max(0.0).sqrt()
}

/// Decomposed rigid pair energy `(e_vdw, e_pol)` in eV where `e_vdw = e_pauli + e_wall + e_disp`
/// and `e_pol = e_coul` (with `rigid_pair_energy = e_vdw + e_pol`).
pub fn rigid_pair_energy_decomposed(
    a: &RigidFragment<'_>,
    b: &RigidFragment<'_>,
    eps_out: f64,
) -> (f64, f64) {
    if !eps_out.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let eps_safe = eps_out.max(1.0);
    let mut e_vdw = 0.0;
    let mut e_pol = 0.0;
    let mut max_clash = 0.0_f64;
    let a_has_cand_c = a
        .z
        .iter()
        .zip(a.q.iter())
        .any(|(&zi, &qi)| zi == 6 && qi <= 0.14);
    let b_has_cand_c = b
        .z
        .iter()
        .zip(b.q.iter())
        .any(|(&zi, &qi)| zi == 6 && qi <= 0.14);
    let (a_pi_c, a_cat) = if a_has_cand_c || b_has_cand_c {
        compute_pi_and_cation_topology(a.z, a.pos, a.q)
    } else {
        (Vec::new(), Vec::new())
    };
    let (b_pi_c, b_cat) = if a_has_cand_c || b_has_cand_c {
        compute_pi_and_cation_topology(b.z, b.pos, b.q)
    } else {
        (Vec::new(), Vec::new())
    };
    let has_topo = !a_pi_c.is_empty() && !b_pi_c.is_empty();
    for (ib, &pb) in b.pos.iter().enumerate() {
        let zb = b.z[ib];
        let qb = b.q[ib];
        let rcb = covalent_radius(zb);
        let rvb = vdw_radius(zb);
        let b_is_pi = has_topo && b_pi_c[ib];
        let b_is_cat = has_topo && b_cat[ib];
        for (ia, &pa) in a.pos.iter().enumerate() {
            let r = dist3(pb, pa);
            if !r.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            if r < 0.95 {
                let clash = 1e4 + 500.0 / r.max(0.05);
                if clash > max_clash {
                    max_clash = clash;
                }
                continue;
            }
            let za = a.z[ia];
            let qa = a.q[ia];
            let rca = covalent_radius(za);
            let rva = vdw_radius(za);
            let (r_min, r_eq, eps_rep) = pair_class_params_topo(
                za,
                qa,
                has_topo && a_pi_c[ia],
                has_topo && a_cat[ia],
                zb,
                qb,
                b_is_pi,
                b_is_cat,
                rca,
                rcb,
                rva,
                rvb,
            );
            if r < r_min {
                let def = (r_min - r) / r_min.max(0.4);
                let clash = 2e3 + 500.0 * def * def;
                if clash > max_clash {
                    max_clash = clash;
                }
                continue;
            }
            if max_clash > 0.0 {
                continue;
            }
            let r_bohr = (r * ANGSTROM_TO_BOHR).max(0.25);
            let (v_ee, s_ab) = eval_spline(r, b.exp[ib], a.exp[ia]);
            let e_pauli = HARTREE_TO_EV * 1.15 * (s_ab * s_ab) / r_bohr;
            let e_wall = eps_rep * (-VDW_REP_BETA * (r / r_eq - 1.0).clamp(-0.6, 4.0)).exp();
            let c6_ij = (b.c6[ib].max(0.5) * a.c6[ia].max(0.5)).sqrt();
            let r0 = (rvb + rva) * VDW_BJ_FACTOR * ANGSTROM_TO_BOHR;
            let e_disp = -HARTREE_TO_EV * c6_ij / (r_bohr.powi(6) + r0.powi(6));
            let sig = 1.0 / (1.0 + (-EPS_SCREEN_SLOPE * (r - EPS_SCREEN_R0)).exp());
            let inv_eps = (1.0 - sig) + sig / eps_safe;
            let e_coul = COULOMB_EV_A * qb * qa * v_ee * inv_eps / r.max(0.3);
            e_vdw += e_pauli + e_wall + e_disp;
            e_pol += e_coul;
        }
    }
    if max_clash > 0.0 {
        return (max_clash, 0.0);
    }
    (e_vdw, e_pol)
}

pub fn rigid_pair_energy(a: &RigidFragment<'_>, b: &RigidFragment<'_>, eps_out: f64) -> f64 {
    let (e_vdw, e_pol) = rigid_pair_energy_decomposed(a, b, eps_out);
    e_vdw + e_pol
}

/// Stage 1b-Full all-element induced-dipole energy matching Python `_compute_all_element_induction`.
pub fn compute_induction_ev(
    pos: &[[f64; 3]],
    q: &[f64],
    alpha0: &[f64],
    fragment_ids: &[i32],
) -> f64 {
    let n = pos.len();
    if n <= 1 || q.len() != n || alpha0.len() != n || fragment_ids.len() != n {
        return 0.0;
    }
    let mut sum_alpha_e2 = 0.0;
    for i in 0..n {
        let fi = fragment_ids[i];
        let pi = pos[i];
        let mut ex = 0.0;
        let mut ey = 0.0;
        let mut ez = 0.0;
        for j in 0..n {
            if fragment_ids[j] == fi {
                continue;
            }
            let dx = pi[0] - pos[j][0];
            let dy = pi[1] - pos[j][1];
            let dz = pi[2] - pos[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let r_damp3 = (r2 + 1.2).powf(1.5);
            let w = q[j] / r_damp3;
            ex += w * dx;
            ey += w * dy;
            ez += w * dz;
        }
        let e2 = ex * ex + ey * ey + ez * ez;
        let alpha_a3 = alpha0[i].clamp(0.5, 100.0) * BOHR3_TO_A3;
        sum_alpha_e2 += alpha_a3 * e2;
    }
    let mut unique_frags: Vec<i32> = fragment_ids.to_vec();
    unique_frags.sort_unstable();
    unique_frags.dedup();
    let cap = -15.0 * (unique_frags.len().saturating_sub(1).max(1) as f64);
    let e_ind = -0.5 * COULOMB_EV_A * sum_alpha_e2;
    e_ind.clamp(cap, 0.0)
}

/// Zero-allocation mutual induced-dipole energy between a solute and one candidate solvent molecule.
fn pair_induction_ev(
    sol_pos: &[[f64; 3]],
    sol_q: &[f64],
    sol_a0: &[f64],
    sv_pos: &[[f64; 3]],
    sv_q: &[f64],
    sv_a0: &[f64],
) -> f64 {
    let mut sum_alpha_e2 = 0.0_f64;
    for (i, &pi) in sol_pos.iter().enumerate() {
        let mut ex = 0.0_f64;
        let mut ey = 0.0_f64;
        let mut ez = 0.0_f64;
        for (j, &pj) in sv_pos.iter().enumerate() {
            let dx = pi[0] - pj[0];
            let dy = pi[1] - pj[1];
            let dz = pi[2] - pj[2];
            let w = sv_q[j] / (dx * dx + dy * dy + dz * dz + 1.2).powf(1.5);
            ex += w * dx;
            ey += w * dy;
            ez += w * dz;
        }
        let alpha_a3 = sol_a0[i].clamp(0.5, 100.0) * BOHR3_TO_A3;
        sum_alpha_e2 += alpha_a3 * (ex * ex + ey * ey + ez * ez);
    }
    for (j, &pj) in sv_pos.iter().enumerate() {
        let mut ex = 0.0_f64;
        let mut ey = 0.0_f64;
        let mut ez = 0.0_f64;
        for (i, &pi) in sol_pos.iter().enumerate() {
            let dx = pj[0] - pi[0];
            let dy = pj[1] - pi[1];
            let dz = pj[2] - pi[2];
            let w = sol_q[i] / (dx * dx + dy * dy + dz * dz + 1.2).powf(1.5);
            ex += w * dx;
            ey += w * dy;
            ez += w * dz;
        }
        let alpha_a3 = sv_a0[j].clamp(0.5, 100.0) * BOHR3_TO_A3;
        sum_alpha_e2 += alpha_a3 * (ex * ex + ey * ey + ez * ez);
    }
    (-0.5 * COULOMB_EV_A * sum_alpha_e2).clamp(-15.0, 0.0)
}

fn min_solute_solvent_vdw_clearance(
    solute_z: &[i32],
    solute_pos: &[[f64; 3]],
    solv_z: &[i32],
    solv_coords: &[[f64; 3]],
) -> f64 {
    let mut min_clear = f64::INFINITY;
    for (ib, &pb) in solv_coords.iter().enumerate() {
        let rvb = vdw_radius(solv_z[ib]);
        for (ia, &pa) in solute_pos.iter().enumerate() {
            let c = dist3(pb, pa) - vdw_radius(solute_z[ia]) - rvb;
            if c < min_clear {
                min_clear = c;
            }
        }
    }
    min_clear
}

fn fibonacci_unit_sphere(n_pts: usize) -> Vec<[f64; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut unit_pts = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / (n_pts as f64);
        let r_xy = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * (i as f64);
        unit_pts.push([theta.cos() * r_xy, y, theta.sin() * r_xy]);
    }
    unit_pts
}

fn select_diverse_basins(basins: &[[f64; 3]], sol_com: [f64; 3], limit: usize) -> Vec<[f64; 3]> {
    if basins.len() <= limit {
        return basins.to_vec();
    }
    let mut chosen_idx = Vec::with_capacity(limit);
    let mut used = vec![false; basins.len()];
    let mut octant_seen = [false; 8];

    // Pass 1: guarantee at least one lowest-energy basin per accessible octant
    for (i, &pt) in basins.iter().enumerate() {
        if chosen_idx.len() >= limit {
            break;
        }
        let oct = octant_index(pt, sol_com);
        if !octant_seen[oct] {
            octant_seen[oct] = true;
            used[i] = true;
            chosen_idx.push(i);
        }
    }
    // Pass 2: fill remaining budget in original priority order
    for (i, &is_used) in used.iter().enumerate() {
        if chosen_idx.len() >= limit {
            break;
        }
        if !is_used {
            chosen_idx.push(i);
        }
    }
    chosen_idx.into_iter().map(|i| basins[i]).collect()
}

#[derive(Debug, Clone)]
struct ScoredCluster {
    rank_e: f64,
    raw_e: f64,
    placed: Vec<Vec<[f64; 3]>>,
}

fn dedupe_scored_clusters(mut entries: Vec<ScoredCluster>, rmsd_tol: f64) -> Vec<ScoredCluster> {
    entries.sort_by(|a, b| a.rank_e.total_cmp(&b.rank_e));
    let mut kept: Vec<ScoredCluster> = Vec::new();
    let mut kept_coms: Vec<Vec<[f64; 3]>> = Vec::new();

    for entry in entries {
        let coms = cluster_coms(&entry.placed);
        let is_dup = kept_coms
            .iter()
            .any(|kc| cluster_com_rmsd(&coms, kc) < rmsd_tol);
        if !is_dup {
            kept_coms.push(coms);
            kept.push(entry);
        }
    }
    kept
}

fn select_diverse_scored_clusters(
    mut deduped: Vec<ScoredCluster>,
    sol_com: [f64; 3],
    beam_width: usize,
    keep_energy_first: usize,
) -> Vec<ScoredCluster> {
    if deduped.is_empty() {
        return deduped;
    }
    // Never retain severely clashed clusters alongside clash-free clusters.
    if deduped
        .iter()
        .any(|c| c.raw_e < CLASH_ENERGY_THRESHOLD_EV && c.rank_e < CLASH_ENERGY_THRESHOLD_EV)
    {
        deduped.retain(|c| {
            c.raw_e < CLASH_ENERGY_THRESHOLD_EV && c.rank_e < CLASH_ENERGY_THRESHOLD_EV
        });
    }
    deduped.sort_by(|a, b| a.rank_e.total_cmp(&b.rank_e));
    let target = beam_width.min(deduped.len());
    let e_min = deduped[0].rank_e;

    let all_coms: Vec<Vec<[f64; 3]>> = deduped.iter().map(|c| cluster_coms(&c.placed)).collect();
    let all_sigs: Vec<[f64; 8]> = all_coms
        .iter()
        .map(|c| quadrant_signature(sol_com, c))
        .collect();

    let mut chosen: Vec<usize> = Vec::with_capacity(target);
    let mut used = vec![false; deduped.len()];
    let n_seed = keep_energy_first.max(1).min(target);
    for (i, flag) in used.iter_mut().enumerate().take(n_seed) {
        chosen.push(i);
        *flag = true;
    }

    while chosen.len() < target {
        let mut best_idx = None;
        let mut best_obj = f64::NEG_INFINITY;
        for i in 0..deduped.len() {
            if used[i] {
                continue;
            }
            let max_cos = chosen
                .iter()
                .map(|&ci| quadrant_cosine(&all_sigs[i], &all_sigs[ci]))
                .fold(0.0_f64, f64::max);
            let min_rmsd = chosen
                .iter()
                .map(|&ci| cluster_com_rmsd(&all_coms[i], &all_coms[ci]))
                .fold(f64::INFINITY, f64::min);
            let div_score = (1.0 - max_cos) + 0.35 * (min_rmsd / 3.0).clamp(0.0, 1.0);
            // Energy penalty calibrated in kcal/mol: gentle within 25 kcal/mol rigid unrelaxed
            // spread so alternative octants survive, steep above 25 kcal/mol so corridor-violating
            // or high-Pauli clusters never displace clean physical clusters.
            let rel_kcal = (deduped[i].rank_e - e_min).max(0.0) * EV_TO_KCAL_MOL;
            let energy_pen = if rel_kcal <= 25.0 {
                0.03 * rel_kcal
            } else {
                0.75 + 0.12 * (rel_kcal - 25.0)
            };
            let obj = div_score - energy_pen;
            if obj > best_obj {
                best_obj = obj;
                best_idx = Some(i);
            }
        }
        match best_idx {
            Some(idx) => {
                used[idx] = true;
                chosen.push(idx);
            }
            None => break,
        }
    }

    let mut slots: Vec<Option<ScoredCluster>> = deduped.into_iter().map(Some).collect();
    chosen
        .into_iter()
        .filter_map(|idx| slots[idx].take())
        .collect()
}

fn dedupe_beam_entries(entries: Vec<BeamEntry>, rmsd_tol: f64) -> Vec<BeamEntry> {
    let scored: Vec<ScoredCluster> = entries
        .into_iter()
        .map(|(e, placed)| ScoredCluster {
            rank_e: e,
            raw_e: e,
            placed,
        })
        .collect();
    dedupe_scored_clusters(scored, rmsd_tol)
        .into_iter()
        .map(|c| (c.raw_e, c.placed))
        .collect()
}

fn select_diverse_beam(
    deduped: Vec<BeamEntry>,
    sol_com: [f64; 3],
    beam_width: usize,
    keep_energy_first: usize,
) -> Vec<BeamEntry> {
    let scored: Vec<ScoredCluster> = deduped
        .into_iter()
        .map(|(e, placed)| ScoredCluster {
            rank_e: e,
            raw_e: e,
            placed,
        })
        .collect();
    select_diverse_scored_clusters(scored, sol_com, beam_width, keep_energy_first)
        .into_iter()
        .map(|c| (c.raw_e, c.placed))
        .collect()
}

/// Anchor a point at exact minimum distance `r_clear` outside the solute convex hull along `dir`.
fn ray_surface_point(solute_pos: &[[f64; 3]], dir: [f64; 3], r_clear: f64) -> [f64; 3] {
    let mut best_atom = solute_pos[0];
    let mut best_proj = f64::NEG_INFINITY;
    for &p in solute_pos {
        let proj = dot3(p, dir);
        if proj > best_proj {
            best_proj = proj;
            best_atom = p;
        }
    }
    [
        best_atom[0] + r_clear * dir[0],
        best_atom[1] + r_clear * dir[1],
        best_atom[2] + r_clear * dir[2],
    ]
}

const TARGET_FOCUS_FREE_RADIUS_A: f64 = 3.2;
const TARGET_FOCUS_SLOPE_EV_A: f64 = 0.12;

#[inline]
fn focus_center(solute_pos: &[[f64; 3]], target_indices: &[usize], fallback: [f64; 3]) -> [f64; 3] {
    let mut sum = [0.0_f64; 3];
    let mut cnt = 0usize;
    for &idx in target_indices {
        if let Some(p) = solute_pos.get(idx) {
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
            cnt += 1;
        }
    }
    if cnt == 0 {
        fallback
    } else {
        let inv = 1.0 / (cnt as f64);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    }
}

#[inline]
fn min_dist_to_targets(pt: [f64; 3], solute_pos: &[[f64; 3]], target_indices: &[usize]) -> f64 {
    let mut best = f64::INFINITY;
    for &idx in target_indices {
        if let Some(&tp) = solute_pos.get(idx) {
            let d = dist3(pt, tp);
            if d < best {
                best = d;
            }
        }
    }
    best
}

/// Bulky-solvent COM free-radius offset (0.0 A for water, scales smoothly for DMSO/THF/toluene).
#[inline]
fn bulky_solvent_com_pad(mol: &[[f64; 3]], com: [f64; 3]) -> f64 {
    let mut r_max = 0.0_f64;
    for &p in mol {
        let d = dist3(p, com);
        if d > r_max {
            r_max = d;
        }
    }
    (r_max - 1.0).max(0.0) * 0.70
}

/// Smooth soft-focus preference for reaction-site `target_indices` during Stage 1-2 rigid search.
/// Zero penalty within `3.2 A + bulky_pad` of any target atom (unperturbed first-shell physics);
/// gentle linear slope (`0.12 eV/A`) outside so solvents concentrate around the reaction site
/// while bulky solvents directly coordinated via terminal donor atoms are not over-penalized.
#[inline]
fn target_focus_penalty(mol: &[[f64; 3]], solute_pos: &[[f64; 3]], target_indices: &[usize]) -> f64 {
    if target_indices.is_empty() || mol.is_empty() {
        return 0.0;
    }
    let com = mean_pos(mol);
    let d_tc = min_dist_to_targets(com, solute_pos, target_indices);
    if !d_tc.is_finite() {
        return 0.0;
    }
    let r_free = TARGET_FOCUS_FREE_RADIUS_A + bulky_solvent_com_pad(mol, com);
    TARGET_FOCUS_SLOPE_EV_A * (d_tc - r_free).max(0.0)
}

const ION_FIRST_SLOPE_EV_A: f64 = 0.45;
const ION_SHELL_EXTRA_A: f64 = 2.15;
const ION_FREE_EXTRA_A: f64 = 1.85;

#[inline]
fn ion_quota_per_site(n_ions: usize, n_solv: usize, is_bare_multivalent_metal: bool) -> usize {
    if n_ions == 0 || n_solv == 0 {
        return 0;
    }
    let base = if n_ions == 1 {
        if is_bare_multivalent_metal {
            6
        } else {
            4
        }
    } else {
        3
    };
    base.min(n_solv)
}

#[inline]
fn balanced_site_quota(
    rank: usize,
    n_ions: usize,
    n_solv: usize,
    is_bare_multivalent_metal: bool,
) -> usize {
    if n_ions == 0 || n_solv == 0 {
        return 0;
    }
    let total_slots =
        n_solv.min(n_ions * ion_quota_per_site(n_ions, n_solv, is_bare_multivalent_metal));
    let base = total_slots / n_ions;
    let rem = total_slots % n_ions;
    base + usize::from(rank < rem)
}

#[inline]
fn ion_shell_free_extra_a(z_i: i32) -> (f64, f64) {
    if is_metal_z(z_i) {
        (1.25, 1.05)
    } else {
        (ION_SHELL_EXTRA_A, ION_FREE_EXTRA_A)
    }
}

/// Greedy-step ion-first allocation penalty with balanced round-robin multi-ion quotas:
/// prioritizes filling the first solvation shell of detached/leaving ionic anchors evenly
/// (breaking ties by priority order) before allocating remaining solvents.
fn ion_first_step_penalty(
    mol: &[[f64; 3]],
    placed: &[Vec<[f64; 3]>],
    solute_pos: &[[f64; 3]],
    solute_z: &[i32],
    ion_indices: &[usize],
    n_solv: usize,
) -> f64 {
    if ion_indices.is_empty() || mol.is_empty() {
        return 0.0;
    }
    let valid_ions: Vec<usize> = ion_indices
        .iter()
        .copied()
        .filter(|&idx| idx < solute_pos.len() && idx < solute_z.len())
        .collect();
    if valid_ions.is_empty() {
        return 0.0;
    }
    let bare_metal_single = valid_ions.len() == 1
        && solute_z.len() == 1
        && is_metal_z(solute_z[valid_ions[0]])
        && solute_z[valid_ions[0]] != 3;
    let com = mean_pos(mol);
    let bulky_pad = bulky_solvent_com_pad(mol, com);
    let mut priority_ion: Option<(usize, usize)> = None;
    for (rank, &idx) in valid_ions.iter().enumerate() {
        let quota = balanced_site_quota(rank, valid_ions.len(), n_solv, bare_metal_single);
        if quota == 0 {
            continue;
        }
        let (shell_extra, _) = ion_shell_free_extra_a(solute_z[idx]);
        let r_shell = vdw_radius(solute_z[idx]) + shell_extra + bulky_pad;
        let n_coord = placed
            .iter()
            .filter(|m| dist3(mean_pos(m), solute_pos[idx]) <= r_shell)
            .count();
        if n_coord < quota {
            match priority_ion {
                None => priority_ion = Some((n_coord, idx)),
                Some((best_c, _)) if n_coord < best_c => priority_ion = Some((n_coord, idx)),
                _ => {}
            }
        }
    }
    let Some((_, p_idx)) = priority_ion else {
        return 0.0;
    };
    let d_ion = dist3(com, solute_pos[p_idx]);
    let (_, free_extra) = ion_shell_free_extra_a(solute_z[p_idx]);
    let r_free = vdw_radius(solute_z[p_idx]) + free_extra + bulky_pad;
    if d_ion <= r_free {
        0.0
    } else {
        ION_FIRST_SLOPE_EV_A * (d_ion - r_free)
    }
}

/// Cluster-level ion-shell deficit penalty (exact for PT-MC detailed balance and 6-DOF polish):
/// zero penalty once each priority ion holds its balanced first-shell quota; penalizes only if an ion
/// drops below its target first-shell count so solvents relax freely around the ion without ejecting.
fn ion_cluster_deficit_penalty(
    mols: &[Vec<[f64; 3]>],
    override_mol: Option<(usize, &[[f64; 3]])>,
    solute_pos: &[[f64; 3]],
    solute_z: &[i32],
    ion_indices: &[usize],
) -> f64 {
    if ion_indices.is_empty() || mols.is_empty() {
        return 0.0;
    }
    let valid_ions: Vec<usize> = ion_indices
        .iter()
        .copied()
        .filter(|&idx| idx < solute_pos.len() && idx < solute_z.len())
        .collect();
    if valid_ions.is_empty() {
        return 0.0;
    }
    let bare_metal_single = valid_ions.len() == 1
        && solute_z.len() == 1
        && is_metal_z(solute_z[valid_ions[0]])
        && solute_z[valid_ions[0]] != 3;
    let n_solv = mols.len();
    let coms_and_pads: Vec<([f64; 3], f64)> = mols
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let slice: &[[f64; 3]] = match override_mol {
                Some((r_idx, r_mol)) if i == r_idx => r_mol,
                _ => m.as_slice(),
            };
            let c = mean_pos(slice);
            (c, bulky_solvent_com_pad(slice, c))
        })
        .collect();
    let mut pen = 0.0;
    for (rank, &idx) in valid_ions.iter().enumerate() {
        let need = balanced_site_quota(rank, valid_ions.len(), n_solv, bare_metal_single);
        if need == 0 {
            continue;
        }
        let (_, free_extra) = ion_shell_free_extra_a(solute_z[idx]);
        let r_base = vdw_radius(solute_z[idx]) + free_extra;
        let mut excesses: Vec<f64> = coms_and_pads
            .iter()
            .map(|&(c, pad)| (dist3(c, solute_pos[idx]) - (r_base + pad)).max(0.0))
            .collect();
        excesses.sort_by(|a, b| a.total_cmp(b));
        let slope = if is_metal_z(solute_z[idx]) {
            0.95
        } else {
            ION_FIRST_SLOPE_EV_A
        };
        for &ex in excesses.iter().take(need) {
            if ex > 0.0 {
                pen += slope * ex;
            }
        }
    }
    pen
}

/// Soft repulsive exclusion penalty pushing placed solvents away from `exclude_indices`
/// (`exclude_atom_maps` spectator regions).
fn exclude_atom_penalty(
    mol: &[[f64; 3]],
    solute_pos: &[[f64; 3]],
    solute_z: &[i32],
    exclude_indices: &[usize],
) -> f64 {
    if exclude_indices.is_empty() || mol.is_empty() {
        return 0.0;
    }
    let com = mean_pos(mol);
    let bulky_pad = bulky_solvent_com_pad(mol, com);
    let mut pen = 0.0;
    for &idx in exclude_indices {
        if idx >= solute_pos.len() || idx >= solute_z.len() {
            continue;
        }
        let r_excl = vdw_radius(solute_z[idx]) + 2.35 + 0.5 * bulky_pad;
        let d = dist3(com, solute_pos[idx]);
        if d < r_excl {
            let ov = (r_excl - d) / 1.25;
            pen += 1.60 * ov * ov;
        }
    }
    pen
}

/// Step-level explicit per-site quota penalty (`(atom_idx, min_count)`).
fn site_quota_step_penalty(
    mol: &[[f64; 3]],
    placed: &[Vec<[f64; 3]>],
    solute_pos: &[[f64; 3]],
    solute_z: &[i32],
    site_quotas: &[(usize, usize)],
    n_solv: usize,
) -> f64 {
    if site_quotas.is_empty() || mol.is_empty() || placed.len() >= n_solv {
        return 0.0;
    }
    let com = mean_pos(mol);
    let bulky_pad = bulky_solvent_com_pad(mol, com);
    let mut best_site: Option<(usize, usize, usize)> = None; // (n_coord, deficit, atom_idx)
    for &(idx, quota_raw) in site_quotas {
        if idx >= solute_pos.len() || idx >= solute_z.len() || quota_raw == 0 {
            continue;
        }
        let quota = quota_raw.min(n_solv);
        let r_shell = vdw_radius(solute_z[idx]) + ION_SHELL_EXTRA_A + bulky_pad;
        let n_coord = placed
            .iter()
            .filter(|m| dist3(mean_pos(m), solute_pos[idx]) <= r_shell)
            .count();
        if n_coord < quota {
            let deficit = quota - n_coord;
            let take = match best_site {
                None => true,
                Some((bc, bd, _)) => n_coord < bc || (n_coord == bc && deficit > bd),
            };
            if take {
                best_site = Some((n_coord, deficit, idx));
            }
        }
    }
    let Some((_, _, p_idx)) = best_site else {
        return 0.0;
    };
    let d_site = dist3(com, solute_pos[p_idx]);
    let r_free = vdw_radius(solute_z[p_idx]) + ION_FREE_EXTRA_A + bulky_pad;
    if d_site <= r_free {
        0.0
    } else {
        ION_FIRST_SLOPE_EV_A * (d_site - r_free)
    }
}

/// Cluster-level explicit per-site quota deficit penalty.
fn site_quota_deficit_penalty(
    mols: &[Vec<[f64; 3]>],
    override_mol: Option<(usize, &[[f64; 3]])>,
    solute_pos: &[[f64; 3]],
    solute_z: &[i32],
    site_quotas: &[(usize, usize)],
) -> f64 {
    if site_quotas.is_empty() || mols.is_empty() {
        return 0.0;
    }
    let n_solv = mols.len();
    let coms_and_pads: Vec<([f64; 3], f64)> = mols
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let slice: &[[f64; 3]] = match override_mol {
                Some((r_idx, r_mol)) if i == r_idx => r_mol,
                _ => m.as_slice(),
            };
            let c = mean_pos(slice);
            (c, bulky_solvent_com_pad(slice, c))
        })
        .collect();
    let mut pen = 0.0;
    for &(idx, quota_raw) in site_quotas {
        if idx >= solute_pos.len() || idx >= solute_z.len() || quota_raw == 0 {
            continue;
        }
        let need = quota_raw.min(n_solv);
        let r_base = vdw_radius(solute_z[idx]) + ION_FREE_EXTRA_A;
        let mut excesses: Vec<f64> = coms_and_pads
            .iter()
            .map(|&(c, pad)| (dist3(c, solute_pos[idx]) - (r_base + pad)).max(0.0))
            .collect();
        excesses.sort_by(|a, b| a.total_cmp(b));
        for &ex in excesses.iter().take(need) {
            if ex > 0.0 {
                pen += ION_FIRST_SLOPE_EV_A * ex;
            }
        }
    }
    pen
}

/// Extract up to `max_basins` 6-channel He/Kr probe basins around solute (honoring corridor capsules).
#[allow(clippy::too_many_arguments)]
pub fn extract_six_channel_basins(
    z: &[i32],
    pos: &[[f64; 3]],
    q: &[f64],
    c6: &[f64],
    pauli_exp: &[f64],
    max_shell_radius: f64,
    max_basins: usize,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
) -> Vec<[f64; 3]> {
    extract_six_channel_basins_with_targets(
        z,
        pos,
        q,
        c6,
        pauli_exp,
        max_shell_radius,
        max_basins,
        corridor_segments,
        corridor_radius,
        &[],
    )
}

/// Extract up to `max_basins` 6-channel He/Kr probe basins around solute, prioritizing `target_indices`.
#[allow(clippy::too_many_arguments)]
pub fn extract_six_channel_basins_with_targets(
    z: &[i32],
    pos: &[[f64; 3]],
    q: &[f64],
    c6: &[f64],
    pauli_exp: &[f64],
    max_shell_radius: f64,
    max_basins: usize,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    target_indices: &[usize],
) -> Vec<[f64; 3]> {
    extract_six_channel_basins_with_focus(
        z,
        pos,
        q,
        c6,
        pauli_exp,
        max_shell_radius,
        max_basins,
        corridor_segments,
        corridor_radius,
        target_indices,
        &[],
    )
}

/// Extract up to `max_basins` 6-channel He/Kr probe basins around solute, prioritizing
/// detached/leaving `ion_indices` first-shell sites and user `target_indices`.
#[allow(clippy::too_many_arguments)]
pub fn extract_six_channel_basins_with_focus(
    z: &[i32],
    pos: &[[f64; 3]],
    q: &[f64],
    c6: &[f64],
    pauli_exp: &[f64],
    max_shell_radius: f64,
    max_basins: usize,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    target_indices: &[usize],
    ion_indices: &[usize],
) -> Vec<[f64; 3]> {
    let sol_com = mean_pos(pos);
    let valid_ions: Vec<usize> = ion_indices
        .iter()
        .copied()
        .filter(|&i| i < pos.len())
        .collect();
    let valid_targets: Vec<usize> = target_indices
        .iter()
        .copied()
        .filter(|&i| i < pos.len())
        .collect();
    let oct_origin = if !valid_ions.is_empty() {
        focus_center(pos, &valid_ions, sol_com)
    } else {
        focus_center(pos, &valid_targets, sol_com)
    };
    let unit_pts = fibonacci_unit_sphere(28);
    let base_shells = [2.1_f64, 2.5, 3.0, 3.6, 4.3, 5.0];
    let mut grid = Vec::new();
    for (pi, p) in pos.iter().enumerate() {
        let rv_p = vdw_radius(z[pi]);
        // Keep solute probe shells inside the solute's contact envelope so repulsive
        // electrostatic channels (He-, Kr-) cannot seed detached far-field halo basins;
        // add outer contact shells only around large-VdW atoms (e.g. K+, Rb+, Cs+, Ba2+).
        let mut atom_shells: Vec<f64> = base_shells.to_vec();
        if rv_p > 2.5 {
            let r_c1 = rv_p + 1.8;
            let r_c2 = rv_p + 2.5;
            if r_c1 > 5.2 {
                atom_shells.push(r_c1);
            }
            if r_c2 > 5.2 {
                atom_shells.push(r_c2);
            }
        }
        for rad in atom_shells {
            if rad > max_shell_radius {
                continue;
            }
            for u in &unit_pts {
                let pt = [p[0] + rad * u[0], p[1] + rad * u[1], p[2] + rad * u[2]];
                let mut min_clear = f64::INFINITY;
                let mut min_d = f64::INFINITY;
                for (ai, pa) in pos.iter().enumerate() {
                    let d = dist3(pt, *pa);
                    if d < min_d {
                        min_d = d;
                    }
                    let c = d - vdw_radius(z[ai]);
                    if c < min_clear {
                        min_clear = c;
                    }
                }
                if (0.55..=3.85).contains(&min_clear) && min_d <= max_shell_radius {
                    let in_corridor = corridor_segments
                        .iter()
                        .any(|&(a, b)| point_to_segment_dist(pt, a, b) < corridor_radius);
                    if !in_corridor {
                        grid.push(pt);
                    }
                }
            }
        }
    }

    // Deduplicate overlapping spatial points on large solutes (>2000 raw points) before 6-channel scoring
    if grid.len() > 2000 {
        let mut seen: std::collections::HashSet<(i64, i64, i64)> =
            std::collections::HashSet::with_capacity(grid.len());
        let inv_vox = 1.0 / 0.40;
        let mut dedup_grid = Vec::with_capacity(grid.len() / 2);
        for pt in grid {
            let key = (
                (pt[0] * inv_vox).floor() as i64,
                (pt[1] * inv_vox).floor() as i64,
                (pt[2] * inv_vox).floor() as i64,
            );
            if seen.insert(key) {
                dedup_grid.push(pt);
            }
        }
        grid = dedup_grid;
    }

    if grid.is_empty() {
        let r_fb = max_shell_radius.clamp(2.8, 4.0);
        let fallback_pts: Vec<[f64; 3]> = fibonacci_unit_sphere(8)
            .into_iter()
            .map(|u| [sol_com[0] + r_fb * u[0], sol_com[1] + r_fb * u[1], sol_com[2] + r_fb * u[2]])
            .filter(|pt| {
                !corridor_segments
                    .iter()
                    .any(|&(a, b)| point_to_segment_dist(*pt, a, b) < corridor_radius)
            })
            .collect();
        return if fallback_pts.is_empty() {
            vec![[sol_com[0] + r_fb, sol_com[1], sol_com[2]]]
        } else {
            fallback_pts
        };
    }

    // Evaluate 6 channels: (He, Kr) x (0, +w, -w) with stronger electrostatic weight on He
    let probes = [(1.40_f64, 1.46_f64, 1.72_f64, 0.25_f64), (2.02_f64, 129.6_f64, 1.08_f64, 0.12_f64)];
    let eval_grid_pt = |pt: [f64; 3]| -> (f64, f64, [f64; 6], f64) {
        let mut v_aniso = 0.0;
        for (ai, &pa) in pos.iter().enumerate() {
            let r = dist3(pt, pa);
            v_aniso += COULOMB_EV_A * q[ai] / (r + 0.1);
        }
        let priority_bias = if valid_targets.is_empty() {
            0.0
        } else {
            let mut b_sum = 0.0;
            for &ti in &valid_targets {
                let dt = dist3(pt, pos[ti]);
                let x = (dt - 2.6) / 1.8;
                b_sum -= 0.35 * (-x * x).exp();
            }
            b_sum.max(-0.55)
        };
        let mut he_neutral = 0.0;
        let mut ch_vals = [0.0_f64; 6];
        let mut best_e = f64::INFINITY;
        for (p_idx, &(r_vdw_p, c6_p, exp_p, v_w)) in probes.iter().enumerate() {
            let mut e_neutral = priority_bias;
            for (ai, &pa) in pos.iter().enumerate() {
                let r = dist3(pt, pa);
                let r_bohr = (r * ANGSTROM_TO_BOHR).max(0.25);
                let (_, s_ab) = eval_spline(r, pauli_exp[ai], exp_p);
                let e_p = HARTREE_TO_EV * 1.4 * (s_ab * s_ab) / r_bohr;
                let c6_ij = (c6[ai].max(0.5) * c6_p).sqrt();
                let r0 = (vdw_radius(z[ai]) + r_vdw_p) * 0.55 * ANGSTROM_TO_BOHR;
                let e_d = HARTREE_TO_EV * c6_ij / (r_bohr.powi(6) + r0.powi(6));
                e_neutral += e_p - e_d;
            }
            if p_idx == 0 {
                he_neutral = e_neutral;
            }
            let e0 = e_neutral;
            let ep = e_neutral + v_w * v_aniso;
            let em = e_neutral - v_w * v_aniso;
            ch_vals[p_idx * 3] = e0;
            ch_vals[p_idx * 3 + 1] = ep;
            ch_vals[p_idx * 3 + 2] = em;
            best_e = best_e.min(e0.min(ep.min(em)));
        }
        (v_aniso, he_neutral, ch_vals, best_e)
    };

    #[cfg(feature = "rayon")]
    let grid_evals: Vec<(f64, f64, [f64; 6], f64)> = if grid.len() >= 256 {
        use rayon::prelude::*;
        crate::run_in_rayon_pool(|| grid.par_iter().map(|&pt| eval_grid_pt(pt)).collect())
    } else {
        grid.iter().map(|&pt| eval_grid_pt(pt)).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let grid_evals: Vec<(f64, f64, [f64; 6], f64)> =
        grid.iter().map(|&pt| eval_grid_pt(pt)).collect();

    let mut channels: [Vec<(f64, usize)>; 6] = std::array::from_fn(|_| Vec::with_capacity(grid.len()));
    let mut best_grid_e = vec![f64::INFINITY; grid.len()];
    let mut grid_v_aniso = vec![0.0_f64; grid.len()];
    let mut grid_he_neutral = vec![0.0_f64; grid.len()];

    for (gi, (v_aniso, he_neutral, ch_vals, best_e)) in grid_evals.into_iter().enumerate() {
        grid_v_aniso[gi] = v_aniso;
        grid_he_neutral[gi] = he_neutral;
        best_grid_e[gi] = best_e;
        for ch_idx in 0..6 {
            channels[ch_idx].push((ch_vals[ch_idx], gi));
        }
    }

    for ch in &mut channels {
        ch.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    let mut basins: Vec<[f64; 3]> = Vec::new();
    let mut basin_scores: Vec<f64> = Vec::new();
    let mut ch_cursors = [0usize; 6];

    // Pass 0v: Bare/open-site metal VSEPR polyhedral vertices & collinear protic cation (X-H+) bond-vector seeds
    let point_is_accessible = |pt: [f64; 3], skip_sol_idx: Option<usize>| -> bool {
        if corridor_segments
            .iter()
            .any(|&(a, b)| point_to_segment_dist(pt, a, b) < corridor_radius)
        {
            return false;
        }
        for (j, &sp) in pos.iter().enumerate() {
            if skip_sol_idx == Some(j) {
                continue;
            }
            let min_d = if z[j] == 1 {
                1.30
            } else {
                0.78 * (vdw_radius(z[j]) + 1.45)
            };
            if dist3(pt, sp) < min_d {
                return false;
            }
        }
        true
    };
    // Bare or low-coordinate metal cations -> seed 6 tilted orthonormal VSEPR octahedral vertices
    // with score below Pass 0i so `select_diverse_basins` preserves exact antipodal 180/90-deg sites.
    let best_grid_min = best_grid_e
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::min);
    let max_abs_v_aniso = grid_v_aniso
        .iter()
        .copied()
        .map(f64::abs)
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    for i in 0..z.len() {
        if basins.len() >= max_basins {
            break;
        }
        if is_metal_z(z[i]) {
            let rc_i = covalent_radius(z[i]);
            let mut raw_ligs: Vec<(usize, f64)> = Vec::new();
            for j in 0..z.len() {
                if j == i {
                    continue;
                }
                let d_ij = dist3(pos[i], pos[j]);
                if d_ij > 1e-4 && d_ij <= rc_i + covalent_radius(z[j]) + 0.55 {
                    raw_ligs.push((j, d_ij));
                }
            }
            // Filter out 2nd-shell ligand backbone/substituent atoms (e.g. C_ortho of 2,2'-bipyridine at ~2.87 A
            // or O of M-C=O at ~2.95 A) that are covalently bonded to a strictly closer 1st-shell donor atom `j0`
            // (`d(M, k) > d(M, j0) + 0.42 A`), preserving haptic eta^n pi-rings where `|d(M, k) - d(M, j0)| <= 0.42 A`.
            let mut lig_unit_vecs: Vec<[f64; 3]> = Vec::new();
            let mut lig_q_sum = 0.0_f64;
            for &(k_idx, d_ik) in &raw_ligs {
                let is_second_shell = raw_ligs.iter().any(|&(j0, d_ij0)| {
                    j0 != k_idx
                        && d_ik > d_ij0 + 0.42
                        && dist3(pos[j0], pos[k_idx])
                            <= 1.24 * (covalent_radius(z[j0]) + covalent_radius(z[k_idx]))
                });
                if !is_second_shell {
                    lig_unit_vecs.push([
                        (pos[k_idx][0] - pos[i][0]) / d_ik,
                        (pos[k_idx][1] - pos[i][1]) / d_ik,
                        (pos[k_idx][2] - pos[i][2]) / d_ik,
                    ]);
                    lig_q_sum += q[k_idx];
                }
            }
            let cn = lig_unit_vecs.len();
            let r_coord = match z[i] {
                3 => 1.96,
                12 | 25 | 26 | 27 | 28 | 29 | 30 => 2.08,
                11 => 2.36,
                20 => 2.40,
                19 => 2.74,
                _ => (rc_i + 0.82).clamp(2.00, 2.65),
            };
            if cn == 0 && q[i] >= 0.35 {
                // Canonical bare-ion VSEPR octahedral vertices tilted off coordinate planes for octant diversity
                let r_tilt = rodrigues_rotation([0.52, 0.71, 0.47], 0.62);
                let rot_v = |v: [f64; 3]| -> [f64; 3] {
                    [dot3(r_tilt[0], v), dot3(r_tilt[1], v), dot3(r_tilt[2], v)]
                };
                let vsepr_dirs: [[f64; 3]; 6] = [
                    rot_v([1.0, 0.0, 0.0]),
                    rot_v([-1.0, 0.0, 0.0]),
                    rot_v([0.0, 1.0, 0.0]),
                    rot_v([0.0, -1.0, 0.0]),
                    rot_v([0.0, 0.0, 1.0]),
                    rot_v([0.0, 0.0, -1.0]),
                ];
                let vsepr_score = (best_grid_min - 0.36 * max_abs_v_aniso - 1.50).min(-2.50 - 0.5 * q[i]);
                for dir in &vsepr_dirs {
                    if basins.len() >= max_basins {
                        break;
                    }
                    let pt = [
                        pos[i][0] + r_coord * dir[0],
                        pos[i][1] + r_coord * dir[1],
                        pos[i][2] + r_coord * dir[2],
                    ];
                    if !point_is_accessible(pt, Some(i)) {
                        continue;
                    }
                    if basins.iter().any(|b| dist3(*b, pt) < 1.25) {
                        continue;
                    }
                    basins.push(pt);
                    basin_scores.push(vsepr_score);
                }
            } else if (1..=5).contains(&cn) && (q[i] >= 0.04 || (q[i] >= -0.05 && q[i] + lig_q_sum >= 0.10)) {
                // Rotation-invariant ligand-aware open-pocket metal vacancy vectors for cn = 1..5
                // (includes pi-backbonded complexes like fac-[Mn(CO)3(bpy)]+ where q_dock(Mn) ~ +0.06)
                let vac_dirs = metal_open_vacancy_vectors(pos[i], &lig_unit_vecs, pos, i);
                let vsepr_score = (best_grid_min - 0.36 * max_abs_v_aniso - 1.50).min(-2.50 - 0.5 * q[i].max(0.0));
                for dir in &vac_dirs {
                    if basins.len() >= max_basins {
                        break;
                    }
                    let pt = [
                        pos[i][0] + r_coord * dir[0],
                        pos[i][1] + r_coord * dir[1],
                        pos[i][2] + r_coord * dir[2],
                    ];
                    if !point_is_accessible(pt, Some(i)) {
                        continue;
                    }
                    if basins.iter().any(|b| dist3(*b, pt) < 1.25) {
                        continue;
                    }
                    basins.push(pt);
                    basin_scores.push(vsepr_score);
                }
            }
        }
    }
    // Collinear protic cation X-H+ donors (e.g. NH4+, H3O+, RNH3+, q_H >= 0.24)
    for h_idx in 0..z.len() {
        if basins.len() >= max_basins {
            break;
        }
        if z[h_idx] == 1 && q[h_idx] >= 0.24 {
            let mut parent: Option<(usize, f64)> = None;
            for x_idx in 0..z.len() {
                if x_idx == h_idx || z[x_idx] == 1 {
                    continue;
                }
                let d = dist3(pos[h_idx], pos[x_idx]);
                if d <= 1.25 && parent.is_none_or(|(_, bd)| d < bd) {
                    parent = Some((x_idx, d));
                }
            }
            if let Some((x_idx, d_xh)) = parent {
                if d_xh > 1e-4 {
                    let u = [
                        (pos[h_idx][0] - pos[x_idx][0]) / d_xh,
                        (pos[h_idx][1] - pos[x_idx][1]) / d_xh,
                        (pos[h_idx][2] - pos[x_idx][2]) / d_xh,
                    ];
                    let pt = [
                        pos[h_idx][0] + 1.72 * u[0],
                        pos[h_idx][1] + 1.72 * u[1],
                        pos[h_idx][2] + 1.72 * u[2],
                    ];
                    if point_is_accessible(pt, Some(h_idx))
                        && !basins.iter().any(|b| dist3(*b, pt) < 1.25)
                    {
                        basins.push(pt);
                        basin_scores.push(-0.95 - 0.40 * q[h_idx]);
                    }
                }
            }
        }
    }
    // Zwitterion bridging basin seed (`NH3+ ... solvent ... -OOC` when opposite poles lie within 3.0-5.8 A)
    if z.len() >= 4 && basins.len() < max_basins {
        let mut pos_poles: Vec<(usize, [f64; 3])> = Vec::new();
        let mut neg_poles: Vec<usize> = Vec::new();
        for i in 0..z.len() {
            if matches!(z[i], 7 | 8 | 15 | 16) {
                let mut h_nbs: Vec<usize> = Vec::new();
                for j in 0..z.len() {
                    if z[j] == 1 && dist3(pos[i], pos[j]) <= 1.25 && q[j] >= 0.22 {
                        h_nbs.push(j);
                    }
                }
                if !h_nbs.is_empty() {
                    let q_grp = q[i] + h_nbs.iter().map(|&hj| q[hj]).sum::<f64>();
                    let deg_i = (0..z.len())
                        .filter(|&j| j != i && dist3(pos[i], pos[j]) <= covalent_radius(z[i]) + covalent_radius(z[j]) + 0.35)
                        .count();
                    let sat_on = (z[i] == 7 && deg_i >= 4) || (z[i] == 8 && deg_i >= 3);
                    if sat_on || q_grp >= 0.38 {
                        pos_poles.push((i, pos[i]));
                    }
                }
            }
            if is_acceptor_z(z[i], q[i]) && q[i] <= -0.32 {
                let nbs_i: Vec<usize> = (0..z.len())
                    .filter(|&j| j != i && dist3(pos[i], pos[j]) <= covalent_radius(z[i]) + covalent_radius(z[j]) + 0.35)
                    .collect();
                let is_oxyanion_o = z[i] == 8
                    && nbs_i.len() == 1
                    && matches!(z[nbs_i[0]], 6 | 15 | 16)
                    && (0..z.len())
                        .filter(|&k| {
                            k != nbs_i[0]
                                && z[k] == 8
                                && q[k] <= -0.32
                                && dist3(pos[nbs_i[0]], pos[k]) <= 1.75
                        })
                        .count()
                        >= 2;
                if is_oxyanion_o || (nbs_i.len() <= 1 && q[i] <= -0.45) {
                    neg_poles.push(i);
                }
            }
        }
        if !pos_poles.is_empty() && !neg_poles.is_empty() {
            let sol_com_zw = mean_pos(pos);
            'zw_outer: for &(p_idx, p_heavy) in &pos_poles {
                for &n_idx in &neg_poles {
                    let d_pn = dist3(p_heavy, pos[n_idx]);
                    if !(3.0..=5.8).contains(&d_pn) {
                        continue;
                    }
                    // Pick protic H on p_idx closest to n_idx if available
                    let mut p_contact = p_heavy;
                    let mut best_hd = f64::INFINITY;
                    for j in 0..z.len() {
                        if z[j] == 1 && dist3(p_heavy, pos[j]) <= 1.25 {
                            let d_hn = dist3(pos[j], pos[n_idx]);
                            if d_hn < best_hd {
                                best_hd = d_hn;
                                p_contact = pos[j];
                            }
                        }
                    }
                    let mid = [
                        0.5 * (p_contact[0] + pos[n_idx][0]),
                        0.5 * (p_contact[1] + pos[n_idx][1]),
                        0.5 * (p_contact[2] + pos[n_idx][2]),
                    ];
                    let chord = [
                        pos[n_idx][0] - p_contact[0],
                        pos[n_idx][1] - p_contact[1],
                        pos[n_idx][2] - p_contact[2],
                    ];
                    let cn = norm3(chord).max(1e-6);
                    let c_hat = [chord[0] / cn, chord[1] / cn, chord[2] / cn];
                    let out_v = [
                        mid[0] - sol_com_zw[0],
                        mid[1] - sol_com_zw[1],
                        mid[2] - sol_com_zw[2],
                    ];
                    let proj = dot3(out_v, c_hat);
                    let mut perp = [
                        out_v[0] - proj * c_hat[0],
                        out_v[1] - proj * c_hat[1],
                        out_v[2] - proj * c_hat[2],
                    ];
                    let mut pn = norm3(perp);
                    if pn < 1e-4 {
                        let ref_ax = if c_hat[0].abs() < 0.8 {
                            [1.0, 0.0, 0.0]
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        perp = cross3(c_hat, ref_ax);
                        pn = norm3(perp).max(1e-6);
                    }
                    let u_out = [perp[0] / pn, perp[1] / pn, perp[2] / pn];
                    for &bow in &[1.15_f64, 1.55_f64, 1.95_f64] {
                        let pt_b = [
                            mid[0] + bow * u_out[0],
                            mid[1] + bow * u_out[1],
                            mid[2] + bow * u_out[2],
                        ];
                        if point_is_accessible(pt_b, Some(p_idx))
                            && !basins.iter().any(|b| dist3(*b, pt_b) < 1.15)
                        {
                            basins.push(pt_b);
                            basin_scores.push((best_grid_min - 1.35).min(-1.85));
                            if basins.len() >= max_basins {
                                break 'zw_outer;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    // Pass 0i: Detached / leaving ion multi-angle first-shell pre-seeding (4-6 isotropic basins per ion)
    if !valid_ions.is_empty() {
        let per_ion_cap = if valid_ions.len() == 1 { 6usize } else { 4usize };
        let ion_cap = (max_basins * 2 / 3).clamp(6, 16);
        for &ion_idx in &valid_ions {
            if basins.len() >= ion_cap {
                break;
            }
            let qi = q[ion_idx];
            let sign_q = if qi >= 0.0 { 1.0 } else { -1.0 };
            let rv_i = vdw_radius(z[ion_idx]);
            let mut shell_pts: Vec<(f64, usize)> = Vec::new();
            for (gi, &pt) in grid.iter().enumerate() {
                let d = dist3(pt, pos[ion_idx]);
                if d <= rv_i + 2.05 {
                    let se = grid_he_neutral[gi] - 0.35 * sign_q * grid_v_aniso[gi];
                    shell_pts.push((se, gi));
                }
            }
            shell_pts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut added_ion = 0usize;
            for &sep_ion in &[1.95_f64, 1.45_f64] {
                for &(se, gi) in &shell_pts {
                    if added_ion >= per_ion_cap || basins.len() >= ion_cap {
                        break;
                    }
                    let pt = grid[gi];
                    if basins.iter().any(|b| dist3(*b, pt) < sep_ion) {
                        continue;
                    }
                    basins.push(pt);
                    basin_scores.push(se - 0.90);
                    added_ion += 1;
                }
                if added_ion >= per_ion_cap || basins.len() >= ion_cap {
                    break;
                }
            }
        }
    }

    // Pass 0a: Explicit user reaction-site (`target_centres`) multi-basin pre-seeding
    // Uses its own quota (`target_added < target_cap`) independent of Pass 0i ion basins.
    if !valid_targets.is_empty() {
        let target_cap = (max_basins / 2).clamp(4, 16);
        let per_target_tight = (target_cap / valid_targets.len()).clamp(2, 4);
        let mut target_added = 0usize;
        for &t_idx in &valid_targets {
            if target_added >= target_cap || basins.len() >= max_basins {
                break;
            }
            let qi = q[t_idx];
            let sign_q = if qi >= 0.0 { 1.0 } else { -1.0 };
            let rv_i = vdw_radius(z[t_idx]);
            let mut tight: Vec<(f64, usize)> = Vec::new();
            let mut mid: Vec<(f64, usize)> = Vec::new();
            for (gi, &pt) in grid.iter().enumerate() {
                let d = dist3(pt, pos[t_idx]);
                if d <= rv_i + 1.95 {
                    let se = grid_he_neutral[gi] - 0.25 * sign_q * grid_v_aniso[gi];
                    tight.push((se, gi));
                } else if d <= rv_i + 3.05 {
                    let se = grid_he_neutral[gi] - 0.25 * sign_q * grid_v_aniso[gi];
                    mid.push((se, gi));
                }
            }
            tight.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut added_t = 0usize;
            for (se, gi) in tight {
                if added_t >= per_target_tight || target_added >= target_cap || basins.len() >= max_basins {
                    break;
                }
                let pt = grid[gi];
                if basins.iter().any(|b| dist3(*b, pt) < 1.35) {
                    continue;
                }
                basins.push(pt);
                basin_scores.push(se - 0.50);
                added_t += 1;
                target_added += 1;
            }
            mid.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut added_m = 0usize;
            for (se, gi) in mid {
                if added_m >= 2 || target_added >= target_cap || basins.len() >= max_basins {
                    break;
                }
                let pt = grid[gi];
                if basins.iter().any(|b| dist3(*b, pt) < 1.35) {
                    continue;
                }
                basins.push(pt);
                basin_scores.push(se - 0.35);
                added_m += 1;
                target_added += 1;
            }
        }
    }

    // Pass 0b: explicit exposed polar / electrophilic / nucleophilic site pre-seeding
    let mut polar_sites: Vec<usize> = (0..z.len())
        .filter(|&i| {
            (z[i] != 1 && q[i].abs() >= 0.22)
                || (z[i] == 1 && q[i] >= 0.22)
                || (is_metal_z(z[i]) && q[i] >= 0.20)
        })
        .collect();
    polar_sites.sort_by(|&a, &b| q[b].abs().total_cmp(&q[a].abs()).then_with(|| a.cmp(&b)));
    let pass0_cap = (max_basins / 2).min(if valid_targets.is_empty() { 10 } else { 16 });
    for (rank_s, &a_idx) in polar_sites.iter().take(8).enumerate() {
        if basins.len() >= pass0_cap {
            break;
        }
        let qi = q[a_idx];
        let sign_q = if qi >= 0.0 { 1.0 } else { -1.0 };
        let rv_i = vdw_radius(z[a_idx]);
        let mut tight: Vec<(f64, usize)> = Vec::new();
        let mut mid: Vec<(f64, usize)> = Vec::new();
        for (gi, &pt) in grid.iter().enumerate() {
            let d = dist3(pt, pos[a_idx]);
            if d <= rv_i + 1.85 {
                let se = grid_he_neutral[gi] - 0.25 * sign_q * grid_v_aniso[gi];
                tight.push((se, gi));
            } else if rank_s < 3 && z[a_idx] != 1 && qi.abs() >= 0.25 && d <= rv_i + 2.75 {
                let se = grid_he_neutral[gi] - 0.25 * sign_q * grid_v_aniso[gi];
                mid.push((se, gi));
            }
        }
        tight.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (se, gi) in tight {
            let pt = grid[gi];
            if basins.iter().any(|b| dist3(*b, pt) < 1.35) {
                continue;
            }
            basins.push(pt);
            basin_scores.push(se - 0.25);
            break;
        }
        if !mid.is_empty() && basins.len() < pass0_cap {
            mid.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (se, gi) in mid {
                let pt = grid[gi];
                if basins.iter().any(|b| dist3(*b, pt) < 1.35) {
                    continue;
                }
                basins.push(pt);
                basin_scores.push(se - 0.20);
                break;
            }
        }
    }

    // Pass 1: balanced round-robin across all 6 channels so deepest pockets are always seeded
    let seed_cap = (max_basins / 2).max(6).min(max_basins);
    while basins.len() < seed_cap {
        let mut progressed = false;
        for (ch_idx, ch) in channels.iter().enumerate() {
            if basins.len() >= seed_cap {
                break;
            }
            while ch_cursors[ch_idx] < ch.len() {
                let (e_ch, gi) = ch[ch_cursors[ch_idx]];
                ch_cursors[ch_idx] += 1;
                let pt = grid[gi];
                if basins.iter().any(|b| dist3(*b, pt) < 1.35) {
                    continue;
                }
                basins.push(pt);
                basin_scores.push(e_ch);
                progressed = true;
                break;
            }
        }
        if !progressed {
            break;
        }
    }

    // Pass 2: ensure every accessible angular octant around oct_origin (target centroid or sol_com) has a basin
    let mut covered_octants = [false; 8];
    for &b in &basins {
        covered_octants[octant_index(b, oct_origin)] = true;
    }
    let mut grid_order: Vec<usize> = (0..grid.len()).collect();
    grid_order.sort_by(|&a, &b| best_grid_e[a].total_cmp(&best_grid_e[b]));
    for (oct, covered) in covered_octants.iter_mut().enumerate() {
        if *covered || basins.len() >= max_basins {
            continue;
        }
        let mut found: Option<([f64; 3], f64)> = None;
        for &min_sep in &[1.15_f64, 0.85_f64] {
            for &gi in &grid_order {
                let pt = grid[gi];
                if octant_index(pt, oct_origin) != oct {
                    continue;
                }
                if basins.iter().any(|b| dist3(*b, pt) < min_sep) {
                    continue;
                }
                found = Some((pt, best_grid_e[gi]));
                break;
            }
            if found.is_some() {
                break;
            }
        }
        if let Some((pt, sc)) = found {
            basins.push(pt);
            basin_scores.push(sc);
            *covered = true;
        }
    }

    // Pass 3: fill remaining basin budget round-robin across all 6 channels
    while basins.len() < max_basins {
        let mut progressed = false;
        for (ch_idx, ch) in channels.iter().enumerate() {
            if basins.len() >= max_basins {
                break;
            }
            while ch_cursors[ch_idx] < ch.len() {
                let (e_ch, gi) = ch[ch_cursors[ch_idx]];
                ch_cursors[ch_idx] += 1;
                let pt = grid[gi];
                if basins.iter().any(|b| dist3(*b, pt) < 1.35) {
                    continue;
                }
                basins.push(pt);
                basin_scores.push(e_ch);
                progressed = true;
                break;
            }
        }
        if !progressed {
            break;
        }
    }
    let mut order: Vec<usize> = (0..basins.len()).collect();
    order.sort_by(|&a, &b| basin_scores[a].total_cmp(&basin_scores[b]));
    order.into_iter().map(|i| basins[i]).collect()
}

fn align_unit_vec_rot(from_hat: [f64; 3], to_hat: [f64; 3]) -> [[f64; 3]; 3] {
    let dot_v = dot3(from_hat, to_hat).clamp(-1.0, 1.0);
    if dot_v > 0.9999 {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    } else if dot_v < -0.9999 {
        let ref_v = if from_hat[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let ax = cross3(from_hat, ref_v);
        rodrigues_rotation(ax, std::f64::consts::PI)
    } else {
        rodrigues_rotation(cross3(from_hat, to_hat), dot_v.acos())
    }
}

/// Compute strictly SO(3)-equivariant open-pocket coordination vacancy unit vectors for a partially
/// coordinated metal center (`cn = 1..5`, e.g. 5-coordinate `[Mn](CO)3(bpy)+`) directly from its
/// bonded ligand unit vectors `u_j` (plus optional second-shell off-axis reference for collinear `cn <= 2`).
pub(crate) fn metal_open_vacancy_vectors(
    metal_pos: [f64; 3],
    lig_unit_vecs: &[[f64; 3]],
    all_pos: &[[f64; 3]],
    metal_idx: usize,
) -> Vec<[f64; 3]> {
    let cn = lig_unit_vecs.len();
    if !(1..=5).contains(&cn) {
        return Vec::new();
    }
    let mut cands: Vec<[f64; 3]> = Vec::with_capacity(16);

    // 1. Net resultant antipode `-normalize(sum_j u_j)`
    let mut sum_u = [0.0_f64; 3];
    for &u in lig_unit_vecs {
        sum_u[0] += u[0];
        sum_u[1] += u[1];
        sum_u[2] += u[2];
    }
    let sum_n = norm3(sum_u);
    if sum_n > 1e-3 {
        cands.push([-sum_u[0] / sum_n, -sum_u[1] / sum_n, -sum_u[2] / sum_n]);
    }

    // 2. Trans antipodes `-u_j`
    for &u in lig_unit_vecs {
        cands.push([-u[0], -u[1], -u[2]]);
    }

    // 3. Orthogonal cross-product normals, pairwise bisector antipodes, & 3-ligand face-centroid antipodes across cn = 1..5
    for a in 0..cn {
        for b in (a + 1)..cn {
            let cr = cross3(lig_unit_vecs[a], lig_unit_vecs[b]);
            let cr_n = norm3(cr);
            if cr_n > 0.20 {
                let ch = [cr[0] / cr_n, cr[1] / cr_n, cr[2] / cr_n];
                cands.push(ch);
                cands.push([-ch[0], -ch[1], -ch[2]]);
            }
            let bis = [
                lig_unit_vecs[a][0] + lig_unit_vecs[b][0],
                lig_unit_vecs[a][1] + lig_unit_vecs[b][1],
                lig_unit_vecs[a][2] + lig_unit_vecs[b][2],
            ];
            let bn = norm3(bis);
            if bn > 0.25 {
                cands.push([-bis[0] / bn, -bis[1] / bn, -bis[2] / bn]);
                cands.push([bis[0] / bn, bis[1] / bn, bis[2] / bn]);
            }
            for c in (b + 1)..cn {
                let tri = [
                    lig_unit_vecs[a][0] + lig_unit_vecs[b][0] + lig_unit_vecs[c][0],
                    lig_unit_vecs[a][1] + lig_unit_vecs[b][1] + lig_unit_vecs[c][1],
                    lig_unit_vecs[a][2] + lig_unit_vecs[b][2] + lig_unit_vecs[c][2],
                ];
                let tn = norm3(tri);
                if tn > 0.25 {
                    cands.push([-tri[0] / tn, -tri[1] / tn, -tri[2] / tn]);
                }
            }
        }
    }

    // 4. Collinear `cn == 1` or `180-deg cn == 2` equatorial completion using molecule-intrinsic off-axis atom
    //    (with cylindrically symmetric orthogonal equatorial fallback for pure linear triatomics like MgCl2 / [MgCl]+)
    let is_collinear = cn == 1 || (cn == 2 && norm3(cross3(lig_unit_vecs[0], lig_unit_vecs[1])) <= 0.20);
    if is_collinear {
        let u0 = lig_unit_vecs[0];
        let mut best_off: Option<(f64, [f64; 3])> = None;
        for (k, &pk) in all_pos.iter().enumerate() {
            if k == metal_idx {
                continue;
            }
            let dv = [
                pk[0] - metal_pos[0],
                pk[1] - metal_pos[1],
                pk[2] - metal_pos[2],
            ];
            let dn = norm3(dv);
            if dn <= 1e-4 {
                continue;
            }
            let proj = dot3(dv, u0);
            let perp = [
                dv[0] - proj * u0[0],
                dv[1] - proj * u0[1],
                dv[2] - proj * u0[2],
            ];
            let pn = norm3(perp);
            if pn > 0.15 {
                let p_hat = [perp[0] / pn, perp[1] / pn, perp[2] / pn];
                if best_off.is_none_or(|(bd, _)| dn < bd) {
                    best_off = Some((dn, p_hat));
                }
            }
        }
        let e1 = if let Some((_, e_off)) = best_off {
            e_off
        } else {
            let ref_ax = if u0[0].abs() < 0.8 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let cr = cross3(u0, ref_ax);
            let cn_r = norm3(cr).max(1e-12);
            [cr[0] / cn_r, cr[1] / cn_r, cr[2] / cn_r]
        };
        let e2 = cross3(u0, e1);
        let e2n = norm3(e2);
        cands.push(e1);
        cands.push([-e1[0], -e1[1], -e1[2]]);
        if e2n > 1e-4 {
            let e2h = [e2[0] / e2n, e2[1] / e2n, e2[2] / e2n];
            cands.push(e2h);
            cands.push([-e2h[0], -e2h[1], -e2h[2]]);
        }
    }

    // Score each candidate by maximum cosine to any existing ligand (most negative / smallest = most open pocket)
    let mut scored: Vec<(i64, usize, [f64; 3])> = Vec::with_capacity(cands.len());
    for (idx, v) in cands.into_iter().enumerate() {
        let vn = norm3(v);
        if vn <= 1e-6 {
            continue;
        }
        let vh = [v[0] / vn, v[1] / vn, v[2] / vn];
        let max_dot = lig_unit_vecs
            .iter()
            .map(|&u| dot3(vh, u))
            .fold(f64::NEG_INFINITY, f64::max);
        // Require >= ~56.6 deg angular clearance from every existing metal-ligand bond (covers TBP cn=5 cos 60° = 0.50)
        if max_dot <= 0.55 {
            let q_dot = (max_dot * 1e9).round() as i64;
            scored.push((q_dot, idx, vh));
        }
    }
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let max_vac = (6usize.saturating_sub(cn)).max(1);
    let mut chosen: Vec<[f64; 3]> = Vec::with_capacity(max_vac);
    for (_, _, vh) in scored {
        if chosen.iter().any(|&prev| dot3(vh, prev) >= 0.85) {
            continue;
        }
        chosen.push(vh);
        if chosen.len() >= max_vac {
            break;
        }
    }
    chosen
}

/// Detect planar 6-membered aromatic C-ring centroid and unit normal from `base_solv` + `solv_z`
/// (e.g. benzene, toluene) without requiring external template metadata.
fn detect_aromatic_ring_geom(base_solv: &[[f64; 3]], solv_z: &[i32]) -> Option<([f64; 3], [f64; 3], Vec<usize>)> {
    if base_solv.len() < 6 || base_solv.len() != solv_z.len() {
        return None;
    }
    let c_indices: Vec<usize> = (0..solv_z.len()).filter(|&i| solv_z[i] == 6).collect();
    if c_indices.len() < 6 {
        return None;
    }
    // Aromatic sp2 carbons have >= 2 C-C neighbors in [1.31, 1.46] A
    let mut ring_c: Vec<usize> = Vec::new();
    for &ci in &c_indices {
        let ar_nbs = c_indices
            .iter()
            .filter(|&&cj| {
                cj != ci && {
                    let d = dist3(base_solv[ci], base_solv[cj]);
                    (1.31..=1.46).contains(&d)
                }
            })
            .count();
        if ar_nbs >= 2 {
            ring_c.push(ci);
        }
    }
    if ring_c.len() < 6 {
        return None;
    }
    ring_c.truncate(6);
    let mut c_ring = [0.0_f64; 3];
    for &ci in &ring_c {
        c_ring[0] += base_solv[ci][0];
        c_ring[1] += base_solv[ci][1];
        c_ring[2] += base_solv[ci][2];
    }
    let inv6 = 1.0 / (ring_c.len() as f64);
    c_ring[0] *= inv6;
    c_ring[1] *= inv6;
    c_ring[2] *= inv6;

    let mut n_acc = [0.0_f64; 3];
    let p0 = base_solv[ring_c[0]];
    let v0 = [p0[0] - c_ring[0], p0[1] - c_ring[1], p0[2] - c_ring[2]];
    for &ci in &ring_c[1..] {
        let pi = base_solv[ci];
        let vi = [pi[0] - c_ring[0], pi[1] - c_ring[1], pi[2] - c_ring[2]];
        let cr = cross3(v0, vi);
        let cn = norm3(cr);
        if cn > 0.25 {
            let sign = if dot3(n_acc, cr) < 0.0 { -1.0 } else { 1.0 };
            n_acc[0] += sign * cr[0];
            n_acc[1] += sign * cr[1];
            n_acc[2] += sign * cr[2];
        }
    }
    let nn = norm3(n_acc);
    if nn < 1e-6 {
        return None;
    }
    let n_hat = [n_acc[0] / nn, n_acc[1] / nn, n_acc[2] / nn];
    // Planarity check: all 6 ring carbons within 0.12 A of the ring plane
    let planar = ring_c.iter().all(|&ci| {
        let dp = [
            base_solv[ci][0] - c_ring[0],
            base_solv[ci][1] - c_ring[1],
            base_solv[ci][2] - c_ring[2],
        ];
        dot3(dp, n_hat).abs() <= 0.12
    });
    if planar {
        Some((c_ring, n_hat, ring_c))
    } else {
        None
    }
}

/// Generate field- and chemical-motif-aligned candidate poses at basin `pt`:
/// 1. Dipole-aligned poses (pole-anchored + COM-anchored)
/// 2. Anions + protic solvents: linear single-bond `X-H ... A-` (180 deg)
/// 3. Cations / electrophiles + lone-pair acceptors (`O`/`N` in water, DMSO, MeCN, acetone, THF):
///    direct acceptor-atom lone-pair vector alignment toward cation
/// 4. Aromatic pi-solvents (benzene, toluene): facial `cation-pi` ring-normal alignment at ~3.15 A
///    near cations, and aryl `C-H` edge-on alignment near anions
/// 5. Aprotic polar `C-H` methyl tripod toward anions (e.g. `[Mn]- + MeCN` / `DMSO`).
#[allow(clippy::too_many_arguments)]
fn smart_field_aligned_poses(
    base_solv: &[[f64; 3]],
    solv_z: &[i32],
    solv_q: &[f64],
    pt: [f64; 3],
    sol_pos: &[[f64; 3]],
    sol_z: &[i32],
    sol_q: &[f64],
    placed: &[Vec<[f64; 3]>],
) -> Vec<Vec<[f64; 3]>> {
    let mut v_sol = 0.0_f64;
    let mut e_vec = [0.0_f64; 3];
    let mut nearest_pole: Option<(usize, f64)> = None;
    for (i, (p, &q)) in sol_pos.iter().zip(sol_q.iter()).enumerate() {
        let d = [pt[0] - p[0], pt[1] - p[1], pt[2] - p[2]];
        let r2 = dot3(d, d);
        let r = r2.sqrt();
        v_sol += q / (r + 0.1);
        let w = q / (r2 + 0.5).powf(1.5);
        e_vec[0] += w * d[0];
        e_vec[1] += w * d[1];
        e_vec[2] += w * d[2];
        let is_near_metal = i < sol_z.len() && is_metal_z(sol_z[i]) && q >= 0.04 && r <= 2.95;
        if (q.abs() >= 0.20 || is_near_metal) && r <= 4.6 {
            let eff_q = if is_near_metal { q.abs().max(0.65) } else { q.abs() };
            let score = eff_q / (r + 0.35);
            if nearest_pole.is_none_or(|(_, bs)| score > bs) {
                nearest_pole = Some((i, score));
            }
        }
    }
    for prev in placed {
        for (p, &q) in prev.iter().zip(solv_q.iter()) {
            let d = [pt[0] - p[0], pt[1] - p[1], pt[2] - p[2]];
            let w = q / (dot3(d, d) + 0.5).powf(1.5);
            e_vec[0] += w * d[0];
            e_vec[1] += w * d[1];
            e_vec[2] += w * d[2];
        }
    }
    let e_norm = dot3(e_vec, e_vec).sqrt();
    if e_norm < 1e-6 {
        return Vec::new();
    }
    let e_hat = [e_vec[0] / e_norm, e_vec[1] / e_norm, e_vec[2] / e_norm];
    // Unit vector pointing FROM `pt` TOWARD the dominant local solute pole
    let dir_to_pole = if let Some((p_idx, _)) = nearest_pole {
        let dv = [
            sol_pos[p_idx][0] - pt[0],
            sol_pos[p_idx][1] - pt[1],
            sol_pos[p_idx][2] - pt[2],
        ];
        let dn = norm3(dv);
        if dn > 1e-6 {
            [dv[0] / dn, dv[1] / dn, dv[2] / dn]
        } else if v_sol >= 0.0 {
            [-e_hat[0], -e_hat[1], -e_hat[2]]
        } else {
            e_hat
        }
    } else if v_sol >= 0.0 {
        [-e_hat[0], -e_hat[1], -e_hat[2]]
    } else {
        e_hat
    };

    let mut poses: Vec<Vec<[f64; 3]>> = Vec::with_capacity(20);

    // 1. Classic dipole-aligned poses (preserved for full backward parity)
    let mut mu = [0.0_f64; 3];
    for (p, &q) in base_solv.iter().zip(solv_q.iter()) {
        mu[0] += q * p[0];
        mu[1] += q * p[1];
        mu[2] += q * p[2];
    }
    let mu_norm = dot3(mu, mu).sqrt();
    if mu_norm > 0.05 {
        let mu_hat = [mu[0] / mu_norm, mu[1] / mu_norm, mu[2] / mu_norm];
        let r_align = align_unit_vec_rot(mu_hat, e_hat);
        let mut rots = Vec::with_capacity(4);
        rots.push(r_align);
        for k in 1..4 {
            let twist = rodrigues_rotation(e_hat, 0.5 * std::f64::consts::PI * (k as f64));
            rots.push(matmul3(&twist, &r_align));
        }
        let mut min_proj = f64::INFINITY;
        let mut max_proj = f64::NEG_INFINITY;
        for &p in base_solv {
            let pr = dot3(p, mu_hat);
            if pr < min_proj {
                min_proj = pr;
            }
            if pr > max_proj {
                max_proj = pr;
            }
        }
        let (shift_mag, shift_vec) = if v_sol >= 0.0 {
            let mag = (-min_proj).max(0.0);
            (mag, [mag * e_hat[0], mag * e_hat[1], mag * e_hat[2]])
        } else {
            let mag = max_proj.max(0.0);
            (mag, [-mag * e_hat[0], -mag * e_hat[1], -mag * e_hat[2]])
        };
        if shift_mag > 0.35 {
            let pt_pole = [pt[0] + shift_vec[0], pt[1] + shift_vec[1], pt[2] + shift_vec[2]];
            for rot in &rots {
                poses.push(rotate_translate(base_solv, rot, pt_pole));
            }
        }
        for rot in &rots {
            poses.push(rotate_translate(base_solv, rot, pt));
        }
    }

    if base_solv.len() != solv_z.len() || solv_z.len() != solv_q.len() {
        return poses;
    }

    // 2. Aromatic pi-solvents (benzene, toluene): cation-pi facial & anion aryl C-H edge-on poses
    if let Some((c_ring, n_ring, ring_c)) = detect_aromatic_ring_geom(base_solv, solv_z) {
        if v_sol > 0.025 {
            // Facial cation-pi: align +-n_ring toward cation; place ring centroid at pt and slightly outward (~3.15 A)
            for &sign in &[1.0_f64, -1.0_f64] {
                let face_n = [sign * n_ring[0], sign * n_ring[1], sign * n_ring[2]];
                let r0 = align_unit_vec_rot(face_n, dir_to_pole);
                for &ang in &[0.0_f64, std::f64::consts::FRAC_PI_6] {
                    let rot = if ang == 0.0 {
                        r0
                    } else {
                        matmul3(&rodrigues_rotation(dir_to_pole, ang), &r0)
                    };
                    let rc_rot = [
                        dot3(rot[0], c_ring),
                        dot3(rot[1], c_ring),
                        dot3(rot[2], c_ring),
                    ];
                    // Sample inward (-0.28 A), nominal (0.0), and outward (+0.42 A) facial cation-pi distances (~2.95-3.20 A)
                    for &out_push in &[-0.28_f64, 0.0_f64, 0.42_f64] {
                        let t_com = [
                            pt[0] - rc_rot[0] - out_push * dir_to_pole[0],
                            pt[1] - rc_rot[1] - out_push * dir_to_pole[1],
                            pt[2] - rc_rot[2] - out_push * dir_to_pole[2],
                        ];
                        poses.push(rotate_translate(base_solv, &rot, t_com));
                    }
                }
            }
        } else if v_sol < -0.025 {
            // Edge-on aryl C-H toward anion
            let mut added_ch = 0usize;
            for &ci in &ring_c {
                if added_ch >= 2 {
                    break;
                }
                for hi in 0..solv_z.len() {
                    if solv_z[hi] == 1 && dist3(base_solv[ci], base_solv[hi]) <= 1.18 {
                        let v_ch = [
                            base_solv[hi][0] - base_solv[ci][0],
                            base_solv[hi][1] - base_solv[ci][1],
                            base_solv[hi][2] - base_solv[ci][2],
                        ];
                        let vn = norm3(v_ch);
                        if vn > 1e-4 {
                            let u_ch = [v_ch[0] / vn, v_ch[1] / vn, v_ch[2] / vn];
                            let rot = align_unit_vec_rot(u_ch, dir_to_pole);
                            let h_rot = [
                                dot3(rot[0], base_solv[hi]),
                                dot3(rot[1], base_solv[hi]),
                                dot3(rot[2], base_solv[hi]),
                            ];
                            let t_com = [
                                pt[0] - h_rot[0] + 0.25 * dir_to_pole[0],
                                pt[1] - h_rot[1] + 0.25 * dir_to_pole[1],
                                pt[2] - h_rot[2] + 0.25 * dir_to_pole[2],
                            ];
                            poses.push(rotate_translate(base_solv, &rot, t_com));
                            added_ch += 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    // 3. Anions (v_sol < -0.035): linear single-bond protic X-H...A- (180 deg) OR aprotic methyl C-H tripod
    if v_sol < -0.035 {
        let mut protic_donors: Vec<(usize, usize)> = Vec::new();
        for hi in 0..solv_z.len() {
            if solv_z[hi] != 1 || solv_q[hi] < 0.18 {
                continue;
            }
            for xi in 0..solv_z.len() {
                if matches!(solv_z[xi], 7 | 8 | 16) && dist3(base_solv[hi], base_solv[xi]) <= 1.20 {
                    protic_donors.push((xi, hi));
                    break;
                }
            }
        }
        if !protic_donors.is_empty() {
            for &(xi, hi) in protic_donors.iter().take(2) {
                let v_xh = [
                    base_solv[hi][0] - base_solv[xi][0],
                    base_solv[hi][1] - base_solv[xi][1],
                    base_solv[hi][2] - base_solv[xi][2],
                ];
                let vn = norm3(v_xh);
                if vn <= 1e-4 {
                    continue;
                }
                let u_xh = [v_xh[0] / vn, v_xh[1] / vn, v_xh[2] / vn];
                let r0 = align_unit_vec_rot(u_xh, dir_to_pole);
                for &ang in &[0.0_f64, std::f64::consts::FRAC_PI_2] {
                    let rot = if ang == 0.0 {
                        r0
                    } else {
                        matmul3(&rodrigues_rotation(dir_to_pole, ang), &r0)
                    };
                    let h_rot = [
                        dot3(rot[0], base_solv[hi]),
                        dot3(rot[1], base_solv[hi]),
                        dot3(rot[2], base_solv[hi]),
                    ];
                    // Place donor H slightly inward from `pt` (which is sampled for heavy-atom COM/probe)
                    let t_com = [
                        pt[0] - h_rot[0] + 0.55 * dir_to_pole[0],
                        pt[1] - h_rot[1] + 0.55 * dir_to_pole[1],
                        pt[2] - h_rot[2] + 0.55 * dir_to_pole[2],
                    ];
                    poses.push(rotate_translate(base_solv, &rot, t_com));
                    poses.push(rotate_translate(
                        base_solv,
                        &rot,
                        [pt[0] - h_rot[0], pt[1] - h_rot[1], pt[2] - h_rot[2]],
                    ));
                }
            }
        } else {
            // Aprotic methyl C-H donor tripod (e.g. MeCN, DMSO, acetone near anions)
            for ci in 0..solv_z.len() {
                if solv_z[ci] != 6 {
                    continue;
                }
                let h_nbs: Vec<usize> = (0..solv_z.len())
                    .filter(|&hi| solv_z[hi] == 1 && dist3(base_solv[ci], base_solv[hi]) <= 1.18)
                    .collect();
                if h_nbs.len() == 3 && h_nbs.iter().any(|&hi| solv_q[hi] >= 0.04) {
                    let mut h_cent = [0.0_f64; 3];
                    for &hi in &h_nbs {
                        h_cent[0] += base_solv[hi][0] / 3.0;
                        h_cent[1] += base_solv[hi][1] / 3.0;
                        h_cent[2] += base_solv[hi][2] / 3.0;
                    }
                    let v_tr = [
                        h_cent[0] - base_solv[ci][0],
                        h_cent[1] - base_solv[ci][1],
                        h_cent[2] - base_solv[ci][2],
                    ];
                    let vn = norm3(v_tr);
                    if vn > 1e-4 {
                        let u_tr = [v_tr[0] / vn, v_tr[1] / vn, v_tr[2] / vn];
                        let rot = align_unit_vec_rot(u_tr, dir_to_pole);
                        let hc_rot = [
                            dot3(rot[0], h_cent),
                            dot3(rot[1], h_cent),
                            dot3(rot[2], h_cent),
                        ];
                        let t_com = [
                            pt[0] - hc_rot[0],
                            pt[1] - hc_rot[1],
                            pt[2] - hc_rot[2],
                        ];
                        poses.push(rotate_translate(base_solv, &rot, t_com));
                        break;
                    }
                }
            }
        }
    }

    // 4. Cations / electrophiles (v_sol > 0.035): explicit acceptor lone-pair vector & ~125-deg sulfoxide/carbonyl cone
    if v_sol > 0.035 {
        let best_acc = (0..solv_z.len())
            .filter(|&i| matches!(solv_z[i], 7 | 8) && solv_q[i] <= -0.22)
            .min_by(|&a, &b| solv_q[a].total_cmp(&solv_q[b]));
        if let Some(acc_idx) = best_acc {
            let nbs: Vec<usize> = (0..solv_z.len())
                .filter(|&j| j != acc_idx && dist3(base_solv[acc_idx], base_solv[j]) <= 1.78)
                .collect();
            if !nbs.is_empty() {
                let mut c_nb = [0.0_f64; 3];
                let inv_n = 1.0 / (nbs.len() as f64);
                for &j in &nbs {
                    c_nb[0] += base_solv[j][0] * inv_n;
                    c_nb[1] += base_solv[j][1] * inv_n;
                    c_nb[2] += base_solv[j][2] * inv_n;
                }
                let v_lp = [
                    base_solv[acc_idx][0] - c_nb[0],
                    base_solv[acc_idx][1] - c_nb[1],
                    base_solv[acc_idx][2] - c_nb[2],
                ];
                let vn = norm3(v_lp);
                if vn > 1e-4 {
                    let u_lp = [v_lp[0] / vn, v_lp[1] / vn, v_lp[2] / vn];
                    // Tilted ~125-deg terminal-oxo lone-pair cone (DMSO S=O, carbonyl C=O) alongside 180-deg axial
                    if nbs.len() == 1 && solv_z[acc_idx] == 8 {
                        let nb = nbs[0];
                        let sub_nbs: Vec<usize> = (0..solv_z.len())
                            .filter(|&k| {
                                k != acc_idx
                                    && k != nb
                                    && dist3(base_solv[nb], base_solv[k]) <= 1.95
                            })
                            .collect();
                        let mut e1 = [0.0_f64; 3];
                        if !sub_nbs.is_empty() {
                            let mut c_sub = [0.0_f64; 3];
                            let inv_s = 1.0 / (sub_nbs.len() as f64);
                            for &k in &sub_nbs {
                                c_sub[0] += (base_solv[k][0] - base_solv[nb][0]) * inv_s;
                                c_sub[1] += (base_solv[k][1] - base_solv[nb][1]) * inv_s;
                                c_sub[2] += (base_solv[k][2] - base_solv[nb][2]) * inv_s;
                            }
                            let pr = dot3(c_sub, u_lp);
                            e1 = [
                                c_sub[0] - pr * u_lp[0],
                                c_sub[1] - pr * u_lp[1],
                                c_sub[2] - pr * u_lp[2],
                            ];
                        }
                        let mut e1n = norm3(e1);
                        if e1n <= 1e-4 {
                            let ref_ax = if u_lp[0].abs() < 0.8 {
                                [1.0, 0.0, 0.0]
                            } else {
                                [0.0, 1.0, 0.0]
                            };
                            e1 = cross3(u_lp, ref_ax);
                            e1n = norm3(e1).max(1e-6);
                        }
                        let e1h = [e1[0] / e1n, e1[1] / e1n, e1[2] / e1n];
                        let e2 = cross3(u_lp, e1h);
                        let e2n = norm3(e2).max(1e-6);
                        let e2h = [e2[0] / e2n, e2[1] / e2n, e2[2] / e2n];
                        // 180 - 125 = 55 deg tilt from S->O / C->O bond axis gives exact 125-deg S=O...X angle
                        let alpha = 55.0_f64.to_radians();
                        let ca = alpha.cos();
                        let sa = alpha.sin();
                        let cone_perps = [
                            [-e1h[0], -e1h[1], -e1h[2]],
                            e2h,
                            [-e2h[0], -e2h[1], -e2h[2]],
                            e1h,
                        ];
                        for perp in &cone_perps {
                            let v_cone = [
                                ca * u_lp[0] + sa * perp[0],
                                ca * u_lp[1] + sa * perp[1],
                                ca * u_lp[2] + sa * perp[2],
                            ];
                            let rot_c = align_unit_vec_rot(v_cone, dir_to_pole);
                            let acc_rot = [
                                dot3(rot_c[0], base_solv[acc_idx]),
                                dot3(rot_c[1], base_solv[acc_idx]),
                                dot3(rot_c[2], base_solv[acc_idx]),
                            ];
                            for &in_shift in &[0.0_f64, 0.22_f64] {
                                let t_com = [
                                    pt[0] - acc_rot[0] + in_shift * dir_to_pole[0],
                                    pt[1] - acc_rot[1] + in_shift * dir_to_pole[1],
                                    pt[2] - acc_rot[2] + in_shift * dir_to_pole[2],
                                ];
                                poses.push(rotate_translate(base_solv, &rot_c, t_com));
                            }
                        }
                    }

                    let r0 = align_unit_vec_rot(u_lp, dir_to_pole);
                    for &ang in &[0.0_f64, std::f64::consts::FRAC_PI_2] {
                        let rot = if ang == 0.0 {
                            r0
                        } else {
                            matmul3(&rodrigues_rotation(dir_to_pole, ang), &r0)
                        };
                        let acc_rot = [
                            dot3(rot[0], base_solv[acc_idx]),
                            dot3(rot[1], base_solv[acc_idx]),
                            dot3(rot[2], base_solv[acc_idx]),
                        ];
                        let t_com = [
                            pt[0] - acc_rot[0],
                            pt[1] - acc_rot[1],
                            pt[2] - acc_rot[2],
                        ];
                        poses.push(rotate_translate(base_solv, &rot, t_com));
                    }
                }
            }
        }
    }

    // 5. Zwitterion two-pole bidentate bridge pose (`NH3+ ... O_solv - H_solv ... -OOC`)
    let mut near_pos_pole: Option<(usize, f64)> = None;
    let mut near_neg_pole: Option<(usize, f64)> = None;
    for (i, (&sp, &sq)) in sol_pos.iter().zip(sol_q.iter()).enumerate() {
        let r = dist3(pt, sp);
        if sq >= 0.22 && r <= 3.9 {
            let sc = sq / (r + 0.35);
            if near_pos_pole.is_none_or(|(_, bs)| sc > bs) {
                near_pos_pole = Some((i, sc));
            }
        } else if sq <= -0.32 && r <= 4.3 {
            let sc = (-sq) / (r + 0.35);
            if near_neg_pole.is_none_or(|(_, bs)| sc > bs) {
                near_neg_pole = Some((i, sc));
            }
        }
    }
    if let (Some((i_pos, _)), Some((i_neg, _))) = (near_pos_pole, near_neg_pole) {
        let d_poles = dist3(sol_pos[i_pos], sol_pos[i_neg]);
        if (2.4..=5.8).contains(&d_poles) {
            let acc_opt = (0..solv_z.len())
                .filter(|&i| matches!(solv_z[i], 7 | 8) && solv_q[i] <= -0.22)
                .min_by(|&a, &b| solv_q[a].total_cmp(&solv_q[b]));
            let don_h_opt = (0..solv_z.len())
                .filter(|&i| solv_z[i] == 1 && solv_q[i] >= 0.16)
                .max_by(|&a, &b| solv_q[a].total_cmp(&solv_q[b]));
            if let (Some(acc_i), Some(don_h)) = (acc_opt, don_h_opt) {
                let nbs_a: Vec<usize> = (0..solv_z.len())
                    .filter(|&j| j != acc_i && dist3(base_solv[acc_i], base_solv[j]) <= 1.78)
                    .collect();
                if !nbs_a.is_empty() {
                    let mut c_nb = [0.0_f64; 3];
                    let inv_n = 1.0 / (nbs_a.len() as f64);
                    for &j in &nbs_a {
                        c_nb[0] += base_solv[j][0] * inv_n;
                        c_nb[1] += base_solv[j][1] * inv_n;
                        c_nb[2] += base_solv[j][2] * inv_n;
                    }
                    let v_lp = [
                        base_solv[acc_i][0] - c_nb[0],
                        base_solv[acc_i][1] - c_nb[1],
                        base_solv[acc_i][2] - c_nb[2],
                    ];
                    let vn_lp = norm3(v_lp);
                    let to_pos = [
                        sol_pos[i_pos][0] - pt[0],
                        sol_pos[i_pos][1] - pt[1],
                        sol_pos[i_pos][2] - pt[2],
                    ];
                    let to_neg = [
                        sol_pos[i_neg][0] - pt[0],
                        sol_pos[i_neg][1] - pt[1],
                        sol_pos[i_neg][2] - pt[2],
                    ];
                    let np_n = norm3(to_pos);
                    let nn_n = norm3(to_neg);
                    if vn_lp > 1e-4 && np_n > 1e-4 && nn_n > 1e-4 {
                        let u_pos = [to_pos[0] / np_n, to_pos[1] / np_n, to_pos[2] / np_n];
                        let u_neg = [to_neg[0] / nn_n, to_neg[1] / nn_n, to_neg[2] / nn_n];
                        let r_base_zw = align_unit_vec_rot(
                            [v_lp[0] / vn_lp, v_lp[1] / vn_lp, v_lp[2] / vn_lp],
                            u_pos,
                        );
                        // Roll around u_pos to point donor H maximally toward negative pole
                        let mut best_roll_dot = f64::NEG_INFINITY;
                        let mut best_rot_zw = r_base_zw;
                        for step_r in 0..8 {
                            let phi = (step_r as f64) * (std::f64::consts::TAU / 8.0);
                            let rot_try = if step_r == 0 {
                                r_base_zw
                            } else {
                                matmul3(&rodrigues_rotation(u_pos, phi), &r_base_zw)
                            };
                            let acc_r = [
                                dot3(rot_try[0], base_solv[acc_i]),
                                dot3(rot_try[1], base_solv[acc_i]),
                                dot3(rot_try[2], base_solv[acc_i]),
                            ];
                            let dh_r = [
                                dot3(rot_try[0], base_solv[don_h]) - acc_r[0],
                                dot3(rot_try[1], base_solv[don_h]) - acc_r[1],
                                dot3(rot_try[2], base_solv[don_h]) - acc_r[2],
                            ];
                            let sc_r = dot3(dh_r, u_neg);
                            if sc_r > best_roll_dot {
                                best_roll_dot = sc_r;
                                best_rot_zw = rot_try;
                            }
                        }
                        let acc_r = [
                            dot3(best_rot_zw[0], base_solv[acc_i]),
                            dot3(best_rot_zw[1], base_solv[acc_i]),
                            dot3(best_rot_zw[2], base_solv[acc_i]),
                        ];
                        poses.push(rotate_translate(base_solv, &best_rot_zw, pt));
                        poses.push(rotate_translate(
                            base_solv,
                            &best_rot_zw,
                            [pt[0] - acc_r[0], pt[1] - acc_r[1], pt[2] - acc_r[2]],
                        ));
                    }
                }
            }
        }
    }

    poses
}

/// Generate cooperative solvent-solvent H-bond / dipole-chain candidate sites near placed polar solvents.
#[allow(clippy::too_many_arguments)]
fn cooperative_neighbor_points(
    placed: &[Vec<[f64; 3]>],
    solv_z: &[i32],
    solv_q: &[f64],
    solute_pos: &[[f64; 3]],
    solute_z: &[i32],
    solute_q: &[f64],
    max_shell_radius: f64,
    d_occ: f64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    max_pts: usize,
    target_indices: &[usize],
) -> Vec<[f64; 3]> {
    if placed.is_empty() || solv_z.is_empty() {
        return Vec::new();
    }
    let max_q = solv_q.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_q < 0.25 {
        return Vec::new();
    }
    let sol_com = mean_pos(solute_pos);
    // Deterministic first-index tie-break matching `polar_sites`
    let polar_idx = solute_q
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let polar_anchor = solute_pos[polar_idx];
    let placed_coms = cluster_coms(placed);
    let r_cut_outer = (max_shell_radius - 0.25).max(2.8);
    let multi_shell = placed.len() >= 8;
    let outer_radial_shell = placed.len() >= 12;
    let min_occ = if multi_shell {
        (0.95 * d_occ).max(2.40)
    } else {
        (0.85 * d_occ).max(1.85)
    };
    let r_lat = if multi_shell && d_occ > 2.65 {
        (1.20 * d_occ).max(2.85)
    } else {
        2.85
    };
    // Promote full-solute wetting over single-anchor clumping once >= 6 solvents are placed
    let isotropic_radial = placed.len() >= 6;

    let mut raw: Vec<(f64, [f64; 3])> = Vec::new();
    for (mol, &com) in placed.iter().zip(placed_coms.iter()) {
        let v_sol = [com[0] - sol_com[0], com[1] - sol_com[1], com[2] - sol_com[2]];
        let vn = dot3(v_sol, v_sol).sqrt();
        let v_hat = if vn > 1e-6 {
            [v_sol[0] / vn, v_sol[1] / vn, v_sol[2] / vn]
        } else {
            [1.0, 0.0, 0.0]
        };
        let ref_v = if v_hat[2].abs() < 0.8 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let t1_raw = cross3(v_hat, ref_v);
        let t1n = dot3(t1_raw, t1_raw).sqrt();
        let t1 = if t1n > 1e-6 {
            [t1_raw[0] / t1n, t1_raw[1] / t1n, t1_raw[2] / t1n]
        } else {
            [0.0, 1.0, 0.0]
        };
        let t2 = cross3(v_hat, t1);

        let mut cands_mol: Vec<[f64; 3]> = Vec::new();
        for (idx_a, (&za, &qa)) in solv_z.iter().zip(solv_q.iter()).enumerate() {
            if za == 1 && qa >= 0.18 {
                let u = [mol[idx_a][0] - com[0], mol[idx_a][1] - com[1], mol[idx_a][2] - com[2]];
                let un = dot3(u, u).sqrt();
                if un > 1e-4 {
                    cands_mol.push([
                        mol[idx_a][0] + 1.85 * u[0] / un,
                        mol[idx_a][1] + 1.85 * u[1] / un,
                        mol[idx_a][2] + 1.85 * u[2] / un,
                    ]);
                }
            } else if is_acceptor_z(za, qa) && qa <= -0.25 {
                let u = [mol[idx_a][0] - com[0], mol[idx_a][1] - com[1], mol[idx_a][2] - com[2]];
                let un = dot3(u, u).sqrt();
                if un > 1e-4 {
                    cands_mol.push([
                        mol[idx_a][0] + 2.75 * u[0] / un,
                        mol[idx_a][1] + 2.75 * u[1] / un,
                        mol[idx_a][2] + 2.75 * u[2] / un,
                    ]);
                }
                cands_mol.push([com[0] + r_lat * t1[0], com[1] + r_lat * t1[1], com[2] + r_lat * t1[2]]);
                cands_mol.push([com[0] - r_lat * t1[0], com[1] - r_lat * t1[1], com[2] - r_lat * t1[2]]);
                cands_mol.push([com[0] + r_lat * t2[0], com[1] + r_lat * t2[1], com[2] + r_lat * t2[2]]);
                cands_mol.push([com[0] - r_lat * t2[0], com[1] - r_lat * t2[1], com[2] - r_lat * t2[2]]);
                if outer_radial_shell {
                    cands_mol.push([com[0] + r_lat * v_hat[0], com[1] + r_lat * v_hat[1], com[2] + r_lat * v_hat[2]]);
                }
            }
        }
        for pt in cands_mol {
            let mut min_d = f64::INFINITY;
            let mut min_clr = f64::INFINITY;
            for (ai, &sp) in solute_pos.iter().enumerate() {
                let d = dist3(pt, sp);
                if d < min_d {
                    min_d = d;
                }
                let clr = d - vdw_radius(solute_z[ai]);
                if clr < min_clr {
                    min_clr = clr;
                }
            }
            if min_d > r_cut_outer || min_clr < 0.55 {
                continue;
            }
            if corridor_segments
                .iter()
                .any(|&(a, b)| point_to_segment_dist(pt, a, b) < corridor_radius)
            {
                continue;
            }
            if placed_coms.iter().any(|&pc| dist3(pt, pc) < min_occ) {
                continue;
            }
            // Reject cramped cavities overlapping any already-placed solvent atom in multi-shell droplets
            if multi_shell
                && placed
                    .iter()
                    .any(|m_prev| m_prev.iter().any(|&pa| dist3(pt, pa) < 1.55))
            {
                continue;
            }
            let priority = if !target_indices.is_empty() {
                let d_tc = min_dist_to_targets(pt, solute_pos, target_indices);
                if d_tc.is_finite() {
                    if isotropic_radial {
                        0.65 * d_tc + 0.35 * min_d
                    } else {
                        d_tc
                    }
                } else if isotropic_radial {
                    0.55 * dist3(pt, sol_com) + 0.45 * min_d
                } else {
                    dist3(pt, polar_anchor)
                }
            } else if isotropic_radial {
                0.55 * dist3(pt, sol_com) + 0.45 * min_d
            } else {
                dist3(pt, polar_anchor)
            };
            raw.push((priority, pt));
        }
    }
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut chosen: Vec<[f64; 3]> = Vec::with_capacity(max_pts);
    for (_, pt) in raw {
        if chosen.iter().any(|&prev| dist3(pt, prev) < 1.20) {
            continue;
        }
        chosen.push(pt);
        if chosen.len() >= max_pts {
            break;
        }
    }
    chosen
}

/// Thomson/VSEPR inner-sphere ligand-ligand angular repulsion on bare monoatomic metal cations.
///
/// Accounts for inner-sphere charge-transfer polarization and d/p-orbital repulsion that fixed-charge
/// pairwise models lack, having exact global minima at linear (k=2), trigonal planar (k=3),
/// tetrahedral (k=4), trigonal bipyramidal (k=5), and octahedral (k=6). Zero for all polyatomic solutes.
#[inline]
fn is_compact_non_aromatic_on_solvent(solv_z: &[i32], sample_pos: &[[f64; 3]]) -> bool {
    let n_sv = solv_z.len();
    if n_sv == 0 || n_sv > 10 || sample_pos.len() != n_sv {
        return false;
    }
    if !solv_z.iter().any(|&z| z == 7 || z == 8) {
        return false;
    }
    let c_count = solv_z.iter().filter(|&&z| z == 6).count();
    if c_count >= 4 {
        let zero_q = vec![0.0_f64; n_sv];
        let (pi_c, _) = compute_pi_and_cation_topology(solv_z, sample_pos, &zero_q);
        if pi_c.iter().filter(|&&b| b).count() >= 4 {
            return false;
        }
    }
    true
}

fn bare_metal_vsepr_thomson_ev(
    mols: &[Vec<[f64; 3]>],
    override_mol: Option<(usize, &[[f64; 3]])>,
    solute_pos: &[[f64; 3]],
    solute_z: &[i32],
    solute_q: &[f64],
    solv_z: &[i32],
) -> f64 {
    let m_cnt = mols.len();
    if solute_z.len() != 1 || !is_metal_z(solute_z[0]) || solute_q[0] < 0.35 {
        return 0.0;
    }
    let max_coord = if solute_z[0] == 3 { 4 } else { 6 };
    if !(2..=max_coord).contains(&m_cnt) {
        return 0.0;
    }
    let first_slice: &[[f64; 3]] = match override_mol {
        Some((0, r_mol)) => r_mol,
        _ => mols[0].as_slice(),
    };
    if !is_compact_non_aromatic_on_solvent(solv_z, first_slice) {
        return 0.0;
    }
    let pm = solute_pos[0];
    let r_coord = match solute_z[0] {
        3 => 1.96,
        12 | 25 | 26 | 27 | 28 | 29 | 30 => 2.08,
        11 => 2.36,
        20 => 2.40,
        19 => 2.74,
        _ => (covalent_radius(solute_z[0]) + 0.82).clamp(2.00, 2.65),
    };
    let r_shell_cap = r_coord + 0.32;
    let k_th = 1.2 * solute_q[0].clamp(1.0, 3.0);
    let mut rad_pen = 0.0_f64;
    let mut unit_vecs: Vec<[f64; 3]> = Vec::with_capacity(m_cnt);
    for (i, m) in mols.iter().enumerate() {
        let slice: &[[f64; 3]] = match override_mol {
            Some((r_idx, r_mol)) if i == r_idx => r_mol,
            _ => m.as_slice(),
        };
        if slice.is_empty() {
            return 0.0;
        }
        // Use closest donor atom to the metal center for exact coordination vector u_i
        let mut best_p = slice[0];
        let mut best_d = dist3(slice[0], pm);
        for &pt in &slice[1..] {
            let d = dist3(pt, pm);
            if d < best_d {
                best_d = d;
                best_p = pt;
            }
        }
        if best_d <= 1e-4 {
            return 0.0;
        }
        if best_d > r_shell_cap {
            let dr = best_d - r_shell_cap;
            rad_pen += 1.5 * dr * dr;
        }
        unit_vecs.push([
            (best_p[0] - pm[0]) / best_d,
            (best_p[1] - pm[1]) / best_d,
            (best_p[2] - pm[2]) / best_d,
        ]);
    }
    let c_min = match m_cnt {
        2 => 0.25,
        3 => 1.00,
        4 => 2.25,
        5 => 4.25,
        6 => 6.75,
        _ => 0.0,
    };
    let mut sum_inv_d2 = 0.0;
    for a in 0..unit_vecs.len() {
        for b in (a + 1)..unit_vecs.len() {
            let d_u2 = dist2(unit_vecs[a], unit_vecs[b]).max(0.12);
            sum_inv_d2 += 1.0 / d_u2;
        }
    }
    k_th * (sum_inv_d2 - c_min).max(0.0) + rad_pen
}

#[allow(clippy::too_many_arguments)]
fn score_cluster_total_with_focus(
    solute: &RigidFragment<'_>,
    solv_z: &[i32],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    mols: &[Vec<[f64; 3]>],
    eps_out: f64,
    max_shell_radius: f64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    target_indices: &[usize],
    ion_indices: &[usize],
    exclude_indices: &[usize],
    site_quotas: &[(usize, usize)],
) -> f64 {
    let mut total = 0.0;
    for (i, mi) in mols.iter().enumerate() {
        let fi = RigidFragment {
            pos: mi,
            z: solv_z,
            q: solv_q,
            c6: solv_c6,
            exp: solv_exp,
        };
        total += rigid_pair_energy(solute, &fi, eps_out);
        total += corridor_penalty(mi, corridor_segments, corridor_radius);
        total += outer_wall_penalty(mi, solute.pos, max_shell_radius);
        total += target_focus_penalty(mi, solute.pos, target_indices);
        total += exclude_atom_penalty(mi, solute.pos, solute.z, exclude_indices);
        for mj in &mols[(i + 1)..] {
            let fj = RigidFragment {
                pos: mj,
                z: solv_z,
                q: solv_q,
                c6: solv_c6,
                exp: solv_exp,
            };
            total += rigid_pair_energy(&fi, &fj, eps_out);
        }
    }
    total += ion_cluster_deficit_penalty(mols, None, solute.pos, solute.z, ion_indices);
    total += site_quota_deficit_penalty(mols, None, solute.pos, solute.z, site_quotas);
    total += bare_metal_vsepr_thomson_ev(mols, None, solute.pos, solute.z, solute.q, solv_z);
    total
}

/// Deterministic 6-DOF rigid-body coordinate-descent polish (strictly monotone, clash-free).
#[allow(clippy::too_many_arguments)]
fn polish_rigid_cluster(
    solute: &RigidFragment<'_>,
    solv_z: &[i32],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    mols: &[Vec<[f64; 3]>],
    eps_out: f64,
    max_shell_radius: f64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    target_indices: &[usize],
    ion_indices: &[usize],
    exclude_indices: &[usize],
    site_quotas: &[(usize, usize)],
) -> (f64, Vec<Vec<[f64; 3]>>) {
    let n_mols = mols.len();
    if n_mols == 0 {
        return (0.0, Vec::new());
    }
    let mut cur: Vec<Vec<[f64; 3]>> = mols.to_vec();

    let score_mol = |mol: &[[f64; 3]], all_mols: &[Vec<[f64; 3]>], skip_idx: usize| -> f64 {
        let cand_frag = RigidFragment {
            pos: mol,
            z: solv_z,
            q: solv_q,
            c6: solv_c6,
            exp: solv_exp,
        };
        let mut e = rigid_pair_energy(solute, &cand_frag, eps_out);
        if e < CLASH_ENERGY_THRESHOLD_EV {
            for (j, other) in all_mols.iter().enumerate() {
                if j == skip_idx {
                    continue;
                }
                let other_frag = RigidFragment {
                    pos: other,
                    z: solv_z,
                    q: solv_q,
                    c6: solv_c6,
                    exp: solv_exp,
                };
                e += rigid_pair_energy(&other_frag, &cand_frag, eps_out);
                if e >= CLASH_ENERGY_THRESHOLD_EV {
                    return e;
                }
            }
            e += corridor_penalty(mol, corridor_segments, corridor_radius);
            e += outer_wall_penalty(mol, solute.pos, max_shell_radius);
            e += target_focus_penalty(mol, solute.pos, target_indices);
            e += exclude_atom_penalty(mol, solute.pos, solute.z, exclude_indices);
            e += ion_cluster_deficit_penalty(
                all_mols,
                Some((skip_idx, mol)),
                solute.pos,
                solute.z,
                ion_indices,
            );
            e += site_quota_deficit_penalty(
                all_mols,
                Some((skip_idx, mol)),
                solute.pos,
                solute.z,
                site_quotas,
            );
            e += bare_metal_vsepr_thomson_ev(
                all_mols,
                Some((skip_idx, mol)),
                solute.pos,
                solute.z,
                solute.q,
                solv_z,
            );
        }
        e
    };

    const SWEEPS_FULL: [(f64, f64); 3] = [(0.28, 0.28), (0.11, 0.12), (0.045, 0.05)];
    const SWEEPS_LARGE: [(f64, f64); 2] = [(0.24, 0.24), (0.08, 0.09)];
    const AXES: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let sweeps: &[(f64, f64)] = if n_mols > 30 {
        &SWEEPS_LARGE
    } else {
        &SWEEPS_FULL
    };

    for &(dt, da) in sweeps {
        let mut rot_steps = Vec::with_capacity(6);
        for &ax in &AXES {
            rot_steps.push(rodrigues_rotation(ax, da));
            rot_steps.push(rodrigues_rotation(ax, -da));
        }
        for m_idx in 0..n_mols {
            let mut best_e = score_mol(&cur[m_idx], &cur, m_idx);
            let com = mean_pos(&cur[m_idx]);
            let mut nearest_sol = solute.pos[0];
            let mut best_d = f64::INFINITY;
            for &sp in solute.pos {
                let d = dist3(com, sp);
                if d < best_d {
                    best_d = d;
                    nearest_sol = sp;
                }
            }
            let r_vec = [
                com[0] - nearest_sol[0],
                com[1] - nearest_sol[1],
                com[2] - nearest_sol[2],
            ];
            let rn = dot3(r_vec, r_vec).sqrt();
            let r_hat = if rn > 1e-6 {
                [r_vec[0] / rn, r_vec[1] / rn, r_vec[2] / rn]
            } else {
                [1.0, 0.0, 0.0]
            };

            let shifts = [
                [dt, 0.0, 0.0],
                [-dt, 0.0, 0.0],
                [0.0, dt, 0.0],
                [0.0, -dt, 0.0],
                [0.0, 0.0, dt],
                [0.0, 0.0, -dt],
                [dt * r_hat[0], dt * r_hat[1], dt * r_hat[2]],
                [-dt * r_hat[0], -dt * r_hat[1], -dt * r_hat[2]],
            ];
            let mut best_t: Option<Vec<[f64; 3]>> = None;
            let mut e_t = best_e;
            for sh in &shifts {
                let trial: Vec<[f64; 3]> = cur[m_idx]
                    .iter()
                    .map(|p| [p[0] + sh[0], p[1] + sh[1], p[2] + sh[2]])
                    .collect();
                let et = score_mol(&trial, &cur, m_idx);
                if et < e_t - 1e-6 {
                    e_t = et;
                    best_t = Some(trial);
                }
            }
            if let Some(new_mol) = best_t {
                cur[m_idx] = new_mol;
                best_e = e_t;
            }

            let com2 = mean_pos(&cur[m_idx]);
            let mut best_r: Option<Vec<[f64; 3]>> = None;
            let mut e_r = best_e;
            for rm in &rot_steps {
                let trial: Vec<[f64; 3]> = cur[m_idx]
                    .iter()
                    .map(|p| {
                        let dp = [p[0] - com2[0], p[1] - com2[1], p[2] - com2[2]];
                        [
                            dot3(rm[0], dp) + com2[0],
                            dot3(rm[1], dp) + com2[1],
                            dot3(rm[2], dp) + com2[2],
                        ]
                    })
                    .collect();
                let er = score_mol(&trial, &cur, m_idx);
                if er < e_r - 1e-6 {
                    e_r = er;
                    best_r = Some(trial);
                }
            }
            if let Some(new_mol) = best_r {
                cur[m_idx] = new_mol;
            }
        }
    }

    // Recompute exact total cluster energy using the unified objective
    let total = score_cluster_total_with_focus(
        solute,
        solv_z,
        solv_q,
        solv_c6,
        solv_exp,
        &cur,
        eps_out,
        max_shell_radius,
        corridor_segments,
        corridor_radius,
        target_indices,
        ion_indices,
        exclude_indices,
        site_quotas,
    );
    (total, cur)
}

#[allow(clippy::too_many_arguments)]
fn polish_beam_clusters(
    solute: &RigidFragment<'_>,
    solv_z: &[i32],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    clusters: Vec<BeamEntry>,
    eps_out: f64,
    max_shell_radius: f64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    limit: usize,
    target_indices: &[usize],
    ion_indices: &[usize],
    exclude_indices: &[usize],
    site_quotas: &[(usize, usize)],
) -> Vec<BeamEntry> {
    let n_pol = limit.min(clusters.len());
    let head = &clusters[..n_pol];
    let polish_one = |entry: &BeamEntry| -> BeamEntry {
        let e_before = score_cluster_total_with_focus(
            solute,
            solv_z,
            solv_q,
            solv_c6,
            solv_exp,
            &entry.1,
            eps_out,
            max_shell_radius,
            corridor_segments,
            corridor_radius,
            target_indices,
            ion_indices,
            exclude_indices,
            site_quotas,
        );
        let (ep, cp) = polish_rigid_cluster(
            solute,
            solv_z,
            solv_q,
            solv_c6,
            solv_exp,
            &entry.1,
            eps_out,
            max_shell_radius,
            corridor_segments,
            corridor_radius,
            target_indices,
            ion_indices,
            exclude_indices,
            site_quotas,
        );
        if ep <= e_before + 1e-6 {
            (ep, cp)
        } else {
            (e_before, entry.1.clone())
        }
    };
    #[cfg(feature = "rayon")]
    let mut out: Vec<BeamEntry> = {
        use rayon::prelude::*;
        crate::run_in_rayon_pool(|| head.par_iter().map(polish_one).collect())
    };
    #[cfg(not(feature = "rayon"))]
    let mut out: Vec<BeamEntry> = head.iter().map(polish_one).collect();
    for tail_entry in &clusters[n_pol..] {
        let e_tail = score_cluster_total_with_focus(
            solute,
            solv_z,
            solv_q,
            solv_c6,
            solv_exp,
            &tail_entry.1,
            eps_out,
            max_shell_radius,
            corridor_segments,
            corridor_radius,
            target_indices,
            ion_indices,
            exclude_indices,
            site_quotas,
        );
        out.push((e_tail, tail_entry.1.clone()));
    }
    out
}

/// Replica-exchange log-acceptance exponent `(beta_a - beta_b) * (E_a - E_b)` for `T_a < T_b`.
///
/// Positive when the hotter replica `b` holds a lower-energy configuration (`E_b < E_a`),
/// ensuring detailed balance moves low-energy states into the colder replica `a`.
#[inline]
pub fn ptmc_swap_delta(t_a: f64, t_b: f64, e_a: f64, e_b: f64) -> f64 {
    (1.0 / t_a - 1.0 / t_b) * (e_a - e_b)
}

/// Type alias for a single step-by-step growth representative `(k, energy_eV, solvent_coords)`.
pub type GrowthStepTrace = (usize, f64, Vec<Vec<[f64; 3]>>);
pub type TracedPlacementResult = (Vec<(f64, Vec<Vec<[f64; 3]>>)>, Vec<GrowthStepTrace>);

/// Deterministic 4-chain Rayon-parallel Parallel-Tempering Monte Carlo (PT-MC) refinement.
///
/// Each chain runs a 3-temperature replica ladder (`T = [0.04, 0.08, 0.16]` eV) for 24 steps
/// with adjacent replica exchange every 4 steps and deterministic per-chain seed
/// `seed ^ (chain_id * 0x9E3779B97F4A7C15)`. Every proposed move is guarded by
/// `corridor_penalty` and `outer_wall_penalty(max_shell_radius)`.
#[allow(clippy::too_many_arguments)]
pub fn run_parallel_ptmc(
    solute: &RigidFragment<'_>,
    solv_z: &[i32],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    base_solv: &[[f64; 3]],
    beam: &[BeamEntry],
    basins: &[[f64; 3]],
    rots: &[[[f64; 3]; 3]],
    eps_out: f64,
    max_shell_radius: f64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    seed: u64,
) -> Vec<BeamEntry> {
    run_parallel_ptmc_with_targets(
        solute,
        solv_z,
        solv_q,
        solv_c6,
        solv_exp,
        base_solv,
        beam,
        basins,
        rots,
        eps_out,
        max_shell_radius,
        corridor_segments,
        corridor_radius,
        seed,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_parallel_ptmc_with_targets(
    solute: &RigidFragment<'_>,
    solv_z: &[i32],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    base_solv: &[[f64; 3]],
    beam: &[BeamEntry],
    basins: &[[f64; 3]],
    rots: &[[[f64; 3]; 3]],
    eps_out: f64,
    max_shell_radius: f64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    seed: u64,
    target_indices: &[usize],
) -> Vec<BeamEntry> {
    run_parallel_ptmc_with_focus(
        solute,
        solv_z,
        solv_q,
        solv_c6,
        solv_exp,
        base_solv,
        beam,
        basins,
        rots,
        eps_out,
        max_shell_radius,
        corridor_segments,
        corridor_radius,
        seed,
        target_indices,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_parallel_ptmc_with_focus(
    solute: &RigidFragment<'_>,
    solv_z: &[i32],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    base_solv: &[[f64; 3]],
    beam: &[BeamEntry],
    basins: &[[f64; 3]],
    rots: &[[[f64; 3]; 3]],
    eps_out: f64,
    max_shell_radius: f64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    seed: u64,
    target_indices: &[usize],
    ion_indices: &[usize],
) -> Vec<BeamEntry> {
    run_parallel_ptmc_with_constraints(
        solute,
        solv_z,
        solv_q,
        solv_c6,
        solv_exp,
        base_solv,
        beam,
        basins,
        rots,
        eps_out,
        max_shell_radius,
        corridor_segments,
        corridor_radius,
        seed,
        target_indices,
        ion_indices,
        &[],
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
fn run_parallel_ptmc_with_constraints(
    solute: &RigidFragment<'_>,
    solv_z: &[i32],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    base_solv: &[[f64; 3]],
    beam: &[BeamEntry],
    basins: &[[f64; 3]],
    rots: &[[[f64; 3]; 3]],
    eps_out: f64,
    max_shell_radius: f64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    seed: u64,
    target_indices: &[usize],
    ion_indices: &[usize],
    exclude_indices: &[usize],
    site_quotas: &[(usize, usize)],
) -> Vec<BeamEntry> {
    if beam.is_empty() || beam[0].1.is_empty() || base_solv.is_empty() {
        return Vec::new();
    }

    const TEMPS: [f64; 3] = [0.04, 0.08, 0.16];
    const N_CHAINS: usize = 4;
    const N_STEPS: usize = 24;
    const EXCHANGE_EVERY: usize = 4;

    let score_mol = |mol: &[[f64; 3]], all_mols: &[Vec<[f64; 3]>], skip_idx: usize| -> f64 {
        let cand_frag = RigidFragment {
            pos: mol,
            z: solv_z,
            q: solv_q,
            c6: solv_c6,
            exp: solv_exp,
        };
        let mut e = rigid_pair_energy(solute, &cand_frag, eps_out);
        if e < CLASH_ENERGY_THRESHOLD_EV {
            for (j, other) in all_mols.iter().enumerate() {
                if j == skip_idx {
                    continue;
                }
                let other_frag = RigidFragment {
                    pos: other,
                    z: solv_z,
                    q: solv_q,
                    c6: solv_c6,
                    exp: solv_exp,
                };
                e += rigid_pair_energy(&other_frag, &cand_frag, eps_out);
                if e >= CLASH_ENERGY_THRESHOLD_EV {
                    return e;
                }
            }
            e += corridor_penalty(mol, corridor_segments, corridor_radius);
            e += outer_wall_penalty(mol, solute.pos, max_shell_radius);
            e += target_focus_penalty(mol, solute.pos, target_indices);
            e += exclude_atom_penalty(mol, solute.pos, solute.z, exclude_indices);
            e += ion_cluster_deficit_penalty(
                all_mols,
                Some((skip_idx, mol)),
                solute.pos,
                solute.z,
                ion_indices,
            );
            e += site_quota_deficit_penalty(
                all_mols,
                Some((skip_idx, mol)),
                solute.pos,
                solute.z,
                site_quotas,
            );
            e += bare_metal_vsepr_thomson_ev(
                all_mols,
                Some((skip_idx, mol)),
                solute.pos,
                solute.z,
                solute.q,
                solv_z,
            );
        }
        e
    };

    let score_cluster_total = |mols: &[Vec<[f64; 3]>]| -> f64 {
        score_cluster_total_with_focus(
            solute,
            solv_z,
            solv_q,
            solv_c6,
            solv_exp,
            mols,
            eps_out,
            max_shell_radius,
            corridor_segments,
            corridor_radius,
            target_indices,
            ion_indices,
            exclude_indices,
            site_quotas,
        )
    };

    let run_chain = |chain_id: usize| -> Vec<BeamEntry> {
        let chain_seed = seed ^ ((chain_id as u64).wrapping_mul(PTMC_CHAIN_SEED_STRIDE));
        let mut rng = Xoshiro256PlusPlus::from_seed(chain_seed);

        let mut replicas: Vec<BeamEntry> = (0..TEMPS.len())
            .map(|r_idx| {
                let src_idx = (chain_id + r_idx * N_CHAINS) % beam.len();
                let coords = beam[src_idx].1.clone();
                let e0 = score_cluster_total(&coords);
                (e0, coords)
            })
            .collect();

        let mut best_in_chain = replicas
            .iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("non-empty replicas")
            .clone();

        let n_mols_chain = replicas.first().map(|r| r.1.len()).unwrap_or(0);
        let n_steps_eff = N_STEPS.max((n_mols_chain / 2).min(72));
        let mut harvested: Vec<BeamEntry> =
            Vec::with_capacity((n_steps_eff / EXCHANGE_EVERY) * TEMPS.len() + 1);

        for step in 0..n_steps_eff {
            for (r_idx, &kt) in TEMPS.iter().enumerate() {
                let n_mols = replicas[r_idx].1.len();
                if n_mols == 0 {
                    continue;
                }
                let m_idx = rng.next_usize(n_mols);
                let old_e = score_mol(&replicas[r_idx].1[m_idx], &replicas[r_idx].1, m_idx);

                // Note: the 20% basin-hop move is an optimization jump toward 6-channel basins
                // (not equilibrium sampling) combined with local symmetric 6-DOF Metropolis moves.
                let prop_mol: Vec<[f64; 3]> =
                    if rng.next_f64() < 0.20 && !basins.is_empty() && !rots.is_empty() {
                        let b = basins[rng.next_usize(basins.len())];
                        let new_com = [
                            b[0] + 0.35 * rng.next_normal(),
                            b[1] + 0.35 * rng.next_normal(),
                            b[2] + 0.35 * rng.next_normal(),
                        ];
                        let rot = &rots[rng.next_usize(rots.len())];
                        rotate_translate(base_solv, rot, new_com)
                    } else {
                        let old_mol = &replicas[r_idx].1[m_idx];
                        let mol_com = mean_pos(old_mol);
                        let step_scale = if kt <= 0.05 {
                            0.25
                        } else if kt <= 0.10 {
                            0.35
                        } else {
                            0.45
                        };
                        let axis = [rng.next_normal(), rng.next_normal(), rng.next_normal()];
                        let ang = step_scale * rng.next_normal();
                        let r_delta = rodrigues_rotation(axis, ang);
                        let shift = [
                            step_scale * rng.next_normal(),
                            step_scale * rng.next_normal(),
                            step_scale * rng.next_normal(),
                        ];
                        old_mol
                            .iter()
                            .map(|p| {
                                let dp = [p[0] - mol_com[0], p[1] - mol_com[1], p[2] - mol_com[2]];
                                [
                                    dot3(r_delta[0], dp) + mol_com[0] + shift[0],
                                    dot3(r_delta[1], dp) + mol_com[1] + shift[1],
                                    dot3(r_delta[2], dp) + mol_com[2] + shift[2],
                                ]
                            })
                            .collect()
                    };

                let new_e = score_mol(&prop_mol, &replicas[r_idx].1, m_idx);
                if new_e >= CLASH_ENERGY_THRESHOLD_EV && old_e < CLASH_ENERGY_THRESHOLD_EV {
                    continue;
                }
                let (de, exact_after) = if old_e >= CLASH_ENERGY_THRESHOLD_EV {
                    let mut trial_coords = replicas[r_idx].1.clone();
                    trial_coords[m_idx] = prop_mol.clone();
                    let e_tot_new = score_cluster_total(&trial_coords);
                    (e_tot_new - replicas[r_idx].0, Some(e_tot_new))
                } else {
                    (new_e - old_e, None)
                };
                let accept =
                    de < 0.0 || (de < 40.0 * kt && rng.next_f64() < (-de / kt).exp());
                if accept {
                    replicas[r_idx].1[m_idx] = prop_mol;
                    if let Some(e_tot_new) = exact_after {
                        replicas[r_idx].0 = e_tot_new;
                    } else {
                        replicas[r_idx].0 += de;
                    }
                    if replicas[r_idx].0 < best_in_chain.0 {
                        let e_exact = score_cluster_total(&replicas[r_idx].1);
                        replicas[r_idx].0 = e_exact;
                        if e_exact < best_in_chain.0 {
                            best_in_chain = (e_exact, replicas[r_idx].1.clone());
                        }
                    }
                }
            }

            if (step + 1) % EXCHANGE_EVERY == 0 {
                // Recompute exact total energies BEFORE replica-exchange swaps to avoid drift
                for (rep_e, coords) in &mut replicas {
                    let e_exact = score_cluster_total(coords);
                    *rep_e = e_exact;
                    if e_exact < best_in_chain.0 {
                        best_in_chain = (e_exact, coords.clone());
                    }
                }
                // Alternate swap parity (even/odd pairs) for proper replica exchange
                let parity = (step / EXCHANGE_EVERY) % 2;
                let mut a = parity;
                while a + 1 < TEMPS.len() {
                    let ea = replicas[a].0;
                    let eb = replicas[a + 1].0;
                    let delta = ptmc_swap_delta(TEMPS[a], TEMPS[a + 1], ea, eb);
                    if delta >= 0.0 || (delta > -40.0 && rng.next_f64() < delta.exp()) {
                        replicas.swap(a, a + 1);
                    }
                    a += 2;
                }
                for (rep_e, coords) in &replicas {
                    harvested.push((*rep_e, coords.clone()));
                }
            }
        }
        harvested.push(best_in_chain);
        harvested
    };

    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        crate::run_in_rayon_pool(|| (0..N_CHAINS).into_par_iter().flat_map(run_chain).collect())
    }
    #[cfg(not(feature = "rayon"))]
    {
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..N_CHAINS)
                .map(|cid| s.spawn(move || run_chain(cid)))
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("ptmc worker panicked"))
                .collect()
        })
    }
}

/// Run parallel Stage 1-2 beam growth returning `(energy_ev, Vec<solvent_coords>)` clusters.
#[allow(clippy::too_many_arguments)]
pub fn qdock_lite_place(
    solute_z: &[i32],
    solute_pos: &[[f64; 3]],
    solute_q: &[f64],
    solute_c6: &[f64],
    solute_exp: &[f64],
    solv_z: &[i32],
    solv_pos: &[[f64; 3]],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    n_solv: usize,
    eps_out: f64,
    max_shell_radius: f64,
    fast_mode: bool,
) -> Vec<(f64, Vec<Vec<[f64; 3]>>)> {
    qdock_lite_place_with_corridors_seeded(
        solute_z,
        solute_pos,
        solute_q,
        solute_c6,
        solute_exp,
        solv_z,
        solv_pos,
        solv_q,
        solv_c6,
        solv_exp,
        n_solv,
        eps_out,
        max_shell_radius,
        fast_mode,
        42,
        &[],
        2.2,
        2.2,
    )
}

/// Parallel Stage 1-2 beam growth with explicit attack-corridor capsule masking (default seed 42).
#[allow(clippy::too_many_arguments)]
pub fn qdock_lite_place_with_corridors(
    solute_z: &[i32],
    solute_pos: &[[f64; 3]],
    solute_q: &[f64],
    solute_c6: &[f64],
    solute_exp: &[f64],
    solv_z: &[i32],
    solv_pos: &[[f64; 3]],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    n_solv: usize,
    eps_out: f64,
    max_shell_radius: f64,
    fast_mode: bool,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
) -> Vec<(f64, Vec<Vec<[f64; 3]>>)> {
    qdock_lite_place_with_corridors_seeded(
        solute_z,
        solute_pos,
        solute_q,
        solute_c6,
        solute_exp,
        solv_z,
        solv_pos,
        solv_q,
        solv_c6,
        solv_exp,
        n_solv,
        eps_out,
        max_shell_radius,
        fast_mode,
        42,
        corridor_segments,
        corridor_radius,
        2.2,
    )
}

/// Parallel Stage 1-2 beam growth + deterministic 4-chain Rayon PT-MC (when `!fast_mode`)
/// with attack-corridor capsule masking, seed control, and solvent-aware COM exclusion `d_occ`.
#[allow(clippy::too_many_arguments)]
pub fn qdock_lite_place_with_corridors_seeded(
    solute_z: &[i32],
    solute_pos: &[[f64; 3]],
    solute_q: &[f64],
    solute_c6: &[f64],
    solute_exp: &[f64],
    solv_z: &[i32],
    solv_pos: &[[f64; 3]],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    n_solv: usize,
    eps_out: f64,
    max_shell_radius: f64,
    fast_mode: bool,
    seed: u64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    d_occ: f64,
) -> Vec<(f64, Vec<Vec<[f64; 3]>>)> {
    qdock_lite_place_with_corridors_seeded_traced(
        solute_z,
        solute_pos,
        solute_q,
        solute_c6,
        solute_exp,
        solv_z,
        solv_pos,
        solv_q,
        solv_c6,
        solv_exp,
        n_solv,
        eps_out,
        max_shell_radius,
        fast_mode,
        seed,
        corridor_segments,
        corridor_radius,
        d_occ,
    )
    .0
}

/// Same as `qdock_lite_place_with_corridors_seeded`, also returning the step-by-step
/// growth representative trace `[(k, energy_eV, solvent_coords_k), ...]` for `k = 1..n_solv`.
#[allow(clippy::too_many_arguments)]
pub fn qdock_lite_place_with_corridors_seeded_traced(
    solute_z: &[i32],
    solute_pos: &[[f64; 3]],
    solute_q: &[f64],
    solute_c6: &[f64],
    solute_exp: &[f64],
    solv_z: &[i32],
    solv_pos: &[[f64; 3]],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    n_solv: usize,
    eps_out: f64,
    max_shell_radius: f64,
    fast_mode: bool,
    seed: u64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    d_occ: f64,
) -> TracedPlacementResult {
    qdock_lite_place_with_targets_traced(
        solute_z,
        solute_pos,
        solute_q,
        solute_c6,
        solute_exp,
        solv_z,
        solv_pos,
        solv_q,
        solv_c6,
        solv_exp,
        n_solv,
        eps_out,
        max_shell_radius,
        fast_mode,
        seed,
        corridor_segments,
        corridor_radius,
        d_occ,
        &[],
    )
}

/// Reaction-site focused traced Stage 1-2 beam growth + PT-MC + 6-DOF polish.
/// When `target_indices` is non-empty, prioritizes basins, cooperative H-bond seeding,
/// octant diversity, and soft-focus scoring around the specified solute reaction-site atoms.
#[allow(clippy::too_many_arguments)]
pub fn qdock_lite_place_with_targets_traced(
    solute_z: &[i32],
    solute_pos: &[[f64; 3]],
    solute_q: &[f64],
    solute_c6: &[f64],
    solute_exp: &[f64],
    solv_z: &[i32],
    solv_pos: &[[f64; 3]],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    n_solv: usize,
    eps_out: f64,
    max_shell_radius: f64,
    fast_mode: bool,
    seed: u64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    d_occ: f64,
    target_indices: &[usize],
) -> TracedPlacementResult {
    qdock_lite_place_with_focus_traced(
        solute_z,
        solute_pos,
        solute_q,
        solute_c6,
        solute_exp,
        solv_z,
        solv_pos,
        solv_q,
        solv_c6,
        solv_exp,
        n_solv,
        eps_out,
        max_shell_radius,
        fast_mode,
        seed,
        corridor_segments,
        corridor_radius,
        d_occ,
        target_indices,
        &[],
    )
}

/// Extended configuration for fixed-count Stage 1-2 placement (`qdock_lite_place_configured`).
#[derive(Debug, Clone)]
pub struct FixedPlaceConfig<'a> {
    pub solute_z: &'a [i32],
    pub solute_pos: &'a [[f64; 3]],
    pub solute_q: &'a [f64],
    pub solute_c6: &'a [f64],
    pub solute_exp: &'a [f64],
    pub solute_alpha0: Option<&'a [f64]>,
    pub solv_z: &'a [i32],
    pub solv_pos: &'a [[f64; 3]],
    pub solv_q: &'a [f64],
    pub solv_c6: &'a [f64],
    pub solv_exp: &'a [f64],
    pub solv_alpha0: Option<&'a [f64]>,
    pub n_solv: usize,
    pub eps_out: f64,
    pub max_shell_radius: f64,
    pub fast_mode: bool,
    pub seed: u64,
    pub corridor_segments: &'a [([f64; 3], [f64; 3])],
    pub corridor_radius: f64,
    pub d_occ: f64,
    pub target_indices: &'a [usize],
    pub ion_indices: &'a [usize],
    pub exclude_indices: &'a [usize],
    pub site_quotas: &'a [(usize, usize)],
}

/// Reaction-site & detached-ion prioritized Stage 1-2 beam growth + PT-MC + 6-DOF polish.
/// When `ion_indices` is non-empty, allocates first-shell solvents to detached/leaving ions
/// first (3-4 per ion) before filling remaining `target_indices` and outer surface basins.
#[allow(clippy::too_many_arguments)]
pub fn qdock_lite_place_with_focus_traced(
    solute_z: &[i32],
    solute_pos: &[[f64; 3]],
    solute_q: &[f64],
    solute_c6: &[f64],
    solute_exp: &[f64],
    solv_z: &[i32],
    solv_pos: &[[f64; 3]],
    solv_q: &[f64],
    solv_c6: &[f64],
    solv_exp: &[f64],
    n_solv: usize,
    eps_out: f64,
    max_shell_radius: f64,
    fast_mode: bool,
    seed: u64,
    corridor_segments: &[([f64; 3], [f64; 3])],
    corridor_radius: f64,
    d_occ: f64,
    target_indices: &[usize],
    ion_indices: &[usize],
) -> TracedPlacementResult {
    qdock_lite_place_configured(&FixedPlaceConfig {
        solute_z,
        solute_pos,
        solute_q,
        solute_c6,
        solute_exp,
        solute_alpha0: None,
        solv_z,
        solv_pos,
        solv_q,
        solv_c6,
        solv_exp,
        solv_alpha0: None,
        n_solv,
        eps_out,
        max_shell_radius,
        fast_mode,
        seed,
        corridor_segments,
        corridor_radius,
        d_occ,
        target_indices,
        ion_indices,
        exclude_indices: &[],
        site_quotas: &[],
    })
}

/// Full configurable fixed-count Stage 1-2 beam growth + PT-MC + 6-DOF polish supporting
/// optional polarizabilities (`solute_alpha0`, `solv_alpha0`), `exclude_indices`, and `site_quotas`.
pub fn qdock_lite_place_configured(fcfg: &FixedPlaceConfig<'_>) -> TracedPlacementResult {
    let solute_z = fcfg.solute_z;
    let solute_pos = fcfg.solute_pos;
    let solute_q = fcfg.solute_q;
    let solute_c6 = fcfg.solute_c6;
    let solute_exp = fcfg.solute_exp;
    let solv_z = fcfg.solv_z;
    let solv_pos = fcfg.solv_pos;
    let solv_q = fcfg.solv_q;
    let solv_c6 = fcfg.solv_c6;
    let solv_exp = fcfg.solv_exp;
    let n_solv = fcfg.n_solv;
    let eps_out = fcfg.eps_out;
    let max_shell_radius = fcfg.max_shell_radius;
    let fast_mode = fcfg.fast_mode;
    let seed = fcfg.seed;
    let corridor_segments = fcfg.corridor_segments;
    let corridor_radius = fcfg.corridor_radius;
    let d_occ = fcfg.d_occ;
    let target_indices = fcfg.target_indices;
    let ion_indices = fcfg.ion_indices;

    if n_solv == 0 || solute_z.is_empty() || solv_z.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let finite_3d = |pts: &[[f64; 3]]| {
        pts.iter()
            .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
    };
    let finite_1d = |vals: &[f64]| vals.iter().all(|v| v.is_finite());
    if !eps_out.is_finite()
        || !max_shell_radius.is_finite()
        || !corridor_radius.is_finite()
        || !d_occ.is_finite()
        || !finite_3d(solute_pos)
        || !finite_1d(solute_q)
        || !finite_1d(solute_c6)
        || !finite_1d(solute_exp)
        || !finite_3d(solv_pos)
        || !finite_1d(solv_q)
        || !finite_1d(solv_c6)
        || !finite_1d(solv_exp)
        || fcfg.solute_alpha0.is_some_and(|a| a.len() != solute_z.len() || !finite_1d(a))
        || fcfg.solv_alpha0.is_some_and(|a| a.len() != solv_z.len() || !finite_1d(a))
    {
        return (Vec::new(), Vec::new());
    }
    let valid_exclude: Vec<usize> = fcfg
        .exclude_indices
        .iter()
        .copied()
        .filter(|&i| i < solute_pos.len())
        .collect();
    let valid_quotas: Vec<(usize, usize)> = fcfg
        .site_quotas
        .iter()
        .copied()
        .filter(|&(i, c)| i < solute_pos.len() && c > 0)
        .collect();
    let d_occ_eff = d_occ.max(1.8);
    let d_occ_aug = (0.9 * d_occ_eff).max(2.0);
    // Center solvent template at origin
    let com = mean_pos(solv_pos);
    let base_solv: Vec<[f64; 3]> = solv_pos
        .iter()
        .map(|p| [p[0] - com[0], p[1] - com[1], p[2] - com[2]])
        .collect();
    let sol_com = mean_pos(solute_pos);
    let quota_sum: usize = valid_quotas.iter().map(|&(_, c)| c).sum();
    let mut valid_ions: Vec<usize> = ion_indices
        .iter()
        .copied()
        .filter(|&i| i < solute_pos.len() && !valid_exclude.contains(&i))
        .collect();
    if !valid_quotas.is_empty() && quota_sum >= n_solv {
        valid_ions.clear();
    }
    let valid_targets: Vec<usize> = target_indices
        .iter()
        .copied()
        .filter(|&i| i < solute_pos.len() && !valid_exclude.contains(&i))
        .collect();
    let mut focus_union: Vec<usize> = valid_ions.clone();
    for &(q_idx, _) in &valid_quotas {
        if !focus_union.contains(&q_idx) {
            focus_union.push(q_idx);
        }
    }
    for &t in &valid_targets {
        if !focus_union.contains(&t) {
            focus_union.push(t);
        }
    }
    let oct_center = if !valid_ions.is_empty() {
        focus_center(solute_pos, &valid_ions, sol_com)
    } else if !valid_quotas.is_empty() {
        let q_idxs: Vec<usize> = valid_quotas.iter().map(|&(i, _)| i).collect();
        focus_center(solute_pos, &q_idxs, sol_com)
    } else {
        focus_center(solute_pos, &valid_targets, sol_com)
    };
    let target_pos_vec: Vec<[f64; 3]> = focus_union.iter().map(|&i| solute_pos[i]).collect();

    let solute_frag = RigidFragment {
        pos: solute_pos,
        z: solute_z,
        q: solute_q,
        c6: solute_c6,
        exp: solute_exp,
    };

    let max_basins = (if fast_mode { 16 } else { 24 }).max(12 + 2 * n_solv).min(48);
    let active_limit = (if fast_mode { 14 } else { 18 }).max(n_solv + 8).min(max_basins);
    let mut basins = extract_six_channel_basins_with_focus(
        solute_z,
        solute_pos,
        solute_q,
        solute_c6,
        solute_exp,
        max_shell_radius,
        max_basins,
        corridor_segments,
        corridor_radius,
        &focus_union,
        &valid_ions,
    );
    if !valid_exclude.is_empty() {
        let filtered: Vec<[f64; 3]> = basins
            .iter()
            .copied()
            .filter(|&pt| {
                !valid_exclude.iter().any(|&ei| {
                    !focus_union.contains(&ei)
                        && dist3(pt, solute_pos[ei]) < vdw_radius(solute_z[ei]) + 2.05
                })
            })
            .collect();
        if !filtered.is_empty() {
            basins = filtered;
        }
    }
    let active_basins = select_diverse_basins(&basins, oct_center, active_limit);
    let large_cluster = n_solv > 24;
    let rots = hopf_rotations(if large_cluster {
        if fast_mode { 12 } else { 18 }
    } else if fast_mode {
        16
    } else {
        32
    });
    let beam_width = if large_cluster {
        if fast_mode { 4 } else { 8 }
    } else if fast_mode {
        8
    } else {
        16
    };
    let min_diverse = if large_cluster {
        if fast_mode { 3 } else { 6 }
    } else if fast_mode {
        6
    } else {
        10
    };

    let score_best_pose = |pt: [f64; 3], placed: &[Vec<[f64; 3]>]| -> Option<(f64, Vec<[f64; 3]>)> {
        let mut best_e = f64::INFINITY;
        let mut best_c: Option<Vec<[f64; 3]>> = None;
        let field_poses = smart_field_aligned_poses(
            &base_solv,
            solv_z,
            solv_q,
            pt,
            solute_pos,
            solute_z,
            solute_q,
            placed,
        );
        let mut eval_cand = |cand: Vec<[f64; 3]>| {
            let cand_frag = RigidFragment {
                pos: &cand,
                z: solv_z,
                q: solv_q,
                c6: solv_c6,
                exp: solv_exp,
            };
            let mut de = rigid_pair_energy(&solute_frag, &cand_frag, eps_out);
            if de < CLASH_ENERGY_THRESHOLD_EV {
                if let (Some(sol_a0), Some(sv_a0)) = (fcfg.solute_alpha0, fcfg.solv_alpha0) {
                    let ind_single =
                        pair_induction_ev(solute_pos, solute_q, sol_a0, &cand, solv_q, sv_a0);
                    de += 0.35 * ind_single;
                }
                for prev in placed {
                    let prev_frag = RigidFragment {
                        pos: prev,
                        z: solv_z,
                        q: solv_q,
                        c6: solv_c6,
                        exp: solv_exp,
                    };
                    de += rigid_pair_energy(&prev_frag, &cand_frag, eps_out);
                    if de >= CLASH_ENERGY_THRESHOLD_EV {
                        break;
                    }
                }
                if de < CLASH_ENERGY_THRESHOLD_EV {
                    de += corridor_penalty(&cand, corridor_segments, corridor_radius);
                    de += outer_wall_penalty(&cand, solute_pos, max_shell_radius);
                    de += target_focus_penalty(&cand, solute_pos, &valid_targets);
                    de += exclude_atom_penalty(&cand, solute_pos, solute_z, &valid_exclude);
                    de += ion_first_step_penalty(
                        &cand,
                        placed,
                        solute_pos,
                        solute_z,
                        &valid_ions,
                        n_solv,
                    );
                    de += site_quota_step_penalty(
                        &cand,
                        placed,
                        solute_pos,
                        solute_z,
                        &valid_quotas,
                        n_solv,
                    );
                }
            }
            if de < best_e {
                best_e = de;
                best_c = Some(cand);
            }
        };
        for cand in field_poses {
            eval_cand(cand);
        }
        for rot in &rots {
            eval_cand(rotate_translate(&base_solv, rot, pt));
        }
        best_c.map(|c| (best_e, c))
    };

    let eval_beam_entry = |entry: &BeamEntry| -> Vec<BeamEntry> {
        let (cur_e, placed) = entry;
        let mut local_out = Vec::new();
        for &b_pt in &active_basins {
            let near_metal_or_quota = solute_z.iter().enumerate().any(|(mi, &mz)| {
                is_metal_z(mz) && solute_q[mi] >= 0.35 && dist3(b_pt, solute_pos[mi]) <= 2.75
            }) || valid_quotas.iter().any(|&(qi, qc)| {
                qc >= 2 && dist3(b_pt, solute_pos[qi]) <= vdw_radius(solute_z[qi]) + 2.30
            });
            let d_occ_b = if near_metal_or_quota {
                (0.76 * d_occ_eff).clamp(2.05, 2.35)
            } else {
                d_occ_eff
            };
            let occupied = placed.iter().any(|prev| dist3(mean_pos(prev), b_pt) < d_occ_b);
            if occupied {
                continue;
            }
            if let Some((best_e, c)) = score_best_pose(b_pt, placed) {
                if best_e < CLASH_ENERGY_THRESHOLD_EV {
                    let mut next_placed = placed.clone();
                    next_placed.push(c);
                    local_out.push((cur_e + best_e, next_placed));
                }
            }
        }
        if !placed.is_empty() {
            let coop_cap = if large_cluster {
                if fast_mode { 16 } else { 20 }
            } else if fast_mode {
                6
            } else {
                8
            };
            let valid_coop_target = if large_cluster {
                if fast_mode { 4 } else { 6 }
            } else {
                coop_cap
            };
            let coop_pts = cooperative_neighbor_points(
                placed,
                solv_z,
                solv_q,
                solute_pos,
                solute_z,
                solute_q,
                max_shell_radius,
                d_occ_eff,
                corridor_segments,
                corridor_radius,
                coop_cap,
                &focus_union,
            );
            let mut valid_coop = 0usize;
            for c_pt in coop_pts {
                if let Some((best_e, c)) = score_best_pose(c_pt, placed) {
                    if best_e < CLASH_ENERGY_THRESHOLD_EV {
                        let mut next_placed = placed.clone();
                        next_placed.push(c);
                        local_out.push((cur_e + best_e, next_placed));
                        valid_coop += 1;
                        if valid_coop >= valid_coop_target {
                            break;
                        }
                    }
                }
            }
        }
        local_out
    };

    let aug_dirs = fibonacci_unit_sphere(if n_solv > 16 { 64 } else { 16 });
    let mut beam: Vec<BeamEntry> = vec![(0.0, Vec::new())];
    let mut growth_trace: Vec<GrowthStepTrace> = Vec::with_capacity(n_solv);
    for step_idx in 0..n_solv {
        if beam.is_empty() {
            break;
        }
        #[cfg(feature = "rayon")]
        let mut next_beam: Vec<BeamEntry> = {
            use rayon::prelude::*;
            crate::run_in_rayon_pool(|| beam.par_iter().flat_map(eval_beam_entry).collect())
        };
        #[cfg(not(feature = "rayon"))]
        let mut next_beam: Vec<BeamEntry> = if beam.len() > 1 {
            std::thread::scope(|s| {
                let handles: Vec<_> = beam
                    .iter()
                    .map(|entry| s.spawn(|| eval_beam_entry(entry)))
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().expect("qdock worker panicked"))
                    .collect()
            })
        } else {
            beam.iter().flat_map(eval_beam_entry).collect()
        };

        let mut deduped = dedupe_beam_entries(next_beam.clone(), 0.75);

        // Angularly stratified radial-shell augmentation whenever normal basins/coop under-populate diversity
        if deduped.len() < min_diverse {
            let r_outer = (max_shell_radius - 0.15).max(2.6).min(max_shell_radius);
            let multi_shell = n_solv > 16 || max_shell_radius > 5.8;
            let aug_radii: Vec<f64> = if multi_shell {
                // Scan inside-out from inner shell to r_outer so multi-shell / bulky droplets pack densely without hollow gaps
                let dr = (0.55 * d_occ_eff).clamp(1.20, 1.85);
                let mut shells = Vec::new();
                let mut r_s = 2.6_f64.min(r_outer);
                while r_s < r_outer - 0.25 {
                    shells.push(r_s);
                    r_s += dr;
                }
                shells.push(r_outer);
                shells
            } else {
                let r_mid = (max_shell_radius - 0.75).max(2.4).min(r_outer);
                if (r_outer - r_mid).abs() > 0.30 {
                    vec![r_outer, r_mid]
                } else {
                    vec![r_outer]
                }
            };

            let aug_target = beam_width * 3;
            let mut aug_added = 0usize;
            let aug_anchor_pos: &[[f64; 3]] = if !target_pos_vec.is_empty() && n_solv <= 16 {
                &target_pos_vec
            } else {
                solute_pos
            };
            'shell_loop: for &r_shell in &aug_radii {
                for d_idx in 0..aug_dirs.len() {
                    let shift = (d_idx + step_idx * 5) % aug_dirs.len();
                    let dir = aug_dirs[shift];
                    let pt = ray_surface_point(aug_anchor_pos, dir, r_shell);
                    let in_corridor = corridor_segments
                        .iter()
                        .any(|&(a, b)| point_to_segment_dist(pt, a, b) < corridor_radius);
                    if in_corridor {
                        continue;
                    }
                    if valid_exclude.iter().any(|&ei| {
                        !focus_union.contains(&ei)
                            && dist3(pt, solute_pos[ei]) < vdw_radius(solute_z[ei]) + 2.35
                    }) {
                        continue;
                    }
                    // Try up to 3 beam parents along this ray until a clash-free placement is found.
                    let mut tried = 0usize;
                    for off in 0..beam.len() {
                        let (cur_e, placed) = &beam[(d_idx + off) % beam.len()];
                        if placed.iter().any(|prev| dist3(mean_pos(prev), pt) < d_occ_aug) {
                            continue;
                        }
                        tried += 1;
                        if let Some((best_e, cand)) = score_best_pose(pt, placed) {
                            if best_e < CLASH_ENERGY_THRESHOLD_EV {
                                let mut next_placed = placed.clone();
                                next_placed.push(cand);
                                next_beam.push((cur_e + best_e, next_placed));
                                aug_added += 1;
                                break;
                            }
                        }
                        if tried >= 3 {
                            break;
                        }
                    }
                    if multi_shell && aug_added >= aug_target {
                        break 'shell_loop;
                    }
                }
            }
            deduped = dedupe_beam_entries(next_beam.clone(), 0.75);
            if deduped.len() < min_diverse {
                deduped = dedupe_beam_entries(next_beam, 0.35);
            }
        }

        // Last-resort guarantee: scan multiple shells & prefer clash-free, corridor-safe placements
        if deduped.is_empty() && !beam.is_empty() {
            let r_outer = (max_shell_radius - 0.10).max(2.8);
            let mut fb_shells = vec![r_outer];
            if r_outer > 4.2 {
                fb_shells.insert(0, (r_outer - 1.4).max(2.8));
                fb_shells.insert(0, (r_outer - 2.8).max(2.8));
            }
            for &r_shell in &fb_shells {
                for (d_idx, &dir) in aug_dirs.iter().enumerate() {
                    let (cur_e, placed) = &beam[d_idx % beam.len()];
                    let pt = ray_surface_point(solute_pos, dir, r_shell);
                    let in_corridor = corridor_segments
                        .iter()
                        .any(|&(a, b)| point_to_segment_dist(pt, a, b) < corridor_radius);
                    if in_corridor {
                        continue;
                    }
                    if placed.iter().any(|prev| dist3(mean_pos(prev), pt) < d_occ_aug) {
                        continue;
                    }
                    if let Some((best_e, cand)) = score_best_pose(pt, placed) {
                        if best_e < CLASH_ENERGY_THRESHOLD_EV {
                            let mut next_placed = placed.clone();
                            next_placed.push(cand);
                            deduped.push((cur_e + best_e, next_placed));
                            if deduped.len() >= min_diverse.max(4) {
                                break;
                            }
                        }
                    }
                }
                if !deduped.is_empty() {
                    break;
                }
            }
            if deduped.is_empty() {
                for (d_idx, &dir) in aug_dirs.iter().take(min_diverse.max(8)).enumerate() {
                    let (cur_e, placed) = &beam[d_idx % beam.len()];
                    let pt = ray_surface_point(solute_pos, dir, r_outer);
                    if let Some((best_e, cand)) = score_best_pose(pt, placed) {
                        let mut next_placed = placed.clone();
                        next_placed.push(cand);
                        deduped.push((cur_e + best_e, next_placed));
                    }
                }
            }
        }

        let keep_energy_first = if step_idx + 1 < n_solv { 2 } else { 1 };
        beam = select_diverse_beam(deduped, oct_center, beam_width, keep_energy_first);
        if let Some((e_rep, coords_rep)) = beam.first() {
            if coords_rep.len() == step_idx + 1 {
                growth_trace.push((step_idx + 1, *e_rep, coords_rep.clone()));
            }
        }
    }

    // Inject canonical VSEPR polyhedral coordination shells for bare metal cations
    // (k = 2 linear, 3 trigonal planar, 4 tetrahedral, 5 TBP + sq-pyr, 6 octahedral)
    // gated to compact non-aromatic O/N-donor solvents (`n_sv <= 10`, `Li+` capped at `<= 4`).
    let mut vsepr_seeds: Vec<Vec<Vec<[f64; 3]>>> = Vec::new();
    let max_vsepr_coord = if !solute_z.is_empty() && solute_z[0] == 3 {
        4
    } else {
        6
    };
    if solute_z.len() == 1
        && is_metal_z(solute_z[0])
        && solute_q[0] >= 0.35
        && (2..=max_vsepr_coord).contains(&n_solv)
        && valid_exclude.is_empty()
        && is_compact_non_aromatic_on_solvent(solv_z, &base_solv)
    {
        let r_coord = match solute_z[0] {
            3 => 1.96,
            12 | 25 | 26 | 27 | 28 | 29 | 30 => 2.08,
            11 => 2.36,
            20 => 2.40,
            19 => 2.74,
            _ => (covalent_radius(solute_z[0]) + 0.82).clamp(2.00, 2.65),
        };
        let r_tilt = rodrigues_rotation([0.52, 0.71, 0.47], 0.62);
        let rot_v = |v: [f64; 3]| -> [f64; 3] {
            [dot3(r_tilt[0], v), dot3(r_tilt[1], v), dot3(r_tilt[2], v)]
        };
        let s3 = 1.0 / 3.0_f64.sqrt();
        let c120 = -0.5_f64;
        let s120 = 0.866_025_403_784_438_6_f64;
        let templates: Vec<Vec<[f64; 3]>> = match n_solv {
            2 => vec![vec![rot_v([1.0, 0.0, 0.0]), rot_v([-1.0, 0.0, 0.0])]],
            3 => vec![vec![
                rot_v([1.0, 0.0, 0.0]),
                rot_v([c120, s120, 0.0]),
                rot_v([c120, -s120, 0.0]),
            ]],
            4 => vec![vec![
                rot_v([s3, s3, s3]),
                rot_v([s3, -s3, -s3]),
                rot_v([-s3, s3, -s3]),
                rot_v([-s3, -s3, s3]),
            ]],
            5 => vec![
                // Trigonal bipyramidal (TBP)
                vec![
                    rot_v([0.0, 0.0, 1.0]),
                    rot_v([0.0, 0.0, -1.0]),
                    rot_v([1.0, 0.0, 0.0]),
                    rot_v([c120, s120, 0.0]),
                    rot_v([c120, -s120, 0.0]),
                ],
                // Square pyramidal (sq-pyr)
                vec![
                    rot_v([0.0, 0.0, 1.0]),
                    rot_v([0.985, 0.0, -0.174]),
                    rot_v([-0.985, 0.0, -0.174]),
                    rot_v([0.0, 0.985, -0.174]),
                    rot_v([0.0, -0.985, -0.174]),
                ],
            ],
            6 => vec![vec![
                rot_v([1.0, 0.0, 0.0]),
                rot_v([-1.0, 0.0, 0.0]),
                rot_v([0.0, 1.0, 0.0]),
                rot_v([0.0, -1.0, 0.0]),
                rot_v([0.0, 0.0, 1.0]),
                rot_v([0.0, 0.0, -1.0]),
            ]],
            _ => Vec::new(),
        };
        let p_m = solute_pos[0];
        for dirs in templates {
            let mut placed_v = Vec::with_capacity(n_solv);
            let mut ok = true;
            for dir in dirs {
                let pt = [
                    p_m[0] + r_coord * dir[0],
                    p_m[1] + r_coord * dir[1],
                    p_m[2] + r_coord * dir[2],
                ];
                if corridor_segments
                    .iter()
                    .any(|&(a, b)| point_to_segment_dist(pt, a, b) < corridor_radius)
                {
                    ok = false;
                    break;
                }
                if let Some((e_v, cand_v)) = score_best_pose(pt, &placed_v) {
                    if e_v < CLASH_ENERGY_THRESHOLD_EV {
                        placed_v.push(cand_v);
                    } else {
                        ok = false;
                        break;
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && placed_v.len() == n_solv {
                beam.push((0.0, placed_v.clone()));
                vsepr_seeds.push(placed_v);
            }
        }
    }

    // Unify beam energies with the exact cluster total objective before PT-MC and 6-DOF polish
    // so beam, PT-MC, and polish all rank on identical energy scales (including exclude_indices & site_quotas).
    if !beam.is_empty() {
        for (e_slot, coords) in &mut beam {
            *e_slot = score_cluster_total_with_focus(
                &solute_frag,
                solv_z,
                solv_q,
                solv_c6,
                solv_exp,
                coords,
                eps_out,
                max_shell_radius,
                corridor_segments,
                corridor_radius,
                &valid_targets,
                &valid_ions,
                &valid_exclude,
                &valid_quotas,
            );
        }
        beam.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    if !fast_mode && !beam.is_empty() {
        let ptmc = run_parallel_ptmc_with_constraints(
            &solute_frag,
            solv_z,
            solv_q,
            solv_c6,
            solv_exp,
            &base_solv,
            &beam,
            &basins,
            &rots,
            eps_out,
            max_shell_radius,
            corridor_segments,
            corridor_radius,
            seed,
            &valid_targets,
            &valid_ions,
            &valid_exclude,
            &valid_quotas,
        );
        let mut combined = beam;
        combined.extend(ptmc);
        for vs in &vsepr_seeds {
            let ev = score_cluster_total_with_focus(
                &solute_frag,
                solv_z,
                solv_q,
                solv_c6,
                solv_exp,
                vs,
                eps_out,
                max_shell_radius,
                corridor_segments,
                corridor_radius,
                &valid_targets,
                &valid_ions,
                &valid_exclude,
                &valid_quotas,
            );
            combined.push((ev, vs.clone()));
        }
        let deduped = dedupe_beam_entries(combined, 0.65);
        let ptmc_cap = if large_cluster { beam_width } else { 24 };
        beam = select_diverse_beam(deduped, oct_center, ptmc_cap, 1);
    }
    if !beam.is_empty() {
        let pol_lim = if large_cluster {
            if fast_mode { 4 } else { 8 }
        } else if fast_mode {
            10
        } else {
            20
        };
        let polished = polish_beam_clusters(
            &solute_frag,
            solv_z,
            solv_q,
            solv_c6,
            solv_exp,
            beam,
            eps_out,
            max_shell_radius,
            corridor_segments,
            corridor_radius,
            pol_lim,
            &valid_targets,
            &valid_ions,
            &valid_exclude,
            &valid_quotas,
        );
        let deduped = dedupe_beam_entries(polished, 0.55);
        let final_cap = if large_cluster || fast_mode { beam_width } else { 24 };
        beam = select_diverse_beam(deduped, oct_center, final_cap, 1);
        if let (Some(last_t), Some((e_best, c_best))) = (growth_trace.last_mut(), beam.first()) {
            if last_t.0 == n_solv && c_best.len() == n_solv {
                last_t.1 = *e_best;
                last_t.2 = c_best.clone();
            }
        }
    }
    (beam, growth_trace)
}

/// Configuration for physics-grounded incremental `qdock_lite_place_auto`.
#[derive(Debug, Clone)]
pub struct AutoPlaceConfig<'a> {
    pub solute_z: &'a [i32],
    pub solute_pos: &'a [[f64; 3]],
    pub solute_q: &'a [f64],
    pub solute_alpha0: &'a [f64],
    pub solute_c6: &'a [f64],
    pub solute_exp: &'a [f64],
    pub solv_z: &'a [i32],
    pub solv_pos: &'a [[f64; 3]],
    pub solv_q: &'a [f64],
    pub solv_alpha0: &'a [f64],
    pub solv_c6: &'a [f64],
    pub solv_exp: &'a [f64],
    pub n_min: usize,
    pub n_max: usize,
    pub polar_bridge_cap: usize,
    pub eps_out: f64,
    pub max_shell_radius: f64,
    pub d_occ: f64,
    pub e_gb_solv1: f64,
    pub e_dim_vdw: f64,
    pub tau_dir: f64,
    pub tau_tr: f64,
    pub fast_mode: bool,
    pub seed: u64,
    pub corridor_segments: &'a [([f64; 3], [f64; 3])],
    pub corridor_radius: f64,
    pub polar_anchors: &'a [[f64; 3]],
    pub target_indices: &'a [usize],
    pub ion_indices: &'a [usize],
}

/// Output of `qdock_lite_place_auto`.
#[derive(Debug, Clone)]
pub struct AutoPlaceResult {
    pub resolved_count: usize,
    pub stop_reason: String,
    pub direct_curve: Vec<f64>,
    pub marginal_curve: Vec<f64>,
    pub clusters: Vec<(f64, Vec<Vec<[f64; 3]>>)>,
    pub growth_trace: Vec<GrowthStepTrace>,
}

/// Size-aware incremental Stage 1-2 auto-count placement with marginal-stabilization stopping
/// and deterministic 4-chain Rayon PT-MC refinement (when `!fast_mode`).
pub fn qdock_lite_place_auto(cfg: &AutoPlaceConfig<'_>) -> AutoPlaceResult {
    let n_max = cfg.n_max;
    let n_min = cfg.n_min.min(n_max);
    if n_max == 0 || cfg.solute_z.is_empty() || cfg.solv_z.is_empty() {
        return AutoPlaceResult {
            resolved_count: 0,
            stop_reason: "n_max_reached".to_string(),
            direct_curve: Vec::new(),
            marginal_curve: Vec::new(),
            clusters: Vec::new(),
            growth_trace: Vec::new(),
        };
    }
    let finite_3d = |pts: &[[f64; 3]]| {
        pts.iter()
            .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
    };
    let finite_1d = |vals: &[f64]| vals.iter().all(|v| v.is_finite());
    if !cfg.eps_out.is_finite()
        || !cfg.max_shell_radius.is_finite()
        || !cfg.d_occ.is_finite()
        || !cfg.e_gb_solv1.is_finite()
        || !cfg.e_dim_vdw.is_finite()
        || !cfg.tau_dir.is_finite()
        || !cfg.tau_tr.is_finite()
        || !cfg.corridor_radius.is_finite()
        || !finite_3d(cfg.solute_pos)
        || !finite_1d(cfg.solute_q)
        || !finite_1d(cfg.solute_alpha0)
        || !finite_1d(cfg.solute_c6)
        || !finite_1d(cfg.solute_exp)
        || !finite_3d(cfg.solv_pos)
        || !finite_1d(cfg.solv_q)
        || !finite_1d(cfg.solv_alpha0)
        || !finite_1d(cfg.solv_c6)
        || !finite_1d(cfg.solv_exp)
    {
        return AutoPlaceResult {
            resolved_count: 0,
            stop_reason: "invalid_non_finite_input".to_string(),
            direct_curve: Vec::new(),
            marginal_curve: Vec::new(),
            clusters: Vec::new(),
            growth_trace: Vec::new(),
        };
    }

    let d_occ_eff = cfg.d_occ.max(1.8);
    let d_occ_aug = (0.9 * d_occ_eff).max(2.0);
    let com = mean_pos(cfg.solv_pos);
    let base_solv: Vec<[f64; 3]> = cfg
        .solv_pos
        .iter()
        .map(|p| [p[0] - com[0], p[1] - com[1], p[2] - com[2]])
        .collect();
    let sol_com = mean_pos(cfg.solute_pos);
    let valid_targets: Vec<usize> = cfg
        .target_indices
        .iter()
        .copied()
        .filter(|&i| i < cfg.solute_pos.len())
        .collect();
    let valid_ions: Vec<usize> = cfg
        .ion_indices
        .iter()
        .copied()
        .filter(|&i| i < cfg.solute_pos.len())
        .collect();
    let oct_center = focus_center(
        cfg.solute_pos,
        if !valid_ions.is_empty() {
            &valid_ions
        } else {
            &valid_targets
        },
        sol_com,
    );
    let mut focus_union: Vec<usize> = Vec::with_capacity(valid_ions.len() + valid_targets.len());
    for &idx in valid_ions.iter().chain(valid_targets.iter()) {
        if !focus_union.contains(&idx) {
            focus_union.push(idx);
        }
    }
    let focus_pos_vec: Vec<[f64; 3]> = focus_union.iter().map(|&i| cfg.solute_pos[i]).collect();

    let solute_frag = RigidFragment {
        pos: cfg.solute_pos,
        z: cfg.solute_z,
        q: cfg.solute_q,
        c6: cfg.solute_c6,
        exp: cfg.solute_exp,
    };

    let max_basins = (if cfg.fast_mode { 20 } else { 24 })
        .max(12 + 2 * n_max)
        .min(48);
    let active_limit = (if cfg.fast_mode { 14 } else { 18 }).max(n_max + 8);

    let stage1a_basins = extract_six_channel_basins_with_focus(
        cfg.solute_z,
        cfg.solute_pos,
        cfg.solute_q,
        cfg.solute_c6,
        cfg.solute_exp,
        cfg.max_shell_radius,
        max_basins,
        cfg.corridor_segments,
        cfg.corridor_radius,
        &valid_targets,
        &valid_ions,
    );

    // Prepend corridor-filtered polar anchors as high-priority basin seeds
    let mut combined_basins: Vec<[f64; 3]> = Vec::with_capacity(max_basins);
    for &pt in cfg.polar_anchors {
        if combined_basins.len() >= max_basins {
            break;
        }
        let in_corridor = cfg
            .corridor_segments
            .iter()
            .any(|&(a, b)| point_to_segment_dist(pt, a, b) < cfg.corridor_radius);
        if !in_corridor {
            combined_basins.push(pt);
        }
    }
    for &pt in &stage1a_basins {
        if combined_basins.len() >= max_basins {
            break;
        }
        if combined_basins.iter().any(|b| dist3(*b, pt) < 1.35) {
            continue;
        }
        combined_basins.push(pt);
    }

    let active_basins = select_diverse_basins(
        &combined_basins,
        oct_center,
        active_limit.min(combined_basins.len().max(1)),
    );
    let rots = hopf_rotations(if cfg.fast_mode { 24 } else { 48 });
    let beam_width = if cfg.fast_mode { 8 } else { 16 };
    let min_diverse = if cfg.fast_mode { 6 } else { 10 };

    // Returns (de_reg, de_raw, coords)
    let score_best_pose_auto =
        |pt: [f64; 3], placed: &[Vec<[f64; 3]>]| -> Option<(f64, f64, Vec<[f64; 3]>)> {
            let mut best_reg = f64::INFINITY;
            let mut best_raw = f64::INFINITY;
            let mut best_c: Option<Vec<[f64; 3]>> = None;
            let field_poses = smart_field_aligned_poses(
                &base_solv,
                cfg.solv_z,
                cfg.solv_q,
                pt,
                cfg.solute_pos,
                cfg.solute_z,
                cfg.solute_q,
                placed,
            );
            let mut eval_cand = |cand: Vec<[f64; 3]>| {
                let cand_frag = RigidFragment {
                    pos: &cand,
                    z: cfg.solv_z,
                    q: cfg.solv_q,
                    c6: cfg.solv_c6,
                    exp: cfg.solv_exp,
                };
                let (e_vdw_sol, e_pol_sol) =
                    rigid_pair_energy_decomposed(&solute_frag, &cand_frag, cfg.eps_out);
                let e_sol = e_vdw_sol + e_pol_sol;
                let (de_reg, de_raw) = if e_sol < CLASH_ENERGY_THRESHOLD_EV {
                    let mut e_ss = 0.0;
                    let mut e_ss_reg = 0.0;
                    for prev in placed {
                        let prev_frag = RigidFragment {
                            pos: prev,
                            z: cfg.solv_z,
                            q: cfg.solv_q,
                            c6: cfg.solv_c6,
                            exp: cfg.solv_exp,
                        };
                        let e_ij = rigid_pair_energy(&prev_frag, &cand_frag, cfg.eps_out);
                        e_ss += e_ij;
                        e_ss_reg += if e_ij >= 0.0 {
                            e_ij
                        } else {
                            AUTO_GAMMA_COOP * e_ij
                        };
                        if e_ss >= CLASH_ENERGY_THRESHOLD_EV {
                            break;
                        }
                    }
                    let pen = corridor_penalty(&cand, cfg.corridor_segments, cfg.corridor_radius)
                        + outer_wall_penalty(&cand, cfg.solute_pos, cfg.max_shell_radius);
                    let focus_pen = target_focus_penalty(&cand, cfg.solute_pos, &valid_targets)
                        + ion_first_step_penalty(
                            &cand,
                            placed,
                            cfg.solute_pos,
                            cfg.solute_z,
                            &valid_ions,
                            n_max,
                        );
                    let reg = (e_vdw_sol - AUTO_C_VDW * cfg.e_dim_vdw) + e_pol_sol + e_ss_reg + pen + focus_pen;
                    let raw = e_sol + e_ss + pen + focus_pen;
                    (reg, raw)
                } else {
                    (e_sol, e_sol)
                };
                if de_reg < best_reg {
                    best_reg = de_reg;
                    best_raw = de_raw;
                    best_c = Some(cand);
                }
            };
            for cand in field_poses {
                eval_cand(cand);
            }
            for rot in &rots {
                eval_cand(rotate_translate(&base_solv, rot, pt));
            }
            best_c.map(|c| (best_reg, best_raw, c))
        };

    let eval_beam_entry_auto = |entry: &ScoredCluster| -> Vec<ScoredCluster> {
        let mut local_out = Vec::new();
        for &b_pt in &active_basins {
            let occupied = entry
                .placed
                .iter()
                .any(|prev| dist3(mean_pos(prev), b_pt) < d_occ_eff);
            if occupied {
                continue;
            }
            if let Some((de_reg, de_raw, c)) = score_best_pose_auto(b_pt, &entry.placed) {
                if de_raw < CLASH_ENERGY_THRESHOLD_EV {
                    let mut next_placed = entry.placed.clone();
                    next_placed.push(c);
                    local_out.push(ScoredCluster {
                        rank_e: entry.rank_e + de_reg,
                        raw_e: entry.raw_e + de_raw,
                        placed: next_placed,
                    });
                }
            }
        }
        let next_k = entry.placed.len() + 1;
        if !entry.placed.is_empty() && next_k <= cfg.polar_bridge_cap {
            let coop_pts = cooperative_neighbor_points(
                &entry.placed,
                cfg.solv_z,
                cfg.solv_q,
                cfg.solute_pos,
                cfg.solute_z,
                cfg.solute_q,
                cfg.max_shell_radius,
                d_occ_eff,
                cfg.corridor_segments,
                cfg.corridor_radius,
                if cfg.fast_mode { 6 } else { 8 },
                &focus_union,
            );
            for c_pt in coop_pts {
                if let Some((de_reg, de_raw, c)) = score_best_pose_auto(c_pt, &entry.placed) {
                    if de_raw < CLASH_ENERGY_THRESHOLD_EV {
                        let mut next_placed = entry.placed.clone();
                        next_placed.push(c);
                        local_out.push(ScoredCluster {
                            rank_e: entry.rank_e + de_reg,
                            raw_e: entry.raw_e + de_raw,
                            placed: next_placed,
                        });
                    }
                }
            }
        }
        local_out
    };

    let e_gb_solute0 = multipole_gk_eval(
        cfg.solute_z,
        cfg.solute_pos,
        cfg.solute_q,
        None,
        cfg.eps_out,
        OBC2_SURFACE_TENSION,
    )
    .energy_ev;

    // Permutation-invariant `(e_tot_excess, weakest_e_dir, worst_min_clear)` for multi-parent beam.
    let eval_cluster_excess_metrics = |mols: &[Vec<[f64; 3]>]| -> (f64, f64, f64) {
        let k_cur = mols.len();
        let n_sol = cfg.solute_z.len();
        let n_sv = cfg.solv_z.len();
        let mut e_sol_ex_sum = 0.0;
        let mut e_ss_reg_sum = 0.0;
        let mut weakest_dir = f64::NEG_INFINITY;
        let mut worst_clear = 0.0_f64;

        let mut dir_pos = Vec::with_capacity(n_sol + n_sv);
        let mut dir_q = Vec::with_capacity(n_sol + n_sv);
        let mut dir_alpha = Vec::with_capacity(n_sol + n_sv);
        let mut dir_fids = Vec::with_capacity(n_sol + n_sv);
        dir_q.extend_from_slice(cfg.solute_q);
        dir_q.extend_from_slice(cfg.solv_q);
        dir_alpha.extend_from_slice(cfg.solute_alpha0);
        dir_alpha.extend_from_slice(cfg.solv_alpha0);
        dir_fids.resize(n_sol, 0_i32);
        dir_fids.resize(n_sol + n_sv, 1_i32);

        for (j_idx, c_j) in mols.iter().enumerate() {
            let frag_j = RigidFragment {
                pos: c_j,
                z: cfg.solv_z,
                q: cfg.solv_q,
                c6: cfg.solv_c6,
                exp: cfg.solv_exp,
            };
            let (ev_j, ep_j) = rigid_pair_energy_decomposed(&solute_frag, &frag_j, cfg.eps_out);
            let e_vdw_ex_j = ev_j - AUTO_C_VDW * cfg.e_dim_vdw;
            e_sol_ex_sum += e_vdw_ex_j + ep_j;

            dir_pos.clear();
            dir_pos.extend_from_slice(cfg.solute_pos);
            dir_pos.extend_from_slice(c_j);
            let e_ind_j = compute_induction_ev(&dir_pos, &dir_q, &dir_alpha, &dir_fids);
            let e_dir_j = e_vdw_ex_j.min(5.0) + ep_j + e_ind_j;
            if e_dir_j > weakest_dir {
                weakest_dir = e_dir_j;
            }

            let clr_j =
                min_solute_solvent_vdw_clearance(cfg.solute_z, cfg.solute_pos, cfg.solv_z, c_j);
            if clr_j > worst_clear {
                worst_clear = clr_j;
            }

            for prev_j in &mols[..j_idx] {
                let prev_frag = RigidFragment {
                    pos: prev_j,
                    z: cfg.solv_z,
                    q: cfg.solv_q,
                    c6: cfg.solv_c6,
                    exp: cfg.solv_exp,
                };
                let e_ij = rigid_pair_energy(&prev_frag, &frag_j, cfg.eps_out);
                e_ss_reg_sum += if e_ij >= 0.0 {
                    e_ij
                } else {
                    AUTO_GAMMA_COOP * e_ij
                };
            }
        }

        let n_tot = n_sol + k_cur * n_sv;
        let mut full_z = Vec::with_capacity(n_tot);
        let mut full_pos = Vec::with_capacity(n_tot);
        let mut full_q = Vec::with_capacity(n_tot);
        let mut full_alpha = Vec::with_capacity(n_tot);
        let mut frag_ids = Vec::with_capacity(n_tot);

        full_z.extend_from_slice(cfg.solute_z);
        full_pos.extend_from_slice(cfg.solute_pos);
        full_q.extend_from_slice(cfg.solute_q);
        full_alpha.extend_from_slice(cfg.solute_alpha0);
        frag_ids.resize(n_sol, 0_i32);

        for (m_idx, mol) in mols.iter().enumerate() {
            full_z.extend_from_slice(cfg.solv_z);
            full_pos.extend_from_slice(mol);
            full_q.extend_from_slice(cfg.solv_q);
            full_alpha.extend_from_slice(cfg.solv_alpha0);
            frag_ids.resize(frag_ids.len() + n_sv, (m_idx + 1) as i32);
        }

        let e_ind_tot = if k_cur == 0 {
            0.0
        } else {
            compute_induction_ev(&full_pos, &full_q, &full_alpha, &frag_ids)
        };
        let e_gb_tot = multipole_gk_eval(
            &full_z,
            &full_pos,
            &full_q,
            None,
            cfg.eps_out,
            OBC2_SURFACE_TENSION,
        )
        .energy_ev;
        let gb_desolv_tot = (e_gb_tot - e_gb_solute0 - (k_cur as f64) * cfg.e_gb_solv1).max(0.0);
        let e_tot_ex = e_sol_ex_sum + e_ss_reg_sum + e_ind_tot + AUTO_LAM_GB * gb_desolv_tot;
        (e_tot_ex, weakest_dir, worst_clear)
    };

    let aug_dirs = fibonacci_unit_sphere(16);
    let mut beam: Vec<ScoredCluster> = vec![ScoredCluster {
        rank_e: 0.0,
        raw_e: 0.0,
        placed: Vec::new(),
    }];

    let mut e_excess_prev = 0.0_f64;
    let mut direct_curve: Vec<f64> = Vec::with_capacity(n_max);
    let mut marginal_curve: Vec<f64> = Vec::with_capacity(n_max);
    let mut growth_trace: Vec<GrowthStepTrace> = Vec::with_capacity(n_max);
    let mut resolved_count = 0usize;
    let mut stop_reason = "n_max_reached".to_string();

    for step_idx in 0..n_max {
        let k = step_idx + 1;

        #[cfg(feature = "rayon")]
        let mut next_beam: Vec<ScoredCluster> = {
            use rayon::prelude::*;
            crate::run_in_rayon_pool(|| beam.par_iter().flat_map(eval_beam_entry_auto).collect())
        };
        #[cfg(not(feature = "rayon"))]
        let mut next_beam: Vec<ScoredCluster> = if beam.len() > 1 {
            std::thread::scope(|s| {
                let handles: Vec<_> = beam
                    .iter()
                    .map(|entry| s.spawn(|| eval_beam_entry_auto(entry)))
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().expect("qdock auto worker panicked"))
                    .collect()
            })
        } else {
            beam.iter().flat_map(eval_beam_entry_auto).collect()
        };

        let mut deduped = dedupe_scored_clusters(next_beam.clone(), 0.75);

        if deduped.len() < min_diverse {
            let r_outer = (cfg.max_shell_radius - 0.15)
                .max(2.6)
                .min(cfg.max_shell_radius);
            let multi_shell_auto = n_max > 16 || cfg.max_shell_radius > 5.8;
            let aug_radii: Vec<f64> = if multi_shell_auto {
                let dr = (0.55 * d_occ_eff).clamp(1.20, 1.85);
                let mut shells = Vec::new();
                let mut r_s = 2.6_f64.min(r_outer);
                while r_s < r_outer - 0.25 {
                    shells.push(r_s);
                    r_s += dr;
                }
                shells.push(r_outer);
                shells
            } else {
                let r_mid = (cfg.max_shell_radius - 0.75).max(2.4).min(r_outer);
                if (r_outer - r_mid).abs() > 0.30 {
                    vec![r_outer, r_mid]
                } else {
                    vec![r_outer]
                }
            };
            let aug_anchor_auto: &[[f64; 3]] = if !focus_pos_vec.is_empty() && n_max <= 16 {
                &focus_pos_vec
            } else {
                cfg.solute_pos
            };

            for &r_shell in &aug_radii {
                for d_idx in 0..aug_dirs.len() {
                    let shift = (d_idx + step_idx * 3) % aug_dirs.len();
                    let dir = aug_dirs[shift];
                    let pt = ray_surface_point(aug_anchor_auto, dir, r_shell);
                    let in_corridor = cfg
                        .corridor_segments
                        .iter()
                        .any(|&(a, b)| point_to_segment_dist(pt, a, b) < cfg.corridor_radius);
                    if in_corridor {
                        continue;
                    }
                    let mut tried = 0usize;
                    for off in 0..beam.len() {
                        let parent = &beam[(d_idx + off) % beam.len()];
                        if parent
                            .placed
                            .iter()
                            .any(|prev| dist3(mean_pos(prev), pt) < d_occ_aug)
                        {
                            continue;
                        }
                        tried += 1;
                        if let Some((de_reg, de_raw, cand)) =
                            score_best_pose_auto(pt, &parent.placed)
                        {
                            if de_raw < CLASH_ENERGY_THRESHOLD_EV {
                                let mut next_placed = parent.placed.clone();
                                next_placed.push(cand);
                                next_beam.push(ScoredCluster {
                                    rank_e: parent.rank_e + de_reg,
                                    raw_e: parent.raw_e + de_raw,
                                    placed: next_placed,
                                });
                                break;
                            }
                        }
                        if tried >= 3 {
                            break;
                        }
                    }
                }
            }
            deduped = dedupe_scored_clusters(next_beam.clone(), 0.75);
            if deduped.len() < min_diverse {
                deduped = dedupe_scored_clusters(next_beam, 0.35);
            }
        }

        // Gate 1 (k > n_min): steric_saturation if no clash-free pose exists
        if k > n_min
            && (deduped.is_empty()
                || !deduped
                    .iter()
                    .any(|c| c.raw_e < CLASH_ENERGY_THRESHOLD_EV))
        {
            stop_reason = "steric_saturation".to_string();
            break;
        }

        // Last-resort guarantee ONLY for k <= n_min
        if deduped.is_empty() && !beam.is_empty() {
            let r_shell = (cfg.max_shell_radius - 0.10).max(2.8);
            for (d_idx, &dir) in aug_dirs.iter().take(min_diverse.max(8)).enumerate() {
                let parent = &beam[d_idx % beam.len()];
                let pt = ray_surface_point(cfg.solute_pos, dir, r_shell);
                if let Some((de_reg, de_raw, cand)) = score_best_pose_auto(pt, &parent.placed) {
                    let mut next_placed = parent.placed.clone();
                    next_placed.push(cand);
                    deduped.push(ScoredCluster {
                        rank_e: parent.rank_e + de_reg,
                        raw_e: parent.raw_e + de_raw,
                        placed: next_placed,
                    });
                }
            }
        }

        if deduped.is_empty() {
            stop_reason = "steric_saturation".to_string();
            break;
        }

        let keep_energy_first = if k < n_max { 2 } else { 1 };
        let cand_beam = select_diverse_scored_clusters(deduped, oct_center, beam_width, keep_energy_first);
        let best = &cand_beam[0];

        let (e_tot_ex_cur, e_dir, min_clear) = eval_cluster_excess_metrics(&best.placed);
        let de_tr = e_tot_ex_cur - e_excess_prev;

        direct_curve.push(e_dir);
        marginal_curve.push(de_tr);

        if k > n_min {
            let over_polar = k > cfg.polar_bridge_cap;
            let dir_cut = cfg.tau_dir * if over_polar { 1.6 } else { 1.0 };
            let tr_cut = cfg.tau_tr * if over_polar { 2.2 } else { 1.0 };

            if min_clear > AUTO_MIN_CLEAR_CUT {
                stop_reason = "contact_shell_full".to_string();
                break;
            }
            if -e_dir < dir_cut {
                stop_reason = "solute_coupling_saturated".to_string();
                break;
            }
            if -de_tr < tr_cut {
                stop_reason = "marginal_threshold".to_string();
                break;
            }
            let elbow_start = (n_min + 1).max(cfg.polar_bridge_cap.saturating_sub(1));
            if k >= elbow_start && marginal_curve.len() >= 2 {
                let prev_best = marginal_curve[..(marginal_curve.len() - 1)]
                    .iter()
                    .map(|&v| -v)
                    .fold(f64::NEG_INFINITY, f64::max);
                let elbow_ratio = if over_polar { 0.52 } else { 0.30 };
                if prev_best >= 0.70 && -de_tr < elbow_ratio * prev_best {
                    stop_reason = "marginal_elbow".to_string();
                    break;
                }
            }
        }

        e_excess_prev = e_tot_ex_cur;
        if let Some(rep_best) = cand_beam.first() {
            if rep_best.placed.len() == k {
                growth_trace.push((k, rep_best.raw_e, rep_best.placed.clone()));
            }
        }
        beam = cand_beam;
        resolved_count = k;
    }

    if resolved_count == 0 {
        return AutoPlaceResult {
            resolved_count: 0,
            stop_reason,
            direct_curve,
            marginal_curve,
            clusters: Vec::new(),
            growth_trace: Vec::new(),
        };
    }

    // Convert to unified exact cluster total objective (matching PT-MC & 6-DOF polish)
    let raw_beam: Vec<BeamEntry> = beam
        .into_iter()
        .filter(|c| c.placed.len() == resolved_count)
        .map(|c| {
            let e_unified = score_cluster_total_with_focus(
                &solute_frag,
                cfg.solv_z,
                cfg.solv_q,
                cfg.solv_c6,
                cfg.solv_exp,
                &c.placed,
                cfg.eps_out,
                cfg.max_shell_radius,
                cfg.corridor_segments,
                cfg.corridor_radius,
                &valid_targets,
                &valid_ions,
                &[],
                &[],
            );
            (e_unified, c.placed)
        })
        .collect();

    let pre_polish = if !cfg.fast_mode && !raw_beam.is_empty() {
        let ptmc = run_parallel_ptmc_with_focus(
            &solute_frag,
            cfg.solv_z,
            cfg.solv_q,
            cfg.solv_c6,
            cfg.solv_exp,
            &base_solv,
            &raw_beam,
            &combined_basins,
            &rots,
            cfg.eps_out,
            cfg.max_shell_radius,
            cfg.corridor_segments,
            cfg.corridor_radius,
            cfg.seed,
            &valid_targets,
            &valid_ions,
        );
        let mut combined = raw_beam;
        combined.extend(ptmc);
        let deduped = dedupe_beam_entries(combined, 0.65);
        select_diverse_beam(deduped, oct_center, 24, 1)
    } else {
        select_diverse_beam(raw_beam, oct_center, beam_width, 1)
    };
    let final_clusters = if !pre_polish.is_empty() {
        let pol_lim = if cfg.fast_mode { 10 } else { 20 };
        let polished = polish_beam_clusters(
            &solute_frag,
            cfg.solv_z,
            cfg.solv_q,
            cfg.solv_c6,
            cfg.solv_exp,
            pre_polish,
            cfg.eps_out,
            cfg.max_shell_radius,
            cfg.corridor_segments,
            cfg.corridor_radius,
            pol_lim,
            &valid_targets,
            &valid_ions,
            &[],
            &[],
        );
        let deduped = dedupe_beam_entries(polished, 0.55);
        select_diverse_beam(
            deduped,
            oct_center,
            if cfg.fast_mode { beam_width } else { 24 },
            1,
        )
    } else {
        pre_polish
    };
    if let (Some(last_t), Some((e_best, c_best))) = (growth_trace.last_mut(), final_clusters.first()) {
        if last_t.0 == resolved_count && c_best.len() == resolved_count {
            last_t.1 = *e_best;
            last_t.2 = c_best.clone();
        }
    }

    AutoPlaceResult {
        resolved_count,
        stop_reason,
        direct_curve,
        marginal_curve,
        clusters: final_clusters,
        growth_trace,
    }
}
