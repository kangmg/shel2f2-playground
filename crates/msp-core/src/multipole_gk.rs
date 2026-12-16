//! Analytical OBC2 Generalized Born + Atomic-Dipole Generalized Kirkwood + O(N) ACE Nonpolar SASA.
//!
//! Matches `services/microsolv/microsolv/slots/continuum.py` (with `ACE_SASA_SCALE = 0.45`) to machine precision.

pub const COULOMB_EV_A: f64 = 14.39964547842567;
/// Dimensionless scaling factor for the O(N) ACE Born-radius nonpolar SASA term:
/// `E_np = ACE_SASA_SCALE * 4 * PI * surface_tension * sum_i (rho_i + 1.4)^2 * (rho_i / R_born_i)^6`.
pub const ACE_SASA_SCALE: f64 = 0.45;
const ACE_PROBE_RADIUS: f64 = 1.4;
const OBC2_ALPHA: f64 = 1.0;
const OBC2_BETA: f64 = 0.8;
const OBC2_GAMMA: f64 = 4.85;
const OBC2_OFFSET: f64 = 0.09;

pub fn vdw_radius(z: i32) -> f64 {
    match z {
        1 => 1.20,
        2 => 1.40,
        3 => 1.82,
        4 => 1.53,
        5 => 1.92,
        6 => 1.70,
        7 => 1.55,
        8 => 1.52,
        9 => 1.47,
        10 => 1.54,
        11 => 2.27,
        12 => 1.73,
        13 => 1.84,
        14 => 2.10,
        15 => 1.80,
        16 => 1.80,
        17 => 1.75,
        18 => 1.88,
        19 => 2.75,
        20 => 2.31,
        21 => 2.11,
        22 => 1.87,
        23 => 1.79,
        24 => 1.89,
        25 => 1.97,
        26 => 1.94,
        27 => 1.92,
        28 => 1.84,
        29 => 1.86,
        30 => 2.10,
        31 => 1.87,
        32 => 2.11,
        33 => 1.85,
        34 => 1.90,
        35 => 1.85,
        36 => 2.02,
        37 => 3.03,
        38 => 2.49,
        39 => 2.32,
        40 => 2.23,
        41 => 2.18,
        42 => 2.17,
        43 => 2.16,
        44 => 2.13,
        45 => 2.10,
        46 => 2.10,
        47 => 2.11,
        48 => 2.18,
        49 => 1.93,
        50 => 2.17,
        51 => 2.06,
        52 => 2.06,
        53 => 1.98,
        54 => 2.16,
        55 => 3.43,
        56 => 2.68,
        57 => 2.43,
        58 => 2.42,
        59 => 2.40,
        60 => 2.39,
        61 => 2.38,
        62 => 2.36,
        63 => 2.35,
        64 => 2.34,
        65 => 2.33,
        66 => 2.31,
        67 => 2.30,
        68 => 2.29,
        69 => 2.27,
        70 => 2.26,
        71 => 2.24,
        72 => 2.23,
        73 => 2.22,
        74 => 2.18,
        75 => 2.05,
        76 => 2.16,
        77 => 2.13,
        78 => 2.13,
        79 => 2.14,
        80 => 2.23,
        81 => 1.96,
        82 => 2.02,
        83 => 2.07,
        84 => 1.97,
        85 => 2.02,
        86 => 2.20,
        87 => 3.48,
        88 => 2.83,
        89 => 2.47,
        90 => 2.45,
        91 => 2.43,
        92 => 2.41,
        93 => 2.39,
        94 => 2.43,
        95 => 2.44,
        96 => 2.45,
        _ => 2.00,
    }
}

pub fn covalent_radius(z: i32) -> f64 {
    match z {
        1 => 0.31,
        2 => 0.28,
        3 => 1.28,
        4 => 0.96,
        5 => 0.84,
        6 => 0.76,
        7 => 0.71,
        8 => 0.66,
        9 => 0.57,
        10 => 0.58,
        11 => 1.66,
        12 => 1.41,
        13 => 1.21,
        14 => 1.11,
        15 => 1.07,
        16 => 1.05,
        17 => 1.02,
        18 => 1.06,
        19 => 2.03,
        20 => 1.76,
        21 => 1.70,
        22 => 1.60,
        23 => 1.53,
        24 => 1.39,
        25 => 1.61,
        26 => 1.52,
        27 => 1.50,
        28 => 1.24,
        29 => 1.32,
        30 => 1.22,
        31 => 1.22,
        32 => 1.20,
        33 => 1.19,
        34 => 1.20,
        35 => 1.20,
        36 => 1.16,
        37 => 2.20,
        38 => 1.95,
        39 => 1.90,
        40 => 1.75,
        41 => 1.64,
        42 => 1.54,
        43 => 1.47,
        44 => 1.46,
        45 => 1.42,
        46 => 1.39,
        47 => 1.45,
        48 => 1.44,
        49 => 1.42,
        50 => 1.39,
        51 => 1.39,
        52 => 1.38,
        53 => 1.39,
        54 => 1.40,
        55 => 2.44,
        56 => 2.15,
        57 => 2.07,
        58 => 2.04,
        59 => 2.03,
        60 => 2.01,
        61 => 1.99,
        62 => 1.98,
        63 => 1.98,
        64 => 1.96,
        65 => 1.94,
        66 => 1.92,
        67 => 1.92,
        68 => 1.89,
        69 => 1.90,
        70 => 1.87,
        71 => 1.87,
        72 => 1.75,
        73 => 1.70,
        74 => 1.62,
        75 => 1.51,
        76 => 1.44,
        77 => 1.41,
        78 => 1.36,
        79 => 1.36,
        80 => 1.32,
        81 => 1.45,
        82 => 1.46,
        83 => 1.48,
        84 => 1.40,
        85 => 1.50,
        86 => 1.50,
        87 => 2.60,
        88 => 2.21,
        89 => 2.15,
        90 => 2.06,
        91 => 2.00,
        92 => 1.96,
        93 => 1.90,
        94 => 1.87,
        95 => 1.80,
        96 => 1.69,
        _ => 1.45,
    }
}

/// Reference static dipole polarizability alpha0 (bohr^3) matching `reference_data.py`.
pub fn ref_alpha0(z: i32) -> f64 {
    match z {
        1 => 2.75,
        2 => 1.38,
        3 => 24.0,
        4 => 12.0,
        5 => 13.5,
        6 => 9.8,
        7 => 7.4,
        8 => 5.4,
        9 => 3.8,
        10 => 2.67,
        11 => 28.0,
        12 => 20.0,
        13 => 24.0,
        14 => 22.0,
        15 => 19.5,
        16 => 18.0,
        17 => 14.6,
        18 => 11.08,
        19 => 38.0,
        20 => 32.0,
        21 => 35.0,
        22 => 32.0,
        23 => 30.0,
        24 => 28.0,
        25 => 28.0,
        26 => 26.0,
        27 => 25.0,
        28 => 24.0,
        29 => 22.0,
        30 => 21.0,
        31 => 26.0,
        32 => 25.0,
        33 => 24.0,
        34 => 23.0,
        35 => 20.5,
        36 => 16.74,
        37 => 44.0,
        38 => 38.0,
        42 => 34.0,
        44 => 30.0,
        45 => 29.0,
        46 => 26.0,
        47 => 26.0,
        50 => 32.0,
        53 => 32.0,
        55 => 52.0,
        56 => 46.0,
        57..=71 => 42.0,
        74 => 36.0,
        77 => 30.0,
        78 => 29.0,
        79 => 28.0,
        80 => 25.0,
        89..=96 => 40.0,
        _ => 24.0,
    }
}

/// Derive STO-4G Pauli density decay exponent (bohr^-1) from atomic number & polarizability alpha0,
/// matching `reference_data.py:compute_pauli_exponents` (CN=0 baseline).
#[inline]
pub fn default_pauli_exp_from_alpha(z: i32, alpha0: f64) -> f64 {
    let a = if alpha0.is_finite() {
        alpha0.clamp(0.5, 120.0)
    } else {
        ref_alpha0(z).clamp(0.5, 120.0)
    };
    let base = 2.05 * a.powf(-0.22);
    if z == 1 {
        (base * 1.15).clamp(1.45, 2.2)
    } else {
        base.clamp(0.75, 2.1)
    }
}

/// Shared metal element classifier (includes Po=84, excludes Ts=117 and noble gas Og=118).
#[inline]
pub fn is_metal_z(z: i32) -> bool {
    matches!(
        z,
        3 | 4 | 11..=13 | 19..=31 | 37..=50 | 55..=84 | 87..=116
    )
}

/// Shared H-bond / Lewis acceptor classifier across `qdock.rs` and `nep4.rs`
/// (includes localized carbanions `z == 6, q <= -0.42` and heavy halide anions `Br-/I-, q <= -0.22`).
#[inline]
pub fn is_acceptor_z(z: i32, q: f64) -> bool {
    matches!(z, 7 | 8 | 9 | 15 | 16 | 17)
        || (z == 6 && q <= -0.42)
        || (matches!(z, 35 | 53) && q <= -0.22)
}

/// Precompute per-atom `(is_pi_c, in_cationic_fragment)` flags from molecular covalent topology:
/// - `is_pi_c[i]`: `Z == 6`, intra-fragment covalent degree `<= 3` (`d <= 1.24*(rc_i+rc_j)`),
///   not a carbonyl/acyl carbon (not bonded to `O/S` with `d <= 1.32 A`), and `q_i <= 0.14`.
///   Excludes all 4-coordinate `sp3` methyl/alkyl carbons (`deg == 4 -> false`).
/// - `in_cationic_fragment[i]`: connected covalent fragment net charge `sum(q_frag) >= 0.45`,
///   or non-H / non-oxo-polarized cationic center `z_i != 1 && q_i >= 0.45`.
pub(crate) fn compute_pi_and_cation_topology(
    z: &[i32],
    pos: &[[f64; 3]],
    q: &[f64],
) -> (Vec<bool>, Vec<bool>) {
    let n = z.len();
    let mut is_pi_c = vec![false; n];
    let mut cat_frag = vec![false; n];
    if n == 0 || pos.len() != n || q.len() != n {
        return (is_pi_c, cat_frag);
    }
    let rc: Vec<f64> = z.iter().map(|&zi| covalent_radius(zi)).collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut has_short_carbonyl_os = vec![false; n];
    let mut has_anionic_oxo_nb = vec![false; n];

    for i in 0..n {
        let pi = pos[i];
        let rci = rc[i];
        for j in (i + 1)..n {
            let pj = pos[j];
            let dx = pi[0] - pj[0];
            let dy = pi[1] - pj[1];
            let dz = pi[2] - pj[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let cut = 1.24 * (rci + rc[j]);
            if d2 <= cut * cut {
                adj[i].push(j);
                adj[j].push(i);
                if matches!(z[j], 8 | 16) && q[j] <= -0.30 {
                    has_anionic_oxo_nb[i] = true;
                }
                if matches!(z[i], 8 | 16) && q[i] <= -0.30 {
                    has_anionic_oxo_nb[j] = true;
                }
            }
            if d2 <= 1.32 * 1.32 {
                if z[i] == 6 && matches!(z[j], 8 | 16) {
                    has_short_carbonyl_os[i] = true;
                }
                if z[j] == 6 && matches!(z[i], 8 | 16) {
                    has_short_carbonyl_os[j] = true;
                }
            }
        }
    }

    for i in 0..n {
        if z[i] == 6 && adj[i].len() <= 3 && !has_short_carbonyl_os[i] && q[i] <= 0.14 {
            is_pi_c[i] = true;
        }
    }

    let mut visited = vec![false; n];
    let mut comp = Vec::with_capacity(n);
    for start in 0..n {
        if visited[start] {
            continue;
        }
        comp.clear();
        visited[start] = true;
        comp.push(start);
        let mut head = 0usize;
        while head < comp.len() {
            let u = comp[head];
            head += 1;
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    comp.push(v);
                }
            }
        }
        let q_sum: f64 = comp.iter().map(|&k| q[k]).sum();
        let frag_is_cat = q_sum >= 0.45;
        for &k in &comp {
            let local_cat = z[k] != 1 && !has_anionic_oxo_nb[k] && q[k] >= 0.45;
            cat_frag[k] = frag_is_cat || local_cat;
        }
    }

    (is_pi_c, cat_frag)
}

#[derive(Debug, Clone)]
pub struct MultipoleGkOutput {
    pub energy_ev: f64,
    pub gb_monopole_ev: f64,
    pub gk_dipole_ev: f64,
    pub sasa_np_ev: f64,
    pub forces: Vec<[f64; 3]>,
    pub born_radii: Vec<f64>,
}

#[cfg(feature = "rayon")]
const DET_CHUNK: usize = 32;

fn nan_gk_output(n: usize) -> MultipoleGkOutput {
    MultipoleGkOutput {
        energy_ev: f64::NAN,
        gb_monopole_ev: f64::NAN,
        gk_dipole_ev: f64::NAN,
        sasa_np_ev: f64::NAN,
        forces: vec![[f64::NAN; 3]; n],
        born_radii: vec![f64::NAN; n],
    }
}

/// Evaluate OBC2 monopole GB + optional atomic-dipole Generalized Kirkwood + O(N) ACE nonpolar SASA
/// with interior dielectric `eps_in = 1.0`.
pub fn multipole_gk_eval(
    z: &[i32],
    pos: &[[f64; 3]],
    q: &[f64],
    p_dip: Option<&[[f64; 3]]>,
    eps_out: f64,
    surface_tension: f64,
) -> MultipoleGkOutput {
    multipole_gk_eval_with_eps_in(z, pos, q, p_dip, eps_out, 1.0, surface_tension)
}

/// Evaluate OBC2 monopole GB + optional atomic-dipole Generalized Kirkwood + O(N) ACE nonpolar SASA
/// with selectable interior dielectric `eps_in`.
pub fn multipole_gk_eval_with_eps_in(
    z: &[i32],
    pos: &[[f64; 3]],
    q: &[f64],
    p_dip: Option<&[[f64; 3]]>,
    eps_out: f64,
    eps_in: f64,
    surface_tension: f64,
) -> MultipoleGkOutput {
    let n = z.len();
    if pos.len() != n || q.len() != n || p_dip.is_some_and(|pd| pd.len() != n) {
        return nan_gk_output(n);
    }
    if !eps_out.is_finite() || !eps_in.is_finite() || !surface_tension.is_finite() || eps_in <= 0.0 {
        return nan_gk_output(n);
    }
    if n == 0 || eps_out <= eps_in + 1e-3 {
        return MultipoleGkOutput {
            energy_ev: 0.0,
            gb_monopole_ev: 0.0,
            gk_dipole_ev: 0.0,
            sasa_np_ev: 0.0,
            forces: vec![[0.0; 3]; n],
            born_radii: vec![0.0; n],
        };
    }
    let inputs_finite = pos
        .iter()
        .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
        && q.iter().all(|v| v.is_finite())
        && p_dip.is_none_or(|pd| {
            pd.iter()
                .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
        });
    if !inputs_finite {
        return nan_gk_output(n);
    }

    let radii: Vec<f64> = z.iter().map(|&zi| (vdw_radius(zi) * 0.92).max(1.05)).collect();
    let rho: Vec<f64> = radii.iter().map(|&r| (r - OBC2_OFFSET).max(0.85)).collect();

    // 1. OBC2 Born radii & HCT descreening derivatives (row-independent, parallelized for N >= 150)
    let mut i_vec = vec![0.0_f64; n];
    let mut dh_dr = vec![0.0_f64; n * n];
    let compute_hct_row = |i: usize, dh_row: &mut [f64]| -> f64 {
        let pi = pos[i];
        let rho_i = rho[i];
        let r_thresh = rho_i + 0.15;
        let mut i_acc = 0.0_f64;
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = pi[0] - pos[j][0];
            let dy = pi[1] - pos[j][1];
            let dz = pi[2] - pos[j][2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let s_j = 0.85 * rho[j];
            let r_eff = r.max(r_thresh);
            let l_val = rho_i.max(r_eff - s_j);
            let u_val = r_eff + s_j;
            if u_val > l_val && r > 1e-6 {
                let ratio = (l_val / u_val).clamp(1e-6, 1.0);
                let ln_ratio = ratio.ln();
                let inv_l = 1.0 / l_val;
                let inv_u = 1.0 / u_val;
                let inv_l2 = inv_l * inv_l;
                let inv_u2 = inv_u * inv_u;
                let inv_re = 1.0 / r_eff;
                let sj2 = s_j * s_j;
                let h_raw = 0.5
                    * (inv_l - inv_u
                        + 0.25 * (r_eff - sj2 * inv_re) * (inv_u2 - inv_l2)
                        + 0.5 * inv_re * ln_ratio);
                if h_raw > 0.0 {
                    i_acc += h_raw;
                    if r > r_thresh {
                        let lp = if r_eff - s_j > rho_i { 1.0 } else { 0.0 };
                        let dh = 0.5
                            * (-lp * inv_l2
                                + inv_u2
                                + 0.25 * (1.0 + sj2 * inv_re * inv_re) * (inv_u2 - inv_l2)
                                + 0.25
                                    * (r_eff - sj2 * inv_re)
                                    * (-2.0 * inv_u2 * inv_u + 2.0 * lp * inv_l2 * inv_l)
                                - 0.5 * inv_re * inv_re * ln_ratio
                                + 0.5 * inv_re * (lp * inv_l - inv_u));
                        dh_row[j] = dh;
                    }
                }
            }
        }
        i_acc
    };

    #[cfg(feature = "rayon")]
    if n >= 150 {
        use rayon::prelude::*;
        crate::run_in_rayon_pool(|| {
            i_vec
                .par_iter_mut()
                .zip(dh_dr.par_chunks_mut(n))
                .enumerate()
                .for_each(|(i, (iv_slot, dh_row))| {
                    *iv_slot = compute_hct_row(i, dh_row);
                });
        });
    } else {
        for (i, (iv_slot, dh_row)) in i_vec.iter_mut().zip(dh_dr.chunks_mut(n)).enumerate() {
            *iv_slot = compute_hct_row(i, dh_row);
        }
    }
    #[cfg(not(feature = "rayon"))]
    for (i, (iv_slot, dh_row)) in i_vec.iter_mut().zip(dh_dr.chunks_mut(n)).enumerate() {
        *iv_slot = compute_hct_row(i, dh_row);
    }

    let mut r_born = vec![0.0_f64; n];
    let mut dr_di = vec![0.0_f64; n];
    if n == 1 {
        // Match Python `compute_obc2_born_radii` and CUDA `_eval_batch_torch_cuda` for isolated ions/atoms.
        r_born[0] = radii[0];
    } else {
        for i in 0..n {
            let psi = i_vec[i] * rho[i];
            let arg = (OBC2_ALPHA * psi - OBC2_BETA * psi * psi + OBC2_GAMMA * psi * psi * psi).clamp(-15.0, 15.0);
            let th = arg.tanh();
            let inv_r = (1.0 / rho[i] - th / radii[i]).max(1.0 / 30.0);
            let rb = (1.0 / inv_r).clamp(radii[i] * 0.85, 30.0);
            r_born[i] = rb;
            if rb > radii[i] * 0.85 + 1e-9 && rb < 30.0 - 1e-9 {
                let sech2 = 1.0 - th * th;
                let darg = OBC2_ALPHA - 2.0 * OBC2_BETA * psi + 3.0 * OBC2_GAMMA * psi * psi;
                dr_di[i] = rb * rb * (rho[i] / radii[i]) * sech2 * darg;
            }
        }
    }

    let c0 = COULOMB_EV_A * (1.0 / eps_in - 1.0 / eps_out);
    let c1 = COULOMB_EV_A * (2.0 * (eps_out - eps_in) / (2.0 * eps_out + eps_in));
    let mut forces = vec![[0.0_f64; 3]; n];
    let mut de_dr = vec![0.0_f64; n];
    let mut e_gb = 0.0_f64;
    let mut e_gk = 0.0_f64;

    // 2a. Monopole GB self terms + optional Dipole GK self terms
    for i in 0..n {
        let rb = r_born[i];
        let q2 = q[i] * q[i];
        e_gb -= 0.5 * c0 * q2 / rb;
        de_dr[i] += 0.5 * c0 * q2 / (rb * rb);
        if let Some(pd) = p_dip {
            let p2 = pd[i][0] * pd[i][0] + pd[i][1] * pd[i][1] + pd[i][2] * pd[i][2];
            e_gk -= 0.5 * c1 * p2 / (rb * rb * rb);
            de_dr[i] += 1.5 * c1 * p2 / (rb * rb * rb * rb);
        }
    }

    // 2b. Symmetrized upper-triangle (j > i) pairwise Monopole GB + optional Dipole GK (~2x fewer pair ops)
    let accum_pair_row = |i: usize,
                          e_gb_acc: &mut f64,
                          e_gk_acc: &mut f64,
                          de_dr_acc: &mut [f64],
                          f_acc: &mut [[f64; 3]]| {
        let pi = pos[i];
        let qi = q[i];
        let rbi = r_born[i];
        for j in (i + 1)..n {
            let dx = pi[0] - pos[j][0];
            let dy = pi[1] - pos[j][1];
            let dz = pi[2] - pos[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let rbj = r_born[j];
            let rr = rbi * rbj;
            let inv_4rr = 0.25 / rr;
            let exp_term = (-r2 * inv_4rr).clamp(-40.0, 0.0).exp();
            let f_gb = (r2 + rr * exp_term).max(1e-12).sqrt();
            let inv_f = 1.0 / f_gb;
            let inv_f2 = inv_f * inv_f;
            let inv_f3 = inv_f2 * inv_f;
            let b_factor = exp_term * (1.0 + r2 * inv_4rr);
            let b_ij = rbj * b_factor;
            let b_ji = rbi * b_factor;
            let coeff_d = 1.0 - 0.25 * exp_term;

            // Monopole GB (combined (i,j) + (j,i))
            let qq = qi * q[j];
            *e_gb_acc -= c0 * qq * inv_f;
            let gb_dr = 0.5 * c0 * qq * inv_f3;
            de_dr_acc[i] += gb_dr * b_ij;
            de_dr_acc[j] += gb_dr * b_ji;
            let df_fac = c0 * qq * inv_f3 * coeff_d;
            let dfx = df_fac * dx;
            let dfy = df_fac * dy;
            let dfz = df_fac * dz;
            f_acc[i][0] -= dfx;
            f_acc[i][1] -= dfy;
            f_acc[i][2] -= dfz;
            f_acc[j][0] += dfx;
            f_acc[j][1] += dfy;
            f_acc[j][2] += dfz;

            // Atomic-dipole GK (combined (i,j) + (j,i))
            if let Some(pd) = p_dip {
                let inv_f5 = inv_f3 * inv_f2;
                let inv_f7 = inv_f5 * inv_f2;
                let pdi = pd[i];
                let pdj = pd[j];
                let pj_dot_d = pdj[0] * dx + pdj[1] * dy + pdj[2] * dz;
                let pi_dot_d = pdi[0] * dx + pdi[1] * dy + pdi[2] * dz;
                let qp_sym = qi * pj_dot_d - q[j] * pi_dot_d;
                *e_gk_acc -= c1 * qp_sym * inv_f3;
                let qp_dr = 1.5 * c1 * qp_sym * inv_f5;
                de_dr_acc[i] += qp_dr * b_ij;
                de_dr_acc[j] += qp_dr * b_ji;

                // Direct charge-dipole force: g_net = g(i,j) - g(j,i)
                let gx = -c1
                    * ((qi * pdj[0] - q[j] * pdi[0]) * inv_f3
                        - 3.0 * (qp_sym * coeff_d * inv_f5) * dx);
                let gy = -c1
                    * ((qi * pdj[1] - q[j] * pdi[1]) * inv_f3
                        - 3.0 * (qp_sym * coeff_d * inv_f5) * dy);
                let gz = -c1
                    * ((qi * pdj[2] - q[j] * pdi[2]) * inv_f3
                        - 3.0 * (qp_sym * coeff_d * inv_f5) * dz);
                f_acc[i][0] -= gx;
                f_acc[i][1] -= gy;
                f_acc[i][2] -= gz;
                f_acc[j][0] += gx;
                f_acc[j][1] += gy;
                f_acc[j][2] += gz;

                // Dipole-dipole reaction-field energy & forces (combined (i,j) + (j,i))
                let pp = pdi[0] * pdj[0] + pdi[1] * pdj[1] + pdi[2] * pdj[2];
                *e_gk_acc -= c1 * (pp * inv_f3 - 3.0 * pi_dot_d * pj_dot_d * inv_f5);
                let pp_dr = 0.5 * c1 * (3.0 * pp * inv_f5 - 15.0 * pi_dot_d * pj_dot_d * inv_f7);
                de_dr_acc[i] += pp_dr * b_ij;
                de_dr_acc[j] += pp_dr * b_ji;

                let p_rad = -3.0 * pp * coeff_d * inv_f5 + 15.0 * pi_dot_d * pj_dot_d * coeff_d * inv_f7;
                let ppx = -c1 * (p_rad * dx - 3.0 * (pdi[0] * pj_dot_d + pdj[0] * pi_dot_d) * inv_f5);
                let ppy = -c1 * (p_rad * dy - 3.0 * (pdi[1] * pj_dot_d + pdj[1] * pi_dot_d) * inv_f5);
                let ppz = -c1 * (p_rad * dz - 3.0 * (pdi[2] * pj_dot_d + pdj[2] * pi_dot_d) * inv_f5);
                f_acc[i][0] -= ppx;
                f_acc[i][1] -= ppy;
                f_acc[i][2] -= ppz;
                f_acc[j][0] += ppx;
                f_acc[j][1] += ppy;
                f_acc[j][2] += ppz;
            }
        }
    };

    #[cfg(feature = "rayon")]
    if n >= 150 {
        use rayon::prelude::*;
        type PairChunkOut = (f64, f64, Vec<f64>, Vec<[f64; 3]>);
        let n_chunks = n.div_ceil(DET_CHUNK);
        let chunk_out: Vec<PairChunkOut> = crate::run_in_rayon_pool(|| {
            (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let start = c * DET_CHUNK;
                    let end = (start + DET_CHUNK).min(n);
                    let mut gb_a = 0.0_f64;
                    let mut gk_a = 0.0_f64;
                    let mut dr_a = vec![0.0_f64; n];
                    let mut f_a = vec![[0.0_f64; 3]; n];
                    for i in start..end {
                        accum_pair_row(i, &mut gb_a, &mut gk_a, &mut dr_a, &mut f_a);
                    }
                    (gb_a, gk_a, dr_a, f_a)
                })
                .collect()
        });
        for (p_gb, p_gk, p_dedr, p_f) in chunk_out {
            e_gb += p_gb;
            e_gk += p_gk;
            for k in 0..n {
                de_dr[k] += p_dedr[k];
                forces[k][0] += p_f[k][0];
                forces[k][1] += p_f[k][1];
                forces[k][2] += p_f[k][2];
            }
        }
    } else {
        for i in 0..n {
            accum_pair_row(i, &mut e_gb, &mut e_gk, &mut de_dr, &mut forces);
        }
    }
    #[cfg(not(feature = "rayon"))]
    for i in 0..n {
        accum_pair_row(i, &mut e_gb, &mut e_gk, &mut de_dr, &mut forces);
    }

    // 2c. O(N) ACE nonpolar SASA folded directly into de_dr before Born-radii chain-rule backprop
    let mut e_sasa = 0.0_f64;
    if surface_tension > 0.0 {
        let sasa_pref = ACE_SASA_SCALE * 4.0 * std::f64::consts::PI * surface_tension;
        for i in 0..n {
            let rb = r_born[i];
            let rho_i = rho[i];
            let rp = rho_i + ACE_PROBE_RADIUS;
            let ratio = rho_i / rb;
            let r2 = ratio * ratio;
            let r6 = r2 * r2 * r2;
            let e_np_i = sasa_pref * rp * rp * r6;
            e_sasa += e_np_i;
            de_dr[i] -= 6.0 * e_np_i / rb;
        }
    }

    // 3. Born-radius descreening chain-rule forces (symmetrized j > i, deterministic fixed-chunk Rayon for N >= 150)
    let dedr_drdi: Vec<f64> = (0..n).map(|i| de_dr[i] * dr_di[i]).collect();
    #[cfg(feature = "rayon")]
    if n >= 150 {
        use rayon::prelude::*;
        let n_chunks = n.div_ceil(DET_CHUNK);
        let chunk_f: Vec<Vec<[f64; 3]>> = crate::run_in_rayon_pool(|| {
            (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let start = c * DET_CHUNK;
                    let end = (start + DET_CHUNK).min(n);
                    let mut f_a = vec![[0.0_f64; 3]; n];
                    for i in start..end {
                        let pi = pos[i];
                        let wi = dedr_drdi[i];
                        for j in (i + 1)..n {
                            let w_num = wi * dh_dr[i * n + j] + dedr_drdi[j] * dh_dr[j * n + i];
                            if w_num == 0.0 {
                                continue;
                            }
                            let dx = pi[0] - pos[j][0];
                            let dy = pi[1] - pos[j][1];
                            let dz = pi[2] - pos[j][2];
                            let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
                            let w = w_num / r;
                            let fx = w * dx;
                            let fy = w * dy;
                            let fz = w * dz;
                            f_a[i][0] -= fx;
                            f_a[i][1] -= fy;
                            f_a[i][2] -= fz;
                            f_a[j][0] += fx;
                            f_a[j][1] += fy;
                            f_a[j][2] += fz;
                        }
                    }
                    f_a
                })
                .collect()
        });
        for cf in chunk_f {
            for k in 0..n {
                forces[k][0] += cf[k][0];
                forces[k][1] += cf[k][1];
                forces[k][2] += cf[k][2];
            }
        }
    } else {
        for i in 0..n {
            let pi = pos[i];
            let wi = dedr_drdi[i];
            for j in (i + 1)..n {
                let w_num = wi * dh_dr[i * n + j] + dedr_drdi[j] * dh_dr[j * n + i];
                if w_num == 0.0 {
                    continue;
                }
                let dx = pi[0] - pos[j][0];
                let dy = pi[1] - pos[j][1];
                let dz = pi[2] - pos[j][2];
                let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
                let w = w_num / r;
                let fx = w * dx;
                let fy = w * dy;
                let fz = w * dz;
                forces[i][0] -= fx;
                forces[i][1] -= fy;
                forces[i][2] -= fz;
                forces[j][0] += fx;
                forces[j][1] += fy;
                forces[j][2] += fz;
            }
        }
    }
    #[cfg(not(feature = "rayon"))]
    for i in 0..n {
        let pi = pos[i];
        let wi = dedr_drdi[i];
        for j in (i + 1)..n {
            let w_num = wi * dh_dr[i * n + j] + dedr_drdi[j] * dh_dr[j * n + i];
            if w_num == 0.0 {
                continue;
            }
            let dx = pi[0] - pos[j][0];
            let dy = pi[1] - pos[j][1];
            let dz = pi[2] - pos[j][2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
            let w = w_num / r;
            let fx = w * dx;
            let fy = w * dy;
            let fz = w * dz;
            forces[i][0] -= fx;
            forces[i][1] -= fy;
            forces[i][2] -= fz;
            forces[j][0] += fx;
            forces[j][1] += fy;
            forces[j][2] += fz;
        }
    }

    MultipoleGkOutput {
        energy_ev: e_gb + e_gk + e_sasa,
        gb_monopole_ev: e_gb,
        gk_dipole_ev: e_gk,
        sasa_np_ev: e_sasa,
        forces,
        born_radii: r_born,
    }
}
