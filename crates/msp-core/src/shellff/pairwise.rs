//! Pairwise terms: density-overlap exchange repulsion and Tang-Toennies damped C6/C8
//! dispersion. [`pair_terms`] sums them over atoms of different fragments; the same pair
//! function serves the intramolecular 1-4 / 1-5+ pairs (see `intra.rs`). Both share the
//! range parameter `B_ij = sqrt(a_i a_j)` with the charge functional.

use super::intra::{
    INTER_HB_CC_CAP, INTER_HB_ION_AMP, INTER_HB_R_ION, INTER_HB_SOFT_WS,
};
use super::kernels::{overlap, switch, tang_toennies};
use super::params::{ShellOptions, ShellSystem};

/// Pairwise energies (hartree).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairEnergies {
    pub exchange_repulsion: f64,
    pub dispersion: f64,
}

/// `(E_xr, E_disp, d(E_xr + E_disp)/dr)` of one atom pair at distance `r` (bohr):
/// `E_xr = K_i K_j S(B r)` and `E_disp = -sum_{n=6,8} s_n f_n^TT(B r) C_n / r^n`.
pub fn pair_energy(
    sys: &ShellSystem,
    opts: &ShellOptions,
    i: usize,
    j: usize,
    r: f64,
) -> (f64, f64, f64) {
    let inv_r = 1.0 / r;
    let inv_r2 = inv_r * inv_r;
    let inv_r6 = inv_r2 * inv_r2 * inv_r2;
    let inv_r8 = inv_r6 * inv_r2;
    let width = (sys.slater_a[i] * sys.slater_a[j]).sqrt();
    let x = width * r;

    let c6_pair = (sys.c6[i] * sys.c6[j]).sqrt();
    let c6 = opts.s6 * c6_pair;
    let c8 = opts.s8 * 3.0 * c6_pair * sys.sqrt_q[i] * sys.sqrt_q[j];

    if x > 42.0 {
        let radial = 6.0 * c6 * inv_r6 * inv_r + 8.0 * c8 * inv_r8 * inv_r;
        return (0.0, -(c6 * inv_r6 + c8 * inv_r8), radial);
    }

    let amplitude = sys.rep_k[i] * sys.rep_k[j];
    let (s, ds_dx) = overlap(x);
    let mut radial = amplitude * ds_dx * width;

    let (f6, df6) = tang_toennies(6, x);
    let (f8, df8) = tang_toennies(8, x);
    radial -= (df6 * width - 6.0 * f6 * inv_r) * c6 * inv_r6
        + (df8 * width - 8.0 * f8 * inv_r) * c8 * inv_r8;
    (amplitude * s, -(f6 * c6 * inv_r6 + f8 * c8 * inv_r8), radial)
}

/// Sum [`pair_energy`] over all pairs of different fragments, adding `dE/dR` to `grad`.
pub fn pair_terms(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    grad: &mut [[f64; 3]],
) -> PairEnergies {
    let n = sys.n_atoms();
    #[cfg(feature = "rayon")]
    if n >= 256 {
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
        let parts: Vec<(PairEnergies, Vec<[f64; 3]>)> = crate::run_in_rayon_pool(|| {
            ranges
                .into_par_iter()
                .map(|(r0, r1)| {
                    let mut loc_e = PairEnergies::default();
                    let mut loc_g = vec![[0.0; 3]; n];
                    for i in r0..r1 {
                        for j in (i + 1)..n {
                            if sys.frag[i] == sys.frag[j] {
                                continue;
                            }
                            let d = [
                                pos[i][0] - pos[j][0],
                                pos[i][1] - pos[j][1],
                                pos[i][2] - pos[j][2],
                            ];
                            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                            let (e_xr, e_disp, radial) = pair_energy(sys, opts, i, j, r);
                            loc_e.exchange_repulsion += e_xr;
                            loc_e.dispersion += e_disp;
                            for k in 0..3 {
                                let gk = radial * d[k] / r;
                                loc_g[i][k] += gk;
                                loc_g[j][k] -= gk;
                            }
                        }
                    }
                    (loc_e, loc_g)
                })
                .collect()
        });
        let mut out = PairEnergies::default();
        for (pe, lg) in parts {
            out.exchange_repulsion += pe.exchange_repulsion;
            out.dispersion += pe.dispersion;
            for (g, src) in grad.iter_mut().zip(&lg) {
                g[0] += src[0];
                g[1] += src[1];
                g[2] += src[2];
            }
        }
        add_inter_hb_donor_softening(sys, pos, opts, &mut out, grad);
        return out;
    }

    let mut out = PairEnergies::default();
    for i in 0..n {
        for j in (i + 1)..n {
            if sys.frag[i] == sys.frag[j] {
                continue;
            }
            let d = [
                pos[i][0] - pos[j][0],
                pos[i][1] - pos[j][1],
                pos[i][2] - pos[j][2],
            ];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let (e_xr, e_disp, radial) = pair_energy(sys, opts, i, j, r);
            out.exchange_repulsion += e_xr;
            out.dispersion += e_disp;
            for k in 0..3 {
                let gk = radial * d[k] / r;
                grad[i][k] += gk;
                grad[j][k] -= gk;
            }
        }
    }
    add_inter_hb_donor_softening(sys, pos, opts, &mut out, grad);
    out
}

fn add_inter_hb_donor_softening(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    out: &mut PairEnergies,
    grad: &mut [[f64; 3]],
) {
    if !opts.inter_ct || sys.inter_hb_soft_k2 <= 0.0 || sys.donor_bonds.is_empty() {
        return;
    }
    let f0 = sys.frag.first().copied().unwrap_or(0);
    if !sys.frag.iter().any(|&f| f != f0) {
        return;
    }
    let acceptors: Vec<(usize, bool)> = (0..sys.n_atoms())
        .filter(|&a| sys.ct_class[a] == -1)
        .map(|a| {
            let fa = sys.frag[a];
            let is_mono = sys.frag.iter().filter(|&&f| f == fa).count() == 1;
            (a, is_mono)
        })
        .collect();
    if acceptors.is_empty() {
        return;
    }
    let ws = INTER_HB_SOFT_WS;
    let k2 = sys.inter_hb_soft_k2;
    let r_off2 = opts.r_off * opts.r_off;
    for &(d_idx, h_idx, r0) in &sys.donor_bonds {
        let u = [
            pos[h_idx][0] - pos[d_idx][0],
            pos[h_idx][1] - pos[d_idx][1],
            pos[h_idx][2] - pos[d_idx][2],
        ];
        let rdh = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        if rdh <= 1.0e-12 {
            continue;
        }
        let uhat = [u[0] / rdh, u[1] / rdh, u[2] / rdh];
        let s = ((rdh - r0) / ws).tanh();
        let chi = 0.5 * k2 * ws * ws * s * s;
        let dchi_dr = k2 * ws * s * (1.0 - s * s);
        let fh = sys.frag[h_idx];
        let ah = sys.slater_a[h_idx];
        let ch = sys.ct_c[h_idx];
        for &(acc, is_mono) in &acceptors {
            if sys.frag[acc] == fh {
                continue;
            }
            let v = [
                pos[acc][0] - pos[h_idx][0],
                pos[acc][1] - pos[h_idx][1],
                pos[acc][2] - pos[h_idx][2],
            ];
            let rha2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if rha2 >= r_off2 || rha2 <= 1.0e-12 {
                continue;
            }
            let rha = rha2.sqrt();
            let vhat = [v[0] / rha, v[1] / rha, v[2] / rha];
            let cpsi = uhat[0] * vhat[0] + uhat[1] * vhat[1] + uhat[2] * vhat[2];
            if cpsi <= 0.0 {
                continue;
            }
            let c3 = cpsi * cpsi * cpsi;
            let c4 = c3 * cpsi;
            let (fsw, dfsw) = switch(rha, opts.r_on, opts.r_off);
            let w_ha = (ah * sys.slater_a[acc]).sqrt();
            let (ov, dov_dx) = overlap(w_ha * rha);
            let cc = ch * sys.ct_c[acc];
            let cc_eff = cc / (1.0 + (cc / INTER_HB_CC_CAP).powi(2)).sqrt();
            let q_neg = if is_mono {
                (-sys.q_formal[acc]).max(0.0)
            } else {
                0.0
            };
            let (ion_t, dion_dr) = if q_neg > 0.0 {
                let z_r = rha / INTER_HB_R_ION;
                let z3 = z_r * z_r * z_r;
                let denom = 1.0 + z3 * z_r;
                (
                    INTER_HB_ION_AMP * q_neg / denom,
                    -INTER_HB_ION_AMP * q_neg * 4.0 * z3 / (INTER_HB_R_ION * denom * denom),
                )
            } else {
                (0.0, 0.0)
            };
            let inner = cc_eff * ov + ion_t;
            let dinner_dr = cc_eff * dov_dx * w_ha + dion_dr;
            let t_val = fsw * inner;
            let dt_dr = dfsw * inner + fsw * dinner_dr;
            let omega = t_val * c4;
            out.dispersion -= chi * omega;

            let ang_coeff = -chi * t_val * 4.0 * c3;
            for ax in 0..3 {
                let gu = -omega * dchi_dr * uhat[ax] + ang_coeff * (vhat[ax] - cpsi * uhat[ax]) / rdh;
                let gv = -chi * dt_dr * c4 * vhat[ax] + ang_coeff * (uhat[ax] - cpsi * vhat[ax]) / rha;
                grad[h_idx][ax] += gu - gv;
                grad[d_idx][ax] -= gu;
                grad[acc][ax] += gv;
            }
        }
    }
}
