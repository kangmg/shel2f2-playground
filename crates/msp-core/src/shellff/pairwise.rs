//! Pairwise terms: density-overlap exchange repulsion and Tang-Toennies damped C6/C8
//! dispersion. [`pair_terms`] sums them over atoms of different fragments; the same pair
//! function serves the intramolecular 1-4 / 1-5+ pairs (see `intra.rs`). Both share the
//! range parameter `B_ij = sqrt(a_i a_j)` with the charge functional.

use super::intra::{INTER_HB_CC_CAP, INTER_HB_R_ION, INTER_HB_SOFT_WS};
use super::kernels::{overlap, overlap_and_tt68, switch};
use super::params::{FarFieldMode, ShellOptions, ShellSystem};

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

    if x > 44.0 {
        let radial = 6.0 * c6 * inv_r6 * inv_r + 8.0 * c8 * inv_r8 * inv_r;
        return (0.0, -(c6 * inv_r6 + c8 * inv_r8), radial);
    }

    let amplitude = sys.rep_k[i] * sys.rep_k[j];
    let ((s, ds_dx), (f6, df6), (f8, df8)) = overlap_and_tt68(x);
    let mut radial = amplitude * ds_dx * width;
    radial -= (df6 * width - 6.0 * f6 * inv_r) * c6 * inv_r6
        + (df8 * width - 8.0 * f8 * inv_r) * c8 * inv_r8;
    (amplitude * s, -(f6 * c6 * inv_r6 + f8 * c8 * inv_r8), radial)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn pair_energy_precomp(
    width: f64,
    amplitude: f64,
    c6: f64,
    c8: f64,
    r2: f64,
) -> (f64, f64, f64) {
    let inv_r2 = 1.0 / r2;
    let inv_r6 = inv_r2 * inv_r2 * inv_r2;
    let inv_r8 = inv_r6 * inv_r2;
    let r = r2.sqrt();
    let x = width * r;
    if x > 44.0 {
        let e6 = c6 * inv_r6;
        let e8 = c8 * inv_r8;
        return (0.0, -(e6 + e8), (6.0 * e6 + 8.0 * e8) * inv_r2);
    }
    let inv_r = 1.0 / r;
    let ((s, ds_dx), (f6, df6), (f8, df8)) = overlap_and_tt68(x);
    let radial = amplitude * ds_dx * width
        - (df6 * width - 6.0 * f6 * inv_r) * c6 * inv_r6
        - (df8 * width - 8.0 * f8 * inv_r) * c8 * inv_r8;
    (amplitude * s, -(f6 * c6 * inv_r6 + f8 * c8 * inv_r8), radial * inv_r)
}

/// Sum [`pair_energy`] over all pairs of different fragments, adding `dE/dR` to `grad`.
pub fn pair_terms(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    grad: &mut [[f64; 3]],
) -> PairEnergies {
    let n = sys.n_atoms();
    if n < 2 {
        return PairEnergies::default();
    }
    let a_min = sys.slater_a.iter().copied().fold(f64::INFINITY, f64::min);
    let r_sr = if a_min > 0.0 { 44.0 / a_min } else { 0.0 };
    let r_sr2 = r_sr * r_sr;
    let sa: Vec<f64> = sys.slater_a.iter().map(|&a| a.sqrt()).collect();
    let sc6: Vec<f64> = sys.c6.iter().map(|&c| c.sqrt()).collect();
    let sc8: Vec<f64> = sc6
        .iter()
        .zip(&sys.sqrt_q)
        .map(|(&c, &q)| c * q)
        .collect();
    let px: Vec<f64> = pos.iter().map(|p| p[0]).collect();
    let py: Vec<f64> = pos.iter().map(|p| p[1]).collect();
    let pz: Vec<f64> = pos.iter().map(|p| p[2]).collect();
    let s6 = opts.s6;
    let s8_3 = 3.0 * opts.s8;

    // Opt-in O(N) spatial cell-list smooth-cutoff dispersion + exchange-repulsion when FMM/Cutoff is active.
    if opts.far_field != FarFieldMode::Exact && n >= 128 {
        let r_cut_disp = match opts.far_field {
            FarFieldMode::Cutoff { r_cut, .. } => r_cut.max(24.0),
            _ => 24.0,
        };
        let r_on_disp = (r_cut_disp - 3.0).max(0.5 * r_cut_disp);
        let r_cut2 = r_cut_disp * r_cut_disp;
        let inv_cell = 1.0 / r_cut_disp;
        let (mut min_x, mut min_y, mut min_z) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        for i in 0..n {
            min_x = min_x.min(px[i]);
            min_y = min_y.min(py[i]);
            min_z = min_z.min(pz[i]);
        }
        let mut cells: std::collections::HashMap<(i64, i64, i64), Vec<usize>> =
            std::collections::HashMap::new();
        for i in 0..n {
            let key = (
                ((px[i] - min_x) * inv_cell).floor() as i64,
                ((py[i] - min_y) * inv_cell).floor() as i64,
                ((pz[i] - min_z) * inv_cell).floor() as i64,
            );
            cells.entry(key).or_default().push(i);
        }
        let mut cell_keys: Vec<(i64, i64, i64)> = cells.keys().copied().collect();
        cell_keys.sort_unstable();
        let mut total = PairEnergies::default();
        for &(cx, cy, cz) in &cell_keys {
            let list_a = &cells[&(cx, cy, cz)];
            for dx_c in 0..=1 {
                for dy_c in -1..=1 {
                    for dz_c in -1..=1 {
                        if dx_c == 0 && (dy_c < 0 || (dy_c == 0 && dz_c < 0)) {
                            continue;
                        }
                        let nb = (cx + dx_c, cy + dy_c, cz + dz_c);
                        let Some(list_b) = cells.get(&nb) else { continue };
                        let same_cell = dx_c == 0 && dy_c == 0 && dz_c == 0;
                        for (ia, &i) in list_a.iter().enumerate() {
                            let j_slice = if same_cell { &list_a[ia + 1..] } else { list_b.as_slice() };
                            let fi = sys.frag[i];
                            let (xi, yi, zi) = (px[i], py[i], pz[i]);
                            let sai = sa[i];
                            let rki = sys.rep_k[i];
                            let c6i = s6 * sc6[i];
                            let c8i = s8_3 * sc8[i];
                            for &j in j_slice {
                                if fi == sys.frag[j] {
                                    continue;
                                }
                                let dx = xi - px[j];
                                let dy = yi - py[j];
                                let dz = zi - pz[j];
                                let r2 = dx * dx + dy * dy + dz * dz;
                                if r2 >= r_cut2 || r2 <= 1.0e-12 {
                                    continue;
                                }
                                let (e_xr, e_disp, fac_raw) = pair_energy_precomp(
                                    sai * sa[j],
                                    rki * sys.rep_k[j],
                                    c6i * sc6[j],
                                    c8i * sc8[j],
                                    r2,
                                );
                                let r = r2.sqrt();
                                let (f_sw, df_sw) = switch(r, r_on_disp, r_cut_disp);
                                total.exchange_repulsion += e_xr * f_sw;
                                total.dispersion += e_disp * f_sw;
                                let fac = fac_raw * f_sw + (e_xr + e_disp) * df_sw / r;
                                let gx = fac * dx;
                                let gy = fac * dy;
                                let gz = fac * dz;
                                grad[i][0] += gx;
                                grad[i][1] += gy;
                                grad[i][2] += gz;
                                grad[j][0] -= gx;
                                grad[j][1] -= gy;
                                grad[j][2] -= gz;
                            }
                        }
                    }
                }
            }
        }
        add_inter_hb_donor_softening(sys, pos, opts, &mut total, grad);
        return total;
    }

    #[cfg(feature = "rayon")]
    if n >= 384 {
        use rayon::prelude::*;
        let n_pairs = n * n.saturating_sub(1) / 2;
        let target = n_pairs.div_ceil(32).max(1);
        let mut ranges = Vec::with_capacity(32);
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
                        let fi = sys.frag[i];
                        let (xi, yi, zi) = (px[i], py[i], pz[i]);
                        let sai = sa[i];
                        let rki = sys.rep_k[i];
                        let c6i = s6 * sc6[i];
                        let c8i = s8_3 * sc8[i];
                        let (mut gix, mut giy, mut giz) = (0.0, 0.0, 0.0);
                        for j in (i + 1)..n {
                            if fi == sys.frag[j] {
                                continue;
                            }
                            let dx = xi - px[j];
                            let dy = yi - py[j];
                            let dz = zi - pz[j];
                            let r2 = dx * dx + dy * dy + dz * dz;
                            if r2 >= r_sr2 {
                                let inv_r2 = 1.0 / r2;
                                let inv_r6 = inv_r2 * inv_r2 * inv_r2;
                                let e6 = (c6i * sc6[j]) * inv_r6;
                                let e8 = (c8i * sc8[j]) * inv_r6 * inv_r2;
                                loc_e.dispersion -= e6 + e8;
                                let fac = (6.0 * e6 + 8.0 * e8) * inv_r2;
                                let gx = fac * dx;
                                let gy = fac * dy;
                                let gz = fac * dz;
                                gix += gx;
                                giy += gy;
                                giz += gz;
                                loc_g[j][0] -= gx;
                                loc_g[j][1] -= gy;
                                loc_g[j][2] -= gz;
                            } else {
                                let (e_xr, e_disp, fac) = pair_energy_precomp(
                                    sai * sa[j],
                                    rki * sys.rep_k[j],
                                    c6i * sc6[j],
                                    c8i * sc8[j],
                                    r2,
                                );
                                loc_e.exchange_repulsion += e_xr;
                                loc_e.dispersion += e_disp;
                                let gx = fac * dx;
                                let gy = fac * dy;
                                let gz = fac * dz;
                                gix += gx;
                                giy += gy;
                                giz += gz;
                                loc_g[j][0] -= gx;
                                loc_g[j][1] -= gy;
                                loc_g[j][2] -= gz;
                            }
                        }
                        loc_g[i][0] += gix;
                        loc_g[i][1] += giy;
                        loc_g[i][2] += giz;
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
        let fi = sys.frag[i];
        let (xi, yi, zi) = (px[i], py[i], pz[i]);
        let sai = sa[i];
        let rki = sys.rep_k[i];
        let c6i = s6 * sc6[i];
        let c8i = s8_3 * sc8[i];
        let (mut gix, mut giy, mut giz) = (0.0, 0.0, 0.0);
        for j in (i + 1)..n {
            if fi == sys.frag[j] {
                continue;
            }
            let dx = xi - px[j];
            let dy = yi - py[j];
            let dz = zi - pz[j];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 >= r_sr2 {
                let inv_r2 = 1.0 / r2;
                let inv_r6 = inv_r2 * inv_r2 * inv_r2;
                let e6 = (c6i * sc6[j]) * inv_r6;
                let e8 = (c8i * sc8[j]) * inv_r6 * inv_r2;
                out.dispersion -= e6 + e8;
                let fac = (6.0 * e6 + 8.0 * e8) * inv_r2;
                let gx = fac * dx;
                let gy = fac * dy;
                let gz = fac * dz;
                gix += gx;
                giy += gy;
                giz += gz;
                grad[j][0] -= gx;
                grad[j][1] -= gy;
                grad[j][2] -= gz;
            } else {
                let (e_xr, e_disp, fac) = pair_energy_precomp(
                    sai * sa[j],
                    rki * sys.rep_k[j],
                    c6i * sc6[j],
                    c8i * sc8[j],
                    r2,
                );
                out.exchange_repulsion += e_xr;
                out.dispersion += e_disp;
                let gx = fac * dx;
                let gy = fac * dy;
                let gz = fac * dz;
                gix += gx;
                giy += gy;
                giz += gz;
                grad[j][0] -= gx;
                grad[j][1] -= gy;
                grad[j][2] -= gz;
            }
        }
        grad[i][0] += gix;
        grad[i][1] += giy;
        grad[i][2] += giz;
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
    let mut frag_size = std::collections::HashMap::new();
    for &f in &sys.frag {
        *frag_size.entry(f).or_insert(0usize) += 1;
    }
    let acceptors: Vec<(usize, bool)> = (0..sys.n_atoms())
        .filter(|&a| sys.ct_class[a] == -1)
        .map(|a| (a, frag_size[&sys.frag[a]] == 1))
        .collect();
    if acceptors.is_empty() {
        return;
    }
    let ws = INTER_HB_SOFT_WS;
    let k2 = sys.inter_hb_soft_k2;
    let r_off2 = opts.r_off * opts.r_off;
    let inv_cell = 1.0 / opts.r_off.max(1.0);
    type AccGrid = std::collections::HashMap<(i64, i64, i64), Vec<(usize, bool)>>;
    let acc_grid: Option<AccGrid> =
        if acceptors.len() >= 128 {
            let mut m: AccGrid = std::collections::HashMap::new();
            for &(acc, is_mono) in &acceptors {
                let key = (
                    (pos[acc][0] * inv_cell).floor() as i64,
                    (pos[acc][1] * inv_cell).floor() as i64,
                    (pos[acc][2] * inv_cell).floor() as i64,
                );
                m.entry(key).or_default().push((acc, is_mono));
            }
            Some(m)
        } else {
            None
        };
    let mut nearby = Vec::new();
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
        let cand_slice: &[(usize, bool)] = if let Some(ref grid) = acc_grid {
            nearby.clear();
            let cx = (pos[h_idx][0] * inv_cell).floor() as i64;
            let cy = (pos[h_idx][1] * inv_cell).floor() as i64;
            let cz = (pos[h_idx][2] * inv_cell).floor() as i64;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            nearby.extend_from_slice(bucket);
                        }
                    }
                }
            }
            &nearby
        } else {
            &acceptors
        };
        for &(acc, is_mono) in cand_slice {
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
            let (ion_t, dion_dr) = if q_neg > 0.0 && sys.inter_hb_ion_amp > 0.0 {
                let z_r = rha / INTER_HB_R_ION;
                let z3 = z_r * z_r * z_r;
                let denom = 1.0 + z3 * z_r;
                (
                    sys.inter_hb_ion_amp * q_neg / denom,
                    -sys.inter_hb_ion_amp * q_neg * 4.0 * z3 / (INTER_HB_R_ION * denom * denom),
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
