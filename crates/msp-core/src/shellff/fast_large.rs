//! Stage-3 large-system acceleration (`N >= 640`): 3D spatial cell-list for short-range
//! Slater/Thole/CT corrections + L2-cache-resident SoA Rayon far-field operators.
//!
//! Eliminates the `O(N^2)` `Pair`/`MatPair` heap allocation (~936 MB at 3000 atoms -> ~15 MB)
//! while maintaining exact `< 1e-11 Eh` numerical parity with the dense pair-table path.

use std::collections::HashMap;
use std::f64::consts::{FRAC_2_SQRT_PI, PI};

use super::fmm::FmmTree;
use super::kernels::{erfc, slater_pair, slater_slater, thole};
use super::params::{coincident_atoms, FarFieldMode, ShellOptions, ShellSystem, ShellffError};

/// One short-range or non-unit-`pol_w` pair storing ONLY deltas relative to the bare far-field
/// kernel (`1/r`, `1/r^3`, `3/r^5`, `15/r^7`, `pol_w = 1.0`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SrPair {
    pub i: u32,
    pub j: u32,
    pub inter: bool,
    pub pol_w: f64,
    pub d: [f64; 3],
    pub r: f64,
    pub coul: f64,
    /// `coul - 1/r`
    pub dcoul: f64,
    /// `dcoul/dr - (-1/r^2)`
    pub d_dcoul_dr: f64,
    pub dpen_i: f64,
    pub dpen_j: f64,
    pub dcore: f64,
    /// `t3 - 1/r^3`, `pol_w * t3 - 1/r^3`, `t5 - 3/r^5`, `pol_w * t5 - 3/r^5`, `t7 - 15/r^7`
    pub dt3: f64,
    pub dt3c: f64,
    pub dt5: f64,
    pub dt5c: f64,
    pub dt7: f64,
    pub t3: f64,
    pub t5: f64,
    pub t7: f64,
}

/// Compact `O(N)` SoA coordinates + `O(N)` short-range delta list + optional `O(N)` FMM/Cutoff backend.
#[derive(Clone, Debug)]
pub(crate) struct LargeFastTable {
    pub n: usize,
    pub px: Vec<f64>,
    pub py: Vec<f64>,
    pub pz: Vec<f64>,
    pub inv_alpha: Vec<f64>,
    pub sr: Vec<SrPair>,
    /// Quick lookup `(min(i,j), max(i,j)) -> index in sr` for covalent bonds & short-range edges.
    pub sr_map: HashMap<(usize, usize), usize>,
    /// Optional `O(N)` symmetric Cartesian FMM octree (`FarFieldMode::Fmm`).
    pub fmm: Option<FmmTree>,
    /// Optional Wolf/DSF spherical cutoff self-terms `(self_q, self_mu)` (`FarFieldMode::Cutoff`).
    /// When `Some`, `self.sr` contains all pairs within `r_cut` and no far-field bare loop is run.
    pub wolf_self: Option<(f64, f64)>,
}

#[inline]
fn wolf_b0123(r: f64, alpha: f64) -> [f64; 4] {
    let inv_r = 1.0 / r;
    let inv_r2 = inv_r * inv_r;
    if alpha <= 0.0 {
        let t3 = inv_r2 * inv_r;
        let t5 = 3.0 * t3 * inv_r2;
        let t7 = 5.0 * t5 * inv_r2;
        return [inv_r, t3, t5, t7];
    }
    let ar = alpha * r;
    let a2 = alpha * alpha;
    let g = FRAC_2_SQRT_PI * alpha * (-ar * ar).exp();
    let b0 = erfc(ar) * inv_r;
    let b1 = (b0 + g) * inv_r2;
    let b2 = (3.0 * b1 + 2.0 * a2 * g) * inv_r2;
    let b3 = (5.0 * b2 + 4.0 * a2 * a2 * g) * inv_r2;
    [b0, b1, b2, b3]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Build the `O(N)` spatial cell-list short-range delta table + core penetration potential/energy.
pub(crate) fn build_large_fast(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    need_thole: bool,
) -> Result<(LargeFastTable, Vec<f64>, f64), ShellffError> {
    let n = sys.n_atoms();
    let px: Vec<f64> = pos.iter().map(|p| p[0]).collect();
    let py: Vec<f64> = pos.iter().map(|p| p[1]).collect();
    let pz: Vec<f64> = pos.iter().map(|p| p[2]).collect();

    let a_min = sys.slater_a.iter().copied().fold(f64::INFINITY, f64::min);
    let alpha_max = sys.alpha.iter().copied().fold(0.0_f64, f64::max);
    let r_slater = if a_min > 0.0 { 42.0 / a_min } else { 0.0 };
    let r_thole = if need_thole && opts.a_thole > 0.0 {
        (38.0 * alpha_max / opts.a_thole).cbrt()
    } else {
        0.0
    };
    let cutoff_cfg = match opts.far_field {
        FarFieldMode::Cutoff { r_cut, alpha } => {
            if !(r_cut.is_finite() && r_cut > 0.0) {
                return Err(ShellffError::InvalidInput("cutoff r_cut must be finite and > 0".into()));
            }
            if !(alpha.is_finite() && alpha >= 0.0) {
                return Err(ShellffError::InvalidInput("cutoff alpha must be finite and >= 0".into()));
            }
            Some((r_cut, alpha))
        }
        FarFieldMode::Fmm { theta, .. } => {
            if !(theta.is_finite() && theta > 0.0 && theta < 1.0) {
                return Err(ShellffError::InvalidInput("fmm theta must be finite and in (0, 1)".into()));
            }
            None
        }
        FarFieldMode::Exact => None,
    };
    let r_sr = match cutoff_cfg {
        Some((r_cut, _)) => r_slater.max(r_thole).max(opts.r_off).max(r_cut),
        None => r_slater.max(r_thole).max(opts.r_off),
    };
    let r_sr2 = r_sr * r_sr;
    let inv_cell = 1.0 / r_sr.max(1.0);
    let inv_alpha: Vec<f64> = sys.alpha.iter().map(|&a| 1.0 / a).collect();
    let inv_sqrt_alpha: Vec<f64> = inv_alpha.iter().map(|&ia| ia.sqrt()).collect();

    // 3D spatial hash of atoms into cells of width `r_sr` (i64 avoids i32 overflow at extreme coords).
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    for i in 0..n {
        min_x = min_x.min(px[i]);
        min_y = min_y.min(py[i]);
        min_z = min_z.min(pz[i]);
    }
    let cell_of = |i: usize| -> (i64, i64, i64) {
        (
            ((px[i] - min_x) * inv_cell).floor() as i64,
            ((py[i] - min_y) * inv_cell).floor() as i64,
            ((pz[i] - min_z) * inv_cell).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(n / 4 + 16);
    for i in 0..n {
        grid.entry(cell_of(i)).or_default().push(i);
    }

    // Collect duplicate-free candidate pairs `(i < j)`: all pairs within `r_sr` PLUS all
    // intra-fragment pairs where `pol_w != 1.0` (1-2/1-3/1-4 in v3, or same-fragment in v1/v2)
    // that fall outside `r_sr`.
    let mut cand: Vec<(usize, usize)> = Vec::with_capacity(n * 48);
    for (&(cx, cy, cz), atoms_a) in &grid {
        // Pairs inside the same cell
        for ia in 0..atoms_a.len() {
            let a = atoms_a[ia];
            for &b in &atoms_a[ia + 1..] {
                let (i, j) = if a < b { (a, b) } else { (b, a) };
                let dx = px[i] - px[j];
                let dy = py[i] - py[j];
                let dz = pz[i] - pz[j];
                if dx * dx + dy * dy + dz * dz < r_sr2 {
                    cand.push((i, j));
                }
            }
        }
        // Pairs with the 13 forward-half neighboring cells (avoids visiting any cell pair twice!)
        for dz_c in -1i64..=1 {
            let Some(nz) = cz.checked_add(dz_c) else {
                continue;
            };
            for dy_c in -1i64..=1 {
                let Some(ny) = cy.checked_add(dy_c) else {
                    continue;
                };
                for dx_c in -1i64..=1 {
                    if (dx_c, dy_c, dz_c) <= (0, 0, 0) {
                        continue;
                    }
                    let Some(nx) = cx.checked_add(dx_c) else {
                        continue;
                    };
                    if let Some(atoms_b) = grid.get(&(nx, ny, nz)) {
                        for &a in atoms_a {
                            for &b in atoms_b {
                                let (i, j) = if a < b { (a, b) } else { (b, a) };
                                let dx = px[i] - px[j];
                                let dy = py[i] - py[j];
                                let dz = pz[i] - pz[j];
                                if dx * dx + dy * dy + dz * dz < r_sr2 {
                                    cand.push((i, j));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Include same-fragment excluded pairs (pol_w == 0) that fell outside `r_sr` without duplicates.
    if sys.v3_physics {
        for (i, near) in sys.intra_near.iter().enumerate() {
            for &(j_u32, _) in near {
                let j = j_u32 as usize;
                let dx = px[i] - px[j];
                let dy = py[i] - py[j];
                let dz = pz[i] - pz[j];
                if dx * dx + dy * dy + dz * dz >= r_sr2 {
                    cand.push((i, j));
                }
            }
        }
    } else {
        for atoms in sys.fragment_atoms() {
            for ia in 0..atoms.len() {
                let a = atoms[ia];
                for &b in &atoms[ia + 1..] {
                    let (i, j) = if a < b { (a, b) } else { (b, a) };
                    let dx = px[i] - px[j];
                    let dy = py[i] - py[j];
                    let dz = pz[i] - pz[j];
                    if dx * dx + dy * dy + dz * dz >= r_sr2 {
                        cand.push((i, j));
                    }
                }
            }
        }
    }

    let with_core = opts.core_penetration;
    let eval_pair = |i: usize, j: usize| -> Result<Option<(SrPair, f64, f64, f64)>, ShellffError> {
        let d = [px[i] - px[j], py[i] - py[j], pz[i] - pz[j]];
        let r2 = dot3(d, d);
        if r2 == 0.0 {
            return Err(coincident_atoms(i, j));
        }
        let r = r2.sqrt();
        let inter = sys.frag[i] != sys.frag[j];
        let (pen_w, pol_w) = if inter {
            (1.0, 1.0)
        } else if sys.v3_physics {
            match sys
                .intra_near
                .get(i)
                .and_then(|v| v.binary_search_by_key(&(j as u32), |&(u, _)| u).ok().map(|idx| v[idx].1))
            {
                Some(3) => (sys.intra_pen_14, 0.0),
                Some(_) => (0.0, 0.0),
                None => (1.0, 1.0),
            }
        } else {
            (0.0, 0.0)
        };
        let a_min_p = sys.slater_a[i].min(sys.slater_a[j]);
        let slater_far = a_min_p * r > 42.0;
        let x_thole = if need_thole {
            opts.a_thole * r2 * r * inv_sqrt_alpha[i] * inv_sqrt_alpha[j]
        } else {
            f64::INFINITY
        };
        let thole_far = !need_thole || x_thole > 38.0;
        // Skip storing pairs whose short-range Slater/Thole deltas are identically zero to f64 precision
        // and that are outside CT cutoff with unit pol_w (unless Wolf cutoff mode stores all pairs < r_cut).
        if cutoff_cfg.is_none() && slater_far && thole_far && pol_w == 1.0 && inter && r >= opts.r_off {
            return Ok(None);
        }
        let inv_r = 1.0 / r;
        let inv_r2 = inv_r * inv_r;
        let slater = (!slater_far && pen_w > 0.0 && with_core)
            .then(|| slater_pair(sys.slater_a[i], sys.slater_a[j], r));
        let (coul, dcoul_dr) = if slater_far {
            (inv_r, -inv_r2)
        } else {
            match slater {
                Some(k) => (k[0], k[1]),
                None => slater_slater(sys.slater_a[i], sys.slater_a[j], r),
            }
        };
        let (mut dpen_i, mut dpen_j, mut dcore) = (0.0, 0.0, 0.0);
        let (mut pi_c, mut pj_c, mut ec_p) = (0.0, 0.0, 0.0);
        if let Some([_, _, f1i, d1i, f1j, d1j]) = slater {
            let pen_i = pen_w * (f1i - coul);
            dpen_i = pen_w * (d1i - dcoul_dr);
            let pen_j = pen_w * (f1j - coul);
            dpen_j = pen_w * (d1j - dcoul_dr);
            let core = pen_w * (inv_r - f1i - f1j + coul);
            dcore = pen_w * (-inv_r2 - d1i - d1j + dcoul_dr);
            pi_c = sys.z_val[j] * pen_i;
            pj_c = sys.z_val[i] * pen_j;
            ec_p = sys.z_val[i] * sys.z_val[j] * core;
        }
        let inv_r3 = inv_r2 * inv_r;
        let bare_t3 = inv_r3;
        let bare_t5 = 3.0 * inv_r3 * inv_r2;
        let bare_t7 = 15.0 * inv_r3 * inv_r2 * inv_r2;
        let (t3, t5, t7) = if need_thole {
            let [l3, l5, l7] = if thole_far {
                [1.0, 1.0, 1.0]
            } else {
                thole(r, sys.alpha[i], sys.alpha[j], opts.a_thole)
            };
            (l3 * bare_t3, l5 * bare_t5, l7 * bare_t7)
        } else {
            (0.0, 0.0, 0.0)
        };
        let (dcoul_out, d_dcoul_out, dt3_out, dt3c_out, dt5_out, dt5c_out, dt7_out, t3_s, t5_s, t7_s) =
            if let Some((_, alpha)) = cutoff_cfg {
                let [b0, b1, b2, b3] = wolf_b0123(r, alpha);
                let c_w = b0 + (coul - inv_r);
                let dc_w = -r * b1 + (dcoul_dr + inv_r2);
                let (tw3, tw5, tw7) = if need_thole {
                    (b1 + (t3 - bare_t3), b2 + (t5 - bare_t5), b3 + (t7 - bare_t7))
                } else {
                    (0.0, 0.0, 0.0)
                };
                (
                    c_w,
                    dc_w,
                    tw3,
                    pol_w * tw3,
                    tw5,
                    pol_w * tw5,
                    tw7,
                    tw3,
                    tw5,
                    tw7,
                )
            } else {
                (
                    coul - inv_r,
                    dcoul_dr + inv_r2,
                    t3 - bare_t3,
                    pol_w * t3 - bare_t3,
                    t5 - bare_t5,
                    pol_w * t5 - bare_t5,
                    t7 - bare_t7,
                    t3,
                    t5,
                    t7,
                )
            };
        Ok(Some((
            SrPair {
                i: i as u32,
                j: j as u32,
                inter,
                pol_w,
                d,
                r,
                coul,
                dcoul: dcoul_out,
                d_dcoul_dr: d_dcoul_out,
                dpen_i,
                dpen_j,
                dcore,
                dt3: dt3_out,
                dt3c: dt3c_out,
                dt5: dt5_out,
                dt5c: dt5c_out,
                dt7: dt7_out,
                t3: t3_s,
                t5: t5_s,
                t7: t7_s,
            },
            pi_c,
            pj_c,
            ec_p,
        )))
    };

    let mut sr = Vec::with_capacity(cand.len() / 2 + 64);
    let mut phi_core = vec![0.0; n];
    let mut e_core = 0.0;
    #[cfg(feature = "rayon")]
    if cand.len() >= 4096 {
        use rayon::prelude::*;
        let chunk_sz = (cand.len() / 16).max(512);
        type SrChunk = Result<(Vec<SrPair>, Vec<f64>, f64), ShellffError>;
        let chunks: Vec<SrChunk> =
            crate::run_in_rayon_pool(|| {
                cand.par_chunks(chunk_sz)
                    .map(|slice| {
                        let mut loc_sr = Vec::with_capacity(slice.len() / 2 + 16);
                        let mut loc_phi = vec![0.0; n];
                        let mut loc_ec = 0.0;
                        for &(i, j) in slice {
                            if let Some((p, pi_c, pj_c, ec_p)) = eval_pair(i, j)? {
                                loc_phi[i] += pi_c;
                                loc_phi[j] += pj_c;
                                loc_ec += ec_p;
                                loc_sr.push(p);
                            }
                        }
                        Ok((loc_sr, loc_phi, loc_ec))
                    })
                    .collect()
            });
        for item in chunks {
            let (mut loc_sr, loc_phi, loc_ec) = item?;
            sr.append(&mut loc_sr);
            for (dst, &src) in phi_core.iter_mut().zip(&loc_phi) {
                *dst += src;
            }
            e_core += loc_ec;
        }
    } else {
        for &(i, j) in &cand {
            if let Some((p, pi_c, pj_c, ec_p)) = eval_pair(i, j)? {
                phi_core[i] += pi_c;
                phi_core[j] += pj_c;
                e_core += ec_p;
                sr.push(p);
            }
        }
    }
    #[cfg(not(feature = "rayon"))]
    for &(i, j) in &cand {
        if let Some((p, pi_c, pj_c, ec_p)) = eval_pair(i, j)? {
            phi_core[i] += pi_c;
            phi_core[j] += pj_c;
            e_core += ec_p;
            sr.push(p);
        }
    }

    // Populate compact `sr_map` ONLY for pairs that `pair_rdc` can query: intra-fragment pairs
    // (covalent bonds) and inter-fragment CT / sigma-hole candidate pairs within `r_off`.
    let has_sigma = !sys.sigma_c.is_empty();
    let mut sr_map = HashMap::with_capacity(sys.bonds.len() * 2 + 64);
    for (idx, p) in sr.iter().enumerate() {
        let (i, j) = (p.i as usize, p.j as usize);
        let need_map = !p.inter
            || (p.r < opts.r_off
                && (super::params::ct_pair_allowed(sys.ct_class[i], sys.ct_class[j])
                    || (has_sigma && (sys.sigma_c[i] > 0.0 || sys.sigma_c[j] > 0.0))));
        if need_map {
            sr_map.insert((i, j), idx);
        }
    }
    let fmm = match opts.far_field {
        FarFieldMode::Fmm { theta, leaf_size } => Some(FmmTree::build(&px, &py, &pz, theta, leaf_size)),
        _ => None,
    };
    let wolf_self = cutoff_cfg.map(|(_, alpha)| {
        let sq = FRAC_2_SQRT_PI * alpha;
        let sm = (4.0 / 3.0) * alpha * alpha * alpha / PI.sqrt();
        (sq, sm)
    });
    Ok((
        LargeFastTable {
            n,
            px,
            py,
            pz,
            inv_alpha,
            sr,
            sr_map,
            fmm,
            wolf_self,
        },
        phi_core,
        e_core,
    ))
}

impl LargeFastTable {
    /// `out = A q` using L2-cache-resident SoA bare `1/r` (or FMM/Cutoff) + `O(N)` `sr` delta correction.
    pub(crate) fn hardness(&self, sys: &ShellSystem, q: &[f64], out: &mut [f64]) {
        let n = self.n;
        let (px, py, pz) = (&self.px, &self.py, &self.pz);
        if let Some(ref tree) = self.fmm {
            tree.eval_coupled_bare(q, None, out, None);
            for i in 0..n {
                out[i] += sys.eta[i] * q[i];
            }
        } else if let Some((self_q, _)) = self.wolf_self {
            for i in 0..n {
                out[i] = (sys.eta[i] - self_q) * q[i];
            }
        } else {
            #[cfg(feature = "rayon")]
            {
                use rayon::prelude::*;
                crate::run_in_rayon_pool(|| {
                    out.par_iter_mut().enumerate().for_each(|(i, oi)| {
                        let (xi, yi, zi) = (px[i], py[i], pz[i]);
                        let mut acc = sys.eta[i] * q[i];
                        for j in 0..i {
                            let dx = xi - px[j];
                            let dy = yi - py[j];
                            let dz = zi - pz[j];
                            acc += q[j] / (dx * dx + dy * dy + dz * dz).sqrt();
                        }
                        for j in (i + 1)..n {
                            let dx = xi - px[j];
                            let dy = yi - py[j];
                            let dz = zi - pz[j];
                            acc += q[j] / (dx * dx + dy * dy + dz * dz).sqrt();
                        }
                        *oi = acc;
                    });
                });
            }
            #[cfg(not(feature = "rayon"))]
            {
                for i in 0..n {
                    let (xi, yi, zi) = (px[i], py[i], pz[i]);
                    let mut acc = sys.eta[i] * q[i];
                    for j in 0..n {
                        if i == j {
                            continue;
                        }
                        let dx = xi - px[j];
                        let dy = yi - py[j];
                        let dz = zi - pz[j];
                        acc += q[j] / (dx * dx + dy * dy + dz * dz).sqrt();
                    }
                    out[i] = acc;
                }
            }
        }
        for p in &self.sr {
            let (i, j) = (p.i as usize, p.j as usize);
            out[i] += p.dcoul * q[j];
            out[j] += p.dcoul * q[i];
        }
    }

    /// `out = G q` (Thole-damped field of `pol_w` charges at each dipole).
    pub(crate) fn charge_field(&self, q: &[f64], out: &mut [f64]) {
        let n = self.n;
        let (px, py, pz) = (&self.px, &self.py, &self.pz);
        if let Some(ref tree) = self.fmm {
            let mut tmp_phi = vec![0.0; n];
            tree.eval_coupled_bare(q, None, &mut tmp_phi, Some(out));
            for v in out.iter_mut() {
                *v = -*v;
            }
        } else if self.wolf_self.is_some() {
            out.fill(0.0);
        } else {
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            crate::run_in_rayon_pool(|| {
                out.par_chunks_exact_mut(3).enumerate().for_each(|(i, oi)| {
                    let (xi, yi, zi) = (px[i], py[i], pz[i]);
                    let (mut fx, mut fy, mut fz) = (0.0, 0.0, 0.0);
                    for j in 0..i {
                        let dx = xi - px[j];
                        let dy = yi - py[j];
                        let dz = zi - pz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let s = q[j] * inv_r * inv_r * inv_r;
                        fx += s * dx;
                        fy += s * dy;
                        fz += s * dz;
                    }
                    for j in (i + 1)..n {
                        let dx = xi - px[j];
                        let dy = yi - py[j];
                        let dz = zi - pz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let s = q[j] * inv_r * inv_r * inv_r;
                        fx += s * dx;
                        fy += s * dy;
                        fz += s * dz;
                    }
                    oi[0] = fx;
                    oi[1] = fy;
                    oi[2] = fz;
                });
            });
        }
        #[cfg(not(feature = "rayon"))]
        {
            out.fill(0.0);
            for i in 0..n {
                let (xi, yi, zi) = (px[i], py[i], pz[i]);
                for j in (i + 1)..n {
                    let dx = xi - px[j];
                    let dy = yi - py[j];
                    let dz = zi - pz[j];
                    let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                    let t3 = inv_r * inv_r * inv_r;
                    out[3 * i] += t3 * dx * q[j];
                    out[3 * i + 1] += t3 * dy * q[j];
                    out[3 * i + 2] += t3 * dz * q[j];
                    out[3 * j] -= t3 * dx * q[i];
                    out[3 * j + 1] -= t3 * dy * q[i];
                    out[3 * j + 2] -= t3 * dz * q[i];
                }
            }
        }
        }
        for p in &self.sr {
            let (i, j) = (p.i as usize, p.j as usize);
            for k in 0..3 {
                let e = p.dt3c * p.d[k];
                out[3 * i + k] += e * q[j];
                out[3 * j + k] -= e * q[i];
            }
        }
    }

    /// One pass L2-cache-resident SoA coupled matvec using caller-provided scratch buffers:
    /// `w = A q - G^T mu` and `out_mu = (alpha^-1 - T) mu - G q`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn coupled_with_scratch(
        &self,
        sys: &ShellSystem,
        q: &[f64],
        mu: &[f64],
        w: &mut [f64],
        out_mu: &mut [f64],
        mx: &mut [f64],
        my: &mut [f64],
        mz: &mut [f64],
    ) {
        let n = self.n;
        let (px, py, pz) = (&self.px, &self.py, &self.pz);
        let inv_alpha = &self.inv_alpha;
        for i in 0..n {
            mx[i] = mu[3 * i];
            my[i] = mu[3 * i + 1];
            mz[i] = mu[3 * i + 2];
        }
        let (mx_s, my_s, mz_s) = (&mx[..n], &my[..n], &mz[..n]);
        if let Some(ref tree) = self.fmm {
            tree.eval_coupled_bare(q, Some(mu), w, Some(out_mu));
            for i in 0..n {
                w[i] += sys.eta[i] * q[i];
                let inv_a = inv_alpha[i];
                out_mu[3 * i] += inv_a * mx_s[i];
                out_mu[3 * i + 1] += inv_a * my_s[i];
                out_mu[3 * i + 2] += inv_a * mz_s[i];
            }
        } else if let Some((self_q, self_mu)) = self.wolf_self {
            for i in 0..n {
                w[i] = (sys.eta[i] - self_q) * q[i];
                let inv_a = inv_alpha[i] - self_mu;
                out_mu[3 * i] = inv_a * mx_s[i];
                out_mu[3 * i + 1] = inv_a * my_s[i];
                out_mu[3 * i + 2] = inv_a * mz_s[i];
            }
        } else {
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            crate::run_in_rayon_pool(|| {
                w.par_iter_mut()
                    .zip(out_mu.par_chunks_exact_mut(3))
                    .enumerate()
                    .for_each(|(i, (wi, omi))| {
                        let (xi, yi, zi) = (px[i], py[i], pz[i]);
                        let mut w_acc = sys.eta[i] * q[i];
                        let inv_a = inv_alpha[i];
                        let (mut omx, mut omy, mut omz) =
                            (mx_s[i] * inv_a, my_s[i] * inv_a, mz_s[i] * inv_a);
                        for j in 0..i {
                            let dx = xi - px[j];
                            let dy = yi - py[j];
                            let dz = zi - pz[j];
                            let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                            let inv_r2 = inv_r * inv_r;
                            let t3 = inv_r2 * inv_r;
                            let t5 = 3.0 * t3 * inv_r2;
                            let dj = mx_s[j] * dx + my_s[j] * dy + mz_s[j] * dz;
                            w_acc += inv_r * q[j] + t3 * dj;
                            let ai = t5 * dj + t3 * q[j];
                            omx -= ai * dx - t3 * mx_s[j];
                            omy -= ai * dy - t3 * my_s[j];
                            omz -= ai * dz - t3 * mz_s[j];
                        }
                        for j in (i + 1)..n {
                            let dx = xi - px[j];
                            let dy = yi - py[j];
                            let dz = zi - pz[j];
                            let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                            let inv_r2 = inv_r * inv_r;
                            let t3 = inv_r2 * inv_r;
                            let t5 = 3.0 * t3 * inv_r2;
                            let dj = mx_s[j] * dx + my_s[j] * dy + mz_s[j] * dz;
                            w_acc += inv_r * q[j] + t3 * dj;
                            let ai = t5 * dj + t3 * q[j];
                            omx -= ai * dx - t3 * mx_s[j];
                            omy -= ai * dy - t3 * my_s[j];
                            omz -= ai * dz - t3 * mz_s[j];
                        }
                        *wi = w_acc;
                        omi[0] = omx;
                        omi[1] = omy;
                        omi[2] = omz;
                    });
            });
        }
        #[cfg(not(feature = "rayon"))]
        {
            for i in 0..n {
                let (xi, yi, zi) = (px[i], py[i], pz[i]);
                let mut w_acc = sys.eta[i] * q[i];
                let inv_a = inv_alpha[i];
                let (mut omx, mut omy, mut omz) =
                    (mx_s[i] * inv_a, my_s[i] * inv_a, mz_s[i] * inv_a);
                for j in 0..i {
                    let dx = xi - px[j];
                    let dy = yi - py[j];
                    let dz = zi - pz[j];
                    let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                    let inv_r2 = inv_r * inv_r;
                    let t3 = inv_r2 * inv_r;
                    let t5 = 3.0 * t3 * inv_r2;
                    let dj = mx_s[j] * dx + my_s[j] * dy + mz_s[j] * dz;
                    w_acc += inv_r * q[j] + t3 * dj;
                    let ai = t5 * dj + t3 * q[j];
                    omx -= ai * dx - t3 * mx_s[j];
                    omy -= ai * dy - t3 * my_s[j];
                    omz -= ai * dz - t3 * mz_s[j];
                }
                for j in (i + 1)..n {
                    let dx = xi - px[j];
                    let dy = yi - py[j];
                    let dz = zi - pz[j];
                    let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                    let inv_r2 = inv_r * inv_r;
                    let t3 = inv_r2 * inv_r;
                    let t5 = 3.0 * t3 * inv_r2;
                    let dj = mx_s[j] * dx + my_s[j] * dy + mz_s[j] * dz;
                    w_acc += inv_r * q[j] + t3 * dj;
                    let ai = t5 * dj + t3 * q[j];
                    omx -= ai * dx - t3 * mx_s[j];
                    omy -= ai * dy - t3 * my_s[j];
                    omz -= ai * dz - t3 * mz_s[j];
                }
                w[i] = w_acc;
                out_mu[3 * i] = omx;
                out_mu[3 * i + 1] = omy;
                out_mu[3 * i + 2] = omz;
            }
        }
        }
        // Apply O(N) short-range / intra-exclusion deltas (parallelized when large)
        #[cfg(feature = "rayon")]
        if self.sr.len() >= 24576 {
            use rayon::prelude::*;
            let chunk_sz = (self.sr.len() / 16).max(4096);
            let parts: Vec<(Vec<f64>, Vec<f64>)> = crate::run_in_rayon_pool(|| {
                self.sr
                    .par_chunks(chunk_sz)
                    .map(|slice| {
                        let mut lw = vec![0.0; n];
                        let mut lmu = vec![0.0; 3 * n];
                        for p in slice {
                            let (i, j) = (p.i as usize, p.j as usize);
                            let (qi, qj) = (q[i], q[j]);
                            let mi = [mx_s[i], my_s[i], mz_s[i]];
                            let mj = [mx_s[j], my_s[j], mz_s[j]];
                            let (di, dj) = (dot3(mi, p.d), dot3(mj, p.d));
                            lw[i] += p.dcoul * qj + p.dt3c * dj;
                            lw[j] += p.dcoul * qi - p.dt3c * di;
                            let (ai, aj) = (p.dt5 * dj + p.dt3c * qj, p.dt5 * di - p.dt3c * qi);
                            for k in 0..3 {
                                lmu[3 * i + k] -= ai * p.d[k] - p.dt3 * mj[k];
                                lmu[3 * j + k] -= aj * p.d[k] - p.dt3 * mi[k];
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
        for p in &self.sr {
            let (i, j) = (p.i as usize, p.j as usize);
            let (qi, qj) = (q[i], q[j]);
            let mi = [mx_s[i], my_s[i], mz_s[i]];
            let mj = [mx_s[j], my_s[j], mz_s[j]];
            let (di, dj) = (dot3(mi, p.d), dot3(mj, p.d));
            w[i] += p.dcoul * qj + p.dt3c * dj;
            w[j] += p.dcoul * qi - p.dt3c * di;
            let (ai, aj) = (p.dt5 * dj + p.dt3c * qj, p.dt5 * di - p.dt3c * qi);
            for k in 0..3 {
                out_mu[3 * i + k] -= ai * p.d[k] - p.dt3 * mj[k];
                out_mu[3 * j + k] -= aj * p.d[k] - p.dt3 * mi[k];
            }
        }
    }

    /// One pass L2-cache-resident SoA coupled matvec:
    /// `w = A q - G^T mu` and `out_mu = (alpha^-1 - T) mu - G q`.
    pub(crate) fn coupled(
        &self,
        sys: &ShellSystem,
        q: &[f64],
        mu: &[f64],
        w: &mut [f64],
        out_mu: &mut [f64],
    ) {
        let mut mx = vec![0.0; self.n];
        let mut my = vec![0.0; self.n];
        let mut mz = vec![0.0; self.n];
        self.coupled_with_scratch(sys, q, mu, w, out_mu, &mut mx, &mut my, &mut mz);
    }

    /// `out = G^T mu` (potential of dipoles at `pol_w` charges).
    pub(crate) fn dipole_potential(&self, mu: &[f64], out: &mut [f64]) {
        let n = self.n;
        let (px, py, pz) = (&self.px, &self.py, &self.pz);
        let mut mx = Vec::with_capacity(n);
        let mut my = Vec::with_capacity(n);
        let mut mz = Vec::with_capacity(n);
        for i in 0..n {
            mx.push(mu[3 * i]);
            my.push(mu[3 * i + 1]);
            mz.push(mu[3 * i + 2]);
        }
        if let Some(ref tree) = self.fmm {
            let zeros = vec![0.0; n];
            tree.eval_coupled_bare(&zeros, Some(mu), out, None);
            for v in out.iter_mut() {
                *v = -*v;
            }
        } else if self.wolf_self.is_some() {
            out.fill(0.0);
        } else {
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            crate::run_in_rayon_pool(|| {
                out.par_iter_mut().enumerate().for_each(|(i, oi)| {
                    let (xi, yi, zi) = (px[i], py[i], pz[i]);
                    let mut acc = 0.0;
                    for j in 0..i {
                        let dx = xi - px[j];
                        let dy = yi - py[j];
                        let dz = zi - pz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let t3 = inv_r * inv_r * inv_r;
                        acc -= t3 * (mx[j] * dx + my[j] * dy + mz[j] * dz);
                    }
                    for j in (i + 1)..n {
                        let dx = xi - px[j];
                        let dy = yi - py[j];
                        let dz = zi - pz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let t3 = inv_r * inv_r * inv_r;
                        acc -= t3 * (mx[j] * dx + my[j] * dy + mz[j] * dz);
                    }
                    *oi = acc;
                });
            });
        }
        #[cfg(not(feature = "rayon"))]
        {
            out.fill(0.0);
            for i in 0..n {
                for j in (i + 1)..n {
                    let dx = px[i] - px[j];
                    let dy = py[i] - py[j];
                    let dz = pz[i] - pz[j];
                    let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                    let t3 = inv_r * inv_r * inv_r;
                    out[j] += t3 * (mx[i] * dx + my[i] * dy + mz[i] * dz);
                    out[i] -= t3 * (mx[j] * dx + my[j] * dy + mz[j] * dz);
                }
            }
        }
        }
        for p in &self.sr {
            let (i, j) = (p.i as usize, p.j as usize);
            let mi = [mx[i], my[i], mz[i]];
            let mj = [mx[j], my[j], mz[j]];
            out[j] += p.dt3c * dot3(mi, p.d);
            out[i] -= p.dt3c * dot3(mj, p.d);
        }
    }

    /// `out = (alpha^-1 - T) mu`.
    pub(crate) fn dipole_stiffness(&self, sys: &ShellSystem, mu: &[f64], out: &mut [f64]) {
        let n = self.n;
        let (px, py, pz) = (&self.px, &self.py, &self.pz);
        let mut mx = Vec::with_capacity(n);
        let mut my = Vec::with_capacity(n);
        let mut mz = Vec::with_capacity(n);
        for i in 0..n {
            mx.push(mu[3 * i]);
            my.push(mu[3 * i + 1]);
            mz.push(mu[3 * i + 2]);
        }
        if let Some(ref tree) = self.fmm {
            let zeros = vec![0.0; n];
            let mut tmp_phi = vec![0.0; n];
            tree.eval_coupled_bare(&zeros, Some(mu), &mut tmp_phi, Some(out));
            for i in 0..n {
                let inv_a = 1.0 / sys.alpha[i];
                out[3 * i] += inv_a * mx[i];
                out[3 * i + 1] += inv_a * my[i];
                out[3 * i + 2] += inv_a * mz[i];
            }
        } else if let Some((_, self_mu)) = self.wolf_self {
            for i in 0..n {
                let inv_a = 1.0 / sys.alpha[i] - self_mu;
                out[3 * i] = inv_a * mx[i];
                out[3 * i + 1] = inv_a * my[i];
                out[3 * i + 2] = inv_a * mz[i];
            }
        } else {
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            crate::run_in_rayon_pool(|| {
                out.par_chunks_exact_mut(3).enumerate().for_each(|(i, oi)| {
                    let (xi, yi, zi) = (px[i], py[i], pz[i]);
                    let inv_a = 1.0 / sys.alpha[i];
                    let (mut ox, mut oy, mut oz) = (mx[i] * inv_a, my[i] * inv_a, mz[i] * inv_a);
                    for j in 0..i {
                        let dx = xi - px[j];
                        let dy = yi - py[j];
                        let dz = zi - pz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let inv_r2 = inv_r * inv_r;
                        let t3 = inv_r2 * inv_r;
                        let t5 = 3.0 * t3 * inv_r2;
                        let dj = mx[j] * dx + my[j] * dy + mz[j] * dz;
                        ox -= t5 * dx * dj - t3 * mx[j];
                        oy -= t5 * dy * dj - t3 * my[j];
                        oz -= t5 * dz * dj - t3 * mz[j];
                    }
                    for j in (i + 1)..n {
                        let dx = xi - px[j];
                        let dy = yi - py[j];
                        let dz = zi - pz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let inv_r2 = inv_r * inv_r;
                        let t3 = inv_r2 * inv_r;
                        let t5 = 3.0 * t3 * inv_r2;
                        let dj = mx[j] * dx + my[j] * dy + mz[j] * dz;
                        ox -= t5 * dx * dj - t3 * mx[j];
                        oy -= t5 * dy * dj - t3 * my[j];
                        oz -= t5 * dz * dj - t3 * mz[j];
                    }
                    oi[0] = ox;
                    oi[1] = oy;
                    oi[2] = oz;
                });
            });
        }
        #[cfg(not(feature = "rayon"))]
        {
            for i in 0..n {
                let inv_a = 1.0 / sys.alpha[i];
                out[3 * i] = mx[i] * inv_a;
                out[3 * i + 1] = my[i] * inv_a;
                out[3 * i + 2] = mz[i] * inv_a;
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    let dx = px[i] - px[j];
                    let dy = py[i] - py[j];
                    let dz = pz[i] - pz[j];
                    let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                    let inv_r2 = inv_r * inv_r;
                    let t3 = inv_r2 * inv_r;
                    let t5 = 3.0 * t3 * inv_r2;
                    let di = mx[i] * dx + my[i] * dy + mz[i] * dz;
                    let dj = mx[j] * dx + my[j] * dy + mz[j] * dz;
                    out[3 * i] -= t5 * dx * dj - t3 * mx[j];
                    out[3 * i + 1] -= t5 * dy * dj - t3 * my[j];
                    out[3 * i + 2] -= t5 * dz * dj - t3 * mz[j];
                    out[3 * j] -= t5 * dx * di - t3 * mx[i];
                    out[3 * j + 1] -= t5 * dy * di - t3 * my[i];
                    out[3 * j + 2] -= t5 * dz * di - t3 * mz[i];
                }
            }
        }
        }
        for p in &self.sr {
            let (i, j) = (p.i as usize, p.j as usize);
            let mi = [mx[i], my[i], mz[i]];
            let mj = [mx[j], my[j], mz[j]];
            let (di, dj) = (dot3(mi, p.d), dot3(mj, p.d));
            for k in 0..3 {
                out[3 * i + k] -= p.dt5 * p.d[k] * dj - p.dt3 * mj[k];
                out[3 * j + k] -= p.dt5 * p.d[k] * di - p.dt3 * mi[k];
            }
        }
    }

    /// Pairwise Coulomb + penetration + dipole gradient (no multipoles path: `has_mp == false`,
    /// where `mu_tot == mu_ind == mu`).
    pub(crate) fn gradient_pairs_no_mp(
        &self,
        sys: &ShellSystem,
        q: &[f64],
        mu: &[[f64; 3]],
        grad: &mut [[f64; 3]],
    ) {
        let n = self.n;
        let (px, py, pz) = (&self.px, &self.py, &self.pz);
        if let Some(ref tree) = self.fmm {
            tree.add_gradient_bare(q, mu, None, grad, None, None);
        } else if self.wolf_self.is_none() {
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            let mx: Vec<f64> = mu.iter().map(|m| m[0]).collect();
            let my: Vec<f64> = mu.iter().map(|m| m[1]).collect();
            let mz: Vec<f64> = mu.iter().map(|m| m[2]).collect();
            crate::run_in_rayon_pool(|| {
                grad.par_iter_mut().enumerate().for_each(|(i, gi)| {
                    let (xi, yi, zi) = (px[i], py[i], pz[i]);
                    let qi = q[i];
                    let (mix, miy, miz) = (mx[i], my[i], mz[i]);
                    let (mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0);
                    for j in 0..i {
                        let dx = xi - px[j];
                        let dy = yi - py[j];
                        let dz = zi - pz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let inv_r2 = inv_r * inv_r;
                        let t3 = inv_r2 * inv_r;
                        let t5 = 3.0 * t3 * inv_r2;
                        let t7 = 5.0 * t5 * inv_r2;
                        let qj = q[j];
                        let (mjx, mjy, mjz) = (mx[j], my[j], mz[j]);
                        let mir = mix * dx + miy * dy + miz * dz;
                        let mjr = mjx * dx + mjy * dy + mjz * dz;
                        let mimj = mix * mjx + miy * mjy + miz * mjz;
                        let along = -qi * qj * t3 + t5 * (qj * mir - qi * mjr) + t7 * mir * mjr - t5 * mimj;
                        gx += along * dx + t3 * (qi * mjx - qj * mix) - t5 * (mix * mjr + mjx * mir);
                        gy += along * dy + t3 * (qi * mjy - qj * miy) - t5 * (miy * mjr + mjy * mir);
                        gz += along * dz + t3 * (qi * mjz - qj * miz) - t5 * (miz * mjr + mjz * mir);
                    }
                    for j in (i + 1)..n {
                        let dx = xi - px[j];
                        let dy = yi - py[j];
                        let dz = zi - pz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let inv_r2 = inv_r * inv_r;
                        let t3 = inv_r2 * inv_r;
                        let t5 = 3.0 * t3 * inv_r2;
                        let t7 = 5.0 * t5 * inv_r2;
                        let qj = q[j];
                        let (mjx, mjy, mjz) = (mx[j], my[j], mz[j]);
                        let mir = mix * dx + miy * dy + miz * dz;
                        let mjr = mjx * dx + mjy * dy + mjz * dz;
                        let mimj = mix * mjx + miy * mjy + miz * mjz;
                        let along = -qi * qj * t3 + t5 * (qj * mir - qi * mjr) + t7 * mir * mjr - t5 * mimj;
                        gx += along * dx + t3 * (qi * mjx - qj * mix) - t5 * (mix * mjr + mjx * mir);
                        gy += along * dy + t3 * (qi * mjy - qj * miy) - t5 * (miy * mjr + mjy * mir);
                        gz += along * dz + t3 * (qi * mjz - qj * miz) - t5 * (miz * mjr + mjz * mir);
                    }
                    gi[0] += gx;
                    gi[1] += gy;
                    gi[2] += gz;
                });
            });
        }
        #[cfg(not(feature = "rayon"))]
        {
            for i in 0..n {
                for j in (i + 1)..n {
                    let dx = px[i] - px[j];
                    let dy = py[i] - py[j];
                    let dz = pz[i] - pz[j];
                    let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                    let inv_r2 = inv_r * inv_r;
                    let t3 = inv_r2 * inv_r;
                    let t5 = 3.0 * t3 * inv_r2;
                    let t7 = 5.0 * t5 * inv_r2;
                    let (qi, qj) = (q[i], q[j]);
                    let (mi, mj) = (mu[i], mu[j]);
                    let d = [dx, dy, dz];
                    let (mir, mjr) = (dot3(mi, d), dot3(mj, d));
                    let along = -qi * qj * t3 + t5 * (qj * mir - qi * mjr) + t7 * mir * mjr - t5 * dot3(mi, mj);
                    for k in 0..3 {
                        let gk = along * d[k] + t3 * (qi * mj[k] - qj * mi[k]) - t5 * (mi[k] * mjr + mj[k] * mir);
                        grad[i][k] += gk;
                        grad[j][k] -= gk;
                    }
                }
            }
        }
        }
        // Apply O(N) short-range deltas (Slater + penetration + Thole + intra pol_w == 0)
        for p in &self.sr {
            let (i, j) = (p.i as usize, p.j as usize);
            let radial = q[i] * q[j] * p.d_dcoul_dr
                + q[i] * sys.z_val[j] * p.dpen_i
                + q[j] * sys.z_val[i] * p.dpen_j
                + sys.z_val[i] * sys.z_val[j] * p.dcore;
            let (mi, mj) = (mu[i], mu[j]);
            let (mir, mjr) = (dot3(mi, p.d), dot3(mj, p.d));
            let along = radial / p.r + p.dt5c * (q[j] * mir - q[i] * mjr) + p.dt7 * mir * mjr
                - p.dt5 * dot3(mi, mj);
            for k in 0..3 {
                let gk = along * p.d[k] + p.dt3c * (q[i] * mj[k] - q[j] * mi[k])
                    - p.dt5 * (mi[k] * mjr + mj[k] * mir);
                grad[i][k] += gk;
                grad[j][k] -= gk;
            }
        }
    }

    /// Compute `(phi_q, field_mu_perm, phi_mu_perm, e_mu_perm_perm)` via L2-cache SoA + `O(N)` `sr` deltas.
    pub(crate) fn multipole_potentials(
        &self,
        mu_perm: &[[f64; 3]],
        q_tens: &[[[f64; 3]; 3]],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let n = self.n;
        let (px, py, pz) = (&self.px, &self.py, &self.pz);
        let mut mx = Vec::with_capacity(n);
        let mut my = Vec::with_capacity(n);
        let mut mz = Vec::with_capacity(n);
        let mut q00 = Vec::with_capacity(n);
        let mut q01 = Vec::with_capacity(n);
        let mut q02 = Vec::with_capacity(n);
        let mut q11 = Vec::with_capacity(n);
        let mut q12 = Vec::with_capacity(n);
        let mut q22 = Vec::with_capacity(n);
        let mut any_q = false;
        let mut any_mu = false;
        for i in 0..n {
            let m = mu_perm[i];
            if m[0] != 0.0 || m[1] != 0.0 || m[2] != 0.0 {
                any_mu = true;
            }
            mx.push(m[0]);
            my.push(m[1]);
            mz.push(m[2]);
            let qt = &q_tens[i];
            if qt[0][0] != 0.0 || qt[0][1] != 0.0 || qt[0][2] != 0.0
                || qt[1][1] != 0.0 || qt[1][2] != 0.0 || qt[2][2] != 0.0
            {
                any_q = true;
            }
            q00.push(qt[0][0]);
            q01.push(qt[0][1]);
            q02.push(qt[0][2]);
            q11.push(qt[1][1]);
            q12.push(qt[1][2]);
            q22.push(qt[2][2]);
        }
        if !any_q && !any_mu {
            return (vec![0.0; n], vec![0.0; 3 * n], vec![0.0; n], 0.0);
        }
        let (mut phi_q, mut field_mu, mut phi_mu) = if let Some(ref tree) = self.fmm {
            tree.eval_perm_multipoles_bare(mu_perm, q_tens)
        } else if let Some((_, self_mu)) = self.wolf_self {
            let mut fm = vec![0.0; 3 * n];
            for i in 0..n {
                fm[3 * i] = self_mu * mu_perm[i][0];
                fm[3 * i + 1] = self_mu * mu_perm[i][1];
                fm[3 * i + 2] = self_mu * mu_perm[i][2];
            }
            (vec![0.0; n], fm, vec![0.0; n])
        } else {
            let mut phi_q = vec![0.0; n];
            let mut phi_mu = vec![0.0; n];
            let mut field_mu = vec![0.0; 3 * n];
            let eval_row = |i: usize| -> (f64, f64, [f64; 3]) {
                let (xi, yi, zi) = (px[i], py[i], pz[i]);
                let (mut pq, mut pm) = (0.0, 0.0);
                let (mut fx, mut fy, mut fz) = (0.0, 0.0, 0.0);
                let mut body = |j: usize| {
                    let dx = xi - px[j];
                    let dy = yi - py[j];
                    let dz = zi - pz[j];
                    let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                    let inv_r2 = inv_r * inv_r;
                    let t3 = inv_r2 * inv_r;
                    let t5 = 3.0 * t3 * inv_r2;
                    if any_q {
                        let qjd0 = q00[j] * dx + q01[j] * dy + q02[j] * dz;
                        let qjd1 = q01[j] * dx + q11[j] * dy + q12[j] * dz;
                        let qjd2 = q02[j] * dx + q12[j] * dy + q22[j] * dz;
                        pq += (t5 * (1.0 / 3.0)) * (dx * qjd0 + dy * qjd1 + dz * qjd2);
                    }
                    if any_mu {
                        let dj = mx[j] * dx + my[j] * dy + mz[j] * dz;
                        pm += t3 * dj;
                        fx += t5 * dx * dj - t3 * mx[j];
                        fy += t5 * dy * dj - t3 * my[j];
                        fz += t5 * dz * dj - t3 * mz[j];
                    }
                };
                for j in 0..i {
                    body(j);
                }
                for j in (i + 1)..n {
                    body(j);
                }
                (pq, pm, [fx, fy, fz])
            };

            #[cfg(feature = "rayon")]
            {
                use rayon::prelude::*;
                let rows: Vec<(f64, f64, [f64; 3])> = crate::run_in_rayon_pool(|| {
                    (0..n).into_par_iter().map(eval_row).collect()
                });
                for (i, (pq, pm, f)) in rows.into_iter().enumerate() {
                    phi_q[i] = pq;
                    phi_mu[i] = pm;
                    field_mu[3 * i] = f[0];
                    field_mu[3 * i + 1] = f[1];
                    field_mu[3 * i + 2] = f[2];
                }
            }
            #[cfg(not(feature = "rayon"))]
            {
                for i in 0..n {
                    let (pq, pm, f) = eval_row(i);
                    phi_q[i] = pq;
                    phi_mu[i] = pm;
                    field_mu[3 * i] = f[0];
                    field_mu[3 * i + 1] = f[1];
                    field_mu[3 * i + 2] = f[2];
                }
            }
            (phi_q, field_mu, phi_mu)
        };
        // Apply O(N) short-range / intra-exclusion deltas (`dt5c`, `dt3c`)
        for p in &self.sr {
            let (i, j) = (p.i as usize, p.j as usize);
            let dt5c_3 = p.dt5c / 3.0;
            let qi = &q_tens[i];
            let qj = &q_tens[j];
            let qid = [
                qi[0][0] * p.d[0] + qi[0][1] * p.d[1] + qi[0][2] * p.d[2],
                qi[1][0] * p.d[0] + qi[1][1] * p.d[1] + qi[1][2] * p.d[2],
                qi[2][0] * p.d[0] + qi[2][1] * p.d[1] + qi[2][2] * p.d[2],
            ];
            let qjd = [
                qj[0][0] * p.d[0] + qj[0][1] * p.d[1] + qj[0][2] * p.d[2],
                qj[1][0] * p.d[0] + qj[1][1] * p.d[1] + qj[1][2] * p.d[2],
                qj[2][0] * p.d[0] + qj[2][1] * p.d[1] + qj[2][2] * p.d[2],
            ];
            phi_q[i] += dt5c_3 * dot3(p.d, qjd);
            phi_q[j] += dt5c_3 * dot3(p.d, qid);
            let mi = mu_perm[i];
            let mj = mu_perm[j];
            let (di, dj) = (dot3(mi, p.d), dot3(mj, p.d));
            phi_mu[j] -= p.dt3c * di;
            phi_mu[i] += p.dt3c * dj;
            for k in 0..3 {
                field_mu[3 * i + k] += p.dt5c * p.d[k] * dj - p.dt3c * mj[k];
                field_mu[3 * j + k] += p.dt5c * p.d[k] * di - p.dt3c * mi[k];
            }
        }
        let mut e_pp = 0.0;
        for i in 0..n {
            e_pp -= 0.5
                * (mu_perm[i][0] * field_mu[3 * i]
                    + mu_perm[i][1] * field_mu[3 * i + 1]
                    + mu_perm[i][2] * field_mu[3 * i + 2]);
        }
        (phi_q, field_mu, phi_mu, e_pp)
    }

    /// Pairwise gradient + torque accumulators `(g_mu_perm, g_q_tens)` when `has_mp == true`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gradient_pairs_mp(
        &self,
        sys: &ShellSystem,
        q: &[f64],
        mu_tot: &[[f64; 3]],
        mu_ind: &[[f64; 3]],
        q_tens: &[[[f64; 3]; 3]],
        grad: &mut [[f64; 3]],
        g_mu_perm: &mut [[f64; 3]],
        g_q_tens: &mut [[[f64; 3]; 3]],
    ) {
        let n = self.n;
        let (px, py, pz) = (&self.px, &self.py, &self.pz);
        let mx: Vec<f64> = mu_tot.iter().map(|m| m[0]).collect();
        let my: Vec<f64> = mu_tot.iter().map(|m| m[1]).collect();
        let mz: Vec<f64> = mu_tot.iter().map(|m| m[2]).collect();
        let q00: Vec<f64> = q_tens.iter().map(|q| q[0][0]).collect();
        let q01: Vec<f64> = q_tens.iter().map(|q| q[0][1]).collect();
        let q02: Vec<f64> = q_tens.iter().map(|q| q[0][2]).collect();
        let q11: Vec<f64> = q_tens.iter().map(|q| q[1][1]).collect();
        let q12: Vec<f64> = q_tens.iter().map(|q| q[1][2]).collect();
        let q22: Vec<f64> = q_tens.iter().map(|q| q[2][2]).collect();
        let has_q_i: Vec<bool> = (0..n)
            .map(|i| q00[i] != 0.0 || q01[i] != 0.0 || q02[i] != 0.0 || q11[i] != 0.0 || q12[i] != 0.0 || q22[i] != 0.0)
            .collect();
        let has_mu_i: Vec<bool> = (0..n)
            .map(|i| sys.mu_par.get(i).copied().unwrap_or(0.0) != 0.0)
            .collect();
        let any_q = has_q_i.iter().any(|&b| b);

        if let Some(ref tree) = self.fmm {
            tree.add_gradient_bare(
                q,
                mu_tot,
                any_q.then_some(q_tens),
                grad,
                Some(g_mu_perm),
                Some(g_q_tens),
            );
        } else if let Some((_, self_mu)) = self.wolf_self {
            for i in 0..n {
                if has_mu_i[i] {
                    g_mu_perm[i][0] -= self_mu * mu_tot[i][0];
                    g_mu_perm[i][1] -= self_mu * mu_tot[i][1];
                    g_mu_perm[i][2] -= self_mu * mu_tot[i][2];
                }
            }
        } else {
        let eval_row = |i: usize| -> ([f64; 3], [f64; 3], [[f64; 3]; 3]) {
            let (xi, yi, zi) = (px[i], py[i], pz[i]);
            let qi = q[i];
            let (mix, miy, miz) = (mx[i], my[i], mz[i]);
            let (qi00, qi01, qi02, qi11, qi12, qi22) = (q00[i], q01[i], q02[i], q11[i], q12[i], q22[i]);
            let hqi = has_q_i[i];
            let hmi = has_mu_i[i];
            let (mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0);
            let (mut lmx, mut lmy, mut lmz) = (0.0, 0.0, 0.0);
            let mut lq = [[0.0; 3]; 3];
            let mut body = |j: usize| {
                let dx = xi - px[j];
                let dy = yi - py[j];
                let dz = zi - pz[j];
                let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                let inv_r2 = inv_r * inv_r;
                let t3 = inv_r2 * inv_r;
                let t5 = 3.0 * t3 * inv_r2;
                let t7 = 5.0 * t5 * inv_r2;
                let qj = q[j];
                let (mjx, mjy, mjz) = (mx[j], my[j], mz[j]);
                let mir = mix * dx + miy * dy + miz * dz;
                let mjr = mjx * dx + mjy * dy + mjz * dz;
                let mimj = mix * mjx + miy * mjy + miz * mjz;
                let mut along = -qi * qj * t3 + t5 * (qj * mir - qi * mjr) + t7 * mir * mjr - t5 * mimj;
                let (mut ex, mut ey, mut ez) = (0.0, 0.0, 0.0);
                if any_q {
                    let t5_3 = t5 * (1.0 / 3.0);
                    let t7_3 = t7 * (1.0 / 3.0);
                    if hqi {
                        let qid0 = qi00 * dx + qi01 * dy + qi02 * dz;
                        let qid1 = qi01 * dx + qi11 * dy + qi12 * dz;
                        let qid2 = qi02 * dx + qi12 * dy + qi22 * dz;
                        along -= t7_3 * qj * (dx * qid0 + dy * qid1 + dz * qid2);
                        let c2 = 2.0 * t5_3 * qj;
                        ex += c2 * qid0;
                        ey += c2 * qid1;
                        ez += c2 * qid2;
                        let wqi = qj * t5_3;
                        lq[0][0] += wqi * dx * dx;
                        lq[0][1] += wqi * dx * dy;
                        lq[0][2] += wqi * dx * dz;
                        lq[1][1] += wqi * dy * dy;
                        lq[1][2] += wqi * dy * dz;
                        lq[2][2] += wqi * dz * dz;
                    }
                    let qjd0 = q00[j] * dx + q01[j] * dy + q02[j] * dz;
                    let qjd1 = q01[j] * dx + q11[j] * dy + q12[j] * dz;
                    let qjd2 = q02[j] * dx + q12[j] * dy + q22[j] * dz;
                    along -= t7_3 * qi * (dx * qjd0 + dy * qjd1 + dz * qjd2);
                    let c2j = 2.0 * t5_3 * qi;
                    ex += c2j * qjd0;
                    ey += c2j * qjd1;
                    ez += c2j * qjd2;
                }
                gx += along * dx + t3 * (qi * mjx - qj * mix) - t5 * (mix * mjr + mjx * mir) + ex;
                gy += along * dy + t3 * (qi * mjy - qj * miy) - t5 * (miy * mjr + mjy * mir) + ey;
                gz += along * dz + t3 * (qi * mjz - qj * miz) - t5 * (miz * mjr + mjz * mir) + ez;
                if hmi {
                    lmx -= qj * t3 * dx + (t5 * mjr * dx - t3 * mjx);
                    lmy -= qj * t3 * dy + (t5 * mjr * dy - t3 * mjy);
                    lmz -= qj * t3 * dz + (t5 * mjr * dz - t3 * mjz);
                }
            };
            for j in 0..i {
                body(j);
            }
            for j in (i + 1)..n {
                body(j);
            }
            lq[1][0] = lq[0][1];
            lq[2][0] = lq[0][2];
            lq[2][1] = lq[1][2];
            ([gx, gy, gz], [lmx, lmy, lmz], lq)
        };

        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            type RowGrad = ([f64; 3], [f64; 3], [[f64; 3]; 3]);
            let rows: Vec<RowGrad> = crate::run_in_rayon_pool(|| {
                (0..n).into_par_iter().map(eval_row).collect()
            });
            for (i, (g, lm, lq)) in rows.into_iter().enumerate() {
                for k in 0..3 {
                    grad[i][k] += g[k];
                    g_mu_perm[i][k] += lm[k];
                }
                for a in 0..3 {
                    for b in 0..3 {
                        g_q_tens[i][a][b] += lq[a][b];
                    }
                }
            }
        }
        #[cfg(not(feature = "rayon"))]
        {
            for i in 0..n {
                let (g, lm, lq) = eval_row(i);
                for k in 0..3 {
                    grad[i][k] += g[k];
                    g_mu_perm[i][k] += lm[k];
                }
                for a in 0..3 {
                    for b in 0..3 {
                        g_q_tens[i][a][b] += lq[a][b];
                    }
                }
            }
        }
        }

        // Exact O(N) delta over sr pairs: subtract bare contribution (unless Wolf cutoff mode,
        // where no bare loop ran) and add exact short-range contribution!
        let subtract_bare = self.wolf_self.is_none();
        for p in &self.sr {
            let (i, j) = (p.i as usize, p.j as usize);
            let inv_r = 1.0 / p.r;
            let inv_r2 = inv_r * inv_r;
            let bt3 = inv_r2 * inv_r;
            let bt5 = 3.0 * bt3 * inv_r2;
            let bt7 = 5.0 * bt5 * inv_r2;
            let qi_d = [
                q_tens[i][0][0] * p.d[0] + q_tens[i][0][1] * p.d[1] + q_tens[i][0][2] * p.d[2],
                q_tens[i][1][0] * p.d[0] + q_tens[i][1][1] * p.d[1] + q_tens[i][1][2] * p.d[2],
                q_tens[i][2][0] * p.d[0] + q_tens[i][2][1] * p.d[1] + q_tens[i][2][2] * p.d[2],
            ];
            let qj_d = [
                q_tens[j][0][0] * p.d[0] + q_tens[j][0][1] * p.d[1] + q_tens[j][0][2] * p.d[2],
                q_tens[j][1][0] * p.d[0] + q_tens[j][1][1] * p.d[1] + q_tens[j][1][2] * p.d[2],
                q_tens[j][2][0] * p.d[0] + q_tens[j][2][1] * p.d[1] + q_tens[j][2][2] * p.d[2],
            ];
            let d_qi_d = dot3(p.d, qi_d);
            let d_qj_d = dot3(p.d, qj_d);

            // 1. Subtract bare contribution (with mu_tot and pol_w = 1)
            if subtract_bare {
                let (mi, mj) = (mu_tot[i], mu_tot[j]);
                let (mir, mjr) = (dot3(mi, p.d), dot3(mj, p.d));
                let along_b = bt5 * (q[j] * mir - q[i] * mjr)
                    + bt7 * mir * mjr
                    - bt5 * dot3(mi, mj)
                    - (bt7 / 3.0) * (q[j] * d_qi_d + q[i] * d_qj_d);
                for k in 0..3 {
                    let gk = along_b * p.d[k]
                        + bt3 * (q[i] * mj[k] - q[j] * mi[k])
                        - bt5 * (mi[k] * mjr + mj[k] * mir)
                        + (2.0 * bt5 / 3.0) * (q[j] * qi_d[k] + q[i] * qj_d[k]);
                    grad[i][k] -= gk;
                    grad[j][k] += gk;
                    g_mu_perm[i][k] += q[j] * bt3 * p.d[k] + (bt5 * mjr * p.d[k] - bt3 * mj[k]);
                    g_mu_perm[j][k] += -q[i] * bt3 * p.d[k] + (bt5 * mir * p.d[k] - bt3 * mi[k]);
                }
                let wqi = q[j] * (bt5 / 3.0);
                let wqj = q[i] * (bt5 / 3.0);
                for (a, &da) in p.d.iter().enumerate() {
                    for (b, &db) in p.d.iter().enumerate() {
                        let dd = da * db;
                        g_q_tens[i][a][b] -= wqi * dd;
                        g_q_tens[j][a][b] -= wqj * dd;
                    }
                }
            }
            // 2. Add exact short-range contribution (Slater delta + penetration + exact pol_w)
            {
                let radial = q[i] * q[j] * p.d_dcoul_dr
                    + q[i] * sys.z_val[j] * p.dpen_i
                    + q[j] * sys.z_val[i] * p.dpen_j
                    + sys.z_val[i] * sys.z_val[j] * p.dcore;
                let cd = p.pol_w;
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
                if cd > 0.0 {
                    let t5_3 = (cd * p.t5) / 3.0;
                    let t7_3 = (cd * p.t7) / 3.0;
                    along -= t7_3 * (q[j] * d_qi_d + q[i] * d_qj_d);
                    for k in 0..3 {
                        extra[k] = 2.0 * t5_3 * (q[j] * qi_d[k] + q[i] * qj_d[k]);
                    }
                    let t3c = cd * p.t3;
                    let t5c = cd * p.t5;
                    for k in 0..3 {
                        g_mu_perm[i][k] -= q[j] * t3c * p.d[k] + (t5c * mjr * p.d[k] - t3c * mj[k]);
                        g_mu_perm[j][k] -= -q[i] * t3c * p.d[k] + (t5c * mir * p.d[k] - t3c * mi[k]);
                    }
                    let wqi = q[j] * t5_3;
                    let wqj = q[i] * t5_3;
                    for (a, &da) in p.d.iter().enumerate() {
                        for (b, &db) in p.d.iter().enumerate() {
                            let dd = da * db;
                            g_q_tens[i][a][b] += wqi * dd;
                            g_q_tens[j][a][b] += wqj * dd;
                        }
                    }
                }
                for k in 0..3 {
                    let gk = along * p.d[k]
                        + cd * p.t3 * (q[i] * mj[k] - q[j] * mi[k])
                        - p.t5 * (mi[k] * mjr + mj[k] * mir)
                        + extra[k];
                    grad[i][k] += gk;
                    grad[j][k] -= gk;
                }
            }
        }
    }
}
