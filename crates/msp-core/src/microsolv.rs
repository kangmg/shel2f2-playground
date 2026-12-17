//! Iterative microsolvation: one solvent at a time, qdock-lite placement, shellff relaxation,
//! beam search.
//!
//! Simplified port of `_run_iterative_growth` (multi-step-reactions-harness,
//! `services/microsolv/microsolv/pipeline.py`, MIT). Each step proposes one more solvent for
//! every beam parent with `qdock_lite_place_configured` (n_solv = 1; the parent cluster plays
//! the solute), relaxes every proposal fully with shellff L-BFGS, ranks by shellff energy,
//! removes duplicates and keeps the best `beam` clusters. Left out: continuum layer, auto
//! count, ellipsoidal cavity walls, relay / corridor / site-quota constraints, the wet-balance
//! and spread heuristics of the Python proposal stage, MLIP/ORION relax engines.

use crate::model::{build_model, energy_forces, isolated_charges};
use crate::multipole_gk::{is_metal_z, vdw_radius};
use crate::optimize::{minimize, LbfgsOptions};
use crate::qdock::{qdock_lite_place_configured, FixedPlaceConfig};
use crate::refdata::{centroid, descriptor, solvent_d_occ};
use crate::shellff::ShellffModel;
use crate::table_json::LoadedTable;
use crate::topo::{assign_formal_charges, detect_fragments};

#[derive(Clone, Debug)]
pub struct MicrosolvOptions {
    pub n_solvent: usize,
    pub beam: usize,
    pub n_out: usize,
    pub seed: u64,
    /// Proposals per beam parent (the single parent of the first step gets `2 * beam`).
    pub per_parent: usize,
    /// Relaxation after every addition.
    pub step_fmax: f64,
    pub step_max_steps: usize,
    /// Final relaxation of the returned clusters.
    pub final_fmax: f64,
    pub final_max_steps: usize,
    /// Relaxation of the isolated solute and solvent (reference energies).
    pub monomer_fmax: f64,
    pub monomer_max_steps: usize,
    /// Dielectric of the qdock pair screening (1 = vacuum, consistent with shellff).
    pub eps_out: f64,
    pub max_shell_radius: f64,
    /// qdock-lite fast mode (skips PT-MC); off by default: PT-MC costs little here and finds
    /// lower clusters.
    pub fast_mode: bool,
    /// Duplicate test: energy window (eV) and aligned solvent-centroid RMSD (A).
    pub dedupe_energy: f64,
    pub dedupe_rmsd: f64,
}

impl Default for MicrosolvOptions {
    fn default() -> Self {
        Self {
            n_solvent: 1,
            beam: 4,
            n_out: 8,
            seed: 0,
            per_parent: 3,
            step_fmax: 0.05,
            step_max_steps: 60,
            final_fmax: 0.05,
            final_max_steps: 400,
            monomer_fmax: 0.01,
            monomer_max_steps: 500,
            eps_out: 1.0,
            max_shell_radius: 5.5,
            fast_mode: false,
            dedupe_energy: 2.0e-3,
            dedupe_rmsd: 0.25,
        }
    }
}

/// One returned cluster (Angstrom, eV, e).
#[derive(Clone, Debug)]
pub struct Cluster {
    pub z: Vec<i32>,
    pub pos: Vec<[f64; 3]>,
    pub fragment_ids: Vec<u32>,
    pub formal_charges: Vec<f64>,
    pub energy: f64,
    /// `E_cluster - E_solute - n E_solvent`, monomers at their own relaxed geometries.
    pub interaction_energy: f64,
    pub charges: Vec<f64>,
    /// Reference geometry of the cluster model (input solute and solvent copies far apart):
    /// `ShellffModel(table, z, ref_pos, fragment_ids, formal_charges)` rebuilds the model that
    /// produced `energy`.
    pub ref_pos: Vec<[f64; 3]>,
    pub fmax: f64,
    pub converged: bool,
}

/// Progress report. Returning `false` from the callback cancels the run.
#[derive(Clone, Debug)]
pub struct Progress {
    pub stage: &'static str,
    pub k: usize,
    pub n_solvent: usize,
    pub n_candidates: usize,
    pub best_energy: Option<f64>,
    pub best_interaction_energy: Option<f64>,
    /// Best cluster so far (positions in the order of `z`).
    pub z: Vec<i32>,
    pub pos: Vec<[f64; 3]>,
    pub message: String,
}

struct Monomer {
    z: Vec<i32>,
    ref_pos: Vec<[f64; 3]>,
    pos: Vec<[f64; 3]>,
    frag: Vec<u32>,
    qf: Vec<f64>,
    energy: f64,
    q_dock: Vec<f64>,
    alpha0: Vec<f64>,
    c6: Vec<f64>,
    exp: Vec<f64>,
}

fn relax_monomer(
    table: &LoadedTable,
    z: &[i32],
    pos: &[[f64; 3]],
    ref_pos: &[[f64; 3]],
    frag: Vec<u32>,
    qf: Vec<f64>,
    opts: &MicrosolvOptions,
) -> Result<Monomer, String> {
    let model = build_model(table, z, ref_pos, &frag, &qf)?;
    let r = minimize(
        |p: &[[f64; 3]]| energy_forces(&model, p),
        pos.to_vec(),
        opts.monomer_fmax,
        opts.monomer_max_steps,
        LbfgsOptions::default(),
    )?;
    let q_dock = isolated_charges(&model, &r.pos)?;
    let (alpha0, c6, exp) = descriptor(z, &r.pos);
    Ok(Monomer {
        z: z.to_vec(),
        ref_pos: ref_pos.to_vec(),
        pos: r.pos,
        frag,
        qf,
        energy: r.energy,
        q_dock,
        alpha0,
        c6,
        exp,
    })
}

struct ClusterModel {
    model: ShellffModel,
    z: Vec<i32>,
    frag: Vec<u32>,
    qf: Vec<f64>,
    ref_pos: Vec<[f64; 3]>,
}

/// Cluster model with `k` solvents. The reference geometry is the input solute plus copies of
/// the input solvent far apart, so its intramolecular parameters are those of the monomer
/// models and `E_cluster - E_solute - k E_solvent` is a proper interaction energy.
fn cluster_model(
    table: &LoadedTable,
    sol: &Monomer,
    sv: &Monomer,
    k: usize,
) -> Result<ClusterModel, String> {
    let mut z = sol.z.clone();
    let mut ref_pos = sol.ref_pos.clone();
    let mut frag = sol.frag.clone();
    let mut qf = sol.qf.clone();
    let n_sol_frag = sol.frag.iter().copied().max().map_or(0, |m| m + 1);
    for j in 0..k {
        let shift = 60.0 * (j + 1) as f64;
        z.extend_from_slice(&sv.z);
        ref_pos.extend(sv.ref_pos.iter().map(|p| [p[0] + shift, p[1], p[2]]));
        frag.extend(std::iter::repeat_n(n_sol_frag + j as u32, sv.z.len()));
        qf.extend(std::iter::repeat_n(0.0, sv.z.len()));
    }
    let model = build_model(table, &z, &ref_pos, &frag, &qf)?;
    Ok(ClusterModel {
        model,
        z,
        frag,
        qf,
        ref_pos,
    })
}

/// Ions whose first shell (solvent centroids within `r_vdw + 1.25 A` for metals, `+ 2.15 A`
/// otherwise) still holds fewer solvents than the qdock quota (4 for one ion, 6 for a bare
/// multivalent metal, 3 per ion for several ions).
fn open_ions(
    ions: &[usize],
    sol: &Monomer,
    pos: &[[f64; 3]],
    n_sv_atoms: usize,
    k_placed: usize,
) -> Vec<usize> {
    let n_sol = sol.z.len();
    let bare_multivalent =
        ions.len() == 1 && n_sol == 1 && is_metal_z(sol.z[0]) && sol.qf[0].abs() >= 1.5;
    let quota = match (ions.len(), bare_multivalent) {
        (1, true) => 6,
        (1, false) => 4,
        _ => 3,
    };
    let coms: Vec<[f64; 3]> = (0..k_placed)
        .map(|j| centroid(&pos[n_sol + j * n_sv_atoms..n_sol + (j + 1) * n_sv_atoms]))
        .collect();
    ions.iter()
        .copied()
        .filter(|&i| {
            let extra = if is_metal_z(sol.z[i]) { 1.25 } else { 2.15 };
            let r = vdw_radius(sol.z[i]) + extra;
            coms.iter().filter(|c| dist(**c, pos[i]) <= r).count() < quota
        })
        .collect()
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

// ------------------------------------------------------------------ duplicate detection

/// Rotation (row-major) that best maps the centred `b` onto the centred `a` (Horn quaternion
/// method, Jacobi eigen-solver).
fn kabsch(a: &[[f64; 3]], b: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let (ca, cb) = (centroid(a), centroid(b));
    let mut s = [[0.0; 3]; 3];
    for (pa, pb) in a.iter().zip(b) {
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += (pb[i] - cb[i]) * (pa[j] - ca[j]);
            }
        }
    }
    let n = [
        [s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]],
        [s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]],
        [s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1]],
        [s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2]],
    ];
    let (vals, vecs) = jacobi4(n);
    let best = (0..4).max_by(|&i, &j| vals[i].total_cmp(&vals[j])).unwrap_or(0);
    let q = [vecs[0][best], vecs[1][best], vecs[2][best], vecs[3][best]];
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ]
}

/// Eigenvalues and eigenvectors (columns) of a symmetric 4x4 matrix.
fn jacobi4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..60 {
        let off: f64 = (0..4)
            .flat_map(|i| (0..4).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if off < 1e-22 {
            break;
        }
        for p in 0..3 {
            for q in (p + 1)..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in &mut a {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                let (row_p, row_q) = (a[p], a[q]);
                for k in 0..4 {
                    a[p][k] = c * row_p[k] - s * row_q[k];
                    a[q][k] = s * row_p[k] + c * row_q[k];
                }
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2], a[3][3]], v)
}

fn rotate(r: &[[f64; 3]; 3], p: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
        r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
        r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
    ]
}

/// Solute with at least three non-collinear atoms (a usable alignment frame).
fn has_frame(pos: &[[f64; 3]]) -> bool {
    if pos.len() < 3 {
        return false;
    }
    let c = centroid(pos);
    let mut m = [[0.0; 3]; 3];
    for p in pos {
        let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += d[i] * d[j];
            }
        }
    }
    // second invariant of the gyration tensor: zero for collinear points
    let i2 = m[0][0] * m[1][1] + m[1][1] * m[2][2] + m[0][0] * m[2][2]
        - m[0][1] * m[0][1]
        - m[1][2] * m[1][2]
        - m[0][2] * m[0][2];
    i2 > 1e-3
}

/// Duplicate test of two clusters of the same composition. Solutes with an alignment frame:
/// Kabsch on the solute atoms, then Hungarian-matched solvent-centroid RMSD. Otherwise the
/// rotation-free sorted-centroid-distance fingerprint.
fn same_cluster(a: &[[f64; 3]], b: &[[f64; 3]], n_sol: usize, n_sv: usize, tol: f64) -> bool {
    let k = (a.len() - n_sol) / n_sv.max(1);
    let coms = |p: &[[f64; 3]]| -> Vec<[f64; 3]> {
        (0..k)
            .map(|j| centroid(&p[n_sol + j * n_sv..n_sol + (j + 1) * n_sv]))
            .collect()
    };
    if has_frame(&a[..n_sol]) {
        let r = kabsch(&a[..n_sol], &b[..n_sol]);
        let (ca, cb) = (centroid(&a[..n_sol]), centroid(&b[..n_sol]));
        let map = |p: [f64; 3]| {
            let q = rotate(&r, [p[0] - cb[0], p[1] - cb[1], p[2] - cb[2]]);
            [q[0] + ca[0], q[1] + ca[1], q[2] + ca[2]]
        };
        let sol_rmsd = (a[..n_sol]
            .iter()
            .zip(&b[..n_sol])
            .map(|(pa, pb)| dist(*pa, map(*pb)).powi(2))
            .sum::<f64>()
            / n_sol as f64)
            .sqrt();
        if sol_rmsd <= tol {
            let cb_al: Vec<[f64; 3]> = coms(b).into_iter().map(map).collect();
            return crate::qdock::cluster_com_rmsd(&coms(a), &cb_al) <= tol;
        }
        // symmetric solute mapped onto a permutation of itself: use the fingerprint
    }
    let fp = |p: &[[f64; 3]]| -> Vec<f64> {
        let c0 = centroid(&p[..n_sol]);
        let cs = coms(p);
        let mut d1: Vec<f64> = cs.iter().map(|c| dist(*c, c0)).collect();
        d1.sort_by(f64::total_cmp);
        let mut d2: Vec<f64> = Vec::new();
        for i in 0..cs.len() {
            for j in (i + 1)..cs.len() {
                d2.push(dist(cs[i], cs[j]));
            }
        }
        d2.sort_by(f64::total_cmp);
        d1.extend(d2);
        d1
    };
    let (fa, fb) = (fp(a), fp(b));
    let rms = (fa.iter().zip(&fb).map(|(x, y)| (x - y).powi(2)).sum::<f64>()
        / fa.len().max(1) as f64)
        .sqrt();
    rms <= tol
}

#[derive(Clone)]
struct Cand {
    energy: f64,
    pos: Vec<[f64; 3]>,
    fmax: f64,
    converged: bool,
}

fn dedupe(mut c: Vec<Cand>, n_sol: usize, n_sv: usize, opts: &MicrosolvOptions) -> Vec<Cand> {
    c.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    let mut out: Vec<Cand> = Vec::new();
    for cand in c {
        let dup = out.iter().any(|o| {
            (o.energy - cand.energy).abs() < opts.dedupe_energy
                && same_cluster(&o.pos, &cand.pos, n_sol, n_sv, opts.dedupe_rmsd)
        });
        if !dup {
            out.push(cand);
        }
    }
    out
}

fn relax_all(
    model: &ShellffModel,
    starts: Vec<Vec<[f64; 3]>>,
    fmax: f64,
    max_steps: usize,
) -> Vec<Cand> {
    let lbfgs_opts = LbfgsOptions {
        escape_saddles: false,
        ..LbfgsOptions::default()
    };
    let relax = |p: Vec<[f64; 3]>| -> Option<Cand> {
        let r = minimize(
            |x: &[[f64; 3]]| energy_forces(model, x),
            p,
            fmax,
            max_steps,
            lbfgs_opts,
        )
        .ok()?;
        r.energy.is_finite().then_some(Cand {
            energy: r.energy,
            fmax: r.fmax,
            converged: r.converged,
            pos: r.pos,
        })
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        starts.into_par_iter().filter_map(relax).collect()
    }
    #[cfg(not(feature = "rayon"))]
    {
        starts.into_iter().filter_map(relax).collect()
    }
}

/// Build `n_solvent` clusters of `solvent` around `solute` (total charge `solute_charge`).
#[allow(clippy::too_many_arguments)]
pub fn microsolvate(
    table: &LoadedTable,
    solute_z: &[i32],
    solute_pos: &[[f64; 3]],
    solute_charge: f64,
    solvent_z: &[i32],
    solvent_pos: &[[f64; 3]],
    opts: &MicrosolvOptions,
    progress: &mut dyn FnMut(&Progress) -> bool,
) -> Result<Vec<Cluster>, String> {
    microsolvate_with_refs(
        table,
        solute_z,
        solute_pos,
        None,
        solute_charge,
        solvent_z,
        solvent_pos,
        None,
        opts,
        progress,
    )
}

/// Build `n_solvent` clusters of `solvent` around `solute` with optional independent
/// intramolecular reference geometries `solute_ref_pos` / `solvent_ref_pos` so user input
/// conformers (`solute_pos`) are preserved while bond/angle equilibria come from `ref_pos`.
#[allow(clippy::too_many_arguments)]
pub fn microsolvate_with_refs(
    table: &LoadedTable,
    solute_z: &[i32],
    solute_pos: &[[f64; 3]],
    solute_ref_pos: Option<&[[f64; 3]]>,
    solute_charge: f64,
    solvent_z: &[i32],
    solvent_pos: &[[f64; 3]],
    solvent_ref_pos: Option<&[[f64; 3]]>,
    opts: &MicrosolvOptions,
    progress: &mut dyn FnMut(&Progress) -> bool,
) -> Result<Vec<Cluster>, String> {
    if solute_z.is_empty() || solvent_z.is_empty() {
        return Err("solute and solvent must have atoms".into());
    }
    if solute_pos.len() != solute_z.len() || solvent_pos.len() != solvent_z.len() {
        return Err("positions must match atomic numbers".into());
    }
    let sol_ref = solute_ref_pos.unwrap_or(solute_pos);
    let sv_ref = solvent_ref_pos.unwrap_or(solvent_pos);
    if sol_ref.len() != solute_z.len() || sv_ref.len() != solvent_z.len() {
        return Err("reference positions must match atomic numbers".into());
    }
    let beam_w = opts.beam.max(1);
    let n_out = opts.n_out.max(1);
    let mut report = |p: Progress| -> Result<(), String> {
        if progress(&p) {
            Ok(())
        } else {
            Err("cancelled".into())
        }
    };
    let blank = |stage: &'static str, k: usize, msg: String| Progress {
        stage,
        k,
        n_solvent: opts.n_solvent,
        n_candidates: 0,
        best_energy: None,
        best_interaction_energy: None,
        z: Vec::new(),
        pos: Vec::new(),
        message: msg,
    };

    // monomers (detect connectivity on ref_pos when given so slightly stretched user bonds match)
    let sol_frag = detect_fragments(solute_z, sol_ref)?;
    let sol_qf = assign_formal_charges(solute_z, sol_ref, &sol_frag, solute_charge)?;
    let sol = relax_monomer(table, solute_z, solute_pos, sol_ref, sol_frag, sol_qf, opts)?;
    report(blank("solute", 0, format!("solute relaxed: E = {:.6} eV", sol.energy)))?;
    let sv_frag = detect_fragments(solvent_z, sv_ref)?;
    if sv_frag.iter().any(|&f| f != 0) {
        return Err("the solvent must be one connected molecule".into());
    }
    let sv_qf = assign_formal_charges(solvent_z, sv_ref, &sv_frag, 0.0)?;
    let sv = relax_monomer(table, solvent_z, solvent_pos, sv_ref, sv_frag, sv_qf, opts)?;
    report(blank("solvent", 0, format!("solvent relaxed: E = {:.6} eV", sv.energy)))?;
    let (n_sol, n_sv) = (sol.z.len(), sv.z.len());
    let d_occ = solvent_d_occ(&sv.z, &sv.pos);
    let ions: Vec<usize> = (0..n_sol).filter(|&i| sol.qf[i].abs() >= 0.35).collect();
    let e_ref = |k: usize| sol.energy + k as f64 * sv.energy;

    let mut beam: Vec<Cand> = vec![Cand {
        energy: sol.energy,
        pos: sol.pos.clone(),
        fmax: 0.0,
        converged: true,
    }];
    for k in 1..=opts.n_solvent {
        let ClusterModel {
            model,
            z: cluster_z,
            ..
        } = cluster_model(table, &sol, &sv, k)?;
        // proposals: the parent cluster is the qdock "solute"
        let mut starts: Vec<Vec<[f64; 3]>> = Vec::new();
        let n_parent = beam.len();
        for parent in &beam {
            let mut comp_q = sol.q_dock.clone();
            let mut comp_a0 = sol.alpha0.clone();
            let mut comp_c6 = sol.c6.clone();
            let mut comp_exp = sol.exp.clone();
            for _ in 1..k {
                comp_q.extend_from_slice(&sv.q_dock);
                comp_a0.extend_from_slice(&sv.alpha0);
                comp_c6.extend_from_slice(&sv.c6);
                comp_exp.extend_from_slice(&sv.exp);
            }
            let comp_z = &cluster_z[..n_sol + (k - 1) * n_sv];
            let ion_open = open_ions(&ions, &sol, &parent.pos, n_sv, k - 1);
            let (placed, _) = qdock_lite_place_configured(&FixedPlaceConfig {
                solute_z: comp_z,
                solute_pos: &parent.pos,
                solute_q: &comp_q,
                solute_c6: &comp_c6,
                solute_exp: &comp_exp,
                solute_alpha0: Some(&comp_a0),
                solv_z: &sv.z,
                solv_pos: &sv.pos,
                solv_q: &sv.q_dock,
                solv_c6: &sv.c6,
                solv_exp: &sv.exp,
                solv_alpha0: Some(&sv.alpha0),
                n_solv: 1,
                eps_out: opts.eps_out,
                max_shell_radius: opts.max_shell_radius,
                fast_mode: opts.fast_mode,
                seed: opts.seed.wrapping_add(k as u64),
                corridor_segments: &[],
                corridor_radius: 2.2,
                d_occ,
                target_indices: &[],
                ion_indices: &ion_open,
                exclude_indices: &[],
                site_quotas: &[],
            });
            let cap = if n_parent == 1 {
                (2 * beam_w).max(opts.per_parent)
            } else {
                opts.per_parent
            };
            let mut chosen: Vec<[f64; 3]> = Vec::new();
            for (_, mols) in placed {
                if chosen.len() >= cap {
                    break;
                }
                let Some(new) = mols.into_iter().next() else {
                    continue;
                };
                let c = centroid(&new);
                if chosen.iter().any(|p| dist(*p, c) < 0.7 * d_occ) {
                    continue;
                }
                chosen.push(c);
                let mut full = parent.pos.clone();
                full.extend(new);
                starts.push(full);
            }
        }
        if starts.is_empty() {
            return Err(format!("qdock found no placement for solvent {k}"));
        }
        let n_cand = starts.len();
        let relaxed = relax_all(&model, starts, opts.step_fmax, opts.step_max_steps);
        let mut kept = dedupe(relaxed, n_sol, n_sv, opts);
        if kept.is_empty() {
            return Err(format!("every relaxation failed at solvent {k}"));
        }
        let keep = if k == opts.n_solvent { beam_w.max(n_out) } else { beam_w };
        kept.truncate(keep);
        beam = kept;
        report(Progress {
            stage: "grow",
            k,
            n_solvent: opts.n_solvent,
            n_candidates: n_cand,
            best_energy: Some(beam[0].energy),
            best_interaction_energy: Some(beam[0].energy - e_ref(k)),
            z: cluster_z.clone(),
            pos: beam[0].pos.clone(),
            message: format!(
                "solvent {k}/{}: {n_cand} proposals relaxed, best E_int = {:.4} eV",
                opts.n_solvent,
                beam[0].energy - e_ref(k)
            ),
        })?;
    }

    // final tight relaxation
    let n = opts.n_solvent;
    let ClusterModel {
        model,
        z,
        frag,
        qf,
        ref_pos,
    } = cluster_model(table, &sol, &sv, n)?;
    let starts = beam.iter().map(|c| c.pos.clone()).collect();
    let mut fin = if n == 0 {
        beam
    } else {
        dedupe(relax_all(&model, starts, opts.final_fmax, opts.final_max_steps), n_sol, n_sv, opts)
    };
    fin.truncate(n_out);
    let mut out = Vec::with_capacity(fin.len());
    for c in fin {
        let r = model.eval(&c.pos).map_err(|e| e.to_string())?;
        out.push(Cluster {
            z: z.clone(),
            pos: c.pos,
            fragment_ids: frag.clone(),
            formal_charges: qf.clone(),
            energy: r.energy_ev,
            interaction_energy: r.energy_ev - e_ref(n),
            charges: r.charges,
            ref_pos: ref_pos.clone(),
            fmax: c.fmax,
            converged: c.converged,
        });
    }
    report(Progress {
        stage: "done",
        k: n,
        n_solvent: n,
        n_candidates: out.len(),
        best_energy: out.first().map(|c| c.energy),
        best_interaction_energy: out.first().map(|c| c.interaction_energy),
        z: z.clone(),
        pos: out.first().map(|c| c.pos.clone()).unwrap_or_default(),
        message: format!("{} clusters", out.len()),
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kabsch_recovers_rotation() {
        let a = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.3, 0.1, 1.5]];
        let th: f64 = 0.7;
        let r = [[th.cos(), -th.sin(), 0.0], [th.sin(), th.cos(), 0.0], [0.0, 0.0, 1.0]];
        let b: Vec<[f64; 3]> = a.iter().map(|p| {
            let q = rotate(&r, *p);
            [q[0] + 1.0, q[1] - 2.0, q[2] + 0.5]
        }).collect();
        let rr = kabsch(&a, &b);
        let (ca, cb) = (centroid(&a), centroid(&b));
        for (pa, pb) in a.iter().zip(&b) {
            let q = rotate(&rr, [pb[0] - cb[0], pb[1] - cb[1], pb[2] - cb[2]]);
            assert!(dist([q[0] + ca[0], q[1] + ca[1], q[2] + ca[2]], *pa) < 1e-9);
        }
    }

    #[test]
    fn water_trimer_grows_and_keeps_charges() {
        let table = crate::table_json::typed_table_from_json(crate::table_json::DEFAULT_TABLE_JSON)
            .unwrap();
        let wz = [8, 1, 1];
        let w = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]];
        let opts = MicrosolvOptions {
            n_solvent: 2,
            n_out: 3,
            ..MicrosolvOptions::default()
        };
        let mut stages = Vec::new();
        let out = microsolvate(&table, &[11], &[[0.0; 3]], 1.0, &wz, &w, &opts, &mut |p| {
            stages.push(p.stage);
            true
        })
        .unwrap();
        assert!(!out.is_empty() && out.len() <= 3);
        assert_eq!(stages.last(), Some(&"done"));
        for c in &out {
            assert_eq!(c.z.len(), 7);
            assert!(c.interaction_energy < -0.5, "{}", c.interaction_energy);
            assert!((c.charges.iter().sum::<f64>() - 1.0).abs() < 1e-8);
            assert!(c.pos.iter().flatten().all(|x| x.is_finite()));
        }
        assert!(out.windows(2).all(|w| w[0].energy <= w[1].energy));
        // cancellation
        let r = microsolvate(&table, &[11], &[[0.0; 3]], 1.0, &wz, &w, &opts, &mut |_| false);
        assert_eq!(r.unwrap_err(), "cancelled");
    }

    #[test]
    fn far_apart_cluster_has_no_interaction() {
        let table = crate::table_json::typed_table_from_json(crate::table_json::DEFAULT_TABLE_JSON)
            .unwrap();
        let w = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]];
        let opts = MicrosolvOptions::default();
        let sol = relax_monomer(&table, &[8, 1, 1], &w, &w, vec![0; 3], vec![0.0; 3], &opts).unwrap();
        let sv = relax_monomer(&table, &[8, 1, 1], &w, &w, vec![0; 3], vec![0.0; 3], &opts).unwrap();
        let model = cluster_model(&table, &sol, &sv, 2).unwrap().model;
        let mut pos = sol.pos.clone();
        for j in 0..2 {
            pos.extend(sv.pos.iter().map(|p| [p[0] + 1000.0 * (j + 1) as f64, p[1], p[2]]));
        }
        let e = model.eval(&pos).unwrap().energy_ev;
        assert!((e - sol.energy - 2.0 * sv.energy).abs() < 1e-8, "{e}");
    }
}
