//! Isolated-fragment reference state: electronegativity inversion (design tier 0) and the
//! isolated-fragment energies subtracted from the cluster functional.

use super::kernels::{erf_coulomb, slater_pair, slater_slater};
use super::linalg::lu_solve;
use super::params::{
    coincident_atoms, CoulombKernel, ShellOptions, ShellSystem, ShellffError, Solver,
};
use super::graphref::{virtual_isolated, virtual_isolated_full, RefGeom};
use super::ssqe;
use super::topology::check_fragments_connected;

/// Largest accepted mismatch between the sum of the reference charges of a fragment and its
/// formal charge (e). Smaller mismatches are spread evenly over the fragment.
pub const REF_CHARGE_SUM_TOLERANCE: f64 = 1.0e-6;

/// Set `chi` and `v0` so that every isolated fragment at `pos` (bohr) reproduces the
/// reference charges `q0` exactly. The per-fragment gauge constant of the chemical potential
/// is fixed to a zero mean; intermolecular charge transfer does not depend on it because the
/// edge bias is referenced to `v0`. Fails if a fragment is not bond-connected (its Laplacian
/// would be singular) or if the reference charges of a fragment miss its formal charge by
/// more than [`REF_CHARGE_SUM_TOLERANCE`].
pub fn invert_chi(
    sys: &mut ShellSystem,
    pos: &[[f64; 3]],
    q0: &[f64],
    opts: &ShellOptions,
) -> Result<(), ShellffError> {
    invert_chi_geom(sys, &RefGeom::from_positions(pos), q0, opts)
}

/// [`invert_chi`] on a [`RefGeom`]: fragments with a graph reference use its virtual
/// distances instead of the reference positions.
pub fn invert_chi_geom(
    sys: &mut ShellSystem,
    geom: &RefGeom,
    q0: &[f64],
    opts: &ShellOptions,
) -> Result<(), ShellffError> {
    let n_all = sys.n_atoms();
    if q0.len() != n_all || geom.positions().len() != n_all {
        return Err(ShellffError::InvalidInput(format!(
            "reference charges/positions must have length {n_all}"
        )));
    }
    let bond_pairs: Vec<(usize, usize)> = sys.bonds.iter().map(|b| (b.i, b.j)).collect();
    check_fragments_connected(&sys.frag, &bond_pairs)?;
    sys.chi = vec![0.0; n_all];
    sys.v0 = vec![0.0; n_all];
    let mut chi = vec![0.0; n_all];
    let mut v0 = vec![0.0; n_all];
    for (atoms, sub) in sys.fragment_subsystems() {
        let n = atoms.len();
        let excess: f64 = atoms.iter().map(|&a| sys.q_formal[a] - q0[a]).sum();
        if excess.abs() > REF_CHARGE_SUM_TOLERANCE {
            return Err(ShellffError::InvalidInput(format!(
                "fragment {}: reference charges sum to {:.6} off the formal charge {:.6}",
                sys.frag[atoms[0]],
                -excess,
                atoms.iter().map(|&a| sys.q_formal[a]).sum::<f64>()
            )));
        }
        // Spread the remaining rounding error (descriptor charges are rarely summed to 1e-12)
        // evenly, so that the inversion below is consistent to machine precision.
        let q_ref: Vec<f64> = atoms.iter().map(|&a| q0[a] + excess / n as f64).collect();
        // q0 - q^f = -L v  with L the sigma-weighted bond Laplacian; adding 1 1^T / n
        // removes the null space and selects the zero-mean solution.
        let mut v: Vec<f64> = (0..n).map(|x| sub.q_formal[x] - q_ref[x]).collect();
        if n <= 200 {
            let mut lap = vec![1.0 / n as f64; n * n];
            for b in &sub.bonds {
                lap[b.i * n + b.i] += b.sigma;
                lap[b.j * n + b.j] += b.sigma;
                lap[b.i * n + b.j] -= b.sigma;
                lap[b.j * n + b.i] -= b.sigma;
            }
            if !lu_solve(&mut lap, n, &mut v) {
                return Err(ShellffError::SingularSystem(format!(
                    "fragment {}: bond Laplacian is singular (bond softness too small or the \
                     fragment is not connected)",
                    sys.frag[atoms[0]]
                )));
            }
        } else {
            // Sparse O(n) Jacobi-PCG on SPD `(L + 1 1^T / n) x = rhs` for large fragments
            let inv_n = 1.0 / n as f64;
            let mut diag = vec![inv_n; n];
            for b in &sub.bonds {
                diag[b.i] += b.sigma;
                diag[b.j] += b.sigma;
            }
            if diag.iter().any(|&d| d <= 0.0 || !d.is_finite()) {
                return Err(ShellffError::SingularSystem(format!(
                    "fragment {}: bond Laplacian diagonal is invalid",
                    sys.frag[atoms[0]]
                )));
            }
            let apply_lap = |x: &[f64], out: &mut [f64]| {
                let mean = x.iter().sum::<f64>() * inv_n;
                out.fill(mean);
                for b in &sub.bonds {
                    let dv = b.sigma * (x[b.i] - x[b.j]);
                    out[b.i] += dv;
                    out[b.j] -= dv;
                }
            };
            let rhs = v.clone();
            v.fill(0.0);
            let mut r = rhs.clone();
            let mut z_vec: Vec<f64> = r.iter().zip(&diag).map(|(&ri, &di)| ri / di).collect();
            let mut p = z_vec.clone();
            let mut ap = vec![0.0; n];
            let mut rz: f64 = r.iter().zip(&z_vec).map(|(a, b)| a * b).sum();
            let rhs_norm = rhs.iter().map(|a| a * a).sum::<f64>().sqrt().max(1.0);
            let mut ok = rhs.iter().all(|a| a.abs() < 1e-15);
            for _ in 0..(4 * n + 200) {
                if ok {
                    break;
                }
                apply_lap(&p, &mut ap);
                let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
                if pap <= 0.0 || !pap.is_finite() {
                    break;
                }
                let alpha = rz / pap;
                let mut r2 = 0.0;
                for i in 0..n {
                    v[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                    r2 += r[i] * r[i];
                }
                if r2.sqrt() <= 1e-13 * rhs_norm {
                    ok = true;
                    break;
                }
                for i in 0..n {
                    z_vec[i] = r[i] / diag[i];
                }
                let rz_new: f64 = r.iter().zip(&z_vec).map(|(a, b)| a * b).sum();
                let beta = rz_new / rz;
                for i in 0..n {
                    p[i] = z_vec[i] + beta * p[i];
                }
                rz = rz_new;
            }
            if !ok {
                return Err(ShellffError::SingularSystem(format!(
                    "fragment {}: sparse bond Laplacian PCG failed to converge",
                    sys.frag[atoms[0]]
                )));
            }
        }
        if sub.v3_physics && !geom.is_canonical(atoms[0]) {
            let sub_pos: Vec<[f64; 3]> = atoms.iter().map(|&a| geom.positions()[a]).collect();
            let pot = ssqe::fixed_charge_potential(&sub, &sub_pos, &q_ref, opts)?;
            for x in 0..n {
                chi[atoms[x]] = v[x] - pot[x];
                v0[atoms[x]] = v[x];
            }
        } else {
            let with_core = sub.v3_physics
                && opts.core_penetration
                && opts.kernel == CoulombKernel::Slater;
            let mut potential = vec![0.0; n];
            let empty_near: &[(u32, u8)] = &[];
            for x in 0..n {
                potential[x] += sub.eta[x] * q_ref[x];
                let near = if with_core {
                    sub.intra_near.get(x).map_or(empty_near, Vec::as_slice)
                } else {
                    empty_near
                };
                let mut cur = 0usize;
                for y in (x + 1)..n {
                    let (a, b) = (atoms[x], atoms[y]);
                    let r = geom.pair_distance(a, b);
                    if r == 0.0 {
                        return Err(coincident_atoms(a.min(b), a.max(b)));
                    }
                    let pen_w = if with_core {
                        while cur < near.len() && (near[cur].0 as usize) < y {
                            cur += 1;
                        }
                        if cur < near.len() && (near[cur].0 as usize) == y {
                            if near[cur].1 == 3 { sub.intra_pen_14 } else { 0.0 }
                        } else {
                            1.0
                        }
                    } else {
                        0.0
                    };
                    let coul = if pen_w > 0.0 {
                        let a_min = sub.slater_a[x].min(sub.slater_a[y]);
                        if a_min * r > 42.0 {
                            1.0 / r
                        } else {
                            let [j_xy, _, f1x, _, f1y, _] =
                                slater_pair(sub.slater_a[x], sub.slater_a[y], r);
                            potential[x] += sub.z_val[y] * pen_w * (f1x - j_xy);
                            potential[y] += sub.z_val[x] * pen_w * (f1y - j_xy);
                            j_xy
                        }
                    } else {
                        match opts.kernel {
                            CoulombKernel::Slater => {
                                slater_slater(sub.slater_a[x], sub.slater_a[y], r).0
                            }
                            CoulombKernel::Erf => {
                                erf_coulomb(sub.slater_a[x], sub.slater_a[y], r).0
                            }
                        }
                    };
                    potential[x] += coul * q_ref[y];
                    potential[y] += coul * q_ref[x];
                }
            }
            for x in 0..n {
                chi[atoms[x]] = v[x] - potential[x];
                v0[atoms[x]] = v[x];
            }
        }
    }
    sys.chi = chi;
    sys.v0 = v0;
    Ok(())
}

/// Sum of isolated-fragment charge-functional energies with its gradient and the isolated
/// charges. Without neighbours a fragment feels no field, so its dipoles vanish.
#[derive(Clone, Debug)]
pub struct IsolatedReference {
    pub energy: f64,
    pub gradient: Vec<[f64; 3]>,
    pub charges: Vec<f64>,
}

/// Pre-built per-fragment subsystem cached once at model setup to eliminate per-`eval`
/// fragment slicing, `HashMap` construction, and `intra_near` BFS allocations.
#[derive(Clone, Debug)]
pub struct CachedFragment {
    pub atoms: Vec<usize>,
    pub sub: ShellSystem,
    pub has_intra_pol: bool,
    pub has_intra_pen: bool,
}

/// Build the cached per-fragment subsystems once for a [`ShellSystem`].
pub fn build_cached_fragments(sys: &ShellSystem) -> Vec<CachedFragment> {
    sys.fragment_subsystems()
        .into_iter()
        .map(|(atoms, sub)| {
            let has_intra_pol = sub.has_intra_pol();
            let has_intra_pen = if sub.v3_physics {
                has_intra_pol
                    || sub
                        .intra_near
                        .iter()
                        .any(|list| list.iter().any(|&(_, d)| d == 3))
            } else {
                false
            };
            CachedFragment {
                atoms,
                sub,
                has_intra_pol,
                has_intra_pen,
            }
        })
        .collect()
}

/// Zero-allocation stack-resident isolated monopole solver for small fragments (`2 <= m <= 4`)
/// with no intramolecular core penetration or 1-5+ polarization (e.g., H2O, NH3, H3O+, CO2, HF,
/// HCN, OH-, CH2O). Matches `ssqe::solve` + `ssqe::gradient` to machine precision.
type TinyMonopoleResult = (f64, [f64; 4], [[f64; 3]; 4]);

fn solve_tiny_monopole_frag(
    sub: &ShellSystem,
    atoms: &[usize],
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    frag_id: u32,
    need_grad: bool,
) -> Result<TinyMonopoleResult, ShellffError> {
    use super::linalg::is_positive_definite;
    use super::params::{ANGLE_FLUX_WIDTH, CHARGE_FLUX_WIDTH};

    let m = atoms.len();
    debug_assert!((2..=4).contains(&m));
    let mut p = [[0.0; 3]; 4];
    for x in 0..m {
        p[x] = pos[atoms[x]];
    }
    let mut r_mat = [[0.0_f64; 4]; 4];
    let mut d_mat = [[[0.0_f64; 3]; 4]; 4];
    let mut hard = [0.0_f64; 16];
    let mut dcoul_mat = [[0.0_f64; 4]; 4];
    for x in 0..m {
        hard[x * m + x] = sub.eta[x];
        for y in (x + 1)..m {
            let d = [p[x][0] - p[y][0], p[x][1] - p[y][1], p[x][2] - p[y][2]];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r == 0.0 {
                return Err(coincident_atoms(x, y));
            }
            let (coul, dcoul) = match opts.kernel {
                CoulombKernel::Slater => {
                    let a_min = sub.slater_a[x].min(sub.slater_a[y]);
                    if a_min * r > 42.0 {
                        let inv_r = 1.0 / r;
                        (inv_r, -inv_r * inv_r)
                    } else {
                        slater_slater(sub.slater_a[x], sub.slater_a[y], r)
                    }
                }
                CoulombKernel::Erf => erf_coulomb(sub.slater_a[x], sub.slater_a[y], r),
            };
            r_mat[x][y] = r;
            r_mat[y][x] = r;
            d_mat[x][y] = d;
            d_mat[y][x] = [-d[0], -d[1], -d[2]];
            hard[x * m + y] = coul;
            hard[y * m + x] = coul;
            dcoul_mat[x][y] = dcoul;
            dcoul_mat[y][x] = dcoul;
        }
    }
    if opts.check_definite {
        let mut hchk = [0.0_f64; 16];
        hchk[..m * m].copy_from_slice(&hard[..m * m]);
        if !is_positive_definite(&mut hchk[..m * m], m) {
            return Err(ShellffError::SingularSystem(format!(
                "isolated fragment {frag_id}: charge/dipole Hessian is not positive definite"
            )));
        }
    }

    let nb = sub.bonds.len();
    debug_assert!(nb <= 6);
    let mut bias = [0.0_f64; 6];
    let mut dbias = [0.0_f64; 6];
    for (b_idx, b) in sub.bonds.iter().enumerate() {
        if b.flux != 0.0 {
            let r = r_mat[b.i][b.j];
            let t = ((r - b.r0) / CHARGE_FLUX_WIDTH).tanh();
            bias[b_idx] = b.flux * CHARGE_FLUX_WIDTH * t;
            dbias[b_idx] = b.flux * (1.0 - t * t);
        }
    }
    let naf = sub.angle_fluxes.len();
    debug_assert!(naf <= 6);
    let mut af_grads = [([0.0_f64; 3], [0.0_f64; 3]); 6];
    for (a_idx, af) in sub.angle_fluxes.iter().enumerate() {
        if af.bb_flux != 0.0 {
            let b1 = &sub.bonds[af.bond_ij];
            let b2 = &sub.bonds[af.bond_kj];
            let r1 = r_mat[b1.i][b1.j];
            let r2 = r_mat[b2.i][b2.j];
            let t1 = ((r1 - b1.r0) / CHARGE_FLUX_WIDTH).tanh();
            let t2 = ((r2 - b2.r0) / CHARGE_FLUX_WIDTH).tanh();
            bias[af.bond_ij] += af.sign_ij * af.bb_flux * CHARGE_FLUX_WIDTH * t2;
            bias[af.bond_kj] += af.sign_kj * af.bb_flux * CHARGE_FLUX_WIDTH * t1;
        }
        if af.flux != 0.0 {
            let u = d_mat[af.i][af.j];
            let v = d_mat[af.k][af.j];
            let ru = r_mat[af.i][af.j];
            let rv = r_mat[af.k][af.j];
            let c = ((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (ru * rv)).clamp(-1.0, 1.0);
            let (s0, c0) = af.theta0.sin_cos();
            let x = -(c - c0) / (ANGLE_FLUX_WIDTH * s0);
            let t = x.tanh();
            let delta = af.flux * ANGLE_FLUX_WIDTH * t;
            bias[af.bond_ij] += af.sign_ij * delta;
            bias[af.bond_kj] += af.sign_kj * delta;
            let ddelta_dc = -(af.flux / s0) * (1.0 - t * t);
            let mut gdi = [0.0; 3];
            let mut gdk = [0.0; 3];
            let inv_rurv = 1.0 / (ru * rv);
            let inv_ru2 = 1.0 / (ru * ru);
            let inv_rv2 = 1.0 / (rv * rv);
            for ax in 0..3 {
                gdi[ax] = ddelta_dc * (v[ax] * inv_rurv - c * u[ax] * inv_ru2);
                gdk[ax] = ddelta_dc * (u[ax] * inv_rurv - c * v[ax] * inv_rv2);
            }
            af_grads[a_idx] = (gdi, gdk);
        }
    }

    // Build `(I + L A) q = q^f - L chi - T S Delta` directly from edges
    let mut mat = [0.0_f64; 16];
    let mut rhs = [0.0_f64; 4];
    for x in 0..m {
        mat[x * m + x] = 1.0;
        rhs[x] = sub.q_formal[x];
    }
    for (b_idx, b) in sub.bonds.iter().enumerate() {
        let s = b.sigma;
        let dchi = sub.chi[b.i] - sub.chi[b.j];
        rhs[b.i] -= s * (dchi + bias[b_idx]);
        rhs[b.j] += s * (dchi + bias[b_idx]);
        for j in 0..m {
            let dh = s * (hard[b.i * m + j] - hard[b.j * m + j]);
            mat[b.i * m + j] += dh;
            mat[b.j * m + j] -= dh;
        }
    }
    if !lu_solve(&mut mat[..m * m], m, &mut rhs[..m]) {
        return Err(ShellffError::SingularSystem(format!(
            "isolated fragment {frag_id}: charge/dipole matrix is singular"
        )));
    }
    let q = rhs;
    let mut v = [0.0_f64; 4];
    let mut energy = 0.0_f64;
    for x in 0..m {
        let mut hq = 0.0;
        for y in 0..m {
            hq += hard[x * m + y] * q[y];
        }
        energy += q[x] * (sub.chi[x] + 0.5 * hq);
        v[x] = sub.chi[x] + hq;
    }
    let mut pb_arr = [0.0_f64; 6];
    for (b_idx, b) in sub.bonds.iter().enumerate() {
        let gb = v[b.i] - v[b.j] + bias[b_idx];
        let pb = -b.sigma * gb;
        pb_arr[b_idx] = pb;
        energy += bias[b_idx] * pb + 0.5 * b.sigma * gb * gb;
    }
    if !energy.is_finite() {
        return Err(ShellffError::SingularSystem(format!(
            "isolated fragment {frag_id}: charge functional is not finite"
        )));
    }
    let mut grad = [[0.0_f64; 3]; 4];
    if !need_grad {
        return Ok((energy, q, grad));
    }
    for x in 0..m {
        for y in (x + 1)..m {
            let scale = q[x] * q[y] * dcoul_mat[x][y] / r_mat[x][y];
            let d = d_mat[x][y];
            for k in 0..3 {
                let gk = scale * d[k];
                grad[x][k] += gk;
                grad[y][k] -= gk;
            }
        }
    }
    for (b_idx, b) in sub.bonds.iter().enumerate() {
        if dbias[b_idx] == 0.0 {
            continue;
        }
        let (lo, hi) = if b.i < b.j { (b.i, b.j) } else { (b.j, b.i) };
        let scale = pb_arr[b_idx] * dbias[b_idx] / r_mat[lo][hi];
        let d = d_mat[lo][hi];
        for k in 0..3 {
            let gk = scale * d[k];
            grad[lo][k] += gk;
            grad[hi][k] -= gk;
        }
    }
    for (a_idx, af) in sub.angle_fluxes.iter().enumerate() {
        if af.bb_flux != 0.0 {
            let b1 = &sub.bonds[af.bond_ij];
            let b2 = &sub.bonds[af.bond_kj];
            let (lo1, hi1) = if b1.i < b1.j { (b1.i, b1.j) } else { (b1.j, b1.i) };
            let (lo2, hi2) = if b2.i < b2.j { (b2.i, b2.j) } else { (b2.j, b2.i) };
            let r1 = r_mat[lo1][hi1];
            let r2 = r_mat[lo2][hi2];
            let t1 = ((r1 - b1.r0) / CHARGE_FLUX_WIDTH).tanh();
            let t2 = ((r2 - b2.r0) / CHARGE_FLUX_WIDTH).tanh();
            let s1 = (af.sign_kj * pb_arr[af.bond_kj] * af.bb_flux * (1.0 - t1 * t1)) / r1;
            let s2 = (af.sign_ij * pb_arr[af.bond_ij] * af.bb_flux * (1.0 - t2 * t2)) / r2;
            let d1 = d_mat[lo1][hi1];
            let d2 = d_mat[lo2][hi2];
            for k in 0..3 {
                grad[lo1][k] += s1 * d1[k];
                grad[hi1][k] -= s1 * d1[k];
                grad[lo2][k] += s2 * d2[k];
                grad[hi2][k] -= s2 * d2[k];
            }
        }
        if af.flux != 0.0 {
            let w = af.sign_ij * pb_arr[af.bond_ij] + af.sign_kj * pb_arr[af.bond_kj];
            let (gdi, gdk) = af_grads[a_idx];
            for k in 0..3 {
                let gi = w * gdi[k];
                let gk = w * gdk[k];
                grad[af.i][k] += gi;
                grad[af.k][k] += gk;
                grad[af.j][k] -= gi + gk;
            }
        }
    }
    Ok((energy, q, grad))
}

/// Evaluate the isolated-fragment reference using pre-cached subsystems and optional per-fragment
/// PCG warm-starts.
pub fn isolated_reference_cached(
    sys: &ShellSystem,
    frags: &[CachedFragment],
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    mut warms: Option<&mut [Option<ssqe::WarmGuess>]>,
    need_grad: bool,
) -> Result<IsolatedReference, ShellffError> {
    let n = sys.n_atoms();
    let mut out = IsolatedReference {
        energy: 0.0,
        gradient: if need_grad { vec![[0.0; 3]; n] } else { Vec::new() },
        charges: vec![0.0; n],
    };

    // Fast Rayon path when there are many small fragments (e.g., 300-1000 water molecules)
    #[cfg(feature = "rayon")]
    if frags.len() >= 256
        && frags.iter().all(|f| {
            f.atoms.len() == 1
                || (f.atoms.len() <= 4
                    && !f.has_intra_pol
                    && !f.has_intra_pen
                    && f.sub.bonds.len() <= 6
                    && f.sub.angle_fluxes.len() <= 6)
        })
    {
        use rayon::prelude::*;
        type TinyPart = Result<(f64, usize, [f64; 4], [[f64; 3]; 4]), ShellffError>;
        let parts: Vec<TinyPart> =
            crate::run_in_rayon_pool(|| {
                frags
                    .par_iter()
                    .enumerate()
                    .map(|(f_idx, f)| {
                        let m = f.atoms.len();
                        if m == 1 {
                            let q0 = f.sub.q_formal[0];
                            let e = f.sub.chi[0] * q0 + 0.5 * f.sub.eta[0] * q0 * q0;
                            return Ok((e, f_idx, [q0, 0.0, 0.0, 0.0], [[0.0; 3]; 4]));
                        }
                        let (e, q, g) = solve_tiny_monopole_frag(
                            &f.sub,
                            &f.atoms,
                            pos,
                            opts,
                            sys.frag[f.atoms[0]],
                            need_grad,
                        )?;
                        Ok((e, f_idx, q, g))
                    })
                    .collect()
            });
        for item in parts {
            let (e, f_idx, q, g) = item?;
            out.energy += e;
            for (x, &a) in frags[f_idx].atoms.iter().enumerate() {
                if need_grad {
                    out.gradient[a] = g[x];
                }
                out.charges[a] = q[x];
            }
        }
        return Ok(out);
    }

    for (f_idx, frag) in frags.iter().enumerate() {
        let m = frag.atoms.len();
        if m == 1 {
            let a = frag.atoms[0];
            let q0 = frag.sub.q_formal[0];
            out.energy += frag.sub.chi[0] * q0 + 0.5 * frag.sub.eta[0] * q0 * q0;
            out.charges[a] = q0;
            continue;
        }
        if m <= 4
            && !frag.has_intra_pol
            && !frag.has_intra_pen
            && frag.sub.bonds.len() <= 6
            && frag.sub.angle_fluxes.len() <= 6
        {
            let (e, q, g) = solve_tiny_monopole_frag(
                &frag.sub,
                &frag.atoms,
                pos,
                opts,
                sys.frag[frag.atoms[0]],
                need_grad,
            )?;
            out.energy += e;
            for (x, &a) in frag.atoms.iter().enumerate() {
                if need_grad {
                    out.gradient[a] = g[x];
                }
                out.charges[a] = q[x];
            }
            continue;
        }
        let sub = &frag.sub;
        let sub_pos: Vec<[f64; 3]> = frag.atoms.iter().map(|&a| pos[a]).collect();
        let use_dip = opts.dipoles && frag.has_intra_pol;
        let sub_unknowns = if use_dip { 4 * m } else { m };
        let use_pcg = if use_dip {
            m >= 8
        } else {
            sub_unknowns > opts.dense_max_unknowns
        };
        let iso_opts = ShellOptions {
            dipoles: use_dip,
            inter_ct: false,
            solver: if use_pcg { Solver::Auto } else { Solver::Dense },
            dense_max_unknowns: if use_pcg { 0 } else { opts.dense_max_unknowns },
            pcg_tol: if use_pcg { opts.pcg_tol.min(1.0e-14) } else { opts.pcg_tol },
            ..*opts
        };
        let guess = if use_pcg {
            warms.as_deref().and_then(|ws| ws.get(f_idx)).and_then(|g| g.as_ref())
        } else {
            None
        };
        let sol = ssqe::solve_with_warm(sub, &sub_pos, &iso_opts, guess).map_err(|e| match e {
            ShellffError::SingularSystem(msg) => ShellffError::SingularSystem(format!(
                "isolated fragment {}: {msg}",
                sys.frag[frag.atoms[0]]
            )),
            other => other,
        })?;
        if use_pcg && !sol.stats.dense {
            if let Some(ws) = warms.as_deref_mut() {
                if let Some(slot) = ws.get_mut(f_idx) {
                    *slot = Some(sol.warm_guess());
                }
            }
        }
        out.energy += sol.energy;
        if need_grad {
            let grad = ssqe::gradient(sub, &sol);
            for (x, &a) in frag.atoms.iter().enumerate() {
                out.gradient[a] = grad[x];
                out.charges[a] = sol.q[x];
            }
        } else {
            for (x, &a) in frag.atoms.iter().enumerate() {
                out.charges[a] = sol.q[x];
            }
        }
    }
    Ok(out)
}

pub fn isolated_reference(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
) -> Result<IsolatedReference, ShellffError> {
    let frags = build_cached_fragments(sys);
    isolated_reference_cached(sys, &frags, pos, opts, None, true)
}

/// Gauge-fix `sys.chi` and `sys.v0` to zero per-fragment mean chemical potential using the
/// system's own isolated-fragment solution at `geom` (works identically for v1, v2, and v3
/// with 1-4/1-5+ core penetration, 1-5+ Thole dipoles, permanent dipoles, and quadrupoles).
pub fn gauge_fix_reference_geom(
    sys: &mut ShellSystem,
    geom: &RefGeom,
    opts: &ShellOptions,
) -> Result<Vec<f64>, ShellffError> {
    let n_all = sys.n_atoms();
    let mut q0 = vec![0.0; n_all];
    let mut v0 = vec![0.0; n_all];
    let mut chi = sys.chi.clone();
    for (atoms, sub) in sys.fragment_subsystems() {
        let m = atoms.len();
        let (q_sub, v_sub) = if geom.is_canonical(atoms[0]) {
            let (q, v, _) =
                virtual_isolated_full(&sub, |x, y| geom.pair_distance(atoms[x], atoms[y]), opts)?;
            (q, v)
        } else {
            let sub_pos: Vec<[f64; 3]> = atoms.iter().map(|&a| geom.positions()[a]).collect();
            let use_dip = opts.dipoles && sub.has_intra_pol();
            let sub_unknowns = if use_dip { 4 * m } else { m };
            let iso_opts = ShellOptions {
                dipoles: use_dip,
                inter_ct: false,
                solver: if sub_unknowns > opts.dense_max_unknowns {
                    Solver::Auto
                } else {
                    Solver::Dense
                },
                ..*opts
            };
            let sol = ssqe::solve(&sub, &sub_pos, &iso_opts, None)?;
            (sol.q, sol.v)
        };
        let shift = v_sub.iter().sum::<f64>() / m as f64;
        for (x, &a) in atoms.iter().enumerate() {
            chi[a] -= shift;
            v0[a] = v_sub[x] - shift;
            q0[a] = q_sub[x];
        }
    }
    sys.chi = chi;
    sys.v0 = v0;
    Ok(q0)
}

/// Isolated-fragment energy and charges at a [`RefGeom`]: fragments with a graph reference are
/// solved on their virtual distance matrix, the others at the reference positions as in
/// [`isolated_reference`].
pub fn isolated_reference_geom(
    sys: &ShellSystem,
    geom: &RefGeom,
    opts: &ShellOptions,
) -> Result<(f64, Vec<f64>), ShellffError> {
    if !geom.has_canonical() {
        let iso = isolated_reference(sys, geom.positions(), opts)?;
        return Ok((iso.energy, iso.charges));
    }
    let mut energy = 0.0;
    let mut charges = vec![0.0; sys.n_atoms()];
    for (atoms, sub) in sys.fragment_subsystems() {
        let (q, e) = if geom.is_canonical(atoms[0]) {
            virtual_isolated(&sub, |x, y| geom.pair_distance(atoms[x], atoms[y]), opts)?
        } else {
            let sub_pos: Vec<[f64; 3]> = atoms.iter().map(|&a| geom.positions()[a]).collect();
            let iso = isolated_reference(&sub, &sub_pos, opts)?;
            (iso.charges, iso.energy)
        };
        energy += e;
        for (x, &a) in atoms.iter().enumerate() {
            charges[a] = q[x];
        }
    }
    Ok((energy, charges))
}
