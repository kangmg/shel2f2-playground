//! Isolated-fragment reference state: electronegativity inversion (design tier 0) and the
//! isolated-fragment energies subtracted from the cluster functional.

use super::kernels::{erf_coulomb, slater_slater};
use super::linalg::lu_solve;
use super::params::{
    coincident_atoms, CoulombKernel, ShellOptions, ShellSystem, ShellffError, Solver,
};
use super::graphref::{virtual_isolated, RefGeom};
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
        for x in 0..n {
            let mut potential = sub.eta[x] * q_ref[x];
            for y in (0..n).filter(|&y| y != x) {
                let (a, b) = (atoms[x], atoms[y]);
                let r = geom.pair_distance(a, b);
                if r == 0.0 {
                    return Err(coincident_atoms(a.min(b), a.max(b)));
                }
                let coul = match opts.kernel {
                    CoulombKernel::Slater => slater_slater(sub.slater_a[x], sub.slater_a[y], r).0,
                    CoulombKernel::Erf => erf_coulomb(sub.slater_a[x], sub.slater_a[y], r).0,
                };
                potential += coul * q_ref[y];
            }
            chi[atoms[x]] = v[x] - potential;
            v0[atoms[x]] = v[x];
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

pub fn isolated_reference(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
) -> Result<IsolatedReference, ShellffError> {
    let n = sys.n_atoms();
    // Small fragments use the direct solver; macromolecular fragments (>200 atoms) switch to Auto/PCG.
    let iso_opts = ShellOptions {
        dipoles: false,
        inter_ct: false,
        solver: if n > 200 { Solver::Auto } else { Solver::Dense },
        ..*opts
    };
    let mut out = IsolatedReference {
        energy: 0.0,
        gradient: vec![[0.0; 3]; n],
        charges: vec![0.0; n],
    };
    for (atoms, sub) in sys.fragment_subsystems() {
        let sub_pos: Vec<[f64; 3]> = atoms.iter().map(|&a| pos[a]).collect();
        let sol = ssqe::solve(&sub, &sub_pos, &iso_opts, None).map_err(|e| match e {
            ShellffError::SingularSystem(msg) => ShellffError::SingularSystem(format!(
                "isolated fragment {}: {msg}",
                sys.frag[atoms[0]]
            )),
            other => other,
        })?;
        let grad = ssqe::gradient(&sub, &sol);
        out.energy += sol.energy;
        for (x, &a) in atoms.iter().enumerate() {
            out.gradient[a] = grad[x];
            out.charges[a] = sol.q[x];
        }
    }
    Ok(out)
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
