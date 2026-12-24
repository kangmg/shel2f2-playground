use std::ffi::{c_int, c_void};

use super::linalg::PcgOutcome;
use super::pbc_cuda_ewald::Prepared;
use super::ShellffError;

#[repr(C)]
pub(super) struct SplitEdge {
    pub i: c_int,
    pub j: c_int,
    pub root: f64,
}

pub(super) struct Operator<'a> {
    pub ewald: &'a Prepared,
    pub edges: &'a [SplitEdge],
    pub diag_q: &'a [f64],
    pub diag_mu: &'a [f64],
    pub formal: &'a [f64],
}

pub(super) struct Solve<'a> {
    pub rhs: &'a [f64],
    pub inv_diag: &'a [f64],
    pub tolerance: f64,
    pub max_steps: usize,
    pub corrector: bool,
}

#[repr(C)]
struct Input {
    atoms: c_int,
    real_pairs: c_int,
    edges: c_int,
    dipoles: c_int,
    max_steps: c_int,
    corrector: c_int,
    tolerance: f64,
    ewald: *const c_void,
    split: *const SplitEdge,
    diag_q: *const f64,
    diag_mu: *const f64,
    rhs: *const f64,
    inv_diag: *const f64,
    formal: *const f64,
}

#[repr(C)]
struct Output {
    iterations: c_int,
    converged: c_int,
}

const _: () = {
    assert!(std::mem::size_of::<Input>() == 88);
    assert!(std::mem::size_of::<Output>() == 8);
    assert!(std::mem::size_of::<SplitEdge>() == 16);
};

// SAFETY: repr(C) structures match pbc_pcg.cu and use the same scalar widths.
unsafe extern "C" {
    fn shellff_cuda_solve_pcg(
        input: *const Input,
        x: *mut f64,
        output: *mut Output,
        potential: *mut f64,
        out_mu: *mut f64,
    ) -> c_int;
}

fn check_status(status: c_int, stage: &str) -> Result<(), ShellffError> {
    match status {
        0 => Ok(()),
        10000.. => Err(ShellffError::Backend(format!(
            "cuFFT failed in the SPME {stage} (error {})",
            status - 10000
        ))),
        _ => Err(ShellffError::Backend(format!(
            "CUDA SPME {stage} failed (error {status})"
        ))),
    }
}

fn size_error() -> ShellffError {
    ShellffError::InvalidInput("CUDA SPME dimensions exceed the kernel index range".into())
}

fn bounded_count(count: usize, stride: c_int) -> Result<c_int, ShellffError> {
    c_int::try_from(count)
        .ok()
        .filter(|&n| n <= (c_int::MAX - 128) / stride)
        .ok_or_else(size_error)
}

pub(super) struct Stationary {
    pub potential: Vec<f64>,
    pub dipoles: Vec<f64>,
}

pub(super) fn solve(
    operator: Operator<'_>,
    solve: Solve<'_>,
    x: &mut [f64],
) -> Result<(PcgOutcome, Stationary), ShellffError> {
    let Operator {
        ewald,
        edges,
        diag_q,
        diag_mu,
        formal,
    } = operator;
    let atoms = bounded_count(diag_q.len(), 32)?;
    let dipoles = !diag_mu.is_empty();
    bounded_count(solve.rhs.len(), 1)?;
    let dipole_size = if dipoles { 3 * diag_q.len() } else { 0 };
    if ewald.summary.len() != diag_q.len()
        || (dipoles && diag_mu.len() != diag_q.len())
        || formal.len() != diag_q.len()
        || x.len() != edges.len() + dipole_size
        || (solve.max_steps != 0 && solve.inv_diag.len() != x.len())
        || (solve.max_steps == 0 && solve.corrector)
        || solve.rhs.len() != x.len()
    {
        return Err(ShellffError::InvalidInput(
            "inconsistent CUDA SPME array sizes".into(),
        ));
    }
    let input = Input {
        atoms,
        real_pairs: ewald.count(),
        edges: bounded_count(edges.len(), 1)?,
        dipoles: c_int::from(dipoles),
        max_steps: bounded_count(solve.max_steps, 1)?,
        corrector: c_int::from(solve.corrector),
        tolerance: solve.tolerance,
        ewald: ewald.handle(),
        split: edges.as_ptr(),
        diag_q: diag_q.as_ptr(),
        diag_mu: diag_mu.as_ptr(),
        rhs: solve.rhs.as_ptr(),
        inv_diag: solve.inv_diag.as_ptr(),
        formal: formal.as_ptr(),
    };
    let mut output = Output {
        iterations: 0,
        converged: 0,
    };
    let mut stationary = Stationary {
        potential: vec![0.0; diag_q.len()],
        dipoles: vec![0.0; dipole_size],
    };
    // SAFETY: the operator is built from a single frame and the slices have
    // the extents recorded above. x is exclusively borrowed, and the native
    // solver synchronizes its stream before returning, including on error.
    let status = unsafe {
        shellff_cuda_solve_pcg(
            &input,
            x.as_mut_ptr(),
            &mut output,
            stationary.potential.as_mut_ptr(),
            stationary.dipoles.as_mut_ptr(),
        )
    };
    check_status(status, "solve")?;
    // The short corrector accumulates the operator on the *change* in charge.
    // Restore the formal-charge contribution already evaluated in Ewald setup.
    if solve.corrector {
        for (i, s) in ewald.summary.iter().enumerate() {
            stationary.potential[i] += diag_q[i] * formal[i] + s.formal_phi;
            if dipoles {
                for a in 0..3 {
                    stationary.dipoles[3 * i + a] += s.formal_gradient[a];
                }
            }
        }
    }
    let outcome = PcgOutcome {
        iterations: usize::try_from(output.iterations).map_err(|_| size_error())?,
        converged: output.converged != 0,
    };
    Ok((outcome, stationary))
}
