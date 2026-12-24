//! Fast part of a reversible multiple-time-step integrator for fixed-cell MD.
//! Inputs and outputs use ASE units. The force field itself uses atomic units.

use super::pbc::{unwrap_fragments, Cell};
use super::units::{ANGSTROM_TO_BOHR, HARTREE_TO_EV};
use super::{ShellffError, ShellffModel};

/// Advance between the two half kicks from the *full* ShellFF force.
/// Replacing h/2 by dt/2 for the fast endpoint forces avoids evaluating
/// electrostatics or advancing the XL history on any inner step.
pub(crate) fn inner_steps(
    model: &ShellffModel,
    positions: &mut [[f64; 3]],
    momenta: &mut [[f64; 3]],
    masses: &[f64],
    cell_ang: [[f64; 3]; 3],
    h: f64,
    steps: usize,
) -> Result<(), ShellffError> {
    let n = model.system.n_atoms();
    if positions.len() != n
        || momenta.len() != n
        || masses.len() != n
        || masses.iter().any(|m| !m.is_finite() || *m <= 0.0)
        || !h.is_finite()
        || h <= 0.0
        || steps == 0
    {
        return Err(ShellffError::InvalidInput(
            "invalid r-RESPA state or timestep".into(),
        ));
    }
    let intra = model.intra.as_ref().ok_or_else(|| {
        ShellffError::InvalidInput("r-RESPA requires intramolecular parameters".into())
    })?;
    let cell = Cell::from_angstrom(cell_ang)?;
    let pos: Vec<_> = positions
        .iter()
        .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
        .collect();
    // Keep each molecule continuous throughout the short inner interval.
    // Apply displacements to the original coordinates to preserve ion winding.
    let (mut local, _, _) = unwrap_fragments(&model.system, &model.cached_frags, &pos, &cell)?;
    let dt = h / steps as f64;
    let mut gradient = vec![[0.0; 3]; n];
    for step in 0..=steps {
        gradient.fill([0.0; 3]);
        intra.evaluate(&model.system, &local, &model.options, &mut gradient);
        let kick = if step == 0 || step == steps {
            0.5 * (dt - h)
        } else {
            dt
        };
        let factor = -kick * HARTREE_TO_EV * ANGSTROM_TO_BOHR;
        for i in 0..n {
            let drift = dt / masses[i];
            for k in 0..3 {
                momenta[i][k] += factor * gradient[i][k];
                if step < steps {
                    let change = drift * momenta[i][k];
                    positions[i][k] += change;
                    local[i][k] += change * ANGSTROM_TO_BOHR;
                }
            }
        }
    }
    if positions
        .iter()
        .chain(momenta.iter())
        .flatten()
        .any(|x| !x.is_finite())
    {
        return Err(ShellffError::InvalidInput(
            "non-finite r-RESPA state".into(),
        ));
    }
    Ok(())
}
