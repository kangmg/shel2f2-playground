//! Thin layer over [`ShellffModel`]: construction from a released table with the harness
//! defaults, energy/forces for the optimiser, total dipole and isolated-fragment charges.

use crate::optimize::Eval;
use crate::shellff::units::ANGSTROM_TO_BOHR;
use crate::shellff::{reference, GraphReference, IntraOptions, ShellffModel, ShellffResult};
use crate::table_json::LoadedTable;

/// Model with the released table and the harness defaults of `microsolv_core.ShellffModel`
/// (intramolecular terms on, scale14_nb = scale14_es = 0.5, Slater kernel, solver "auto",
/// r_on = 3.0 A, r_off = 4.5 A, pcg_tol = 1e-10, CT and dipoles on). Topology, atom types,
/// electronegativities and intramolecular parameters are fixed at `ref_pos`.
pub fn build_model(
    table: &LoadedTable,
    z: &[i32],
    ref_pos: &[[f64; 3]],
    fragment_ids: &[u32],
    formal_charges: &[f64],
) -> Result<ShellffModel, String> {
    build_model_with_graph(table, z, ref_pos, fragment_ids, formal_charges, None)
}

/// [`build_model`] with an optional [`GraphReference`] supplying conformer-invariant equilibrium
/// bond lengths and angles for unseen fragments.
pub fn build_model_with_graph(
    table: &LoadedTable,
    z: &[i32],
    ref_pos: &[[f64; 3]],
    fragment_ids: &[u32],
    formal_charges: &[f64],
    graph: Option<&GraphReference>,
) -> Result<ShellffModel, String> {
    build_model_with_overlay(table, z, ref_pos, fragment_ids, formal_charges, graph, None)
}

/// [`build_model_with_graph`] with optional per-atom solid overlay type names (`None` keeps the
/// built-in molecular ShellFF type for that atom).
pub fn build_model_with_overlay(
    table: &LoadedTable,
    z: &[i32],
    ref_pos: &[[f64; 3]],
    fragment_ids: &[u32],
    formal_charges: &[f64],
    graph: Option<&GraphReference>,
    atom_solid_types: Option<&[Option<String>]>,
) -> Result<ShellffModel, String> {
    let n = z.len();
    if ref_pos.len() != n || fragment_ids.len() != n || formal_charges.len() != n {
        return Err(format!(
            "pos, fragment_ids and formal_charges must have length {n}"
        ));
    }
    if ref_pos.iter().flatten().any(|x| !x.is_finite()) {
        return Err("positions must be finite".into());
    }
    ShellffModel::build_with_typed_table_overlay(
        z,
        ref_pos,
        fragment_ids,
        formal_charges,
        None,
        None,
        table.options(),
        Some(IntraOptions::default()),
        &table.table,
        graph,
        table.solid_overlay.as_ref(),
        atom_solid_types,
    )
    .map_err(|e| e.to_string())
}

/// Energy (eV) and forces (eV/A) for the optimiser.
pub fn energy_forces(model: &ShellffModel, pos: &[[f64; 3]]) -> Result<Eval, String> {
    let r = model.eval(pos).map_err(|e| e.to_string())?;
    Ok(Eval {
        energy: r.energy_ev,
        forces: r.forces,
    })
}

/// Total dipole `sum q_i r_i + sum mu_i` (e A) of an evaluation at `pos` (A).
pub fn total_dipole(r: &ShellffResult, pos: &[[f64; 3]]) -> [f64; 3] {
    let mut d = [0.0; 3];
    for ((q, p), mu) in r.charges.iter().zip(pos).zip(&r.dipoles) {
        for k in 0..3 {
            d[k] += q * p[k] + mu[k];
        }
    }
    d
}

/// Charges of every fragment equilibrated on its own at `pos` (A): the isolated-fragment
/// reference of the interaction energy.
pub fn isolated_charges(model: &ShellffModel, pos: &[[f64; 3]]) -> Result<Vec<f64>, String> {
    let bohr: Vec<[f64; 3]> = pos.iter().map(|p| p.map(|x| x * ANGSTROM_TO_BOHR)).collect();
    reference::isolated_reference(&model.system, &bohr, &model.options)
        .map(|r| r.charges)
        .map_err(|e| e.to_string())
}
