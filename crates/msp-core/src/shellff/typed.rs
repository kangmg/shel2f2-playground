//! Universal, type-indexed parameter table and the model construction from it.
//!
//! Parameters are looked up by the atom types of [`super::typing`] (intermolecular terms and
//! the type electronegativity `chi`) and by type tuples (intramolecular scales and torsion
//! terms, with the generic rules of [`super::intra`] as the fallback). The reference charges of
//! a model are its own isolated-fragment charges at the reference geometry, so a molecule that
//! no fit has seen works through its types alone. The element-level table of
//! [`super::provisional`] stays the default; this module is used only on request.
//! `services/microsolv/microsolv/shellff.py` mirrors it (`typed_system_with_bonds`,
//! `apply_intra_table`).

use std::collections::HashMap;

use super::intra::{IntraParams, TorsionTerm};
use super::params::{Bond, ShellOptions, ShellSystem, ShellffError};
use super::provisional::{
    self, detect_bonds, normalise_bonds, self_repulsion, ParameterTable, ProvisionalSystem,
    TypeParams,
};
use super::reference::{invert_chi, isolated_reference};
use super::typing::{self, ATOM_TYPES};
use super::units::ANGSTROM_TO_BOHR;

/// Seed of the type electronegativities: hartree per Pauling unit about [`CHI_SEED_ORIGIN`].
pub const CHI_SEED_SLOPE: f64 = 0.75;
pub const CHI_SEED_ORIGIN: f64 = 2.5;

/// Scales and extra Fourier terms of the torsions about one bond type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorsionTypeParams {
    /// Multiplies the barrier of the generic rule.
    pub scale: f64,
    /// Signed amplitudes (hartree) of the added terms `v_n / 2 (1 + cos n phi)`, n = 1, 2, 3,
    /// shared evenly by the torsions about the bond.
    pub v: [f64; 3],
}

impl Default for TorsionTypeParams {
    fn default() -> Self {
        Self {
            scale: 1.0,
            v: [0.0; 3],
        }
    }
}

/// Scales of one bond type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondTypeParams {
    /// Multiplies the force constant of the generic rule.
    pub k_scale: f64,
    /// Multiplies the global bond softness.
    pub sigma_scale: f64,
}

impl Default for BondTypeParams {
    fn default() -> Self {
        Self {
            k_scale: 1.0,
            sigma_scale: 1.0,
        }
    }
}

/// The universal table: one row per atom type and sparse maps of type tuples.
#[derive(Clone, Debug, PartialEq)]
pub struct TypedTable {
    /// `(parameters, chi)` in the order of [`ATOM_TYPES`].
    types: Vec<(TypeParams, f64)>,
    pub bond_sigma: f64,
    pub ct_gap: f64,
    /// Key: [`typing::bond_key`].
    pub bond_types: HashMap<String, BondTypeParams>,
    /// Key: [`typing::angle_key`]; value: scale of the generic force constant.
    pub angle_types: HashMap<String, f64>,
    /// Key: [`typing::torsion_key`].
    pub torsion_types: HashMap<String, TorsionTypeParams>,
    /// Key: the centre type; value: scale of the generic out-of-plane force constant.
    pub improper_types: HashMap<String, f64>,
}

/// Name of the element-level provisional row a type starts from.
fn provisional_parent(name: &'static str, z: i32) -> &'static str {
    if matches!(name, "F-" | "Cl-" | "Br-" | "Li+" | "Na+" | "K+") {
        return name;
    }
    match z {
        1 => "H",
        5 => "B",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        15 => "P",
        16 => "S",
        17 => "Cl",
        35 => "Br",
        _ => name,
    }
}

impl Default for TypedTable {
    fn default() -> Self {
        Self::provisional()
    }
}

impl TypedTable {
    /// The UNFITTED table every fit starts from: each type inherits the provisional row of
    /// its element, `chi` is seeded from the Pauling scale, no type-tuple entries.
    pub fn provisional() -> Self {
        let legacy = ParameterTable::provisional();
        let types = ATOM_TYPES
            .iter()
            .map(|&(name, z, class)| {
                let mut row = *legacy
                    .get(provisional_parent(name, z))
                    .expect("every type has a provisional parent row");
                row.ct_c = if class != 0 {
                    provisional::CT_AMPLITUDE
                } else {
                    0.0
                };
                let pauling = provisional::element_table()
                    .into_iter()
                    .find(|e| e.0 == z)
                    .expect("supported element")
                    .2;
                (row, CHI_SEED_SLOPE * (pauling - CHI_SEED_ORIGIN))
            })
            .collect();
        Self {
            types,
            bond_sigma: legacy.bond_sigma,
            ct_gap: legacy.ct_gap,
            bond_types: HashMap::new(),
            angle_types: HashMap::new(),
            torsion_types: HashMap::new(),
            improper_types: HashMap::new(),
        }
    }

    /// Parameters and `chi` of the atom type `name`.
    pub fn get(&self, name: &str) -> Option<&(TypeParams, f64)> {
        typing::type_index(name).map(|k| &self.types[k])
    }

    /// Replace the parameters and `chi` of the atom type `name`.
    pub fn set_type(
        &mut self,
        name: &str,
        params: TypeParams,
        chi: f64,
    ) -> Result<(), ShellffError> {
        let k = typing::type_index(name)
            .ok_or_else(|| ShellffError::InvalidInput(format!("unknown atom type {name:?}")))?;
        self.types[k] = (params, chi);
        Ok(())
    }

    /// `(name, parameters, chi)` of every atom type.
    pub fn types(&self) -> impl Iterator<Item = (&'static str, &TypeParams, f64)> {
        ATOM_TYPES
            .iter()
            .zip(self.types.iter())
            .map(|(t, (p, chi))| (t.0, p, *chi))
    }

    /// Check finiteness and the ranges the functional relies on.
    pub fn validate(&self) -> Result<(), ShellffError> {
        let bad = |msg: String| Err(ShellffError::InvalidInput(msg));
        for (name, t, chi) in self.types() {
            if t.to_row().iter().any(|x| !x.is_finite()) || !chi.is_finite() {
                return bad(format!("atom type {name}: non-finite parameter"));
            }
            if !(t.z_val > 0.0 && t.slater_a > 0.0 && t.alpha > 0.0) {
                return bad(format!(
                    "atom type {name}: z_val, slater_a and alpha must be > 0"
                ));
            }
            if t.eta_extra < 0.0 || t.rep_k < 0.0 || t.c6 < 0.0 || t.sqrt_q < 0.0 || t.ct_c < 0.0 {
                return bad(format!(
                    "atom type {name}: eta_extra, rep_k, c6, sqrt_q and ct_c must be >= 0"
                ));
            }
        }
        if !(self.bond_sigma > 0.0 && self.bond_sigma.is_finite()) {
            return bad("bond_sigma must be finite and > 0".into());
        }
        if !self.ct_gap.is_finite() {
            return bad("ct_gap must be finite".into());
        }
        for (key, b) in &self.bond_types {
            if !(b.k_scale > 0.0 && b.k_scale.is_finite())
                || !(b.sigma_scale > 0.0 && b.sigma_scale.is_finite())
            {
                return bad(format!("bond type {key}: scales must be finite and > 0"));
            }
        }
        for (what, map) in [
            ("angle", &self.angle_types),
            ("improper", &self.improper_types),
        ] {
            for (key, s) in map {
                if !(*s >= 0.0 && s.is_finite()) {
                    return bad(format!("{what} type {key}: scale must be finite and >= 0"));
                }
            }
        }
        for (key, t) in &self.torsion_types {
            if !(t.scale >= 0.0 && t.scale.is_finite()) || t.v.iter().any(|x| !x.is_finite()) {
                return bad(format!(
                    "torsion type {key}: scale >= 0 and finite terms needed"
                ));
            }
        }
        Ok(())
    }
}

/// A system built from a typed table, with its atom types.
#[derive(Clone, Debug)]
pub struct TypedSystem {
    pub built: ProvisionalSystem,
    pub atom_types: Vec<&'static str>,
}

/// Build a [`ShellSystem`] from a [`TypedTable`]. Without `ref_charges` the reference charges
/// are the charges of every isolated fragment at the reference geometry with the type
/// electronegativities; `chi` and `v0` are stored in the per-fragment zero-mean gauge, as for
/// the element-level table.
#[allow(clippy::too_many_arguments)]
pub fn system_with_typed_table(
    z: &[i32],
    ref_pos_ang: &[[f64; 3]],
    fragment_ids: &[u32],
    formal_charges: &[f64],
    ref_charges: Option<&[f64]>,
    bonds: Option<&[(usize, usize)]>,
    opts: &ShellOptions,
    table: &TypedTable,
) -> Result<TypedSystem, ShellffError> {
    table.validate()?;
    let n = z.len();
    if ref_pos_ang.len() != n || fragment_ids.len() != n || formal_charges.len() != n {
        return Err(ShellffError::InvalidInput(format!(
            "pos, fragment_ids and formal_charges must have length {n}"
        )));
    }
    if ref_charges.is_some_and(|q| q.len() != n) {
        return Err(ShellffError::InvalidInput(format!(
            "ref_charges must have length {n}"
        )));
    }
    if ref_pos_ang.iter().flatten().any(|x| !x.is_finite())
        || formal_charges.iter().any(|x| !x.is_finite())
        || ref_charges.is_some_and(|q| q.iter().any(|x| !x.is_finite()))
    {
        return Err(ShellffError::InvalidInput(
            "reference positions and charges must be finite".into(),
        ));
    }
    for &zi in z {
        provisional::covalent_radius(zi)?;
    }
    let bonds = match bonds {
        Some(list) => normalise_bonds(n, fragment_ids, list)?,
        None => detect_bonds(z, ref_pos_ang, fragment_ids)?,
    };
    let atom_types = typing::atom_types(z, &bonds, Some(formal_charges))?;
    let ct_class: Vec<i8> = atom_types.iter().map(|t| typing::ct_class(t)).collect();
    let mut sys = ShellSystem {
        frag: fragment_ids.to_vec(),
        q_formal: formal_charges.to_vec(),
        ct_delta: ct_class
            .iter()
            .map(|&c| 0.5 * table.ct_gap * f64::from(c))
            .collect(),
        ct_class,
        bonds: bonds
            .iter()
            .map(|&(i, j)| Bond {
                i,
                j,
                sigma: table.bond_sigma
                    * table
                        .bond_types
                        .get(&typing::bond_key(atom_types[i], atom_types[j]))
                        .map_or(1.0, |b| b.sigma_scale),
            })
            .collect(),
        v0: vec![0.0; n],
        ..ShellSystem::default()
    };
    for (i, name) in atom_types.iter().enumerate() {
        let (t, chi) = table.get(name).expect("typing returns known type names");
        sys.ct_c
            .push(if sys.ct_class[i] == 0 { 0.0 } else { t.ct_c });
        sys.z_val.push(t.z_val);
        sys.slater_a.push(t.slater_a);
        sys.eta
            .push(self_repulsion(opts.kernel, t.slater_a) + t.eta_extra);
        sys.alpha.push(t.alpha);
        sys.rep_k.push(t.rep_k);
        sys.c6.push(t.c6);
        sys.sqrt_q.push(t.sqrt_q);
        sys.chi.push(*chi);
    }
    let ref_pos: Vec<[f64; 3]> = ref_pos_ang
        .iter()
        .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
        .collect();
    let mut q0 = match ref_charges {
        Some(q) => q.to_vec(),
        None => {
            sys.validate(opts)?;
            isolated_reference(&sys, &ref_pos, opts)?.charges
        }
    };
    invert_chi(&mut sys, &ref_pos, &q0, opts)?;
    for atoms in sys.fragment_atoms() {
        let excess: f64 = atoms.iter().map(|&a| sys.q_formal[a] - q0[a]).sum();
        for &a in &atoms {
            q0[a] += excess / atoms.len() as f64;
        }
    }
    sys.validate(opts)?;
    Ok(TypedSystem {
        built: ProvisionalSystem {
            system: sys,
            bonds,
            ref_charges: q0,
        },
        atom_types,
    })
}

/// Apply the type-tuple entries of `table` to the generic intramolecular terms.
pub fn apply_intra_table(params: &mut IntraParams, types: &[&str], table: &TypedTable) {
    for b in &mut params.bonds {
        if let Some(t) = table
            .bond_types
            .get(&typing::bond_key(types[b.i], types[b.j]))
        {
            b.k *= t.k_scale;
        }
    }
    for a in &mut params.angles {
        if let Some(s) = table
            .angle_types
            .get(&typing::angle_key(types[a.i], types[a.j], types[a.k]))
        {
            a.k_theta *= s;
        }
    }
    let mut count: HashMap<(usize, usize), usize> = HashMap::new();
    for t in &params.torsions {
        *count.entry((t.j, t.k)).or_insert(0) += 1;
    }
    let mut extra = Vec::new();
    for t in &mut params.torsions {
        let Some(entry) = table
            .torsion_types
            .get(&typing::torsion_key(types[t.j], types[t.k]))
        else {
            continue;
        };
        t.v *= entry.scale;
        for (order, &v) in entry.v.iter().enumerate() {
            if v != 0.0 {
                extra.push(TorsionTerm {
                    i: t.i,
                    j: t.j,
                    k: t.k,
                    l: t.l,
                    n: order as u32 + 1,
                    v: v / count[&(t.j, t.k)] as f64,
                    sign: 1.0,
                });
            }
        }
    }
    params.torsions.extend(extra);
    for t in &mut params.impropers {
        if let Some(s) = table.improper_types.get(types[t.centre]) {
            t.k *= s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shellff::{IntraOptions, ShellOptions, ShellffModel};

    fn water_dimer() -> (Vec<i32>, Vec<[f64; 3]>, Vec<u32>) {
        let z = vec![8, 1, 1, 8, 1, 1];
        let pos = vec![
            [0.0, 0.0, 0.0],
            [0.9572, 0.0, 0.0],
            [-0.24, 0.9266, 0.0],
            [2.9, 0.1, 0.0],
            [3.4, 0.6, 0.75],
            [3.4, 0.6, -0.75],
        ];
        (z, pos, vec![0, 0, 0, 1, 1, 1])
    }

    #[test]
    fn typed_model_is_neutral_per_fragment_and_forces_match_fd() {
        let (z, pos, frag) = water_dimer();
        let table = TypedTable::provisional();
        table.validate().unwrap();
        let model = ShellffModel::build_with_typed_table(
            &z,
            &pos[..],
            &frag,
            &[0.0; 6],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        assert_eq!(
            model.atom_types.as_deref().unwrap()[..3],
            ["Ow", "Hw", "Hw"]
        );
        let q0 = &model.ref_charges;
        assert!((q0[0] + q0[1] + q0[2]).abs() < 1e-10 && q0[0] < -0.3);
        let mut moved = pos.clone();
        moved[3][0] -= 0.15;
        moved[1][1] += 0.05;
        let base = model.eval(&moved).unwrap();
        let h = 1e-4;
        for (atom, axis) in [(0usize, 0usize), (1, 1), (4, 2)] {
            let mut p = moved.clone();
            p[atom][axis] += h;
            let ep = model.eval(&p).unwrap().energy_ev;
            p[atom][axis] -= 2.0 * h;
            let em = model.eval(&p).unwrap().energy_ev;
            let fd = -(ep - em) / (2.0 * h);
            assert!(
                (fd - base.forces[atom][axis]).abs() < 1e-6,
                "{fd} vs {}",
                base.forces[atom][axis]
            );
        }
    }

    #[test]
    fn intra_table_scales_generic_terms() {
        let (z, pos, frag) = water_dimer();
        let build = |table: &TypedTable| {
            ShellffModel::build_with_typed_table(
                &z,
                &pos[..],
                &frag,
                &[0.0; 6],
                None,
                None,
                ShellOptions::default(),
                Some(IntraOptions::default()),
                table,
            )
            .unwrap()
        };
        let base = build(&TypedTable::provisional());
        let mut table = TypedTable::provisional();
        table.bond_types.insert(
            typing::bond_key("Ow", "Hw"),
            BondTypeParams {
                k_scale: 2.0,
                sigma_scale: 1.0,
            },
        );
        table
            .angle_types
            .insert(typing::angle_key("Hw", "Ow", "Hw"), 0.5);
        let scaled = build(&table);
        let (a, b) = (base.intra.as_ref().unwrap(), scaled.intra.as_ref().unwrap());
        assert!((b.bonds[0].k / a.bonds[0].k - 2.0).abs() < 1e-12);
        assert!((b.angles[0].k_theta / a.angles[0].k_theta - 0.5).abs() < 1e-12);
    }
}
