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

use super::gnn::{GraphResiduals, NeuralParamModel};
use super::graphref::{GraphReference, RefGeom};
use super::intra::{
    IntraParams, StretchBendTerm, TorsionTerm, UreyBradleyTerm, ANGLE_ANHARM_GAMMA,
    INTER_HB_ION_AMP, INTER_HB_SOFT_K2, INTRA_HB_AMP, LINEAR_ANGLE, UB_ANHARM_GAMMA,
};
use super::params::{AngleFlux, Bond, ShellOptions, ShellSystem, ShellffError};
use super::provisional::{
    self, detect_bonds, normalise_bonds, self_repulsion, ParameterTable, ProvisionalSystem,
    TypeParams,
};
use super::reference::{gauge_fix_reference_geom, invert_chi_geom};
use super::topology::neighbour_lists;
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
    /// Signed amplitudes (hartree) of the added terms `v_n / 2 (1 + cos n phi)`, n = 1, 2, 3.
    pub v: [f64; 3],
    /// Signed amplitude (hartree) of the added 4-fold term `v4 / 2 (1 + cos 4 phi)`.
    pub v4: f64,
    /// Signed amplitude (hartree) of the added 6-fold term `v6 / 2 (1 + cos 6 phi)`,
    /// shared evenly by the torsions about the bond.
    pub v6: f64,
}

impl Default for TorsionTypeParams {
    fn default() -> Self {
        Self {
            scale: 1.0,
            v: [0.0; 3],
            v4: 0.0,
            v6: 0.0,
        }
    }
}

/// Scales and charge-flux parameter of one bond type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondTypeParams {
    /// Multiplies the force constant of the generic rule.
    pub k_scale: f64,
    /// Multiplies the global bond softness.
    pub sigma_scale: f64,
    /// Multiplies the Morse well depth of the generic rule.
    pub de_scale: f64,
    /// Signed bond-stretch charge-flux derivative `d Delta_b / d r` at `r = r0` (hartree/bohr)
    /// oriented from the alphabetically second type toward the first (`A <= B`).
    pub flux: f64,
}

impl Default for BondTypeParams {
    fn default() -> Self {
        Self {
            k_scale: 1.0,
            sigma_scale: 1.0,
            de_scale: 1.0,
            flux: 0.0,
        }
    }
}

/// Angle scale, Urey-Bradley 1-3 spring, stretch-bend coupling, angle charge-flux, and cross-bond
/// (geminal) charge-flux of one angle type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleTypeParams {
    /// Multiplies the generic angle force constant.
    pub k_scale: f64,
    /// Urey-Bradley 1-3 harmonic spring constant (hartree/bohr^2, >= 0).
    pub ub_k: f64,
    /// Symmetric Class-II stretch-bend coupling constant (hartree / (bohr * rad)).
    pub sb_k: f64,
    /// Symmetric AMOEBA+CF angle-bend charge-flux derivative (hartree / rad).
    pub flux: f64,
    /// Geminal cross-bond stretch charge-flux derivative (hartree / bohr).
    pub bb_flux: f64,
}

impl Default for AngleTypeParams {
    fn default() -> Self {
        Self {
            k_scale: 1.0,
            ub_k: 0.0,
            sb_k: 0.0,
            flux: 0.0,
            bb_flux: 0.0,
        }
    }
}

/// Out-of-plane scale and decoupled saturating wagging constant of one centre atom type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImproperTypeParams {
    /// Multiplies the generic out-of-plane force constant.
    pub k_scale: f64,
    /// Signed amplitude (hartree) of `1/2 wag_k s0^2 tanh^2(s/s0)`.
    pub wag_k: f64,
}

impl Default for ImproperTypeParams {
    fn default() -> Self {
        Self {
            k_scale: 1.0,
            wag_k: 0.0,
        }
    }
}

/// The universal table: one row per atom type and sparse maps of type tuples.
#[derive(Clone, Debug, PartialEq)]
pub struct TypedTable {
    /// Typing scheme version (`"shellff-typing-3"`, `"shellff-typing-2"`, or legacy `"shellff-typing-1"`).
    pub typing_version: String,
    /// `(parameters, chi)` in the order of [`ATOM_TYPES`].
    types: Vec<(TypeParams, f64)>,
    pub bond_sigma: f64,
    pub ct_gap: f64,
    /// Fitted global H-bond parameters (`None` uses the typing-version default).
    pub intra_hb_amp: Option<f64>,
    pub hb_soft_k2: Option<f64>,
    pub hb_ion_amp: Option<f64>,
    /// Optional amortized run-once 2D-Graph-MPNN continuous parameterizer (`NA-ShellFF`, v3).
    pub neural_param: Option<NeuralParamModel>,
    /// Key: [`typing::bond_key`].
    pub bond_types: HashMap<String, BondTypeParams>,
    /// Key: [`typing::angle_key`].
    pub angle_types: HashMap<String, AngleTypeParams>,
    /// Key: [`typing::torsion_key_at`] (or legacy [`typing::torsion_key`]).
    pub torsion_types: HashMap<String, TorsionTypeParams>,
    /// Key: the centre type.
    pub improper_types: HashMap<String, ImproperTypeParams>,
}

/// Name of the element-level provisional row a type starts from.
fn provisional_parent(name: &'static str, z: i32) -> &'static str {
    if matches!(
        name,
        "F-" | "Cl-" | "Br-" | "I-" | "Li+" | "Na+" | "K+" | "Rb+" | "Cs+" | "Mg2+" | "Ca2+" | "Zn2+"
    ) {
        return name;
    }
    match z {
        1 => "H",
        5 => "B",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        14 => "Si",
        15 => "P",
        16 => "S",
        17 => "Cl",
        34 => "Se",
        35 => "Br",
        53 => "I",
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
            typing_version: typing::TYPING_VERSION.to_string(),
            types,
            bond_sigma: legacy.bond_sigma,
            ct_gap: legacy.ct_gap,
            intra_hb_amp: None,
            hb_soft_k2: None,
            hb_ion_amp: None,
            neural_param: None,
            bond_types: HashMap::new(),
            angle_types: HashMap::new(),
            torsion_types: HashMap::new(),
            improper_types: HashMap::new(),
        }
    }

    /// The UNFITTED `shellff-typing-3` provisional table (v3 physics enabled, zero multipoles).
    pub fn provisional_v3() -> Self {
        let mut t = Self::provisional();
        t.typing_version = typing::TYPING_VERSION_V3.to_string();
        t.intra_hb_amp = Some(0.0);
        t.hb_soft_k2 = Some(INTER_HB_SOFT_K2);
        t.hb_ion_amp = Some(INTER_HB_ION_AMP);
        t
    }

    /// The UNFITTED `shellff-typing-4` provisional table (v3 physics + full periodic table `Z = 1..=86`).
    pub fn provisional_v4() -> Self {
        let mut t = Self::provisional_v3();
        t.typing_version = typing::TYPING_VERSION_V4.to_string();
        t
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
            if t.to_row().iter().any(|x| !x.is_finite())
                || !chi.is_finite()
                || !t.mu_par.is_finite()
                || !t.q_zz.is_finite()
                || !t.q_oo.is_finite()
                || !t.sigma_c.is_finite()
            {
                return bad(format!("atom type {name}: non-finite parameter"));
            }
            if !(t.z_val > 0.0 && t.slater_a > 0.0 && t.alpha > 0.0) {
                return bad(format!(
                    "atom type {name}: z_val, slater_a and alpha must be > 0"
                ));
            }
            if t.eta_extra < 0.0
                || t.rep_k < 0.0
                || t.c6 < 0.0
                || t.sqrt_q < 0.0
                || t.ct_c < 0.0
                || t.sigma_c < 0.0
            {
                return bad(format!(
                    "atom type {name}: eta_extra, rep_k, c6, sqrt_q, ct_c and sigma_c must be >= 0"
                ));
            }
        }
        for (gname, gval) in [
            ("intra_hb_amp", self.intra_hb_amp),
            ("hb_soft_k2", self.hb_soft_k2),
            ("hb_ion_amp", self.hb_ion_amp),
        ] {
            if let Some(v) = gval {
                if !v.is_finite() || v < 0.0 {
                    return bad(format!("{gname} must be finite and >= 0"));
                }
            }
        }
        if let Some(gnn) = &self.neural_param {
            gnn.validate()?;
        }
        if !(self.bond_sigma > 0.0 && self.bond_sigma.is_finite()) {
            return bad("bond_sigma must be finite and > 0".into());
        }
        if !self.ct_gap.is_finite() {
            return bad("ct_gap must be finite".into());
        }
        for (key, b) in &self.bond_types {
            if !(b.k_scale > 0.0
                && b.k_scale.is_finite()
                && b.sigma_scale > 0.0
                && b.sigma_scale.is_finite()
                && b.de_scale > 0.0
                && b.de_scale.is_finite()
                && b.flux.is_finite())
            {
                return bad(format!(
                    "bond type {key}: scales must be finite and > 0, flux must be finite"
                ));
            }
        }
        for (key, a) in &self.angle_types {
            if !(a.k_scale >= 0.0
                && a.k_scale.is_finite()
                && a.ub_k.is_finite()
                && a.sb_k.is_finite()
                && a.flux.is_finite()
                && a.bb_flux.is_finite())
            {
                return bad(format!(
                    "angle type {key}: k_scale >= 0 and finite ub_k, sb_k, flux, bb_flux needed"
                ));
            }
        }
        for (key, imp) in &self.improper_types {
            if !(imp.k_scale >= 0.0 && imp.k_scale.is_finite() && imp.wag_k.is_finite()) {
                return bad(format!(
                    "improper type {key}: k_scale >= 0 and finite wag_k needed"
                ));
            }
        }
        if !typing::is_supported_typing_version(&self.typing_version) {
            return bad(format!(
                "unsupported typing_version {:?} (expected {:?})",
                self.typing_version,
                typing::TYPING_VERSION
            ));
        }
        for (key, t) in &self.torsion_types {
            let finite_terms =
                t.v.iter().all(|x| x.is_finite()) && t.v4.is_finite() && t.v6.is_finite();
            if !(t.scale >= 0.0 && t.scale.is_finite() && finite_terms) {
                return bad(format!(
                    "torsion type {key}: scale >= 0 and finite terms needed"
                ));
            }
        }
        Ok(())
    }
}

/// A system built from a typed table, with its atom types and optional cached GNN residuals.
#[derive(Clone, Debug)]
pub struct TypedSystem {
    pub built: ProvisionalSystem,
    pub atom_types: Vec<&'static str>,
    /// Reference geometry the intramolecular terms are built from.
    pub geom: RefGeom,
    /// Run-once 2D-Graph-MPNN residuals cached during `setup()` (if `table.neural_param` is set).
    pub gnn_residuals: Option<GraphResiduals>,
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
    graph: Option<&GraphReference>,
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
    let ref_pos: Vec<[f64; 3]> = ref_pos_ang
        .iter()
        .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
        .collect();
    let geom = RefGeom::new(&ref_pos, fragment_ids, &bonds, graph)?;
    let v2_physics = typing::is_v2_or_newer(&table.typing_version);
    let v3_physics = typing::is_v3_physics(&table.typing_version);
    let gnn_res = if v3_physics {
        table
            .neural_param
            .as_ref()
            .map(|gnn| gnn.predict(z, &bonds, formal_charges, &atom_types))
    } else {
        None
    };
    let neigh = neighbour_lists(n, &bonds);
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
            .enumerate()
            .map(|(b_idx, &(i, j))| {
                let (ti, tj) = (atom_types[i], atom_types[j]);
                let bt = table
                    .bond_types
                    .get(&typing::bond_key(ti, tj))
                    .copied()
                    .unwrap_or_default();
                let r0 = geom.bond_length(i, j);
                let mut flux = if ti == tj {
                    0.0
                } else if ti < tj {
                    bt.flux
                } else {
                    -bt.flux
                };
                let mut sigma = table.bond_sigma * bt.sigma_scale;
                let gnn_bond_on = !matches!(ti, "Ow" | "Hw") && !matches!(tj, "Ow" | "Hw");
                if gnn_bond_on {
                    if let Some(ref res) = gnn_res {
                        sigma *= res.bond[b_idx][1].exp();
                        flux += res.bond[b_idx][2];
                    }
                }
                Bond {
                    i,
                    j,
                    sigma,
                    flux,
                    r0,
                }
            })
            .collect(),
        v0: vec![0.0; n],
        v3_physics,
        intra_pen_14: if v3_physics { 0.5 } else { 0.0 },
        ..ShellSystem::default()
    };
    for (i, name) in atom_types.iter().enumerate() {
        let (t, chi) = table.get(name).expect("typing returns known type names");
        // Water (`Ow`, `Hw`) and monatomic ions (`deg == 0`) have fixed invariant 2D graphs with
        // dedicated base-table atom types; keep them governed purely by the bounded base table.
        let gnn_atom_on = !neigh[i].is_empty() && !matches!(*name, "Ow" | "Hw");
        let g = if gnn_atom_on {
            gnn_res.as_ref().map(|r| r.atom[i])
        } else {
            None
        };
        let a = t.slater_a * g.map_or(1.0, |v| v[1].exp());
        let eta_ex = t.eta_extra * g.map_or(1.0, |v| v[2].exp());
        let alpha = t.alpha * g.map_or(1.0, |v| v[3].exp());
        let rep_k = t.rep_k * g.map_or(1.0, |v| v[4].exp());
        let c6 = t.c6 * g.map_or(1.0, |v| v[5].exp());
        let ct_c = if sys.ct_class[i] == 0 {
            0.0
        } else {
            t.ct_c * g.map_or(1.0, |v| v[6].exp())
        };
        let chi_i = *chi + g.map_or(0.0, |v| v[0]);
        sys.ct_c.push(ct_c);
        sys.z_val.push(t.z_val);
        sys.slater_a.push(a);
        sys.eta.push(self_repulsion(opts.kernel, a) + eta_ex);
        sys.alpha.push(alpha);
        sys.rep_k.push(rep_k);
        sys.c6.push(c6);
        sys.sqrt_q.push(t.sqrt_q);
        sys.chi.push(chi_i);
        if v3_physics {
            let mu_p = t.mu_par + g.map_or(0.0, |v| v[7]);
            let qz = t.q_zz + g.map_or(0.0, |v| v[8]);
            let is_sig_hal = (matches!(*name, "Clc" | "Brc" | "Ic") && neigh[i].len() == 1)
                || (matches!(*name, "Se2" | "Se4" | "Te" | "As" | "Sb" | "Bi" | "Ge")
                    && !neigh[i].is_empty());
            let sc = if is_sig_hal {
                (t.sigma_c + g.map_or(0.0, |v| v[9])).max(0.0)
            } else {
                0.0
            };
            sys.mu_par.push(mu_p);
            sys.q_zz.push(qz);
            sys.q_oo.push(t.q_oo);
            sys.sigma_c.push(sc);
        }
    }
    if v3_physics {
        sys.rebuild_intra_near();
    }
    if v2_physics {
        sys.inter_hb_soft_k2 = table.hb_soft_k2.unwrap_or(INTER_HB_SOFT_K2);
        sys.inter_hb_ion_amp = table.hb_ion_amp.unwrap_or(INTER_HB_ION_AMP);
        for b in &sys.bonds {
            let (ti, tj) = (atom_types[b.i], atom_types[b.j]);
            if typing::type_z(tj) == Some(1) && typing::ct_class(tj) == 1 {
                sys.donor_bonds.push((b.i, b.j, b.r0));
            } else if typing::type_z(ti) == Some(1) && typing::ct_class(ti) == 1 {
                sys.donor_bonds.push((b.j, b.i, b.r0));
            }
        }
    }
    if v3_physics {
        for (i, name) in atom_types.iter().enumerate() {
            if sys.sigma_c[i] > 0.0 {
                if matches!(*name, "Clc" | "Brc" | "Ic") && neigh[i].len() == 1 {
                    sys.sigma_holes.push((neigh[i][0], i));
                } else if matches!(*name, "Se2" | "Se4" | "Te" | "As" | "Sb" | "Bi" | "Ge")
                    && !neigh[i].is_empty()
                {
                    for &nb in &neigh[i] {
                        sys.sigma_holes.push((nb, i));
                    }
                }
            }
        }
    }
    let mut bond_lookup: HashMap<(usize, usize), (usize, usize, usize)> = HashMap::new();
    for (b_idx, b) in sys.bonds.iter().enumerate() {
        let key = if b.i < b.j { (b.i, b.j) } else { (b.j, b.i) };
        bond_lookup.insert(key, (b_idx, b.i, b.j));
    }
    for (j, nb) in neigh.iter().enumerate() {
        for (x, &i) in nb.iter().enumerate() {
            for &k in &nb[x + 1..] {
                let theta0 = geom.angle(i, j, k);
                if let Some(entry) = table
                    .angle_types
                    .get(&typing::angle_key(atom_types[i], atom_types[j], atom_types[k]))
                {
                    let flux = if theta0 > LINEAR_ANGLE { 0.0 } else { entry.flux };
                    let bb_flux = entry.bb_flux;
                    if flux != 0.0 || bb_flux != 0.0 {
                        let kij = if i < j { (i, j) } else { (j, i) };
                        let kkj = if k < j { (k, j) } else { (j, k) };
                        let &(bij, bi0, _) = &bond_lookup[&kij];
                        let &(bkj, bk0, _) = &bond_lookup[&kkj];
                        sys.angle_fluxes.push(AngleFlux {
                            i,
                            j,
                            k,
                            bond_ij: bij,
                            sign_ij: if bi0 == i { 1.0 } else { -1.0 },
                            bond_kj: bkj,
                            sign_kj: if bk0 == k { 1.0 } else { -1.0 },
                            theta0,
                            flux,
                            bb_flux,
                        });
                    }
                }
            }
        }
    }
    let mut q0 = match ref_charges {
        Some(q) => {
            invert_chi_geom(&mut sys, &geom, q, opts)?;
            q.to_vec()
        }
        None => {
            sys.validate(opts)?;
            gauge_fix_reference_geom(&mut sys, &geom, opts)?
        }
    };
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
        geom,
        gnn_residuals: gnn_res,
    })
}

/// Apply the type-tuple entries of `table` (and optional run-once GNN bond/torsion residuals)
/// to the generic intramolecular terms.
pub fn apply_intra_table(
    params: &mut IntraParams,
    geom: &RefGeom,
    types: &[&str],
    table: &TypedTable,
) {
    apply_intra_table_with_gnn(params, geom, types, table, None);
}

pub fn apply_intra_table_with_gnn(
    params: &mut IntraParams,
    geom: &RefGeom,
    types: &[&str],
    table: &TypedTable,
    gnn_res: Option<&GraphResiduals>,
) {
    let mut bond_idx_map: HashMap<(usize, usize), usize> = HashMap::new();
    for (b_idx, b) in params.bonds.iter_mut().enumerate() {
        let bk = if b.i < b.j { (b.i, b.j) } else { (b.j, b.i) };
        bond_idx_map.insert(bk, b_idx);
        if let Some(t) = table
            .bond_types
            .get(&typing::bond_key(types[b.i], types[b.j]))
        {
            b.k *= t.k_scale;
            b.de *= t.de_scale;
        }
        if let Some(res) = gnn_res {
            let gnn_bond_on =
                !matches!(types[b.i], "Ow" | "Hw") && !matches!(types[b.j], "Ow" | "Hw");
            if gnn_bond_on {
                b.k *= res.bond[b_idx][0].exp();
            }
        }
    }
    for a in &mut params.angles {
        if let Some(entry) = table
            .angle_types
            .get(&typing::angle_key(types[a.i], types[a.j], types[a.k]))
        {
            a.k_theta *= entry.k_scale;
            if entry.ub_k != 0.0 {
                params.urey_bradley.push(UreyBradleyTerm {
                    i: a.i,
                    k: a.k,
                    r0: geom.distance13(a.i, a.j, a.k),
                    k_ub: entry.ub_k,
                });
            }
            if !a.linear && entry.sb_k != 0.0 {
                params.stretch_bend.push(StretchBendTerm {
                    i: a.i,
                    j: a.j,
                    k: a.k,
                    r_ij0: geom.bond_length(a.i, a.j),
                    r_kj0: geom.bond_length(a.k, a.j),
                    theta0: a.theta0,
                    k_sb: entry.sb_k,
                });
            }
        }
    }
    let v2_physics = typing::is_v2_or_newer(&table.typing_version);
    let v3_physics = typing::is_v3_physics(&table.typing_version);
    params.donor_bonds.clear();
    if v2_physics {
        params.angle_anharm = ANGLE_ANHARM_GAMMA;
        params.ub_anharm = UB_ANHARM_GAMMA;
        params.intra_hb_amp = table
            .intra_hb_amp
            .unwrap_or(if v3_physics { 0.0 } else { INTRA_HB_AMP });
        params.inter_hb_soft_k2 = table.hb_soft_k2.unwrap_or(INTER_HB_SOFT_K2);
        for b in &params.bonds {
            let (ti, tj) = (types[b.i], types[b.j]);
            if typing::type_z(tj) == Some(1) && typing::ct_class(tj) == 1 {
                params.donor_bonds.push((b.i, b.j, b.r0));
            } else if typing::type_z(ti) == Some(1) && typing::ct_class(ti) == 1 {
                params.donor_bonds.push((b.j, b.i, b.r0));
            }
        }
    } else {
        params.angle_anharm = 0.0;
        params.ub_anharm = 0.0;
        params.intra_hb_amp = 0.0;
        params.inter_hb_soft_k2 = 0.0;
    }
    let bond_pairs: Vec<(usize, usize)> = params.bonds.iter().map(|b| (b.i, b.j)).collect();
    let neigh = neighbour_lists(types.len(), &bond_pairs);
    let prio = |u: usize| (typing::type_z(types[u]).unwrap_or(0), neigh[u].len(), types[u]);

    let mut quads_by_bond: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    for t in &params.torsions {
        quads_by_bond.entry((t.j, t.k)).or_default().push((t.i, t.l));
    }
    type BondShareMeta<'a> = (usize, (i32, usize, &'a str), (i32, usize, &'a str), usize);
    let mut meta_by_bond: HashMap<(usize, usize), BondShareMeta<'_>> = HashMap::new();
    for (&bk, qs) in &quads_by_bond {
        let max_pi = qs.iter().map(|&(i, _)| prio(i)).max().unwrap();
        let max_pl = qs.iter().map(|&(_, l)| prio(l)).max().unwrap();
        let p_cnt = qs
            .iter()
            .filter(|&&(i, l)| prio(i) == max_pi && prio(l) == max_pl)
            .count();
        meta_by_bond.insert(bk, (qs.len(), max_pi, max_pl, p_cnt));
    }

    let mut extra = Vec::new();
    for t in &mut params.torsions {
        let entry_opt = if v2_physics {
            let tk = typing::torsion_key_at(&neigh, types, t.j, t.k);
            table
                .torsion_types
                .get(&tk)
                .or_else(|| table.torsion_types.get(&typing::torsion_key(types[t.j], types[t.k])))
        } else {
            table
                .torsion_types
                .get(&typing::torsion_key(types[t.j], types[t.k]))
        };
        let &(cnt, max_pi, max_pl, p_cnt) = &meta_by_bond[&(t.j, t.k)];
        let all_share = 1.0 / cnt as f64;
        let p_share = if !v2_physics || p_cnt == 0 {
            all_share
        } else if prio(t.i) == max_pi && prio(t.l) == max_pl {
            1.0 / p_cnt as f64
        } else {
            0.0
        };
        if let Some(entry) = entry_opt {
            t.v *= entry.scale;
            for (order, &v) in entry.v.iter().enumerate() {
                let n_ord = order as u32 + 1;
                let share = if n_ord <= 2 { p_share } else { all_share };
                if v != 0.0 && share != 0.0 {
                    extra.push(TorsionTerm {
                        i: t.i,
                        j: t.j,
                        k: t.k,
                        l: t.l,
                        n: n_ord,
                        v: v * share,
                        sign: 1.0,
                    });
                }
            }
            if entry.v4 != 0.0 && p_share != 0.0 {
                extra.push(TorsionTerm {
                    i: t.i,
                    j: t.j,
                    k: t.k,
                    l: t.l,
                    n: 4,
                    v: entry.v4 * p_share,
                    sign: 1.0,
                });
            }
            if entry.v6 != 0.0 && all_share != 0.0 {
                extra.push(TorsionTerm {
                    i: t.i,
                    j: t.j,
                    k: t.k,
                    l: t.l,
                    n: 6,
                    v: entry.v6 * all_share,
                    sign: 1.0,
                });
            }
        }
        // Run-once 2D-Graph-MPNN torsion residuals (v3); masked on saturated hydrocarbon
        // C3-C3 torsions (`C3/HC - C3 - C3 - C3/HC`) so aliphatic alkane conformers stay
        // governed by the physically bounded base-table `C3-C3` Fourier terms.
        let is_hydrocarbon_c3c3 = types[t.j] == "C3"
            && types[t.k] == "C3"
            && matches!(types[t.i], "C3" | "HC")
            && matches!(types[t.l], "C3" | "HC");
        if !is_hydrocarbon_c3c3 {
            if let (Some(gnn), Some(res)) = (table.neural_param.as_ref(), gnn_res) {
                let bk = if t.j < t.k { (t.j, t.k) } else { (t.k, t.j) };
                if let Some(&b_idx) = bond_idx_map.get(&bk) {
                    let dv = gnn.predict_torsion(res, t.i, t.j, t.k, t.l, &res.bond_feats[b_idx]);
                    for (c, &n_ord) in [1u32, 2, 3, 4].iter().enumerate() {
                        let share = if n_ord == 3 { all_share } else { p_share };
                        if dv[c] != 0.0 && share != 0.0 {
                            extra.push(TorsionTerm {
                                i: t.i,
                                j: t.j,
                                k: t.k,
                                l: t.l,
                                n: n_ord,
                                v: dv[c] * share,
                                sign: 1.0,
                            });
                        }
                    }
                }
            }
        }
    }
    params.torsions.extend(extra);
    for t in &mut params.impropers {
        if let Some(entry) = table.improper_types.get(types[t.centre]) {
            t.k *= entry.k_scale;
            t.wag_k = entry.wag_k;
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
                de_scale: 1.5,
                flux: 0.12,
            },
        );
        table.angle_types.insert(
            typing::angle_key("Hw", "Ow", "Hw"),
            AngleTypeParams {
                k_scale: 0.5,
                ub_k: 0.03,
                ..Default::default()
            },
        );
        let scaled = build(&table);
        let (a, b) = (base.intra.as_ref().unwrap(), scaled.intra.as_ref().unwrap());
        assert!((b.bonds[0].k / a.bonds[0].k - 2.0).abs() < 1e-12);
        assert!((b.bonds[0].de / a.bonds[0].de - 1.5).abs() < 1e-12);
        assert!((b.angles[0].k_theta / a.angles[0].k_theta - 0.5).abs() < 1e-12);
        assert_eq!(b.urey_bradley.len(), 2);
        assert_eq!(b.cf_exclusions.len(), 4);

        // Stationarity at reference geometry for a monomer with flux and Urey-Bradley active:
        let w_pos = &pos[..3];
        let mono = ShellffModel::build_with_typed_table(
            &[8, 1, 1],
            w_pos,
            &[0, 0, 0],
            &[0.0; 3],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let at_ref = mono.eval(w_pos).unwrap();
        assert!(at_ref.energy_ev.abs() < 1e-11);
        assert!(at_ref.forces.iter().flatten().all(|f| f.abs() < 1e-10));

        // Exact FD force match on a distorted dimer with flux + Urey-Bradley + de_scale active:
        let mut moved = pos.clone();
        moved[1][0] += 0.06;
        moved[2][1] -= 0.04;
        moved[3][0] -= 0.12;
        let out = scaled.eval(&moved).unwrap();
        let h = 1e-5;
        for atom in 0..6 {
            for axis in 0..3 {
                let mut p = moved.clone();
                p[atom][axis] += h;
                let ep = scaled.eval(&p).unwrap().energy_ev;
                p[atom][axis] -= 2.0 * h;
                let em = scaled.eval(&p).unwrap().energy_ev;
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (fd - out.forces[atom][axis]).abs() < 1e-7,
                    "atom {atom} axis {axis}: {fd} vs {}",
                    out.forces[atom][axis]
                );
            }
        }
    }

    #[test]
    fn charge_flux_and_wag_are_permutation_invariant_and_match_fd() {
        // Formamide: C(=O)NH2 (6 atoms: C, O, N, H_c, H_n1, H_n2).
        let z = vec![6, 8, 7, 1, 1, 1];
        let ref_pos = vec![
            [0.0000, 0.0000, 0.0000],
            [1.2150, 0.0000, 0.0000],
            [-0.7500, 1.1300, 0.0000],
            [-0.5800, -0.9400, 0.0000],
            [-1.7600, 1.0700, 0.0000],
            [-0.2900, 2.0300, 0.0000],
        ];
        let mut table = TypedTable::provisional();
        table.bond_types.insert(
            typing::bond_key("Cco", "Oco"),
            BondTypeParams {
                k_scale: 1.1,
                sigma_scale: 1.2,
                de_scale: 0.85,
                flux: -0.25,
            },
        );
        table.bond_types.insert(
            typing::bond_key("Cco", "Nam"),
            BondTypeParams {
                k_scale: 1.05,
                sigma_scale: 0.9,
                de_scale: 1.1,
                flux: 0.18,
            },
        );
        table.angle_types.insert(
            typing::angle_key("Nam", "Cco", "Oco"),
            AngleTypeParams {
                k_scale: 0.9,
                ub_k: 0.04,
                ..Default::default()
            },
        );
        table.improper_types.insert(
            "Nam".to_string(),
            ImproperTypeParams {
                k_scale: 0.2,
                wag_k: -0.035,
            },
        );
        let mut distorted = ref_pos.clone();
        distorted[1][0] += 0.05; // stretch C=O
        distorted[4][2] += 0.22; // wag NH2 out of plane
        distorted[5][2] += 0.18;

        let model_a = ShellffModel::build_with_typed_table(
            &z,
            &ref_pos,
            &[0; 6],
            &[0.0; 6],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let out_a = model_a.eval(&distorted).unwrap();

        // Reverse atom ordering completely so every bond flips `i < j` vs `ti < tj` and
        // improper neighbours permute cleanly:
        let perm = [5usize, 2, 4, 1, 0, 3];
        let z_b: Vec<i32> = perm.iter().map(|&k| z[k]).collect();
        let ref_b: Vec<[f64; 3]> = perm.iter().map(|&k| ref_pos[k]).collect();
        let dist_b: Vec<[f64; 3]> = perm.iter().map(|&k| distorted[k]).collect();
        let model_b = ShellffModel::build_with_typed_table(
            &z_b,
            &ref_b,
            &[0; 6],
            &[0.0; 6],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let out_b = model_b.eval(&dist_b).unwrap();
        assert!((out_a.energy_ev - out_b.energy_ev).abs() < 1e-11);
        for (slot, &orig) in perm.iter().enumerate() {
            assert!((out_a.charges[orig] - out_b.charges[slot]).abs() < 1e-12);
            for axis in 0..3 {
                assert!((out_a.forces[orig][axis] - out_b.forces[slot][axis]).abs() < 1e-10);
            }
        }
        // Check FD gradient on distorted formamide with wag_k < 0 and flux != 0:
        let h = 1e-4;
        for atom in 0..6 {
            for axis in 0..3 {
                let mut p = distorted.clone();
                p[atom][axis] += h;
                let ep = model_a.eval(&p).unwrap().energy_ev;
                p[atom][axis] -= 2.0 * h;
                let em = model_a.eval(&p).unwrap().energy_ev;
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (fd - out_a.forces[atom][axis]).abs() < 1e-6,
                    "atom {atom} axis {axis}: {fd} vs {}",
                    out_a.forces[atom][axis]
                );
            }
        }
    }

    #[test]
    fn angle_flux_stretch_bend_v6_and_b3_improper_match_fd_and_permute() {
        // 1) Trigonal planar BF3 gets an improper out-of-plane restoring force:
        let bf3_z = vec![5, 9, 9, 9];
        let bf3_ref = vec![
            [0.0, 0.0, 0.0],
            [1.316, 0.0, 0.0],
            [-0.658, 1.1397, 0.0],
            [-0.658, -1.1397, 0.0],
        ];
        let mut t_bf3 = TypedTable::provisional();
        t_bf3.improper_types.insert(
            "B3".to_string(),
            ImproperTypeParams {
                k_scale: 1.4,
                wag_k: 0.02,
            },
        );
        let m_bf3 = ShellffModel::build_with_typed_table(
            &bf3_z,
            &bf3_ref,
            &[0; 4],
            &[0.0; 4],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &t_bf3,
        )
        .unwrap();
        assert_eq!(m_bf3.intra.as_ref().unwrap().impropers.len(), 1);
        let mut bf3_oop = bf3_ref.clone();
        bf3_oop[0][2] += 0.08;
        let r_bf3 = m_bf3.eval(&bf3_oop).unwrap();
        assert!(r_bf3.terms.intra.improper > 1e-3);
        assert!(r_bf3.forces[0][2] < -0.1);

        // 2) Water dimer + formamide with angle.flux, angle.sb_k, and tors.v6:
        let z = vec![6, 8, 7, 1, 1, 1, 8, 1, 1];
        let ref_pos = vec![
            [0.0000, 0.0000, 0.0000],
            [1.2150, 0.0000, 0.0000],
            [-0.7500, 1.1300, 0.0000],
            [-0.5800, -0.9400, 0.0000],
            [-1.7600, 1.0700, 0.0000],
            [-0.2900, 2.0300, 0.0000],
            [40.000, 0.0000, 0.0000],
            [40.957, 0.0000, 0.0000],
            [39.760, 0.9270, 0.0000],
        ];
        let frag = vec![0, 0, 0, 0, 0, 0, 1, 1, 1];
        let mut table = TypedTable::provisional();
        table.angle_types.insert(
            typing::angle_key("Hw", "Ow", "Hw"),
            AngleTypeParams {
                k_scale: 1.3,
                ub_k: 0.0,
                sb_k: -0.025,
                flux: 0.14,
                bb_flux: -0.18,
            },
        );
        table.angle_types.insert(
            typing::angle_key("Nam", "Cco", "Oco"),
            AngleTypeParams {
                k_scale: 1.2,
                ub_k: 0.03,
                sb_k: 0.035,
                flux: -0.11,
                bb_flux: -0.16,
            },
        );
        table.torsion_types.insert(
            typing::torsion_key("Cco", "Nam"),
            TorsionTypeParams {
                scale: 1.1,
                v: [0.004, -0.006, 0.003],
                v4: 0.002,
                v6: 0.008,
            },
        );
        let model_a = ShellffModel::build_with_typed_table(
            &z,
            &ref_pos,
            &frag,
            &[0.0; 9],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        // Stationarity at reference geometry on an isolated water monomer with angle.flux + angle.sb_k:
        let mono_w = ShellffModel::build_with_typed_table(
            &[8, 1, 1],
            &ref_pos[6..],
            &[0, 0, 0],
            &[0.0; 3],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let at_ref = mono_w.eval(&ref_pos[6..]).unwrap();
        assert!(at_ref.energy_ev.abs() < 1e-11);
        assert!(at_ref.forces.iter().flatten().all(|f| f.abs() < 1e-10));

        let mut moved = ref_pos.clone();
        moved[6] = [2.95, 0.25, 0.10];
        moved[7] = [2.05, 0.12, 0.04];
        moved[8] = [3.35, 1.08, -0.20];
        moved[1][0] += 0.04;
        moved[2][1] -= 0.03;
        moved[4][2] += 0.19;
        let out_a = model_a.eval(&moved).unwrap();

        let perm = [8usize, 6, 7, 5, 2, 4, 1, 0, 3];
        let z_b: Vec<i32> = perm.iter().map(|&k| z[k]).collect();
        let frag_b: Vec<u32> = perm.iter().map(|&k| frag[k]).collect();
        let ref_b: Vec<[f64; 3]> = perm.iter().map(|&k| ref_pos[k]).collect();
        let mov_b: Vec<[f64; 3]> = perm.iter().map(|&k| moved[k]).collect();
        let model_b = ShellffModel::build_with_typed_table(
            &z_b,
            &ref_b,
            &frag_b,
            &[0.0; 9],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let out_b = model_b.eval(&mov_b).unwrap();
        assert!((out_a.energy_ev - out_b.energy_ev).abs() < 1e-11);
        for (slot, &orig) in perm.iter().enumerate() {
            assert!((out_a.charges[orig] - out_b.charges[slot]).abs() < 1e-12);
            for axis in 0..3 {
                assert!((out_a.forces[orig][axis] - out_b.forces[slot][axis]).abs() < 1e-10);
            }
        }
        let h = 1e-5;
        for atom in 0..9 {
            for axis in 0..3 {
                let mut p = moved.clone();
                p[atom][axis] += h;
                let ep = model_a.eval(&p).unwrap().energy_ev;
                p[atom][axis] -= 2.0 * h;
                let em = model_a.eval(&p).unwrap().energy_ev;
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (fd - out_a.forces[atom][axis]).abs() < 1e-6,
                    "atom {atom} axis {axis}: {fd} vs {}",
                    out_a.forces[atom][axis]
                );
            }
        }
    }

    #[test]
    fn linear_angle_bb_flux_is_nonsingular_permutation_invariant_and_matches_fd() {
        // Centrosymmetric linear CO2 (theta0 = 180 deg) with Oco2--C1-Oco2-.bb_flux active:
        let z = vec![6, 8, 8];
        let ref_pos = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.162], [0.0, 0.0, -1.162]];
        let mut table = TypedTable::provisional();
        table.bond_types.insert(
            typing::bond_key("C1", "Oco2-"),
            BondTypeParams {
                k_scale: 1.5,
                sigma_scale: 1.05,
                de_scale: 1.1,
                flux: -0.45,
            },
        );
        table.angle_types.insert(
            typing::angle_key("Oco2-", "C1", "Oco2-"),
            AngleTypeParams {
                k_scale: 1.15,
                ub_k: 0.04,
                sb_k: 0.03,   // ignored on linear angle
                flux: -0.20,  // ignored on linear angle
                bb_flux: -0.45,
            },
        );
        let model_a = ShellffModel::build_with_typed_table(
            &z,
            &ref_pos,
            &[0, 0, 0],
            &[0.0; 3],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        assert_eq!(model_a.system.angle_fluxes.len(), 1);
        assert_eq!(model_a.system.angle_fluxes[0].flux, 0.0);
        assert!((model_a.system.angle_fluxes[0].bb_flux - (-0.45)).abs() < 1e-15);

        // Stationarity at exact 180 deg reference geometry:
        let at_ref = model_a.eval(&ref_pos).unwrap();
        assert!(at_ref.energy_ev.abs() < 1e-11);
        assert!(at_ref.forces.iter().flatten().all(|f| f.abs() < 1e-10));

        // Asymmetric + slightly bent distortion: exact FD gradient and permutation invariance:
        let moved = vec![[0.01, -0.02, 0.005], [0.0, 0.01, 1.215], [-0.01, 0.01, -1.125]];
        let out_a = model_a.eval(&moved).unwrap();
        let perm = [2usize, 0, 1];
        let z_b: Vec<i32> = perm.iter().map(|&k| z[k]).collect();
        let ref_b: Vec<[f64; 3]> = perm.iter().map(|&k| ref_pos[k]).collect();
        let mov_b: Vec<[f64; 3]> = perm.iter().map(|&k| moved[k]).collect();
        let model_b = ShellffModel::build_with_typed_table(
            &z_b,
            &ref_b,
            &[0, 0, 0],
            &[0.0; 3],
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let out_b = model_b.eval(&mov_b).unwrap();
        assert!((out_a.energy_ev - out_b.energy_ev).abs() < 1e-11);
        for (slot, &orig) in perm.iter().enumerate() {
            assert!((out_a.charges[orig] - out_b.charges[slot]).abs() < 1e-12);
            for axis in 0..3 {
                assert!((out_a.forces[orig][axis] - out_b.forces[slot][axis]).abs() < 1e-10);
            }
        }
        let h = 1e-5;
        for atom in 0..3 {
            for axis in 0..3 {
                let mut p = moved.clone();
                p[atom][axis] += h;
                let ep = model_a.eval(&p).unwrap().energy_ev;
                p[atom][axis] -= 2.0 * h;
                let em = model_a.eval(&p).unwrap().energy_ev;
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (fd - out_a.forces[atom][axis]).abs() < 1e-6,
                    "atom {atom} axis {axis}: {fd} vs {}",
                    out_a.forces[atom][axis]
                );
            }
        }
    }

    #[test]
    fn v3_halogen_sigma_hole_multipoles_match_fd_and_pcg() {
        use crate::shellff::Solver;
        // F-I ... NH3 halogen bond (off-axis slightly so angular sigma-hole + multipole torques are all active!)
        let z = [9, 53, 7, 1, 1, 1];
        let pos = vec![
            [0.0, 0.0, 0.0],
            [1.92, 0.0, 0.0],
            [4.55, 0.35, -0.18],
            [5.05, 1.10, 0.12],
            [5.02, -0.45, 0.25],
            [4.88, 0.42, -1.12],
        ];
        let frag = [0, 0, 1, 1, 1, 1];
        let fc = [0.0; 6];
        let mut table = TypedTable::provisional_v3();
        // Activate 1-coord permanent dipole, sigma-hole quadrupole, sigma-hole CT on Ic/Fi,
        // and 3-coord pyramidal dipole + quadrupole on N3!
        for (name, mp, qz, sc) in [
            ("Fi", 0.22, -0.35, 0.0),
            ("Ic", -0.18, 1.45, 0.72),
            ("N3", 0.31, -0.55, 0.0),
            ("HN", 0.08, 0.15, 0.0),
        ] {
            let (mut tp, chi) = *table.get(name).unwrap();
            tp.mu_par = mp;
            tp.q_zz = qz;
            tp.sigma_c = sc;
            table.set_type(name, tp, chi).unwrap();
        }
        let model_dense = ShellffModel::build_with_typed_table(
            &z,
            &pos,
            &frag,
            &fc,
            None,
            None,
            ShellOptions {
                solver: Solver::Dense,
                ..ShellOptions::default()
            },
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let model_pcg = ShellffModel::build_with_typed_table(
            &z,
            &pos,
            &frag,
            &fc,
            None,
            None,
            ShellOptions {
                solver: Solver::Pcg,
                ..ShellOptions::default()
            },
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        assert_eq!(model_dense.system.sigma_holes.len(), 1);
        let res_d = model_dense.eval(&pos).unwrap();
        let res_p = model_pcg.eval(&pos).unwrap();
        assert!(
            (res_d.energy_ev - res_p.energy_ev).abs() < 1e-9,
            "dense vs pcg energy mismatch: {} vs {}",
            res_d.energy_ev,
            res_p.energy_ev
        );
        for i in 0..6 {
            for ax in 0..3 {
                assert!(
                    (res_d.forces[i][ax] - res_p.forces[i][ax]).abs() < 1e-8,
                    "dense vs pcg force mismatch at ({i},{ax})"
                );
            }
        }
        // Central finite differences on EVERY atom & axis!
        let h = 1e-5;
        for atom in 0..6 {
            for axis in 0..3 {
                let mut p = pos.clone();
                p[atom][axis] += h;
                let ep = model_dense.eval(&p).unwrap().energy_ev;
                p[atom][axis] -= 2.0 * h;
                let em = model_dense.eval(&p).unwrap().energy_ev;
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (fd - res_d.forces[atom][axis]).abs() < 1e-5,
                    "HAL FD mismatch atom {atom} axis {axis}: fd={fd} vs analytic={}",
                    res_d.forces[atom][axis]
                );
            }
        }
        // Size-consistency check at 500 A separation: E_inter -> 0!
        let mut far = pos.clone();
        for p in &mut far[2..] {
            p[0] += 500.0;
        }
        let res_far = model_dense.eval(&far).unwrap();
        assert!(
            res_far.terms.inter().abs() < 1e-6,
            "dissociation inter energy not zero: {}",
            res_far.terms.inter()
        );
    }

    #[test]
    fn v3_intra_15_core_pen_thole_pol_multipoles_and_gnn_match_fd() {
        // Folded 1,3-propanediol-like chain HO-CH2-CH2-CH2-OH with 1-4 and 1-5+ H-bond contact
        // plus a carbonyl C=O branch (tests 1-coord, 2-coord, 3-coord quadrupoles + 1-5+ pol + GNN!).
        // Atoms: O(0)-C(1)-C(2)-C(3)-O(4)-H(5), H(6) on O(0), =O(7) on C(1), H(8,9) on C(2), H(10,11) on C(3)
        let z = [8, 6, 6, 6, 8, 1, 1, 8, 1, 1, 1, 1];
        let pos = vec![
            [0.00, 0.00, 0.00],    // 0: OHc
            [1.34, 0.10, 0.05],    // 1: Cco (3-coord planar!)
            [2.05, 1.42, 0.12],    // 2: C3
            [1.25, 2.65, -0.25],   // 3: C3
            [-0.08, 2.45, 0.15],   // 4: OH (2-coord!)
            [-0.45, 1.62, -0.18],  // 5: HO (1-5+ close to O(0) and O(7)!)
            [-0.42, -0.82, 0.22],  // 6: HO
            [1.92, -0.95, -0.15],  // 7: Oco (1-coord!)
            [2.95, 1.40, -0.48],   // 8: HC
            [2.32, 1.52, 1.18],    // 9: HC
            [1.28, 2.88, -1.32],   // 10: HC
            [1.68, 3.52, 0.25],    // 11: HC
        ];
        let bonds = vec![
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 6), (1, 7),
            (2, 8), (2, 9), (3, 10), (3, 11),
        ];
        let frag = [0u32; 12];
        let fc = [0.0; 12];
        let mut table = TypedTable::provisional_v3();
        for (name, mp, qz) in [
            ("OH", 0.24, -0.32),
            ("OHc", 0.20, -0.28),
            ("Oco", 0.30, 0.42),
            ("Cco", 0.05, -0.50),
            ("HO", -0.10, 0.12),
        ] {
            let (mut tp, chi) = *table.get(name).unwrap();
            tp.mu_par = mp;
            tp.q_zz = qz;
            table.set_type(name, tp, chi).unwrap();
        }
        // Attach a non-zero seeded 2D-Graph MPNN!
        let mut gnn = NeuralParamModel::zeros(8, 2);
        let mut s: u64 = 0x1234_5678_9ABC;
        let mut rng = || -> f64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.25
        };
        for x in gnn.w_in.iter_mut().chain(&mut gnn.b_in).chain(&mut gnn.type_emb)
            .chain(&mut gnn.w_a1).chain(&mut gnn.w_a2).chain(&mut gnn.w_bs).chain(&mut gnn.w_bk)
            .chain(&mut gnn.w_bsig).chain(&mut gnn.w_bflux).chain(&mut gnn.w_tc).chain(&mut gnn.w_t2)
        {
            *x = rng();
        }
        for l in &mut gnn.layers {
            for x in l.w_m1.iter_mut().chain(&mut l.w_m2).chain(&mut l.w_u1).chain(&mut l.w_u2) {
                *x = rng();
            }
        }
        table.neural_param = Some(gnn);

        let model = ShellffModel::build_with_typed_table(
            &z,
            &pos,
            &frag,
            &fc,
            None,
            Some(&bonds),
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        assert!(model.system.has_intra_pol());
        let mut moved = pos.clone();
        moved[5][0] += 0.08;
        moved[5][1] -= 0.06;
        moved[7][2] += 0.05;
        let out = model.eval(&moved).unwrap();
        // Verify induced dipoles are actually non-zero on a single fragment with 1-5+ pairs!
        assert!(out.dipoles.iter().flatten().any(|&x| x.abs() > 1e-4));
        let h = 1e-5;
        for atom in [0usize, 1, 4, 5, 6, 7] {
            for axis in 0..3 {
                let mut p = moved.clone();
                p[atom][axis] += h;
                let ep = model.eval(&p).unwrap().energy_ev;
                p[atom][axis] -= 2.0 * h;
                let em = model.eval(&p).unwrap().energy_ev;
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (fd - out.forces[atom][axis]).abs() < 1e-5,
                    "INTRA v3+GNN FD mismatch atom {atom} axis {axis}: fd={fd} vs analytic={}",
                    out.forces[atom][axis]
                );
            }
        }
    }

    #[test]
    fn v3_ref_charges_inversion_is_exact() {
        // Folded ethylene glycol (has 1-4 and 1-5+ pairs + multipoles + 1-5+ Thole dipoles)
        let z = [8, 6, 6, 8, 1, 1, 1, 1, 1, 1];
        let pos = vec![
            [-1.40, 0.20, 0.00],
            [-0.70, -0.50, 0.50],
            [0.70, -0.50, -0.20],
            [1.40, 0.50, 0.40],
            [-1.00, 1.05, 0.15],
            [-0.75, -0.15, 1.53],
            [-1.15, -1.49, 0.42],
            [0.65, -0.25, -1.26],
            [1.15, -1.49, -0.08],
            [2.30, 0.35, 0.15],
        ];
        let frag = [0u32; 10];
        let fc = [0.0; 10];
        let q_ref = [-0.60, 0.20, 0.20, -0.60, 0.35, 0.05, 0.05, 0.05, 0.05, 0.25];
        let mut table = TypedTable::provisional_v3();
        for (name, mp, qz) in [("OH", 0.24, -0.32), ("HO", -0.10, 0.12), ("C3", 0.05, -0.15)] {
            let (mut tp, chi) = *table.get(name).unwrap();
            tp.mu_par = mp;
            tp.q_zz = qz;
            table.set_type(name, tp, chi).unwrap();
        }
        let model = ShellffModel::build_with_typed_table(
            &z,
            &pos,
            &frag,
            &fc,
            Some(&q_ref),
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let out = model.eval(&pos).unwrap();
        let max_dq = out
            .charges
            .iter()
            .zip(&q_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_dq < 1.0e-11, "v3 ref_charges inversion mismatch: max_dq={max_dq}");
    }

    #[test]
    fn v3_cn2_q_oo_water_dimer_matches_fd_and_lone_pair_physics() {
        let z = [8, 1, 1, 8, 1, 1];
        // Twisted non-planar water dimer so out-of-plane lone-pair quadrupole q_oo torque is active
        let pos = vec![
            [0.00, 0.00, 0.00],
            [0.96, 0.02, 0.04],
            [-0.24, 0.92, -0.08],
            [2.85, 0.12, 0.15],
            [3.22, -0.42, 0.82],
            [3.35, 0.88, -0.14],
        ];
        let frag = [0, 0, 0, 1, 1, 1];
        let fc = [0.0; 6];
        let mut table = TypedTable::provisional_v3();
        let (mut tp_o, chi_o) = *table.get("Ow").unwrap();
        tp_o.mu_par = -0.12;
        tp_o.q_zz = -0.15;
        tp_o.q_oo = -0.85;
        table.set_type("Ow", tp_o, chi_o).unwrap();
        let model_d = ShellffModel::build_with_typed_table(
            &z,
            &pos,
            &frag,
            &fc,
            None,
            None,
            ShellOptions { solver: crate::shellff::Solver::Dense, ..ShellOptions::default() },
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let model_p = ShellffModel::build_with_typed_table(
            &z,
            &pos,
            &frag,
            &fc,
            None,
            None,
            ShellOptions { solver: crate::shellff::Solver::Pcg, ..ShellOptions::default() },
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let res_d = model_d.eval(&pos).unwrap();
        let res_p = model_p.eval(&pos).unwrap();
        assert!((res_d.energy_ev - res_p.energy_ev).abs() < 1e-10);
        let h = 1e-5;
        for atom in 0..6 {
            for axis in 0..3 {
                let mut p = pos.clone();
                p[atom][axis] += h;
                let ep = model_d.eval(&p).unwrap().energy_ev;
                p[atom][axis] -= 2.0 * h;
                let em = model_d.eval(&p).unwrap().energy_ev;
                let fd = -(ep - em) / (2.0 * h);
                assert!(
                    (fd - res_d.forces[atom][axis]).abs() < 1e-5,
                    "q_oo FD mismatch atom {atom} axis {axis}: fd={fd} vs analytic={}",
                    res_d.forces[atom][axis]
                );
                assert!((res_d.forces[atom][axis] - res_p.forces[atom][axis]).abs() < 1e-8);
            }
        }
    }
}
