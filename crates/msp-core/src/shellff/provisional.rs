//! PROVISIONAL / UNFITTED atom typing and parameter table.
//!
//! Water and the monatomic ions reuse the illustrative values of the design prototype;
//! everything else is a literature-style default. These numbers only make the functional
//! runnable before the fitting phase: structural properties (exact gradients, integer
//! fragment charges, charge-transfer direction) do not depend on them, absolute energies
//! do. The table is duplicated in `services/microsolv/microsolv/shellff.py`; the Python test
//! `test_parameter_tables_are_identical_in_rust_and_numpy` compares both through
//! [`atom_type_table`] and [`element_table`].

use super::params::{Bond, CoulombKernel, ShellOptions, ShellSystem, ShellffError};
use super::reference::invert_chi;
use super::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE};

/// Atom-type parameters in atomic units.
struct AtomType {
    /// Valence electrons of the neutral atom.
    z_val: f64,
    /// Slater exponent (bohr^-1).
    slater_a: f64,
    /// Hardness in excess of the Slater self-repulsion: `eta = 5a/16 + eta_extra`.
    eta_extra: f64,
    /// Polarizability (bohr^3).
    alpha: f64,
    /// Exchange-repulsion amplitude (hartree^1/2).
    rep_k: f64,
    /// C6 (hartree bohr^6) and the D3 `r2r4`-like factor of the C8 recursion.
    c6: f64,
    sqrt_q: f64,
}

const fn atom_type(v: [f64; 7]) -> AtomType {
    AtomType {
        z_val: v[0],
        slater_a: v[1],
        eta_extra: v[2],
        alpha: v[3],
        rep_k: v[4],
        c6: v[5],
        sqrt_q: v[6],
    }
}

const H: AtomType = atom_type([1.0, 2.00, 0.30, 2.6, 0.33, 6.5, 2.007]);
const C: AtomType = atom_type([4.0, 2.10, 0.25, 8.0, 3.30, 46.6, 3.105]);
const N: AtomType = atom_type([5.0, 2.25, 0.25, 6.5, 3.90, 24.2, 2.712]);
const O: AtomType = atom_type([6.0, 2.40, 0.25, 5.6, 4.40, 15.6, 2.594]);
const F: AtomType = atom_type([7.0, 2.60, 0.25, 3.8, 4.60, 9.5, 2.388]);
const CL: AtomType = atom_type([7.0, 1.90, 0.20, 14.7, 4.00, 94.6, 3.729]);
const S: AtomType = atom_type([6.0, 1.80, 0.20, 19.6, 4.20, 134.0, 4.089]);
const BR: AtomType = atom_type([7.0, 1.75, 0.18, 21.0, 4.40, 162.0, 4.24]);
const LI_CATION: AtomType = atom_type([1.0, 3.60, 0.80, 0.19, 5.50, 0.08, 5.02]);
const NA_CATION: AtomType = atom_type([1.0, 3.20, 0.60, 0.9, 7.00, 1.6, 6.586]);
const K_CATION: AtomType = atom_type([1.0, 2.60, 0.45, 5.5, 9.00, 24.0, 7.978]);
const F_ANION: AtomType = atom_type([7.0, 1.90, 0.20, 9.0, 2.80, 20.0, 2.388]);
const CL_ANION: AtomType = atom_type([7.0, 1.55, 0.15, 27.0, 3.40, 130.0, 3.729]);
const BR_ANION: AtomType = atom_type([7.0, 1.45, 0.13, 35.0, 3.90, 210.0, 4.24]);
// UNFITTED additions for the molecule library (BF4-, PF6-, phosphates): interpolated along
// the rows above, free-atom D3 C6 and r2r4. No reference data has touched them.
const B: AtomType = atom_type([3.0, 1.95, 0.25, 9.5, 2.70, 99.5, 3.644]);
const P: AtomType = atom_type([5.0, 1.70, 0.20, 20.0, 4.00, 185.0, 4.297]);
const SI: AtomType = atom_type([4.0, 1.72, 0.20, 22.0, 3.80, 190.0, 4.35]);
const SE: AtomType = atom_type([6.0, 1.68, 0.18, 25.0, 4.50, 210.0, 4.45]);
const I: AtomType = atom_type([7.0, 1.60, 0.16, 32.0, 4.80, 285.0, 4.85]);
const I_ANION: AtomType = atom_type([7.0, 1.32, 0.11, 47.0, 4.30, 360.0, 4.85]);
const RB_CATION: AtomType = atom_type([1.0, 2.35, 0.40, 8.8, 10.20, 42.0, 8.60]);
const CS_CATION: AtomType = atom_type([1.0, 2.15, 0.35, 15.0, 11.50, 78.0, 9.40]);
const MG_CATION: AtomType = atom_type([2.0, 3.30, 0.75, 0.48, 6.80, 0.65, 5.60]);
const CA_CATION: AtomType = atom_type([2.0, 2.65, 0.50, 3.20, 8.80, 11.5, 7.20]);
const ZN_CATION: AtomType = atom_type([2.0, 2.95, 0.65, 1.85, 7.60, 4.50, 6.10]);

/// Bonded if `r < BOND_TOLERANCE (r_cov_i + r_cov_j)` and both atoms share a fragment.
pub const BOND_TOLERANCE: f64 = 1.3;
/// Softness of every intramolecular edge (atomic units).
pub const BOND_SIGMA: f64 = 1.0;
/// Intermolecular softness amplitude c_i of every donor/acceptor type.
pub const CT_AMPLITUDE: f64 = 0.56;
/// Charge-transfer gap `delta_acceptor - delta_donor` (hartree); the validated floor is 12 eV.
pub const CT_GAP: f64 = 30.0 * EV_TO_HARTREE;
/// Fallback reference charges: bond increment in e per unit of Pauling electronegativity.
pub const BOND_CHARGE_INCREMENT: f64 = 0.32;

/// Covalent radius (Angstrom) and Pauling electronegativity of the supported elements.
fn element(z: i32) -> Result<(f64, f64), ShellffError> {
    Ok(match z {
        1 => (0.31, 2.20),
        3 => (1.28, 0.98),
        5 => (0.84, 2.04),
        6 => (0.76, 2.55),
        7 => (0.71, 3.04),
        8 => (0.66, 3.44),
        9 => (0.57, 3.98),
        11 => (1.66, 0.93),
        12 => (1.41, 1.31),
        14 => (1.11, 1.90),
        15 => (1.07, 2.19),
        16 => (1.05, 2.58),
        17 => (1.02, 3.16),
        19 => (2.03, 0.82),
        20 => (1.76, 1.00),
        30 => (1.22, 1.65),
        34 => (1.20, 2.55),
        35 => (1.20, 2.96),
        37 => (2.20, 0.82),
        53 => (1.39, 2.66),
        55 => (2.44, 0.79),
        _ => return Err(ShellffError::UnsupportedElement(z)),
    })
}

/// Supported atomic numbers (21 elements).
pub const ELEMENTS: [i32; 21] = [
    1, 3, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 19, 20, 30, 34, 35, 37, 53, 55,
];

/// Covalent radius (Angstrom).
pub fn covalent_radius(z: i32) -> Result<f64, ShellffError> {
    Ok(element(z)?.0)
}

/// `(Z, covalent radius, Pauling electronegativity)` of every supported element.
pub fn element_table() -> Vec<(i32, f64, f64)> {
    ELEMENTS
        .iter()
        .map(|&z| {
            let (radius, pauling) = element(z).expect("ELEMENTS lists supported elements only");
            (z, radius, pauling)
        })
        .collect()
}

/// `(name, [z_val, slater_a, eta_extra, alpha, rep_k, c6, sqrt_q])` of every atom type.
pub fn atom_type_table() -> Vec<(&'static str, [f64; 7])> {
    let row = |t: &AtomType| {
        [
            t.z_val,
            t.slater_a,
            t.eta_extra,
            t.alpha,
            t.rep_k,
            t.c6,
            t.sqrt_q,
        ]
    };
    vec![
        ("H", row(&H)),
        ("C", row(&C)),
        ("N", row(&N)),
        ("O", row(&O)),
        ("F", row(&F)),
        ("S", row(&S)),
        ("Cl", row(&CL)),
        ("Br", row(&BR)),
        ("Li+", row(&LI_CATION)),
        ("Na+", row(&NA_CATION)),
        ("K+", row(&K_CATION)),
        ("F-", row(&F_ANION)),
        ("Cl-", row(&CL_ANION)),
        ("Br-", row(&BR_ANION)),
        ("B", row(&B)),
        ("P", row(&P)),
        ("Si", row(&SI)),
        ("Se", row(&SE)),
        ("I", row(&I)),
        ("I-", row(&I_ANION)),
        ("Rb+", row(&RB_CATION)),
        ("Cs+", row(&CS_CATION)),
        ("Mg2+", row(&MG_CATION)),
        ("Ca2+", row(&CA_CATION)),
        ("Zn2+", row(&ZN_CATION)),
    ]
}

/// Whether `z` is supported solely as a monatomic metal cation (`Li+, Na+, K+, Rb+, Cs+, Mg2+, Ca2+, Zn2+`).
pub fn is_monatomic_cation_element(z: i32) -> bool {
    matches!(z, 3 | 11 | 12 | 19 | 20 | 30 | 37 | 55)
}

fn is_alkali(z: i32) -> bool {
    is_monatomic_cation_element(z)
}

fn is_halogen(z: i32) -> bool {
    matches!(z, 9 | 17 | 35 | 53)
}

/// Index into [`TYPE_NAMES`] of the atom type of one atom.
fn select_type(
    atom: usize,
    z: i32,
    bonded: bool,
    formal_charge: f64,
) -> Result<usize, ShellffError> {
    if is_alkali(z) {
        let req = if matches!(z, 12 | 20 | 30) { 2.0 } else { 1.0 };
        if bonded || (formal_charge - req).abs() > 1.0e-6 {
            return Err(ShellffError::InvalidInput(format!(
                "atom {atom}: Z={z} is supported only as a monatomic cation (its own fragment, \
                 formal charge {req:+}, no bonds); neutral or bonded metal atoms have no parameters"
            )));
        }
    }
    let cation = !bonded && formal_charge > 0.0;
    let anion = !bonded && formal_charge < 0.0;
    Ok(match z {
        1 => 0,
        6 => 1,
        7 => 2,
        8 => 3,
        16 => 5,
        5 => 14,
        15 => 15,
        14 => 16,
        34 => 17,
        3 if cation => 8,
        11 if cation => 9,
        19 if cation => 10,
        37 if cation => 20,
        55 if cation => 21,
        12 if cation => 22,
        20 if cation => 23,
        30 if cation => 24,
        9 => {
            if anion {
                11
            } else {
                4
            }
        }
        17 => {
            if anion {
                12
            } else {
                6
            }
        }
        35 => {
            if anion {
                13
            } else {
                7
            }
        }
        53 => {
            if anion {
                19
            } else {
                18
            }
        }
        _ => return Err(ShellffError::UnsupportedElement(z)),
    })
}

/// Names of the atom types, in the order of [`atom_type_table`] and [`ParameterTable`].
pub const TYPE_NAMES: [&str; 25] = [
    "H", "C", "N", "O", "F", "S", "Cl", "Br", "Li+", "Na+", "K+", "F-", "Cl-", "Br-", "B", "P",
    "Si", "Se", "I", "I-", "Rb+", "Cs+", "Mg2+", "Ca2+", "Zn2+",
];

/// Parameters of one atom type in a [`ParameterTable`] (atomic units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TypeParams {
    /// Valence electrons of the neutral atom.
    pub z_val: f64,
    /// Slater exponent (bohr^-1).
    pub slater_a: f64,
    /// Hardness in excess of the kernel self-repulsion.
    pub eta_extra: f64,
    /// Polarizability (bohr^3).
    pub alpha: f64,
    /// Exchange-repulsion amplitude (hartree^1/2).
    pub rep_k: f64,
    /// C6 (hartree bohr^6).
    pub c6: f64,
    /// `sqrt(Q)` of the C8 recursion.
    pub sqrt_q: f64,
    /// Intermolecular softness amplitude of the type when it is a donor or an acceptor.
    pub ct_c: f64,
    /// Local-frame permanent axial / lone-pair dipole amplitude (e bohr; v3, 0.0 in v1/v2).
    pub mu_par: f64,
    /// Local-frame traceless axial / lone-pair / pi quadrupole amplitude (e bohr^2; v3, 0.0 in v1/v2).
    pub q_zz: f64,
    /// Directional halogen sigma-hole CT acceptor softness amplitude (v3, 0.0 in v1/v2).
    pub sigma_c: f64,
    /// Local-frame out-of-plane / lone-pair traceless quadrupole amplitude `q_oo` for 2-coordinate
    /// atoms `Q_oo = q_oo * ((2/3) I - b1 b1^T - b2 b2^T)` (e bohr^2; v3 optional, default 0.0).
    pub q_oo: f64,
}

impl TypeParams {
    /// `[z_val, slater_a, eta_extra, alpha, rep_k, c6, sqrt_q, ct_c]`.
    pub fn from_row(v: [f64; 8]) -> Self {
        Self {
            z_val: v[0],
            slater_a: v[1],
            eta_extra: v[2],
            alpha: v[3],
            rep_k: v[4],
            c6: v[5],
            sqrt_q: v[6],
            ct_c: v[7],
            mu_par: 0.0,
            q_zz: 0.0,
            sigma_c: 0.0,
            q_oo: 0.0,
        }
    }

    /// `[z_val, slater_a, eta_extra, alpha, rep_k, c6, sqrt_q, ct_c, mu_par, q_zz, sigma_c]`.
    pub fn from_row_v3(v: [f64; 11]) -> Self {
        Self {
            z_val: v[0],
            slater_a: v[1],
            eta_extra: v[2],
            alpha: v[3],
            rep_k: v[4],
            c6: v[5],
            sqrt_q: v[6],
            ct_c: v[7],
            mu_par: v[8],
            q_zz: v[9],
            sigma_c: v[10],
            q_oo: 0.0,
        }
    }

    /// `[z_val, slater_a, eta_extra, alpha, rep_k, c6, sqrt_q, ct_c, mu_par, q_zz, sigma_c, q_oo]`.
    pub fn from_row_v3_full(v: [f64; 12]) -> Self {
        Self {
            z_val: v[0],
            slater_a: v[1],
            eta_extra: v[2],
            alpha: v[3],
            rep_k: v[4],
            c6: v[5],
            sqrt_q: v[6],
            ct_c: v[7],
            mu_par: v[8],
            q_zz: v[9],
            sigma_c: v[10],
            q_oo: v[11],
        }
    }

    pub fn to_row(&self) -> [f64; 8] {
        [
            self.z_val,
            self.slater_a,
            self.eta_extra,
            self.alpha,
            self.rep_k,
            self.c6,
            self.sqrt_q,
            self.ct_c,
        ]
    }
}

/// Atom-type table and the type-independent constants a model is built from. The default is
/// the PROVISIONAL table of this module; a fitted parameter file replaces entries of it
/// (`services/microsolv/microsolv/shellff_params.py` reads and validates such files).
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterTable {
    types: Vec<TypeParams>,
    /// Softness of every intramolecular edge (atomic units).
    pub bond_sigma: f64,
    /// Charge-transfer gap `delta_acceptor - delta_donor` (hartree).
    pub ct_gap: f64,
}

impl Default for ParameterTable {
    fn default() -> Self {
        Self::provisional()
    }
}

impl ParameterTable {
    /// The PROVISIONAL / UNFITTED table.
    pub fn provisional() -> Self {
        Self {
            types: atom_type_table()
                .into_iter()
                .map(|(_, r)| {
                    TypeParams::from_row([r[0], r[1], r[2], r[3], r[4], r[5], r[6], CT_AMPLITUDE])
                })
                .collect(),
            bond_sigma: BOND_SIGMA,
            ct_gap: CT_GAP,
        }
    }

    /// Parameters of the atom type `name` (see [`TYPE_NAMES`]).
    pub fn get(&self, name: &str) -> Option<&TypeParams> {
        TYPE_NAMES
            .iter()
            .position(|&n| n == name)
            .map(|k| &self.types[k])
    }

    /// Replace the parameters of the atom type `name`.
    pub fn set_type(&mut self, name: &str, params: TypeParams) -> Result<(), ShellffError> {
        let k = TYPE_NAMES
            .iter()
            .position(|&n| n == name)
            .ok_or_else(|| ShellffError::InvalidInput(format!("unknown atom type {name:?}")))?;
        self.types[k] = params;
        Ok(())
    }

    /// `(name, parameters)` of every atom type.
    pub fn types(&self) -> impl Iterator<Item = (&'static str, &TypeParams)> {
        TYPE_NAMES.iter().copied().zip(self.types.iter())
    }

    /// Check finiteness and the ranges the functional relies on.
    pub fn validate(&self) -> Result<(), ShellffError> {
        let bad = |msg: String| Err(ShellffError::InvalidInput(msg));
        for (name, t) in self.types() {
            if t.to_row().iter().any(|x| !x.is_finite()) {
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
        Ok(())
    }
}

/// Maximum covalent coordination number for valence-safe bond perception.
pub fn max_covalent_valence(z: i32, hypervalent_halogen: bool) -> usize {
    if is_monatomic_cation_element(z) {
        return 0;
    }
    match z {
        1 | 9 => 1,
        17 | 35 | 53 => {
            if hypervalent_halogen {
                6
            } else {
                1
            }
        }
        8 => 3,
        5..=7 => 4,
        14 => 5,
        15 | 16 | 34 => 6,
        _ => 6,
    }
}

/// Covalent bonds inside fragments from covalent radii with valence-safe coordination caps
/// (monatomic metal cations never bond; H and F cap at 1 bond to their nearest covalent partner,
/// preventing short H-bonds and steric clashes from creating 2-coordinate hydrogens).
pub fn detect_bonds(
    z: &[i32],
    pos_ang: &[[f64; 3]],
    fragment_ids: &[u32],
) -> Result<Vec<(usize, usize)>, ShellffError> {
    let n = z.len();
    let mut rcov = Vec::with_capacity(n);
    for &zi in z {
        rcov.push(element(zi)?.0);
    }
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    let mut oxo_count = vec![0usize; n];
    for i in 0..n {
        if is_alkali(z[i]) {
            continue;
        }
        for j in (i + 1)..n {
            if fragment_ids[i] != fragment_ids[j] || is_alkali(z[j]) {
                continue;
            }
            let rsum = rcov[i] + rcov[j];
            let cutoff = BOND_TOLERANCE * rsum;
            let d2: f64 = (0..3)
                .map(|k| (pos_ang[i][k] - pos_ang[j][k]).powi(2))
                .sum();
            if d2 < cutoff * cutoff {
                let ratio = d2.sqrt() / rsum;
                if ratio < 1.22 {
                    if matches!(z[i], 17 | 35 | 53) && matches!(z[j], 8 | 9) {
                        oxo_count[i] += 1;
                    }
                    if matches!(z[j], 17 | 35 | 53) && matches!(z[i], 8 | 9) {
                        oxo_count[j] += 1;
                    }
                }
                cands.push((ratio, i, j));
            }
        }
    }
    cands.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let max_deg: Vec<usize> = (0..n)
        .map(|i| max_covalent_valence(z[i], oxo_count[i] >= 2))
        .collect();
    let mut deg = vec![0usize; n];
    let mut bonds = Vec::with_capacity(cands.len());
    for &(_ratio, i, j) in &cands {
        if z[i] == 8 && z[j] == 8 && (deg[i] >= 2 || deg[j] >= 2) {
            continue;
        }
        if deg[i] < max_deg[i] && deg[j] < max_deg[j] {
            deg[i] += 1;
            deg[j] += 1;
            bonds.push((i, j));
        }
    }
    bonds.sort_unstable();
    Ok(bonds)
}

/// Charge-transfer class per atom: -1 donor (lone pairs, anions), +1 acceptor (polar H,
/// cations), 0 none (C, apolar H, four-coordinate N).
pub fn assign_ct_classes(z: &[i32], formal_charges: &[f64], bonds: &[(usize, usize)]) -> Vec<i8> {
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); z.len()];
    for &(i, j) in bonds {
        neighbours[i].push(j);
        neighbours[j].push(i);
    }
    (0..z.len())
        .map(|i| {
            let nb = &neighbours[i];
            if nb.is_empty() {
                if formal_charges[i] > 0.0 {
                    1
                } else if formal_charges[i] < 0.0 {
                    -1
                } else {
                    0
                }
            } else if z[i] == 1 {
                i8::from(
                    nb.iter()
                        .any(|&j| matches!(z[j], 7 | 8 | 16 | 34) || is_halogen(z[j])),
                )
            } else if matches!(z[i], 8 | 16 | 34)
                || (is_halogen(z[i]) && nb.len() == 1)
                || (z[i] == 7 && nb.len() <= 3)
            {
                -1
            } else {
                0
            }
        })
        .collect()
}

/// Fallback isolated-molecule charges: formal charges plus electronegativity-difference
/// bond increments. Stage 0 descriptor charges should replace them in production.
pub fn provisional_reference_charges(
    z: &[i32],
    formal_charges: &[f64],
    bonds: &[(usize, usize)],
) -> Result<Vec<f64>, ShellffError> {
    let mut q0 = formal_charges.to_vec();
    for &(i, j) in bonds {
        let shift = BOND_CHARGE_INCREMENT * (element(z[j])?.1 - element(z[i])?.1);
        q0[i] += shift;
        q0[j] -= shift;
    }
    Ok(q0)
}

/// Check a user-supplied bond list and return it with `i < j`, sorted, without duplicates.
pub fn normalise_bonds(
    n: usize,
    fragment_ids: &[u32],
    bonds: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>, ShellffError> {
    let mut out = Vec::with_capacity(bonds.len());
    for &(i, j) in bonds {
        if i >= n || j >= n || i == j {
            return Err(ShellffError::InvalidInput(format!(
                "bond ({i}, {j}) is out of range for {n} atoms"
            )));
        }
        if fragment_ids[i] != fragment_ids[j] {
            return Err(ShellffError::InvalidInput(format!(
                "bond ({i}, {j}) joins fragments {} and {}",
                fragment_ids[i], fragment_ids[j]
            )));
        }
        out.push((i.min(j), i.max(j)));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Self-repulsion `J_ii(r -> 0)` of a unit density of width parameter `a` for the kernel:
/// `5a/16` (Slater) or `sqrt(2/pi) a` (the Gaussian behind `erf(g r)/r`). The atomic
/// hardness is this plus the tabulated `eta_extra`, which keeps the hardness matrix
/// positive definite for either kernel.
pub fn self_repulsion(kernel: CoulombKernel, slater_a: f64) -> f64 {
    match kernel {
        CoulombKernel::Slater => 5.0 / 16.0 * slater_a,
        CoulombKernel::Erf => (2.0 / std::f64::consts::PI).sqrt() * slater_a,
    }
}

/// A [`ShellSystem`] with the topology and reference charges it was built from.
#[derive(Clone, Debug)]
pub struct ProvisionalSystem {
    pub system: ShellSystem,
    /// Covalent bonds (`i < j`, sorted).
    pub bonds: Vec<(usize, usize)>,
    /// Reference (isolated-molecule) charges after per-fragment renormalisation.
    pub ref_charges: Vec<f64>,
}

/// Build a [`ShellSystem`] from elements with the provisional table. `ref_pos_ang` is the
/// reference geometry at which the bonds are detected (unless `bonds` is given) and at which
/// `chi` and `v0` are fixed; they stay constant afterwards, which the variational gradient
/// relies on. `ref_charges` are isolated-molecule charges (default:
/// [`provisional_reference_charges`]).
pub fn provisional_system(
    z: &[i32],
    ref_pos_ang: &[[f64; 3]],
    fragment_ids: &[u32],
    formal_charges: &[f64],
    ref_charges: Option<&[f64]>,
    opts: &ShellOptions,
) -> Result<ShellSystem, ShellffError> {
    Ok(provisional_system_with_bonds(
        z,
        ref_pos_ang,
        fragment_ids,
        formal_charges,
        ref_charges,
        None,
        opts,
    )?
    .system)
}

/// [`provisional_system`] with an optional explicit bond list (atom index pairs) replacing
/// the covalent-radius detection; returns the topology and reference charges as well.
pub fn provisional_system_with_bonds(
    z: &[i32],
    ref_pos_ang: &[[f64; 3]],
    fragment_ids: &[u32],
    formal_charges: &[f64],
    ref_charges: Option<&[f64]>,
    bonds: Option<&[(usize, usize)]>,
    opts: &ShellOptions,
) -> Result<ProvisionalSystem, ShellffError> {
    system_with_table(
        z,
        ref_pos_ang,
        fragment_ids,
        formal_charges,
        ref_charges,
        bonds,
        opts,
        &ParameterTable::provisional(),
    )
}

/// [`provisional_system_with_bonds`] with an explicit [`ParameterTable`] (e.g. a fitted one).
#[allow(clippy::too_many_arguments)]
pub fn system_with_table(
    z: &[i32],
    ref_pos_ang: &[[f64; 3]],
    fragment_ids: &[u32],
    formal_charges: &[f64],
    ref_charges: Option<&[f64]>,
    bonds: Option<&[(usize, usize)]>,
    opts: &ShellOptions,
    table: &ParameterTable,
) -> Result<ProvisionalSystem, ShellffError> {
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
        element(zi)?;
    }
    let bonds = match bonds {
        Some(list) => normalise_bonds(n, fragment_ids, list)?,
        None => detect_bonds(z, ref_pos_ang, fragment_ids)?,
    };
    let mut bonded = vec![false; n];
    for &(i, j) in &bonds {
        bonded[i] = true;
        bonded[j] = true;
    }
    let ct_class = assign_ct_classes(z, formal_charges, &bonds);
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
                sigma: table.bond_sigma,
                flux: 0.0,
                r0: 0.0,
            })
            .collect(),
        ..ShellSystem::default()
    };
    for i in 0..n {
        let t = &table.types[select_type(i, z[i], bonded[i], formal_charges[i])?];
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
    }
    let mut q0 = match ref_charges {
        Some(q) => q.to_vec(),
        None => provisional_reference_charges(z, formal_charges, &bonds)?,
    };
    let ref_pos: Vec<[f64; 3]> = ref_pos_ang
        .iter()
        .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
        .collect();
    invert_chi(&mut sys, &ref_pos, &q0, opts)?;
    // Store the charges the inversion actually reproduced (per-fragment sums made exact).
    for atoms in sys.fragment_atoms() {
        let excess: f64 = atoms.iter().map(|&a| sys.q_formal[a] - q0[a]).sum();
        for &a in &atoms {
            q0[a] += excess / atoms.len() as f64;
        }
    }
    sys.validate(opts)?;
    Ok(ProvisionalSystem {
        system: sys,
        bonds,
        ref_charges: q0,
    })
}
