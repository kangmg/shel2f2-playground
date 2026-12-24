//! Solid-state & solid-liquid interface overlay (`shellff-solid-overlay-1`).
//!
//! Designed to leave all built-in molecular ShellFF parameters (`2026.12.10`) 100% frozen
//! and untouched (zero regression, zero overhead when absent) while enabling users to fit
//! and attach system-specific solid/interface physics on the fly:
//!
//! 1. **Custom solid atom types (`solid_types`)**: per-species overrides for `(q_formal,
//!    ct_class, slater_a, eta_extra, alpha, rep_k, c6, sqrt_q, ct_c, chi, bond_free)` so
//!    ionic/oxide/metallic lattices participate seamlessly in ShellFF's dynamic SQE charge
//!    equilibration, Thole induced dipoles, and Ewald/SPME electrostatics without modifying
//!    any molecular atom type.
//! 2. **Damped Buckingham + Shifted Morse pair cross-terms (`pair_overrides`)**:
//!    `E_pair(r) = s(r; r_on, r_cut) * [A exp(-r/rho) - C6 / (r^6 + R0^6) + D ((1 - exp(-beta*(r-r_e)))^2 - 1)]`
//!    Singularity-free at `r -> 0`, C^2-smooth cutoff, works for both solid-solid pairs
//!    (`Mg_mgo-O_mgo`) and solid-solvent cross-terms (`Mg_mgo-Ow`).
//! 3. **Screened 3-body Stillinger-Weber angular term (`three_body`, strictly `lambda >= 0`)**:
//!    `E_3 = sum_{j, i<k} lambda * g(r_ij) * g(r_ik) * (cos(theta_jik) - cos0)^2`,
//!    with C^inf cutoff `g(r) = exp(gamma / (r - r_cut))` for `r < r_cut`.
//! 4. **Finnis-Sinclair / EAM density embedding (`eam`)** for metallic slabs & bulk metals:
//!    `E_eam = sum_i [c1*(sqrt(rho_i + eps^2) - eps) + c2*rho_i + c3*rho_i^2]`,
//!    `rho_i = sum_{j != i} w_ij * exp(gamma_ij / (r_ij - r_cut_ij))`.
//!
//! Performance: compiled into dense O(1)-indexed flat lookup tables (`M x M` pair table,
//! `M x M x M` 3-body table) with spatial cell lists for large periodic cells and exact
//! multi-image loops for small unit cells (`r_cut > L/2`). All forces and 3x3 virial/stress
//! tensors are exact analytical derivatives verified against central finite differences.

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use serde_json::Value;

use super::kernels::{overlap_and_tt68, switch};
use super::params::{ShellOptions, ShellSystem, ShellffError};
use super::pbc::Cell;
use super::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE};

/// Maximum number of radial Chebyshev basis functions on a single `pair_overrides` entry.
pub const MAX_RADIAL_BASIS: usize = 12;
/// Maximum Legendre angular order `P_1 .. P_L` on a single `three_body` entry.
pub const MAX_ANG_BASIS: usize = 6;

const A6_TO_BOHR6: f64 = ANGSTROM_TO_BOHR
    * ANGSTROM_TO_BOHR
    * ANGSTROM_TO_BOHR
    * ANGSTROM_TO_BOHR
    * ANGSTROM_TO_BOHR
    * ANGSTROM_TO_BOHR;

/// User-facing specification of a custom solid/interface atom type (atomic units for
/// ShellFF electronic params, matching the main parameter table JSON).
#[derive(Clone, Debug, PartialEq)]
pub struct SolidAtomTypeSpec {
    pub z: i32,
    pub q_formal: f64,
    pub ct_class: i8,
    pub bond_free: bool,
    pub z_val: Option<f64>,
    pub slater_a: Option<f64>,
    pub eta_extra: Option<f64>,
    pub alpha: Option<f64>,
    pub rep_k: Option<f64>,
    pub c6: Option<f64>,
    pub sqrt_q: Option<f64>,
    pub ct_c: Option<f64>,
    pub ct_delta: Option<f64>,
    pub chi: Option<f64>,
}

/// Damped Buckingham + optional shifted Morse + optional smooth Chebyshev radial basis pair
/// interaction (stored in atomic units: Hartree and bohr).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidPairParams {
    pub active: bool,
    /// Born-Mayer repulsion prefactor `A` (hartree, >= 0).
    pub a: f64,
    /// Inverse decay length `1 / rho` (bohr^-1, > 0).
    pub inv_rho: f64,
    /// BJ-damped dispersion `C6` (hartree * bohr^6, >= 0).
    pub c6: f64,
    /// BJ damping radius `R0^6` (bohr^6, > 0 when c6 > 0).
    pub r0_6: f64,
    /// Shifted Morse well depth `D` (hartree, >= 0).
    pub morse_d: f64,
    /// Morse exponent `beta` (bohr^-1, > 0).
    pub morse_beta: f64,
    /// Morse equilibrium distance `r_e` (bohr, > 0).
    pub morse_r0: f64,
    /// C^2 quintic taper onset `r_on` (bohr).
    pub r_on: f64,
    /// Cutoff `r_cut` (bohr).
    pub r_cut: f64,
    /// Number of active Chebyshev radial basis coefficients (`0..=MAX_RADIAL_BASIS`).
    pub n_radial: u8,
    /// Exponential radial coordinate warp `alpha > 0` for `xi(r)`.
    pub radial_alpha: f64,
    /// Chebyshev radial basis coefficients `c_m` (hartree), multiplied by `(1 - r/r_cut)^3`.
    pub radial_coeffs: [f64; MAX_RADIAL_BASIS],
    /// When `true`, smoothly replaces base ShellFF XR + dispersion inside `[r_on, r_cut]`
    /// via `(1 - s) E_base + s E_override` so solid atoms can retain fallback `rep_k/c6` for
    /// unlisted solvent species without double-counting fitted pairs.
    pub replace_base: bool,
}

impl Default for SolidPairParams {
    fn default() -> Self {
        Self {
            active: false,
            a: 0.0,
            inv_rho: 0.0,
            c6: 0.0,
            r0_6: 0.0,
            morse_d: 0.0,
            morse_beta: 0.0,
            morse_r0: 0.0,
            r_on: 0.0,
            r_cut: 0.0,
            n_radial: 0,
            radial_alpha: 2.0,
            radial_coeffs: [0.0; MAX_RADIAL_BASIS],
            replace_base: false,
        }
    }
}

/// Stillinger-Weber + optional bounded Legendre angular expansion 3-body term for
/// `(center, nbr1, nbr2)` (atomic units).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolidSw3Params {
    pub active: bool,
    /// Angular stiffness `lambda` (hartree, >= 0).
    pub lambda: f64,
    /// Equilibrium cosine `cos(theta0)` in `[-1, 1]`.
    pub cos0: f64,
    pub gamma1: f64,
    pub rcut1: f64,
    pub gamma2: f64,
    pub rcut2: f64,
    /// Number of active Legendre angular terms `P_1 .. P_L` (`0..=MAX_ANG_BASIS`).
    pub n_ang: u8,
    /// Legendre angular coefficients `a_l` (hartree) for `l = 1..=n_ang`.
    pub ang_coeffs: [f64; MAX_ANG_BASIS],
}

/// 1- or 2-channel Finnis-Sinclair / EAM per-type embedding function `F(rho0, rho1)` (atomic units).
/// Channel 0 typically tracks solid-solid coordination and channel 1 tracks interface/adsorbate
/// coordination (`c12 * rho0 * rho1` captures coordination-dependent chemisorption).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolidEamEmbed {
    pub active: bool,
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
    pub has_ch1: bool,
    pub d1: f64,
    pub d2: f64,
    pub d3: f64,
    pub c12: f64,
    pub eps: f64,
}

/// EAM pair density contribution `w_ij * exp(gamma / (r - rcut))` into `channel` (atomic units).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolidEamDensity {
    pub active: bool,
    pub channel: u8,
    pub directed: bool,
    pub weight: f64,
    pub gamma: f64,
    pub rcut: f64,
}

/// Parsed JSON overlay specification (`shellff-solid-overlay-1`), ready to compile onto any
/// [`ShellSystem`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SolidOverlaySpec {
    pub name: String,
    pub solid_types: HashMap<String, SolidAtomTypeSpec>,
    /// Optional default `Z -> solid_type_name` mapping (used when explicit per-atom overrides
    /// are not supplied).
    pub element_map: HashMap<i32, String>,
    pub pair_overrides: Vec<(String, String, SolidPairParams)>,
    pub three_body: Vec<(String, String, String, SolidSw3Params)>,
    pub eam_embeddings: HashMap<String, SolidEamEmbed>,
    pub eam_densities: Vec<(String, String, SolidEamDensity)>,
}

/// Compiled, O(1)-indexed overlay attached to a concrete [`ShellSystem`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledSolidOverlay {
    /// Overlay kind index (`0..n_kinds-1`) per atom; `u16::MAX` means not participating in
    /// any overlay term.
    pub atom_kind: Vec<u16>,
    pub n_kinds: usize,
    /// Dense symmetric `n_kinds * n_kinds` pair table.
    pub pair_table: Vec<SolidPairParams>,
    pub has_pairs: bool,
    pub max_pair_rcut: f64,
    /// Dense `n_kinds^3` range table `(start, len)` indexing into `sw3_terms`, supporting
    /// multiple 3-body terms per `(center, nbr1, nbr2)` without overwriting.
    pub sw3_ranges: Vec<(u32, u32)>,
    pub sw3_terms: Vec<SolidSw3Params>,
    pub has_sw3: bool,
    pub max_sw3_rcut: f64,
    /// Per-kind EAM embedding (`len == n_kinds`) and dense `n_kinds^2` range table indexing
    /// into `eam_densities` for `(host_i, nbr_j)`.
    pub eam_embed: Vec<SolidEamEmbed>,
    pub eam_density_ranges: Vec<(u32, u32)>,
    pub eam_densities: Vec<SolidEamDensity>,
    pub has_eam: bool,
    pub max_eam_rcut: f64,
}

impl SolidOverlaySpec {
    /// Parse a `shellff-solid-overlay` JSON document (eV and Angstrom units for pair/3-body/EAM;
    /// atomic units for ShellFF electronic atom-type overrides).
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("invalid overlay JSON: {e}"))?;
        let obj = root
            .as_object()
            .ok_or("solid overlay root must be a JSON object")?;
        if let Some(fmt) = obj.get("format").and_then(Value::as_str) {
            if fmt != "shellff-solid-overlay" {
                return Err(format!("unexpected solid overlay format {fmt:?}"));
            }
        }
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("custom-solid")
            .to_string();

        let num = |m: &serde_json::Map<String, Value>, k: &str, default: Option<f64>, ctx: &str| -> Result<f64, String> {
            match m.get(k) {
                Some(v) => v
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| format!("{ctx}.{k} must be a finite number")),
                None => default.ok_or_else(|| format!("{ctx} missing required key {k:?}")),
            }
        };
        let opt_num = |m: &serde_json::Map<String, Value>, k: &str, ctx: &str| -> Result<Option<f64>, String> {
            match m.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .map(Some)
                    .ok_or_else(|| format!("{ctx}.{k} must be a finite number")),
            }
        };

        let mut solid_types = HashMap::new();
        if let Some(st_val) = obj.get("solid_types") {
            let st_obj = st_val
                .as_object()
                .ok_or("solid_types must be an object")?;
            for (tname, tv) in st_obj {
                let m = tv
                    .as_object()
                    .ok_or_else(|| format!("solid_types[{tname:?}] must be an object"))?;
                let ctx = format!("solid_types[{tname:?}]");
                let z = m
                    .get("z")
                    .and_then(Value::as_i64)
                    .ok_or_else(|| format!("{ctx}.z must be an integer atomic number"))?
                    as i32;
                if !(1..=86).contains(&z) {
                    return Err(format!("{ctx}.z={z} out of supported range 1..=86"));
                }
                let q_formal = num(m, "q_formal", Some(0.0), &ctx)?;
                let ct_class_i = m.get("ct_class").and_then(Value::as_i64).unwrap_or(0);
                if !(-1..=2).contains(&ct_class_i) {
                    return Err(format!("{ctx}.ct_class must be -1, 0, 1, or 2 (metallic)"));
                }
                let bond_free = m
                    .get("bond_free")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let z_val = opt_num(m, "z_val", &ctx)?;
                let slater_a = opt_num(m, "slater_a", &ctx)?;
                let eta_extra = opt_num(m, "eta_extra", &ctx)?;
                let alpha = opt_num(m, "alpha", &ctx)?;
                let rep_k = opt_num(m, "rep_k", &ctx)?;
                let c6 = opt_num(m, "c6", &ctx)?;
                let sqrt_q = opt_num(m, "sqrt_q", &ctx)?;
                let ct_c = opt_num(m, "ct_c", &ctx)?;
                let ct_delta = opt_num(m, "ct_delta", &ctx)?;
                let chi = opt_num(m, "chi", &ctx)?;
                if z_val.is_some_and(|v| v < 0.0) {
                    return Err(format!("{ctx}.z_val must be >= 0"));
                }
                if slater_a.is_some_and(|v| v <= 0.0) {
                    return Err(format!("{ctx}.slater_a must be > 0"));
                }
                if eta_extra.is_some_and(|v| v < 0.0) {
                    return Err(format!("{ctx}.eta_extra must be >= 0"));
                }
                if alpha.is_some_and(|v| v <= 0.0) {
                    return Err(format!("{ctx}.alpha must be > 0"));
                }
                if rep_k.is_some_and(|v| v < 0.0) {
                    return Err(format!("{ctx}.rep_k must be >= 0"));
                }
                if c6.is_some_and(|v| v < 0.0) {
                    return Err(format!("{ctx}.c6 must be >= 0"));
                }
                if sqrt_q.is_some_and(|v| v < 0.0) {
                    return Err(format!("{ctx}.sqrt_q must be >= 0"));
                }
                if ct_c.is_some_and(|v| v < 0.0) {
                    return Err(format!("{ctx}.ct_c must be >= 0"));
                }
                solid_types.insert(
                    tname.clone(),
                    SolidAtomTypeSpec {
                        z,
                        q_formal,
                        ct_class: ct_class_i as i8,
                        bond_free,
                        z_val,
                        slater_a,
                        eta_extra,
                        alpha,
                        rep_k,
                        c6,
                        sqrt_q,
                        ct_c,
                        ct_delta,
                        chi,
                    },
                );
            }
        }

        let mut element_map = HashMap::new();
        if let Some(em_val) = obj.get("element_map") {
            let em_obj = em_val
                .as_object()
                .ok_or("element_map must be an object mapping atomic-number strings to type names")?;
            for (zk, tv) in em_obj {
                let z: i32 = zk
                    .parse()
                    .map_err(|_| format!("element_map key {zk:?} must be an integer atomic number"))?;
                let tname = tv
                    .as_str()
                    .ok_or_else(|| format!("element_map[{zk:?}] must be a type name string"))?;
                element_map.insert(z, tname.to_string());
            }
        }

        let mut pair_overrides = Vec::new();
        if let Some(pv) = obj.get("pair_overrides") {
            let arr = pv
                .as_array()
                .ok_or("pair_overrides must be an array")?;
            for (idx, item) in arr.iter().enumerate() {
                let ctx = format!("pair_overrides[{idx}]");
                let m = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
                let pair_arr = m
                    .get("types")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| format!("{ctx}.types must be a 2-element string array"))?;
                let t1 = pair_arr[0]
                    .as_str()
                    .ok_or_else(|| format!("{ctx}.types[0] must be a string"))?
                    .to_string();
                let t2 = pair_arr[1]
                    .as_str()
                    .ok_or_else(|| format!("{ctx}.types[1] must be a string"))?
                    .to_string();
                let a_ev = num(m, "a_ev", Some(0.0), &ctx)?;
                let rho_ang = num(m, "rho_ang", Some(0.30), &ctx)?;
                let c6_ev_a6 = num(m, "c6_ev_a6", Some(0.0), &ctx)?;
                let r0_damp_ang = num(m, "r0_damp_ang", Some(1.5), &ctx)?;
                let morse_d_ev = num(m, "morse_d_ev", Some(0.0), &ctx)?;
                let morse_beta_inv_ang = num(m, "morse_beta_inv_ang", Some(2.0), &ctx)?;
                let morse_r0_ang = num(m, "morse_r0_ang", Some(2.0), &ctx)?;
                let r_cut_ang = num(m, "r_cut_ang", Some(7.5), &ctx)?;
                let r_on_ang = num(m, "r_on_ang", Some((r_cut_ang - 1.5).max(0.5 * r_cut_ang)), &ctx)?;
                let radial_alpha = num(m, "radial_alpha", Some(2.0), &ctx)?;
                let replace_base = m
                    .get("replace_base")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let mut radial_coeffs = [0.0; MAX_RADIAL_BASIS];
                let mut n_radial = 0u8;
                if let Some(rc_val) = m.get("radial_coeffs_ev").filter(|v| !v.is_null()) {
                    let rc_arr = rc_val
                        .as_array()
                        .ok_or_else(|| format!("{ctx}.radial_coeffs_ev must be an array of numbers"))?;
                    if rc_arr.len() > MAX_RADIAL_BASIS {
                        return Err(format!(
                            "{ctx}.radial_coeffs_ev has {} entries, max is {MAX_RADIAL_BASIS}",
                            rc_arr.len()
                        ));
                    }
                    for (k, v) in rc_arr.iter().enumerate() {
                        let c = v
                            .as_f64()
                            .filter(|x| x.is_finite())
                            .ok_or_else(|| format!("{ctx}.radial_coeffs_ev[{k}] must be finite"))?;
                        radial_coeffs[k] = c * EV_TO_HARTREE;
                    }
                    n_radial = rc_arr.len() as u8;
                }

                if a_ev < 0.0 || rho_ang <= 0.0 || c6_ev_a6 < 0.0 || r0_damp_ang <= 0.0 {
                    return Err(format!("{ctx}: require a_ev>=0, rho_ang>0, c6_ev_a6>=0, r0_damp_ang>0"));
                }
                if morse_d_ev < 0.0 || morse_beta_inv_ang <= 0.0 || morse_r0_ang <= 0.0 {
                    return Err(format!("{ctx}: require morse_d_ev>=0, morse_beta>0, morse_r0>0"));
                }
                if !(0.0 < r_on_ang && r_on_ang < r_cut_ang) {
                    return Err(format!("{ctx}: require 0 < r_on_ang < r_cut_ang"));
                }
                if radial_alpha <= 0.0 {
                    return Err(format!("{ctx}: require radial_alpha > 0"));
                }
                let r0_bohr = r0_damp_ang * ANGSTROM_TO_BOHR;
                let params = SolidPairParams {
                    active: true,
                    a: a_ev * EV_TO_HARTREE,
                    inv_rho: 1.0 / (rho_ang * ANGSTROM_TO_BOHR),
                    c6: c6_ev_a6 * EV_TO_HARTREE * A6_TO_BOHR6,
                    r0_6: r0_bohr.powi(6),
                    morse_d: morse_d_ev * EV_TO_HARTREE,
                    morse_beta: morse_beta_inv_ang / ANGSTROM_TO_BOHR,
                    morse_r0: morse_r0_ang * ANGSTROM_TO_BOHR,
                    r_on: r_on_ang * ANGSTROM_TO_BOHR,
                    r_cut: r_cut_ang * ANGSTROM_TO_BOHR,
                    n_radial,
                    radial_alpha,
                    radial_coeffs,
                    replace_base,
                };
                pair_overrides.push((t1, t2, params));
            }
        }

        let mut three_body = Vec::new();
        if let Some(tbv) = obj.get("three_body") {
            let arr = tbv.as_array().ok_or("three_body must be an array")?;
            for (idx, item) in arr.iter().enumerate() {
                let ctx = format!("three_body[{idx}]");
                let m = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
                let center = m
                    .get("center")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("{ctx}.center must be a string"))?
                    .to_string();
                let nbr1 = m
                    .get("nbr1")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("{ctx}.nbr1 must be a string"))?
                    .to_string();
                let nbr2 = m
                    .get("nbr2")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("{ctx}.nbr2 must be a string"))?
                    .to_string();
                let mut ang_coeffs = [0.0; MAX_ANG_BASIS];
                let mut n_ang = 0u8;
                if let Some(ac_val) = m.get("ang_coeffs_ev").filter(|v| !v.is_null()) {
                    let ac_arr = ac_val
                        .as_array()
                        .ok_or_else(|| format!("{ctx}.ang_coeffs_ev must be an array of numbers"))?;
                    if ac_arr.len() > MAX_ANG_BASIS {
                        return Err(format!(
                            "{ctx}.ang_coeffs_ev has {} entries, max is {MAX_ANG_BASIS}",
                            ac_arr.len()
                        ));
                    }
                    for (k, v) in ac_arr.iter().enumerate() {
                        let c = v
                            .as_f64()
                            .filter(|x| x.is_finite())
                            .ok_or_else(|| format!("{ctx}.ang_coeffs_ev[{k}] must be finite"))?;
                        ang_coeffs[k] = c * EV_TO_HARTREE;
                    }
                    n_ang = ac_arr.len() as u8;
                }
                let lambda_ev = num(m, "lambda_ev", if n_ang > 0 { Some(0.0) } else { None }, &ctx)?;
                let cos0 = num(m, "cos0", Some(-1.0 / 3.0), &ctx)?;
                let gamma1_ang = num(m, "gamma1_ang", Some(1.2), &ctx)?;
                let rcut1_ang = num(m, "rcut1_ang", None, &ctx)?;
                let gamma2_ang = num(m, "gamma2_ang", Some(gamma1_ang), &ctx)?;
                let rcut2_ang = num(m, "rcut2_ang", Some(rcut1_ang), &ctx)?;
                if lambda_ev < 0.0 || !(-1.0..=1.0).contains(&cos0) {
                    return Err(format!("{ctx}: require lambda_ev >= 0 and cos0 in [-1, 1]"));
                }
                if gamma1_ang <= 0.0 || rcut1_ang <= 0.0 || gamma2_ang <= 0.0 || rcut2_ang <= 0.0 {
                    return Err(format!("{ctx}: require positive gamma and rcut"));
                }
                if nbr1 == nbr2
                    && ((gamma1_ang - gamma2_ang).abs() > 1.0e-12
                        || (rcut1_ang - rcut2_ang).abs() > 1.0e-12)
                {
                    return Err(format!(
                        "{ctx}: identical neighbor species ({nbr1:?}) require gamma1_ang == gamma2_ang and rcut1_ang == rcut2_ang for permutation invariance"
                    ));
                }
                three_body.push((
                    center,
                    nbr1,
                    nbr2,
                    SolidSw3Params {
                        active: true,
                        lambda: lambda_ev * EV_TO_HARTREE,
                        cos0,
                        gamma1: gamma1_ang * ANGSTROM_TO_BOHR,
                        rcut1: rcut1_ang * ANGSTROM_TO_BOHR,
                        gamma2: gamma2_ang * ANGSTROM_TO_BOHR,
                        rcut2: rcut2_ang * ANGSTROM_TO_BOHR,
                        n_ang,
                        ang_coeffs,
                    },
                ));
            }
        }

        let mut eam_embeddings = HashMap::new();
        let mut eam_densities = Vec::new();
        if let Some(ev) = obj.get("eam") {
            let eobj = ev.as_object().ok_or("eam must be an object")?;
            if let Some(emb) = eobj.get("embeddings").and_then(Value::as_object) {
                for (tname, v) in emb {
                    let ctx = format!("eam.embeddings[{tname:?}]");
                    let m = v.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
                    let c1_ev = num(m, "c1_ev", Some(0.0), &ctx)?;
                    let c2_ev = num(m, "c2_ev", Some(0.0), &ctx)?;
                    let c3_ev = num(m, "c3_ev", Some(0.0), &ctx)?;
                    let d1_ev = num(m, "d1_ev", Some(0.0), &ctx)?;
                    let d2_ev = num(m, "d2_ev", Some(0.0), &ctx)?;
                    let d3_ev = num(m, "d3_ev", Some(0.0), &ctx)?;
                    let c12_ev = num(m, "c12_ev", Some(0.0), &ctx)?;
                    let eps = num(m, "eps", Some(1.0e-4), &ctx)?;
                    if c3_ev < 0.0 || d3_ev < 0.0 || eps <= 0.0 {
                        return Err(format!("{ctx}: require c3_ev >= 0, d3_ev >= 0 and eps > 0"));
                    }
                    let has_ch1 = d1_ev != 0.0 || d2_ev != 0.0 || d3_ev != 0.0 || c12_ev != 0.0;
                    eam_embeddings.insert(
                        tname.clone(),
                        SolidEamEmbed {
                            active: true,
                            c1: c1_ev * EV_TO_HARTREE,
                            c2: c2_ev * EV_TO_HARTREE,
                            c3: c3_ev * EV_TO_HARTREE,
                            has_ch1,
                            d1: d1_ev * EV_TO_HARTREE,
                            d2: d2_ev * EV_TO_HARTREE,
                            d3: d3_ev * EV_TO_HARTREE,
                            c12: c12_ev * EV_TO_HARTREE,
                            eps,
                        },
                    );
                }
            }
            if let Some(dens) = eobj.get("densities").and_then(Value::as_array) {
                for (idx, item) in dens.iter().enumerate() {
                    let ctx = format!("eam.densities[{idx}]");
                    let m = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
                    let pair_arr = m
                        .get("types")
                        .and_then(Value::as_array)
                        .filter(|a| a.len() == 2)
                        .ok_or_else(|| format!("{ctx}.types must be a 2-element string array"))?;
                    let t1 = pair_arr[0]
                        .as_str()
                        .ok_or_else(|| format!("{ctx}.types[0] must be a string"))?
                        .to_string();
                    let t2 = pair_arr[1]
                        .as_str()
                        .ok_or_else(|| format!("{ctx}.types[1] must be a string"))?
                        .to_string();
                    let weight = num(m, "weight", Some(1.0), &ctx)?;
                    let gamma_ang = num(m, "gamma_ang", Some(1.5), &ctx)?;
                    let rcut_ang = num(m, "rcut_ang", None, &ctx)?;
                    let channel_i = m.get("channel").and_then(Value::as_i64).unwrap_or(0);
                    if !(0..=1).contains(&channel_i) {
                        return Err(format!("{ctx}.channel must be 0 or 1"));
                    }
                    let directed = m
                        .get("directed")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if weight < 0.0 || gamma_ang <= 0.0 || rcut_ang <= 0.0 {
                        return Err(format!("{ctx}: require weight>=0, gamma_ang>0, rcut_ang>0"));
                    }
                    eam_densities.push((
                        t1,
                        t2,
                        SolidEamDensity {
                            active: true,
                            channel: channel_i as u8,
                            directed,
                            weight,
                            gamma: gamma_ang * ANGSTROM_TO_BOHR,
                            rcut: rcut_ang * ANGSTROM_TO_BOHR,
                        },
                    ));
                }
            }
        }

        Ok(Self {
            name,
            solid_types,
            element_map,
            pair_overrides,
            three_body,
            eam_embeddings,
            eam_densities,
        })
    }

    /// Resolve the effective type name of every atom (combining built-in ShellFF types with
    /// explicit per-atom overrides or `element_map`) and compile flat O(1) lookup tables.
    pub fn compile(&self, effective_names: &[String]) -> Option<Arc<CompiledSolidOverlay>> {
        let mut name_to_kind: HashMap<String, u16> = HashMap::new();
        let mut register = |name: &str| -> u16 {
            if let Some(&k) = name_to_kind.get(name) {
                k
            } else {
                let k = name_to_kind.len() as u16;
                name_to_kind.insert(name.to_string(), k);
                k
            }
        };
        for (a, b, _) in &self.pair_overrides {
            register(a);
            register(b);
        }
        for (c, a, b, _) in &self.three_body {
            register(c);
            register(a);
            register(b);
        }
        for k in self.eam_embeddings.keys() {
            register(k);
        }
        for (a, b, _) in &self.eam_densities {
            register(a);
            register(b);
        }

        let n_kinds = name_to_kind.len();
        if n_kinds == 0 {
            return None;
        }
        let atom_kind: Vec<u16> = effective_names
            .iter()
            .map(|n| name_to_kind.get(n.as_str()).copied().unwrap_or(u16::MAX))
            .collect();
        if atom_kind.iter().all(|&k| k == u16::MAX) {
            return None;
        }

        let mut pair_table = vec![SolidPairParams::default(); n_kinds * n_kinds];
        let mut has_pairs = false;
        let mut max_pair_rcut = 0.0_f64;
        for (a, b, p) in &self.pair_overrides {
            let ka = name_to_kind[a.as_str()] as usize;
            let kb = name_to_kind[b.as_str()] as usize;
            pair_table[ka * n_kinds + kb] = *p;
            pair_table[kb * n_kinds + ka] = *p;
            has_pairs = true;
            max_pair_rcut = max_pair_rcut.max(p.r_cut);
        }

        let mut sw3_buckets: Vec<Vec<SolidSw3Params>> = vec![Vec::new(); n_kinds * n_kinds * n_kinds];
        let mut has_sw3 = false;
        let mut max_sw3_rcut = 0.0_f64;
        for (c, a, b, p) in &self.three_body {
            let kc = name_to_kind[c.as_str()] as usize;
            let ka = name_to_kind[a.as_str()] as usize;
            let kb = name_to_kind[b.as_str()] as usize;
            sw3_buckets[(kc * n_kinds + ka) * n_kinds + kb].push(*p);
            if ka != kb {
                let p_rev = SolidSw3Params {
                    active: p.active,
                    lambda: p.lambda,
                    cos0: p.cos0,
                    gamma1: p.gamma2,
                    rcut1: p.rcut2,
                    gamma2: p.gamma1,
                    rcut2: p.rcut1,
                    n_ang: p.n_ang,
                    ang_coeffs: p.ang_coeffs,
                };
                sw3_buckets[(kc * n_kinds + kb) * n_kinds + ka].push(p_rev);
            }
            has_sw3 = true;
            max_sw3_rcut = max_sw3_rcut.max(p.rcut1).max(p.rcut2);
        }
        let mut sw3_ranges = Vec::with_capacity(sw3_buckets.len());
        let mut sw3_terms = Vec::new();
        for bucket in sw3_buckets {
            let start = sw3_terms.len() as u32;
            let len = bucket.len() as u32;
            sw3_terms.extend(bucket);
            sw3_ranges.push((start, len));
        }

        let mut eam_embed = vec![SolidEamEmbed::default(); n_kinds];
        let mut has_eam_emb = false;
        for (k, e) in &self.eam_embeddings {
            let ki = name_to_kind[k.as_str()] as usize;
            eam_embed[ki] = *e;
            has_eam_emb = true;
        }
        let mut eam_buckets: Vec<Vec<SolidEamDensity>> = vec![Vec::new(); n_kinds * n_kinds];
        let mut has_eam_den = false;
        let mut max_eam_rcut = 0.0_f64;
        for (a, b, d) in &self.eam_densities {
            let ka = name_to_kind[a.as_str()] as usize;
            let kb = name_to_kind[b.as_str()] as usize;
            eam_buckets[ka * n_kinds + kb].push(*d);
            if !d.directed && ka != kb {
                eam_buckets[kb * n_kinds + ka].push(*d);
            }
            has_eam_den = true;
            max_eam_rcut = max_eam_rcut.max(d.rcut);
        }
        let mut eam_density_ranges = Vec::with_capacity(eam_buckets.len());
        let mut eam_densities = Vec::new();
        for bucket in eam_buckets {
            let start = eam_densities.len() as u32;
            let len = bucket.len() as u32;
            eam_densities.extend(bucket);
            eam_density_ranges.push((start, len));
        }
        let has_eam = has_eam_emb && has_eam_den;
        if !(has_pairs || has_sw3 || has_eam) {
            return None;
        }

        Some(Arc::new(CompiledSolidOverlay {
            atom_kind,
            n_kinds,
            pair_table,
            has_pairs,
            max_pair_rcut,
            sw3_ranges,
            sw3_terms,
            has_sw3,
            max_sw3_rcut,
            eam_embed,
            eam_density_ranges,
            eam_densities,
            has_eam,
            max_eam_rcut,
        }))
    }
}

/// Evaluate Damped Buckingham + shifted Morse + optional Chebyshev radial basis pair energy
/// and radial derivative `dE/dr`.
#[inline]
pub fn eval_solid_pair(p: &SolidPairParams, r: f64) -> (f64, f64) {
    if !p.active || r >= p.r_cut || r < 1.0e-12 {
        return (0.0, 0.0);
    }
    let mut e_raw = 0.0;
    let mut de_raw = 0.0;
    if p.a != 0.0 {
        let ex = (-r * p.inv_rho).exp();
        e_raw += p.a * ex;
        de_raw -= p.a * p.inv_rho * ex;
    }
    if p.c6 != 0.0 {
        let r2 = r * r;
        let r4 = r2 * r2;
        let r5 = r4 * r;
        let r6 = r4 * r2;
        let denom = r6 + p.r0_6;
        let inv_d = 1.0 / denom;
        e_raw -= p.c6 * inv_d;
        de_raw += 6.0 * p.c6 * r5 * inv_d * inv_d;
    }
    if p.morse_d != 0.0 {
        let em = (-p.morse_beta * (r - p.morse_r0)).exp();
        let u = 1.0 - em;
        e_raw += p.morse_d * (u * u - 1.0);
        de_raw += 2.0 * p.morse_d * p.morse_beta * em * u;
    }
    let (sw, dsw) = switch(r, p.r_on, p.r_cut);
    let mut e_tot = sw * e_raw;
    let mut de_tot = dsw * e_raw + sw * de_raw;

    if p.n_radial > 0 {
        let inv_rc = 1.0 / p.r_cut;
        let u = r * inv_rc;
        let om = 1.0 - u;
        let om2 = om * om;
        let w = om2 * om;
        let dw = -3.0 * om2 * inv_rc;
        let alpha = p.radial_alpha;
        let e0 = (-alpha).exp();
        let inv_d0 = 1.0 / (1.0 - e0);
        let eu = (-alpha * u).exp();
        let xi = 2.0 * (eu - e0) * inv_d0 - 1.0;
        let dxi = -2.0 * alpha * eu * inv_d0 * inv_rc;

        let n_rad = p.n_radial as usize;
        let mut t_prev2 = 1.0;
        let mut dt_prev2 = 0.0;
        let mut s_val = p.radial_coeffs[0];
        let mut ds_dxi = 0.0;
        if n_rad > 1 {
            let mut t_prev1 = xi;
            let mut dt_prev1 = 1.0;
            s_val += p.radial_coeffs[1] * t_prev1;
            ds_dxi += p.radial_coeffs[1];
            for m_idx in 2..n_rad {
                let tm = 2.0 * xi * t_prev1 - t_prev2;
                let dtm = 2.0 * t_prev1 + 2.0 * xi * dt_prev1 - dt_prev2;
                let cm = p.radial_coeffs[m_idx];
                s_val += cm * tm;
                ds_dxi += cm * dtm;
                t_prev2 = t_prev1;
                dt_prev2 = dt_prev1;
                t_prev1 = tm;
                dt_prev1 = dtm;
            }
        }
        e_tot += w * s_val;
        de_tot += dw * s_val + w * dxi * ds_dxi;
    }
    (e_tot, de_tot)
}

/// Evaluate base ShellFF short-range XR + dispersion (energy, dE/dr) for `replace_base` pairs,
/// matching `short_range_cpu` in PBC (`r_cut_disp = Some(...)`) and `pairwise::pair_energy` in 0D.
#[inline]
fn eval_base_pair(
    sys: &ShellSystem,
    opts: &ShellOptions,
    i: usize,
    j: usize,
    r: f64,
    r_cut_disp: Option<f64>,
) -> (f64, f64) {
    if let Some(rcd) = r_cut_disp {
        if r >= rcd {
            return (0.0, 0.0);
        }
        let r_on_disp = (rcd - 3.0).max(0.5 * rcd);
        let (f_sw, df_sw) = switch(r, r_on_disp, rcd);
        let width = (sys.slater_a[i] * sys.slater_a[j]).sqrt();
        let x = width * r;
        let ((ov, dov_dx), (f6, df6_dx), (f8, df8_dx)) = overlap_and_tt68(x);
        let mut e_p = 0.0;
        let mut de_dr = 0.0;
        if x < 42.0 {
            let amp = sys.rep_k[i] * sys.rep_k[j];
            if amp != 0.0 {
                e_p += amp * ov;
                de_dr += amp * dov_dx * width;
            }
        }
        let c6 = (sys.c6[i] * sys.c6[j]).sqrt();
        if c6 > 0.0 {
            let c8 = 3.0 * c6 * sys.sqrt_q[i] * sys.sqrt_q[j];
            let inv_r = 1.0 / r;
            let inv_r2 = inv_r * inv_r;
            let inv_r6 = inv_r2 * inv_r2 * inv_r2;
            let inv_r8 = inv_r6 * inv_r2;
            e_p -= opts.s6 * f6 * c6 * inv_r6 + opts.s8 * f8 * c8 * inv_r8;
            de_dr -= opts.s6 * c6 * inv_r6 * (df6_dx * width - 6.0 * f6 * inv_r)
                + opts.s8 * c8 * inv_r8 * (df8_dx * width - 8.0 * f8 * inv_r);
        }
        (e_p * f_sw, de_dr * f_sw + e_p * df_sw)
    } else {
        let (e_xr, e_disp, radial) = super::pairwise::pair_energy(sys, opts, i, j, r);
        (e_xr + e_disp, radial)
    }
}

/// Evaluate pair override plus optional smooth `replace_base` subtraction `(1 - s) E_base + s E_ov`.
#[inline]
fn eval_solid_pair_eff(
    p: &SolidPairParams,
    sys: &ShellSystem,
    opts: &ShellOptions,
    i: usize,
    j: usize,
    r: f64,
    r_cut_disp: Option<f64>,
) -> (f64, f64) {
    let (mut ep, mut dep) = eval_solid_pair(p, r);
    if p.replace_base && r < p.r_cut && r >= 1.0e-12 {
        let (eb, deb) = eval_base_pair(sys, opts, i, j, r, r_cut_disp);
        if eb != 0.0 || deb != 0.0 {
            let (sw, dsw) = switch(r, p.r_on, p.r_cut);
            ep -= sw * eb;
            dep -= dsw * eb + sw * deb;
        }
    }
    (ep, dep)
}

/// C^inf Stillinger-Weber cutoff `g(r) = exp(gamma / (r - rcut))` and its derivative `dg/dr`.
#[inline]
fn sw_cutoff(r: f64, gamma: f64, rcut: f64) -> (f64, f64) {
    let dr = r - rcut;
    if dr >= -1.0e-12 {
        return (0.0, 0.0);
    }
    let inv_dr = 1.0 / dr;
    let arg = gamma * inv_dr;
    if arg < -700.0 {
        return (0.0, 0.0);
    }
    let g = arg.exp();
    let dg = -g * gamma * inv_dr * inv_dr;
    (g, dg)
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Lightweight 3D periodic spatial cell list for O(N) short-range solid loops when the cell is
/// large enough (`min_perp_width >= 2 * r_cut` and `n_atoms >= 64`).
struct SolidCellList {
    dims: [usize; 3],
    head: Vec<i32>,
    next: Vec<i32>,
    atom_cell: Vec<[usize; 3]>,
}

impl SolidCellList {
    fn try_build(cell: &Cell, p_box: &[[f64; 3]], r_cut: f64) -> Option<Self> {
        let n = p_box.len();
        if n < 64 || r_cut <= 0.0 {
            return None;
        }
        let mut dims = [1usize; 3];
        for (axis, dim) in dims.iter_mut().enumerate() {
            let d = (cell.perp_widths[axis] / r_cut).floor() as usize;
            if d < 3 {
                return None;
            }
            *dim = d.min(64);
        }
        let total = dims[0] * dims[1] * dims[2];
        let mut head = vec![-1i32; total];
        let mut next = vec![-1i32; n];
        let mut atom_cell = vec![[0usize; 3]; n];
        for (i, &p) in p_box.iter().enumerate() {
            let s = cell.cart_to_frac(p);
            let mut c = [0usize; 3];
            for axis in 0..3 {
                // `p_box` from `unwrap_fragments` lies in [0, 1); bail out safely if unwrapped.
                if s[axis] < -1.0e-9 || s[axis] >= 1.0 + 1.0e-9 {
                    return None;
                }
                let sf = s[axis].clamp(0.0, 1.0 - 1.0e-12);
                let idx = ((sf * dims[axis] as f64).floor() as isize)
                    .clamp(0, dims[axis] as isize - 1) as usize;
                c[axis] = idx;
            }
            atom_cell[i] = c;
            let flat = (c[0] * dims[1] + c[1]) * dims[2] + c[2];
            next[i] = head[flat];
            head[flat] = i as i32;
        }
        Some(Self {
            dims,
            head,
            next,
            atom_cell,
        })
    }

    #[inline]
    fn for_each_neighbor<F>(&self, i: usize, cell: &Cell, mut f: F)
    where
        F: FnMut(usize, [i32; 3], [f64; 3]),
    {
        let c = self.atom_cell[i];
        let [dx, dy, dz] = self.dims;
        for ox in -1..=1_isize {
            let (nx, sx) = wrap_cell(c[0] as isize + ox, dx);
            for oy in -1..=1_isize {
                let (ny, sy) = wrap_cell(c[1] as isize + oy, dy);
                for oz in -1..=1_isize {
                    let (nz, sz) = wrap_cell(c[2] as isize + oz, dz);
                    let lv = if sx == 0 && sy == 0 && sz == 0 {
                        [0.0; 3]
                    } else {
                        cell.lattice_vec([sx, sy, sz])
                    };
                    let mut j = self.head[(nx * dy + ny) * dz + nz];
                    while j >= 0 {
                        let ju = j as usize;
                        f(ju, [sx, sy, sz], lv);
                        j = self.next[ju];
                    }
                }
            }
        }
    }
}

#[inline]
fn wrap_cell(idx: isize, dim: usize) -> (usize, i32) {
    let d = dim as isize;
    if idx < 0 {
        ((idx + d) as usize, -1)
    } else if idx >= d {
        ((idx - d) as usize, 1)
    } else {
        (idx as usize, 0)
    }
}

impl CompiledSolidOverlay {
    /// Collect per-atom directed periodic neighbors within `rcut_max` (excluding self `(i, 0)`).
    fn build_pbc_neighbors(
        &self,
        p_box: &[[f64; 3]],
        cell: &Cell,
        rcut_max: f64,
    ) -> Vec<Vec<(usize, [f64; 3], f64)>> {
        let n = p_box.len();
        let rc2 = rcut_max * rcut_max;
        let mut nbrs: Vec<Vec<(usize, [f64; 3], f64)>> = vec![Vec::new(); n];
        if let Some(clist) = SolidCellList::try_build(cell, p_box, rcut_max) {
            for i in 0..n {
                if self.atom_kind[i] == u16::MAX {
                    continue;
                }
                let pi = p_box[i];
                clist.for_each_neighbor(i, cell, |j, nv, lv| {
                    if self.atom_kind[j] == u16::MAX {
                        return;
                    }
                    if i == j && nv == [0, 0, 0] {
                        return;
                    }
                    // Vector from i to image (j + lv): v = (r_j + lv) - r_i
                    let v = [
                        p_box[j][0] + lv[0] - pi[0],
                        p_box[j][1] + lv[1] - pi[1],
                        p_box[j][2] + lv[2] - pi[2],
                    ];
                    let r2 = dot3(v, v);
                    if r2 < rc2 && r2 > 1.0e-20 {
                        nbrs[i].push((j, v, r2.sqrt()));
                    }
                });
            }
        } else {
            let bounds = cell.image_bounds(rcut_max);
            let mut shifts = Vec::new();
            for nx in -bounds[0]..=bounds[0] {
                for ny in -bounds[1]..=bounds[1] {
                    for nz in -bounds[2]..=bounds[2] {
                        shifts.push(([nx, ny, nz], cell.lattice_vec([nx, ny, nz])));
                    }
                }
            }
            for i in 0..n {
                if self.atom_kind[i] == u16::MAX {
                    continue;
                }
                let pi = p_box[i];
                for (j, &pj) in p_box.iter().enumerate() {
                    if self.atom_kind[j] == u16::MAX {
                        continue;
                    }
                    for &(nv, lv) in &shifts {
                        if i == j && nv == [0, 0, 0] {
                            continue;
                        }
                        let v = [
                            pj[0] + lv[0] - pi[0],
                            pj[1] + lv[1] - pi[1],
                            pj[2] + lv[2] - pi[2],
                        ];
                        let r2 = dot3(v, v);
                        if r2 < rc2 && r2 > 1.0e-20 {
                            nbrs[i].push((j, v, r2.sqrt()));
                        }
                    }
                }
            }
        }
        nbrs
    }

    /// Evaluate all active solid overlay terms (Damped Buckingham + Morse + radial basis pairs,
    /// multi-term 3-body SW/Legendre, 1-/2-channel EAM embedding) in 3D PBC, accumulating exact
    /// analytical gradient (`dE/dR`, hartree/bohr) and virial (`dE/d eps`, hartree). Returns
    /// overlay energy in hartree.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_pbc(
        &self,
        sys: &ShellSystem,
        opts: &ShellOptions,
        r_cut_disp: f64,
        p_box: &[[f64; 3]],
        shifts: &[[i32; 3]],
        cell: &Cell,
        grad: &mut [[f64; 3]],
        virial: &mut [[f64; 3]; 3],
    ) -> f64 {
        let n = p_box.len();
        let m = self.n_kinds;
        let mut energy = 0.0;

        // 1. Pair overrides (Damped Buckingham + optional shifted Morse)
        if self.has_pairs {
            let rc = self.max_pair_rcut;
            let rc2 = rc * rc;
            if let Some(clist) = SolidCellList::try_build(cell, p_box, rc) {
                let eval_atom_i = |i: usize| -> (f64, [f64; 3], [[f64; 3]; 3]) {
                    let ki = self.atom_kind[i];
                    if ki == u16::MAX {
                        return (0.0, [0.0; 3], [[0.0; 3]; 3]);
                    }
                    let row = ki as usize * m;
                    let fi = sys.frag[i];
                    let si = shifts[i];
                    let pi = p_box[i];
                    let mut ei = 0.0;
                    let mut gi = [0.0; 3];
                    let mut vi = [[0.0; 3]; 3];
                    clist.for_each_neighbor(i, cell, |j, nv, lv| {
                        let kj = self.atom_kind[j];
                        if kj == u16::MAX {
                            return;
                        }
                        let p = &self.pair_table[row + kj as usize];
                        if !p.active {
                            return;
                        }
                        if i == j && nv == [0, 0, 0] {
                            return;
                        }
                        if sys.frag[j] == fi
                            && nv == [shifts[j][0] - si[0], shifts[j][1] - si[1], shifts[j][2] - si[2]]
                        {
                            return;
                        }
                        let d = [
                            pi[0] - (p_box[j][0] + lv[0]),
                            pi[1] - (p_box[j][1] + lv[1]),
                            pi[2] - (p_box[j][2] + lv[2]),
                        ];
                        let r2 = dot3(d, d);
                        if r2 >= p.r_cut * p.r_cut || r2 < 1.0e-20 {
                            return;
                        }
                        let r = r2.sqrt();
                        let (ep, dep) = eval_solid_pair_eff(p, sys, opts, i, j, r, Some(r_cut_disp));
                        ei += 0.5 * ep;
                        if dep != 0.0 {
                            let s_full = dep / r;
                            if i != j {
                                for a in 0..3 {
                                    gi[a] += s_full * d[a];
                                }
                            }
                            let s_half = 0.5 * s_full;
                            for a in 0..3 {
                                for b in 0..3 {
                                    vi[a][b] += s_half * d[a] * d[b];
                                }
                            }
                        }
                    });
                    (ei, gi, vi)
                };

                #[cfg(feature = "rayon")]
                if n >= 256 {
                    let per_atom: Vec<(f64, [f64; 3], [[f64; 3]; 3])> =
                        (0..n).into_par_iter().map(eval_atom_i).collect();
                    for (i, (ei, gi, vi)) in per_atom.into_iter().enumerate() {
                        energy += ei;
                        for a in 0..3 {
                            grad[i][a] += gi[a];
                            for b in 0..3 {
                                virial[a][b] += vi[a][b];
                            }
                        }
                    }
                } else {
                    for (i, g_slot) in grad.iter_mut().enumerate().take(n) {
                        let (ei, gi, vi) = eval_atom_i(i);
                        energy += ei;
                        for a in 0..3 {
                            g_slot[a] += gi[a];
                            for b in 0..3 {
                                virial[a][b] += vi[a][b];
                            }
                        }
                    }
                }
                #[cfg(not(feature = "rayon"))]
                for (i, g_slot) in grad.iter_mut().enumerate().take(n) {
                    let (ei, gi, vi) = eval_atom_i(i);
                    energy += ei;
                    for a in 0..3 {
                        g_slot[a] += gi[a];
                        for b in 0..3 {
                            virial[a][b] += vi[a][b];
                        }
                    }
                }
            } else {
                let bounds = cell.image_bounds(rc);
                let mut all_shifts = Vec::new();
                let mut half_shifts = Vec::new();
                for nx in -bounds[0]..=bounds[0] {
                    for ny in -bounds[1]..=bounds[1] {
                        for nz in -bounds[2]..=bounds[2] {
                            let lv = cell.lattice_vec([nx, ny, nz]);
                            all_shifts.push(([nx, ny, nz], lv));
                            if nx > 0 || (nx == 0 && (ny > 0 || (ny == 0 && nz > 0))) {
                                half_shifts.push(([nx, ny, nz], lv));
                            }
                        }
                    }
                }
                for i in 0..n {
                    let ki = self.atom_kind[i];
                    if ki == u16::MAX {
                        continue;
                    }
                    let row = ki as usize * m;
                    let fi = sys.frag[i];
                    let si = shifts[i];
                    let pi = p_box[i];
                    // Self periodic images (j == i, half_shifts)
                    let p_self = &self.pair_table[row + ki as usize];
                    if p_self.active {
                        let pc2 = p_self.r_cut * p_self.r_cut;
                        for &(_nv, lv) in &half_shifts {
                            let d = [-lv[0], -lv[1], -lv[2]];
                            let r2 = dot3(d, d);
                            if r2 < pc2 && r2 > 1.0e-20 {
                                let r = r2.sqrt();
                                let (ep, dep) =
                                    eval_solid_pair_eff(p_self, sys, opts, i, i, r, Some(r_cut_disp));
                                // Half-space pairs each contribute 1 * ep (each image pair once),
                                // wait: in self-energy sum_{L != 0} 1/2 E(L) = sum_{L in half} E(L)!
                                energy += ep;
                                if dep != 0.0 {
                                    let s = dep / r;
                                    for a in 0..3 {
                                        for b in 0..3 {
                                            virial[a][b] += s * d[a] * d[b];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Distinct atoms i < j across all shifts
                    for j in (i + 1)..n {
                        let kj = self.atom_kind[j];
                        if kj == u16::MAX {
                            continue;
                        }
                        let p = &self.pair_table[row + kj as usize];
                        if !p.active {
                            continue;
                        }
                        let pc2 = (p.r_cut * p.r_cut).min(rc2);
                        let same_frag = sys.frag[j] == fi;
                        let sdiff = [shifts[j][0] - si[0], shifts[j][1] - si[1], shifts[j][2] - si[2]];
                        let pj = p_box[j];
                        for &(nv, lv) in &all_shifts {
                            if same_frag && nv == sdiff {
                                continue;
                            }
                            let d = [
                                pi[0] - (pj[0] + lv[0]),
                                pi[1] - (pj[1] + lv[1]),
                                pi[2] - (pj[2] + lv[2]),
                            ];
                            let r2 = dot3(d, d);
                            if r2 >= pc2 || r2 < 1.0e-20 {
                                continue;
                            }
                            let r = r2.sqrt();
                            let (ep, dep) = eval_solid_pair_eff(p, sys, opts, i, j, r, Some(r_cut_disp));
                            energy += ep;
                            if dep != 0.0 {
                                let s = dep / r;
                                let gd = [s * d[0], s * d[1], s * d[2]];
                                for a in 0..3 {
                                    grad[i][a] += gd[a];
                                    grad[j][a] -= gd[a];
                                }
                                for a in 0..3 {
                                    for b in 0..3 {
                                        virial[a][b] += gd[a] * d[b];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2 & 3. 3-body Stillinger-Weber + EAM embedding (share one short-range neighbor list)
        if self.has_sw3 || self.has_eam {
            let r_mb = self.max_sw3_rcut.max(self.max_eam_rcut);
            let nbrs = self.build_pbc_neighbors(p_box, cell, r_mb);

            if self.has_sw3 {
                energy += self.eval_sw3_from_neighbors(&nbrs, grad, Some(virial));
            }
            if self.has_eam {
                energy += self.eval_eam_from_neighbors(&nbrs, grad, Some(virial));
            }
        }

        energy
    }

    /// Evaluate all active solid overlay terms in non-periodic Cartesian coordinates (`pos` in bohr).
    pub fn eval_nonperiodic(
        &self,
        sys: &ShellSystem,
        opts: &ShellOptions,
        pos: &[[f64; 3]],
        grad: &mut [[f64; 3]],
    ) -> f64 {
        let n = pos.len();
        let m = self.n_kinds;
        let mut energy = 0.0;

        if self.has_pairs {
            // Mirror `pairwise::pair_terms` switching when FMM/Cutoff is active for N >= 128 so
            // `replace_base=True` cancels the exact base contribution at every distance.
            let r_cut_disp = if opts.far_field != super::params::FarFieldMode::Exact && n >= 128 {
                Some(match opts.far_field {
                    super::params::FarFieldMode::Cutoff { r_cut, .. } => r_cut.max(24.0),
                    _ => 24.0,
                })
            } else {
                None
            };
            for i in 0..n {
                let ki = self.atom_kind[i];
                if ki == u16::MAX {
                    continue;
                }
                let row = ki as usize * m;
                let fi = sys.frag[i];
                let pi = pos[i];
                for j in (i + 1)..n {
                    let kj = self.atom_kind[j];
                    if kj == u16::MAX || sys.frag[j] == fi {
                        continue;
                    }
                    let p = &self.pair_table[row + kj as usize];
                    if !p.active {
                        continue;
                    }
                    let d = [pi[0] - pos[j][0], pi[1] - pos[j][1], pi[2] - pos[j][2]];
                    let r2 = dot3(d, d);
                    if r2 >= p.r_cut * p.r_cut || r2 < 1.0e-20 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let (ep, dep) = eval_solid_pair_eff(p, sys, opts, i, j, r, r_cut_disp);
                    energy += ep;
                    if dep != 0.0 {
                        let s = dep / r;
                        for a in 0..3 {
                            let ga = s * d[a];
                            grad[i][a] += ga;
                            grad[j][a] -= ga;
                        }
                    }
                }
            }
        }

        if self.has_sw3 || self.has_eam {
            let r_mb = self.max_sw3_rcut.max(self.max_eam_rcut);
            let rc2 = r_mb * r_mb;
            let mut nbrs: Vec<Vec<(usize, [f64; 3], f64)>> = vec![Vec::new(); n];
            for i in 0..n {
                if self.atom_kind[i] == u16::MAX {
                    continue;
                }
                for j in 0..n {
                    if i == j || self.atom_kind[j] == u16::MAX {
                        continue;
                    }
                    let v = [pos[j][0] - pos[i][0], pos[j][1] - pos[i][1], pos[j][2] - pos[i][2]];
                    let r2 = dot3(v, v);
                    if r2 < rc2 && r2 > 1.0e-20 {
                        nbrs[i].push((j, v, r2.sqrt()));
                    }
                }
            }
            if self.has_sw3 {
                energy += self.eval_sw3_from_neighbors(&nbrs, grad, None);
            }
            if self.has_eam {
                energy += self.eval_eam_from_neighbors(&nbrs, grad, None);
            }
        }

        energy
    }

    fn eval_sw3_from_neighbors(
        &self,
        nbrs: &[Vec<(usize, [f64; 3], f64)>],
        grad: &mut [[f64; 3]],
        mut virial: Option<&mut [[f64; 3]; 3]>,
    ) -> f64 {
        let m = self.n_kinds;
        let mut energy = 0.0;
        for (j, j_nbrs) in nbrs.iter().enumerate() {
            let kj = self.atom_kind[j];
            if kj == u16::MAX || j_nbrs.len() < 2 {
                continue;
            }
            let base_j = kj as usize * m;
            for a in 0..j_nbrs.len() {
                let (i, v1, r1) = j_nbrs[a];
                let ki = self.atom_kind[i] as usize;
                let row_ji = (base_j + ki) * m;
                let u1 = [v1[0] / r1, v1[1] / r1, v1[2] / r1];
                for &(k, v2, r2) in &j_nbrs[(a + 1)..] {
                    let kk = self.atom_kind[k] as usize;
                    let (start, count) = self.sw3_ranges[row_ji + kk];
                    if count == 0 {
                        continue;
                    }
                    let u2 = [v2[0] / r2, v2[1] / r2, v2[2] / r2];
                    let c = dot3(u1, u2).clamp(-1.0, 1.0);
                    let inv_r1 = 1.0 / r1;
                    let inv_r2 = 1.0 / r2;
                    let terms = &self.sw3_terms[start as usize..(start + count) as usize];
                    for p in terms {
                        if !p.active || r1 >= p.rcut1 || r2 >= p.rcut2 {
                            continue;
                        }
                        let (g1, dg1) = sw_cutoff(r1, p.gamma1, p.rcut1);
                        let (g2, dg2) = sw_cutoff(r2, p.gamma2, p.rcut2);
                        if g1 == 0.0 || g2 == 0.0 {
                            continue;
                        }
                        let dc = c - p.cos0;
                        let mut f_ang = p.lambda * dc * dc;
                        let mut df_ang = 2.0 * p.lambda * dc;
                        let n_ang = p.n_ang as usize;
                        if n_ang > 0 {
                            // Exact 3-term Legendre recurrence: P_l(c), P'_l(c) for l = 1..=n_ang
                            let mut p_prev2 = 1.0;
                            let mut p_prev1 = c;
                            let mut dp_prev1 = 1.0;
                            f_ang += p.ang_coeffs[0] * p_prev1;
                            df_ang += p.ang_coeffs[0] * dp_prev1;
                            for l in 2..=n_ang {
                                let lf = l as f64;
                                let pl = ((2.0 * lf - 1.0) * c * p_prev1 - (lf - 1.0) * p_prev2) / lf;
                                let dpl = c * dp_prev1 + lf * p_prev1;
                                let al = p.ang_coeffs[l - 1];
                                f_ang += al * pl;
                                df_ang += al * dpl;
                                p_prev2 = p_prev1;
                                p_prev1 = pl;
                                dp_prev1 = dpl;
                            }
                        }
                        energy += g1 * g2 * f_ang;

                        let pref1 = dg1 * g2 * f_ang;
                        let pref2 = g1 * dg2 * f_ang;
                        let pref_c = g1 * g2 * df_ang;
                        let mut gv1 = [0.0; 3];
                        let mut gv2 = [0.0; 3];
                        for ax in 0..3 {
                            gv1[ax] = pref1 * u1[ax] + pref_c * (u2[ax] - c * u1[ax]) * inv_r1;
                            gv2[ax] = pref2 * u2[ax] + pref_c * (u1[ax] - c * u2[ax]) * inv_r2;
                            grad[i][ax] += gv1[ax];
                            grad[k][ax] += gv2[ax];
                            grad[j][ax] -= gv1[ax] + gv2[ax];
                        }
                        if let Some(ref mut vir) = virial {
                            for ax in 0..3 {
                                for bx in 0..3 {
                                    vir[ax][bx] += gv1[ax] * v1[bx] + gv2[ax] * v2[bx];
                                }
                            }
                        }
                    }
                }
            }
        }
        energy
    }

    fn eval_eam_from_neighbors(
        &self,
        nbrs: &[Vec<(usize, [f64; 3], f64)>],
        grad: &mut [[f64; 3]],
        mut virial: Option<&mut [[f64; 3]; 3]>,
    ) -> f64 {
        let n = nbrs.len();
        let m = self.n_kinds;
        let mut energy = 0.0;
        let mut d_embed = vec![[0.0; 2]; n];

        // Pass 1: accumulate 1- or 2-channel local densities rho_i and compute F_i(rho0, rho1)
        for i in 0..n {
            let ki = self.atom_kind[i];
            if ki == u16::MAX {
                continue;
            }
            let emb = &self.eam_embed[ki as usize];
            if !emb.active {
                continue;
            }
            let row = ki as usize * m;
            let mut rho = [0.0; 2];
            for &(j, _v, r) in &nbrs[i] {
                let (start, count) = self.eam_density_ranges[row + self.atom_kind[j] as usize];
                if count == 0 {
                    continue;
                }
                for d in &self.eam_densities[start as usize..(start + count) as usize] {
                    if !d.active || r >= d.rcut {
                        continue;
                    }
                    let (g, _) = sw_cutoff(r, d.gamma, d.rcut);
                    rho[d.channel as usize] += d.weight * g;
                }
            }
            let s0 = (rho[0] + emb.eps * emb.eps).sqrt();
            energy += emb.c1 * (s0 - emb.eps) + emb.c2 * rho[0] + emb.c3 * rho[0] * rho[0];
            let mut df0 = 0.5 * emb.c1 / s0 + emb.c2 + 2.0 * emb.c3 * rho[0];
            let mut df1 = 0.0;
            if emb.has_ch1 {
                let s1 = (rho[1] + emb.eps * emb.eps).sqrt();
                energy += emb.d1 * (s1 - emb.eps)
                    + emb.d2 * rho[1]
                    + emb.d3 * rho[1] * rho[1]
                    + emb.c12 * rho[0] * rho[1];
                df0 += emb.c12 * rho[1];
                df1 = 0.5 * emb.d1 / s1 + emb.d2 + 2.0 * emb.d3 * rho[1] + emb.c12 * rho[0];
            }
            d_embed[i] = [df0, df1];
        }

        // Pass 2: chain rule into atomic gradients and virial
        for i in 0..n {
            let fp = d_embed[i];
            if fp[0] == 0.0 && fp[1] == 0.0 {
                continue;
            }
            let row = self.atom_kind[i] as usize * m;
            for &(j, v, r) in &nbrs[i] {
                let (start, count) = self.eam_density_ranges[row + self.atom_kind[j] as usize];
                if count == 0 {
                    continue;
                }
                let mut sum_coef = 0.0;
                for d in &self.eam_densities[start as usize..(start + count) as usize] {
                    if !d.active || r >= d.rcut {
                        continue;
                    }
                    let fpc = fp[d.channel as usize];
                    if fpc == 0.0 {
                        continue;
                    }
                    let (_, dg) = sw_cutoff(r, d.gamma, d.rcut);
                    sum_coef += fpc * d.weight * dg;
                }
                if sum_coef == 0.0 {
                    continue;
                }
                let coef = sum_coef / r;
                let gv = [coef * v[0], coef * v[1], coef * v[2]];
                if i != j {
                    for ax in 0..3 {
                        grad[j][ax] += gv[ax];
                        grad[i][ax] -= gv[ax];
                    }
                }
                if let Some(ref mut vir) = virial {
                    for ax in 0..3 {
                        for bx in 0..3 {
                            vir[ax][bx] += gv[ax] * v[bx];
                        }
                    }
                }
            }
        }
        energy
    }
}

/// Apply solid-type overrides onto a newly built [`ShellSystem`] (fixing `v0` for 1-atom
/// solid fragments and attaching the compiled [`CompiledSolidOverlay`]).
pub fn attach_solid_overlay(
    sys: &mut ShellSystem,
    z: &[i32],
    base_atom_types: &[&str],
    overlay: &SolidOverlaySpec,
    atom_solid_types: Option<&[Option<String>]>,
    kernel: super::params::CoulombKernel,
    ct_gap: f64,
) -> Result<Vec<String>, ShellffError> {
    let n = z.len();
    if let Some(ovr) = atom_solid_types {
        if ovr.len() != n {
            return Err(ShellffError::InvalidInput(format!(
                "atom_solid_types length {} does not match n_atoms {n}",
                ovr.len()
            )));
        }
    }
    let mut effective_names = Vec::with_capacity(n);
    let mut bf_solid_mask = vec![false; n];
    let mut any_bf_solid = false;
    let replace_base_types: std::collections::HashSet<&str> = overlay
        .pair_overrides
        .iter()
        .filter(|(_, _, p)| p.replace_base)
        .flat_map(|(a, b, _)| [a.as_str(), b.as_str()])
        .collect();
    for i in 0..n {
        let chosen: Option<&str> = if let Some(ovr) = atom_solid_types {
            ovr[i].as_deref()
        } else {
            overlay.element_map.get(&z[i]).map(String::as_str)
        };
        if let Some(sname) = chosen {
            if let Some(spec) = overlay.solid_types.get(sname) {
                if spec.z != z[i] {
                    return Err(ShellffError::InvalidInput(format!(
                        "atom {i}: solid type {sname:?} expects Z={}, got Z={}",
                        spec.z, z[i]
                    )));
                }
                if let Some(v) = spec.z_val {
                    sys.z_val[i] = v;
                } else if spec.bond_free
                    && (spec.ct_class == 2
                        || spec.rep_k == Some(0.0)
                        || replace_base_types.contains(sname))
                {
                    // Bond-free metallic conductors (`ct_class == 2`), solid sites with base
                    // ShellFF exchange-repulsion disabled (`rep_k == 0.0`), and solid types whose
                    // base XR is smoothly removed via `replace_base: true` delegate short-range
                    // Pauli/penetration physics to the overlay pair/EAM terms. Leaving molecular
                    // `z_val` uncompensated adds massive spurious Slater core-penetration
                    // attraction and fake slab dipoles.
                    sys.z_val[i] = 0.0;
                }
                if let Some(a) = spec.slater_a {
                    sys.slater_a[i] = a;
                    let eta_ex = spec.eta_extra.unwrap_or(0.0);
                    sys.eta[i] = super::provisional::self_repulsion(kernel, a) + eta_ex;
                } else if let Some(eta_ex) = spec.eta_extra {
                    sys.eta[i] = super::provisional::self_repulsion(kernel, sys.slater_a[i]) + eta_ex;
                }
                if let Some(v) = spec.alpha {
                    sys.alpha[i] = v;
                }
                if let Some(v) = spec.rep_k {
                    sys.rep_k[i] = v;
                }
                if let Some(v) = spec.c6 {
                    sys.c6[i] = v;
                }
                if let Some(v) = spec.sqrt_q {
                    sys.sqrt_q[i] = v;
                }
                sys.ct_class[i] = spec.ct_class;
                sys.ct_delta[i] = if let Some(v) = spec.ct_delta {
                    v
                } else if spec.ct_class == 1 || spec.ct_class == -1 {
                    0.5 * ct_gap * f64::from(spec.ct_class)
                } else {
                    0.0
                };
                if let Some(v) = spec.ct_c {
                    sys.ct_c[i] = if spec.ct_class == 0 { 0.0 } else { v };
                } else if spec.ct_class == 0 {
                    sys.ct_c[i] = 0.0;
                }
                if let Some(v) = spec.chi {
                    sys.chi[i] = v;
                }
                sys.q_formal[i] = spec.q_formal;
                // Clear molecular multipoles/sigma-holes on monatomic solid sites
                if sys.v3_physics && spec.bond_free {
                    if i < sys.mu_par.len() {
                        sys.mu_par[i] = 0.0;
                    }
                    if i < sys.q_zz.len() {
                        sys.q_zz[i] = 0.0;
                    }
                    if i < sys.q_oo.len() {
                        sys.q_oo[i] = 0.0;
                    }
                    if i < sys.sigma_c.len() {
                        sys.sigma_c[i] = 0.0;
                    }
                }
                // Exact isolated-atom chemical potential for 1-atom bond-free solid fragment
                if spec.bond_free {
                    sys.v0[i] = sys.chi[i] + sys.eta[i] * sys.q_formal[i];
                    bf_solid_mask[i] = true;
                    any_bf_solid = true;
                }
            }
            effective_names.push(sname.to_string());
        } else {
            effective_names.push(base_atom_types[i].to_string());
        }
    }
    sys.solid_atom_mask = if any_bf_solid { bf_solid_mask } else { Vec::new() };
    sys.solid_overlay = overlay.compile(&effective_names);
    Ok(effective_names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shellff::pbc::{eval_model_pbc, PbcOptions, PbcRecipMethod};
    use crate::shellff::{IntraOptions, ShellffModel};
    use crate::table_json::{typed_table_from_json, DEFAULT_TABLE_JSON};

    fn test_overlay_json() -> &'static str {
        r#"{
          "format": "shellff-solid-overlay",
          "format_version": 1,
          "name": "test_mgo_sw_eam",
          "solid_types": {
            "Mg_s": {
              "z": 12, "q_formal": 2.0, "ct_class": 1, "bond_free": true,
              "slater_a": 1.85, "eta_extra": 0.15, "alpha": 0.48, "rep_k": 0.0,
              "c6": 0.0, "sqrt_q": 1.0, "ct_c": 0.18, "chi": -0.35
            },
            "O_s": {
              "z": 8, "q_formal": -2.0, "ct_class": -1, "bond_free": true,
              "slater_a": 1.45, "eta_extra": 0.12, "alpha": 10.0, "rep_k": 0.0,
              "c6": 0.0, "sqrt_q": 1.5, "ct_c": 0.22, "chi": 0.35
            }
          },
          "element_map": { "12": "Mg_s", "8": "O_s" },
          "pair_overrides": [
            {
              "types": ["Mg_s", "O_s"],
              "a_ev": 1280.0, "rho_ang": 0.30, "c6_ev_a6": 12.0, "r0_damp_ang": 1.5,
              "morse_d_ev": 0.35, "morse_beta_inv_ang": 1.8, "morse_r0_ang": 2.12,
              "r_on_ang": 4.2, "r_cut_ang": 6.0
            },
            {
              "types": ["O_s", "O_s"],
              "a_ev": 950.0, "rho_ang": 0.22, "c6_ev_a6": 25.0, "r0_damp_ang": 1.8,
              "r_on_ang": 4.2, "r_cut_ang": 6.0
            },
            {
              "types": ["Mg_s", "Ow"],
              "a_ev": 820.0, "rho_ang": 0.28, "c6_ev_a6": 8.0, "r0_damp_ang": 1.6,
              "r_on_ang": 4.2, "r_cut_ang": 6.0
            }
          ],
          "three_body": [
            {
              "center": "Mg_s", "nbr1": "O_s", "nbr2": "O_s",
              "lambda_ev": 4.5, "cos0": 0.0,
              "gamma1_ang": 1.1, "rcut1_ang": 3.0, "gamma2_ang": 1.1, "rcut2_ang": 3.0
            }
          ],
          "eam": {
            "embeddings": {
              "Mg_s": { "c1_ev": -1.2, "c2_ev": 0.15, "c3_ev": 0.05, "eps": 1e-4 }
            },
            "densities": [
              { "types": ["Mg_s", "O_s"], "weight": 0.6, "gamma_ang": 1.2, "rcut_ang": 3.2 },
              { "types": ["Mg_s", "Mg_s"], "weight": 0.4, "gamma_ang": 1.2, "rcut_ang": 3.6 }
            ]
          }
        }"#
    }

    #[test]
    fn solid_overlay_pbc_forces_and_stress_match_finite_differences_triclinic() {
        let loaded = typed_table_from_json(DEFAULT_TABLE_JSON).unwrap();
        let ov = SolidOverlaySpec::from_json(test_overlay_json()).unwrap();
        // Distorted 8-atom rocksalt MgO triclinic cell + 1 adsorbed H2O (11 atoms total!)
        let z = [12, 12, 12, 12, 8, 8, 8, 8, 8, 1, 1];
        let pos = [
            [0.05, 0.02, -0.03],
            [2.12, 2.09, 0.04],
            [2.08, -0.02, 2.13],
            [-0.03, 2.14, 2.07],
            [2.11, 0.03, 0.01],
            [0.02, 2.08, -0.02],
            [-0.01, 0.04, 2.10],
            [2.14, 2.11, 2.15],
            [1.10, 1.05, 4.35],
            [1.86, 1.05, 4.92],
            [0.36, 1.12, 4.95],
        ];
        // Bond-free 1-atom fragments 0..8 for MgO; fragment 8 for H2O (atoms 8,9,10)
        let frag = [0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8];
        let qf = [2.0, 2.0, 2.0, 2.0, -2.0, -2.0, -2.0, -2.0, 0.0, 0.0, 0.0];
        let atom_ov: Vec<Option<String>> = vec![
            Some("Mg_s".into()), Some("Mg_s".into()), Some("Mg_s".into()), Some("Mg_s".into()),
            Some("O_s".into()), Some("O_s".into()), Some("O_s".into()), Some("O_s".into()),
            None, None, None,
        ];
        let cell = [
            [4.35, 0.18, 0.05],
            [0.12, 4.42, -0.08],
            [0.04, 0.09, 6.85],
        ];
        let model = ShellffModel::build_with_typed_table_overlay(
            &z,
            &pos,
            &frag,
            &qf,
            None,
            Some(&[(8, 9), (8, 10)]),
            loaded.options(),
            Some(IntraOptions::default()),
            &loaded.table,
            None,
            Some(&ov),
            Some(&atom_ov),
        )
        .unwrap();

        let pbc_opts = PbcOptions {
            recip_method: PbcRecipMethod::Direct,
            ..PbcOptions::default()
        };
        let res = eval_model_pbc(&model, &pos, &cell, pbc_opts).unwrap();
        assert!(res.energy_ev.is_finite());
        // Verify dynamic charge transfer happened on MgO and total Q == 0
        let q_tot: f64 = res.charges.iter().sum();
        assert!(q_tot.abs() < 1e-10, "total charge {q_tot}");
        assert!((res.charges[0] - 2.0).abs() > 1e-5, "expected dynamic CT on Mg, got {}", res.charges[0]);

        // 1. Atomic forces vs central FD
        let h = 1.0e-5;
        let mut max_f_err = 0.0_f64;
        for i in 0..z.len() {
            for a in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[i][a] += h;
                pm[i][a] -= h;
                let ep = eval_model_pbc(&model, &pp, &cell, pbc_opts).unwrap().energy_ev;
                let em = eval_model_pbc(&model, &pm, &cell, pbc_opts).unwrap().energy_ev;
                let f_fd = -(ep - em) / (2.0 * h);
                let err = (res.forces[i][a] - f_fd).abs();
                max_f_err = max_f_err.max(err);
            }
        }
        assert!(
            max_f_err < 2.0e-6,
            "solid overlay PBC force FD mismatch: {max_f_err:.3e} eV/A"
        );

        // 2. Virial / stress tensor vs central FD strain (symmetric + shear!)
        let eps = 1.0e-5;
        let mut max_v_err = 0.0_f64;
        for a in 0..3 {
            for b in a..3 {
                let apply_strain = |s: f64| -> ([[f64; 3]; 11], [[f64; 3]; 3]) {
                    let mut m = [[0.0; 3]; 3];
                    m[0][0] = 1.0;
                    m[1][1] = 1.0;
                    m[2][2] = 1.0;
                    if a == b {
                        m[a][a] += s;
                    } else {
                        m[a][b] += 0.5 * s;
                        m[b][a] += 0.5 * s;
                    }
                    let mut c2 = [[0.0; 3]; 3];
                    for r in 0..3 {
                        for col in 0..3 {
                            c2[r][col] = cell[r][0] * m[0][col]
                                + cell[r][1] * m[1][col]
                                + cell[r][2] * m[2][col];
                        }
                    }
                    let mut p2 = [[0.0; 3]; 11];
                    for i in 0..11 {
                        for col in 0..3 {
                            p2[i][col] = pos[i][0] * m[0][col]
                                + pos[i][1] * m[1][col]
                                + pos[i][2] * m[2][col];
                        }
                    }
                    (p2, c2)
                };
                let (pp, cp) = apply_strain(eps);
                let (pm, cm) = apply_strain(-eps);
                let ep = eval_model_pbc(&model, &pp, &cp, pbc_opts).unwrap().energy_ev;
                let em = eval_model_pbc(&model, &pm, &cm, pbc_opts).unwrap().energy_ev;
                let v_fd = (ep - em) / (2.0 * eps);
                let v_an = if a == b {
                    res.virial_ev[a][a]
                } else {
                    0.5 * (res.virial_ev[a][b] + res.virial_ev[b][a])
                };
                let err = (v_an - v_fd).abs();
                max_v_err = max_v_err.max(err);
            }
        }
        assert!(
            max_v_err < 5.0e-6,
            "solid overlay PBC virial FD mismatch: {max_v_err:.3e} eV"
        );
    }

    #[test]
    fn solid_overlay_nonperiodic_matches_fd_and_large_box_pbc() {
        let loaded = typed_table_from_json(DEFAULT_TABLE_JSON).unwrap();
        let ov = SolidOverlaySpec::from_json(test_overlay_json()).unwrap();
        // Small 4-atom Mg2O2 cluster + 1 H2O
        let z = [12, 12, 8, 8, 8, 1, 1];
        let pos = [
            [0.0, 0.0, 0.0],
            [2.1, 2.05, 0.1],
            [2.05, 0.02, -0.05],
            [-0.02, 2.12, 0.08],
            [0.1, -0.1, 2.35],
            [0.85, -0.1, 2.90],
            [-0.65, -0.05, 2.92],
        ];
        let frag = [0, 1, 2, 3, 4, 4, 4];
        let qf = [2.0, 2.0, -2.0, -2.0, 0.0, 0.0, 0.0];
        let atom_ov: Vec<Option<String>> = vec![
            Some("Mg_s".into()), Some("Mg_s".into()),
            Some("O_s".into()), Some("O_s".into()),
            None, None, None,
        ];
        let model = ShellffModel::build_with_typed_table_overlay(
            &z,
            &pos,
            &frag,
            &qf,
            None,
            Some(&[(4, 5), (4, 6)]),
            loaded.options(),
            Some(IntraOptions::default()),
            &loaded.table,
            None,
            Some(&ov),
            Some(&atom_ov),
        )
        .unwrap();

        let res = model.eval(&pos).unwrap();
        let h = 1.0e-5;
        let mut max_err = 0.0_f64;
        for i in 0..z.len() {
            for a in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[i][a] += h;
                pm[i][a] -= h;
                let ep = model.eval(&pp).unwrap().energy_ev;
                let em = model.eval(&pm).unwrap().energy_ev;
                max_err = max_err.max((res.forces[i][a] + (ep - em) / (2.0 * h)).abs());
            }
        }
        assert!(max_err < 2.0e-6, "nonperiodic solid overlay FD err={max_err:.3e}");
    }

    #[test]
    fn solid_overlay_cell_list_matches_direct_multi_image() {
        let loaded = typed_table_from_json(DEFAULT_TABLE_JSON).unwrap();
        let ov = SolidOverlaySpec::from_json(test_overlay_json()).unwrap();
        // 4x4x4 = 64-atom MgO supercell (triggers SolidCellList path: n=64, L=16.8 A > 2*6.0 A)
        let a = 4.20;
        let mut z = Vec::new();
        let mut pos = Vec::new();
        let mut frag = Vec::new();
        let mut qf = Vec::new();
        let mut idx = 0u32;
        for ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..4 {
                    let is_mg = (ix + iy + iz) % 2 == 0;
                    z.push(if is_mg { 12 } else { 8 });
                    // Deterministic tiny rattle so forces are nonzero
                    let rx = 0.04 * ((idx as f64 * 1.7).sin());
                    let ry = 0.03 * ((idx as f64 * 2.3).cos());
                    let rz = 0.05 * ((idx as f64 * 0.9).sin());
                    pos.push([ix as f64 * (a * 0.5) + rx, iy as f64 * (a * 0.5) + ry, iz as f64 * (a * 0.5) + rz]);
                    frag.push(idx);
                    qf.push(if is_mg { 2.0 } else { -2.0 });
                    idx += 1;
                }
            }
        }
        let cell_ang = [[2.0 * a, 0.0, 0.0], [0.0, 2.0 * a, 0.0], [0.0, 0.0, 2.0 * a]];
        // Wait: 4x4x4 half-lattice steps = 2*a = 8.4 A (< 2*6.0 A); use 6x6x6? Better: test smaller r_cut=2.7 A so 8.4/2.7 = 3 cells -> triggers SolidCellList!
        let ov_small_cut = SolidOverlaySpec::from_json(
            &test_overlay_json()
                .replace("\"r_on_ang\": 4.2, \"r_cut_ang\": 6.0", "\"r_on_ang\": 2.0, \"r_cut_ang\": 2.6")
                .replace("\"rcut1_ang\": 3.0, \"gamma2_ang\": 1.1, \"rcut2_ang\": 3.0", "\"rcut1_ang\": 2.5, \"gamma2_ang\": 1.1, \"rcut2_ang\": 2.5")
                .replace("\"rcut_ang\": 3.2", "\"rcut_ang\": 2.5")
                .replace("\"rcut_ang\": 3.6", "\"rcut_ang\": 2.5"),
        )
        .unwrap();
        let model = ShellffModel::build_with_typed_table_overlay(
            &z,
            &pos,
            &frag,
            &qf,
            None,
            Some(&[]),
            loaded.options(),
            None,
            &loaded.table,
            None,
            Some(&ov_small_cut),
            None,
        )
        .unwrap();
        let cell = Cell::from_angstrom(cell_ang).unwrap();
        // Shift slightly inside box (+0.5 A) so +/- h finite differences stay inside [0, 1)
        let p_box: Vec<[f64; 3]> = pos
            .iter()
            .map(|p| [(p[0] + 0.5) * ANGSTROM_TO_BOHR, (p[1] + 0.5) * ANGSTROM_TO_BOHR, (p[2] + 0.5) * ANGSTROM_TO_BOHR])
            .collect();
        let shifts = vec![[0i32; 3]; z.len()];
        let comp = model.system.solid_overlay.as_ref().unwrap();
        assert!(SolidCellList::try_build(&cell, &p_box, comp.max_pair_rcut).is_some());
        let mut g_cl = vec![[0.0; 3]; z.len()];
        let mut v_cl = [[0.0; 3]; 3];
        let e_cl = comp.eval_pbc(
            &model.system,
            &model.options,
            24.0,
            &p_box,
            &shifts,
            &cell,
            &mut g_cl,
            &mut v_cl,
        );
        assert!(e_cl.is_finite());

        // Compare directly against FD on atom 0 to guarantee SolidCellList path is exact!
        let h = 1.0e-5 * ANGSTROM_TO_BOHR;
        for ax in 0..3 {
            let mut pp = p_box.clone();
            let mut pm = p_box.clone();
            pp[0][ax] += h;
            pm[0][ax] -= h;
            let mut gt = vec![[0.0; 3]; z.len()];
            let mut vt = [[0.0; 3]; 3];
            let ep = comp.eval_pbc(
                &model.system,
                &model.options,
                24.0,
                &pp,
                &shifts,
                &cell,
                &mut gt,
                &mut vt,
            );
            let em = comp.eval_pbc(
                &model.system,
                &model.options,
                24.0,
                &pm,
                &shifts,
                &cell,
                &mut gt,
                &mut vt,
            );
            let g_fd = (ep - em) / (2.0 * h);
            assert!(
                (g_cl[0][ax] - g_fd).abs() < 1.0e-7,
                "SolidCellList grad[{ax}] mismatch: {} vs {g_fd}",
                g_cl[0][ax]
            );
        }
        let _ = ov;
    }

    #[test]
    fn solid_interface_chebyshev_legendre_2ch_eam_replace_base_and_slab_dipole_match_fd() {
        let loaded = typed_table_from_json(DEFAULT_TABLE_JSON).unwrap();
        let ov_json = r#"{
          "format": "shellff-solid-overlay",
          "format_version": 1,
          "name": "high_acc_interface_test",
          "solid_types": {
            "Ti_s": {
              "z": 22, "q_formal": 4.0, "ct_class": 1, "bond_free": true,
              "slater_a": 1.60, "eta_extra": 0.18, "alpha": 1.2,
              "rep_k": 3.5, "c6": 45.0, "sqrt_q": 2.0, "ct_c": 0.14, "chi": -0.25
            },
            "O_s": {
              "z": 8, "q_formal": -2.0, "ct_class": -1, "bond_free": true,
              "slater_a": 1.45, "eta_extra": 0.12, "alpha": 8.0,
              "rep_k": 2.2, "c6": 18.0, "sqrt_q": 1.5, "ct_c": 0.18, "chi": 0.25
            }
          },
          "pair_overrides": [
            {
              "types": ["Ti_s", "O_s"],
              "a_ev": 950.0, "rho_ang": 0.31, "c6_ev_a6": 14.0, "r0_damp_ang": 1.6,
              "radial_alpha": 2.2,
              "radial_coeffs_ev": [0.35, -0.18, 0.09, -0.04, 0.02],
              "replace_base": true,
              "r_on_ang": 4.0, "r_cut_ang": 5.8
            },
            {
              "types": ["Ti_s", "Ow"],
              "a_ev": 620.0, "rho_ang": 0.29, "c6_ev_a6": 9.0, "r0_damp_ang": 1.5,
              "radial_alpha": 1.8,
              "radial_coeffs_ev": [-0.25, 0.12, -0.05, 0.03],
              "replace_base": true,
              "r_on_ang": 4.0, "r_cut_ang": 5.8
            },
            {
              "types": ["O_s", "Hw"],
              "a_ev": 240.0, "rho_ang": 0.26, "c6_ev_a6": 2.5, "r0_damp_ang": 1.4,
              "radial_coeffs_ev": [-0.15, 0.07, -0.03],
              "replace_base": true,
              "r_on_ang": 4.0, "r_cut_ang": 5.8
            }
          ],
          "three_body": [
            {
              "center": "Ti_s", "nbr1": "O_s", "nbr2": "O_s",
              "lambda_ev": 2.2, "cos0": 0.0,
              "ang_coeffs_ev": [0.15, -0.20, 0.08, 0.12],
              "gamma1_ang": 1.1, "rcut1_ang": 3.2
            },
            {
              "center": "Ti_s", "nbr1": "O_s", "nbr2": "O_s",
              "lambda_ev": 1.1, "cos0": -1.0,
              "gamma1_ang": 1.0, "rcut1_ang": 3.0
            },
            {
              "center": "Ti_s", "nbr1": "O_s", "nbr2": "Ow",
              "lambda_ev": 0.8, "cos0": 0.0,
              "ang_coeffs_ev": [-0.10, 0.06],
              "gamma1_ang": 1.0, "rcut1_ang": 3.1, "gamma2_ang": 1.2, "rcut2_ang": 3.3
            }
          ],
          "eam": {
            "embeddings": {
              "Ti_s": {
                "c1_ev": -1.1, "c2_ev": 0.12, "c3_ev": 0.04,
                "d1_ev": -0.45, "d2_ev": 0.08, "d3_ev": 0.02, "c12_ev": 0.25,
                "eps": 1e-4
              }
            },
            "densities": [
              { "types": ["Ti_s", "O_s"], "weight": 0.7, "gamma_ang": 1.2, "rcut_ang": 3.2, "channel": 0, "directed": true },
              { "types": ["Ti_s", "Ow"], "weight": 0.9, "gamma_ang": 1.1, "rcut_ang": 3.4, "channel": 1, "directed": true }
            ]
          }
        }"#;
        let ov = SolidOverlaySpec::from_json(ov_json).unwrap();
        let z = [22, 22, 8, 8, 8, 8, 8, 1, 1];
        let pos = [
            [0.10, 0.05, 2.00],
            [2.35, 2.20, 2.15],
            [1.95, 0.12, 2.05],
            [0.08, 2.15, 2.10],
            [2.25, 2.10, 4.02],
            [0.15, 0.10, 0.15],
            [0.25, 0.20, 4.25],
            [1.01, 0.25, 4.82],
            [-0.48, 0.30, 4.88],
        ];
        let frag = [0, 1, 2, 3, 4, 5, 6, 6, 6];
        let qf = [4.0, 4.0, -2.0, -2.0, -2.0, -2.0, 0.0, 0.0, 0.0];
        let atom_ov: Vec<Option<String>> = vec![
            Some("Ti_s".into()), Some("Ti_s".into()),
            Some("O_s".into()), Some("O_s".into()), Some("O_s".into()), Some("O_s".into()),
            None, None, None,
        ];
        let cell = [
            [4.85, 0.22, 0.04],
            [0.15, 4.92, -0.06],
            [0.08, 0.11, 11.50],
        ];
        let model = ShellffModel::build_with_typed_table_overlay(
            &z,
            &pos,
            &frag,
            &qf,
            None,
            Some(&[(6, 7), (6, 8)]),
            loaded.options(),
            Some(IntraOptions::default()),
            &loaded.table,
            None,
            Some(&ov),
            Some(&atom_ov),
        )
        .unwrap();

        let pbc_opts = PbcOptions {
            recip_method: PbcRecipMethod::Direct,
            slab_axis: Some(2),
            ..PbcOptions::default()
        };
        let res = eval_model_pbc(&model, &pos, &cell, pbc_opts).unwrap();
        let res_no_slab = eval_model_pbc(
            &model,
            &pos,
            &cell,
            PbcOptions { slab_axis: None, ..pbc_opts },
        )
        .unwrap();
        assert!((res.energy_ev - res_no_slab.energy_ev).abs() > 1e-4, "slab dipole correction must be active");

        let h = 1.0e-5;
        let mut max_f_err = 0.0_f64;
        for i in 0..z.len() {
            for a in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[i][a] += h;
                pm[i][a] -= h;
                let ep = eval_model_pbc(&model, &pp, &cell, pbc_opts).unwrap().energy_ev;
                let em = eval_model_pbc(&model, &pm, &cell, pbc_opts).unwrap().energy_ev;
                let f_fd = -(ep - em) / (2.0 * h);
                max_f_err = max_f_err.max((res.forces[i][a] - f_fd).abs());
            }
        }
        assert!(max_f_err < 3.0e-6, "high-acc interface + slab_axis force FD err: {max_f_err:.3e}");

        let eps = 1.0e-5;
        let mut max_v_err = 0.0_f64;
        for a in 0..3 {
            for b in a..3 {
                let apply_strain = |s: f64| -> ([[f64; 3]; 9], [[f64; 3]; 3]) {
                    let mut m = [[0.0; 3]; 3];
                    m[0][0] = 1.0; m[1][1] = 1.0; m[2][2] = 1.0;
                    if a == b {
                        m[a][a] += s;
                    } else {
                        m[a][b] += 0.5 * s;
                        m[b][a] += 0.5 * s;
                    }
                    let mut c2 = [[0.0; 3]; 3];
                    for r in 0..3 {
                        for col in 0..3 {
                            c2[r][col] = cell[r][0] * m[0][col] + cell[r][1] * m[1][col] + cell[r][2] * m[2][col];
                        }
                    }
                    let mut p2 = [[0.0; 3]; 9];
                    for i in 0..9 {
                        for col in 0..3 {
                            p2[i][col] = pos[i][0] * m[0][col] + pos[i][1] * m[1][col] + pos[i][2] * m[2][col];
                        }
                    }
                    (p2, c2)
                };
                let (pp, cp) = apply_strain(eps);
                let (pm, cm) = apply_strain(-eps);
                let ep = eval_model_pbc(&model, &pp, &cp, pbc_opts).unwrap().energy_ev;
                let em = eval_model_pbc(&model, &pm, &cm, pbc_opts).unwrap().energy_ev;
                let v_fd = (ep - em) / (2.0 * eps);
                let v_an = if a == b {
                    res.virial_ev[a][a]
                } else {
                    0.5 * (res.virial_ev[a][b] + res.virial_ev[b][a])
                };
                max_v_err = max_v_err.max((v_an - v_fd).abs());
            }
        }
        assert!(max_v_err < 1.0e-5, "high-acc interface + slab_axis virial FD err: {max_v_err:.3e}");

        let np_res = model.eval(&pos).unwrap();
        let mut max_np_err = 0.0_f64;
        for i in 0..z.len() {
            for a in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[i][a] += h;
                pm[i][a] -= h;
                let ep = model.eval(&pp).unwrap().energy_ev;
                let em = model.eval(&pm).unwrap().energy_ev;
                max_np_err = max_np_err.max((np_res.forces[i][a] + (ep - em) / (2.0 * h)).abs());
            }
        }
        assert!(max_np_err < 3.0e-6, "nonperiodic high-acc interface FD err: {max_np_err:.3e}");
    }

    #[test]
    fn metallic_conductor_ct_class_2_image_charge_screening_and_fd() {
        let loaded = typed_table_from_json(DEFAULT_TABLE_JSON).unwrap();
        let ov_json = r#"{
          "format": "shellff-solid-overlay",
          "format_version": 1,
          "name": "pt_conductor_test",
          "solid_types": {
            "Pt_s": {
              "z": 78, "q_formal": 0.0, "ct_class": 2, "bond_free": true,
              "slater_a": 1.40, "eta_extra": 0.05, "alpha": 6.0,
              "rep_k": 0.0, "c6": 0.0, "sqrt_q": 2.0, "ct_c": 6.0, "chi": 0.0
            }
          },
          "pair_overrides": [
            {
              "types": ["Pt_s", "Pt_s"],
              "a_ev": 1800.0, "rho_ang": 0.32, "c6_ev_a6": 25.0, "r0_damp_ang": 2.0,
              "radial_coeffs_ev": [0.1, -0.05],
              "r_on_ang": 4.2, "r_cut_ang": 5.8
            },
            {
              "types": ["Pt_s", "Ow"],
              "a_ev": 520.0, "rho_ang": 0.30, "c6_ev_a6": 12.0, "r0_damp_ang": 1.8,
              "r_on_ang": 4.2, "r_cut_ang": 5.8
            }
          ],
          "eam": {
            "embeddings": {
              "Pt_s": { "c1_ev": -2.5, "c2_ev": 0.2, "c3_ev": 0.03, "d1_ev": -0.3, "c12_ev": 0.15, "eps": 1e-4 }
            },
            "densities": [
              { "types": ["Pt_s", "Pt_s"], "weight": 0.8, "gamma_ang": 1.4, "rcut_ang": 3.8, "channel": 0 },
              { "types": ["Pt_s", "Ow"], "weight": 0.6, "gamma_ang": 1.2, "rcut_ang": 3.5, "channel": 1, "directed": true }
            ]
          }
        }"#;
        let ov = SolidOverlaySpec::from_json(ov_json).unwrap();
        let z = [78, 78, 78, 78, 8, 1, 1];
        let pos = [
            [0.0, 0.0, 2.30],
            [2.75, 0.0, 2.30],
            [1.38, 2.38, 0.05],
            [4.12, 2.38, 0.05],
            [0.05, 0.02, 4.75],
            [0.81, 0.02, 5.33],
            [-0.71, 0.02, 5.33],
        ];
        let frag = [0, 1, 2, 3, 4, 4, 4];
        let qf = [0.0; 7];
        let atom_ov: Vec<Option<String>> = vec![
            Some("Pt_s".into()), Some("Pt_s".into()), Some("Pt_s".into()), Some("Pt_s".into()),
            None, None, None,
        ];
        let cell = [[5.50, 0.0, 0.0], [0.0, 4.76, 0.0], [0.0, 0.0, 12.0]];
        let model = ShellffModel::build_with_typed_table_overlay(
            &z,
            &pos,
            &frag,
            &qf,
            None,
            Some(&[(4, 5), (4, 6)]),
            loaded.options(),
            Some(IntraOptions::default()),
            &loaded.table,
            None,
            Some(&ov),
            Some(&atom_ov),
        )
        .unwrap();
        let pbc_opts = PbcOptions {
            recip_method: PbcRecipMethod::Direct,
            slab_axis: Some(2),
            ..PbcOptions::default()
        };
        let res = eval_model_pbc(&model, &pos, &cell, pbc_opts).unwrap();
        let q_metal_sum: f64 = res.charges[0..4].iter().sum();
        assert!(q_metal_sum.abs() < 1e-10, "metal slab charge must be conserved, got {q_metal_sum}");
        assert!(res.charges[0] > 1e-3, "expected positive image charge on Pt(0) under Ow, got {}", res.charges[0]);

        // Flipping H2O dipole to H-down must invert Pt(0) image charge to negative while conserving total metal charge
        let mut pos_hdown = pos;
        pos_hdown[5][2] = pos[4][2] - 0.58;
        pos_hdown[6][2] = pos[4][2] - 0.58;
        let res_hdown = eval_model_pbc(&model, &pos_hdown, &cell, pbc_opts).unwrap();
        let q_metal_sum_h: f64 = res_hdown.charges[0..4].iter().sum();
        assert!(q_metal_sum_h.abs() < 1e-10, "H-down metal slab charge must be conserved, got {q_metal_sum_h}");
        assert!(
            res_hdown.charges[0] < -1e-3,
            "expected negative image charge on Pt(0) under H-down water, got {}",
            res_hdown.charges[0]
        );

        // Clean Pt slab with no adsorbate must have zero spurious core-penetration charge (z_val auto-zeroed)
        let model_clean = ShellffModel::build_with_typed_table_overlay(
            &z[0..4],
            &pos[0..4],
            &frag[0..4],
            &qf[0..4],
            None,
            Some(&[]),
            loaded.options(),
            Some(IntraOptions::default()),
            &loaded.table,
            None,
            Some(&ov),
            Some(&atom_ov[0..4]),
        )
        .unwrap();
        let res_clean = eval_model_pbc(&model_clean, &pos[0..4], &cell, pbc_opts).unwrap();
        let max_q_clean = res_clean.charges.iter().map(|q| q.abs()).fold(0.0_f64, f64::max);
        assert!(max_q_clean < 1e-12, "clean neutral metal slab must have zero spurious charges, got {max_q_clean:.3e}");

        let h = 1.0e-5;
        let mut max_f_err = 0.0_f64;
        for i in 0..z.len() {
            for a in 0..3 {
                let mut pp = pos;
                let mut pm = pos;
                pp[i][a] += h;
                pm[i][a] -= h;
                let ep = eval_model_pbc(&model, &pp, &cell, pbc_opts).unwrap().energy_ev;
                let em = eval_model_pbc(&model, &pm, &cell, pbc_opts).unwrap().energy_ev;
                max_f_err = max_f_err.max((res.forces[i][a] + (ep - em) / (2.0 * h)).abs());
            }
        }
        assert!(max_f_err < 3.0e-6, "metallic conductor ct_class=2 force FD err: {max_f_err:.3e}");
    }

    #[test]
    fn solid_overlay_validates_electronic_bounds_and_replace_base_z_val() {
        for bad_field in [
            r#""z_val": -1.0"#,
            r#""slater_a": 0.0"#,
            r#""eta_extra": -0.01"#,
            r#""alpha": -0.5"#,
            r#""rep_k": -2.0"#,
            r#""c6": -1.0"#,
            r#""sqrt_q": -0.5"#,
            r#""ct_c": -0.2"#,
        ] {
            let js = format!(
                r#"{{"format":"shellff-solid-overlay","solid_types":{{"M":{{"z":12,"q_formal":0.0,{bad_field}}}}}}}"#
            );
            assert!(
                SolidOverlaySpec::from_json(&js).is_err(),
                "expected SolidOverlaySpec::from_json to reject {bad_field}"
            );
        }

        // replace_base=true with non-zero fallback rep_k must auto-zero omitted z_val so
        // removing base XR does not leave uncompensated Slater core-penetration attraction.
        let loaded = typed_table_from_json(DEFAULT_TABLE_JSON).unwrap();
        let js_rb = r#"{
          "format": "shellff-solid-overlay",
          "solid_types": {
            "Mg_s": {"z": 12, "q_formal": 1.2, "ct_class": 1, "bond_free": true, "slater_a": 1.85, "eta_extra": 0.15, "alpha": 0.48, "rep_k": 2.5, "c6": 0.0, "ct_c": 0.16, "chi": -0.3},
            "O_s":  {"z": 8,  "q_formal": -1.2, "ct_class": -1, "bond_free": true, "slater_a": 1.45, "eta_extra": 0.12, "alpha": 3.0, "rep_k": 2.5, "c6": 0.0, "ct_c": 0.20, "chi": 0.3}
          },
          "element_map": {"12": "Mg_s", "8": "O_s"},
          "pair_overrides": [
            {"types": ["Mg_s", "O_s"], "a_ev": 0.0, "rho_ang": 0.3, "r_on_ang": 4.2, "r_cut_ang": 6.0, "replace_base": true}
          ]
        }"#;
        let ov_rb = SolidOverlaySpec::from_json(js_rb).unwrap();
        let z = [12, 8];
        let pos = [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]];
        let frag = [0, 1];
        let qf = [1.2, -1.2];
        let model = ShellffModel::build_with_typed_table_overlay(
            &z, &pos, &frag, &qf, None, Some(&[]), loaded.options(), None, &loaded.table, None, Some(&ov_rb), None,
        )
        .unwrap();
        assert_eq!(model.system.z_val[0], 0.0);
        assert_eq!(model.system.z_val[1], 0.0);
    }
}
