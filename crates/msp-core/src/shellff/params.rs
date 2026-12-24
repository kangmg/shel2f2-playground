//! Per-atom parameter container, evaluation options and input validation (atomic units).

use std::fmt;
use std::sync::Arc;

use super::topology::{check_fragments_connected, neighbour_lists, pairs_within};
use super::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE};

/// Errors raised by shellff construction and evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum ShellffError {
    /// Inconsistent array sizes, non-finite numbers or parameters outside their valid range.
    InvalidInput(String),
    /// The charge/dipole equations could not be solved (singular or indefinite matrix).
    SingularSystem(String),
    /// No provisional parameters exist for this atomic number.
    UnsupportedElement(i32),
    /// An explicitly selected numerical backend failed or is unavailable.
    Backend(String),
}

impl fmt::Display for ShellffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "shellff: invalid input: {msg}"),
            Self::SingularSystem(msg) => write!(f, "shellff: singular system: {msg}"),
            Self::UnsupportedElement(z) => {
                write!(f, "shellff: no provisional parameters for Z={z}")
            }
            Self::Backend(msg) => write!(f, "shellff: {msg}"),
        }
    }
}

impl std::error::Error for ShellffError {}

impl ShellffError {
    /// The same error with the batch frame index prepended to its message.
    pub fn in_frame(self, frame: usize) -> Self {
        match self {
            Self::InvalidInput(msg) => Self::InvalidInput(format!("frame {frame}: {msg}")),
            Self::SingularSystem(msg) => Self::SingularSystem(format!("frame {frame}: {msg}")),
            Self::Backend(msg) => Self::Backend(format!("frame {frame}: {msg}")),
            other => other,
        }
    }
}

/// Shielded Coulomb kernel J_ij.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoulombKernel {
    /// Slater-Slater Coulomb integral; shares its length scale with penetration and overlap.
    Slater,
    /// `erf(g r)/r` (EEQ-like). Core penetration is a Slater-density term and is skipped.
    Erf,
}

/// Non-periodic far-field electrostatics evaluation algorithm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FarFieldMode {
    /// Exact all-pairs bare Coulomb / dipole / quadrupole far-field (default).
    Exact,
    /// Algebraically symmetric `O(N)` Cartesian Fast Multipole Method (`P = 6` octree).
    /// `theta` controls multipole acceptance (recommended `0.45..0.60`), `leaf_size` max atoms per leaf (`32`).
    Fmm { theta: f64, leaf_size: usize },
    /// `O(N)` Wolf/damped spherical cutoff (`r_cut` in bohr, `alpha` damping in bohr^-1, e.g. `22.0, 0.14`).
    Cutoff { r_cut: f64, alpha: f64 },
}

/// Linear solver for the stationarity equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// Dense LU up to `dense_max_unknowns`, otherwise PCG. If PCG fails, dense LU is tried
    /// for systems up to `dense_fallback_max_unknowns` (reported in `SolveStats::pcg_failed`);
    /// larger systems return an error instead of an O(N^3) solve.
    Auto,
    /// Dense LU on the `(q, mu)` system (N + 3N unknowns).
    Dense,
    /// Jacobi-preconditioned CG on the symmetric `(S^-1/2 p, mu)` system.
    Pcg,
}

/// Width `W_cf` (bohr) of the saturating bond charge-flux bias `flux * W_cf * tanh((r - r0) / W_cf)`.
pub const CHARGE_FLUX_WIDTH: f64 = 0.4;
/// Width `W_af` (rad) of the saturating angle charge-flux bias `flux * W_af * tanh(-(cos - cos0) / (W_af * sin0))`.
pub const ANGLE_FLUX_WIDTH: f64 = 0.4;

/// Intramolecular covalent edge with constant softness `sigma` (= 1 / bond hardness)
/// and optional bond-stretch charge-flux bias (`flux` in hartree/bohr about `r0` in bohr).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bond {
    pub i: usize,
    pub j: usize,
    pub sigma: f64,
    pub flux: f64,
    pub r0: f64,
}

/// Angle-bend and cross-bond (geminal) charge-flux coupling (AMOEBA+CF): bending non-linear
/// angle `i-j-k` about `theta0` (rad) biases the two covalent bond edges `bond_ij` and `bond_kj`
/// symmetrically (`flux`), while stretching one bond biases the other (`bb_flux`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleFlux {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub bond_ij: usize,
    pub sign_ij: f64,
    pub bond_kj: usize,
    pub sign_kj: f64,
    pub theta0: f64,
    pub flux: f64,
    pub bb_flux: f64,
}

/// Per-atom shellff parameters (atomic units).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShellSystem {
    /// Effective core charge Z_i (number of valence electrons of the neutral atom).
    pub z_val: Vec<f64>,
    /// Fragment (covalently connected molecule or monatomic ion) id per atom.
    pub frag: Vec<u32>,
    /// Formal charges q^f; their sum over a fragment is the conserved fragment charge.
    pub q_formal: Vec<f64>,
    /// Electronegativity chi_i (from the isolated-fragment inversion).
    pub chi: Vec<f64>,
    /// Atomic hardness eta_i.
    pub eta: Vec<f64>,
    /// Slater exponent a_i of the valence density (bohr^-1).
    pub slater_a: Vec<f64>,
    /// Isotropic induced-dipole polarizability alpha_i (bohr^3).
    pub alpha: Vec<f64>,
    /// Charge-transfer class: -1 donor, +1 acceptor, 0 none.
    pub ct_class: Vec<i8>,
    /// Intermolecular softness amplitude c_i.
    pub ct_c: Vec<f64>,
    /// Charge-transfer channel bias delta_i.
    pub ct_delta: Vec<f64>,
    /// Isolated-fragment atomic chemical potential v_i^0 (reference point of the bias).
    pub v0: Vec<f64>,
    /// Exchange-repulsion amplitude K_i (hartree^1/2).
    pub rep_k: Vec<f64>,
    /// Homoatomic dispersion coefficient C6_i (hartree bohr^6).
    pub c6: Vec<f64>,
    /// sqrt(Q_i) of the C8 recursion `C8_ij = 3 C6_ij sqrt(Q_i Q_j)` (D3 `r2r4` convention).
    pub sqrt_q: Vec<f64>,
    /// Intramolecular edges.
    pub bonds: Vec<Bond>,
    /// Intramolecular angle-bend charge-flux couplings.
    pub angle_fluxes: Vec<AngleFlux>,
    /// Polar H-bond donor bonds `(d_idx, h_idx, r0_bohr)` for 3-body intermolecular `n_B -> sigma*_{D-H}` softening.
    pub donor_bonds: Vec<(usize, usize, f64)>,
    /// Amplitude `k_2` (hartree/bohr^2) of 3-body intermolecular H-bond donor softening (`0.0` for `v1`/provisional).
    pub inter_hb_soft_k2: f64,
    /// Anionic Stark donor-softening amplitude for formally negative H-bond acceptors (default `0.145`).
    pub inter_hb_ion_amp: f64,
    /// Enable `shellff-typing-3` physics: unified 1-4/1-5+ Slater core penetration, 1-5+ Thole
    /// charge-dipole polarization, local-frame permanent dipoles/quadrupoles, and directional sigma-hole CT.
    pub v3_physics: bool,
    /// Core-penetration weight on intramolecular 1-4 pairs (`0.5` in v3, `0.0` in v1/v2).
    pub intra_pen_14: f64,
    /// Sorted intramolecular near-neighbour list per atom `i`: `(j, topo_dist)` for `j > i` and
    /// `topo_dist <= 3` (1-2, 1-3, 1-4 pairs). Used in O(1) amortized time to classify 1-4 / 1-5+ pairs.
    pub intra_near: Vec<Vec<(u32, u8)>>,
    /// Local-frame permanent dipole amplitude `mu_par` (e bohr); empty or zeros in v1/v2.
    pub mu_par: Vec<f64>,
    /// Local-frame traceless quadrupole amplitude `q_zz` (e bohr^2); empty or zeros in v1/v2.
    pub q_zz: Vec<f64>,
    /// Local-frame out-of-plane / lone-pair traceless quadrupole amplitude `q_oo` for 2-coordinate
    /// atoms (e bohr^2); empty or zeros in v1/v2/pre-2026.12.7.
    pub q_oo: Vec<f64>,
    /// Directional halogen sigma-hole CT acceptor softness amplitude `c_sigma` (>= 0); empty in v1/v2.
    pub sigma_c: Vec<f64>,
    /// 1-coordinate halogen sigma-hole bonds `(parent_r, halogen_x)` eligible for directional CT.
    pub sigma_holes: Vec<(usize, usize)>,
    /// Optional compiled solid-state / interface overlay (Damped Buckingham + Morse + 3-body SW + EAM).
    pub solid_overlay: Option<Arc<super::solid::CompiledSolidOverlay>>,
    /// Per-atom mask of bond-free solid overlay sites (empty when unused). Bond-free solid
    /// atoms may carry fractional static charges `q_formal` (e.g. `Mg +1.55, O -1.55`) provided
    /// all solid charges sum to an exact integer; molecular fragments always require integer charge.
    pub solid_atom_mask: Vec<bool>,
}

/// Evaluation options (atomic units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShellOptions {
    /// Intermolecular softness switch: full below `r_on`, exactly zero beyond `r_off` (bohr).
    pub r_on: f64,
    pub r_off: f64,
    /// Global Thole width.
    pub a_thole: f64,
    pub kernel: CoulombKernel,
    /// Slater core-penetration terms between different fragments (Slater kernel only).
    pub core_penetration: bool,
    /// Thole induced dipoles.
    pub dipoles: bool,
    /// Intermolecular donor-acceptor edges. `false` gives the "no charge transfer" solution
    /// that defines E_pol.
    pub inter_ct: bool,
    pub solver: Solver,
    /// Largest unknown count solved by dense LU under `Solver::Auto`.
    pub dense_max_unknowns: usize,
    /// Largest unknown count for which `Solver::Auto` falls back to dense LU after a PCG
    /// failure.
    pub dense_fallback_max_unknowns: usize,
    /// Verify on the dense path that the `(q, mu)` Hessian block is positive definite
    /// (Cholesky), so that an indefinite system (polarization catastrophe at a non-physical
    /// contact) is reported instead of returning a saddle point.
    pub check_definite: bool,
    /// Relative residual tolerance and iteration cap of the PCG solver.
    pub pcg_tol: f64,
    pub pcg_max_iter: usize,
    /// Non-periodic far-field electrostatics algorithm (`Exact` default, or opt-in `Fmm` / `Cutoff`).
    pub far_field: FarFieldMode,
    /// History order for MD warm-start extrapolation (`1` = standard previous-step warm-start,
    /// `2..=6` = Kolafa Always-Stable Predictor-Corrector ASPC reducing PCG iterations ~3-5x).
    pub warm_start_order: usize,
    /// Optional fixed-step Truncated Conjugate Gradient cap (`0` = full PCG convergence to `pcg_tol`).
    pub tcg_steps: usize,
    /// Global dispersion scales.
    pub s6: f64,
    pub s8: f64,
    /// Lower bound on `delta_acceptor - delta_donor` (hartree). The validated floor is 12 eV;
    /// set to `f64::NEG_INFINITY` only for ablation studies.
    pub min_ct_gap: f64,
}

impl Default for ShellOptions {
    fn default() -> Self {
        Self {
            r_on: 3.0 * ANGSTROM_TO_BOHR,
            r_off: 4.5 * ANGSTROM_TO_BOHR,
            a_thole: 0.39,
            kernel: CoulombKernel::Slater,
            core_penetration: true,
            dipoles: true,
            inter_ct: true,
            solver: Solver::Auto,
            dense_max_unknowns: 64,
            dense_fallback_max_unknowns: 4800,
            check_definite: true,
            pcg_tol: 1.0e-12,
            pcg_max_iter: 4000,
            far_field: FarFieldMode::Exact,
            warm_start_order: 1,
            tcg_steps: 0,
            s6: 1.0,
            s8: 1.0,
            min_ct_gap: 12.0 * EV_TO_HARTREE,
        }
    }
}

fn invalid<T>(msg: String) -> Result<T, ShellffError> {
    Err(ShellffError::InvalidInput(msg))
}

/// Whether two atoms with the given charge-transfer classes may form an inter-fragment SQE
/// edge: donor-acceptor (`-1` with `+1`) or metallic conductor (`2` with `2`).
#[inline]
pub(crate) fn ct_pair_allowed(ci: i8, cj: i8) -> bool {
    ci * cj == -1 || (ci == 2 && cj == 2)
}

impl ShellSystem {
    pub fn n_atoms(&self) -> usize {
        self.z_val.len()
    }

    /// Whether any atom carries a non-zero local-frame permanent dipole or traceless quadrupole.
    pub fn has_multipoles(&self) -> bool {
        self.v3_physics
            && (self.mu_par.iter().any(|&x| x != 0.0)
                || self.q_zz.iter().any(|&x| x != 0.0)
                || self.q_oo.iter().any(|&x| x != 0.0))
    }

    /// Whether this system has intramolecular 1-5+ pairs (so dipoles/multipoles couple within a fragment).
    pub fn has_intra_pol(&self) -> bool {
        if !self.v3_physics {
            return false;
        }
        // Any fragment with >= 5 atoms can have 1-5+ pairs; check precisely against intra_near.
        let n = self.n_atoms();
        for atoms in self.fragment_atoms() {
            let m = atoms.len();
            if m < 5 {
                continue;
            }
            let total_pairs = m * (m - 1) / 2;
            let near_pairs: usize = atoms
                .iter()
                .map(|&a| self.intra_near.get(a).map_or(0, Vec::len))
                .sum();
            if total_pairs > near_pairs {
                return true;
            }
        }
        let _ = n;
        false
    }

    /// Populate `intra_near` from `self.bonds` (sorted `(j, dist)` for `j > i` and `dist <= 3`).
    pub fn rebuild_intra_near(&mut self) {
        let n = self.n_atoms();
        if !self.v3_physics {
            self.intra_near.clear();
            return;
        }
        let bond_pairs: Vec<(usize, usize)> = self.bonds.iter().map(|b| (b.i, b.j)).collect();
        let neigh = neighbour_lists(n, &bond_pairs);
        let within = pairs_within(&neigh, 3);
        self.intra_near = within
            .into_iter()
            .enumerate()
            .map(|(i, list)| {
                list.into_iter()
                    .filter(|&(j, _)| j > i)
                    .map(|(j, d)| (j as u32, d))
                    .collect()
            })
            .collect();
    }

    /// Atom indices of every fragment, ordered by first appearance.
    pub fn fragment_atoms(&self) -> Vec<Vec<usize>> {
        let mut slot: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (i, &f) in self.frag.iter().enumerate() {
            let k = *slot.entry(f).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[k].push(i);
        }
        groups
    }

    /// Parameters of the atoms in `atoms` only (bonds are remapped; bonds leaving the set
    /// are dropped). Used for the isolated-fragment reference.
    pub fn subsystem(&self, atoms: &[usize]) -> ShellSystem {
        let pick = |v: &[f64]| atoms.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let index: std::collections::HashMap<usize, usize> =
            atoms.iter().enumerate().map(|(k, &a)| (a, k)).collect();
        let local = |g: usize| index.get(&g).copied();
        let mut bond_map = std::collections::HashMap::new();
        let mut sub_bonds = Vec::new();
        for (b_idx, b) in self.bonds.iter().enumerate() {
            if let (Some(i), Some(j)) = (local(b.i), local(b.j)) {
                bond_map.insert(b_idx, sub_bonds.len());
                sub_bonds.push(Bond {
                    i,
                    j,
                    sigma: b.sigma,
                    flux: b.flux,
                    r0: b.r0,
                });
            }
        }
        let sub_angle_fluxes = self
            .angle_fluxes
            .iter()
            .filter_map(|af| {
                Some(AngleFlux {
                    i: local(af.i)?,
                    j: local(af.j)?,
                    k: local(af.k)?,
                    bond_ij: *bond_map.get(&af.bond_ij)?,
                    sign_ij: af.sign_ij,
                    bond_kj: *bond_map.get(&af.bond_kj)?,
                    sign_kj: af.sign_kj,
                    theta0: af.theta0,
                    flux: af.flux,
                    bb_flux: af.bb_flux,
                })
            })
            .collect();
        let pick_opt = |v: &[f64]| -> Vec<f64> {
            if v.is_empty() {
                Vec::new()
            } else {
                atoms.iter().map(|&i| v[i]).collect()
            }
        };
        let sub_sigma_holes: Vec<(usize, usize)> = self
            .sigma_holes
            .iter()
            .filter_map(|&(r, x)| Some((local(r)?, local(x)?)))
            .collect();
        let mut sub = ShellSystem {
            z_val: pick(&self.z_val),
            frag: atoms.iter().map(|&i| self.frag[i]).collect(),
            q_formal: pick(&self.q_formal),
            chi: pick(&self.chi),
            eta: pick(&self.eta),
            slater_a: pick(&self.slater_a),
            alpha: pick(&self.alpha),
            ct_class: atoms.iter().map(|&i| self.ct_class[i]).collect(),
            ct_c: pick(&self.ct_c),
            ct_delta: pick(&self.ct_delta),
            v0: pick(&self.v0),
            rep_k: pick(&self.rep_k),
            c6: pick(&self.c6),
            sqrt_q: pick(&self.sqrt_q),
            bonds: sub_bonds,
            angle_fluxes: sub_angle_fluxes,
            donor_bonds: Vec::new(),
            inter_hb_soft_k2: 0.0,
            inter_hb_ion_amp: 0.0,
            v3_physics: self.v3_physics,
            intra_pen_14: self.intra_pen_14,
            intra_near: Vec::new(),
            mu_par: pick_opt(&self.mu_par),
            q_zz: pick_opt(&self.q_zz),
            q_oo: pick_opt(&self.q_oo),
            sigma_c: pick_opt(&self.sigma_c),
            sigma_holes: sub_sigma_holes,
            solid_overlay: None,
            solid_atom_mask: if self.solid_atom_mask.is_empty() {
                Vec::new()
            } else {
                atoms.iter().map(|&i| self.solid_atom_mask[i]).collect()
            },
        };
        if sub.v3_physics {
            sub.rebuild_intra_near();
        }
        sub
    }

    /// Every fragment as `(atom indices, subsystem)`, ordered by first appearance. Bonds are
    /// distributed in one pass, so the cost is linear in the system size.
    pub fn fragment_subsystems(&self) -> Vec<(Vec<usize>, ShellSystem)> {
        let groups = self.fragment_atoms();
        let mut owner = vec![(0usize, 0usize); self.n_atoms()];
        for (g, atoms) in groups.iter().enumerate() {
            for (k, &a) in atoms.iter().enumerate() {
                owner[a] = (g, k);
            }
        }
        let mut bonds: Vec<Vec<Bond>> = vec![Vec::new(); groups.len()];
        let mut bond_local = vec![usize::MAX; self.bonds.len()];
        for (b_idx, b) in self.bonds.iter().enumerate() {
            let ((gi, i), (gj, j)) = (owner[b.i], owner[b.j]);
            if gi == gj {
                bond_local[b_idx] = bonds[gi].len();
                bonds[gi].push(Bond {
                    i,
                    j,
                    sigma: b.sigma,
                    flux: b.flux,
                    r0: b.r0,
                });
            }
        }
        let mut afs: Vec<Vec<AngleFlux>> = vec![Vec::new(); groups.len()];
        for af in &self.angle_fluxes {
            let ((gi, i), (gj, j), (gk, k)) = (owner[af.i], owner[af.j], owner[af.k]);
            let (bij, bkj) = (bond_local[af.bond_ij], bond_local[af.bond_kj]);
            if gi == gj && gk == gj && bij != usize::MAX && bkj != usize::MAX {
                afs[gj].push(AngleFlux {
                    i,
                    j,
                    k,
                    bond_ij: bij,
                    sign_ij: af.sign_ij,
                    bond_kj: bkj,
                    sign_kj: af.sign_kj,
                    theta0: af.theta0,
                    flux: af.flux,
                    bb_flux: af.bb_flux,
                });
            }
        }
        let mut shs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); groups.len()];
        for &(r, x) in &self.sigma_holes {
            let ((gr, lr), (gx, lx)) = (owner[r], owner[x]);
            if gr == gx {
                shs[gr].push((lr, lx));
            }
        }
        groups
            .into_iter()
            .zip(bonds.into_iter().zip(afs.into_iter().zip(shs)))
            .map(|(atoms, (bonds, (angle_fluxes, sigma_holes)))| {
                let pick = |v: &[f64]| atoms.iter().map(|&i| v[i]).collect::<Vec<f64>>();
                let pick_opt = |v: &[f64]| -> Vec<f64> {
                    if v.is_empty() {
                        Vec::new()
                    } else {
                        atoms.iter().map(|&i| v[i]).collect()
                    }
                };
                let mut sub = ShellSystem {
                    z_val: pick(&self.z_val),
                    frag: atoms.iter().map(|&i| self.frag[i]).collect(),
                    q_formal: pick(&self.q_formal),
                    chi: pick(&self.chi),
                    eta: pick(&self.eta),
                    slater_a: pick(&self.slater_a),
                    alpha: pick(&self.alpha),
                    ct_class: atoms.iter().map(|&i| self.ct_class[i]).collect(),
                    ct_c: pick(&self.ct_c),
                    ct_delta: pick(&self.ct_delta),
                    v0: pick(&self.v0),
                    rep_k: pick(&self.rep_k),
                    c6: pick(&self.c6),
                    sqrt_q: pick(&self.sqrt_q),
                    bonds,
                    angle_fluxes,
                    donor_bonds: Vec::new(),
                    inter_hb_soft_k2: 0.0,
                    inter_hb_ion_amp: 0.0,
                    v3_physics: self.v3_physics,
                    intra_pen_14: self.intra_pen_14,
                    intra_near: Vec::new(),
                    mu_par: pick_opt(&self.mu_par),
                    q_zz: pick_opt(&self.q_zz),
                    q_oo: pick_opt(&self.q_oo),
                    sigma_c: pick_opt(&self.sigma_c),
                    sigma_holes,
                    solid_overlay: None,
                    solid_atom_mask: if self.solid_atom_mask.is_empty() {
                        Vec::new()
                    } else {
                        atoms.iter().map(|&i| self.solid_atom_mask[i]).collect()
                    },
                };
                if sub.v3_physics {
                    sub.rebuild_intra_near();
                }
                (atoms, sub)
            })
            .collect()
    }

    /// Check array sizes, finiteness and the parameter constraints the functional relies on.
    pub fn validate(&self, opts: &ShellOptions) -> Result<(), ShellffError> {
        let n = self.n_atoms();
        let real: [(&str, &[f64]); 12] = [
            ("z_val", &self.z_val),
            ("q_formal", &self.q_formal),
            ("chi", &self.chi),
            ("eta", &self.eta),
            ("slater_a", &self.slater_a),
            ("alpha", &self.alpha),
            ("ct_c", &self.ct_c),
            ("ct_delta", &self.ct_delta),
            ("v0", &self.v0),
            ("rep_k", &self.rep_k),
            ("c6", &self.c6),
            ("sqrt_q", &self.sqrt_q),
        ];
        for (name, v) in real {
            if v.len() != n {
                return invalid(format!("{name} has length {}, expected {n}", v.len()));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return invalid(format!("{name} contains non-finite values"));
            }
        }
        for (name, v) in [
            ("mu_par", &self.mu_par),
            ("q_zz", &self.q_zz),
            ("q_oo", &self.q_oo),
            ("sigma_c", &self.sigma_c),
        ] {
            if !v.is_empty() {
                if v.len() != n {
                    return invalid(format!("{name} has length {}, expected {n}", v.len()));
                }
                if v.iter().any(|x| !x.is_finite()) {
                    return invalid(format!("{name} contains non-finite values"));
                }
            }
        }
        if self.sigma_c.iter().any(|&x| x < 0.0) {
            return invalid("sigma_c entries must be >= 0".into());
        }
        if self.frag.len() != n || self.ct_class.len() != n {
            return invalid(format!("frag/ct_class must have length {n}"));
        }
        if self.ct_class.iter().any(|c| !(-1..=2).contains(c)) {
            return invalid("ct_class entries must be -1, 0, +1 or 2 (metallic)".into());
        }
        for i in 0..n {
            if self.slater_a[i] <= 0.0 || self.alpha[i] <= 0.0 || self.eta[i] <= 0.0 {
                return invalid(format!("atom {i}: slater_a, alpha and eta must be > 0"));
            }
            // Self-repulsion of a Slater density; keeps the hardness matrix positive definite.
            if opts.kernel == CoulombKernel::Slater
                && self.eta[i] < 5.0 / 16.0 * self.slater_a[i] * (1.0 - 1.0e-12)
            {
                return invalid(format!("atom {i}: eta must be >= (5/16) slater_a"));
            }
            // Self-repulsion of the Gaussian behind erf(g r)/r: J_ii(r -> 0) = sqrt(2/pi) a.
            if opts.kernel == CoulombKernel::Erf
                && self.eta[i]
                    < (2.0 / std::f64::consts::PI).sqrt() * self.slater_a[i] * (1.0 - 1.0e-12)
            {
                return invalid(format!(
                    "atom {i}: eta must be >= sqrt(2/pi) slater_a for the erf kernel"
                ));
            }
            if self.c6[i] < 0.0 || self.sqrt_q[i] < 0.0 {
                return invalid(format!("atom {i}: c6 and sqrt_q must be >= 0"));
            }
        }
        for b in &self.bonds {
            if b.i >= n || b.j >= n || b.i == b.j {
                return invalid(format!("bond ({}, {}) is out of range", b.i, b.j));
            }
            if self.frag[b.i] != self.frag[b.j] {
                return invalid(format!("bond ({}, {}) joins two fragments", b.i, b.j));
            }
            if b.sigma <= 0.0 || !b.sigma.is_finite() {
                return invalid(format!("bond ({}, {}): sigma must be > 0", b.i, b.j));
            }
            if !b.flux.is_finite() || !b.r0.is_finite() || b.r0 < 0.0 {
                return invalid(format!(
                    "bond ({}, {}): flux and r0 must be finite (r0 >= 0)",
                    b.i, b.j
                ));
            }
        }
        let nb = self.bonds.len();
        for af in &self.angle_fluxes {
            if af.i >= n || af.j >= n || af.k >= n || af.bond_ij >= nb || af.bond_kj >= nb {
                return invalid("angle_flux index out of range".into());
            }
            if !af.flux.is_finite()
                || !af.bb_flux.is_finite()
                || !af.theta0.is_finite()
                || af.theta0 <= 0.0
            {
                return invalid(
                    "angle_flux flux, bb_flux and theta0 must be finite (theta0 > 0)".into(),
                );
            }
        }
        let bond_pairs: Vec<(usize, usize)> = self.bonds.iter().map(|b| (b.i, b.j)).collect();
        check_fragments_connected(&self.frag, &bond_pairs)?;
        let mut has_bond_free_solid = false;
        let mut solid_total_q = 0.0;
        for atoms in self.fragment_atoms() {
            let total: f64 = atoms.iter().map(|&a| self.q_formal[a]).sum();
            let is_bf_solid = atoms.len() == 1
                && self.solid_atom_mask.get(atoms[0]).copied().unwrap_or(false);
            if is_bf_solid {
                has_bond_free_solid = true;
                solid_total_q += total;
            } else if (total - total.round()).abs() > 1.0e-8 {
                return invalid(format!(
                    "fragment {}: formal charges sum to {total:.6}, expected an integer",
                    self.frag[atoms[0]]
                ));
            }
        }
        if has_bond_free_solid && (solid_total_q - solid_total_q.round()).abs() > 1.0e-8 {
            return invalid(format!(
                "bond-free solid formal charges sum to {solid_total_q:.6}, expected an integer"
            ));
        }
        if !(opts.pcg_tol > 0.0 && opts.pcg_tol < 1.0) {
            return invalid("pcg_tol must lie in (0, 1)".into());
        }
        if !(opts.r_on > 0.0 && opts.r_off > opts.r_on) {
            return invalid("switch radii must satisfy 0 < r_on < r_off".into());
        }
        let active = |cls: i8| {
            (0..n)
                .filter(move |&i| self.ct_class[i] == cls && self.ct_c[i] != 0.0)
                .map(|i| self.ct_delta[i])
        };
        let acc_min = active(1).fold(f64::INFINITY, f64::min);
        let don_max = active(-1).fold(f64::NEG_INFINITY, f64::max);
        if acc_min.is_finite() && don_max.is_finite() && acc_min - don_max < opts.min_ct_gap {
            return invalid(format!(
                "charge-transfer gap delta_acc - delta_don = {:.4} Eh is below the floor {:.4} Eh",
                acc_min - don_max,
                opts.min_ct_gap
            ));
        }
        Ok(())
    }
}

pub(crate) fn coincident_atoms(i: usize, j: usize) -> ShellffError {
    ShellffError::InvalidInput(format!(
        "atoms {i} and {j} coincide (zero distance); check for duplicated atoms or \
         overlapping molecules"
    ))
}

pub(crate) fn check_positions(pos: &[[f64; 3]], n: usize) -> Result<(), ShellffError> {
    if pos.len() != n {
        return invalid(format!("positions have length {}, expected {n}", pos.len()));
    }
    if pos.iter().flatten().any(|x| !x.is_finite()) {
        return invalid("positions contain non-finite values".into());
    }
    Ok(())
}
