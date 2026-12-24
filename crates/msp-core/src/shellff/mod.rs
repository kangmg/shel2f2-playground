//! `shellff`: variational intermolecular potential for microsolvation sampling.
//!
//! Switched split-charge equilibration + Thole induced dipoles + Slater-shielded Coulomb
//! with core penetration ([`ssqe`]), density-overlap exchange repulsion and Tang-Toennies
//! dispersion ([`pairwise`]), plus a built-in intramolecular force field ([`intra`]) so that
//! flexible solutes and solvents can be sampled. See `README.md` in this directory for the
//! equation map, the unit conventions and what v1 leaves out.
//!
//! The kernels work in atomic units; [`ShellffModel`] is the crate-facing entry point in
//! Angstrom / eV. The module does not depend on the rest of the crate.

mod fast_large;
mod fmm;
pub mod gnn;
pub mod graphref;
pub mod intra;
pub mod kernels;
pub mod linalg;
pub mod pairwise;
pub mod params;
pub mod pbc;
#[cfg(feature = "python")]
pub(crate) mod respa;
#[cfg(all(feature = "cuda-skip-miri", not(miri)))]
mod pbc_cuda;
#[cfg(all(feature = "cuda-skip-miri", not(miri)))]
mod pbc_cuda_ewald;
#[cfg(all(feature = "python", feature = "cuda-skip-miri", not(miri)))]
pub(crate) mod water_md;
#[cfg(all(feature = "cuda-skip-miri", not(miri)))]
mod pbc_cuda_solve;
pub mod provisional;
pub mod reference;
pub mod solid;
mod spme;
mod xl;
pub mod ssqe;
pub mod topo;
pub mod topology;
pub mod typed;
pub mod typing;
pub mod units;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_intra;

pub use gnn::{GraphResiduals, MpnnLayer, NeuralParamModel};
pub use graphref::{GraphReference, RefGeom};
pub use intra::{IntraEnergies, IntraOptions, IntraParams};
pub use params::{Bond, CoulombKernel, FarFieldMode, ShellOptions, ShellSystem, ShellffError, Solver};
pub use pbc::{
    detect_fragments_pbc, eval_model_pbc, unwrap_positions_pbc, Cell, PbcOptions, PbcRecipMethod,
    ShellffPbcResult,
};
pub use provisional::{ParameterTable, TypeParams};
pub use reference::IsolatedReference;
pub use solid::{CompiledSolidOverlay, SolidOverlaySpec};
pub use ssqe::{SolveStats, SsqeSolution, WarmGuess};
pub use typed::{
    AngleTypeParams, BondTypeParams, ImproperTypeParams, TorsionTypeParams, TypedTable,
};

use units::{ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, HARTREE_TO_EV};

/// Interaction energy of a cluster and its analytic gradient, in atomic units.
#[derive(Clone, Debug)]
pub struct Interaction {
    /// `E_chg - sum_A E_chg^iso(A) + E_xr + E_disp` (hartree).
    pub energy: f64,
    /// `dE/dR` (hartree/bohr).
    pub gradient: Vec<[f64; 3]>,
    /// Charge-functional part of the interaction (electrostatics + polarization + CT).
    pub charge_functional: f64,
    pub exchange_repulsion: f64,
    pub dispersion: f64,
    /// Solution of the cluster charge functional (charges, dipoles, diagnostics); pass it
    /// back as `guess` to warm-start the next nearby geometry.
    pub solution: SsqeSolution,
    /// Isolated-fragment reference at this geometry (energy, gradient, charges).
    pub isolated: IsolatedReference,
}

/// Post-hoc energy components (hartree). `elst + pol + ct` is the charge-functional part
/// of the interaction energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Components {
    /// Intermolecular electrostatics of the isolated-fragment charges (with penetration).
    pub elst: f64,
    /// Relaxation without intermolecular charge flow (intramolecular flow + dipoles).
    pub pol: f64,
    /// Remaining lowering once the donor-acceptor edges are switched on.
    pub ct: f64,
    pub xr: f64,
    pub disp: f64,
}

/// Interaction energy and gradient at `pos` (bohr).
pub fn interaction(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    guess: Option<&SsqeSolution>,
) -> Result<Interaction, ShellffError> {
    sys.validate(opts)?;
    interaction_unchecked(sys, pos, opts, guess)
}

/// [`interaction`] for a system that has been validated already (model evaluation).
fn interaction_unchecked(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    guess: Option<&SsqeSolution>,
) -> Result<Interaction, ShellffError> {
    let warm = guess.map(SsqeSolution::warm_guess);
    interaction_unchecked_warm(sys, pos, opts, warm.as_ref())
}

fn interaction_unchecked_warm(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    guess: Option<&WarmGuess>,
) -> Result<Interaction, ShellffError> {
    interaction_unchecked_cached(sys, None, pos, opts, guess, None, true)
}

fn interaction_unchecked_cached(
    sys: &ShellSystem,
    cached_frags: Option<&[reference::CachedFragment]>,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    guess: Option<&WarmGuess>,
    frag_warms: Option<&mut [Option<WarmGuess>]>,
    need_iso_grad: bool,
) -> Result<Interaction, ShellffError> {
    let single_frag = match cached_frags {
        Some(f) => f.len() <= 1,
        None => sys.frag.first().is_none_or(|&f0| sys.frag.iter().all(|&f| f == f0)),
    };
    if single_frag {
        // Without other fragments, inter-fragment charge fields and CT edges vanish identically.
        // In v3, fragments with 1-5+ pairs still carry intramolecular Thole dipoles; otherwise
        // induced dipoles vanish identically (permanent dipoles still enter via `mu_perm`).
        let has_intra_pol = match cached_frags.and_then(|f| f.first()) {
            Some(f) => f.has_intra_pol,
            None => sys.has_intra_pol(),
        };
        let need_dip = opts.dipoles && has_intra_pol;
        let eff_opts = ShellOptions {
            dipoles: need_dip,
            inter_ct: false,
            ..*opts
        };
        let solution = ssqe::solve_with_warm(sys, pos, &eff_opts, guess)?;
        let iso_grad = ssqe::gradient(sys, &solution);
        let isolated = IsolatedReference {
            energy: solution.energy,
            gradient: iso_grad,
            charges: solution.q.clone(),
        };
        let mut ov_e = 0.0;
        let mut ov_grad = vec![[0.0; 3]; sys.n_atoms()];
        if let Some(ov) = &sys.solid_overlay {
            ov_e = ov.eval_nonperiodic(sys, opts, pos, &mut ov_grad);
        }
        return Ok(Interaction {
            energy: ov_e,
            gradient: ov_grad,
            charge_functional: 0.0,
            exchange_repulsion: ov_e,
            dispersion: 0.0,
            solution,
            isolated,
        });
    }
    let solution = ssqe::solve_with_warm(sys, pos, opts, guess)?;
    let mut gradient = ssqe::gradient(sys, &solution);
    let isolated = match cached_frags {
        Some(frags) => {
            reference::isolated_reference_cached(sys, frags, pos, opts, frag_warms, need_iso_grad)?
        }
        None => reference::isolated_reference(sys, pos, opts)?,
    };
    if need_iso_grad {
        for (g, g_iso) in gradient.iter_mut().zip(&isolated.gradient) {
            for k in 0..3 {
                g[k] -= g_iso[k];
            }
        }
    }
    let mut pair = pairwise::pair_terms(sys, pos, opts, &mut gradient);
    if let Some(ov) = &sys.solid_overlay {
        pair.exchange_repulsion += ov.eval_nonperiodic(sys, opts, pos, &mut gradient);
    }
    let charge_functional = solution.energy - isolated.energy;
    Ok(Interaction {
        energy: charge_functional + pair.exchange_repulsion + pair.dispersion,
        gradient,
        charge_functional,
        exchange_repulsion: pair.exchange_repulsion,
        dispersion: pair.dispersion,
        solution,
        isolated,
    })
}

fn components_of(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    full: &Interaction,
) -> Result<Components, ShellffError> {
    let no_ct_opts = ShellOptions {
        inter_ct: false,
        ..*opts
    };
    let no_ct =
        ssqe::solve(sys, pos, &no_ct_opts, Some(&full.solution))?.energy - full.isolated.energy;
    let elst = ssqe::frozen_electrostatics(sys, pos, opts, &full.isolated.charges)?;
    Ok(Components {
        elst,
        pol: no_ct - elst,
        ct: full.charge_functional - no_ct,
        xr: full.exchange_repulsion,
        disp: full.dispersion,
    })
}

/// Energy decomposition at `pos` (bohr); costs one extra solve without intermolecular edges.
pub fn decompose(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
) -> Result<Components, ShellffError> {
    let full = interaction(sys, pos, opts, None)?;
    components_of(sys, pos, opts, &full)
}

/// Energy terms of one evaluation. Units follow the producer: hartree from
/// [`ShellffModel::eval_atomic`], eV from [`ShellffModel::eval`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnergyTerms {
    /// Intermolecular charge functional `E_chg - sum_A E_chg^iso(A)` (elst + pol + CT).
    pub charge_functional: f64,
    /// Intermolecular exchange repulsion and dispersion.
    pub exchange_repulsion: f64,
    pub dispersion: f64,
    /// Intramolecular terms (all zero for an interaction-only model).
    pub intra: IntraEnergies,
}

impl EnergyTerms {
    pub fn inter(&self) -> f64 {
        self.charge_functional + self.exchange_repulsion + self.dispersion
    }

    pub fn total(&self) -> f64 {
        self.inter() + self.intra.total()
    }

    fn scaled(&self, s: f64) -> Self {
        Self {
            charge_functional: self.charge_functional * s,
            exchange_repulsion: self.exchange_repulsion * s,
            dispersion: self.dispersion * s,
            intra: IntraEnergies {
                bond: self.intra.bond * s,
                angle: self.intra.angle * s,
                torsion: self.intra.torsion * s,
                improper: self.intra.improper * s,
                exchange_repulsion: self.intra.exchange_repulsion * s,
                dispersion: self.intra.dispersion * s,
                electrostatic: self.intra.electrostatic * s,
            },
        }
    }
}

/// Result of [`ShellffModel::eval`] in the crate convention (Angstrom, eV, e).
#[derive(Clone, Debug)]
pub struct ShellffResult {
    /// Total energy: interaction energy plus, for a model with intramolecular terms, the
    /// intramolecular energy.
    pub energy_ev: f64,
    /// Forces `-dE/dR` (eV/Angstrom).
    pub forces: Vec<[f64; 3]>,
    /// Equilibrated atomic charges (e).
    pub charges: Vec<f64>,
    /// Induced dipoles (e Angstrom).
    pub dipoles: Vec<[f64; 3]>,
    /// Energy terms (eV); they sum to `energy_ev`.
    pub terms: EnergyTerms,
    pub stats: SolveStats,
}

/// Post-hoc decomposition of a model evaluation (eV): the five intermolecular components
/// and the intramolecular terms. Everything sums to the total energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelComponents {
    pub inter: Components,
    pub intra: IntraEnergies,
}

/// Evaluation in atomic units (bohr, hartree).
#[derive(Clone, Debug)]
pub struct AtomicEvaluation {
    pub energy: f64,
    /// `dE/dR` (hartree/bohr).
    pub gradient: Vec<[f64; 3]>,
    pub terms: EnergyTerms,
    pub interaction: Interaction,
}

/// A parameterised system plus options: the Angstrom / eV entry point used by the rest of
/// the crate and by the Python binding. Topology, atom typing, electronegativities and the
/// intramolecular parameters are fixed when the model is built; evaluating a frame never
/// re-derives them, so the forces are the exact derivative of the energy for any distortion.
pub struct ShellffModel {
    pub system: ShellSystem,
    pub options: ShellOptions,
    /// Intramolecular force field; `None` gives the interaction energy only (rigid-fragment
    /// workflows, or an external engine supplies the intramolecular energy).
    pub intra: Option<IntraParams>,
    /// Covalent bonds of the reference topology (`i < j`, sorted).
    pub bonds: Vec<(usize, usize)>,
    /// Reference (isolated-molecule) charges the electronegativities reproduce.
    pub ref_charges: Vec<f64>,
    /// Atom type names when the model was built from a universal [`TypedTable`].
    pub atom_types: Option<Vec<&'static str>>,
    /// Compact PCG / ASPC warm-start history (`O(k * (N + E))`); speeds up sequential MD /
    /// optimisation steps without blocking concurrent batch evaluations (`try_lock`).
    warm: std::sync::Mutex<ssqe::AspcHistory>,
    contacts: std::sync::Mutex<Option<std::sync::Arc<pbc::ContactList>>>,
    /// Pre-built per-fragment subsystems cached once at setup for fast `isolated_reference`.
    cached_frags: Vec<reference::CachedFragment>,
    /// Per-fragment PCG warm-start cache for multi-fragment systems with large `1-5+` fragments.
    frag_warms: std::sync::Mutex<Vec<Option<WarmGuess>>>,
}

impl Clone for ShellffModel {
    fn clone(&self) -> Self {
        Self {
            system: self.system.clone(),
            options: self.options,
            intra: self.intra.clone(),
            bonds: self.bonds.clone(),
            ref_charges: self.ref_charges.clone(),
            atom_types: self.atom_types.clone(),
            warm: std::sync::Mutex::new(ssqe::AspcHistory::default()),
            contacts: std::sync::Mutex::new(None),
            cached_frags: self.cached_frags.clone(),
            frag_warms: std::sync::Mutex::new(vec![None; self.cached_frags.len()]),
        }
    }
}

impl std::fmt::Debug for ShellffModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShellffModel")
            .field("n_atoms", &self.system.n_atoms())
            .field("options", &self.options)
            .field("has_intra", &self.intra.is_some())
            .field("n_bonds", &self.bonds.len())
            .field("typed", &self.atom_types.is_some())
            .finish()
    }
}

impl ShellffModel {
    /// Interaction-only model with the PROVISIONAL parameter table (see [`provisional`]).
    pub fn provisional(
        z: &[i32],
        ref_pos_ang: &[[f64; 3]],
        fragment_ids: &[u32],
        formal_charges: &[f64],
        ref_charges: Option<&[f64]>,
        options: ShellOptions,
    ) -> Result<Self, ShellffError> {
        Self::build(
            z,
            ref_pos_ang,
            fragment_ids,
            formal_charges,
            ref_charges,
            None,
            options,
            None,
        )
    }

    /// Model with the PROVISIONAL parameter table. `bonds` replaces the covalent-radius bond
    /// detection at `ref_pos_ang`; `intra` adds the built-in intramolecular force field
    /// (PROVISIONAL rules, see [`intra`]).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        z: &[i32],
        ref_pos_ang: &[[f64; 3]],
        fragment_ids: &[u32],
        formal_charges: &[f64],
        ref_charges: Option<&[f64]>,
        bonds: Option<&[(usize, usize)]>,
        options: ShellOptions,
        intra: Option<IntraOptions>,
    ) -> Result<Self, ShellffError> {
        Self::build_with_table(
            z,
            ref_pos_ang,
            fragment_ids,
            formal_charges,
            ref_charges,
            bonds,
            options,
            intra,
            &provisional::ParameterTable::provisional(),
        )
    }

    /// [`ShellffModel::build`] with an explicit atom-type table (e.g. from a fitted parameter
    /// file) instead of the provisional one. The global Thole width and dispersion scales
    /// are part of `options`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_table(
        z: &[i32],
        ref_pos_ang: &[[f64; 3]],
        fragment_ids: &[u32],
        formal_charges: &[f64],
        ref_charges: Option<&[f64]>,
        bonds: Option<&[(usize, usize)]>,
        options: ShellOptions,
        intra: Option<IntraOptions>,
        table: &provisional::ParameterTable,
    ) -> Result<Self, ShellffError> {
        let built = provisional::system_with_table(
            z,
            ref_pos_ang,
            fragment_ids,
            formal_charges,
            ref_charges,
            bonds,
            &options,
            table,
        )?;
        Self::assemble(
            z,
            &RefGeom::from_positions(
                &ref_pos_ang
                    .iter()
                    .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
                    .collect::<Vec<_>>(),
            ),
            built,
            None,
            options,
            intra,
            None,
            None,
        )
    }

    /// Build a model from a universal [`TypedTable`]: atom types from the molecular graph,
    /// reference charges from the type electronegativities (unless `ref_charges` overrides
    /// them) and intramolecular terms from type tuples with the generic rules as fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_typed_table(
        z: &[i32],
        ref_pos_ang: &[[f64; 3]],
        fragment_ids: &[u32],
        formal_charges: &[f64],
        ref_charges: Option<&[f64]>,
        bonds: Option<&[(usize, usize)]>,
        options: ShellOptions,
        intra: Option<IntraOptions>,
        table: &TypedTable,
    ) -> Result<Self, ShellffError> {
        Self::build_with_typed_table_graph(
            z,
            ref_pos_ang,
            fragment_ids,
            formal_charges,
            ref_charges,
            bonds,
            options,
            intra,
            table,
            None,
        )
    }

    /// [`ShellffModel::build_with_typed_table`] with an optional [`GraphReference`] supplying
    /// conformer-invariant equilibrium bond lengths and angles for unseen fragments.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_typed_table_graph(
        z: &[i32],
        ref_pos_ang: &[[f64; 3]],
        fragment_ids: &[u32],
        formal_charges: &[f64],
        ref_charges: Option<&[f64]>,
        bonds: Option<&[(usize, usize)]>,
        options: ShellOptions,
        intra: Option<IntraOptions>,
        table: &TypedTable,
        graph: Option<&GraphReference>,
    ) -> Result<Self, ShellffError> {
        let typed = typed::system_with_typed_table(
            z,
            ref_pos_ang,
            fragment_ids,
            formal_charges,
            ref_charges,
            bonds,
            &options,
            table,
            graph,
        )?;
        Self::assemble(
            z,
            &typed.geom,
            typed.built,
            Some(typed.atom_types),
            options,
            intra,
            Some(table),
            typed.gnn_residuals.as_ref(),
        )
    }

    /// [`ShellffModel::build_with_typed_table_graph`] with an optional [`SolidOverlaySpec`]
    /// (custom solid atom types, Damped Buckingham + Morse pair cross-terms, 3-body SW, EAM)
    /// and optional per-atom solid type names (`None` keeps the built-in molecular type).
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_typed_table_overlay(
        z: &[i32],
        ref_pos_ang: &[[f64; 3]],
        fragment_ids: &[u32],
        formal_charges: &[f64],
        ref_charges: Option<&[f64]>,
        bonds: Option<&[(usize, usize)]>,
        options: ShellOptions,
        intra: Option<IntraOptions>,
        table: &TypedTable,
        graph: Option<&GraphReference>,
        overlay: Option<&SolidOverlaySpec>,
        atom_solid_types: Option<&[Option<String>]>,
    ) -> Result<Self, ShellffError> {
        // Use canonical monatomic typing charges for bond-free solid sites during initial
        // base typing (so metallic q=0 or fractional ionic charges like Mg +1.4 / Na +0.4
        // never trip the molecular monatomic ion-charge check); `attach_solid_overlay`
        // immediately restores the exact overlay `q_formal` and validates integer total charge.
        let init_qf: Vec<f64> = if let Some(ov) = overlay {
            (0..z.len())
                .map(|i| {
                    let chosen = if let Some(ast) = atom_solid_types {
                        ast.get(i).and_then(|s| s.as_deref())
                    } else {
                        ov.element_map.get(&z[i]).map(String::as_str)
                    };
                    if chosen.and_then(|s| ov.solid_types.get(s)).is_some_and(|sp| sp.bond_free) {
                        match z[i] {
                            3 | 11 | 19 | 37 | 55 => 1.0,
                            12 | 20 | 30 => 2.0,
                            9 | 17 | 35 | 53 => -1.0,
                            _ => formal_charges[i].round(),
                        }
                    } else {
                        formal_charges[i]
                    }
                })
                .collect()
        } else {
            formal_charges.to_vec()
        };
        let mut typed = typed::system_with_typed_table(
            z,
            ref_pos_ang,
            fragment_ids,
            &init_qf,
            ref_charges,
            bonds,
            &options,
            table,
            graph,
        )?;
        if let Some(ov) = overlay {
            solid::attach_solid_overlay(
                &mut typed.built.system,
                z,
                &typed.atom_types,
                ov,
                atom_solid_types,
                options.kernel,
                table.ct_gap,
            )?;
            // Sync ref_charges on bond-free 1-atom solid fragments to their overridden q_formal
            let mut frag_count = std::collections::HashMap::<u32, usize>::new();
            for &f in &typed.built.system.frag {
                *frag_count.entry(f).or_insert(0) += 1;
            }
            for i in 0..z.len() {
                if frag_count.get(&typed.built.system.frag[i]).copied().unwrap_or(0) == 1 {
                    typed.built.ref_charges[i] = typed.built.system.q_formal[i];
                }
            }
            typed.built.system.validate(&options)?;
        }
        Self::assemble(
            z,
            &typed.geom,
            typed.built,
            Some(typed.atom_types),
            options,
            intra,
            Some(table),
            typed.gnn_residuals.as_ref(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        z: &[i32],
        geom: &RefGeom,
        built: provisional::ProvisionalSystem,
        atom_types: Option<Vec<&'static str>>,
        options: ShellOptions,
        intra: Option<IntraOptions>,
        typed_table: Option<&TypedTable>,
        gnn_res: Option<&GraphResiduals>,
    ) -> Result<Self, ShellffError> {
        let cached_frags = reference::build_cached_fragments(&built.system);
        let n_frags = cached_frags.len();
        let mut model = Self {
            system: built.system,
            options,
            intra: None,
            bonds: built.bonds,
            ref_charges: built.ref_charges,
            atom_types,
            warm: std::sync::Mutex::new(ssqe::AspcHistory::default()),
            contacts: std::sync::Mutex::new(None),
            cached_frags,
            frag_warms: std::sync::Mutex::new(vec![None; n_frags]),
        };
        if let Some(iopts) = intra {
            let mut params =
                intra::provisional_intra(z, geom, &model.bonds, &model.ref_charges, &iopts)?;
            if let (Some(table), Some(types)) = (typed_table, model.atom_types.as_ref()) {
                typed::apply_intra_table_with_gnn(&mut params, geom, types, table, gnn_res);
            }
            let p0_by_bond: Vec<f64> = model
                .system
                .bonds
                .iter()
                .map(|b| -b.sigma * (model.system.v0[b.i] - model.system.v0[b.j]))
                .collect();
            for (b, &p0) in model.system.bonds.iter().zip(&p0_by_bond) {
                if b.flux != 0.0 {
                    params.cf_exclusions.push(intra::FluxExclusion {
                        i: b.i,
                        j: b.j,
                        r0: b.r0,
                        flux: b.flux,
                        p0,
                    });
                }
            }
            for af in &model.system.angle_fluxes {
                if af.flux != 0.0 {
                    let p0_sum =
                        af.sign_ij * p0_by_bond[af.bond_ij] + af.sign_kj * p0_by_bond[af.bond_kj];
                    params.af_exclusions.push(intra::AngleFluxExclusion {
                        i: af.i,
                        j: af.j,
                        k: af.k,
                        theta0: af.theta0,
                        flux: af.flux,
                        p0_sum,
                    });
                }
                if af.bb_flux != 0.0 {
                    let b1 = &model.system.bonds[af.bond_ij];
                    let b2 = &model.system.bonds[af.bond_kj];
                    params.cf_exclusions.push(intra::FluxExclusion {
                        i: b1.i,
                        j: b1.j,
                        r0: b1.r0,
                        flux: af.bb_flux,
                        p0: af.sign_kj * p0_by_bond[af.bond_kj],
                    });
                    params.cf_exclusions.push(intra::FluxExclusion {
                        i: b2.i,
                        j: b2.j,
                        r0: b2.r0,
                        flux: af.bb_flux,
                        p0: af.sign_ij * p0_by_bond[af.bond_ij],
                    });
                }
            }
            // Make the intramolecular electrostatic term vanish at the reference geometry
            // (virtual distance matrix for graph-canonical fragments, geometric ref_pos otherwise).
            let (iso_energy, _) = reference::isolated_reference_geom(&model.system, geom, &options)?;
            let excl_at_ref = params.reference_exclusion_energy(&model.system, &options, geom);
            params.es_offset = iso_energy + excl_at_ref;
            model.intra = Some(params);
        }
        Ok(model)
    }

    pub fn n_atoms(&self) -> usize {
        self.system.n_atoms()
    }

    /// Energy, gradient and terms at `pos` (bohr) in atomic units.
    pub fn eval_atomic(
        &self,
        pos: &[[f64; 3]],
        guess: Option<&SsqeSolution>,
    ) -> Result<AtomicEvaluation, ShellffError> {
        let warm = guess.map(SsqeSolution::warm_guess);
        self.eval_atomic_warm(pos, warm.as_ref(), false, true)
    }

    fn eval_atomic_warm(
        &self,
        pos: &[[f64; 3]],
        guess: Option<&WarmGuess>,
        use_frag_warms: bool,
        need_iso_grad: bool,
    ) -> Result<AtomicEvaluation, ShellffError> {
        self.eval_atomic_warm_with_opts(pos, &self.options, guess, use_frag_warms, need_iso_grad)
    }

    fn eval_atomic_warm_with_opts(
        &self,
        pos: &[[f64; 3]],
        opts: &ShellOptions,
        guess: Option<&WarmGuess>,
        use_frag_warms: bool,
        need_iso_grad: bool,
    ) -> Result<AtomicEvaluation, ShellffError> {
        let mut local_warms = if use_frag_warms && self.cached_frags.len() > 1 {
            self.frag_warms.try_lock().ok().map(|g| g.clone())
        } else {
            None
        };
        let eff_iso_grad = need_iso_grad || self.intra.is_none();
        let out = interaction_unchecked_cached(
            &self.system,
            Some(&self.cached_frags),
            pos,
            opts,
            guess,
            local_warms.as_deref_mut(),
            eff_iso_grad,
        )?;
        if let Some(ws) = local_warms {
            if let Ok(mut slot) = self.frag_warms.try_lock() {
                *slot = ws;
            }
        }
        let mut gradient = out.gradient.clone();
        let mut terms = EnergyTerms {
            charge_functional: out.charge_functional,
            exchange_repulsion: out.exchange_repulsion,
            dispersion: out.dispersion,
            intra: IntraEnergies::default(),
        };
        if let Some(params) = &self.intra {
            let mut e = params.evaluate(&self.system, pos, opts, &mut gradient);
            // Intramolecular electrostatics: the isolated-fragment functional (already
            // solved for the interaction energy) minus the excluded reference-charge pairs.
            e.electrostatic += out.isolated.energy - params.es_offset;
            if eff_iso_grad || self.cached_frags.len() <= 1 {
                for (g, g_iso) in gradient.iter_mut().zip(&out.isolated.gradient) {
                    for k in 0..3 {
                        g[k] += g_iso[k];
                    }
                }
            }
            terms.intra = e;
        }
        Ok(AtomicEvaluation {
            energy: terms.total(),
            gradient,
            terms,
            interaction: out,
        })
    }

    /// Clear any cached PCG / ASPC warm-start history (useful when jumping to an unrelated geometry).
    pub fn reset_warm_start(&self) {
        if let Ok(mut guard) = self.warm.try_lock() {
            guard.clear();
        }
        if let Ok(mut guard) = self.frag_warms.try_lock() {
            for slot in guard.iter_mut() {
                *slot = None;
            }
        }
    }

    /// Energy, forces, charges, induced dipoles and energy terms at `pos_ang` (Angstrom).
    pub fn eval(&self, pos_ang: &[[f64; 3]]) -> Result<ShellffResult, ShellffError> {
        self.eval_with_options(pos_ang, self.options)
    }

    /// Non-periodic evaluation with explicit [`ShellOptions`] override (e.g. `FarFieldMode::Fmm`,
    /// `FarFieldMode::Cutoff`, `warm_start_order`, `pcg_tol`, `tcg_steps`) without rebuilding the model.
    pub fn eval_with_options(
        &self,
        pos_ang: &[[f64; 3]],
        opts: ShellOptions,
    ) -> Result<ShellffResult, ShellffError> {
        let pos: Vec<[f64; 3]> = pos_ang
            .iter()
            .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
            .collect();
        let unknowns = if opts.dipoles {
            4 * self.system.n_atoms()
        } else {
            self.system.n_atoms()
        };
        let uses_pcg = matches!(opts.solver, Solver::Pcg)
            || (matches!(opts.solver, Solver::Auto)
                && (unknowns > opts.dense_max_unknowns || opts.far_field != FarFieldMode::Exact));
        let guess = if uses_pcg {
            self.warm.try_lock().ok().and_then(|g| {
                g.predict(opts.warm_start_order, self.system.bonds.len(), opts.tcg_steps > 0)
            })
        } else {
            None
        };
        let out = self.eval_atomic_warm_with_opts(&pos, &opts, guess.as_ref(), true, false)?;
        let force_scale = -HARTREE_TO_EV * ANGSTROM_TO_BOHR;
        let solution = out.interaction.solution;
        if uses_pcg && !solution.stats.dense {
            if let Ok(mut slot) = self.warm.try_lock() {
                slot.push(solution.warm_guess());
            }
        }
        Ok(ShellffResult {
            energy_ev: out.energy * HARTREE_TO_EV,
            forces: out
                .gradient
                .iter()
                .map(|g| g.map(|x| x * force_scale))
                .collect(),
            charges: solution.q,
            dipoles: solution
                .mu
                .iter()
                .map(|m| m.map(|x| x * BOHR_TO_ANGSTROM))
                .collect(),
            terms: out.terms.scaled(HARTREE_TO_EV),
            stats: solution.stats,
        })
    }

    /// Periodic evaluation with explicit [`PbcOptions`] and [`ShellOptions`] override (e.g. SPME + ASPC).
    pub fn eval_pbc_with_shell_options(
        &self,
        pos_ang: &[[f64; 3]],
        cell_ang: &[[f64; 3]; 3],
        pbc_opts: PbcOptions,
        shell_opts: ShellOptions,
    ) -> Result<ShellffPbcResult, ShellffError> {
        pbc::eval_model_pbc_with_shell_options(self, pos_ang, cell_ang, pbc_opts, shell_opts)
    }

    /// Energy, forces, virial, stress, charges, and total dipoles under 3D Periodic Boundary
    /// Conditions for an arbitrary triclinic cell `cell_ang` (rows = `a, b, c` in Angstrom).
    pub fn eval_pbc(
        &self,
        pos_ang: &[[f64; 3]],
        cell_ang: &[[f64; 3]; 3],
    ) -> Result<ShellffPbcResult, ShellffError> {
        pbc::eval_model_pbc(self, pos_ang, cell_ang, PbcOptions::default())
    }

    /// Periodic evaluation with explicit [`PbcOptions`] (Ewald & dispersion cutoffs / tolerance).
    pub fn eval_pbc_with_options(
        &self,
        pos_ang: &[[f64; 3]],
        cell_ang: &[[f64; 3]; 3],
        pbc_opts: PbcOptions,
    ) -> Result<ShellffPbcResult, ShellffError> {
        pbc::eval_model_pbc(self, pos_ang, cell_ang, pbc_opts)
    }

    /// Per-term decomposition at `pos_ang` (Angstrom) in eV: elst / pol / ct / xr / disp of
    /// the interaction plus the intramolecular terms. Costs one extra solve.
    pub fn decompose(&self, pos_ang: &[[f64; 3]]) -> Result<ModelComponents, ShellffError> {
        let pos: Vec<[f64; 3]> = pos_ang
            .iter()
            .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
            .collect();
        let out = self.eval_atomic(&pos, None)?;
        let c = components_of(&self.system, &pos, &self.options, &out.interaction)?;
        Ok(ModelComponents {
            inter: Components {
                elst: c.elst * HARTREE_TO_EV,
                pol: c.pol * HARTREE_TO_EV,
                ct: c.ct * HARTREE_TO_EV,
                xr: c.xr * HARTREE_TO_EV,
                disp: c.disp * HARTREE_TO_EV,
            },
            intra: out.terms.scaled(HARTREE_TO_EV).intra,
        })
    }
}
