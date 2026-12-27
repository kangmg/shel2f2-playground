//! Compile the fixed ShellFF topology once (H2O + monatomic ions + optional bond-free
//! solid/interface overlay `shellff-solid-overlay-1` + 2D Yeh-Berkowitz `slab_axis` +
//! `FixAtoms`). Only PCG startup and rejected XL states go through the general periodic
//! evaluator; all accepted steps run GPU-resident inside a captured dual-stream CUDA Graph.
use super::params::{CoulombKernel, ANGLE_FLUX_WIDTH, CHARGE_FLUX_WIDTH};
use super::pbc::{self, Cell, ChargeDynamics, PbcBackend, PbcOptions, PbcRecipMethod};
use super::pbc_cuda_ewald::{mesh_data, Mesh};
use super::solid::{MAX_ANG_BASIS, MAX_RADIAL_BASIS};
use super::ssqe::{AtomicGuess, LOCAL_AXIS_EPS};
use super::{ShellffError, ShellffModel, ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, HARTREE_TO_EV};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::ffi::c_void;
use std::ptr::{null, null_mut, NonNull};

type V = [f64; 3];
type Result<T> = std::result::Result<T, ShellffError>;

const MAX_MIXED_SPECIES: usize = 16;
const SAMPLES_PER_BOHR: usize = 64;
const OVERLAY_SKIN_BOHR: f64 = 1.5;

#[repr(C)]
struct Config {
    lengths: V,
    field: V,
    dt: f64,
    decay: f64,
    noise: f64,
    tolerance: f64,
    xl: f64,
    ang_to_bohr: f64,
    force_scale: f64,
    r_on: f64,
    r_off: f64,
    hb_k: f64,
    ion_amp: f64,
    thole: f64,
    kappa: f64,
    rc: f64,
    rd: f64,
    s6: f64,
    s8: f64,
    bond_width: f64,
    angle_width: f64,
    axis_eps: f64,
    angle_anharm: f64,
    slab_alpha: f64,
    b2_ref: f64,
    seed: u64,
    n: i32,
    waters: i32,
    mixed: i32,
    capacity: i32,
    inner_steps: i32,
    water_predictor: i32,
    n_species: i32,
    table_size: i32,
    fast_reciprocal: i32,
    slab_axis: i32,
}
#[repr(C)]
struct Site {
    mass: f64,
    formal: f64,
    core: f64,
    slater: f64,
    chi: f64,
    eta: f64,
    alpha: f64,
    ct: f64,
    bias: f64,
    rep: f64,
    sqrt_c6: f64,
    sqrt_q: f64,
    mu: f64,
    qz: f64,
    qoo: f64,
    reference: f64,
    donor_r0: f64,
    fragment: u32,
    kind: i32,
    oxygen: i32,
    species: i32,
    fixed: i32,
    pad: i32,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Bond {
    sigma: f64,
    flux: f64,
    r0: f64,
    angle_sign: f64,
    k: f64,
    de: f64,
    r_eq: f64,
    counter: f64,
}
#[repr(C)]
struct Water {
    o: i32,
    h: [i32; 2],
    pad: i32,
    bonds: [Bond; 2],
    sin0: f64,
    cos0: f64,
    flux: f64,
    cross: f64,
    angle_counter: f64,
    bend: f64,
    stretch: f64,
}
#[repr(C)]
struct Aux {
    a: f64,
    mu: V,
}
#[repr(C)]
pub(crate) struct Particle {
    pub r: V,
    pub v: V,
    pub f: V,
    pub q: f64,
}
#[repr(C)]
#[derive(Default)]
pub(crate) struct Status {
    pub step: u64,
    pub last: f64,
    pub maximum: f64,
    error: i32,
    age: i32,
}
#[repr(C)]
struct OverlayPair {
    a: f64,
    inv_rho: f64,
    c6: f64,
    r0_6: f64,
    morse_d: f64,
    morse_beta: f64,
    morse_r0: f64,
    r_on: f64,
    r_cut: f64,
    radial_alpha: f64,
    coeffs: [f64; MAX_RADIAL_BASIS],
    n_radial: i32,
    active: i32,
    replace_base: i32,
    pad: i32,
}
#[repr(C)]
struct OverlaySw3 {
    lambda: f64,
    cos0: f64,
    gamma1: f64,
    rcut1: f64,
    gamma2: f64,
    rcut2: f64,
    ang: [f64; MAX_ANG_BASIS],
    n_ang: i32,
    active: i32,
}
#[repr(C)]
struct OverlayEmbed {
    c1: f64,
    c2: f64,
    c3: f64,
    d1: f64,
    d2: f64,
    d3: f64,
    c12: f64,
    eps: f64,
    has_ch1: i32,
    active: i32,
}
#[repr(C)]
struct OverlayDensity {
    weight: f64,
    gamma: f64,
    rcut: f64,
    channel: i32,
    active: i32,
}
#[repr(C)]
struct Range {
    start: i32,
    count: i32,
}
#[repr(C)]
struct Extension {
    cutoff: f64,
    sw3_cutoff: f64,
    kinds: i32,
    has_pairs: i32,
    has_sw3: i32,
    has_eam: i32,
    capacity: i32,
    n_sw3_terms: i32,
    n_densities: i32,
    pad: i32,
    atom_kind: *const i32,
    pairs: *const OverlayPair,
    sw3_ranges: *const Range,
    sw3_terms: *const OverlaySw3,
    embed: *const OverlayEmbed,
    density_ranges: *const Range,
    densities: *const OverlayDensity,
}
const _: () = {
    assert!(size_of::<Config>() == 280 && size_of::<Site>() == 160);
    assert!(size_of::<Bond>() == 64 && size_of::<Water>() == 200);
    assert!(size_of::<Aux>() == 32 && size_of::<Particle>() == 80 && size_of::<Status>() == 32);
    assert!(size_of::<OverlayPair>() == 192 && size_of::<OverlaySw3>() == 104);
    assert!(size_of::<OverlayEmbed>() == 72 && size_of::<OverlayDensity>() == 32);
    assert!(size_of::<Extension>() == 104);
};

unsafe extern "C" {
    fn shellff_water_create(
        c: *const Config,
        sites: *const Site,
        waters: *const Water,
        mesh: *const Mesh,
        moduli: *const f64,
        state: *const Particle,
        ext: *const Extension,
        handle: *mut *mut c_void,
    ) -> i32;
    fn shellff_water_destroy(handle: *mut c_void);
    fn shellff_water_advance(handle: *mut c_void, count: i32, status: *mut Status) -> i32;
    fn shellff_water_read(handle: *mut c_void, half_step: i32, out: *mut Particle) -> i32;
    fn shellff_water_seed(
        handle: *mut c_void,
        state: *const Particle,
        aux: *const Aux,
        recent: *const Aux,
        status: *const Status,
    ) -> i32;
}

fn check(code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(ShellffError::Backend(format!(
            "ShellFF water MD CUDA error {code}"
        )))
    }
}

fn unsupported() -> ShellffError {
    ShellffError::InvalidInput(
        "CUDA water MD requires ShellFF v3 H2O molecules and optional bond-free monatomic ions or solid sites"
            .into(),
    )
}

fn topology(
    model: &ShellffModel,
    z: &[i32],
    masses: &[f64],
    fixed: &[u8],
) -> Result<(Vec<Site>, Vec<Water>, usize)> {
    let sys = &model.system;
    let opts = &model.options;
    let intra = model.intra.as_ref().ok_or_else(unsupported)?;
    let n = z.len();
    let nw = sys.angle_fluxes.len();
    if n == 0
        || !sys.v3_physics
        || !opts.dipoles
        || !opts.inter_ct
        || !opts.core_penetration
        || opts.kernel != CoulombKernel::Slater
        || !sys.sigma_holes.is_empty()
        || !intra.urey_bradley.is_empty()
        || !intra.torsions.is_empty()
        || !intra.impropers.is_empty()
        || !intra.nb_pairs.is_empty()
        || !intra.hb_pairs.is_empty()
        || sys.bonds.len() != 2 * nw
        || intra.bonds.len() != 2 * nw
        || intra.angles.len() != nw
        || intra.stretch_bend.len() != nw
        || intra.af_exclusions.len() != nw
        || intra.es_exclusions.len() != 3 * nw
        || intra.es_exclusions.iter().any(|p| p.weight != 1.0)
        || sys.donor_bonds.len() != 2 * nw
    {
        return Err(unsupported());
    }

    let mut fragments = HashMap::new();
    for i in 0..n {
        *fragments.entry(sys.frag[i]).or_insert(0usize) += 1;
    }

    // Identify water atoms via angle_fluxes + donor_bonds; all other atoms must be
    // bond-free monatomic fragments (ions or solid overlay sites).
    let mut is_water_atom = vec![false; n];
    for a in &sys.angle_fluxes {
        if z[a.j] != 8 || z[a.i] != 1 || z[a.k] != 1 {
            return Err(unsupported());
        }
        is_water_atom[a.j] = true;
        is_water_atom[a.i] = true;
        is_water_atom[a.k] = true;
    }

    // Species 0 = water H, 1 = water O (when nw > 0); all bond-free monatomic/solid
    // sites are grouped by identical electronic/short-range profiles into species >= 2
    // (or >= 0 when nw == 0).
    let mut species_map: HashMap<[u64; 6], i32> = HashMap::new();
    let mut next_species: i32 = if nw > 0 { 2 } else { 0 };
    let mut water_h_key: Option<[u64; 6]> = None;
    let mut water_o_key: Option<[u64; 6]> = None;

    let mut sites = Vec::with_capacity(n);
    for i in 0..n {
        let fsize = fragments[&sys.frag[i]];
        let key = [
            sys.slater_a[i].to_bits(),
            sys.z_val[i].to_bits(),
            sys.alpha[i].to_bits(),
            sys.rep_k[i].to_bits(),
            sys.c6[i].sqrt().to_bits(),
            sys.sqrt_q[i].to_bits(),
        ];
        if sys.alpha[i] <= 0.0 || !(-1..=1).contains(&sys.ct_class[i]) {
            return Err(unsupported());
        }
        let species = if is_water_atom[i] {
            if fsize != 3 || sys.q_formal[i] != 0.0 || fixed[i] != 0 {
                return Err(unsupported());
            }
            if z[i] == 1 {
                if sys.ct_class[i] != 1 || sys.q_oo[i] != 0.0 {
                    return Err(unsupported());
                }
                if let Some(prev) = water_h_key {
                    if prev != key {
                        return Err(unsupported());
                    }
                } else {
                    water_h_key = Some(key);
                }
                0
            } else {
                if sys.ct_class[i] != -1 || sys.mu_par[i] != 0.0 {
                    return Err(unsupported());
                }
                if let Some(prev) = water_o_key {
                    if prev != key {
                        return Err(unsupported());
                    }
                } else {
                    water_o_key = Some(key);
                }
                1
            }
        } else {
            if fsize != 1 || sys.mu_par[i] != 0.0 || sys.q_zz[i] != 0.0 || sys.q_oo[i] != 0.0 {
                return Err(unsupported());
            }
            *species_map.entry(key).or_insert_with(|| {
                let s = next_species;
                next_species += 1;
                s
            })
        };
        sites.push(Site {
            mass: masses[i],
            formal: sys.q_formal[i],
            core: sys.z_val[i],
            slater: sys.slater_a[i],
            chi: sys.chi[i],
            eta: sys.eta[i],
            alpha: sys.alpha[i],
            ct: sys.ct_c[i],
            bias: sys.ct_delta[i] - sys.v0[i],
            rep: sys.rep_k[i],
            sqrt_c6: sys.c6[i].sqrt(),
            sqrt_q: sys.sqrt_q[i],
            mu: sys.mu_par[i],
            qz: sys.q_zz[i],
            qoo: sys.q_oo[i],
            reference: intra.q_ref[i],
            donor_r0: 0.,
            fragment: sys.frag[i],
            kind: sys.ct_class[i].into(),
            oxygen: -1,
            species,
            fixed: i32::from(fixed[i] != 0),
            pad: 0,
        });
    }
    let n_species = next_species as usize;
    if n_species == 0 || n_species > MAX_MIXED_SPECIES {
        return Err(unsupported());
    }

    for &(o, h, r0) in &sys.donor_bonds {
        sites[h].oxygen = o as i32;
        sites[h].donor_r0 = r0;
    }
    let mut terms = vec![Bond::default(); n];
    for b in &intra.bonds {
        let h = if z[b.i] == 1 { b.i } else { b.j };
        terms[h].k = b.k;
        terms[h].de = b.de;
        terms[h].r_eq = b.r0;
    }
    for b in &intra.cf_exclusions {
        let h = if z[b.i] == 1 { b.i } else { b.j };
        if (b.r0 - terms[h].r_eq).abs() > 1e-9 {
            return Err(unsupported());
        }
        terms[h].counter += b.p0 * b.flux;
    }
    let mut bends = vec![None; n];
    let mut stretch = vec![None; n];
    let mut counter = vec![None; n];
    for b in &intra.angles {
        bends[b.j] = Some(b);
    }
    for b in &intra.stretch_bend {
        stretch[b.j] = Some(b);
    }
    for b in &intra.af_exclusions {
        counter[b.j] = Some(b);
    }
    let mut assigned = vec![false; n];
    let mut waters = Vec::with_capacity(nw);
    for a in &sys.angle_fluxes {
        let o = a.j;
        let bend = bends[o].ok_or_else(unsupported)?;
        let sb = stretch[o].ok_or_else(unsupported)?;
        let af = counter[o].ok_or_else(unsupported)?;
        if z[o] != 8
            || assigned[o]
            || bend.linear
            || [bend.theta0, sb.theta0, af.theta0]
                .iter()
                .any(|v| (v - a.theta0).abs() > 1e-9)
        {
            return Err(unsupported());
        }
        assigned[o] = true;
        for (h, idx, sign) in [(a.i, a.bond_ij, a.sign_ij), (a.k, a.bond_kj, a.sign_kj)] {
            let b = &sys.bonds[idx];
            let orientation = if b.i == h && b.j == o {
                1.
            } else if b.j == h && b.i == o {
                -1.
            } else {
                return Err(unsupported());
            };
            let term = &mut terms[h];
            if z[h] != 1
                || assigned[h]
                || sites[h].oxygen != o as i32
                || sys.frag[h] != sys.frag[o]
                || term.de <= 0.
                || (term.r_eq - b.r0).abs() > 1e-9
            {
                return Err(unsupported());
            }
            assigned[h] = true;
            term.sigma = b.sigma;
            term.r0 = b.r0;
            term.flux = orientation * b.flux;
            term.angle_sign = orientation * sign;
        }
        let (sin0, cos0) = a.theta0.sin_cos();
        waters.push(Water {
            o: o as i32,
            h: [a.i as i32, a.k as i32],
            pad: 0,
            bonds: [terms[a.i], terms[a.k]],
            sin0,
            cos0,
            flux: a.flux,
            cross: a.bb_flux,
            angle_counter: af.p0_sum * af.flux,
            bend: bend.k_theta,
            stretch: sb.k_sb,
        });
    }
    if (0..n).any(|i| assigned[i] != is_water_atom[i]) {
        return Err(unsupported());
    }
    Ok((sites, waters, n_species))
}

struct PackedOverlay {
    cutoff: f64,
    sw3_cutoff: f64,
    kinds: i32,
    has_pairs: i32,
    has_sw3: i32,
    has_eam: i32,
    capacity: i32,
    atom_kind: Vec<i32>,
    pairs: Vec<OverlayPair>,
    sw3_ranges: Vec<Range>,
    sw3_terms: Vec<OverlaySw3>,
    embed: Vec<OverlayEmbed>,
    density_ranges: Vec<Range>,
    densities: Vec<OverlayDensity>,
}

impl PackedOverlay {
    fn from_model(model: &ShellffModel, cell: &Cell, n: usize) -> Result<Option<Self>> {
        let Some(ov) = model.system.solid_overlay.as_deref() else {
            return Ok(None);
        };
        let cutoff = ov
            .max_pair_rcut
            .max(ov.max_sw3_rcut)
            .max(ov.max_eam_rcut);
        if cutoff <= 0.0 || ov.n_kinds == 0 {
            return Ok(None);
        }
        let min_len = cell
            .perp_widths
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if min_len <= 2.0 * (cutoff + OVERLAY_SKIN_BOHR) {
            return Err(ShellffError::InvalidInput(format!(
                "CUDA solid overlay requires every cell length > 2*(r_cut+skin) ({:.2} A), got {:.2} A",
                2.0 * (cutoff + OVERLAY_SKIN_BOHR) * BOHR_TO_ANGSTROM,
                min_len * BOHR_TO_ANGSTROM
            )));
        }
        let atom_kind: Vec<i32> = ov
            .atom_kind
            .iter()
            .map(|&k| if k == u16::MAX { -1 } else { i32::from(k) })
            .collect();
        let pairs: Vec<OverlayPair> = ov
            .pair_table
            .iter()
            .map(|p| OverlayPair {
                a: p.a,
                inv_rho: p.inv_rho,
                c6: p.c6,
                r0_6: p.r0_6,
                morse_d: p.morse_d,
                morse_beta: p.morse_beta,
                morse_r0: p.morse_r0,
                r_on: p.r_on,
                r_cut: p.r_cut,
                radial_alpha: p.radial_alpha,
                coeffs: p.radial_coeffs,
                n_radial: i32::from(p.n_radial),
                active: i32::from(p.active),
                replace_base: i32::from(p.replace_base),
                pad: 0,
            })
            .collect();
        let sw3_ranges: Vec<Range> = ov
            .sw3_ranges
            .iter()
            .map(|&(s, c)| Range {
                start: s as i32,
                count: c as i32,
            })
            .collect();
        let sw3_terms: Vec<OverlaySw3> = ov
            .sw3_terms
            .iter()
            .map(|t| OverlaySw3 {
                lambda: t.lambda,
                cos0: t.cos0,
                gamma1: t.gamma1,
                rcut1: t.rcut1,
                gamma2: t.gamma2,
                rcut2: t.rcut2,
                ang: t.ang_coeffs,
                n_ang: i32::from(t.n_ang),
                active: i32::from(t.active),
            })
            .collect();
        let embed: Vec<OverlayEmbed> = ov
            .eam_embed
            .iter()
            .map(|e| OverlayEmbed {
                c1: e.c1,
                c2: e.c2,
                c3: e.c3,
                d1: e.d1,
                d2: e.d2,
                d3: e.d3,
                c12: e.c12,
                eps: e.eps,
                has_ch1: i32::from(e.has_ch1),
                active: i32::from(e.active),
            })
            .collect();
        let density_ranges: Vec<Range> = ov
            .eam_density_ranges
            .iter()
            .map(|&(s, c)| Range {
                start: s as i32,
                count: c as i32,
            })
            .collect();
        let densities: Vec<OverlayDensity> = ov
            .eam_densities
            .iter()
            .map(|d| OverlayDensity {
                weight: d.weight,
                gamma: d.gamma,
                rcut: d.rcut,
                channel: i32::from(d.channel),
                active: i32::from(d.active),
            })
            .collect();
        Ok(Some(Self {
            cutoff,
            sw3_cutoff: ov.max_sw3_rcut,
            kinds: ov.n_kinds as i32,
            has_pairs: i32::from(ov.has_pairs),
            has_sw3: i32::from(ov.has_sw3),
            has_eam: i32::from(ov.has_eam),
            capacity: n.min(512) as i32,
            atom_kind,
            pairs,
            sw3_ranges,
            sw3_terms,
            embed,
            density_ranges,
            densities,
        }))
    }

    fn as_ffi(&self) -> Extension {
        Extension {
            cutoff: self.cutoff,
            sw3_cutoff: self.sw3_cutoff,
            kinds: self.kinds,
            has_pairs: self.has_pairs,
            has_sw3: self.has_sw3,
            has_eam: self.has_eam,
            capacity: self.capacity,
            n_sw3_terms: self.sw3_terms.len() as i32,
            n_densities: self.densities.len() as i32,
            pad: 0,
            atom_kind: self.atom_kind.as_ptr(),
            pairs: if self.pairs.is_empty() { null() } else { self.pairs.as_ptr() },
            sw3_ranges: if self.sw3_ranges.is_empty() { null() } else { self.sw3_ranges.as_ptr() },
            sw3_terms: if self.sw3_terms.is_empty() { null() } else { self.sw3_terms.as_ptr() },
            embed: if self.embed.is_empty() { null() } else { self.embed.as_ptr() },
            density_ranges: if self.density_ranges.is_empty() { null() } else { self.density_ranges.as_ptr() },
            densities: if self.densities.is_empty() { null() } else { self.densities.as_ptr() },
        }
    }
}

pub(crate) struct Settings {
    pub cell: [V; 3],
    pub pbc: PbcOptions,
    pub backend: PbcBackend,
    pub field: V,
    pub dt: f64,
    pub inner_steps: i32,
    pub water_predictor: bool,
    pub fast_reciprocal: bool,
    pub tolerance: f64,
    pub xl: f64,
    pub decay: f64,
    pub noise: f64,
    pub seed: u64,
}

impl Settings {
    fn evaluate(&self, model: &ShellffModel, pos: &[V]) -> Result<pbc::ShellffPbcResult> {
        // Startup/fallback PCG falls back to CPU when slab_axis is set (CUDA PCG does not yet
        // include the rank-1 slab correction); all GPU MD steps run 100% GPU-resident.
        let pcg_backend = if self.pbc.slab_axis.is_some() {
            PbcBackend::Cpu
        } else {
            self.backend
        };
        pbc::eval_model_pbc_full(
            model,
            pos,
            &self.cell,
            self.pbc,
            model.options,
            pcg_backend,
            self.field,
            Some(ChargeDynamics::Extended {
                tolerance: self.tolerance,
                kappa: self.xl,
            }),
            !self.fast_reciprocal,
        )
    }
}

pub(crate) struct Runner {
    device: NonNull<c_void>,
    model: ShellffModel,
    settings: Settings,
    mass: Vec<f64>,
    fixed: Vec<u8>,
    pub frame: Vec<Particle>,
    pub status: Status,
    pub fallbacks: u64,
    pub propagated: u64,
    pub force_evaluations: u64,
    failed: bool,
}

impl Drop for Runner {
    fn drop(&mut self) {
        // SAFETY: this instance uniquely owns the handle returned by create.
        unsafe { shellff_water_destroy(self.device.as_ptr()) };
    }
}

unsafe impl Send for Runner {}

fn pack(guess: &AtomicGuess) -> impl Iterator<Item = Aux> + '_ {
    guess
        .potential
        .iter()
        .zip(&guess.mu)
        .map(|(&a, &mu)| Aux { a, mu })
}

impl Runner {
    pub fn new(
        model: ShellffModel,
        z: &[i32],
        pos: Vec<V>,
        mut vel: Vec<V>,
        mass: Vec<f64>,
        fixed: Vec<u8>,
        s: Settings,
    ) -> Result<Self> {
        let n = z.len();
        if n > i32::MAX as usize / 2048
            || mass.len() != n
            || pos.len() != n
            || vel.len() != n
            || fixed.len() != n
            || mass.iter().any(|&m| !(m > 0. && m.is_finite()))
            || pos.iter().chain(&vel).flatten().any(|v| !v.is_finite())
            || s.inner_steps < 1
            || (s.water_predictor && s.inner_steps == 1)
            || !(s.dt > 0.
                && s.dt.is_finite()
                && (0.0..=1.).contains(&s.decay)
                && s.noise >= 0.
                && s.noise.is_finite())
        {
            return Err(ShellffError::InvalidInput(
                "invalid MD state, masses, thermostat or timestep".into(),
            ));
        }
        for i in 0..n {
            if fixed[i] != 0 {
                vel[i] = [0.0; 3];
            }
        }
        let cell = Cell::from_angstrom(s.cell)?;
        let opts = &model.options;
        for (i, row) in cell.h.iter().enumerate() {
            if row[i] <= 2. * opts.r_off || row.iter().enumerate().any(|(k, &x)| k != i && x != 0.)
            {
                return Err(ShellffError::InvalidInput("CUDA water MD requires a positive diagonal cell with each side longer than twice the charge-transfer cutoff".into()));
            }
        }
        let (sites, waters, n_species) = topology(&model, z, &mass, &fixed)?;
        if waters.is_empty() && s.inner_steps > 1 {
            return Err(ShellffError::InvalidInput(
                "r-RESPA inner_steps > 1 requires at least one water molecule".into(),
            ));
        }
        let packed_ov = PackedOverlay::from_model(&model, &cell, n)?;
        let sys = &model.system;
        let PbcRecipMethod::Spme {
            grid_spacing,
            spline_order,
        } = s.pbc.recip_method
        else {
            return Err(unsupported());
        };
        let (kappa, _) = pbc::choose_ewald_params(s.pbc.r_cut_ewald, s.pbc.ewald_tol);
        let (mesh, moduli) = mesh_data(
            &cell,
            grid_spacing,
            spline_order,
            kappa,
            true,
            !s.fast_reciprocal,
            sys.q_formal.iter().any(|&v| v != 0.),
        )?;
        let table_size = (s.pbc.r_cut_disp.max(s.pbc.r_cut_ewald).ceil() as usize) * SAMPLES_PER_BOHR + 4;
        let slab_axis = s.pbc.slab_axis.map_or(-1, |a| a as i32);
        let slab_alpha = if slab_axis >= 0 { 4.0 * PI / cell.volume } else { 0.0 };
        let initial = s.evaluate(&model, &pos)?;
        let c = Config {
            lengths: cell.perp_widths,
            field: s.field.map(|x| x * BOHR_TO_ANGSTROM / HARTREE_TO_EV),
            dt: s.dt,
            decay: s.decay,
            noise: s.noise,
            tolerance: s.tolerance,
            xl: s.xl,
            ang_to_bohr: ANGSTROM_TO_BOHR,
            force_scale: -HARTREE_TO_EV * ANGSTROM_TO_BOHR,
            r_on: opts.r_on,
            r_off: opts.r_off,
            hb_k: sys.inter_hb_soft_k2,
            ion_amp: sys.inter_hb_ion_amp,
            thole: opts.a_thole,
            kappa,
            rc: s.pbc.r_cut_ewald,
            rd: s.pbc.r_cut_disp,
            s6: opts.s6,
            s8: opts.s8,
            bond_width: CHARGE_FLUX_WIDTH,
            angle_width: ANGLE_FLUX_WIDTH,
            axis_eps: LOCAL_AXIS_EPS,
            angle_anharm: model.intra.as_ref().ok_or_else(unsupported)?.angle_anharm,
            slab_alpha,
            b2_ref: initial.rhs_norm_sq,
            seed: s.seed,
            n: n as i32,
            waters: waters.len() as i32,
            mixed: (s.backend == PbcBackend::CudaMixed).into(),
            capacity: n.min(2048) as i32,
            inner_steps: s.inner_steps,
            water_predictor: s.water_predictor.into(),
            n_species: n_species as i32,
            table_size: table_size as i32,
            fast_reciprocal: i32::from(s.fast_reciprocal),
            slab_axis,
        };
        let frame: Vec<_> = (0..n)
            .map(|i| Particle {
                r: pos[i],
                v: vel[i],
                f: initial.forces[i],
                q: initial.charges[i],
            })
            .collect();
        let ext_ffi = packed_ov.as_ref().map(PackedOverlay::as_ffi);
        let mut handle = null_mut();
        // SAFETY: all inputs have the lengths in config/mesh/ext and are copied before return.
        check(unsafe {
            shellff_water_create(
                &c,
                sites.as_ptr(),
                if waters.is_empty() { null() } else { waters.as_ptr() },
                &mesh,
                moduli.as_ptr(),
                frame.as_ptr(),
                ext_ffi.as_ref().map_or(null(), |e| e as *const Extension),
                &mut handle,
            )
        })?;
        let device = NonNull::new(handle)
            .ok_or_else(|| ShellffError::Backend("missing CUDA MD handle".into()))?;
        let last = initial.prediction.map_or(0., |p| p.relative_residual);
        Ok(Self {
            device,
            model,
            settings: s,
            mass,
            fixed,
            frame,
            status: Status {
                last,
                maximum: last,
                age: 1,
                ..Status::default()
            },
            fallbacks: 0,
            propagated: 0,
            force_evaluations: 1,
            failed: false,
        })
    }

    fn read(&mut self, trial: bool) -> Result<()> {
        // SAFETY: frame is always the full allocation submitted to create.
        check(unsafe {
            shellff_water_read(self.device.as_ptr(), trial.into(), self.frame.as_mut_ptr())
        })
    }

    fn solve(&mut self) -> Result<()> {
        self.read(true)?;
        if self.status.error == 1 {
            self.model.reset_warm_start();
            self.fallbacks += 1;
        }
        let pos: Vec<_> = self.frame.iter().map(|a| a.r).collect();
        if pos.iter().flatten().any(|x| !x.is_finite()) {
            return Err(ShellffError::InvalidInput(
                "invalid CUDA water MD geometry".into(),
            ));
        }
        let result = self.settings.evaluate(&self.model, &pos)?;
        for (i, p) in self.frame.iter_mut().enumerate() {
            p.f = result.forces[i];
            p.q = result.charges[i];
            if self.fixed[i] != 0 {
                p.v = [0.0; 3];
            } else {
                for k in 0..3 {
                    p.v[k] += p.f[k] * (0.5 * self.settings.dt / self.mass[i]);
                }
            }
        }
        let mut aux = Vec::new();
        let mut recent = Vec::new();
        let warm = self
            .model
            .warm
            .lock()
            .map_err(|_| ShellffError::Backend("XL history lock poisoned".into()))?;
        let h = warm
            .xl
            .as_ref()
            .ok_or_else(|| ShellffError::Backend("missing XL history".into()))?;
        if let Some(next) = &h.next {
            aux.extend(pack(next));
            for guess in h.recent.iter().take(2) {
                recent.extend(pack(guess));
            }
            if aux.len() != pos.len() || recent.len() != 2 * pos.len() {
                return Err(unsupported());
            }
        }
        self.status.error = 0;
        self.status.age = if aux.is_empty() { 1 } else { 2 };
        self.status.step += 1;
        self.status.last = result.prediction.map_or(0., |p| p.relative_residual);
        self.status.maximum = self.status.maximum.max(self.status.last);
        // SAFETY: seed copies n particles and optionally n + 2n auxiliaries synchronously.
        check(unsafe {
            shellff_water_seed(
                self.device.as_ptr(),
                self.frame.as_ptr(),
                if aux.is_empty() { null() } else { aux.as_ptr() },
                recent.as_ptr(),
                &self.status,
            )
        })
    }

    pub fn advance(&mut self, steps: u64) -> Result<()> {
        if self.failed {
            return Err(ShellffError::Backend(
                "CUDA MD stopped after a failed step".into(),
            ));
        }
        let target = self
            .status
            .step
            .checked_add(steps)
            .ok_or_else(|| ShellffError::InvalidInput("step count overflow".into()))?;
        self.failed = true;
        while self.status.step < target {
            if self.status.age < 2 || self.status.error == 1 {
                self.solve()?;
                self.force_evaluations += 1;
            } else {
                let start = self.status.step;
                let batch = (target - start).min(if self.fallbacks > 0 { 8 } else { 256 });
                // SAFETY: the graph owns the working set and returns only a status record.
                check(unsafe {
                    shellff_water_advance(self.device.as_ptr(), batch as i32, &mut self.status)
                })?;
                self.force_evaluations += batch;
                self.propagated += self.status.step - start;
                match self.status.error {
                    0 | 1 => (),
                    3 => {
                        return Err(ShellffError::Backend(
                            "CUDA water MD neighbor capacity exceeded".into(),
                        ))
                    }
                    _ => {
                        return Err(ShellffError::Backend(
                            "invalid CUDA water MD geometry, residual or force".into(),
                        ))
                    }
                }
            }
        }
        self.read(false)?;
        self.failed = false;
        Ok(())
    }
}
