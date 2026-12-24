//! Compile the fixed ShellFF topology once. Only PCG startup and rejected
//! XL states go through the general periodic evaluator.
use super::params::{CoulombKernel, ANGLE_FLUX_WIDTH, CHARGE_FLUX_WIDTH};
use super::pbc::{self, Cell, ChargeDynamics, PbcBackend, PbcOptions, PbcRecipMethod};
use super::pbc_cuda_ewald::{mesh_data, Mesh};
use super::ssqe::{AtomicGuess, LOCAL_AXIS_EPS};
use super::{ShellffError, ShellffModel, ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, HARTREE_TO_EV};
use std::ffi::c_void;
use std::ptr::{null, null_mut, NonNull};

type V = [f64; 3];
type Result<T> = std::result::Result<T, ShellffError>;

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
    seed: u64,
    n: i32,
    waters: i32,
    mixed: i32,
    capacity: i32,
    inner_steps: i32,
    water_predictor: i32,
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
const _: () = {
    assert!(size_of::<Config>() == 248 && size_of::<Site>() == 152);
    assert!(size_of::<Bond>() == 64 && size_of::<Water>() == 200);
    assert!(size_of::<Aux>() == 32 && size_of::<Particle>() == 80 && size_of::<Status>() == 32);
};

unsafe extern "C" {
    fn shellff_water_create(
        c: *const Config,
        sites: *const Site,
        waters: *const Water,
        mesh: *const Mesh,
        moduli: *const f64,
        state: *const Particle,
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
    ShellffError::InvalidInput("CUDA water MD requires ShellFF v3 H2O molecules and optional monatomic Na+ and Cl- fragments".into())
}

fn topology(model: &ShellffModel, z: &[i32], masses: &[f64]) -> Result<(Vec<Site>, Vec<Water>)> {
    let sys = &model.system;
    let opts = &model.options;
    let intra = model.intra.as_ref().ok_or_else(unsupported)?;
    let n = z.len();
    let nw = sys.angle_fluxes.len();
    if nw == 0
        || !sys.v3_physics
        || !opts.dipoles
        || !opts.inter_ct
        || !opts.core_penetration
        || opts.kernel != CoulombKernel::Slater
        || !sys.sigma_holes.is_empty()
        || sys.solid_overlay.is_some()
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
    let mut sites = Vec::with_capacity(n);
    let mut fragments = std::collections::HashMap::new();
    for i in 0..n {
        let (kind, formal) = match z[i] {
            1 => (1, 0.),
            8 => (-1, 0.),
            11 => (1, 1.),
            17 => (-1, -1.),
            _ => return Err(unsupported()),
        };
        if sys.ct_class[i] != kind
            || sys.q_formal[i] != formal
            || sys.alpha[i] <= 0.0
            || (z[i] != 1 && sys.mu_par[i] != 0.)
            || (z[i] != 8 && sys.q_oo[i] != 0.)
            || (z[i] > 8 && sys.q_zz[i] != 0.)
        {
            return Err(unsupported());
        }
        *fragments.entry(sys.frag[i]).or_insert(0usize) += 1;
        sites.push(Site {
            mass: masses[i],
            formal,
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
            kind: kind.into(),
            oxygen: -1,
            species: match z[i] {
                1 => 0,
                8 => 1,
                11 => 2,
                _ => 3,
            },
        });
    }
    if (0..n).any(|i| fragments[&sys.frag[i]] != if z[i] > 8 { 1 } else { 3 }) {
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
    if (0..n).any(|i| assigned[i] != (z[i] <= 8)) {
        return Err(unsupported());
    }
    Ok((sites, waters))
}

pub(crate) struct Settings {
    pub cell: [V; 3],
    pub pbc: PbcOptions,
    pub backend: PbcBackend,
    pub field: V,
    pub dt: f64,
    pub inner_steps: i32,
    pub water_predictor: bool,
    pub tolerance: f64,
    pub xl: f64,
    pub decay: f64,
    pub noise: f64,
    pub seed: u64,
}

impl Settings {
    fn evaluate(&self, model: &ShellffModel, pos: &[V]) -> Result<pbc::ShellffPbcResult> {
        pbc::eval_model_pbc_with_dynamics(
            model,
            pos,
            &self.cell,
            self.pbc,
            model.options,
            self.backend,
            self.field,
            Some(ChargeDynamics::Extended {
                tolerance: self.tolerance,
                kappa: self.xl,
            }),
        )
    }
}

pub(crate) struct Runner {
    device: NonNull<c_void>,
    model: ShellffModel,
    settings: Settings,
    mass: Vec<f64>,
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

// The handle owns the stream, plans and all allocations. Entry points verify
// the current device, destruction restores it. Access requires &mut Runner.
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
        vel: Vec<V>,
        mass: Vec<f64>,
        s: Settings,
    ) -> Result<Self> {
        let n = z.len();
        if n > i32::MAX as usize / 2048
            || mass.len() != n
            || pos.len() != n
            || vel.len() != n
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
        let cell = Cell::from_angstrom(s.cell)?;
        let opts = &model.options;
        for (i, row) in cell.h.iter().enumerate() {
            if row[i] <= 2. * opts.r_off || row.iter().enumerate().any(|(k, &x)| k != i && x != 0.)
            {
                return Err(ShellffError::InvalidInput("CUDA water MD requires a positive diagonal cell with each side longer than twice the charge-transfer cutoff".into()));
            }
        }
        let (sites, waters) = topology(&model, z, &mass)?;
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
            true,
            sys.q_formal.iter().any(|&v| v != 0.),
        )?;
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
            seed: s.seed,
            n: n as i32,
            waters: waters.len() as i32,
            mixed: (s.backend == PbcBackend::CudaMixed).into(),
            capacity: n.min(2048) as i32,
            inner_steps: s.inner_steps,
            water_predictor: s.water_predictor.into(),
        };
        let initial = s.evaluate(&model, &pos)?;
        let frame: Vec<_> = (0..n)
            .map(|i| Particle {
                r: pos[i],
                v: vel[i],
                f: initial.forces[i],
                q: initial.charges[i],
            })
            .collect();
        let mut handle = null_mut();
        // SAFETY: all inputs have the lengths in config/mesh and are copied before return.
        check(unsafe {
            shellff_water_create(
                &c,
                sites.as_ptr(),
                waters.as_ptr(),
                &mesh,
                moduli.as_ptr(),
                frame.as_ptr(),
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
            frame,
            status: Status {
                last,
                maximum: last,
                age: 1,
                ..Status::default()
            },
            fallbacks: 0,
            propagated: 0,
            force_evaluations: 1, // initial force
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
            for k in 0..3 {
                p.v[k] += p.f[k] * (0.5 * self.settings.dt / self.mass[i]);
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
                let batch = (target - start).min(if self.fallbacks > 0 { 8 } else { 64 });
                // SAFETY: the graph owns the working set and returns only a status record.
                check(unsafe {
                    shellff_water_advance(self.device.as_ptr(), batch as i32, &mut self.status)
                })?;
                // All graphs in a submitted batch execute, even when a
                // rejected trial suppresses the remaining commits.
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
