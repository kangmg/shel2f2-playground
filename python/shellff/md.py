"""Fixed-cell ASE dynamics for the periodic ShellFF calculator."""

from operator import index

import numpy as np
from ase import units
from ase.md.md import MolecularDynamics

from . import ShellffCalculator


class ShellffRESPA(MolecularDynamics):
    """Experimental reversible multiple-time-step integrator.

    The timestep is the outer interval in ASE units. The Rust inner loop
    advances intramolecular forces with timestep / inner_steps.
    Charges, observers and the ASE step counter update at outer boundaries.
    Positive friction (in inverse ASE time units) enables symmetric Langevin
    thermostat half steps. No center-of-mass motion is removed.
    """

    def __init__(self, atoms, timestep, *, inner_steps, friction=0.0,
                 temperature_K=None, rng=None, **kwargs):
        self.inner_steps = index(inner_steps)
        if self.inner_steps < 1 or not 0 < timestep < np.inf:
            raise ValueError("inner_steps and timestep must be positive")
        if not 0 <= friction < np.inf:
            raise ValueError("friction must be finite and nonnegative")
        if friction and (temperature_K is None or not 0 <= temperature_K < np.inf):
            raise ValueError("positive friction requires a nonnegative temperature_K")
        if not friction and temperature_K is not None:
            raise ValueError("temperature_K requires positive friction")
        if not isinstance(atoms.calc, ShellffCalculator):
            raise TypeError("ShellffRESPA requires ShellffCalculator")
        if not atoms.pbc.all() or atoms.constraints:
            raise ValueError("ShellffRESPA requires unconstrained atoms with 3D PBC")
        masses = atoms.get_masses()
        if not np.all(np.isfinite(masses) & (masses > 0)):
            raise ValueError("masses must be finite and positive")
        self._cell = atoms.cell.array.copy()
        self._mass = masses
        self._calculator = atoms.calc
        self._timestep = timestep
        self._rng = np.random.default_rng() if rng is None else rng
        self._decay = np.exp(-0.5 * friction * timestep)
        self._noise = None
        if friction:
            variance = -np.expm1(-friction * timestep) * units.kB * temperature_K
            self._noise = np.sqrt(variance * masses[:, None])
        super().__init__(atoms, timestep, **kwargs)
        self._calculator.reset_warm_start()

    def _thermostat(self, momenta):
        if self._noise is not None:
            momenta *= self._decay
            momenta += self._noise * self._rng.standard_normal(momenta.shape)

    def step(self, forces=None):
        atoms = self.atoms
        if (atoms.calc is not self._calculator or self.dt != self._timestep
                or not np.array_equal(atoms.cell.array, self._cell)
                or not np.array_equal(atoms.get_masses(), self._mass)
                or atoms.constraints or not atoms.pbc.all()):
            raise ValueError("ShellffRESPA requires fixed cell, masses, timestep and calculator with no constraints")
        if forces is None or self._calculator._engine is None:
            forces = atoms.get_forces(md=True)
        p = atoms.get_momenta()
        self._thermostat(p)
        p += 0.5 * self.dt * forces
        if self.inner_steps == 1:
            pos = atoms.get_positions() + self.dt * p / self._mass[:, None]
        else:
            pos, p = self._calculator._engine.model._respa_inner(
                atoms.positions, p, self._mass, self._cell, self.dt, self.inner_steps
            )
        atoms.set_positions(pos)
        forces = atoms.get_forces(md=True)
        p += 0.5 * self.dt * forces
        self._thermostat(p)
        atoms.set_momenta(p)
        return forces


class ShellffCudaMD:
    """GPU-resident, fixed-cell ShellFF v3 dynamics for H2O and Na+/Cl-.

    Uses velocity Verlet (or BAOAB Langevin for positive friction) in ASE
    units, sixth-order SPME and guarded XL polarization. The input atoms are
    copied at construction. Their calculator, if any, is ignored. Pass the
    field in V/Å and timestep and friction in ASE time and inverse time.
    The default fragment and charge inputs come from fragment_id and formal_q.
    For inner_steps > 1, timestep is the outer r-RESPA interval. Only water
    intramolecular forces and the optional bath advance at timestep/inner_steps.
    Charges, polarization and all other forces update at outer boundaries.
    Experimental water_predictor=True propagates the potential relative to
    an isolated-water estimate and changes the dipole update and damping.
    It keeps the full-system residual check and PCG recovery.
    """

    def __init__(self, atoms, timestep, *, fragment_ids=None, formal_charges=None,
                 electric_field=(0., 0., 0.), spme_grid_spacing=0.45, mixed=False,
                 xl_charge_tol=1e-3, xl_kappa=0.8, pcg_tol=1e-10,
                 friction=0., temperature_K=None, seed=0, inner_steps=1, water_predictor=False,
                 overlay=None, atom_solid_types=None, slab_axis=None,
                 r_cut_ewald=None, r_cut_disp=None, spme_order=6, fast_reciprocal=False,
                 constrain_xh=False, hmr_mass=None, corrector_steps=0):
        from ase.constraints import FixAtoms
        from . import ShellffEngine

        if not atoms.pbc.all():
            raise ValueError("ShellffCudaMD requires 3D PBC")
        fixed_mask = np.zeros(len(atoms), dtype=np.uint8)
        for cons in atoms.constraints:
            if isinstance(cons, FixAtoms):
                fixed_mask[np.asarray(cons.index, dtype=np.int64)] = 1
            else:
                raise ValueError("ShellffCudaMD supports only FixAtoms constraints")
        if not 0 < timestep < np.inf or not 0 <= friction < np.inf:
            raise ValueError("a positive timestep and nonnegative friction are required")
        if friction and (temperature_K is None or not 0 <= temperature_K < np.inf):
            raise ValueError("positive friction requires a nonnegative temperature_K")
        if not friction and temperature_K is not None:
            raise ValueError("temperature_K requires positive friction")
        self._inner_steps = index(inner_steps)
        if self.inner_steps < 1:
            raise ValueError("inner_steps must be positive")
        if water_predictor and self._inner_steps == 1:
            raise ValueError("water_predictor requires inner_steps > 1")
        if fragment_ids is None:
            fragment_ids = atoms.arrays.get("fragment_id")
        if formal_charges is None:
            formal_charges = atoms.arrays.get("formal_q")
        if atom_solid_types is None and "shellff_type" in atoms.arrays:
            atom_solid_types = [
                None if (x is None or str(x).strip() in ("", "_", "None")) else str(x)
                for x in atoms.arrays["shellff_type"]
            ]
        engine = ShellffEngine(overlay=overlay).setup(
            atoms.numbers, atoms.positions, cell=atoms.cell.array,
            fragment_ids=fragment_ids, formal_charges=formal_charges,
            atom_solid_types=atom_solid_types,
        )
        if not hasattr(engine.model, "_water_md"):
            raise RuntimeError("ShellffCudaMD requires a CUDA build with cuda-skip-miri")
        inner_dt = timestep / self.inner_steps
        decay = np.exp(-friction * inner_dt)
        noise = np.sqrt(-np.expm1(-2 * friction * inner_dt) * units.kB * (temperature_K or 0.))
        vels = atoms.get_velocities().copy()
        vels[fixed_mask != 0] = 0.0
        self._md = engine.model._water_md(
            atoms.positions, vels, atoms.get_masses(), atoms.cell.array,
            timestep, electric_field, mixed, spme_grid_spacing, pcg_tol, xl_charge_tol,
            xl_kappa, decay, noise, index(seed), self.inner_steps, water_predictor,
            fixed=fixed_mask.tolist(), slab_axis=slab_axis,
            r_cut_ewald=r_cut_ewald, r_cut_disp=r_cut_disp,
            spme_order=index(spme_order), fast_reciprocal=bool(fast_reciprocal),
            constrain_xh=bool(constrain_xh), hmr_mass=hmr_mass, corrector_steps=index(corrector_steps),
        )
        self._template = atoms.copy()
        self.nsteps = 0
        self.dt = timestep

    @property
    def inner_steps(self):
        """Number of integration substeps per full force interval."""
        return self._inner_steps

    def run(self, steps):
        """Advance a continuous trajectory and return an independent snapshot.

        Arrays contain unwrapped positions (Å), velocities (ASE), forces
        (eV/Å) and charges (e). Step, propagated and fallback counts and
        maximum accepted residual are cumulative. run(0) reads the state.
        step counts outer intervals, inner_step counts integrated substeps.
        force_evaluations counts the initial force, full trials (including
        discarded graphs in a rejected batch) and PCG recovery frames.
        """
        steps = index(steps)
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        result = self._md.advance(steps)
        self.nsteps = result["step"]
        result["inner_step"] = self.nsteps * self.inner_steps
        return result

    def get_atoms(self, steps=0):
        """Advance by steps and copy the frame to ASE with cached forces and charges."""
        from ase.calculators.singlepoint import SinglePointCalculator

        frame = self.run(steps)
        atoms = self._template.copy()
        atoms.set_positions(frame["positions"])
        atoms.set_velocities(frame["velocities"])
        atoms.calc = SinglePointCalculator(atoms, forces=frame["forces"], charges=frame["charges"])
        for key in ("step", "inner_step", "force_evaluations", "charge_residual",
                    "max_residual", "propagated", "fallbacks"):
            atoms.info[key] = frame[key]
        return atoms
