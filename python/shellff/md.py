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
