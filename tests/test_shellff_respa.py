"""Fixed-cell fast/slow force splitting and XL state boundaries."""

import os

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("msp_core")

from ase import units
from ase.build import molecule
from ase.constraints import FixAtoms
from ase.md.verlet import VelocityVerlet

from shellff import ShellffCalculator
from shellff.md import ShellffRESPA


def water(**kwargs):
    atoms = molecule("H2O", cell=[10.0] * 3, pbc=True)
    atoms.translate([0.1, 0.1, 0.1])
    atoms.wrap()
    atoms.set_velocities(np.random.default_rng(42).normal(0, 0.05, (3, 3)))
    atoms.calc = ShellffCalculator(pbc_method="spme", spme_grid_spacing=0.65, **kwargs)
    return atoms


def test_one_inner_step_matches_velocity_verlet():
    a, b = water(), water()
    VelocityVerlet(a, 0.25 * units.fs).run(6)
    ShellffRESPA(b, 0.25 * units.fs, inner_steps=1).run(6)
    np.testing.assert_allclose(a.positions, b.positions, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.get_momenta(), b.get_momenta(), atol=1e-12, rtol=0)


def test_split_is_reversible_and_keeps_unwrapped_positions():
    atoms = water()
    atoms.positions[1] += 3 * atoms.cell[1]
    x0, p0 = atoms.positions.copy(), atoms.get_momenta()
    dyn = ShellffRESPA(atoms, 0.75 * units.fs, inner_steps=3)
    dyn.run(6)
    assert atoms.positions[1, 1] > 29
    assert not np.allclose(atoms.positions, x0)
    atoms.set_momenta(-atoms.get_momenta())
    dyn.run(6)
    np.testing.assert_allclose(atoms.positions, x0, atol=1e-10, rtol=0)
    np.testing.assert_allclose(atoms.get_momenta(), -p0, atol=1e-10, rtol=0)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_xl_advances_once_per_outer_step(backend):
    if backend == "cuda" and os.environ.get("SHELLFF_TEST_CUDA") != "1":
        pytest.skip("needs a CUDA build and GPU")
    a = water(pbc_backend=backend, xl_charge_tol=0.01, electric_field=[0, 0, 0.01])
    dyn = ShellffRESPA(a, 0.5 * units.fs, inner_steps=2, temperature_K=300,
                       friction=0.01 / units.fs, rng=np.random.default_rng(88))
    frames = []

    def record():
        assert abs(a.get_charges().sum()) < 1e-12
        frames.append((dyn.get_time(), a.calc.results["charge_prediction"]))

    dyn.attach(record)
    dyn.run(2)
    dyn.run(2)
    np.testing.assert_allclose([t for t, _ in frames], np.arange(5) * 0.5 * units.fs)
    assert [mode for _, mode in frames] == ["warmup"] * 2 + ["propagated"] * 3


def test_respa_rejects_unsupported_settings():
    a = water()
    with pytest.raises(ValueError, match="positive"):
        ShellffRESPA(a, units.fs, inner_steps=0)
    with pytest.raises(ValueError, match="temperature_K"):
        ShellffRESPA(a, units.fs, inner_steps=2, friction=0.1)
    dyn = ShellffRESPA(a, units.fs, inner_steps=2)
    a.cell[0, 0] += 0.1
    with pytest.raises(ValueError, match="fixed cell"):
        dyn.step()
    a.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        ShellffRESPA(a, units.fs, inner_steps=2)
