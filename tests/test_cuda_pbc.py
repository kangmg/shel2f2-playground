"""End-to-end checks for the optional CUDA periodic backend."""

import os

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("msp_core")

from ase import Atom, units
from ase.build import molecule
from ase.md.verlet import VelocityVerlet
from shellff import ShellffCalculator


def test_cuda_backend_requires_periodicity() -> None:
    atoms = molecule("H2O")
    atoms.calc = ShellffCalculator(pbc_backend="cuda-mixed")

    with pytest.raises(ValueError):
        atoms.get_forces()


@pytest.mark.skipif(os.environ.get("SHELLFF_TEST_CUDA") != "1", reason="needs a CUDA build and GPU")
@pytest.mark.parametrize(
    ("backend", "order", "tcg_steps", "atol"),
    [("cuda", 4, 3, 2e-10), ("cuda-mixed", 6, 0, 5e-7)],
)
def test_cuda_forces_and_stress_match_cpu_across_periodic_images(
    backend: str, order: int, tcg_steps: int, atol: float,
) -> None:
    water = molecule("H2O", cell=[[6.5, 0, 0], [1.2, 7.0, 0], [1.9, -1.5, 6.7]], pbc=True)
    atoms = water.copy()
    atoms.extend(water)
    atoms.positions[:3] += [6.0, 0.4, 0.7]
    atoms.positions[3:] += [2.9, 2.4, 3.1]
    atoms.wrap()

    options = dict(pbc_method="spme", spme_order=order, tcg_steps=tcg_steps)
    atoms.calc = ShellffCalculator(device="cpu", **options)
    expected = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress(), atoms.get_charges()

    atoms.calc = ShellffCalculator(pbc_backend=backend, **options)
    actual = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress(), atoms.get_charges()

    for gpu, cpu in zip(actual, expected, strict=True):
        np.testing.assert_allclose(gpu, cpu, atol=atol, rtol=0.0)


@pytest.mark.skipif(os.environ.get("SHELLFF_TEST_CUDA") != "1", reason="needs a CUDA build and GPU")
def test_cuda_stationary_potential_includes_formal_charge() -> None:
    atoms = molecule("H2O", cell=[8.1, 9.0, 10.0], pbc=True)
    atoms.translate([3.2, 3.0, 3.0])
    atoms.append(Atom("Na", (5.9, 3.0, 3.2)))
    charges = [0.0, 0.0, 0.0, 1.0]

    predictions = []
    for mode in ("cpu", "cuda"):
        atoms.calc = ShellffCalculator(
            charge=1, formal_charges=charges, fragment_ids=[0, 0, 0, 1],
            pbc_method="spme", pbc_backend=mode,
        )
        predictions.append((atoms.get_potential_energy(), atoms.get_forces(), atoms.get_charges()))

    for gpu, cpu in zip(predictions[1], predictions[0], strict=True):
        np.testing.assert_allclose(gpu, cpu, atol=5e-10, rtol=0.0)


@pytest.mark.skipif(os.environ.get("SHELLFF_TEST_CUDA") != "1", reason="needs a CUDA build and GPU")
def test_cuda_mixed_nve_energy_drift_matches_cpu() -> None:
    box = molecule("H2O", cell=[3.2] * 3, pbc=True).repeat((2, 2, 2))
    box.set_velocities(np.random.default_rng(7).normal(0.0, 0.04, size=(len(box), 3)))

    drifts: list[np.ndarray] = []
    for backend in ("cpu", "cuda-mixed"):
        atoms = box.copy()
        atoms.calc = ShellffCalculator(pbc_method="spme", pbc_backend=backend, warm_start_order=4)
        dynamics = VelocityVerlet(atoms, 0.25 * units.fs)
        energies: list[float] = []
        dynamics.attach(lambda: energies.append(atoms.get_total_energy()), interval=1)
        dynamics.run(64)
        drifts.append(np.asarray(energies) - energies[0])

    np.testing.assert_allclose(drifts[1] / len(box), drifts[0] / len(box), atol=2e-7, rtol=0.0)


@pytest.mark.skipif(os.environ.get("SHELLFF_TEST_CUDA") != "1", reason="needs a CUDA build and GPU")
def test_cuda_mixed_bulk_stress_has_no_systematic_width_bias() -> None:
    # Repeating atom types can turn the same rounding error into a bulk pressure offset.
    atoms = molecule("H2O", cell=[3.2] * 3, pbc=True).repeat((6, 6, 6))
    atoms.cell[1, 0] = 0.17
    atoms.cell[2, 1] = -0.15
    atoms.positions += np.random.default_rng(42).normal(0, 0.024, (len(atoms), 3))
    options = dict(pbc_method="spme", spme_grid_spacing=0.65, pcg_tol=1e-9)
    atoms.calc = ShellffCalculator(device="cpu", **options)
    energy, forces, stress = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    atoms.calc = ShellffCalculator(pbc_backend="cuda-mixed", **options)
    assert abs(atoms.get_potential_energy() - energy) / len(atoms) < 1e-8
    np.testing.assert_allclose(atoms.get_forces(), forces, atol=1e-6, rtol=0)
    np.testing.assert_allclose(atoms.get_stress(), stress, atol=1e-8, rtol=0)


@pytest.mark.skipif(os.environ.get("SHELLFF_TEST_CUDA") != "1", reason="needs a CUDA build and GPU")
def test_cuda_verlet_reuse_boundary_crossing_and_rebuild() -> None:
    """Exercise both GPU neighbor lists and the higher spline derivatives."""
    box = molecule("H2O", cell=[3.2] * 3, pbc=True).repeat((4, 4, 4))
    box.cell[1, 0] = 0.6
    box.cell[2, 1] = -0.3
    box.translate([0.05, 0.21, 0.37])
    options = dict(
        pbc_method="spme", spme_grid_spacing=0.55, warm_start_order=4,
        r_cut_ewald=5.0, r_cut_disp=5.2,
    )
    gpu = box.copy()
    gpu.calc = ShellffCalculator(pbc_backend="cuda", **options)
    cpu = box.copy()
    cpu.calc = ShellffCalculator(device="cpu", **options)

    # Reuse, then exceed the half-skin threshold and change the cell at fixed atom count.
    for step, delta in enumerate([0.0, -0.12, -0.04, 0.12, 0.57, -0.02]):
        for atoms in (gpu, cpu):
            atoms.positions[:3, 0] += delta
            if step == 5:
                atoms.cell[0, 0] += 0.35
            atoms.wrap()
        np.testing.assert_allclose(gpu.get_forces(), cpu.get_forces(), atol=1e-9, rtol=0)
        np.testing.assert_allclose(gpu.get_potential_energy(), cpu.get_potential_energy(), atol=1e-9, rtol=0)
        np.testing.assert_allclose(gpu.get_stress(), cpu.get_stress(), atol=1e-10, rtol=0)
        np.testing.assert_allclose(gpu.get_charges(), cpu.get_charges(), atol=1e-10, rtol=0)
