"""GPU-resident water dynamics compared to the general ShellFF calculator."""
import os

import numpy as np
import pytest

pytest.importorskip("msp_core")
pytest.importorskip("ase")

from ase import Atoms, units
from ase.build import molecule
from ase.md.verlet import VelocityVerlet
from shellff import ShellffCalculator
from shellff.md import ShellffCudaMD, ShellffRESPA

pytestmark = pytest.mark.skipif(
    os.environ.get("SHELLFF_TEST_CUDA") != "1", reason="needs a CUDA build and GPU"
)
DT = 0.25 * units.fs
FIELD = [0.003, -0.002, 0.01]


def solution(side=13.8):
    # Include one wrapped molecule, a water-water contact and monatomic ions.
    atoms = molecule("H2O", cell=[side] * 3, pbc=True)
    atoms.translate([0.1, 0.1, 0.1])
    other = atoms.copy()
    other.translate([0.2, 2.9, -0.3])
    atoms += other
    atoms += Atoms("NaCl", positions=[[2.7, 0, 0], [0, 3.1, -3.4]])
    atoms.wrap()
    atoms.new_array("fragment_id", np.array([0, 0, 0, 1, 1, 1, 2, 3]))
    atoms.new_array("formal_q", np.array([0.] * 6 + [1., -1.]))
    atoms.set_velocities(np.random.default_rng(9).normal(0, 0.08, (len(atoms), 3)))
    return atoms


def reference(atoms, tol):
    atoms.calc = ShellffCalculator(
        fragment_ids=atoms.arrays["fragment_id"], formal_charges=atoms.arrays["formal_q"],
        pbc_method="spme", pbc_backend="cuda", spme_grid_spacing=0.45,
        pcg_tol=1e-10, electric_field=FIELD, xl_charge_tol=tol, xl_kappa=0.8,
    )
    return VelocityVerlet(atoms, DT)


@pytest.mark.parametrize("side", [13.8, 26.0])
@pytest.mark.parametrize("mixed", [False, True])
def test_field_trajectory_matches_xl(side, mixed):
    a = solution(side)
    # Hydrogen-first ordering changes the sign of a covalent charge edge.
    a = a[[1, 0, 2, 4, 5, 3, 6, 7]]
    sim = ShellffCudaMD(a, DT, electric_field=FIELD, mixed=mixed, xl_charge_tol=0.02)
    md = reference(a, 0.02)
    initial = sim.run(0)
    initial["positions"][:] = 0
    assert sim.run(0)["positions"].any()
    for steps in (2, 9):
        md.run(steps)
        f = sim.run(steps)
        assert f["step"] == md.nsteps and f["propagated"] == md.nsteps - 1
        assert f["fallbacks"] == 0 and f["max_residual"] <= 0.02
        assert abs(f["charges"].sum()) < 1e-12
        for name, expected in (("forces", a.get_forces()), ("charges", a.get_charges()),
                               ("positions", a.positions), ("velocities", a.get_velocities())):
            np.testing.assert_allclose(f[name], expected, atol=8e-6 if mixed else 1e-9, rtol=0)
        np.testing.assert_allclose(f["charge_residual"], a.calc.results["charge_residual"],
                                   atol=2e-7 if mixed else 1e-10, rtol=0)
    snapshot = sim.get_atoms()
    np.testing.assert_array_equal(snapshot.get_charges(), f["charges"])
    np.testing.assert_array_equal(snapshot.get_forces(), f["forces"])
    assert not np.allclose(initial["charges"], f["charges"])


@pytest.mark.parametrize("inner, predictor", [(1, False), (3, False), (3, True)])
def test_strict_retry_rolls_back_batch_and_thermostat(inner, predictor):
    opts = dict(temperature_K=300, friction=0.01 / units.fs, seed=31, inner_steps=inner,
                water_predictor=predictor, electric_field=FIELD, xl_charge_tol=1e-9, mixed=True)
    a = solution()
    x = ShellffCudaMD(a, inner * DT, **opts).run(7)
    split = ShellffCudaMD(a, inner * DT, **opts)
    for _ in range(7):
        y = split.run(1)
    assert x["fallbacks"] == y["fallbacks"] == 3
    assert x["propagated"] == 0 and x["step"] == 7
    assert x["inner_step"] == y["inner_step"] == 7 * inner
    assert x["force_evaluations"] > y["force_evaluations"] == 1 + 7 + 3
    for key in ("positions", "velocities", "forces", "charges"):
        np.testing.assert_allclose(x[key], y[key], atol=1e-9, rtol=0)
    a.positions = x["positions"]
    reference(a, 1e-9)
    np.testing.assert_allclose(x["charges"], a.get_charges(), atol=1e-9, rtol=0)
    np.testing.assert_allclose(x["forces"], a.get_forces(), atol=5e-6, rtol=0)


def test_pure_water_neighbor_rebuild_and_split_runs():
    a = solution()[:3]
    a.set_velocities(np.tile([0.9, 0., 0.], (3, 1)))
    sim = ShellffCudaMD(a, DT, xl_charge_tol=0.02, mixed=True, electric_field=FIELD)
    sim.run(18)
    x = sim.run(14)
    md = reference(a, 0.02)
    md.run(32)
    np.testing.assert_allclose(x["positions"], a.positions, atol=2e-6, rtol=0)
    np.testing.assert_allclose(x["charges"], a.get_charges(), atol=2e-6, rtol=0)
    assert x["propagated"] == 31


def test_unsupported_input_and_step_validation():
    a = solution()
    a.cell[1, 0] = 0.5
    with pytest.raises(ValueError, match="diagonal"):
        ShellffCudaMD(a, DT)
    # Halogen sigma-hole CT edges are not yet GPU-resident
    a = molecule("CH3Cl", cell=[14.] * 3, pbc=True)
    with pytest.raises(ValueError, match="H2O|CUDA"):
        ShellffCudaMD(a, DT)
    with pytest.raises(ValueError, match="nonnegative"):
        ShellffCudaMD(solution(), DT).run(-1)


@pytest.mark.parametrize("mixed", [False, True])
def test_binned_sparse_rows_across_scan_tiles_and_cell_faces(mixed):
    # 288 atoms and 8 x 6 x 6 bins exercise the carry between 256-entry
    # scans. A common translation crosses a periodic face and half the skin.
    unit = solution()
    # Unwrap the base molecules before the cell grows.
    unit.positions -= 13.8 * np.rint(unit.positions / 13.8)
    a = unit.repeat((4, 3, 3))
    a.wrap()
    a.arrays["fragment_id"] += np.repeat(np.arange(36) * 4, len(unit))
    a.set_velocities(a.get_velocities() + [-1.1, 0.15, 0.0])
    sim = ShellffCudaMD(a, DT, electric_field=FIELD, mixed=mixed, xl_charge_tol=0.02)
    md = reference(a, 0.02)
    for steps in (5, 15):
        md.run(steps)
        frame = sim.run(steps)
        assert frame["propagated"] == md.nsteps - 1
        assert abs(frame["charges"].sum()) < 1e-11
        tol = 1e-5 if mixed else 1e-9
        np.testing.assert_allclose(frame["positions"], a.positions, atol=tol, rtol=0)
        np.testing.assert_allclose(frame["forces"], a.get_forces(), atol=tol, rtol=0)
        np.testing.assert_allclose(frame["charges"], a.get_charges(), atol=tol, rtol=0)
    assert frame["positions"][0, 0] < 0


def test_sparse_contact_and_electrostatic_cutoff_crossings():
    # Start in the skin of the Na-Cl transfer cutoff. Another Na-O pair
    # moves into the real-space Ewald cutoff before a list rebuild.
    a = solution(28.0)
    a.positions[6] = [8.65, 0.1, 0.1]
    a.positions[7] = [4.05, 0.1, 0.1]
    v = np.zeros((len(a), 3))
    v[6, 0] = -1.0
    a.set_velocities(v)
    sim = ShellffCudaMD(a, DT, electric_field=FIELD, mixed=True, xl_charge_tol=0.02)
    md = reference(a, 0.02)
    for steps in (2, 7):
        md.run(steps)
        frame = sim.run(steps)
        assert frame["propagated"] == md.nsteps - 1
        np.testing.assert_allclose(frame["forces"], a.get_forces(), atol=8e-6, rtol=0)
        np.testing.assert_allclose(frame["charges"], a.get_charges(), atol=1e-6, rtol=0)
        assert (a.get_distance(6, 7) < 4.5) == (md.nsteps > 2)
        assert (a.get_distance(6, 0) < 16 * units.Bohr) == (md.nsteps > 2)


def test_packed_wrapping_and_outer_cutoff_in_orthorhombic_cell():
    # The Na and Cl images are separated by many cells in the unwrapped
    # trajectory. Their minimum-image distance crosses the dispersion cutoff
    # while their pair remains in the outer segment of the same Verlet list.
    a = solution()
    a.positions -= 13.8 * np.rint(a.positions / 13.8)
    lengths = np.array([29.1, 26.4, 31.7])
    a.set_cell(lengths)
    a.positions[6] = np.array([0., 11., 12.]) + lengths * [4, -2, 1]
    a.positions[7] = np.array([22 * units.Bohr + 0.11, 11., 12.]) + lengths * [-5, 3, -2]
    v = np.zeros((len(a), 3))
    v[7, 0] = -1.0
    a.set_velocities(v)
    sim = ShellffCudaMD(a, DT, electric_field=FIELD, mixed=True, xl_charge_tol=0.02)
    md = reference(a, 0.02)
    for n in (2, 6):
        md.run(n)
        f = sim.run(n)
        assert f["fallbacks"] == 0
        assert (a.get_distance(6, 7, mic=True) < 22 * units.Bohr) == (md.nsteps > 2)
        np.testing.assert_allclose(f["forces"], a.get_forces(), atol=8e-6, rtol=0)
        np.testing.assert_allclose(f["charges"], a.get_charges(), atol=1e-6, rtol=0)


@pytest.mark.parametrize("mixed", [False, True])
def test_donor_loses_last_hydrogen_bond_without_rebuild(mixed):
    a = solution(26.0)
    a.positions[:3] -= 26 * np.rint(a.positions[:3] / 26)
    # Stretch one OH slightly and point it at a departing chloride. The
    # donor has no other acceptors after this contact leaves the cutoff.
    unit = a.positions[1] - a.positions[0]
    unit /= np.linalg.norm(unit)
    a.positions[1] += 0.04 * unit
    a.positions[3:6] += [9., 0., 0.]
    a.positions[6] = [7., 7., 7.]
    a.positions[7] = a.positions[1] + 4.40 * unit
    v = np.zeros((len(a), 3))
    v[7] = 1.3 * unit
    a.set_velocities(v)
    sim = ShellffCudaMD(a, DT, electric_field=FIELD, mixed=mixed, xl_charge_tol=0.02)
    md = reference(a, 0.02)
    for n in (2, 6):
        md.run(n)
        f = sim.run(n)
        assert f["fallbacks"] == 0
        assert (a.get_distance(1, 7) > 4.5) == (md.nsteps > 2)
        np.testing.assert_allclose(f["forces"], a.get_forces(), atol=8e-6 if mixed else 1e-9, rtol=0)
        np.testing.assert_allclose(f["charges"], a.get_charges(), atol=1e-6 if mixed else 1e-9, rtol=0)


@pytest.mark.parametrize("inner, mixed", [(2, False), (3, True), (4, False)])
def test_respa_matches_rust_inner_loop_and_xl(inner, mixed):
    a = solution(26.0)[[1, 0, 2, 4, 5, 3, 6, 7]]
    a.positions[0] += [52., -78., 26.]
    a.positions[7] -= [26., 0., 52.]
    sim = ShellffCudaMD(a, inner * DT, inner_steps=inner, electric_field=FIELD,
                        mixed=mixed, xl_charge_tol=0.04)
    reference(a, 0.04)
    md = ShellffRESPA(a, inner * DT, inner_steps=inner)
    for n in (0, 1, 2, 7):
        md.run(n)
        f = sim.run(n)
        assert f["inner_step"] == inner * md.nsteps
        assert f["step"] == md.nsteps and f["force_evaluations"] == md.nsteps + 1
        assert f["fallbacks"] == 0
        for name, expected in (("forces", a.get_forces()), ("charges", a.get_charges()),
                               ("positions", a.positions), ("velocities", a.get_velocities())):
            np.testing.assert_allclose(f[name], expected, atol=1e-5 if mixed else 1e-9, rtol=0)
    assert sim.get_atoms().info["inner_step"] == inner * md.nsteps


def test_respa_rejects_invalid_substeps():
    a = solution()
    with pytest.raises(ValueError, match="inner_steps"):
        ShellffCudaMD(a, DT, inner_steps=0)
    with pytest.raises(TypeError):
        ShellffCudaMD(a, DT, inner_steps=2.5)
    with pytest.raises(ValueError, match="water_predictor"):
        ShellffCudaMD(a, DT, water_predictor=True)


@pytest.mark.parametrize("mixed", [False, True])
def test_local_water_predictor_against_same_frame_pcg(mixed):
    a = solution(26.)[[1, 0, 2, 4, 5, 3, 6, 7]]
    a.positions[0] += [26., -52., 26.]
    sim = ShellffCudaMD(a, 2 * DT, inner_steps=2, water_predictor=True,
                        electric_field=FIELD, mixed=mixed)
    a.calc = ShellffCalculator(
        fragment_ids=a.arrays["fragment_id"], formal_charges=a.arrays["formal_q"],
        pbc_method="spme", pbc_backend="cuda", spme_grid_spacing=0.45,
        pcg_tol=1e-10, electric_field=FIELD,
    )
    for steps in (2, 6, 9):
        f = sim.run(steps)
        a.positions = f["positions"]
        assert f["fallbacks"] == 0 and f["max_residual"] <= 1e-3
        assert abs(f["charges"].sum()) < 1e-12
        assert f["force_evaluations"] == f["step"] + 1
        assert np.max(abs(f["charges"] - a.get_charges())) < 8e-4
        assert np.mean((f["forces"] - a.get_forces())**2)**0.5 < 4e-3


@pytest.mark.parametrize("mixed", [False, True])
def test_solid_overlay_slab_fixatoms_parity(tmp_path, mixed):
    """GPU solid overlay + Yeh-Berkowitz slab_axis + FixAtoms matches exact CPU PCG."""
    import json
    from ase.constraints import FixAtoms

    # Self-contained equilibrium ionic + SW3 MgO overlay in tmp_path (exercises replace_base=True & sw3)
    ov = {
        "format": "shellff-solid-overlay",
        "format_version": 1,
        "name": "mgo_test_overlay",
        "solid_types": {
            "Mg_s": {"z": 12, "q_formal": 1.15, "ct_class": 1, "bond_free": True, "slater_a": 1.35, "eta_extra": 0.2, "alpha": 0.48, "rep_k": 0.4, "c6": 4.0, "sqrt_q": 1.0, "ct_c": 0.05, "chi": -0.3},
            "O_s": {"z": 8, "q_formal": -1.15, "ct_class": -1, "bond_free": True, "slater_a": 0.9, "eta_extra": 0.18, "alpha": 3.5, "rep_k": 0.6, "c6": 8.0, "sqrt_q": 1.5, "ct_c": 0.05, "chi": 0.3},
        },
        "element_map": {},
        "pair_overrides": [
            {"types": ["Mg_s", "O_s"], "a_ev": 1530.5, "rho_ang": 0.2742, "c6_ev_a6": 166.35, "r0_damp_ang": 1.7, "r_on_ang": 5.0, "r_cut_ang": 6.5, "replace_base": True},
            {"types": ["Mg_s", "Mg_s"], "a_ev": 873.3, "rho_ang": 0.3165, "c6_ev_a6": 11.92, "r0_damp_ang": 1.7, "r_on_ang": 5.0, "r_cut_ang": 6.5, "replace_base": True},
            {"types": ["O_s", "O_s"], "a_ev": 250.0, "rho_ang": 0.4734, "c6_ev_a6": 33.01, "r0_damp_ang": 1.7, "r_on_ang": 5.0, "r_cut_ang": 6.5, "replace_base": True},
        ],
        "three_body": [
            {"center": "Mg_s", "nbr1": "O_s", "nbr2": "O_s", "lambda_ev": 0.5, "cos0": 0.0, "ang_coeffs_ev": [-0.2, 0.1], "gamma1_ang": 1.1, "rcut1_ang": 3.2, "gamma2_ang": 1.1, "rcut2_ang": 3.2},
        ],
    }
    ov_path = tmp_path / "mgo_test_overlay.json"
    ov_path.write_text(json.dumps(ov))

    # Build 4x4x2 MgO(100) slab + 4 H2O in orthorhombic cell with Lx,Ly,Lz > 2*(rcut+skin)
    a_lat = 4.21
    nx, ny = 4, 4
    z_n, pos, st = [], [], []
    for L in range(2):
        zz = 2.0 + L * 0.5 * a_lat
        sh = 0.5 * a_lat if L % 2 else 0.0
        for ix in range(nx):
            for iy in range(ny):
                for x, y in [(sh, 0.0), (0.5 * a_lat - sh, 0.5 * a_lat)]:
                    z_n.append(12); pos.append([ix * a_lat + x % a_lat, iy * a_lat + y % a_lat, zz]); st.append("Mg_s")
                for x, y in [(0.5 * a_lat - sh, 0.0), (sh, 0.5 * a_lat)]:
                    z_n.append(8); pos.append([ix * a_lat + x % a_lat, iy * a_lat + y % a_lat, zz]); st.append("O_s")
    n_solid = len(z_n)
    for ix in range(2):
        for iy in range(2):
            cx, cy, cz = (ix + 0.5) * a_lat * 2, (iy + 0.5) * a_lat * 2, 7.2
            z_n += [8, 1, 1]
            pos += [[cx, cy, cz], [cx + 0.76, cy, cz + 0.59], [cx - 0.76, cy, cz + 0.59]]
            st += ["_", "_", "_"]
    atoms = Atoms(numbers=z_n, positions=pos, cell=np.diag([nx * a_lat, ny * a_lat, 19.0]), pbc=True)
    atoms.arrays["shellff_type"] = np.array(st, dtype="U8")
    fixed = [i for i in range(n_solid) if atoms.positions[i, 2] < 2.5]
    atoms.set_constraint(FixAtoms(indices=fixed))
    rng = np.random.default_rng(17)
    vel = rng.normal(0.0, 0.015, (len(atoms), 3))
    vel[fixed] = 0.0
    atoms.set_velocities(vel)
    p0_fixed = atoms.positions[fixed].copy()

    inner = 2 if mixed else 1
    dt = (0.50 if mixed else 0.25) * units.fs
    sim = ShellffCudaMD(
        atoms, dt, inner_steps=inner, water_predictor=mixed, mixed=mixed,
        overlay=str(ov_path), slab_axis="z", electric_field=(0.0, 0.0, 0.20),
        spme_grid_spacing=0.65, spme_order=6, r_cut_ewald=6.35, r_cut_disp=7.50,
        pcg_tol=1e-10, xl_charge_tol=1e-3, xl_kappa=0.8,
    )
    r0 = sim.run(4)
    r1 = sim.run(24)
    assert r1["fallbacks"] == 0 and r1["max_residual"] <= 1e-3
    assert float(np.abs(r1["positions"][fixed] - p0_fixed).max()) == 0.0

    ref_calc = ShellffCalculator(
        overlay=str(ov_path), pbc_method="spme", spme_grid_spacing=0.65, spme_order=6,
        r_cut_ewald=6.35, r_cut_disp=7.50, slab_axis="z",
        electric_field=(0.0, 0.0, 0.20), pcg_tol=1e-10,
    )
    masses = atoms.get_masses()
    a0 = atoms.copy(); a0.set_positions(r0["positions"]); a0.calc = ref_calc
    e0 = a0.get_potential_energy() + 0.5 * float(np.sum(masses[:, None] * r0["velocities"] ** 2))
    a1 = atoms.copy(); a1.set_positions(r1["positions"]); a1.calc = ref_calc
    f_ref = a1.get_forces(apply_constraint=False); q_ref = a1.get_charges()
    e1 = a1.get_potential_energy() + 0.5 * float(np.sum(masses[:, None] * r1["velocities"] ** 2))
    assert float(np.sqrt(np.mean((r1["forces"] - f_ref) ** 2))) < 6e-4
    assert float(np.max(np.abs(r1["charges"] - q_ref))) < 5e-4
    assert abs((e1 - e0) * 1000.0 / len(atoms)) < 0.25


def test_spme_order4_custom_cutoffs_and_odd_n():
    """Order-4 SPME with half-warp gather on odd atom count (3 H2O = 9 atoms) and rd <= rc outer-skip."""
    a = molecule("H2O", cell=[20.0] * 3, pbc=True)
    a.translate([1.0, 1.0, 1.0])
    for shift in ([0.2, 2.9, -0.3], [3.1, 0.4, 2.2]):
        m = molecule("H2O")
        m.translate([1.0 + shift[0], 1.0 + shift[1], 1.0 + shift[2]])
        a += m
    a.wrap()
    a.new_array("fragment_id", np.array([0, 0, 0, 1, 1, 1, 2, 2, 2]))
    a.new_array("formal_q", np.zeros(9))
    a.set_velocities(np.random.default_rng(13).normal(0, 0.05, (9, 3)))
    sim = ShellffCudaMD(
        a, 2 * DT, inner_steps=2, water_predictor=True, mixed=True,
        electric_field=FIELD, spme_grid_spacing=0.65, spme_order=4,
        r_cut_ewald=6.35, r_cut_disp=6.35,
    )
    r = sim.run(12)
    assert r["fallbacks"] == 0 and r["max_residual"] <= 1e-3
    assert abs(r["charges"].sum()) < 1e-12
    assert np.all(np.isfinite(r["forces"]))
    a.positions = r["positions"]
    a.calc = ShellffCalculator(
        fragment_ids=a.arrays["fragment_id"], formal_charges=a.arrays["formal_q"],
        pbc_method="spme", pbc_backend="cuda", spme_grid_spacing=0.65, spme_order=4,
        r_cut_ewald=6.35, r_cut_disp=6.35, pcg_tol=1e-10, electric_field=FIELD,
    )
    assert np.max(np.abs(r["charges"] - a.get_charges())) < 1e-3
    assert float(np.sqrt(np.mean((r["forces"] - a.get_forces()) ** 2))) < 8e-3


def test_fast_reciprocal_single_grid():
    """1-grid dipole SPME (fast_reciprocal=True) runs with zero fallbacks and finite dynamics."""
    a = solution(22.0)
    sim = ShellffCudaMD(
        a, 2 * DT, inner_steps=2, water_predictor=True, mixed=True,
        electric_field=FIELD, spme_grid_spacing=0.65, spme_order=4,
        r_cut_ewald=6.35, r_cut_disp=8.47, fast_reciprocal=True,
    )
    r = sim.run(20)
    assert r["fallbacks"] == 0 and r["max_residual"] <= 1e-3
    assert abs(r["charges"].sum()) < 1e-12
    assert np.all(np.isfinite(r["forces"]))


@pytest.mark.parametrize("mol_name", ["CH3CH2OH", "CH3COCH3"])
@pytest.mark.parametrize("mixed", [False, True])
def test_general_organic_parity_and_nve(mol_name, mixed):
    """General organic molecules (ethanol / acetone) match exact CUDA PCG and conserve NVE energy."""
    mol = molecule(mol_name)
    mol.positions -= mol.positions.mean(axis=0)
    a = Atoms(cell=[16.0, 16.0, 16.0], pbc=True)
    frags = []
    rng = np.random.default_rng(23)
    fid = 0
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                m = mol.copy()
                m.rotate(rng.uniform(0, 360), "x")
                m.rotate(rng.uniform(0, 360), "y")
                m.translate([(ix + 0.5) * 8.0, (iy + 0.5) * 8.0, (iz + 0.5) * 8.0])
                a += m
                frags.extend([fid] * len(m))
                fid += 1
    a.new_array("fragment_id", np.array(frags, dtype=np.int64))
    a.new_array("formal_q", np.zeros(len(a)))
    a.set_velocities(rng.normal(0.0, 0.015, (len(a), 3)))
    masses = a.get_masses()

    sim = ShellffCudaMD(
        a, DT, inner_steps=1, mixed=mixed, electric_field=FIELD,
        spme_grid_spacing=0.45, spme_order=6, pcg_tol=1e-10, xl_charge_tol=2e-3, xl_kappa=0.8,
    )
    r0 = sim.run(4)
    r1 = sim.run(30)
    assert r1["fallbacks"] == 0 and r1["max_residual"] <= 2e-3
    assert abs(r1["charges"].sum()) < 1e-11
    calc = ShellffCalculator(
        fragment_ids=a.arrays["fragment_id"], formal_charges=a.arrays["formal_q"],
        pbc_method="spme", pbc_backend="cuda", spme_grid_spacing=0.45, spme_order=6,
        electric_field=FIELD, pcg_tol=1e-10,
    )
    a0 = a.copy(); a0.calc = calc; _ = a0.get_forces()
    a0.set_positions(r0["positions"])
    e0 = a0.get_potential_energy() + 0.5 * float(np.sum(masses[:, None] * r0["velocities"] ** 2))
    a0.set_positions(r1["positions"])
    f_ref = a0.get_forces(); q_ref = a0.get_charges()
    e1 = a0.get_potential_energy() + 0.5 * float(np.sum(masses[:, None] * r1["velocities"] ** 2))
    assert float(np.sqrt(np.mean((r1["forces"] - f_ref) ** 2))) < 1.5e-3
    assert float(np.max(np.abs(r1["charges"] - q_ref))) < 1e-3
    assert abs((e1 - e0) * 1000.0 / len(a)) < 0.2


def test_organic_shake_xh_hmr_and_corrector():
    """GPU SHAKE/RATTLE X-H constraints + HMR + SC-XL corrector preserve X-H bond lengths at 2.0 fs."""
    mol = molecule("CH3CH2OH")
    mol.positions -= mol.positions.mean(axis=0)
    a = Atoms(cell=[16.0, 16.0, 16.0], pbc=True)
    frags = []
    fid = 0
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                m = mol.copy()
                m.translate([(ix + 0.5) * 8.0, (iy + 0.5) * 8.0, (iz + 0.5) * 8.0])
                a += m
                frags.extend([fid] * len(m))
                fid += 1
    a.new_array("fragment_id", np.array(frags, dtype=np.int64))
    a.new_array("formal_q", np.zeros(len(a)))
    a.set_velocities(np.random.default_rng(31).normal(0.0, 0.02, (len(a), 3)))
    sim = ShellffCudaMD(
        a, 2.0 * units.fs, inner_steps=1, mixed=True,
        electric_field=FIELD, spme_grid_spacing=0.65, spme_order=4,
        r_cut_ewald=6.35, r_cut_disp=8.47, constrain_xh=True, hmr_mass=3.0,
        corrector_steps=2, xl_charge_tol=6e-3, xl_kappa=0.8,
        temperature_K=280.0, friction=0.005 / units.fs, seed=5,
    )
    r0 = sim.run(0)
    r1 = sim.run(40)
    assert r1["fallbacks"] == 0 and np.all(np.isfinite(r1["forces"]))
    # Verify O-H bond length on molecule 0 stayed constrained to < 1e-6 A
    d0 = np.linalg.norm(r0["positions"][2] - r0["positions"][3])
    d1 = np.linalg.norm(r1["positions"][2] - r1["positions"][3])
    assert abs(d1 - d0) < 1e-6
