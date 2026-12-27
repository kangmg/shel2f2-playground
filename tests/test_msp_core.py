"""Tests of the Rust extension ``msp_core`` (crates/msp-core).

Reference numbers in ``tests/data/shellff_harness_reference.json`` come from the harness's own
extension (multi-step-reactions-harness ``microsolv_core``) through
``shellff_params.load_release`` / ``build_model``; see
``crates/msp-core/scripts/make_harness_reference.py``.
"""

import json
import time
from pathlib import Path

import numpy as np
import pytest

msp_core = pytest.importorskip("msp_core")

ROOT = Path(__file__).resolve().parent.parent
REF = json.loads((Path(__file__).parent / "data" / "shellff_harness_reference.json").read_text())
TABLE_FILE = ROOT / "crates" / "msp-core" / "data" / "shellff_tables" / "2026.12.1.json"

WATER_Z = [8, 1, 1]
WATER = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
ACETONE_Z = [6, 8, 6, 6, 1, 1, 1, 1, 1, 1]
ACETONE = np.array([
    [0.000, 0.000, 0.183], [0.000, 0.000, 1.395], [0.000, 1.287, -0.616], [0.000, -1.287, -0.616],
    [0.000, 2.150, 0.050], [0.882, 1.320, -1.268], [-0.882, 1.320, -1.268],
    [0.000, -2.150, 0.050], [0.882, -1.320, -1.268], [-0.882, -1.320, -1.268],
])


@pytest.fixture(scope="module")
def table():
    return msp_core.ShellffTable.from_json(TABLE_FILE.read_text())


def model_of(table, name):
    s = REF["systems"][name]
    return s, msp_core.ShellffModel(table, s["z"], np.array(s["pos"]), s["fragment_ids"], s["formal_charges"])


def test_table_loads(table):
    assert table.table_version == REF["table_version"] == "2026.12.1"
    assert msp_core.ShellffTable.default().table_version == "2026.12.10"
    with pytest.raises(ValueError):
        msp_core.ShellffTable.from_json(TABLE_FILE.read_text().replace("shellff-typing-1", "other"))


@pytest.mark.parametrize("name", ["water_dimer", "acetonitrile", "na_water3"])
def test_energies_match_harness(table, name):
    s, model = model_of(table, name)
    for frame in s["frames"]:
        r = model.eval(np.array(frame["pos"]))
        assert abs(r["energy"] - frame["energy"]) < 1e-8
        np.testing.assert_allclose(r["forces"], frame["forces"], atol=1e-8)
        np.testing.assert_allclose(r["charges"], frame["charges"], atol=1e-8)
        np.testing.assert_allclose(r["dipoles"], frame["dipoles"], atol=1e-8)


@pytest.mark.parametrize("name", ["water_dimer", "acetonitrile", "na_water3"])
def test_forces_are_minus_gradient(table, name):
    s, model = model_of(table, name)
    pos = np.array(s["frames"][1]["pos"])
    forces = model.eval(pos)["forces"]
    h = 1e-4
    fd = np.zeros_like(pos)
    for i in range(len(pos)):
        for k in range(3):
            p, m = pos.copy(), pos.copy()
            p[i, k] += h
            m[i, k] -= h
            fd[i, k] = -(model.eval(p)["energy"] - model.eval(m)["energy"]) / (2 * h)
    np.testing.assert_allclose(forces, fd, atol=2e-6)


@pytest.mark.parametrize("name", ["water_dimer", "na_water3"])
def test_total_dipole(table, name):
    s, model = model_of(table, name)
    pos = np.array(s["frames"][1]["pos"])
    r = model.eval(pos)
    expected = (r["charges"][:, None] * pos).sum(axis=0) + r["dipoles"].sum(axis=0)
    np.testing.assert_allclose(r["dipole"], expected, atol=1e-12)
    assert abs(r["charges"].sum() - sum(s["formal_charges"])) < 1e-10


def test_fragments_and_formal_charges_are_detected(table):
    s = REF["systems"]["na_water3"]
    model = msp_core.ShellffModel(table, s["z"], np.array(s["pos"]), None, 1)
    assert model.fragment_ids == s["fragment_ids"]
    assert model.formal_charges == s["formal_charges"]
    assert model.atom_types[0] == "Na+"
    r = model.eval(np.array(s["pos"]))
    assert abs(r["energy"] - s["frames"][0]["energy"]) < 1e-8


def test_optimize_water_dimer(table):
    s, model = model_of(table, "water_dimer")
    pos0 = np.array(s["frames"][1]["pos"])
    seen = []
    out = msp_core.optimize(model, pos0, fmax=0.01, max_steps=500, report_every=3,
                            callback=lambda step, e, fmax, pos: seen.append((step, e, fmax, pos.shape)))
    assert out["converged"] and out["fmax"] <= 0.01
    assert out["energy"] < s["frames"][1]["energy"]
    assert seen[0][0] == 0 and seen[-1][0] == out["steps"]
    assert all(shape == pos0.shape for *_, shape in seen)
    # O...O distance of a hydrogen-bonded dimer
    assert 2.6 < np.linalg.norm(out["pos"][0] - out["pos"][3]) < 3.2
    stopped = msp_core.optimize(model, pos0, fmax=1e-4, max_steps=500, callback=lambda *a: False)
    assert stopped["stopped"] and stopped["steps"] == 0


def check_clusters(clusters, n_atoms, n_solvent, charge):
    assert clusters
    energies = [c["energy"] for c in clusters]
    assert energies == sorted(energies)
    for c in clusters:
        assert c["pos"].shape == (n_atoms, 3) and np.isfinite(c["pos"]).all()
        assert np.isfinite(c["energy"]) and np.isfinite(c["interaction_energy"])
        assert c["interaction_energy"] < 0
        frag = np.asarray(c["fragment_ids"])
        assert frag.max() + 1 == 1 + n_solvent
        assert abs(c["formal_charges"].sum() - charge) < 1e-12
        assert abs(c["charges"].sum() - charge) < 1e-8
        n_sv_atoms = (n_atoms - (frag == 0).sum()) // n_solvent
        for f in np.unique(frag):
            q_formal = c["formal_charges"][frag == f].sum()
            # integer formal charge per fragment: the solute carries the charge, solvents none
            assert abs(q_formal - (charge if f == 0 else 0.0)) < 1e-12
            if f > 0:
                assert (frag == f).sum() == n_sv_atoms
            # shellff transfers a little charge between H-bonded fragments (inter_ct)
            assert abs(c["charges"][frag == f].sum() - q_formal) < 0.1


def test_microsolvate_water_tetramer_shell(table):
    stages = []
    clusters = msp_core.microsolvate(WATER_Z, WATER, 0, WATER_Z, WATER, 4, table, seed=0,
                                     callback=lambda stage, info: stages.append((stage, info.get("k"))))
    check_clusters(clusters, 15, 4, 0)
    assert len(clusters) <= 8
    assert [k for st, k in stages if st == "grow"] == [1, 2, 3, 4]
    assert stages[-1][0] == "done"
    # ref_pos rebuilds the model that produced the reported energy
    best = clusters[0]
    model = msp_core.ShellffModel(table, best["z"], best["ref_pos"], best["fragment_ids"], best["formal_charges"])
    r = model.eval(best["pos"])
    assert abs(r["energy"] - best["energy"]) < 1e-10
    np.testing.assert_allclose(r["charges"], best["charges"], atol=1e-10)


def test_microsolvate_cation_and_cancel(table):
    clusters = msp_core.microsolvate([11], np.zeros((1, 3)), 1, WATER_Z, WATER, 3, table, n_out=3)
    check_clusters(clusters, 10, 3, 1)
    with pytest.raises(RuntimeError):
        msp_core.microsolvate([11], np.zeros((1, 3)), 1, WATER_Z, WATER, 3, table,
                              callback=lambda stage, info: stage != "grow")


def test_microsolvate_timing_acetone_6_waters(table):
    t0 = time.perf_counter()
    clusters = msp_core.microsolvate(ACETONE_Z, ACETONE, 0, WATER_Z, WATER, 6, table, seed=0)
    dt = time.perf_counter() - t0
    check_clusters(clusters, 28, 6, 0)
    print(f"\nmicrosolvate acetone + 6 H2O: {dt:.2f} s, best E_int = {clusters[0]['interaction_energy']:.3f} eV")
    assert dt < 120


def test_pbc_triclinic_forces_stress_wrapping_and_engine(table):
    from microsolvation_playground.engines.shellff import ShellffEngine

    z = np.array([8, 1, 1, 8, 1, 1, 8, 1, 1], dtype=np.int64)
    pos = np.array([
        [0.40, 0.50, 0.60],
        [1.16, 1.08, 0.62],
        [-0.34, 1.10, 0.55],
        [3.25, 1.15, 0.72],
        [3.88, 1.85, 0.90],
        [3.65, 0.32, 0.95],
        [6.90, 4.10, 3.80],
        [7.62, 4.65, 3.60],
        [6.45, 4.78, 4.25],
    ], dtype=np.float64)
    cell = np.array([
        [7.80, 0.45, 0.10],
        [0.25, 7.60, 0.35],
        [-0.20, 0.30, 7.90],
    ], dtype=np.float64)
    # Intentionally split molecules across periodic boundaries
    pos_split = pos.copy()
    pos_split[1] += cell[0]
    pos_split[7] -= cell[0] + cell[1]

    frag = msp_core.detect_fragments(z, pos_split, cell=cell)
    assert frag == [0, 0, 0, 1, 1, 1, 2, 2, 2]

    eng = ShellffEngine(device="cpu", mode="accurate").setup(z, pos_split, charge=0, cell=cell)
    r0 = eng.compute(pos)
    rs = eng.compute(pos_split)
    assert abs(r0["energy"] - rs["energy"]) < 1e-10
    np.testing.assert_allclose(r0["forces"], rs["forces"], atol=1e-10)
    np.testing.assert_allclose(r0["stress"], rs["stress"], atol=1e-10)
    np.testing.assert_allclose(r0["virial"], r0["virial"].T, atol=1e-12)

    # Central FD force check on atom 0
    h = 1e-5
    f_fd = np.zeros(3)
    for ax in range(3):
        pp, pm = pos.copy(), pos.copy()
        pp[0, ax] += h
        pm[0, ax] -= h
        f_fd[ax] = -(eng.compute(pp)["energy"] - eng.compute(pm)["energy"]) / (2 * h)
    np.testing.assert_allclose(r0["forces"][0], f_fd, atol=1e-6)

    # Central FD virial check on axial + shear strain
    eps = 1e-5
    for a, b in [(0, 0), (0, 1), (1, 2)]:
        de = np.zeros((3, 3))
        if a == b:
            de[a, a] = eps
        else:
            de[a, b] = de[b, a] = 0.5 * eps
        ep = eng.compute(pos @ (np.eye(3) + de.T), cell=cell @ (np.eye(3) + de.T))["energy"]
        em = eng.compute(pos @ (np.eye(3) - de.T), cell=cell @ (np.eye(3) - de.T))["energy"]
        w_fd = (ep - em) / (2 * eps)
        assert abs(r0["virial"][a, b] - w_fd) < 1e-5


def test_pbc_edge_cases_skewed_valence_optimize_and_ase_isomer_reuse():
    """Verify exact triclinic minimum image, valence-safe PBC fragment detection, periodic
    `ShellffEngine.optimize(cell)`, invalid `PbcOptions` rejection, and ASE calculator isomer reuse."""
    from ase import Atoms
    from microsolvation_playground.engines.shellff import ShellffEngine, make_ase_calculator

    # 1. 30-degree skewed triclinic cell where naive fractional round() tears a 1.54 A C-C bond
    cell_skew = np.array([[6.0, 0.0, 0.0], [5.196152422706632, 3.0, 0.0], [0.0, 0.0, 6.5]])
    z_cc = np.array([6, 6, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    p_cc = np.array([
        [0.5, 0.5, 1.0], [0.5, 2.04, 1.0],
        [1.5, 0.1, 1.0], [0.0, 0.1, 1.9], [0.0, 0.1, 0.1],
        [1.5, 2.44, 1.0], [0.0, 2.44, 1.9], [0.0, 2.44, 0.1],
    ])
    p_cc_wrap = p_cc.copy()
    p_cc_wrap[1] += cell_skew[1] - cell_skew[0]
    assert list(msp_core.detect_fragments(z_cc, p_cc_wrap, cell=cell_skew)) == [0] * 8
    eng_sk = ShellffEngine().setup(z_cc, p_cc, charge=0, fragment_ids=np.zeros(8, dtype=np.int64), ref_pos=p_cc, cell=cell_skew)
    r_pbc = eng_sk.model.eval(p_cc, cell=cell_skew)
    r_wrap = eng_sk.model.eval(p_cc_wrap, cell=cell_skew)
    r_gas = eng_sk.model.eval(p_cc)
    assert abs(r_pbc["terms"]["intra"] - r_gas["terms"]["intra"]) < 1e-10
    assert abs(r_pbc["energy"] - r_wrap["energy"]) < 1e-10

    # 2. Invalid PbcOptions are rejected cleanly
    for bad in ({"r_cut_ewald": -1.0}, {"r_cut_ewald": 0.0}, {"r_cut_disp": -1.0}, {"ewald_tol": -1e-6}, {"ewald_tol": 1.5}):
        with pytest.raises(ValueError):
            eng_sk.model.eval(p_cc, cell=cell_skew, **bad)

    # 3. Valence-safe close-water PBC fragment detection & periodic ShellffEngine.optimize()
    z_2w = np.array([8, 1, 1, 8, 1, 1], dtype=np.int64)
    p_2w = np.array([
        [0.5, 3.0, 3.0], [1.46, 3.0, 3.0], [0.26, 3.93, 3.0],
        [5.0, 3.0, 3.0], [4.04, 3.0, 3.0], [5.24, 3.93, 3.0],
    ])
    cell_6 = np.diag([6.0, 6.0, 6.0])
    eng_2w = ShellffEngine().setup(z_2w, p_2w, charge=0, cell=cell_6)
    assert list(eng_2w.fragment_ids) == [0, 0, 0, 1, 1, 1]
    opt = eng_2w.optimize(p_2w, fmax=5e-3, max_steps=400)
    assert opt["converged"]
    assert float(np.max(np.abs(eng_2w.compute(opt["pos"])["forces"]))) < 5e-3

    # 4. ASE calculator reuses engine across MD steps on same Atoms, but rebuilds across isomers
    z_iso = [6, 6, 8, 1, 1, 1, 1, 1, 1]
    p_eth = np.array([
        [0.0, 0.0, 0.0], [1.52, 0.0, 0.0], [2.05, 1.30, 0.0],
        [-0.36, 1.03, 0.0], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89],
        [1.88, -0.51, 0.89], [1.88, -0.51, -0.89], [3.01, 1.30, 0.0],
    ])
    p_dme = np.array([
        [-1.18, -0.35, 0.0], [1.18, -0.35, 0.0], [0.0, 0.45, 0.0],
        [-2.04, 0.32, 0.0], [-1.20, -0.99, 0.89], [-1.20, -0.99, -0.89],
        [2.04, 0.32, 0.0], [1.20, -0.99, 0.89], [1.20, -0.99, -0.89],
    ])
    a_eth = Atoms(numbers=z_iso, positions=p_eth)
    a_dme = Atoms(numbers=z_iso, positions=p_dme)
    calc = make_ase_calculator()
    a_eth.calc = calc
    _ = a_eth.get_potential_energy()
    eng_obj = calc._engine
    a_eth.positions[0, 0] += 0.01
    _ = a_eth.get_potential_energy()
    assert calc._engine is eng_obj
    a_dme.calc = calc
    e_reused = a_dme.get_potential_energy()
    a_dme_fresh = Atoms(numbers=z_iso, positions=p_dme)
    a_dme_fresh.calc = make_ase_calculator()
    assert abs(e_reused - a_dme_fresh.get_potential_energy()) < 1e-12


def test_linear_scaling_spme_fmm_cutoff_and_aspc_md():
    """Verify opt-in SPME (PBC), FMM/Cutoff (non-periodic), and ASPC MD warm-start acceleration
    while confirming default exact modes remain unchanged."""
    from microsolvation_playground.engines.shellff import ShellffEngine

    # Build a 27-water droplet/box (81 atoms) with realistic O-H geometry
    oh1 = np.array([0.957, 0.0, 0.0])
    oh2 = np.array([-0.240, 0.927, 0.0])
    z_list, p_list = [], []
    rng = np.random.default_rng(42)
    spacing = 3.1
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                c = np.array([ix * spacing + 0.5, iy * spacing + 0.5, iz * spacing + 0.5])
                c += rng.uniform(-0.15, 0.15, 3)
                # Random small rotation
                ang = rng.uniform(0.0, 2.0 * np.pi)
                ca, sa = np.cos(ang), np.sin(ang)
                rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
                z_list.extend([8, 1, 1])
                p_list.extend([c, c + rot @ oh1, c + rot @ oh2])
    z = np.array(z_list, dtype=np.int64)
    pos = np.array(p_list, dtype=np.float64)
    cell = np.array([[9.3, 0.4, 0.0], [0.0, 9.3, 0.3], [0.2, 0.0, 9.3]], dtype=np.float64)

    # 1. Non-periodic FMM & Wolf Cutoff vs Exact
    eng = ShellffEngine().setup(z, pos, charge=0)
    r_ex = eng.compute(pos)
    r_fmm = eng.compute(pos, far_field="fmm", fmm_theta=0.30, fmm_leaf_size=16)
    assert abs(r_ex["energy"] - r_fmm["energy"]) < 1e-3, f"FMM dE={abs(r_ex['energy'] - r_fmm['energy'])}"
    f_err_fmm = float(np.max(np.abs(r_ex["forces"] - r_fmm["forces"])))
    assert f_err_fmm < 1e-3, f"FMM max dF={f_err_fmm}"

    r_cut = eng.compute(pos, far_field="cutoff", cutoff_rcut=12.0, cutoff_alpha=0.18)
    assert np.isfinite(r_cut["energy"]) and np.all(np.isfinite(r_cut["forces"]))
    assert abs(r_ex["energy"] - r_cut["energy"]) < 0.5

    # 2. PBC SPME vs Direct Ewald on triclinic 81-atom water box (energy, forces, virial)
    eng_pbc = ShellffEngine(device="cpu", mode="accurate").setup(z, pos, charge=0, cell=cell)
    r_dir = eng_pbc.compute(pos, pbc_method="direct", r_cut_ewald=6.5, r_cut_disp=8.0, ewald_tol=1e-8)
    r_spme = eng_pbc.compute(
        pos,
        pbc_method="spme",
        r_cut_ewald=6.5,
        r_cut_disp=8.0,
        ewald_tol=1e-8,
        spme_grid_spacing=0.45,
        spme_order=6,
    )
    assert abs(r_dir["energy"] - r_spme["energy"]) < 5e-4, f"SPME dE={abs(r_dir['energy'] - r_spme['energy'])}"
    assert float(np.max(np.abs(r_dir["forces"] - r_spme["forces"]))) < 2e-3
    assert float(np.max(np.abs(r_dir["virial"] - r_spme["virial"]))) < 5e-3

    # 3. ASPC warm-start (order=4) cuts PCG iterations cleanly in NVE MD while conserving energy
    masses = np.where(z == 8, 15.999, 1.008)
    # 1 eV / (amu * A^2) -> A / fs^2 conversion factor
    e_conv = 9.648533212e-3
    dt = 0.5  # fs

    def run_nve(warm_order: int):
        eng.model.reset_warm_start()
        p = pos.copy()
        v = np.zeros_like(p)
        r0 = eng.compute(p, warm_start_order=warm_order, pcg_tol=1e-11)
        f = r0["forces"]
        etots = []
        iters = []
        for _ in range(12):
            v += 0.5 * dt * (f / masses[:, None]) * e_conv
            p += dt * v
            r = eng.compute(p, warm_start_order=warm_order, pcg_tol=1e-11)
            f = r["forces"]
            v += 0.5 * dt * (f / masses[:, None]) * e_conv
            ke = 0.5 * float(np.sum(masses[:, None] * v * v)) / e_conv
            etots.append(r["energy"] + ke)
            iters.append(r["pcg_iters"])
        return np.array(etots), iters

    et1, it1 = run_nve(1)
    et4, it4 = run_nve(4)
    # ASPC order=4 must strictly reduce average steady-state PCG iterations (steps 5..12)
    avg1 = float(np.mean(it1[4:]))
    avg4 = float(np.mean(it4[4:]))
    assert avg4 < avg1, f"expected ASPC(4) iters ({avg4:.1f}) < order-1 ({avg1:.1f})"
    # Exact NVE conservation (< 0.1 meV/atom) and identical trajectory energy to order-1
    std4_mev = float(np.std(et4)) * 1000.0 / len(z)
    assert std4_mev < 0.1, f"ASPC NVE Etot std too high: {std4_mev:.4f} meV/atom"
    assert float(np.max(np.abs(et1 - et4))) < 1e-6


def test_top_level_shellff_calculator_and_native_api():
    """Verify first-class top-level ``ShellffCalculator`` (0D + 3D PBC SPME) and ``ShellffEngine.from_atoms``."""
    from ase import Atoms
    from microsolvation_playground import ShellffCalculator, ShellffEngine

    pos = np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0], [-0.240, 0.927, 0.0]])
    z = np.array([8, 1, 1], dtype=np.int64)

    eng = ShellffEngine.from_atoms(z, pos, charge=0)
    r_nat = eng.compute(pos)
    eng.reset_warm_start()

    mol = Atoms("OH2", positions=pos)
    mol.calc = ShellffCalculator(charge=0)
    assert abs(mol.get_potential_energy() - r_nat["energy"]) < 1e-12
    assert np.allclose(mol.get_forces(), r_nat["forces"], atol=1e-12)
    assert np.allclose(mol.get_charges(), r_nat["charges"], atol=1e-12)
    assert np.allclose(mol.get_dipole_moment(), r_nat["dipole"], atol=1e-12)

    # 3D PBC with opt-in SPME + ASPC forwarded through ShellffCalculator
    box = Atoms("OH2", positions=pos + 3.0, cell=np.diag([8.0, 8.0, 8.0]), pbc=True)
    calc_pbc = ShellffCalculator(charge=0, pbc_method="spme", spme_grid_spacing=0.6, warm_start_order=4)
    box.calc = calc_pbc
    e_pbc = box.get_potential_energy()
    s_pbc = box.get_stress()
    assert np.isfinite(e_pbc) and s_pbc.shape == (6,) and np.all(np.isfinite(s_pbc))
    calc_pbc.reset_warm_start()



