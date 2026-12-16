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
    assert msp_core.ShellffTable.default().table_version == "2026.12.1"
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
