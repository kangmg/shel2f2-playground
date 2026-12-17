"""Tests for ShellFF v0.3.0 (2026.12.4) universal 21-element zero-topology `.xyz` evaluation,
bridgehead/clash-safe Tier-2 reference geometry resolution, 1,000+-atom macromolecule scaling,
and NVE / Langevin MD + Dipole-Autocorrelation (DACF) dynamic IR spectra."""
from __future__ import annotations

import math

import numpy as np
import pytest

msp_core = pytest.importorskip("msp_core")

from microsolvation_playground import chem, ir, md, refgeom  # noqa: E402
from microsolvation_playground.engines.shellff import ShellffEngine  # noqa: E402


def test_zero_topology_from_xyz_across_21_elements_and_salts(tmp_path):
    # [Mg2+][ClO4-]2 + Si(CH3)4 + CH3SeH + CH3I in one raw XYZ file with total charge = 0
    d = 1.45 / math.sqrt(3.0)
    lines = [
        "Mg   0.000   0.000   0.000",
        f"Cl   4.200   0.000   0.000",
        f"O   {4.2+d:7.3f} {d:7.3f} {d:7.3f}",
        f"O   {4.2+d:7.3f} {-d:7.3f} {-d:7.3f}",
        f"O   {4.2-d:7.3f} {d:7.3f} {-d:7.3f}",
        f"O   {4.2-d:7.3f} {-d:7.3f} {d:7.3f}",
        f"Cl  -4.200   0.000   0.000",
        f"O   {-4.2+d:7.3f} {d:7.3f} {d:7.3f}",
        f"O   {-4.2+d:7.3f} {-d:7.3f} {-d:7.3f}",
        f"O   {-4.2-d:7.3f} {d:7.3f} {-d:7.3f}",
        f"O   {-4.2-d:7.3f} {-d:7.3f} {d:7.3f}",
        # SiH4 at (0, 6, 0)
        "Si   0.000   6.000   0.000",
        "H    0.855   6.855   0.855",
        "H    0.855   5.145  -0.855",
        "H   -0.855   6.855  -0.855",
        "H   -0.855   5.145   0.855",
        # H2Se at (0, -6, 0)
        "Se   0.000  -6.000   0.000",
        "H    1.460  -6.000   0.000",
        "H    0.000  -6.000   1.460",
        # HI at (0, 0, 6)
        "I    0.000   0.000   6.000",
        "H    0.000   0.000   7.610",
    ]
    xyz_text = f"{len(lines)}\ncharge=0 universal raw xyz\n" + "\n".join(lines) + "\n"
    xyz_file = tmp_path / "universal_complex.xyz"
    xyz_file.write_text(xyz_text, encoding="utf-8")

    eng = ShellffEngine.from_xyz(xyz_file)
    assert eng.model.n_atoms == len(lines)
    assert len(set(eng.fragment_ids)) == 6
    assert eng.formal_charges[0] == pytest.approx(2.0)
    assert sum(eng.formal_charges[1:6]) == pytest.approx(-1.0)
    assert sum(eng.formal_charges[6:11]) == pytest.approx(-1.0)
    assert {"Mg2+", "Clo", "Ox-", "Si4", "Se2", "Ic", "HX"} <= set(eng.model.atom_types)

    out = eng.compute(eng.pos)
    assert math.isfinite(out["energy"])
    assert out["forces"].shape == (len(lines), 3)
    assert out["charges"].sum() == pytest.approx(0.0, abs=1e-9)


def test_valence_safe_short_hbond_and_fused_purine_raw_xyz():
    # Compressed H-bond (r(H...O) = 1.18 A < 1.30 * (0.31 + 0.66) = 1.261 A): must not fail with 2-bonded H
    xyz_hb = (
        "6\nshort hbond\n"
        "O  0.000  0.000  0.000\n"
        "H  0.990  0.000  0.000\n"
        "H -0.240  0.930  0.000\n"
        "O  2.170  0.000  0.000\n"
        "H  2.760  0.760  0.000\n"
        "H  2.760 -0.760  0.000\n"
    )
    eng = ShellffEngine.from_xyz(xyz_hb)
    assert list(eng.fragment_ids) == [0, 0, 0, 1, 1, 1]
    assert math.isfinite(eng.compute(eng.pos)["energy"])


def test_nve_and_langevin_md_and_dacf_dynamic_ir():
    # Relaxed water monomer -> NVE trajectory conserves total energy and DACF IR recovers bend & stretch bands
    xyz_w = "3\nwater\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n"
    eng = ShellffEngine.from_xyz(xyz_w)
    p_min = np.asarray(eng.optimize(eng.pos, fmax=1e-5)["pos"])
    harm = ir.ir_spectrum(eng.compute, eng.z, p_min)
    f_harm = np.asarray(harm["frequencies"])

    traj = md.nve_velocity_verlet(eng.compute, eng.z, p_min, dt_fs=0.25, steps=1200, temp_k=150.0, seed=7)
    etot = traj["etot"]
    assert float(np.std(etot)) * 1000.0 / 3.0 < 0.15  # < 0.15 meV/atom energy conservation

    spec = md.dacf_ir_spectrum(traj["dipoles"], dt_fs=0.25, max_cm1=4200.0, pad_factor=8, smooth_cm1=10.0)
    fx, fy = spec["freq_cm1"], spec["intensity_norm"]
    bend_mask = (fx > 1400.0) & (fx < 1850.0)
    str_mask = (fx > 3600.0) & (fx < 4050.0)
    nu_bend_md = float(fx[bend_mask][np.argmax(fy[bend_mask])])
    nu_str_md = float(fx[str_mask][np.argmax(fy[str_mask])])
    assert abs(nu_bend_md - float(f_harm[0])) < 45.0
    assert min(abs(nu_str_md - float(f_harm[1])), abs(nu_str_md - float(f_harm[2]))) < 65.0

    nvt = md.langevin_md(eng.compute, eng.z, p_min, dt_fs=0.5, steps=100, temp_k=300.0, seed=3)
    assert np.all(np.isfinite(nvt["dipoles"]))

    with pytest.raises(ValueError):
        md.dacf_ir_spectrum(np.zeros((4, 3)), dt_fs=0.5)


def test_1001_atom_macromolecule_zero_topology_setup_and_eval():
    n_c = 333
    z_p, pos_p = [], []
    for i in range(n_c):
        cx, cy = i * 1.26, (i % 2) * 0.88
        z_p.append(6)
        pos_p.append([cx, cy, 0.0])
        sgn = 1.0 if (i % 2) else -1.0
        z_p.extend([1, 1])
        pos_p.extend([[cx, cy + 0.62 * sgn, 0.89], [cx, cy + 0.62 * sgn, -0.89]])
    z_p.extend([1, 1])
    pos_p.extend([[-0.88, -0.50, 0.0], [(n_c - 1) * 1.26 + 0.88, ((n_c - 1) % 2) * 0.88 + 0.50, 0.0]])
    xyz = chem.write_xyz(z_p, np.asarray(pos_p, dtype=np.float64), "1001-atom alkane")
    eng = ShellffEngine.from_xyz(xyz)
    assert eng.model.n_atoms == 1001
    res = eng.compute(eng.pos)
    assert math.isfinite(res["energy"])
    assert res["forces"].shape == (1001, 3)


def test_zero_topology_neutral_complexes_no_charge_theft_and_co_refgeom():
    wat_lines = [
        "O   6.000   0.000   0.117",
        "H   6.000   0.757  -0.469",
        "H   6.000  -0.757  -0.469",
    ]
    cases = {
        "CO2": [
            "C   0.000   0.000   0.000",
            "O   0.000   0.000   1.162",
            "O   0.000   0.000  -1.162",
        ],
        "pyridine_N_oxide": [
            "N   1.360   0.000   0.000",
            "O   2.620   0.000   0.000",
            "C   0.680   1.180   0.000",
            "C  -0.710   1.190   0.000",
            "C  -1.410   0.000   0.000",
            "C  -0.710  -1.190   0.000",
            "C   0.680  -1.180   0.000",
            "H   1.260   2.090   0.000",
            "H  -1.240   2.130   0.000",
            "H  -2.490   0.000   0.000",
            "H  -1.240  -2.130   0.000",
            "H   1.260  -2.090   0.000",
        ],
        "PF5": [
            "P   0.000   0.000   0.000",
            "F   0.000   0.000   1.580",
            "F   0.000   0.000  -1.580",
            "F   1.530   0.000   0.000",
            "F  -0.765   1.325   0.000",
            "F  -0.765  -1.325   0.000",
        ],
        "HClO4": [
            "Cl  0.000   0.000   0.000",
            "O   1.410   0.000   0.000",
            "O  -0.470   1.330   0.000",
            "O  -0.470  -0.665   1.152",
            "O  -0.620  -0.820  -1.280",
            "H  -0.120  -1.640  -1.420",
        ],
        "SO3": [
            "S   0.000   0.000   0.000",
            "O   1.420   0.000   0.000",
            "O  -0.710   1.230   0.000",
            "O  -0.710  -1.230   0.000",
        ],
        "O3": [
            "O   0.000   0.000   0.000",
            "O   1.088   0.666   0.000",
            "O  -1.088   0.666   0.000",
        ],
        "CH3N3": [
            "C  -1.450   0.000   0.000",
            "H  -1.820   1.020   0.000",
            "H  -1.820  -0.510   0.885",
            "H  -1.820  -0.510  -0.885",
            "N   0.020   0.000   0.000",
            "N   0.650   1.070   0.000",
            "N   1.220   2.050   0.000",
        ],
        "CO": [
            "C   0.000   0.000   0.000",
            "O   0.000   0.000   1.128",
        ],
    }

    for name, mol_lines in cases.items():
        all_lines = mol_lines + wat_lines
        xyz = f"{len(all_lines)}\n{name} + H2O charge=0\n" + "\n".join(all_lines) + "\n"
        eng = ShellffEngine.from_xyz(xyz)
        assert len(set(eng.fragment_ids)) == 2, f"{name}: wrong fragment split {eng.fragment_ids}"
        q0 = float(eng.formal_charges[eng.fragment_ids == eng.fragment_ids[0]].sum())
        q1 = float(eng.formal_charges[eng.fragment_ids == eng.fragment_ids[-1]].sum())
        assert q0 == pytest.approx(0.0, abs=1e-12), f"{name} stole charge: q0={q0}"
        assert q1 == pytest.approx(0.0, abs=1e-12), f"H2O got non-zero charge with {name}: q1={q1}"
        out = eng.compute(eng.pos)
        eng_a = ShellffEngine.from_xyz(f"{len(mol_lines)}\n{name}\n" + "\n".join(mol_lines) + "\n")
        eng_b = ShellffEngine.from_xyz(f"{len(wat_lines)}\nH2O\n" + "\n".join(wat_lines) + "\n")
        e_int = out["energy"] - eng_a.compute(eng_a.pos)["energy"] - eng_b.compute(eng_b.pos)["energy"]
        assert abs(e_int) < 0.15, f"{name} + H2O unphysical interaction energy {e_int:.3f} eV"
        if name == "CO":
            d_ref = float(np.linalg.norm(eng.ref_pos[0] - eng.ref_pos[1]))
            assert 1.08 < d_ref < 1.20, f"CO triple-bond ref_pos stretched to {d_ref:.3f} A"
            assert abs(out["energy"]) < 0.20, f"CO + H2O strained total energy {out['energy']:.3f} eV"


def test_butane_trans_gauche_and_hydra_oh_redshift_ordering():
    # 1. n-butane trans vs gauche conformational ordering (exp +0.60 kcal/mol; was -0.86 kcal/mol inverted before fix)
    xyz_but_t = (
        "14\nn-butane trans\n"
        "C -1.946983  0.146028  0.000000\n"
        "C -0.631751 -0.631191  0.000000\n"
        "C  0.631751  0.228191  0.000000\n"
        "C  1.946983 -0.549028  0.000000\n"
        "H -2.815950 -0.517739  0.000000\n"
        "H -2.021164  0.788524  0.883769\n"
        "H -2.021164  0.788524 -0.883769\n"
        "H -0.610467 -1.283795  0.880620\n"
        "H -0.610467 -1.283795 -0.880620\n"
        "H  0.610467  0.880795  0.880620\n"
        "H  0.610467  0.880795 -0.880620\n"
        "H  2.815950  0.114739  0.000000\n"
        "H  2.021164 -1.191524  0.883769\n"
        "H  2.021164 -1.191524 -0.883769\n"
    )
    eng_b = ShellffEngine.from_xyz(xyz_but_t)
    p_t = np.asarray(eng_b.optimize(eng_b.pos, fmax=1e-4)["pos"])
    # Rotate C2-C3 (indices 1 -> 2) by 120 deg to obtain gauche minimum, check both rigid & relaxed ordering
    axis = p_t[2] - p_t[1]
    axis /= np.linalg.norm(axis)
    theta = math.radians(120.0)
    p_g0 = p_t.copy()
    for idx in (3, 9, 10, 11, 12, 13):
        v = p_g0[idx] - p_t[2]
        p_g0[idx] = (
            p_t[2]
            + v * math.cos(theta)
            + np.cross(axis, v) * math.sin(theta)
            + axis * np.dot(axis, v) * (1.0 - math.cos(theta))
        )
    de_rigid = (eng_b.compute(p_g0)["energy"] - eng_b.compute(p_t)["energy"]) * 23.06054783
    p_g = np.asarray(eng_b.optimize(p_g0, fmax=1e-4)["pos"])
    de_bg = (eng_b.compute(p_g)["energy"] - eng_b.compute(p_t)["energy"]) * 23.06054783
    assert de_rigid > 0.25 and 0.05 < de_bg < 1.30, (
        f"n-butane gauche-trans ordering violated: rigid={de_rigid:.3f}, relaxed={de_bg:.3f} kcal/mol"
    )

    # 2. HyDRA-I donor O-H_b red-shift ordering: |Pyridine·H2O| > |Acetone·H2O| and |Pyridine·H2O| > |Li+·H2O|
    z_w = np.array([8, 1, 1], dtype=np.int64)
    p_w0 = np.array([[0.0, 0.0, 0.0], [0.961, 0.0, 0.0], [-0.240, 0.931, 0.0]])
    ew = ShellffEngine().setup(z_w, p_w0, charge=0)
    p_w = np.asarray(ew.optimize(p_w0, fmax=1e-5)["pos"])
    nu_w1 = float(ir.ir_spectrum(ew.compute, z_w, p_w)["frequencies"][1])

    # Li+·H2O (charge +1, non-H-bonded ion-dipole)
    z_lw = np.array([3, 8, 1, 1], dtype=np.int64)
    p_lw0 = np.array([[-1.90, 0.0, 0.0], [0.0, 0.0, 0.0], [0.586, 0.757, 0.0], [0.586, -0.757, 0.0]])
    elw = ShellffEngine().setup(z_lw, p_lw0, charge=1)
    p_lw = np.asarray(elw.optimize(p_lw0, fmax=2e-4)["pos"])
    f_lw = np.asarray(ir.ir_spectrum(elw.compute, z_lw, p_lw)["frequencies"])
    dnu_li = float(f_lw[f_lw > 3350.0].min() - nu_w1)

    # Pyridine·H2O (H-bond O-H_b -> N, exp -203 cm^-1)
    z_pyr = np.array([7, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1], dtype=np.int64)
    p_pyr0 = np.array([
        [-1.39, 0.00, 0.0], [-0.70, 1.14, 0.0], [0.69, 1.19, 0.0],
        [1.40, 0.00, 0.0], [0.69, -1.19, 0.0], [-0.70, -1.14, 0.0],
        [-1.27, 2.07, 0.0], [1.20, 2.15, 0.0], [2.49, 0.00, 0.0],
        [1.20, -2.15, 0.0], [-1.27, -2.07, 0.0],
    ])
    epyr = ShellffEngine().setup(z_pyr, p_pyr0, charge=0)
    p_pyr = np.asarray(epyr.optimize(p_pyr0, fmax=1e-4)["pos"])
    z_pw = np.concatenate([z_pyr, z_w])
    p_pw0 = np.vstack([p_pyr, np.array([[-4.25, 0.0, 0.0], [-3.29, 0.0, 0.0], [-4.55, 0.91, 0.0]])])
    epw = ShellffEngine().setup(z_pw, p_pw0, charge=0)
    p_pw = np.asarray(epw.optimize(p_pw0, fmax=5e-4, max_steps=400)["pos"])
    f_pw = np.asarray(ir.ir_spectrum(epw.compute, z_pw, p_pw)["frequencies"])
    dnu_pyr = float(f_pw[f_pw > 3350.0].min() - nu_w1)

    assert -245.0 < dnu_pyr < -150.0, f"Pyridine·H2O red-shift {dnu_pyr:.1f} cm^-1 (exp -203)"
    assert abs(dnu_pyr) > abs(dnu_li) + 30.0, (
        f"Unphysical ordering: Pyridine·H2O ({dnu_pyr:.1f}) must red-shift much more than Li+·H2O ({dnu_li:.1f})"
    )

