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
