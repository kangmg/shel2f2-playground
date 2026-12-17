"""Tests for the two-tier intramolecular reference-geometry resolver (``refgeom.py``)."""
from __future__ import annotations

import math

import numpy as np
import pytest

msp_core = pytest.importorskip("msp_core")

from microsolvation_playground import refgeom  # noqa: E402
from microsolvation_playground.engines import get_engine  # noqa: E402
from microsolvation_playground.engines.shellff import prepare_topology  # noqa: E402


def _angle_deg(p: np.ndarray, i: int, j: int, k: int) -> float:
    u = p[i] - p[j]
    v = p[k] - p[j]
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def test_distorted_water_and_permuted_atom_order():
    # Severely distorted water (r_OH = 1.14 A, 1.09 A; angle = 92 deg) in non-standard [H, O, H] order
    z = np.array([1, 8, 1], dtype=np.int64)
    th = math.radians(92.0)
    pos = np.array([
        [1.14, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.09 * math.cos(th), 1.09 * math.sin(th), 0.0],
    ])
    frag, fc = prepare_topology(z, pos, charge=0)
    ref = refgeom.resolve_reference_positions(z, pos, frag, fc)
    r1 = float(np.linalg.norm(ref[0] - ref[1]))
    r2 = float(np.linalg.norm(ref[2] - ref[1]))
    ang = _angle_deg(ref, 0, 1, 2)
    assert r1 == pytest.approx(0.961441, abs=1e-4)
    assert r2 == pytest.approx(0.961441, abs=1e-4)
    assert abs(r1 - r2) < 1e-7
    assert ang == pytest.approx(104.95, abs=0.2)

    # Full ShellffEngine optimisation converges to the resolved OrbMol equilibrium
    eng = get_engine("shellff").setup(z, pos)
    opt = eng.optimize(pos, fmax=1e-4, max_steps=300)
    assert opt["converged"]
    p_opt = np.asarray(opt["pos"])
    assert np.linalg.norm(p_opt[0] - p_opt[1]) == pytest.approx(0.961441, abs=2e-3)
    assert _angle_deg(p_opt, 0, 1, 2) == pytest.approx(104.95, abs=0.5)


def test_distorted_permuted_acetone_and_acetate_anion():
    # Shuffled acetone with stretched C=O (1.33 A) and pyramidalised carbonyl carbon
    z_ace = np.array([8, 6, 6, 6, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    pos_ace = np.array([
        [0.00, 0.00, 1.51],   # O (stretched from C0 at z=0.18)
        [0.00, 0.00, 0.18],   # C(=O) (pyramidalised)
        [0.18, 1.33, -0.62],  # CH3
        [0.18, -1.33, -0.62], # CH3
        [0.18, 2.19, 0.05], [1.06, 1.36, -1.27], [-0.70, 1.36, -1.27],
        [0.18, -2.19, 0.05], [1.06, -1.36, -1.27], [-0.70, -1.36, -1.27],
    ])
    perm = np.array([5, 2, 0, 8, 1, 3, 9, 4, 6, 7])
    z_p, pos_p = z_ace[perm], pos_ace[perm]
    inv = np.argsort(perm)

    frag, fc = prepare_topology(z_p, pos_p, charge=0)
    ref = refgeom.resolve_reference_positions(z_p, pos_p, frag, fc)
    ref_orig = ref[inv]
    r_co = float(np.linalg.norm(ref_orig[0] - ref_orig[1]))
    assert r_co == pytest.approx(1.2074, abs=3e-3)

    # Asymmetric distorted acetate anion (C-O = 1.19 A vs 1.34 A) resolves to symmetric resonance C-O
    z_act = np.array([6, 6, 8, 8, 1, 1, 1], dtype=np.int64)
    pos_act = np.array([
        [0.0, 0.0, 0.0],
        [1.56, 0.0, 0.0],
        [2.14, 1.03, 0.0],   # ~1.19 A
        [2.24, -1.16, 0.0],  # ~1.34 A
        [-0.37, 1.02, 0.0],
        [-0.37, -0.51, 0.89],
        [-0.37, -0.51, -0.89],
    ])
    frag_a, fc_a = prepare_topology(z_act, pos_act, charge=-1)
    ref_a = refgeom.resolve_reference_positions(z_act, pos_act, frag_a, fc_a)
    d_co1 = float(np.linalg.norm(ref_a[1] - ref_a[2]))
    d_co2 = float(np.linalg.norm(ref_a[1] - ref_a[3]))
    assert abs(d_co1 - d_co2) < 1e-3
    assert 1.24 < d_co1 < 1.27


def test_chiral_enantiomers_preserve_handedness():
    # Pull alanine_zwitterion from DB, distort it, and test both L and mirror-reflected D enantiomers
    db = refgeom._load_db()
    ala = next(t for bucket in db["buckets"].values() for t in bucket if "alanine" in t.key)
    z = ala.z.copy()
    pos_l = ala.coords.copy()
    rng = np.random.default_rng(42)
    pos_l_dist = pos_l + rng.normal(scale=0.04, size=pos_l.shape)
    pos_d_dist = pos_l_dist.copy()
    pos_d_dist[:, 0] *= -1.0  # improper reflection -> opposite enantiomer

    # Find chiral CA atom (bonded to C_coo, C_beta, N, H -> degree 4 carbon with 3 heavy neighbours)
    ca = next(
        i for i in range(len(z))
        if int(z[i]) == 6 and len(ala.adj[i]) == 4 and sum(int(z[nb]) > 1 for nb in ala.adj[i]) == 3
    )
    nbs = ala.adj[ca]

    def signed_vol(p):
        v1, v2, v3 = p[nbs[0]] - p[ca], p[nbs[1]] - p[ca], p[nbs[2]] - p[ca]
        return float(np.dot(np.cross(v1, v2), v3))

    frag_l, fc_l = prepare_topology(z, pos_l_dist, charge=0)
    ref_l = refgeom.resolve_reference_positions(z, pos_l_dist, frag_l, fc_l)
    frag_d, fc_d = prepare_topology(z, pos_d_dist, charge=0)
    ref_d = refgeom.resolve_reference_positions(z, pos_d_dist, frag_d, fc_d)

    assert signed_vol(ref_l) * signed_vol(pos_l_dist) > 0.0
    assert signed_vol(ref_d) * signed_vol(pos_d_dist) > 0.0
    assert signed_vol(ref_l) * signed_vol(ref_d) < 0.0


def test_unseen_molecule_tier2_idealisation_preserves_conformer():
    # 2-fluoroethanol (F-CH2-CH2-OH, gauche F-C-C-O ~ 65 deg): NOT in the 194-molecule catalog
    # Start with distorted bond lengths: C-F = 1.49 A, C-C = 1.62 A, C-O = 1.52 A, O-H = 1.11 A
    z = np.array([9, 6, 6, 8, 1, 1, 1, 1, 1], dtype=np.int64)
    pos = np.array([
        [1.49, 0.00, 0.00],    # 0: F
        [0.00, 0.00, 0.00],    # 1: C1
        [-0.54, 1.53, 0.00],   # 2: C2 (r_CC ~ 1.623 A)
        [0.05, 2.18, 1.23],    # 3: O  (gauche to F, r_CO ~ 1.49 A)
        [-0.35, 3.19, 1.44],   # 4: HO (r_OH ~ 1.11 A)
        [-0.38, -0.54, 0.89],  # 5: H(C1)
        [-0.38, -0.54, -0.89], # 6: H(C1)
        [-1.63, 1.54, 0.05],   # 7: H(C2)
        [-0.22, 2.08, -0.89],  # 8: H(C2)
    ])
    assert refgeom._match_catalog(z, pos, refgeom.shellff_bonds(z, pos), 0) is None

    frag, fc = prepare_topology(z, pos, charge=0)
    ref = refgeom.resolve_reference_positions(z, pos, frag, fc)
    expected_cf = refgeom._load_db()["r0_by_bond_type"]["C3-Fc"]
    assert np.linalg.norm(ref[0] - ref[1]) == pytest.approx(expected_cf, abs=0.015)  # C-F
    assert np.linalg.norm(ref[1] - ref[2]) == pytest.approx(1.52, abs=0.03)  # C-C
    assert np.linalg.norm(ref[2] - ref[3]) == pytest.approx(1.42, abs=0.03)  # C-O
    assert np.linalg.norm(ref[3] - ref[4]) == pytest.approx(0.963, abs=0.015)  # O-H

    # Gauche F-C-C-O conformer preserved
    phi_in = refgeom._dihedral_val_grad(pos, 0, 1, 2, 3)[0]
    phi_out = refgeom._dihedral_val_grad(ref, 0, 1, 2, 3)[0]
    dphi = abs(math.degrees(math.atan2(math.sin(phi_out - phi_in), math.cos(phi_out - phi_in))))
    assert dphi < 12.0


def test_multifragment_cluster_and_explicit_ref_pos_passthrough():
    # Na+ + 2 distorted waters: fragments separated by 60 A in ref_pos, each water idealised
    z = np.array([11, 8, 1, 1, 8, 1, 1], dtype=np.int64)
    pos = np.array([
        [0.0, 0.0, 0.0],
        [2.35, 0.0, 0.0], [2.95, 0.88, 0.0], [2.95, -0.88, 0.0],
        [-2.35, 0.0, 0.0], [-2.95, 0.0, 0.86], [-2.95, 0.0, -0.86],
    ])
    eng = get_engine("shellff").setup(z, pos, charge=1)
    assert np.linalg.norm(eng.ref_pos[1] - eng.ref_pos[2]) == pytest.approx(0.961441, abs=1e-4)
    assert np.linalg.norm(eng.ref_pos[4] - eng.ref_pos[5]) == pytest.approx(0.961441, abs=1e-4)
    assert np.linalg.norm(eng.ref_pos[1] - eng.ref_pos[4]) > 40.0

    # Explicit ref_pos is preserved verbatim
    custom_ref = pos.copy()
    custom_ref[4:] += np.array([-50.0, 0.0, 0.0])
    eng2 = get_engine("shellff").setup(z, pos, charge=1, ref_pos=custom_ref)
    np.testing.assert_allclose(eng2.ref_pos, custom_ref, atol=1e-12)


def test_anti_dichloroethane_conformer_preserved_in_optimize_ir_and_microsolvate():
    from microsolvation_playground import ir, tasks

    # Centrosymmetric anti-1,2-dichloroethane (Cl-C-C-Cl = 180 deg) with deliberately stretched bonds;
    # catalog template is gauche (-68.8 deg), so Tier 1 must transfer OrbMol bond/angle equilibria
    # without snapping the user's anti conformer to gauche.
    z = np.array([17, 6, 6, 17, 1, 1, 1, 1], dtype=np.int64)
    pos_anti = np.array([
        [1.72, -1.42, 0.00],
        [0.58, 0.05, 0.00],
        [-0.58, -0.05, 0.00],
        [-1.72, 1.42, 0.00],
        [0.93, 0.59, 0.90],
        [0.93, 0.59, -0.90],
        [-0.93, -0.59, 0.90],
        [-0.93, -0.59, -0.90],
    ])
    frag, fc = prepare_topology(z, pos_anti, charge=0)
    ref = refgeom.resolve_reference_positions(z, pos_anti, frag, fc)
    phi_ref = abs(math.degrees(refgeom._dihedral_val_grad(ref, 0, 1, 2, 3)[0]))
    assert phi_ref == pytest.approx(180.0, abs=1e-3)
    assert np.linalg.norm(ref[0] - ref[1]) == pytest.approx(1.787, abs=0.015)

    eng = get_engine("shellff").setup(z, pos_anti)
    opt = eng.optimize(pos_anti, fmax=1e-5, max_steps=400)
    p_opt = np.asarray(opt["pos"])
    phi_opt = abs(math.degrees(refgeom._dihedral_val_grad(p_opt, 0, 1, 2, 3)[0]))
    assert phi_opt == pytest.approx(180.0, abs=0.1)
    dip_d = float(np.linalg.norm(eng.compute(p_opt)["dipole"]) * 4.80320471)
    assert dip_d < 1e-3  # C2h inversion centre -> zero permanent dipole
    spec_ir = ir.ir_spectrum(eng.compute, z, p_opt)
    # Half of the 18 modes of C2h anti-DCE are Raman-only gerade (IR-dark < 0.05 km/mol)
    n_dark = sum(x < 0.05 for x in spec_ir["intensity_km_mol"])
    assert n_dark >= 8

    # Microsolvate must also keep the anti conformer of the solute rather than snapping to gauche
    syms = ["Cl", "C", "C", "Cl", "H", "H", "H", "H"]
    xyz = "8\nanti-dce\n" + "\n".join(f"{s} {r[0]} {r[1]} {r[2]}" for s, r in zip(syms, pos_anti))
    ms = tasks.microsolvate(
        {"structure": {"format": "xyz", "text": xyz},
         "params": {"solvent": "water", "n_solvent": 1, "beam": 2, "n_out": 1}},
        lambda *_: None,
    )
    c_pos = np.asarray(ms["clusters"][0]["pos"], dtype=np.float64)
    phi_clu = abs(math.degrees(refgeom._dihedral_val_grad(c_pos[:8], 0, 1, 2, 3)[0]))
    assert phi_clu > 155.0


def test_tier2_strained_four_membered_ring_cyclobutanone_and_new_b3_p3_hx_templates():
    # Unseen 4-membered ring ketone: cyclobutanone (C4H6O) with stretched C=O (1.33 A) and pyramidal Cco
    z_cb = np.array([8, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    pos_cb = np.array([
        [0.00, 2.38, 0.22],   # 0: O (stretched & out-of-plane)
        [0.00, 1.05, 0.08],   # 1: C(=O)
        [1.10, 0.00, 0.00],   # 2: C2
        [0.00, -1.08, -0.05], # 3: C3
        [-1.10, 0.00, 0.00],  # 4: C4
        [1.74, 0.04, 0.89], [1.74, 0.04, -0.89],
        [0.00, -1.72, 0.84], [0.00, -1.72, -0.94],
        [-1.74, 0.04, 0.89], [-1.74, 0.04, -0.89],
    ])
    assert refgeom._match_catalog(z_cb, pos_cb, refgeom.shellff_bonds(z_cb, pos_cb), 0) is None
    frag_cb, fc_cb = prepare_topology(z_cb, pos_cb, charge=0)
    ref_cb = refgeom.resolve_reference_positions(z_cb, pos_cb, frag_cb, fc_cb)
    assert np.linalg.norm(ref_cb[0] - ref_cb[1]) == pytest.approx(1.205, abs=0.025)
    assert 84.0 < _angle_deg(ref_cb, 2, 1, 4) < 96.0
    assert 84.0 < _angle_deg(ref_cb, 1, 2, 3) < 96.0

    # Newly added Tier-1 templates: BF3 (D3h), PH3 (C3v), HCl
    z_bf3 = np.array([9, 5, 9, 9], dtype=np.int64)
    pos_bf3 = np.array([[1.42, 0.0, 0.15], [0.0, 0.0, 0.25], [-0.70, 1.22, -0.10], [-0.71, -1.20, -0.05]])
    f_b, q_b = prepare_topology(z_bf3, pos_bf3, charge=0)
    ref_b = refgeom.resolve_reference_positions(z_bf3, pos_bf3, f_b, q_b)
    for idx in (0, 2, 3):
        assert np.linalg.norm(ref_b[idx] - ref_b[1]) == pytest.approx(1.316, abs=0.005)
    assert _angle_deg(ref_b, 0, 1, 2) == pytest.approx(120.0, abs=0.05)

    z_hcl = np.array([1, 17], dtype=np.int64)
    pos_hcl = np.array([[0.0, 0.0, 0.0], [1.45, 0.0, 0.0]])
    f_h, q_h = prepare_topology(z_hcl, pos_hcl, charge=0)
    ref_h = refgeom.resolve_reference_positions(z_hcl, pos_hcl, f_h, q_h)
    assert np.linalg.norm(ref_h[0] - ref_h[1]) == pytest.approx(1.284, abs=0.01)
