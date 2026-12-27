"""Tests for ShellFF Solid & Solid-Liquid Interface Overlay (`shellff-solid-overlay-1`)
and the on-the-fly `shellff.solid_fit` fitter."""
from __future__ import annotations

import json
import numpy as np
import pytest

from shellff import (
    ShellffCalculator,
    ShellffEngine,
    SolidFrame,
    build_interface_overlay_template,
    fit_solid_overlay,
)


def _mgo_water_overlay(a_mgo=1280.0, rho_mgo=0.30, c6_oo=20.0, lam_sw=3.5, c1_eam=-0.8) -> dict:
    return {
        "format": "shellff-solid-overlay",
        "format_version": 1,
        "name": "mgo_water_test",
        "solid_types": {
            "Mg_s": {
                "z": 12, "q_formal": 2.0, "ct_class": 1, "bond_free": True,
                "slater_a": 1.85, "eta_extra": 0.15, "alpha": 0.48,
                "rep_k": 0.0, "c6": 0.0, "sqrt_q": 1.0, "ct_c": 0.16, "chi": -0.30,
            },
            "O_s": {
                "z": 8, "q_formal": -2.0, "ct_class": -1, "bond_free": True,
                "slater_a": 1.45, "eta_extra": 0.12, "alpha": 10.5,
                "rep_k": 0.0, "c6": 0.0, "sqrt_q": 1.5, "ct_c": 0.20, "chi": 0.30,
            },
        },
        "element_map": {"12": "Mg_s", "8": "O_s"},
        "pair_overrides": [
            {
                "types": ["Mg_s", "O_s"],
                "a_ev": a_mgo, "rho_ang": rho_mgo, "c6_ev_a6": 6.0, "r0_damp_ang": 1.5,
                "morse_d_ev": 0.25, "morse_beta_inv_ang": 1.7, "morse_r0_ang": 2.12,
                "r_on_ang": 4.2, "r_cut_ang": 6.0,
            },
            {
                "types": ["O_s", "O_s"],
                "a_ev": 900.0, "rho_ang": 0.22, "c6_ev_a6": c6_oo, "r0_damp_ang": 1.8,
                "r_on_ang": 4.2, "r_cut_ang": 6.0,
            },
            {
                "types": ["Mg_s", "Ow"],
                "a_ev": 850.0, "rho_ang": 0.29, "c6_ev_a6": 8.0, "r0_damp_ang": 1.6,
                "r_on_ang": 4.2, "r_cut_ang": 6.0,
            },
        ],
        "three_body": [
            {
                "center": "Mg_s", "nbr1": "O_s", "nbr2": "O_s",
                "lambda_ev": lam_sw, "cos0": 0.0,
                "gamma1_ang": 1.1, "rcut1_ang": 3.0, "gamma2_ang": 1.1, "rcut2_ang": 3.0,
            }
        ],
        "eam": {
            "embeddings": {
                "Mg_s": {"c1_ev": c1_eam, "c2_ev": 0.12, "c3_ev": 0.04, "eps": 1.0e-4},
            },
            "densities": [
                {"types": ["Mg_s", "O_s"], "weight": 0.5, "gamma_ang": 1.2, "rcut_ang": 3.2},
            ],
        },
    }


def _rocksalt_mgo_cell(a: float = 4.21):
    z = np.array([12, 12, 12, 12, 8, 8, 8, 8], dtype=np.int64)
    frac = np.array([
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5],
    ], dtype=np.float64)
    cell = np.eye(3, dtype=np.float64) * a
    return z, frac @ cell, cell


def test_zero_regression_on_molecular_water_dimer():
    """Built-in molecular energies/forces/charges must be bit-identical with or without an
    unrelated solid overlay attached."""
    z = np.array([8, 1, 1, 8, 1, 1], dtype=np.int64)
    pos = np.array([
        [0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0],
        [0.0, 0.0, 2.91], [0.757, 0.0, 3.49], [-0.757, 0.0, 3.49],
    ], dtype=np.float64)
    base = ShellffEngine().setup(z, pos, charge=0).compute(pos)
    # Attach MgO overlay with explicit None (molecular) types -> must be bit-identical!
    ov = _mgo_water_overlay()
    with_ov = ShellffEngine(overlay=ov).setup(z, pos, charge=0, atom_solid_types=[None] * 6).compute(pos)
    assert with_ov["energy"] == base["energy"]
    assert np.array_equal(with_ov["forces"], base["forces"])
    assert np.array_equal(with_ov["charges"], base["charges"])


def test_ase_calculator_solid_plus_water_interface_and_spme_parity():
    ase = pytest.importorskip("ase")
    z_mgo, p_mgo, cell = _rocksalt_mgo_cell(4.25)
    cell_if = cell.copy()
    cell_if[2, 2] = 10.0
    z_w = np.array([8, 1, 1], dtype=np.int64)
    p_w = np.array([[0.2, 0.2, 4.35], [0.96, 0.2, 4.92], [-0.56, 0.2, 4.92]], dtype=np.float64)
    z = np.concatenate([z_mgo, z_w])
    pos = np.vstack([p_mgo, p_w])
    types = ["Mg_s"] * 4 + ["O_s"] * 4 + [""] * 3

    atoms = ase.Atoms(numbers=z, positions=pos, cell=cell_if, pbc=True)
    atoms.arrays["shellff_type"] = np.array(types, dtype=object)

    ov = _mgo_water_overlay()
    atoms.calc = ShellffCalculator(overlay=ov, pbc_method="direct", pcg_tol=1e-11)
    e_dir = atoms.get_potential_energy()
    f_dir = atoms.get_forces()
    s_dir = atoms.get_stress()
    q_dir = atoms.get_charges()
    assert np.isfinite(e_dir)
    assert abs(float(q_dir.sum())) < 1e-9
    assert s_dir.shape == (6,) and np.all(np.isfinite(s_dir))

    # SPME matches Direct Ewald on solid+water interface
    atoms.calc = ShellffCalculator(overlay=ov, pbc_method="spme", spme_grid_spacing=0.35, pcg_tol=1e-11)
    e_spme = atoms.get_potential_energy()
    f_spme = atoms.get_forces()
    assert abs(e_spme - e_dir) < 1e-3
    assert float(np.max(np.abs(f_spme - f_dir))) < 5e-3


def test_on_the_fly_solid_fitter_recovers_truth_and_exact_rust_parity():
    """Generate synthetic ground-truth periodic MgO + MgO/H2O frames from a known overlay,
    perturb all overlay parameters strongly, and verify `fit_solid_overlay` recovers energy,
    forces, stress, and exact (<1e-11) Rust parity in seconds."""
    truth_ov = _mgo_water_overlay(a_mgo=1420.0, rho_mgo=0.292, c6_oo=28.0, lam_sw=4.2, c1_eam=-1.15)
    rng = np.random.default_rng(20261224)

    frames: list[SolidFrame] = []
    # 12 strained & rattled MgO crystal frames
    for scale in (0.94, 0.97, 1.00, 1.03, 1.07, 1.12):
        for rep in range(2):
            z, pos, cell = _rocksalt_mgo_cell(4.21 * scale)
            if rep == 1:
                cell = cell @ (np.eye(3) + rng.normal(0.0, 0.015, size=(3, 3)))
            pos = pos + rng.normal(0.0, 0.06, size=pos.shape)
            eng = ShellffEngine(overlay=truth_ov).setup(z, pos, charge=0, cell=cell)
            r = eng.compute(pos, cell=cell, pbc_method="direct", pcg_tol=1e-11)
            frames.append(SolidFrame(
                z=z, pos=pos, cell=cell,
                energy=r["energy"] + 123.45,  # arbitrary constant DFT offset!
                forces=r["forces"], stress=r["stress"], charges=r["charges"],
            ))

    # 6 MgO + H2O interface frames (tests solid-solvent cross-term `Mg_s-Ow`!)
    for dz in (4.15, 4.35, 4.65, 5.05, 5.60, 6.40):
        z_mgo, p_mgo, cell = _rocksalt_mgo_cell(4.21)
        cell_if = cell.copy()
        cell_if[2, 2] = 9.8
        z_w = np.array([8, 1, 1], dtype=np.int64)
        p_w = np.array([[0.15, 0.10, dz], [0.91, 0.12, dz + 0.58], [-0.61, 0.08, dz + 0.59]])
        z = np.concatenate([z_mgo, z_w])
        pos = np.vstack([p_mgo + rng.normal(0.0, 0.03, size=p_mgo.shape), p_w])
        ast = ["Mg_s"] * 4 + ["O_s"] * 4 + [None, None, None]
        eng = ShellffEngine(overlay=truth_ov).setup(z, pos, charge=0, cell=cell_if, atom_solid_types=ast)
        r = eng.compute(pos, cell=cell_if, pbc_method="direct", pcg_tol=1e-11)
        frames.append(SolidFrame(
            z=z, pos=pos, cell=cell_if,
            energy=r["energy"] - 87.65,  # different stoichiometry offset!
            forces=r["forces"], stress=r["stress"], charges=r["charges"],
            atom_solid_types=ast,
        ))

    # Strongly perturbed initial guess
    init_ov = _mgo_water_overlay(a_mgo=800.0, rho_mgo=0.34, c6_oo=5.0, lam_sw=1.0, c1_eam=-0.2)
    init_ov["pair_overrides"][2]["a_ev"] = 450.0  # Mg_s-Ow perturbed

    res = fit_solid_overlay(
        frames,
        init_ov,
        fit_electrostatics=False,
        fit_morse=True,
        fit_c6=True,
        max_iter=200,
        reg_weight=1e-8,
        verbose=False,
    )
    assert res["rust_parity_max_energy_err"] < 1e-10
    assert res["rust_parity_max_force_err"] < 1e-10
    assert res["metrics_after"]["energy_mae_ev_per_atom"] < 1e-3
    assert res["metrics_after"]["force_mae_ev_per_ang"] < 5e-3
    assert res["metrics_after"]["stress_mae_gpa"] < 0.15
    assert res["metrics_after"]["force_mae_ev_per_ang"] < 0.01 * res["metrics_before"]["force_mae_ev_per_ang"]
    # Serialized JSON roundtrips cleanly through Rust
    parsed = json.loads(res["overlay_json"])
    assert parsed["format"] == "shellff-solid-overlay"


def test_slab_dipole_correction_and_spme_parity_on_asymmetric_interface():
    ase = pytest.importorskip("ase")
    z_mgo, p_mgo, cell = _rocksalt_mgo_cell(4.21)
    cell_if = cell.copy()
    cell_if[2, 2] = 14.0
    p_mgo_s = p_mgo + np.array([0.0, 0.0, 2.0])
    z_w = np.array([8, 1, 1], dtype=np.int64)
    p_w = np.array([[0.15, 0.10, 6.45], [0.91, 0.12, 7.03], [-0.61, 0.08, 7.04]], dtype=np.float64)
    z = np.concatenate([z_mgo, z_w])
    pos = np.vstack([p_mgo_s, p_w])
    types = ["Mg_s"] * 4 + ["O_s"] * 4 + ["_"] * 3

    atoms = ase.Atoms(numbers=z, positions=pos, cell=cell_if, pbc=True)
    atoms.arrays["shellff_type"] = np.array(types, dtype=str)
    ov = _mgo_water_overlay()

    atoms.calc = ShellffCalculator(overlay=ov, pbc_method="direct", slab_axis="z", pcg_tol=1e-11)
    e_z = atoms.get_potential_energy()
    f_z = atoms.get_forces().copy()

    atoms.calc = ShellffCalculator(overlay=ov, pbc_method="direct", slab_axis=2, pcg_tol=1e-11)
    assert abs(atoms.get_potential_energy() - e_z) < 1e-12
    assert float(np.max(np.abs(atoms.get_forces() - f_z))) < 1e-12

    atoms.calc = ShellffCalculator(overlay=ov, pbc_method="direct", slab_axis=None, pcg_tol=1e-11)
    assert abs(atoms.get_potential_energy() - e_z) > 1e-4

    # SPME with slab_axis="z" matches Direct Ewald with slab_axis="z"
    atoms.calc = ShellffCalculator(
        overlay=ov, pbc_method="spme", spme_grid_spacing=0.35, slab_axis="z", pcg_tol=1e-11,
    )
    assert abs(atoms.get_potential_energy() - e_z) < 1e-3
    assert float(np.max(np.abs(atoms.get_forces() - f_z))) < 5e-3

    # Finite-difference force check on adsorbed water oxygen
    h = 1e-5
    atoms.calc = ShellffCalculator(overlay=ov, pbc_method="direct", slab_axis="z", pcg_tol=1e-11)
    for ax in range(3):
        p_plus = pos.copy(); p_plus[8, ax] += h
        p_minus = pos.copy(); p_minus[8, ax] -= h
        atoms.set_positions(p_plus); ep = atoms.get_potential_energy()
        atoms.set_positions(p_minus); em = atoms.get_potential_energy()
        assert abs(f_z[8, ax] + (ep - em) / (2.0 * h)) < 1e-5

    # Edge cases: invalid slab_axis or non-periodic slab_axis must fail cleanly
    eng = ShellffEngine(overlay=ov).setup(z, pos, charge=0, cell=cell_if, atom_solid_types=types)
    with pytest.raises(ValueError):
        eng.compute(pos, cell=cell_if, slab_axis=3)
    with pytest.raises(ValueError):
        eng.compute(pos, cell=cell_if, slab_axis="w")
    eng_0d = ShellffEngine(overlay=ov).setup(z, pos, charge=0, cell=None, atom_solid_types=types)
    with pytest.raises(ValueError):
        eng_0d.compute(pos, slab_axis="z")


def test_metallic_conductor_image_charge_and_high_acc_interface_template_fit():
    """Verify ct_class=2 metallic image-charge screening, build_interface_overlay_template
    (Chebyshev radial + Legendre 3-body + directed 2-channel EAM), and exact Rust parity."""
    pt_solid_types = {
        "Pt_s": {
            "z": 78, "q_formal": 0.0, "ct_class": 2, "bond_free": True,
            "slater_a": 1.00, "eta_extra": 0.06, "alpha": 6.0,
            "rep_k": 0.0, "c6": 0.0, "sqrt_q": 2.0, "ct_c": 5.0, "chi": 0.0,
        }
    }
    # 4-atom 2-layer Pt slab + 1 H2O in slab cell
    z_slab = np.array([78, 78, 78, 78], dtype=np.int64)
    p_slab = np.array([
        [0.0, 0.0, 2.30], [2.75, 0.0, 2.30],
        [1.38, 2.38, 0.05], [4.12, 2.38, 0.05],
    ], dtype=np.float64)
    cell_slab = np.array([[5.50, 0.0, 0.0], [0.0, 4.76, 0.0], [0.0, 0.0, 12.0]], dtype=np.float64)
    z_w = np.array([8, 1, 1], dtype=np.int64)

    # Construct a ground-truth overlay exercising Chebyshev radial, Legendre 3-body, and 2-channel EAM
    truth = {
        "format": "shellff-solid-overlay", "format_version": 1, "name": "pt_truth",
        "solid_types": pt_solid_types,
        "pair_overrides": [
            {
                "types": ["Pt_s", "Pt_s"], "a_ev": 1600.0, "rho_ang": 0.31, "c6_ev_a6": 22.0,
                "r0_damp_ang": 1.8, "r_on_ang": 4.2, "r_cut_ang": 5.8,
                "radial_alpha": 2.0, "radial_coeffs_ev": [0.25, -0.14, 0.08, -0.03],
            },
            {
                "types": ["Pt_s", "Ow"], "a_ev": 540.0, "rho_ang": 0.29, "c6_ev_a6": 10.0,
                "r0_damp_ang": 1.6, "r_on_ang": 4.2, "r_cut_ang": 5.8,
                "radial_alpha": 2.0, "radial_coeffs_ev": [-0.18, 0.11, -0.05, 0.02],
            },
            {
                "types": ["Pt_s", "Hw"], "a_ev": 180.0, "rho_ang": 0.25, "c6_ev_a6": 2.0,
                "r0_damp_ang": 1.4, "r_on_ang": 4.2, "r_cut_ang": 5.8,
                "radial_alpha": 2.0, "radial_coeffs_ev": [0.04, -0.02, 0.01, 0.0],
            },
        ],
        "three_body": [
            {
                "center": "Pt_s", "nbr1": "Pt_s", "nbr2": "Ow",
                "lambda_ev": 0.6, "cos0": 0.0, "ang_coeffs_ev": [-0.08, 0.05, -0.02],
                "gamma1_ang": 1.1, "rcut1_ang": 3.4, "gamma2_ang": 1.2, "rcut2_ang": 3.8,
            },
        ],
        "eam": {
            "embeddings": {
                "Pt_s": {
                    "c1_ev": -2.2, "c2_ev": 0.15, "c3_ev": 0.03,
                    "d1_ev": -0.35, "d2_ev": 0.06, "d3_ev": 0.01, "c12_ev": 0.18, "eps": 1e-4,
                }
            },
            "densities": [
                {"types": ["Pt_s", "Pt_s"], "weight": 0.8, "gamma_ang": 1.3, "rcut_ang": 3.6, "channel": 0, "directed": False},
                {"types": ["Pt_s", "Ow"], "weight": 0.7, "gamma_ang": 1.2, "rcut_ang": 3.6, "channel": 1, "directed": True},
            ],
        },
    }

    rng = np.random.default_rng(123)
    frames: list[SolidFrame] = []
    # Clean slab + isolated H2O + 8 interface frames
    eng_s = ShellffEngine(overlay=truth).setup(z_slab, p_slab, cell=cell_slab, atom_solid_types=["Pt_s"] * 4)
    rs = eng_s.compute(p_slab, cell=cell_slab, pbc_method="direct", slab_axis=2, pcg_tol=1e-11)
    frames.append(SolidFrame(
        z=z_slab, pos=p_slab, cell=cell_slab, energy=rs["energy"] + 40.0,
        forces=rs["forces"], stress=rs["stress"], atom_solid_types=["Pt_s"] * 4, slab_axis=2,
    ))
    p_w0 = np.array([[0.0, 0.0, 5.0], [0.76, 0.0, 5.58], [-0.76, 0.0, 5.58]], dtype=np.float64)
    eng_w = ShellffEngine(overlay=truth).setup(z_w, p_w0, cell=cell_slab, atom_solid_types=[None] * 3)
    rw = eng_w.compute(p_w0, cell=cell_slab, pbc_method="direct", pcg_tol=1e-11)
    frames.append(SolidFrame(
        z=z_w, pos=p_w0, cell=cell_slab, energy=rw["energy"] - 15.0,
        forces=rw["forces"], stress=rw["stress"], atom_solid_types=[None] * 3,
    ))
    for k in range(8):
        dz = 4.45 + 0.22 * k
        p_w = np.array([[0.05 + 0.1 * k, 0.05, dz], [0.81 + 0.1 * k, 0.05, dz + 0.58], [-0.71 + 0.1 * k, 0.05, dz + 0.58]])
        pos = np.vstack([p_slab + rng.normal(0, 0.03, size=p_slab.shape), p_w])
        z_all = np.concatenate([z_slab, z_w])
        ast = ["Pt_s"] * 4 + [None, None, None]
        eng = ShellffEngine(overlay=truth).setup(z_all, pos, cell=cell_slab, atom_solid_types=ast)
        r = eng.compute(pos, cell=cell_slab, pbc_method="direct", slab_axis=2, pcg_tol=1e-11)
        if k == 0:
            # Verify metallic image-charge screening conserves metal slab charge == 0 and responds to water dipole
            assert abs(float(r["charges"][:4].sum())) < 1e-9
            assert float(np.max(np.abs(r["charges"][:4]))) > 1e-3
            # Flipping H2O dipole (H-down vs O-down) must change Pt(0) image charge in the opposite direction
            p_flip = pos.copy()
            p_flip[5, 2] = p_flip[4, 2] - 0.58
            p_flip[6, 2] = p_flip[4, 2] - 0.58
            r_flip = eng.compute(p_flip, cell=cell_slab, pbc_method="direct", slab_axis=2, pcg_tol=1e-11)
            assert abs(float(r_flip["charges"][:4].sum())) < 1e-9
            assert float(r_flip["charges"][0]) < float(r["charges"][0]) - 5e-3
        frames.append(SolidFrame(
            z=z_all, pos=pos, cell=cell_slab, energy=r["energy"] + 25.0,  # consistent species offset = +40 - 15
            forces=r["forces"], stress=r["stress"], atom_solid_types=ast, slab_axis=2,
        ))

    tmpl = build_interface_overlay_template(
        frames, pt_solid_types, n_radial=4, n_ang=3, include_eam=True,
        include_interface_3body=True, r_cut_ang=5.8, r_cut_3b_ang=3.4, r_cut_eam_ang=3.6,
    )
    fit = fit_solid_overlay(
        frames, tmpl, fit_electrostatics=False, fit_morse=False, fit_c6=True,
        energy_alignment="species", reg_weight=1e-7, basis_reg=1e-7, max_iter=30, verbose=False,
    )
    assert fit["rust_parity_max_energy_err"] < 1e-10
    assert fit["rust_parity_max_force_err"] < 1e-10
    assert fit["metrics_after"]["energy_mae_ev_per_atom"] < 1e-3
    assert fit["metrics_after"]["force_mae_ev_per_ang"] < 5e-3


def test_fractional_solid_charges_replace_base_and_validation_guards():
    """Verify fractional neutral solid q_formal (e.g. Mg +1.55 / O -1.55), smooth `replace_base`,
    and strict rejection of non-integer total solid charge or fractional molecular charges."""
    z, pos, cell = _rocksalt_mgo_cell(4.21)
    ov = {
        "format": "shellff-solid-overlay", "format_version": 1, "name": "mgo_frac_rb",
        "solid_types": {
            "Mg_s": {
                "z": 12, "q_formal": 1.55, "ct_class": 1, "bond_free": True,
                "slater_a": 1.85, "eta_extra": 0.15, "alpha": 0.48,
                "rep_k": 2.5, "c6": 15.0, "sqrt_q": 1.0, "ct_c": 0.16, "chi": -0.30,
            },
            "O_s": {
                "z": 8, "q_formal": -1.55, "ct_class": -1, "bond_free": True,
                "slater_a": 1.45, "eta_extra": 0.12, "alpha": 8.0,
                "rep_k": 2.0, "c6": 18.0, "sqrt_q": 1.5, "ct_c": 0.20, "chi": 0.30,
            },
        },
        "element_map": {"12": "Mg_s", "8": "O_s"},
        "pair_overrides": [
            {
                "types": ["Mg_s", "O_s"], "a_ev": 1100.0, "rho_ang": 0.30,
                "c6_ev_a6": 8.0, "r0_damp_ang": 1.5, "r_on_ang": 4.2, "r_cut_ang": 5.8,
                "radial_coeffs_ev": [0.1, -0.05, 0.02], "replace_base": True,
            },
        ],
        "three_body": [],
    }
    eng = ShellffEngine(overlay=ov).setup(z, pos, charge=0, cell=cell)
    res = eng.compute(pos, cell=cell, pbc_method="direct", pcg_tol=1e-11)
    assert abs(float(res["charges"].sum())) < 1e-10
    assert 1.4 < float(res["charges"][0]) < 1.7

    # Fit with replace_base=True must preserve exact (< 1e-10) Rust parity!
    fr = SolidFrame(
        z=z, pos=pos, cell=cell, energy=res["energy"], forces=res["forces"], stress=res["stress"],
    )
    fit = fit_solid_overlay([fr], ov, max_iter=10, verbose=False)
    assert fit["rust_parity_max_energy_err"] < 1e-10
    assert fit["rust_parity_max_force_err"] < 1e-10

    # Non-integer total solid formal charge MUST be rejected cleanly by Rust validate()
    ov_bad = json.loads(json.dumps(ov))
    ov_bad["solid_types"]["Mg_s"]["q_formal"] = 1.60  # 4*(1.60 - 1.55) = +0.20 != integer!
    with pytest.raises(ValueError):
        ShellffEngine(overlay=ov_bad).setup(z, pos, charge=0, cell=cell)

    # Fractional Mg (+1.20, which rounds to 1 != +2) and metallic Mg/Li (q=0.0) must work cleanly
    ov_120 = json.loads(json.dumps(ov))
    ov_120["solid_types"]["Mg_s"]["q_formal"] = 1.20
    ov_120["solid_types"]["O_s"]["q_formal"] = -1.20
    res_120 = ShellffEngine(overlay=ov_120).setup(z, pos, charge=0, cell=cell).compute(
        pos, cell=cell, pbc_method="direct", pcg_tol=1e-11,
    )
    assert abs(float(res_120["charges"].sum())) < 1e-10
    assert 1.0 < float(res_120["charges"][0]) < 1.35

    for elem_z, sname in ((12, "Mg_m"), (3, "Li_m"), (11, "Na_m")):
        ov_metal = {
            "format": "shellff-solid-overlay", "format_version": 1, "name": sname,
            "solid_types": {
                sname: {
                    "z": elem_z, "q_formal": 0.0, "ct_class": 2, "bond_free": True,
                    "slater_a": 1.0, "alpha": 5.0, "ct_c": 4.0,
                }
            },
            "pair_overrides": [],
            "three_body": [],
        }
        pm = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
        rm = ShellffEngine(overlay=ov_metal).setup(
            np.array([elem_z, elem_z], dtype=np.int64), pm, atom_solid_types=[sname, sname],
        ).compute(pm)
        assert np.isfinite(rm["energy"]) and abs(float(rm["charges"].sum())) < 1e-10

    # Asymmetric identical-neighbor 3-body spec must be rejected for permutation invariance
    ov_asym = {
        "format": "shellff-solid-overlay", "format_version": 1, "name": "asym_sw3",
        "solid_types": ov["solid_types"],
        "pair_overrides": [],
        "three_body": [
            {
                "center": "Mg_s", "nbr1": "O_s", "nbr2": "O_s", "lambda_ev": 2.0,
                "cos0": 0.0, "gamma1_ang": 1.0, "rcut1_ang": 2.4, "gamma2_ang": 1.0, "rcut2_ang": 3.4,
            }
        ],
    }
    with pytest.raises(ValueError, match="permutation invariance"):
        ShellffEngine(overlay=ov_asym)


def test_slab_axis_xl_propagation_bool_rejection_and_fitter_edge_cases():
    """Regression suite for:
    - `slab_axis` + `xl_charge_tol` / `charge_predict_tol` dynamics propagation,
    - rejecting `bool` for `slab_axis` in both Rust and Python,
    - `SolidFrame.from_ase` mixed-PBC rejection,
    - `fit_solid_overlay` fixed-term handling (`fit_c6=False`), reordered-atom caching,
      and short-range Pauli-wall stability with Chebyshev radial basis.
    """
    ase = pytest.importorskip("ase")
    from shellff.solid_fit import _cheb_radial_basis, _eval_rust_frames, _normalize_slab_axis, _switch_vec

    # 1. bool slab_axis rejected everywhere
    for bad in (False, True):
        with pytest.raises(ValueError):
            _normalize_slab_axis(bad)

    ov = _mgo_water_overlay()
    ov["solid_types"]["Mg_s"]["q_formal"] = 1.4
    ov["solid_types"]["O_s"]["q_formal"] = -1.4
    z = np.array([12, 12, 8, 8, 8, 1, 1], dtype=np.int64)
    pos = np.array([
        [0.10, 0.10, 2.00], [2.20, 2.20, 2.05],
        [2.10, 0.10, 2.10], [0.10, 2.10, 2.15],
        [0.20, 0.20, 4.30], [0.95, 0.20, 4.90], [-0.55, 0.25, 4.92],
    ], dtype=np.float64)
    ast = ["Mg_s", "Mg_s", "O_s", "O_s", None, None, None]
    cell = np.array([[4.40, 0.15, 0.02], [0.10, 4.45, -0.04], [0.03, 0.05, 14.0]], dtype=np.float64)

    eng = ShellffEngine(overlay=ov).setup(z, pos, cell=cell, atom_solid_types=ast)
    for bad in (False, True):
        with pytest.raises(ValueError):
            eng.compute(pos, cell=cell, slab_axis=bad)

    # 2. XL propagation & charge_predict_tol with slab_axis=2
    eng_xl = ShellffEngine(overlay=ov).setup(z, pos, cell=cell, atom_solid_types=ast)
    modes = []
    for step in range(6):
        p_s = pos.copy()
        p_s[4:] += np.array([0.0, 0.0, 0.005 * step])
        r = eng_xl.compute(p_s, cell=cell, slab_axis=2, xl_charge_tol=1e-2, pcg_tol=1e-10)
        modes.append(r["charge_prediction"])
    assert modes[:2] == ["warmup", "warmup"]
    assert modes[2:] == ["propagated"] * 4

    eng_cp = ShellffEngine(overlay=ov).setup(z, pos, cell=cell, atom_solid_types=ast)
    for step in range(6):
        p_s = pos.copy()
        p_s[4:] += np.array([0.0, 0.0, 0.01 * step])
        r_cp = eng_cp.compute(p_s, cell=cell, slab_axis=2, charge_predict_tol=1e-4, pcg_tol=1e-10)
    assert r_cp["charge_prediction"] == "accepted"
    assert r_cp["charge_residual"] < 1e-6

    # 3. Mixed PBC ASE slab rejected cleanly instead of silently stripped to 0D
    slab_mixed = ase.Atoms("Pt2", positions=[[0, 0, 0], [2.7, 0, 0]], cell=[5.4, 5.4, 12.0], pbc=[True, True, False])
    slab_mixed.info["energy"] = -1.0
    slab_mixed.arrays["forces"] = np.zeros((2, 3))
    with pytest.raises(ValueError, match="all-True"):
        SolidFrame.from_ase(slab_mixed)

    # 4. Reordered atoms of identical composition do not collide in _eval_rust_frames cache
    zm1 = np.array([12, 12, 8, 8], dtype=np.int64)
    pm1 = pos[:4].copy()
    perm = np.array([2, 3, 0, 1])
    zm2, pm2 = zm1[perm], pm1[perm]
    rm1 = ShellffEngine(device="cpu", mode="accurate", overlay=ov).setup(zm1, pm1, cell=cell).compute(pm1, cell=cell, pcg_tol=1e-11)
    rm2 = ShellffEngine(device="cpu", mode="accurate", overlay=ov).setup(zm2, pm2, cell=cell).compute(pm2, cell=cell, pcg_tol=1e-11)
    rs_re, _, _ = _eval_rust_frames([
        SolidFrame(z=zm1, pos=pm1, energy=rm1["energy"], forces=rm1["forces"], cell=cell),
        SolidFrame(z=zm2, pos=pm2, energy=rm2["energy"], forces=rm2["forces"], cell=cell),
    ], ov)
    assert float(np.max(np.abs(rs_re[1]["forces"] - rm2["forces"]))) < 1e-10

    # 5. fit_c6=False preserves fixed nonzero C6 accurately, and Chebyshev fit keeps repulsive walls
    rng = np.random.default_rng(19)
    frs = []
    for _ in range(6):
        pk = pos + rng.normal(0.0, 0.05, size=pos.shape)
        rk = eng.compute(pk, cell=cell, slab_axis=2, pcg_tol=1e-11)
        frs.append(SolidFrame(
            z=z, pos=pk, energy=rk["energy"], forces=rk["forces"],
            cell=cell, stress=rk["stress"], atom_solid_types=ast, slab_axis=2,
        ))
    res_fix = fit_solid_overlay(
        frs, ov, fit_c6=False, fit_morse=True, reg_weight=1e-8, max_iter=10, verbose=False,
    )
    assert res_fix["rust_parity_max_energy_err"] < 1e-10
    assert res_fix["metrics_after"]["force_mae_ev_per_ang"] < 1e-3

    tmpl = build_interface_overlay_template(frs, ov["solid_types"], n_radial=6, n_ang=3, include_eam=True)
    res_wall = fit_solid_overlay(frs, tmpl, max_iter=12, verbose=False)
    r_short = np.array([0.65], dtype=np.float64)
    for p in res_wall["overlay"]["pair_overrides"]:
        sw, _ = _switch_vec(r_short, p["r_on_ang"], p["r_cut_ang"])
        e0 = sw * (p["a_ev"] * np.exp(-r_short / p["rho_ang"]) - p["c6_ev_a6"] / (r_short**6 + p["r0_damp_ang"]**6))
        if p.get("radial_coeffs_ev"):
            eb, _ = _cheb_radial_basis(r_short, p["r_cut_ang"], p.get("radial_alpha", 2.0), len(p["radial_coeffs_ev"]))
            e0 = e0 + np.asarray(p["radial_coeffs_ev"]) @ eb
        assert float(e0[0]) > 5.0, f"Repulsive wall collapsed on {p['types']}: E(0.65A)={float(e0[0]):.2f} eV"


def test_solid_solid_heterojunction_template_fit_and_evaluation():
    """Verify solid-solid heterojunction support (coherent MgO(100)/Ag(100) oxide-metal interface
    and bimetallic Cu/Ag template): auto-zeroed metallic z_val, ionic-induced metallic image
    charges, cross-phase 3-body + 2-channel directed EAM template generation, exact Rust parity,
    adhesion energy recovery, and SPME parity."""
    hj_solid_types = {
        "Mg_s": {
            "z": 12, "q_formal": 1.20, "ct_class": 1, "bond_free": True,
            "slater_a": 1.85, "eta_extra": 0.15, "alpha": 0.45,
            "rep_k": 0.0, "c6": 0.0, "sqrt_q": 1.0, "ct_c": 0.16, "chi": -0.30,
        },
        "O_s": {
            "z": 8, "q_formal": -1.20, "ct_class": -1, "bond_free": True,
            "slater_a": 1.45, "eta_extra": 0.12, "alpha": 3.0,
            "rep_k": 0.0, "c6": 0.0, "sqrt_q": 1.5, "ct_c": 0.20, "chi": 0.30,
        },
        "Ag_s": {
            "z": 47, "q_formal": 0.0, "ct_class": 2, "bond_free": True,
            "slater_a": 1.40, "eta_extra": 0.08, "alpha": 5.5,
            "rep_k": 0.0, "c6": 0.0, "sqrt_q": 2.0, "ct_c": 5.0, "chi": 0.0,
        },
    }

    # Compact coherent 1x1 conventional (100) cell: a_if = 4.15 A (2 Mg + 2 O per layer, 2 Ag per layer)
    a_if = 4.15
    d_mgo, d_ag = 2.10, 2.04
    cell_slab = np.diag([a_if, a_if, 18.0])

    # 2-layer MgO(100) slab (8 atoms: 4 Mg, 4 O; top layer at z = 4.10 has Mg at (0,0),(0.5,0.5) & O at (0.5,0),(0,0.5))
    z_mgo = np.array([12, 12, 8, 8, 12, 12, 8, 8], dtype=np.int64)
    p_mgo = np.array([
        [0.5 * a_if, 0.0, 2.0], [0.0, 0.5 * a_if, 2.0], [0.0, 0.0, 2.0], [0.5 * a_if, 0.5 * a_if, 2.0],
        [0.0, 0.0, 2.0 + d_mgo], [0.5 * a_if, 0.5 * a_if, 2.0 + d_mgo],
        [0.5 * a_if, 0.0, 2.0 + d_mgo], [0.0, 0.5 * a_if, 2.0 + d_mgo],
    ], dtype=np.float64)
    ast_mgo = ["Mg_s", "Mg_s", "O_s", "O_s", "Mg_s", "Mg_s", "O_s", "O_s"]

    # 2-layer Ag(100) slab (4 atoms: bottom layer on O-top or Mg-top)
    z_ag = np.array([47, 47, 47, 47], dtype=np.int64)
    ast_ag = ["Ag_s"] * 4

    def _make_ag_pos(z0: float, site: str = "O_top") -> np.ndarray:
        if site == "O_top":
            b = [[0.5 * a_if, 0.0, z0], [0.0, 0.5 * a_if, z0]]
            t = [[0.0, 0.0, z0 + d_ag], [0.5 * a_if, 0.5 * a_if, z0 + d_ag]]
        else:
            b = [[0.0, 0.0, z0], [0.5 * a_if, 0.5 * a_if, z0]]
            t = [[0.5 * a_if, 0.0, z0 + d_ag], [0.0, 0.5 * a_if, z0 + d_ag]]
        return np.array(b + t, dtype=np.float64)

    truth = {
        "format": "shellff-solid-overlay", "format_version": 1, "name": "mgo_ag_truth",
        "solid_types": hj_solid_types,
        "pair_overrides": [
            {"types": ["Mg_s", "O_s"], "a_ev": 1150.0, "rho_ang": 0.29, "c6_ev_a6": 10.0, "r0_damp_ang": 1.6,
             "r_on_ang": 4.5, "r_cut_ang": 6.0, "radial_alpha": 2.0, "radial_coeffs_ev": [0.18, -0.09, 0.04, -0.01]},
            {"types": ["O_s", "O_s"], "a_ev": 700.0, "rho_ang": 0.25, "c6_ev_a6": 15.0, "r0_damp_ang": 1.8,
             "r_on_ang": 4.5, "r_cut_ang": 6.0, "radial_alpha": 2.0, "radial_coeffs_ev": [0.05, -0.02, 0.01, 0.0]},
            {"types": ["Mg_s", "Mg_s"], "a_ev": 500.0, "rho_ang": 0.25, "c6_ev_a6": 4.0, "r0_damp_ang": 1.7,
             "r_on_ang": 4.5, "r_cut_ang": 6.0, "radial_alpha": 2.0, "radial_coeffs_ev": [0.03, -0.01, 0.0, 0.0]},
            {"types": ["Ag_s", "Ag_s"], "a_ev": 1350.0, "rho_ang": 0.31, "c6_ev_a6": 18.0, "r0_damp_ang": 1.9,
             "r_on_ang": 4.5, "r_cut_ang": 6.0, "radial_alpha": 2.0, "radial_coeffs_ev": [0.22, -0.12, 0.05, -0.02]},
            {"types": ["Ag_s", "O_s"], "a_ev": 620.0, "rho_ang": 0.30, "c6_ev_a6": 12.0, "r0_damp_ang": 1.7,
             "r_on_ang": 4.5, "r_cut_ang": 6.0, "radial_alpha": 2.0, "radial_coeffs_ev": [-0.14, 0.08, -0.03, 0.01]},
            {"types": ["Ag_s", "Mg_s"], "a_ev": 780.0, "rho_ang": 0.29, "c6_ev_a6": 5.0, "r0_damp_ang": 1.7,
             "r_on_ang": 4.5, "r_cut_ang": 6.0, "radial_alpha": 2.0, "radial_coeffs_ev": [0.10, -0.05, 0.02, 0.0]},
        ],
        "three_body": [
            {"center": "Mg_s", "nbr1": "O_s", "nbr2": "O_s", "lambda_ev": 1.2, "cos0": 0.0,
             "ang_coeffs_ev": [0.04, -0.02, 0.01], "gamma1_ang": 1.1, "rcut1_ang": 3.4},
            {"center": "Ag_s", "nbr1": "Ag_s", "nbr2": "Ag_s", "lambda_ev": 0.6, "cos0": 0.5,
             "ang_coeffs_ev": [-0.05, 0.03, -0.01], "gamma1_ang": 1.2, "rcut1_ang": 3.4},
            {"center": "Ag_s", "nbr1": "Mg_s", "nbr2": "O_s", "lambda_ev": 0.3, "cos0": 0.0,
             "ang_coeffs_ev": [0.06, -0.03, 0.01], "gamma1_ang": 1.1, "rcut1_ang": 3.4},
        ],
        "eam": {
            "embeddings": {
                "Mg_s": {"c1_ev": -0.6, "c2_ev": 0.05, "c3_ev": 0.02, "d1_ev": -0.1, "d2_ev": 0.02, "d3_ev": 0.01, "c12_ev": 0.04, "eps": 1e-4},
                "O_s": {"c1_ev": -0.5, "c2_ev": 0.04, "c3_ev": 0.02, "d1_ev": -0.15, "d2_ev": 0.03, "d3_ev": 0.01, "c12_ev": 0.05, "eps": 1e-4},
                "Ag_s": {"c1_ev": -1.8, "c2_ev": 0.12, "c3_ev": 0.03, "d1_ev": -0.25, "d2_ev": 0.05, "d3_ev": 0.01, "c12_ev": 0.12, "eps": 1e-4},
            },
            "densities": [
                {"types": ["Ag_s", "Ag_s"], "weight": 0.8, "gamma_ang": 1.3, "rcut_ang": 4.6, "channel": 0, "directed": False},
                {"types": ["Mg_s", "O_s"], "weight": 0.7, "gamma_ang": 1.3, "rcut_ang": 3.6, "channel": 0, "directed": False},
                {"types": ["Ag_s", "O_s"], "weight": 0.7, "gamma_ang": 1.2, "rcut_ang": 3.6, "channel": 1, "directed": True},
                {"types": ["O_s", "Ag_s"], "weight": 0.5, "gamma_ang": 1.2, "rcut_ang": 3.6, "channel": 1, "directed": True},
                {"types": ["Ag_s", "Mg_s"], "weight": 0.4, "gamma_ang": 1.2, "rcut_ang": 3.6, "channel": 1, "directed": True},
                {"types": ["Mg_s", "Ag_s"], "weight": 0.4, "gamma_ang": 1.2, "rcut_ang": 3.6, "channel": 1, "directed": True},
            ],
        },
    }

    # Verify clean neutral Ag slab has exact zero charges (z_val auto-zeroed in Rust for ct_class=2)
    p_ag_clean = _make_ag_pos(4.0, "O_top")
    r_ag_clean = ShellffEngine(overlay=truth).setup(z_ag, p_ag_clean, cell=cell_slab, atom_solid_types=ast_ag).compute(
        p_ag_clean, cell=cell_slab, pbc_method="direct", slab_axis="z", pcg_tol=1e-11,
    )
    assert float(np.max(np.abs(r_ag_clean["charges"]))) < 1e-12

    r_mgo_clean = ShellffEngine(overlay=truth).setup(z_mgo, p_mgo, cell=cell_slab, atom_solid_types=ast_mgo).compute(
        p_mgo, cell=cell_slab, pbc_method="direct", slab_axis="z", pcg_tol=1e-11,
    )

    # Consistent per-species DFT zero offsets (+12/Mg, -7/O, +19/Ag)
    sp_off = {"Mg_s": 12.0, "O_s": -7.0, "Ag_s": 19.0}

    def _offset(ast_list: list[str]) -> float:
        return sum(sp_off[t] for t in ast_list)

    rng = np.random.default_rng(77)
    frames: list[SolidFrame] = [
        SolidFrame(
            z=z_mgo, pos=p_mgo, cell=cell_slab, energy=r_mgo_clean["energy"] + _offset(ast_mgo),
            forces=r_mgo_clean["forces"], stress=r_mgo_clean["stress"], atom_solid_types=ast_mgo, slab_axis="z",
        ),
        SolidFrame(
            z=z_ag, pos=p_ag_clean, cell=cell_slab, energy=r_ag_clean["energy"] + _offset(ast_ag),
            forces=r_ag_clean["forces"], stress=r_ag_clean["stress"], atom_solid_types=ast_ag, slab_axis="z",
        ),
    ]

    # Add 2 bulk Ag frames (strained & rattled) + 2 bulk MgO frames
    for scale in (0.97, 1.03):
        zb_m, pb_m, cb_m = _rocksalt_mgo_cell(4.21 * scale)
        pb_m = pb_m + rng.normal(0.0, 0.04, size=pb_m.shape)
        ast_bm = ["Mg_s"] * 4 + ["O_s"] * 4
        rb_m = ShellffEngine(overlay=truth).setup(zb_m, pb_m, cell=cb_m, atom_solid_types=ast_bm).compute(
            pb_m, cell=cb_m, pbc_method="direct", pcg_tol=1e-11,
        )
        frames.append(SolidFrame(
            z=zb_m, pos=pb_m, cell=cb_m, energy=rb_m["energy"] + _offset(ast_bm),
            forces=rb_m["forces"], stress=rb_m["stress"], atom_solid_types=ast_bm,
        ))

        cb_a = np.eye(3) * (4.09 * scale)
        pb_a = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=np.float64) @ cb_a
        pb_a = pb_a + rng.normal(0.0, 0.04, size=pb_a.shape)
        rb_a = ShellffEngine(overlay=truth).setup(z_ag, pb_a, cell=cb_a, atom_solid_types=ast_ag).compute(
            pb_a, cell=cb_a, pbc_method="direct", pcg_tol=1e-11,
        )
        frames.append(SolidFrame(
            z=z_ag, pos=pb_a, cell=cb_a, energy=rb_a["energy"] + _offset(ast_ag),
            forces=rb_a["forces"], stress=rb_a["stress"], atom_solid_types=ast_ag,
        ))

    # Add 8 coherent MgO(100)/Ag(100) heterojunction frames across separations & registries
    z_hj = np.concatenate([z_mgo, z_ag])
    ast_hj = ast_mgo + ast_ag
    z_top_mgo = float(np.max(p_mgo[:, 2]))
    q_otop_bot = None
    q_mgtop_bot = None
    adh_ref = None
    p_adh_test = None
    for idx_h, (d_sep, site, noise) in enumerate([
        (2.35, "O_top", 0.0), (2.55, "O_top", 0.0), (2.85, "O_top", 0.03), (3.40, "O_top", 0.03),
        (2.55, "Mg_top", 0.0), (2.90, "Mg_top", 0.03), (2.50, "O_top", 0.04), (2.70, "Mg_top", 0.04),
    ]):
        p_hj = np.vstack([p_mgo, _make_ag_pos(z_top_mgo + d_sep, site)])
        if noise > 0:
            p_hj = p_hj + rng.normal(0.0, noise, size=p_hj.shape)
        eng_hj = ShellffEngine(overlay=truth).setup(z_hj, p_hj, cell=cell_slab, atom_solid_types=ast_hj)
        r_hj = eng_hj.compute(p_hj, cell=cell_slab, pbc_method="direct", slab_axis="z", pcg_tol=1e-11)
        # Verify metallic Ag slab charge conservation and ionic-registry-dependent image charge!
        assert abs(float(r_hj["charges"][8:].sum())) < 1e-9
        if idx_h == 1:
            q_otop_bot = float(r_hj["charges"][8])
            adh_ref = float(r_hj["energy"] - r_mgo_clean["energy"] - r_ag_clean["energy"])
            p_adh_test = p_hj.copy()
        elif idx_h == 4:
            q_mgtop_bot = float(r_hj["charges"][8])
        frames.append(SolidFrame(
            z=z_hj, pos=p_hj, cell=cell_slab, energy=r_hj["energy"] + _offset(ast_hj),
            forces=r_hj["forces"], stress=r_hj["stress"], atom_solid_types=ast_hj, slab_axis="z",
        ))

    # Metallic Ag slab responds to the MgO(100) interfacial electrostatic field (distinct O-top vs Mg-top image response)
    assert q_otop_bot is not None and q_mgtop_bot is not None
    assert abs(q_otop_bot) > 1e-3
    assert abs(q_otop_bot - q_mgtop_bot) > 1e-3

    # Auto-build template and verify solid-solid heterojunction terms are generated automatically
    tmpl = build_interface_overlay_template(
        frames, hj_solid_types, n_radial=4, n_ang=3, include_interface_3body=True, include_eam=True,
        r_cut_ang=6.0, r_cut_3b_ang=3.4,
    )
    pair_keys = {tuple(sorted(p["types"])) for p in tmpl["pair_overrides"]}
    assert pair_keys == {
        ("Ag_s", "Ag_s"), ("Ag_s", "Mg_s"), ("Ag_s", "O_s"),
        ("Mg_s", "Mg_s"), ("Mg_s", "O_s"), ("O_s", "O_s"),
    }
    sw3_keys = {(t["center"], tuple(sorted([t["nbr1"], t["nbr2"]]))) for t in tmpl["three_body"]}
    assert ("Ag_s", ("Ag_s", "Ag_s")) in sw3_keys
    assert ("Ag_s", ("Mg_s", "O_s")) in sw3_keys
    # Redundant 2nd-neighbor same-ionic-sublattice triplets must be excluded
    assert ("Mg_s", ("Ag_s", "Mg_s")) not in sw3_keys
    assert ("O_s", ("Ag_s", "O_s")) not in sw3_keys
    ch1_dens = [d for d in tmpl["eam"]["densities"] if d.get("channel") == 1]
    assert len(ch1_dens) >= 4 and all(d.get("directed") for d in ch1_dens)
    # Metallic channel-0 uses 4.6 A (FCC 2nd-nn) while ionic & channel-1 interface use 3.6 A
    ag_ag_d = [d for d in tmpl["eam"]["densities"] if d["types"] == ["Ag_s", "Ag_s"]]
    assert len(ag_ag_d) == 1 and abs(ag_ag_d[0]["rcut_ang"] - 4.6) < 1e-9
    assert all(abs(d["rcut_ang"] - 3.6) < 1e-9 for d in ch1_dens)
    ionic_ch0 = [d for d in tmpl["eam"]["densities"] if d.get("channel") == 0 and "Ag_s" not in d["types"]]
    assert ionic_ch0 and all(abs(d["rcut_ang"] - 3.6) < 1e-9 for d in ionic_ch0)

    fit = fit_solid_overlay(
        frames, tmpl, fit_electrostatics=False, fit_morse=False, fit_c6=True,
        energy_alignment="species", reg_weight=1e-7, basis_reg=1e-7, max_iter=35, verbose=False,
    )
    assert fit["rust_parity_max_energy_err"] < 1e-10
    assert fit["rust_parity_max_force_err"] < 1e-10
    assert fit["metrics_after"]["energy_mae_ev_per_atom"] < 1e-3
    assert fit["metrics_after"]["force_mae_ev_per_ang"] < 5e-3
    assert fit["metrics_after"]["stress_mae_gpa"] < 0.1

    # Verify adhesion energy recovery and Direct vs SPME parity on the fitted heterojunction
    ov_fit = fit["overlay"]
    e_mgo_f = ShellffEngine(overlay=ov_fit).setup(z_mgo, p_mgo, cell=cell_slab, atom_solid_types=ast_mgo).compute(
        p_mgo, cell=cell_slab, pbc_method="direct", slab_axis="z", pcg_tol=1e-11,
    )["energy"]
    e_ag_f = ShellffEngine(overlay=ov_fit).setup(z_ag, p_ag_clean, cell=cell_slab, atom_solid_types=ast_ag).compute(
        p_ag_clean, cell=cell_slab, pbc_method="direct", slab_axis="z", pcg_tol=1e-11,
    )["energy"]
    eng_fit = ShellffEngine(overlay=ov_fit).setup(z_hj, p_adh_test, cell=cell_slab, atom_solid_types=ast_hj)
    r_dir = eng_fit.compute(p_adh_test, cell=cell_slab, pbc_method="direct", slab_axis="z", pcg_tol=1e-11)
    r_spme = eng_fit.compute(
        p_adh_test, cell=cell_slab, pbc_method="spme", spme_grid_spacing=0.35, slab_axis="z", pcg_tol=1e-11,
    )
    adh_pred = float(r_dir["energy"] - e_mgo_f - e_ag_f)
    assert abs(adh_pred - adh_ref) < 5e-3
    assert abs(r_spme["energy"] - r_dir["energy"]) < 1e-3
    assert float(np.max(np.abs(r_spme["forces"] - r_dir["forces"]))) < 5e-3

    # Also check bimetallic Cu/Ag solid-solid template generates directed alloy EAM + cross-interface 3-body
    cu_ag_types = {
        "Cu_s": {"z": 29, "q_formal": 0.0, "ct_class": 2, "bond_free": True, "slater_a": 1.4, "alpha": 5.0, "rep_k": 0.0, "c6": 0.0, "ct_c": 5.0},
        "Ag_s": {"z": 47, "q_formal": 0.0, "ct_class": 2, "bond_free": True, "slater_a": 1.4, "alpha": 6.0, "rep_k": 0.0, "c6": 0.0, "ct_c": 5.0},
    }
    z_ca = np.array([29, 29, 47, 47], dtype=np.int64)
    p_ca = np.array([[0.0, 0.0, 2.0], [1.9, 1.9, 2.0], [1.9, 0.0, 4.1], [0.0, 1.9, 4.1]], dtype=np.float64)
    fr_ca = SolidFrame(
        z=z_ca, pos=p_ca, energy=0.0, forces=np.zeros((4, 3)),
        cell=np.diag([3.8, 3.8, 14.0]), atom_solid_types=["Cu_s", "Cu_s", "Ag_s", "Ag_s"], slab_axis="z",
    )
    tmpl_ca = build_interface_overlay_template([fr_ca], cu_ag_types, n_radial=4, n_ang=3)
    ca_sw3 = {(t["center"], tuple(sorted([t["nbr1"], t["nbr2"]]))) for t in tmpl_ca["three_body"]}
    assert ("Cu_s", ("Cu_s", "Cu_s")) in ca_sw3 and ("Ag_s", ("Ag_s", "Ag_s")) in ca_sw3
    assert ("Cu_s", ("Ag_s", "Cu_s")) in ca_sw3 and ("Ag_s", ("Ag_s", "Cu_s")) in ca_sw3
    ca_dir = [tuple(d["types"]) for d in tmpl_ca["eam"]["densities"] if d.get("directed")]
    assert ("Cu_s", "Ag_s") in ca_dir and ("Ag_s", "Cu_s") in ca_dir


def test_solid_overlay_electronic_validation_replace_base_and_multispecies_templates():
    """Verify:
    - Negative/non-positive solid_types electronic parameters fail fast at parse time,
    - `replace_base=True` with non-zero fallback `rep_k` auto-zeros omitted `z_val`,
    - Multi-species solid+liquid template (SrTiO3+H2O) selects actual nearest solid neighbors
      rather than alphabetical first neighbor,
    - Purely ionic 3-species solid-solid heterojunction (NaCl/KCl) template & fit work cleanly,
    - `_StaticBlockQR` handles tiny single-frame fits safely without shape errors.
    """
    # 1. Invalid negative/non-positive electronic fields fail fast in Rust JSON parser
    for bad_k, bad_v in (
        ("z_val", -1.0), ("slater_a", 0.0), ("eta_extra", -0.02),
        ("alpha", -1.0), ("rep_k", -0.5), ("c6", -1.0), ("sqrt_q", -0.5), ("ct_c", -0.5),
    ):
        ov_bad = {
            "format": "shellff-solid-overlay", "format_version": 1, "name": "bad",
            "solid_types": {"M": {"z": 12, "q_formal": 0.0, bad_k: bad_v}},
        }
        with pytest.raises(ValueError):
            ShellffEngine(overlay=ov_bad)

    # 2. replace_base=True + non-zero rep_k + omitted z_val matches explicit z_val=0.0 exactly
    z_m, p_m, c_m = _rocksalt_mgo_cell(4.21)
    def _rb_ov(z_val):
        mg = {"z": 12, "q_formal": 1.2, "ct_class": 1, "bond_free": True, "slater_a": 1.85, "eta_extra": 0.15, "alpha": 0.48, "rep_k": 2.5, "c6": 0.0, "ct_c": 0.16, "chi": -0.3}
        ox = {"z": 8, "q_formal": -1.2, "ct_class": -1, "bond_free": True, "slater_a": 1.45, "eta_extra": 0.12, "alpha": 3.0, "rep_k": 2.5, "c6": 0.0, "ct_c": 0.20, "chi": 0.3}
        if z_val is not None:
            mg["z_val"] = z_val
            ox["z_val"] = z_val
        return {
            "format": "shellff-solid-overlay", "format_version": 1, "name": "rb_zval",
            "solid_types": {"Mg_s": mg, "O_s": ox},
            "element_map": {"12": "Mg_s", "8": "O_s"},
            "pair_overrides": [
                {"types": ["Mg_s", "O_s"], "a_ev": 0.0, "rho_ang": 0.3, "r_on_ang": 4.2, "r_cut_ang": 6.0, "replace_base": True},
                {"types": ["O_s", "O_s"], "a_ev": 0.0, "rho_ang": 0.3, "r_on_ang": 4.2, "r_cut_ang": 6.0, "replace_base": True},
                {"types": ["Mg_s", "Mg_s"], "a_ev": 0.0, "rho_ang": 0.3, "r_on_ang": 4.2, "r_cut_ang": 6.0, "replace_base": True},
            ],
        }
    r_z0 = ShellffEngine(overlay=_rb_ov(0.0)).setup(z_m, p_m, cell=c_m).compute(p_m, cell=c_m, pbc_method="direct")
    r_zn = ShellffEngine(overlay=_rb_ov(None)).setup(z_m, p_m, cell=c_m).compute(p_m, cell=c_m, pbc_method="direct")
    assert abs(r_zn["energy"] - r_z0["energy"]) < 1e-12
    assert float(np.max(np.abs(r_zn["stress"] - r_z0["stress"]))) < 1e-12

    # 3. 3-species solid + H2O (SrTiO3 + H2O): O_s must get BOTH Ti_s and Sr_s interface 3-body terms
    sto_types = {
        "Sr_s": {"z": 38, "q_formal": 2.0, "ct_class": 1, "bond_free": True, "slater_a": 1.5, "alpha": 1.0, "rep_k": 0.0, "c6": 0.0, "ct_c": 0.1},
        "Ti_s": {"z": 22, "q_formal": 4.0, "ct_class": 1, "bond_free": True, "slater_a": 1.6, "alpha": 1.0, "rep_k": 0.0, "c6": 0.0, "ct_c": 0.15},
        "O_s":  {"z": 8, "q_formal": -2.0, "ct_class": -1, "bond_free": True, "slater_a": 1.45, "alpha": 6.0, "rep_k": 0.0, "c6": 0.0, "ct_c": 0.2},
    }
    z_sto = np.array([38, 22, 8, 8, 8, 8, 1, 1], dtype=np.int64)
    p_sto = np.array([
        [0, 0, 0], [1.95, 1.95, 1.95], [1.95, 1.95, 0], [1.95, 0, 1.95], [0, 1.95, 1.95],
        [1.95, 1.95, 4.10], [2.71, 1.95, 4.68], [1.19, 1.95, 4.68],
    ], dtype=np.float64)
    fr_sto = SolidFrame(
        z=z_sto, pos=p_sto, energy=0.0, forces=np.zeros((8, 3)),
        cell=np.diag([3.9, 3.9, 12.0]),
        atom_solid_types=["Sr_s", "Ti_s", "O_s", "O_s", "O_s", None, None, None],
        slab_axis="z",
    )
    tmpl_sto = build_interface_overlay_template([fr_sto], sto_types, n_radial=4, n_ang=3)
    sto_3b = {(t["center"], t["nbr1"], t["nbr2"]) for t in tmpl_sto["three_body"]}
    assert ("O_s", "Ti_s", "Ow") in sto_3b and ("O_s", "Sr_s", "Ow") in sto_3b
    assert ("Ti_s", "O_s", "Ow") in sto_3b

    # 4. Purely ionic 3-species solid-solid heterojunction (NaCl/KCl) + tiny single-frame _StaticBlockQR fit
    nk_types = {
        "Na_s": {"z": 11, "q_formal": 0.85, "ct_class": 1, "bond_free": True, "slater_a": 1.8, "eta_extra": 0.15, "alpha": 0.3, "rep_k": 0.0, "c6": 0.0, "ct_c": 0.1},
        "K_s":  {"z": 19, "q_formal": 0.85, "ct_class": 1, "bond_free": True, "slater_a": 1.4, "eta_extra": 0.12, "alpha": 0.9, "rep_k": 0.0, "c6": 0.0, "ct_c": 0.1},
        "Cl_s": {"z": 17, "q_formal": -0.85, "ct_class": -1, "bond_free": True, "slater_a": 1.3, "eta_extra": 0.10, "alpha": 3.5, "rep_k": 0.0, "c6": 0.0, "ct_c": 0.15},
    }
    z_nk = np.array([11, 17, 19, 17], dtype=np.int64)
    p_nk = np.array([[0.0, 0.0, 0.0], [2.95, 0.0, 0.0], [2.95, 0.0, 3.05], [0.0, 0.0, 3.05]], dtype=np.float64)
    c_nk = np.diag([5.9, 5.9, 6.1])
    ast_nk = ["Na_s", "Cl_s", "K_s", "Cl_s"]
    fr_nk = SolidFrame(z=z_nk, pos=p_nk, energy=0.0, forces=np.zeros((4, 3)), cell=c_nk, atom_solid_types=ast_nk)
    tmpl_nk = build_interface_overlay_template([fr_nk], nk_types, n_radial=4, n_ang=3, r_cut_3b_ang=3.6)
    nk_3b = {(t["center"], tuple(sorted([t["nbr1"], t["nbr2"]]))) for t in tmpl_nk["three_body"]}
    assert ("Cl_s", ("K_s", "Na_s")) in nk_3b
    r_nk0 = ShellffEngine(overlay=tmpl_nk).setup(z_nk, p_nk, cell=c_nk, atom_solid_types=ast_nk).compute(p_nk, cell=c_nk)
    fr_nk = SolidFrame(
        z=z_nk, pos=p_nk, energy=r_nk0["energy"], forces=r_nk0["forces"],
        cell=c_nk, stress=r_nk0["stress"], atom_solid_types=ast_nk,
    )
    fit_nk = fit_solid_overlay([fr_nk], tmpl_nk, max_iter=3, verbose=False)
    assert fit_nk["rust_parity_max_energy_err"] < 1e-10
    assert fit_nk["rust_parity_max_force_err"] < 1e-10
