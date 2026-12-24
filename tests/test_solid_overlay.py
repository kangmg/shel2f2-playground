"""Tests for ShellFF Solid & Solid-Liquid Interface Overlay (`shellff-solid-overlay-1`)
and the on-the-fly `shellff.solid_fit` fitter."""
from __future__ import annotations

import json
import numpy as np
import pytest

from shellff import ShellffCalculator, ShellffEngine, SolidFrame, fit_solid_overlay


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
