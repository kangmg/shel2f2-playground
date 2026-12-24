"""End-to-end example: on-the-fly fitting of a solid & solid-liquid interface overlay
(`shellff-solid-overlay-1`) for rocksalt MgO + H2O while keeping all built-in molecular
ShellFF (`2026.12.10`) parameters 100% frozen.

Usage:
    # Fast self-contained demo (or pass --extxyz your_dft_frames.extxyz):
    PYTHONPATH=python .venv/bin/python examples/fit_solid_overlay_demo.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.io import read as ase_read

from shellff import (
    ShellffCalculator,
    ShellffEngine,
    SolidFrame,
    build_interface_overlay_template,
    fit_solid_overlay,
    save_overlay,
)


def default_mgo_water_solid_types() -> dict:
    """Custom solid atom types for rocksalt MgO (base 2026.12.10 molecular params stay frozen)."""
    return {
        "Mg_s": {
            "z": 12, "q_formal": 1.60, "ct_class": 1, "bond_free": True,
            "slater_a": 1.85, "eta_extra": 0.15, "alpha": 0.48,
            "rep_k": 0.0, "c6": 0.0, "sqrt_q": 1.0, "ct_c": 0.16, "chi": -0.30,
        },
        "O_s": {
            "z": 8, "q_formal": -1.60, "ct_class": -1, "bond_free": True,
            "slater_a": 1.45, "eta_extra": 0.12, "alpha": 8.0,
            "rep_k": 0.0, "c6": 0.0, "sqrt_q": 1.5, "ct_c": 0.20, "chi": 0.30,
        },
    }


def default_mgo_water_template() -> dict:
    """Minimal explicit template for rocksalt MgO + H2O interface (or use
    `build_interface_overlay_template(frames, default_mgo_water_solid_types())` to auto-generate
    every solid-solid and solid-solvent pair + Chebyshev radial + Legendre 3-body + 2-channel EAM)."""
    return {
        "format": "shellff-solid-overlay",
        "format_version": 1,
        "name": "mgo_water_overlay",
        "solid_types": default_mgo_water_solid_types(),
        "element_map": {"12": "Mg_s", "8": "O_s"},
        "pair_overrides": [
            {
                "types": ["Mg_s", "O_s"],
                "a_ev": 1100.0, "rho_ang": 0.30, "c6_ev_a6": 5.0, "r0_damp_ang": 1.5,
                "radial_alpha": 2.0, "radial_coeffs_ev": [0.0, 0.0, 0.0, 0.0],
                "r_on_ang": 5.0, "r_cut_ang": 7.0,
            },
            {
                "types": ["O_s", "O_s"],
                "a_ev": 900.0, "rho_ang": 0.22, "c6_ev_a6": 20.0, "r0_damp_ang": 1.8,
                "radial_alpha": 2.0, "radial_coeffs_ev": [0.0, 0.0, 0.0, 0.0],
                "r_on_ang": 5.0, "r_cut_ang": 7.0,
            },
            {
                "types": ["Mg_s", "Ow"],
                "a_ev": 800.0, "rho_ang": 0.29, "c6_ev_a6": 8.0, "r0_damp_ang": 1.6,
                "radial_alpha": 2.0, "radial_coeffs_ev": [0.0, 0.0, 0.0, 0.0],
                "r_on_ang": 5.0, "r_cut_ang": 7.0,
            },
            {
                "types": ["O_s", "Hw"],
                "a_ev": 280.0, "rho_ang": 0.26, "c6_ev_a6": 2.0, "r0_damp_ang": 1.4,
                "radial_alpha": 2.0, "radial_coeffs_ev": [0.0, 0.0, 0.0, 0.0],
                "r_on_ang": 5.0, "r_cut_ang": 7.0,
            },
        ],
        "three_body": [
            {
                "center": "Mg_s", "nbr1": "O_s", "nbr2": "O_s",
                "lambda_ev": 2.0, "cos0": 0.0, "ang_coeffs_ev": [0.0, 0.0, 0.0, 0.0],
                "gamma1_ang": 1.1, "rcut1_ang": 3.0, "gamma2_ang": 1.1, "rcut2_ang": 3.0,
            }
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit a ShellFF solid/interface overlay from extxyz or synthetic demo.")
    ap.add_argument("--extxyz", type=Path, default=None, help="Optional ASE extxyz trajectory with energy/forces/stress.")
    ap.add_argument("--out", type=Path, default=None, help="Optional output path for fitted overlay JSON.")
    args = ap.parse_args()

    template = default_mgo_water_template()
    if args.extxyz is not None:
        atoms_list = ase_read(str(args.extxyz), index=":")
        frames = [SolidFrame.from_ase(a) for a in atoms_list]
    else:
        # Self-contained synthetic demonstration (replace with DFT / UMA / OrbMol frames)
        truth = default_mgo_water_template()
        truth["pair_overrides"][0]["a_ev"] = 1480.0
        truth["pair_overrides"][0]["rho_ang"] = 0.288
        truth["pair_overrides"][1]["c6_ev_a6"] = 32.0
        truth["three_body"][0]["lambda_ev"] = 4.5
        rng = np.random.default_rng(7)
        frames = []
        for s in (0.95, 0.98, 1.00, 1.03, 1.07, 1.11):
            at = bulk("MgO", "rocksalt", a=4.21 * s, cubic=True)
            pos = at.get_positions() + rng.normal(0.0, 0.05, size=(len(at), 3))
            cell = at.cell.array @ (np.eye(3) + rng.normal(0.0, 0.01, size=(3, 3)))
            eng = ShellffEngine(overlay=truth).setup(at.numbers, pos, charge=0, cell=cell)
            r = eng.compute(pos, cell=cell, pbc_method="direct", pcg_tol=1e-11)
            frames.append(SolidFrame(
                z=at.numbers, pos=pos, cell=cell,
                energy=r["energy"], forces=r["forces"], stress=r["stress"], charges=r["charges"],
            ))

    fit = fit_solid_overlay(frames, template, fit_c6=True, fit_morse=False, max_iter=150, verbose=True)
    if args.out is not None:
        save_overlay(fit["overlay"], args.out)
        print(f"Saved fitted overlay -> {args.out}")

    # Quick ASE calculator usage check with SPME
    mgo = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    mgo.calc = ShellffCalculator(overlay=fit["overlay"], pbc_method="spme")
    print(f"MgO equilibrium E = {mgo.get_potential_energy():.4f} eV, "
          f"stress = {np.round(mgo.get_stress() * 160.21766, 2)} GPa, "
          f"q(Mg) = {mgo.get_charges()[0]:+.3f} e")


if __name__ == "__main__":
    main()
