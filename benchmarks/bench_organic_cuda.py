"""Parity, NVE conservation, and 3,000-atom speed benchmark for general organic ShellffCudaMD on g01."""
from __future__ import annotations

import time
import numpy as np
from ase import Atoms, units
from ase.build import molecule
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from shellff import ShellffCalculator
from shellff.md import ShellffCudaMD


def make_dmso():
    # Pyramidal DMSO (CH3)2SO (10 atoms): S=O, C-S, C-H, methyl torsions, cn=3 S multipole
    return Atoms(
        "SOC2H6",
        positions=[
            [0.000, 0.000, 0.350],    # S
            [0.000, 1.440, 0.780],    # O
            [-1.360, -0.780, -0.580], # C1
            [1.360, -0.780, -0.580],  # C2
            [-1.380, -1.840, -0.320], # H
            [-2.290, -0.310, -0.250], # H
            [-1.250, -0.660, -1.660], # H
            [1.380, -1.840, -0.320],  # H
            [2.290, -0.310, -0.250],  # H
            [1.250, -0.660, -1.660],  # H
        ],
    )


def pack_liquid(mol: Atoms, nx: int, ny: int, nz: int, spacing: float, temp_k: float = 280.0, seed: int = 7) -> Atoms:
    rng = np.random.default_rng(seed)
    atoms = Atoms(cell=[nx * spacing, ny * spacing, nz * spacing], pbc=True)
    frags = []
    fid = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                m = mol.copy()
                m.positions -= m.positions.mean(axis=0)
                m.rotate(rng.uniform(0, 360), "x")
                m.rotate(rng.uniform(0, 360), "y")
                m.rotate(rng.uniform(0, 360), "z")
                shift = np.array([
                    (ix + 0.5) * spacing + rng.uniform(-0.2, 0.2),
                    (iy + 0.5) * spacing + rng.uniform(-0.2, 0.2),
                    (iz + 0.5) * spacing + rng.uniform(-0.2, 0.2),
                ])
                m.translate(shift)
                atoms += m
                frags.extend([fid] * len(m))
                fid += 1
    atoms.new_array("fragment_id", np.array(frags, dtype=np.int64))
    atoms.new_array("formal_q", np.zeros(len(atoms), dtype=np.float64))
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp_k, rng=np.random.default_rng(seed + 1))
    return atoms


def ke(masses, vel):
    return 0.5 * float(np.sum(masses[:, None] * vel * vel))


def check_parity(name: str, mol: Atoms, grid=(3, 3, 3), spacing=5.2, field=(0.0, 0.0, 0.01)):
    atoms = pack_liquid(mol, *grid, spacing=spacing, temp_k=260.0)
    masses = atoms.get_masses()
    print(f"\n=== Parity & NVE: {name} ({len(atoms)} atoms, cell={atoms.cell[0,0]:.1f} A) ===", flush=True)
    ref_calc = ShellffCalculator(
        fragment_ids=atoms.arrays["fragment_id"], formal_charges=atoms.arrays["formal_q"],
        pbc_method="spme", pbc_backend="cuda", spme_grid_spacing=0.45, spme_order=6,
        electric_field=field, pcg_tol=1e-10,
    )
    configs = [
        ("GPU FP64  (in=1, 0.25fs, o6)", dict(timestep=0.25 * units.fs, inner_steps=1, mixed=False, spme_grid_spacing=0.45, spme_order=6)),
        ("GPU mixed (in=1, 0.25fs, o6)", dict(timestep=0.25 * units.fs, inner_steps=1, mixed=True, spme_grid_spacing=0.45, spme_order=6)),
        ("GPU mixed (in=3, 0.75fs, o6)", dict(timestep=0.75 * units.fs, inner_steps=3, mixed=True, spme_grid_spacing=0.45, spme_order=6)),
    ]
    for label, kw in configs:
        md = ShellffCudaMD(atoms, electric_field=field, xl_charge_tol=1e-3, xl_kappa=0.8, **kw)
        r0 = md.run(10)
        n_steps = 120 // kw["inner_steps"]
        r1 = md.run(n_steps)
        a0 = atoms.copy(); a0.set_positions(r0["positions"]); a0.calc = ref_calc
        e0 = a0.get_potential_energy() + ke(masses, r0["velocities"])
        a1 = atoms.copy(); a1.set_positions(r1["positions"]); a1.calc = ref_calc
        f_ref = a1.get_forces(apply_constraint=False); q_ref = a1.get_charges()
        e1 = a1.get_potential_energy() + ke(masses, r1["velocities"])
        f_rmse = float(np.sqrt(np.mean((r1["forces"] - f_ref) ** 2)))
        q_max = float(np.max(np.abs(r1["charges"] - q_ref)))
        de_mev = (e1 - e0) * 1000.0 / len(atoms)
        print(
            f"  {label:30s} | fb={r1['fallbacks']:2d} res={r1['max_residual']:.2e} | "
            f"F_RMSE={f_rmse:.5f} eV/A dq={q_max:.5f} e dE={de_mev:+.3f} meV/at",
            flush=True,
        )


def bench_3000(name: str, mol: Atoms, grid, spacing: float):
    atoms = pack_liquid(mol, *grid, spacing=spacing, temp_k=300.0)
    print(f"\n=== 3,000-atom Speed Benchmark: {name} ({len(atoms)} atoms, cell={[round(x,1) for x in atoms.cell.lengths()]}) ===", flush=True)
    # 1. Quick CPU 4t single-eval timing (3 evals)
    cpu_calc = ShellffCalculator(
        fragment_ids=atoms.arrays["fragment_id"], formal_charges=atoms.arrays["formal_q"],
        pbc_method="spme", pbc_backend="cpu", spme_grid_spacing=0.65, spme_order=6,
        electric_field=(0.0, 0.0, 0.01), pcg_tol=1e-10,
    )
    a_cpu = atoms.copy(); a_cpu.calc = cpu_calc
    _ = a_cpu.get_forces()
    t0 = time.perf_counter()
    a_cpu.positions[0, 0] += 1e-4
    _ = a_cpu.get_forces()
    cpu_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  CPU SPME o6 (g01)                  | {cpu_ms:8.2f} ms/eval ({0.75e-6/(cpu_ms*1e-3/86400.0):.3f} ns/d @0.75fs)", flush=True)

    configs = [
        ("Exact 4g o6 flex  (in=1, 0.25fs, c=0)", dict(timestep=0.25 * units.fs, inner_steps=1, spme_grid_spacing=0.65, spme_order=6, r_cut_ewald=None, r_cut_disp=None, fast_reciprocal=False, constrain_xh=False, hmr_mass=None, corrector_steps=0, xl_charge_tol=2e-3)),
        ("Exact 4g o6 flex  (in=3, 0.75fs, c=2)", dict(timestep=0.75 * units.fs, inner_steps=3, spme_grid_spacing=0.65, spme_order=6, r_cut_ewald=None, r_cut_disp=None, fast_reciprocal=False, constrain_xh=False, hmr_mass=None, corrector_steps=2, xl_charge_tol=3e-3)),
        ("Exact 4g o4 flex  (in=3, 0.75fs, c=2)", dict(timestep=0.75 * units.fs, inner_steps=3, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=8.47, fast_reciprocal=False, constrain_xh=False, hmr_mass=None, corrector_steps=2, xl_charge_tol=3e-3)),
        ("Exact 4g o4 SHAKE (1.50fs, c=2)",       dict(timestep=1.50 * units.fs, inner_steps=1, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=8.47, fast_reciprocal=False, constrain_xh=True,  hmr_mass=None, corrector_steps=2, xl_charge_tol=5e-3)),
        ("Exact 4g o4 SHAKE (2.00fs, c=2)",       dict(timestep=2.00 * units.fs, inner_steps=1, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=8.47, fast_reciprocal=False, constrain_xh=True,  hmr_mass=3.0,  corrector_steps=2, xl_charge_tol=6e-3)),
        ("Turbo 1g o4 SHAKE (2.00fs, c=2)",       dict(timestep=2.00 * units.fs, inner_steps=1, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=6.35, fast_reciprocal=True,  constrain_xh=True,  hmr_mass=3.0,  corrector_steps=2, xl_charge_tol=6e-3)),
    ]
    ref_calc = ShellffCalculator(
        fragment_ids=atoms.arrays["fragment_id"], formal_charges=atoms.arrays["formal_q"],
        pbc_method="spme", pbc_backend="cuda", spme_grid_spacing=0.65, spme_order=6,
        electric_field=(0.0, 0.0, 0.01), pcg_tol=1e-10,
    )
    a_ref = atoms.copy(); a_ref.calc = ref_calc; _ = a_ref.get_forces()
    for label, kw in configs:
        md = ShellffCudaMD(
            atoms, mixed=True, electric_field=(0.0, 0.0, 0.01),
            temperature_K=300.0, friction=0.005 / units.fs, seed=42,
            pcg_tol=1e-10, xl_kappa=0.8, **kw,
        )
        md.run(40)
        n_run = 400
        t0 = time.perf_counter()
        res = md.run(n_run)
        el = time.perf_counter() - t0
        ms_out = el * 1000.0 / n_run
        dt_fs = kw["timestep"] / units.fs
        sim_ns = n_run * dt_fs * 1e-6
        ns_day = sim_ns / (el / 86400.0)
        days_1us = 1000.0 / ns_day
        speedup_cpu = cpu_ms / ms_out
        a_ref.set_positions(res["positions"])
        f_rmse = float(np.sqrt(np.mean((res["forces"] - a_ref.get_forces()) ** 2)))
        print(
            f"  {label:38s} | {ms_out:6.3f} ms/out | {ns_day:7.1f} ns/d ({days_1us:4.2f} d/us) | "
            f"{speedup_cpu:6.0f}x CPU | fb={res['fallbacks']:2d} res={res['max_residual']:.2e} F={f_rmse:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    check_parity("Ethanol (CH3CH2OH)", molecule("CH3CH2OH"), grid=(3, 3, 3), spacing=5.2)
    check_parity("DMSO ((CH3)2SO)", make_dmso(), grid=(3, 3, 3), spacing=5.4)
    check_parity("Acetone ((CH3)2CO)", molecule("CH3COCH3"), grid=(3, 3, 3), spacing=5.4)
    bench_3000("Liquid DMSO (300 mol)", make_dmso(), grid=(6, 5, 10), spacing=5.7)
    bench_3000("Liquid Ethanol (336 mol)", molecule("CH3CH2OH"), grid=(7, 6, 8), spacing=4.7)
