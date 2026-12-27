"""Comprehensive parity, NVE conservation, and speedup benchmark for ShellffCudaMD on g01 cuda:0.

Tests:
1. MgO(100) + 48 H2O (272 atoms, slab_axis='z', E_z=+0.20 V/A, FixAtoms, ionic solid overlay)
2. MgO(100) + 192 H2O (1,088 atoms, wide 8x4 slab, slab_axis='z', E_z=+0.20 V/A, FixAtoms)
3. NaCl + 1,008 H2O (3,168 atoms, E_z=+0.01 V/A): exact 4-grid vs order-4 vs 1-grid turbo + inner=1..4
"""
from __future__ import annotations

import time
import numpy as np
from ase import Atoms, units
from ase.constraints import FixAtoms
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from shellff import ShellffCalculator
from shellff.md import ShellffCudaMD


def build_mgo_water(nx: int = 4, ny: int = 4, nz_w: int = 3):
    a = 4.21
    Lx, Ly = nx * a, ny * a
    Lz = max(19.0, 6.9 + nz_w * 3.0 + 5.5)
    z_n, pos, st = [], [], []
    for L in range(2):
        zz = 2.0 + L * 0.5 * a
        sh = 0.5 * a if L % 2 else 0.0
        for ix in range(nx):
            for iy in range(ny):
                for x, y in [(sh, 0.0), (0.5 * a - sh, 0.5 * a)]:
                    z_n.append(12)
                    pos.append([ix * a + x % a, iy * a + y % a, zz])
                    st.append("Mg_s")
                for x, y in [(0.5 * a - sh, 0.0), (sh, 0.5 * a)]:
                    z_n.append(8)
                    pos.append([ix * a + x % a, iy * a + y % a, zz])
                    st.append("O_s")
    n_solid = len(z_n)
    rng = np.random.default_rng(7)
    for iz in range(nz_w):
        for ix in range(nx):
            for iy in range(ny):
                cx = (ix + 0.5) * a + rng.uniform(-0.2, 0.2)
                cy = (iy + 0.5) * a + rng.uniform(-0.2, 0.2)
                cz = 6.9 + iz * 3.0 + rng.uniform(-0.15, 0.15)
                z_n += [8, 1, 1]
                pos += [[cx, cy, cz], [cx + 0.76, cy, cz + 0.59], [cx - 0.76, cy, cz + 0.59]]
                st += ["_", "_", "_"]
    atoms = Atoms(numbers=z_n, positions=pos, cell=np.diag([Lx, Ly, Lz]), pbc=True)
    atoms.arrays["shellff_type"] = np.array(st, dtype="U8")
    fixed = [i for i in range(n_solid) if atoms.positions[i, 2] < 2.5]
    atoms.set_constraint(FixAtoms(indices=fixed))
    MaxwellBoltzmannDistribution(atoms, temperature_K=220.0, rng=np.random.default_rng(11))
    v = atoms.get_velocities()
    v[fixed] = 0.0
    atoms.set_velocities(v)
    return atoms, fixed


def kinetic_energy(masses, vel):
    return 0.5 * float(np.sum(masses[:, None] * vel * vel))


def bench_mgo(nx: int, ny: int, nz_w: int, title: str):
    print(f"\n=== {title} ===", flush=True)
    ov = "benchmarks/mgo_water/mgo_ionic_clean_overlay.json"
    atoms, fixed = build_mgo_water(nx, ny, nz_w)
    masses = atoms.get_masses()
    p0_fixed = atoms.positions[fixed].copy()

    configs = [
        ("GPU FP64 (inner=1, 0.25fs, o6)", dict(timestep=0.25 * units.fs, mixed=False, inner_steps=1, spme_grid_spacing=0.65, spme_order=6, r_cut_ewald=6.35, r_cut_disp=8.20)),
        ("GPU mixed (inner=2, 0.50fs, o6, 4g)", dict(timestep=0.50 * units.fs, mixed=True, inner_steps=2, water_predictor=True, spme_grid_spacing=0.65, spme_order=6, r_cut_ewald=6.35, r_cut_disp=8.20)),
        ("GPU mixed (inner=2, 0.50fs, o4, 4g)", dict(timestep=0.50 * units.fs, mixed=True, inner_steps=2, water_predictor=True, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=8.20)),
        ("GPU turbo (inner=2, 0.50fs, o4, 1g)", dict(timestep=0.50 * units.fs, mixed=True, inner_steps=2, water_predictor=True, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=8.20, fast_reciprocal=True)),
        ("GPU turbo (inner=3, 0.75fs, o4, 1g)", dict(timestep=0.75 * units.fs, mixed=True, inner_steps=3, water_predictor=True, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=8.20, fast_reciprocal=True)),
    ]
    for label, kw in configs:
        md = ShellffCudaMD(
            atoms, overlay=ov, slab_axis="z", electric_field=(0.0, 0.0, 0.20),
            pcg_tol=1e-10, xl_charge_tol=1e-3, xl_kappa=0.8, **kw,
        )
        r_start = md.run(40)  # warmup
        n_run = 1000
        t0 = time.perf_counter()
        res = md.run(n_run)
        el = time.perf_counter() - t0
        ms_out = el * 1000.0 / n_run
        ms_in = ms_out / kw["inner_steps"]
        dt_fs = kw["timestep"] / units.fs
        sim_ps = n_run * dt_fs * 1e-3
        ns_day = (sim_ps * 1e-3) / (el / 86400.0)
        fix_err = float(np.abs(res["positions"][fixed] - p0_fixed).max())

        # Exact CPU PCG parity & NVE drift check at endpoints
        ref_calc = ShellffCalculator(
            overlay=ov, pbc_method="spme", spme_grid_spacing=0.65, spme_order=6,
            r_cut_ewald=6.35, r_cut_disp=8.20, slab_axis="z",
            electric_field=(0.0, 0.0, 0.20), pcg_tol=1e-10,
        )
        a_s = atoms.copy(); a_s.set_positions(r_start["positions"]); a_s.calc = ref_calc
        e0 = a_s.get_potential_energy() + kinetic_energy(masses, r_start["velocities"])
        a_e = atoms.copy(); a_e.set_positions(res["positions"]); a_e.calc = ref_calc
        f_ref = a_e.get_forces(apply_constraint=False); q_ref = a_e.get_charges()
        e1 = a_e.get_potential_energy() + kinetic_energy(masses, res["velocities"])
        f_rmse = float(np.sqrt(np.mean((res["forces"] - f_ref) ** 2)))
        q_max = float(np.abs(res["charges"] - q_ref).max())
        de_mev = (e1 - e0) * 1000.0 / len(atoms)
        fb = res["fallbacks"]
        mres = res["max_residual"]
        print(
            f"  {label:38s} | {ms_out:6.3f} ms/out ({ms_in:6.3f} ms/in, {ns_day:7.1f} ns/d) | "
            f"fb={fb:2d} res={mres:.2e} | F_RMSE={f_rmse:.5f} dq={q_max:.5f} dE={de_mev:+.3f} meV/at fix={fix_err:.0e}",
            flush=True,
        )


def bench_water_3168():
    print("\n=== 3,168-atom NaCl + 1,008 H2O (RTX 6000 Ada cuda:0) ===", flush=True)
    w176 = read("benchmarks/cuda_water/start.extxyz")
    n_frag0 = int(w176.arrays["fragment_id"].max()) + 1
    w3168 = w176.repeat((3, 3, 2))
    w3168.arrays["fragment_id"] = np.concatenate([w176.arrays["fragment_id"] + rep * n_frag0 for rep in range(18)])
    w3168.arrays["formal_q"] = np.tile(w176.arrays["formal_q"], 18)
    MaxwellBoltzmannDistribution(w3168, temperature_K=300.0, rng=np.random.default_rng(8))
    masses = w3168.get_masses()

    configs = [
        ("Exact 4g o6 rc=8.47 rd=11.64 (in=1)", dict(timestep=0.25 * units.fs, inner_steps=1, water_predictor=False, spme_grid_spacing=0.65, spme_order=6, r_cut_ewald=None, r_cut_disp=None, fast_reciprocal=False)),
        ("Exact 4g o6 rc=8.47 rd=11.64 (in=3)", dict(timestep=0.75 * units.fs, inner_steps=3, water_predictor=True, spme_grid_spacing=0.65, spme_order=6, r_cut_ewald=None, r_cut_disp=None, fast_reciprocal=False)),
        ("Exact 4g o4 rc=6.35 rd=8.47  (in=3)", dict(timestep=0.75 * units.fs, inner_steps=3, water_predictor=True, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=8.47, fast_reciprocal=False)),
        ("Turbo 1g o4 rc=6.35 rd=8.47  (in=1)", dict(timestep=0.25 * units.fs, inner_steps=1, water_predictor=False, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=8.47, fast_reciprocal=True)),
        ("Turbo 1g o4 rc=6.35 rd=8.47  (in=3)", dict(timestep=0.75 * units.fs, inner_steps=3, water_predictor=True, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=8.47, fast_reciprocal=True)),
        ("Turbo 1g o4 rc=6.35 rd=6.35  (in=3)", dict(timestep=0.75 * units.fs, inner_steps=3, water_predictor=True, spme_grid_spacing=0.65, spme_order=4, r_cut_ewald=6.35, r_cut_disp=6.35, fast_reciprocal=True)),
        ("Turbo 1g o4 0.80A rc=6.35    (in=3)", dict(timestep=0.75 * units.fs, inner_steps=3, water_predictor=True, spme_grid_spacing=0.80, spme_order=4, r_cut_ewald=6.35, r_cut_disp=6.35, fast_reciprocal=True)),
    ]
    for label, kw in configs:
        md = ShellffCudaMD(
            w3168, mixed=True, electric_field=(0.0, 0.0, 0.01),
            pcg_tol=1e-10, xl_charge_tol=1e-3, xl_kappa=0.8, **kw,
        )
        r_start = md.run(48 // kw["inner_steps"])
        n_run = 1536 // kw["inner_steps"]
        t0 = time.perf_counter()
        res = md.run(n_run)
        el = time.perf_counter() - t0
        ms_out = el * 1000.0 / n_run
        ms_in = ms_out / kw["inner_steps"]
        dt_fs = kw["timestep"] / units.fs
        sim_ps = n_run * dt_fs * 1e-3
        ns_day = (sim_ps * 1e-3) / (el / 86400.0)

        # Reference exact CUDA FP64 PCG check at final frame
        ref_calc = ShellffCalculator(
            fragment_ids=w3168.arrays["fragment_id"], formal_charges=w3168.arrays["formal_q"],
            pbc_method="spme", pbc_backend="cuda", spme_grid_spacing=0.45, spme_order=6,
            electric_field=(0.0, 0.0, 0.01), pcg_tol=1e-10,
        )
        a_s = w3168.copy(); a_s.set_positions(r_start["positions"]); a_s.calc = ref_calc
        e0 = a_s.get_potential_energy() + kinetic_energy(masses, r_start["velocities"])
        a_e = w3168.copy(); a_e.set_positions(res["positions"]); a_e.calc = ref_calc
        f_ref = a_e.get_forces(apply_constraint=False); q_ref = a_e.get_charges()
        e1 = a_e.get_potential_energy() + kinetic_energy(masses, res["velocities"])
        f_rmse = float(np.sqrt(np.mean((res["forces"] - f_ref) ** 2)))
        q_max = float(np.abs(res["charges"] - q_ref).max())
        de_mev = (e1 - e0) * 1000.0 / len(w3168)
        fb = res["fallbacks"]
        mres = res["max_residual"]
        print(
            f"  {label:38s} | {ms_out:6.3f} ms/out ({ms_in:6.3f} ms/in, {ns_day:7.1f} ns/d) | "
            f"fb={fb:2d} res={mres:.2e} | F_RMSE={f_rmse:.5f} dq={q_max:.5f} dE={de_mev:+.3f} meV/at",
            flush=True,
        )


if __name__ == "__main__":
    bench_mgo(4, 4, 3, "1. MgO(100) + 48 H2O (272 atoms, slab_axis=z, E_z=+0.20 V/A, FixAtoms)")
    bench_mgo(8, 4, 6, "2. MgO(100) + 192 H2O (832 atoms, 8x4 wide slab, slab_axis=z, E_z=+0.20 V/A)")
    bench_water_3168()
