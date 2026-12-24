"""Check single-trajectory CUDA water r-RESPA against strict same-frame PCG.

From the repository root with a CUDA wheel installed, run
python benchmarks/validate_cuda_respa.py benchmarks/cuda_water/start.extxyz
"""

import argparse
from time import perf_counter

import numpy as np
from ase import units

from periodic_md import TIMESTEP_FS, nacl_trajectory
from shellff.md import ShellffCudaMD


def reference(path, spacing):
    return nacl_trajectory(path, "cuda", respa_inner=1, spme_grid_spacing=spacing, pcg_tol=1e-10).atoms


def check(path, inner, samples, interval, spacing, fine, *, langevin, xl_kappa, block):
    atoms = reference(path, spacing)
    ref = atoms if fine == spacing else reference(path, fine)
    ions = atoms.numbers > 8
    if not ions.any():
        raise ValueError("expected a water and NaCl frame")
    initial_energy = atoms.get_total_energy()
    options = {} if inner == 1 else dict(inner_steps=inner, water_predictor=True)
    if langevin:
        options.update(temperature_K=300, friction=0.01 / units.fs, seed=10)
    sim = ShellffCudaMD(
        atoms, TIMESTEP_FS * inner * units.fs, mixed=True, spme_grid_spacing=spacing,
        xl_kappa=xl_kappa, xl_charge_tol=1e-3, pcg_tol=1e-10, electric_field=[0, 0, 0.01], **options,
    )
    print(f"inner={inner} atoms={len(atoms)} spacing={spacing} reference={fine} "
          f"langevin={langevin} xl_kappa={xl_kappa}", flush=True)
    metrics = ("net_e", "dq_e", "dq_ion_e", "force_rmse", "ion_force_rmse", "df_max",
               "dE_meV_per_atom", "temperature_K")
    print("Columns after residual", *metrics)
    errors = []
    elapsed = 0.
    frame = sim.run(0)
    for i in range(samples + 1):
        if i:
            start = perf_counter()
            for _ in range(interval // block):
                frame = sim.run(block // inner)
            elapsed += perf_counter() - start
        if frame["step"] * inner != i * interval or not frame["max_residual"] <= 1e-3:
            raise RuntimeError("Unexpected trajectory length or XL residual")
        atoms.positions = frame["positions"]
        if ref is not atoms:
            ref.positions = atoms.positions
        atoms.set_velocities(frame["velocities"])
        net = abs(frame["charges"].sum())
        if not net < 1e-9:
            raise FloatingPointError("Total charge is not conserved")
        dq = abs(frame["charges"] - ref.get_charges())
        df = frame["forces"] - ref.get_forces()
        # Use one fixed, converged PCG operator at the production mesh
        # spacing for both endpoints of the energy comparison.
        de = 1000 * (atoms.get_total_energy() - initial_energy) / len(atoms)
        values = np.array([net, dq.max(), dq[ions].max(), np.mean(df**2)**0.5,
                           np.mean(df[ions]**2)**0.5, abs(df).max(), de, atoms.get_temperature()])
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite MD or reference result")
        errors.append(values)
        print(f"fs={i * interval * TIMESTEP_FS:g} outer={frame['step']} "
              f"fallbacks={frame['fallbacks']} residual={frame['charge_residual']:.7g} "
              + " ".join(f"{x:.7g}" for x in values),
              flush=True)
    print("max_abs", " ".join(f"{k}={v:.7g}" for k, v in zip(metrics, np.max(np.abs(errors), axis=0))))
    print(f"final_dE_meV_per_atom={errors[-1][-2]:.7g} fallbacks={frame['fallbacks']} "
          f"max_residual={frame['max_residual']:.7g} integrated={samples * interval} "
          f"full_evaluations={frame.get('force_evaluations', 'unavailable')} "
          f"md_s_including_snapshots={elapsed:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame")
    parser.add_argument("--inner", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--interval", type=int, default=384, help="inner steps between samples")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--block", type=int, help="inner steps per GPU readback (default: interval)")
    parser.add_argument("--langevin", action="store_true", help="300 K bath, 0.01/fs friction, seed 10")
    parser.add_argument("--xl-kappa", type=float, default=0.8)
    parser.add_argument("--spacing", type=float, default=0.65)
    parser.add_argument("--fine", type=float, default=0.35)
    args = parser.parse_args()
    if args.block is None:
        args.block = args.interval
    if min(args.interval, args.block, args.samples, *args.inner) < 1:
        parser.error("step and sample counts must be positive")
    if args.interval % args.block or any(args.block % n for n in args.inner):
        parser.error("--block must divide --interval and be divisible by every --inner value")
    for n in args.inner:
        check(args.frame, n, args.samples, args.interval, args.spacing, args.fine,
              langevin=args.langevin, xl_kappa=args.xl_kappa, block=args.block)
