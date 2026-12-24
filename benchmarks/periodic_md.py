"""Time a single ASE Velocity Verlet trajectory with periodic ShellFF water."""

import argparse
from statistics import mean, median
from time import perf_counter

import numpy as np
from ase import units
from ase.build import molecule
from ase.md.verlet import VelocityVerlet

from microsolvation_playground import chem, md
from shellff import ShellffCalculator


TIMESTEP_FS = 0.25


def water_trajectory(
    side: int, backend: str, *, pcg_tol=1e-9, charge_predict_tol=None, xl_charge_tol=None, xl_kappa=None
) -> VelocityVerlet:
    atoms = molecule("H2O", cell=[3.2] * 3, pbc=True).repeat((side,) * 3)
    atoms.set_masses(chem.masses(atoms.numbers))
    velocities = md.maxwell_boltzmann_velocities(atoms.numbers, atoms.positions, temp_k=150, seed=7)
    atoms.set_velocities(velocities / units.fs)
    atoms.calc = ShellffCalculator(
        # Each replicated water is a known neutral fragment.
        fragment_ids=np.repeat(np.arange(side**3), 3),
        formal_charges=np.zeros(len(atoms)),
        pbc_method="spme",
        pbc_backend=backend,
        spme_grid_spacing=0.65,
        warm_start_order=4,
        pcg_tol=pcg_tol,
        charge_predict_tol=charge_predict_tol, xl_charge_tol=xl_charge_tol, xl_kappa=xl_kappa,
    )
    return VelocityVerlet(atoms, TIMESTEP_FS * units.fs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "cuda-mixed"), default="cuda-mixed")
    parser.add_argument("--side", type=int, default=10, help="waters per axis")
    parser.add_argument("--block", type=int, default=12, help="steps per timed block")
    parser.add_argument("--blocks", type=int, default=6, help="timed blocks after one warm-up block")
    parser.add_argument("--pcg-tol", type=float, default=1e-9)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--charge-predict-tol", type=float, help="enable the periodic charge predictor")
    mode.add_argument("--xl-charge-tol", type=float, help="enable extended charge dynamics with a residual guard")
    parser.add_argument("--xl-kappa", type=float, help="squared auxiliary frequency times timestep squared")
    args = parser.parse_args()
    if min(args.side, args.block, args.blocks) < 1:
        parser.error("--side, --block and --blocks must all be positive")

    if args.xl_kappa is not None and args.xl_charge_tol is None:
        parser.error("--xl-kappa requires --xl-charge-tol")
    dynamics = water_trajectory(
        args.side, args.backend, pcg_tol=args.pcg_tol, charge_predict_tol=args.charge_predict_tol,
        xl_charge_tol=args.xl_charge_tol, xl_kappa=args.xl_kappa,
    )
    atoms = dynamics.atoms
    print(f"backend={args.backend} atoms={len(atoms)} dt_fs={TIMESTEP_FS} warmup={args.block} "
          f"pcg_tol={args.pcg_tol} charge_predict_tol={args.charge_predict_tol} "
          f"xl_charge_tol={args.xl_charge_tol} xl_kappa={args.xl_kappa}", flush=True)
    start = perf_counter()
    dynamics.run(args.block)
    print(f"warmup_s={perf_counter() - start:.3f}", flush=True)
    initial = atoms.get_total_energy()
    samples = []
    first_step = dynamics.nsteps
    timed_start = perf_counter()
    for _ in range(args.blocks):
        start = perf_counter()
        dynamics.run(args.block)
        samples.append((perf_counter() - start) / args.block)
        if not np.isfinite(atoms.get_total_energy()):
            raise FloatingPointError("Non-finite total energy")

    elapsed = perf_counter() - timed_start
    steps = dynamics.nsteps - first_step
    if steps != args.blocks * args.block:
        raise RuntimeError(f"Only {steps} steps completed")
    # Throughput includes all timed blocks, including slow steps and energy checks.
    rate = steps / elapsed
    print(
        f"steps={steps} elapsed_s={elapsed:.4f} mean_ms_per_step={1000 * mean(samples):.3f} "
        f"median_ms_per_step={1000 * median(samples):.3f} "
        f"range_ms={1000 * min(samples):.3f}..{1000 * max(samples):.3f} "
        f"steps_per_s={rate:.2f} ns_per_day={0.0864 * TIMESTEP_FS * rate:.3f} "
        f"final_dE_meV_per_atom={1000 * (atoms.get_total_energy() - initial) / len(atoms):.6f}"
    )


if __name__ == "__main__":
    main()
