"""Time one continuous ASE or GPU-resident trajectory of periodic water or NaCl solution."""

import argparse
from collections import Counter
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
    side: int, backend: str, *, pcg_tol=1e-9, charge_predict_tol=None, xl_charge_tol=None,
    xl_kappa=None, respa_inner=1, spme_grid_spacing=0.65,
):
    atoms = molecule("H2O", cell=[3.2] * 3, pbc=True).repeat((side,) * 3)
    atoms.set_masses(chem.masses(atoms.numbers))
    velocities = md.maxwell_boltzmann_velocities(atoms.numbers, atoms.positions, temp_k=150, seed=7)
    atoms.set_velocities(velocities / units.fs)
    atoms.new_array("fragment_id", np.repeat(np.arange(side**3), 3))
    atoms.new_array("formal_q", np.zeros(len(atoms)))
    atoms.calc = ShellffCalculator(
        fragment_ids=atoms.arrays["fragment_id"], formal_charges=atoms.arrays["formal_q"],
        pbc_method="spme",
        pbc_backend=backend,
        spme_grid_spacing=spme_grid_spacing,
        warm_start_order=4,
        pcg_tol=pcg_tol,
        charge_predict_tol=charge_predict_tol, xl_charge_tol=xl_charge_tol, xl_kappa=xl_kappa,
    )
    if respa_inner > 1:
        from shellff.md import ShellffRESPA

        return ShellffRESPA(atoms, TIMESTEP_FS * respa_inner * units.fs, inner_steps=respa_inner)
    return VelocityVerlet(atoms, TIMESTEP_FS * units.fs)


def nacl_trajectory(path, backend, *, respa_inner, spme_grid_spacing=0.45, **solver):
    """Replicate the first frame from examples/nacl_field_md.py into a 3x3x2 cell."""
    from ase.io import read
    from ase.md.langevin import Langevin

    original = read(path, index=0)
    ids = original.arrays["fragment_id"]
    atoms = original.repeat((3, 3, 2))
    # Fragment IDs in different copies must be independent.
    fragments = atoms.arrays["fragment_id"] + np.repeat(np.arange(18) * (ids.max() + 1), len(ids))
    atoms.set_array("fragment_id", fragments)
    atoms.set_masses(chem.masses(atoms.numbers))
    velocities = md.maxwell_boltzmann_velocities(atoms.numbers, atoms.positions, temp_k=300, seed=8)
    atoms.set_velocities(velocities / units.fs)
    atoms.calc = ShellffCalculator(
        fragment_ids=fragments, formal_charges=atoms.arrays["formal_q"],
        pbc_method="spme", pbc_backend=backend, spme_grid_spacing=spme_grid_spacing, warm_start_order=4,
        electric_field=[0.0, 0.0, 0.01], **solver,
    )
    bath = dict(temperature_K=300, friction=0.01 / units.fs, rng=np.random.default_rng(10))
    dt = TIMESTEP_FS * respa_inner * units.fs
    if respa_inner > 1:
        from shellff.md import ShellffRESPA

        return ShellffRESPA(atoms, dt, inner_steps=respa_inner, **bath)
    return Langevin(atoms, dt, fixcm=False, **bath)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "cuda-mixed"), default="cuda-mixed")
    parser.add_argument("--cuda-md", action="store_true", help="run the resident water/ion engine")
    parser.add_argument("--nve", action="store_true", help="use velocity Verlet also for NaCl")
    system = parser.add_mutually_exclusive_group()
    system.add_argument("--side", type=int, default=10, help="waters per axis")
    system.add_argument("--nacl-frame", help="replicate a NaCl example trajectory 3x3x2 at +0.01 V/Å")
    parser.add_argument("--block", type=int, default=12, help="steps per timed block")
    parser.add_argument("--warmup", type=int, help="outer steps before timing (default: one block)")
    parser.add_argument("--water-predictor", action="store_true",
                        help="predict water charge response for CUDA r-RESPA (experimental)")
    parser.add_argument("--respa-inner", type=int, default=1,
                        help="intramolecular substeps per outer force evaluation (0.25 fs each)")
    parser.add_argument("--blocks", type=int, default=6, help="timed blocks after one warm-up block")
    parser.add_argument("--pcg-tol", type=float, default=1e-9)
    parser.add_argument("--spme-grid-spacing", type=float,
                        help="target spacing in Å (default 0.45 for NaCl, 0.65 for pure water)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--charge-predict-tol", type=float, help="enable the periodic charge predictor")
    mode.add_argument("--xl-charge-tol", type=float, help="enable extended charge dynamics with a residual guard")
    parser.add_argument("--xl-kappa", type=float, help="squared auxiliary frequency times timestep squared")
    args = parser.parse_args()
    if args.warmup is None:
        args.warmup = args.block
    if min(args.side, args.block, args.blocks, args.respa_inner, args.warmup) < 1:
        parser.error("--side, --block, --blocks, --warmup and --respa-inner must all be positive")

    if args.water_predictor and (not args.cuda_md or args.respa_inner < 2):
        parser.error("--water-predictor requires --cuda-md and --respa-inner >= 2")
    if args.cuda_md:
        if args.backend == "cpu" or args.charge_predict_tol is not None:
            parser.error("--cuda-md requires a CUDA backend and XL dynamics")
        if args.xl_charge_tol is None:
            args.xl_charge_tol = 1e-3
        if args.xl_kappa is None:
            args.xl_kappa = 0.8
    if args.nve and not args.cuda_md and args.respa_inner != 1:
        parser.error("--nve requires --respa-inner 1")
    if args.xl_kappa is not None and args.xl_charge_tol is None:
        parser.error("--xl-kappa requires --xl-charge-tol")
    spacing = args.spme_grid_spacing
    if spacing is None:
        spacing = 0.45 if args.nacl_frame else 0.65
    if not 0 < spacing < np.inf:
        parser.error("--spme-grid-spacing must be finite and positive")
    factory = nacl_trajectory if args.nacl_frame else water_trajectory
    dynamics = factory(
        args.nacl_frame or args.side, args.backend, pcg_tol=args.pcg_tol,
        charge_predict_tol=args.charge_predict_tol, xl_charge_tol=args.xl_charge_tol,
        xl_kappa=args.xl_kappa, respa_inner=args.respa_inner, spme_grid_spacing=spacing,
    )
    atoms = dynamics.atoms
    dt_fs = TIMESTEP_FS * args.respa_inner
    if args.cuda_md:
        from shellff.md import ShellffCudaMD

        bath = {}
        if args.nacl_frame and not args.nve:
            bath = dict(temperature_K=300, friction=0.01 / units.fs, seed=10)
        dynamics = ShellffCudaMD(
            atoms, dt_fs * units.fs, mixed=args.backend == "cuda-mixed",
            inner_steps=args.respa_inner, water_predictor=args.water_predictor,
            electric_field=[0., 0., 0.01 if args.nacl_frame else 0.],
            spme_grid_spacing=spacing,
            pcg_tol=args.pcg_tol, xl_charge_tol=args.xl_charge_tol,
            xl_kappa=args.xl_kappa, **bath,
        )
    elif args.nve:
        dynamics = VelocityVerlet(atoms, dt_fs * units.fs)
    print(f"engine={type(dynamics).__name__} backend={args.backend} atoms={len(atoms)} dt_fs={dt_fs} inner={args.respa_inner} warmup={args.warmup} "
          f"spme_grid_spacing={spacing} pcg_tol={args.pcg_tol} charge_predict_tol={args.charge_predict_tol} "
          f"xl_charge_tol={args.xl_charge_tol} xl_kappa={args.xl_kappa} water_predictor={args.water_predictor}", flush=True)
    start = perf_counter()
    warmup = dynamics.run(args.warmup)
    print(f"warmup_s={perf_counter() - start:.3f}", flush=True)
    initial = None if args.cuda_md else atoms.get_total_energy()
    samples = []
    counts = Counter()

    def count_mode():
        counts[atoms.calc.results.get("charge_prediction", "pcg")] += 1

    if not args.cuda_md:
        dynamics.attach(count_mode, interval=1)
    first_step = dynamics.nsteps
    timed_start = perf_counter()
    for _ in range(args.blocks):
        start = perf_counter()
        frame = dynamics.run(args.block)
        samples.append((perf_counter() - start) / args.block)
        if args.cuda_md:
            if not np.isfinite(frame["forces"]).all() or abs(frame["charges"].sum()) > 1e-9:
                raise FloatingPointError("Invalid forces or total charge")
        elif not np.isfinite(atoms.get_total_energy()):
            raise FloatingPointError("Non-finite total energy")

    elapsed = perf_counter() - timed_start
    steps = dynamics.nsteps - first_step
    if steps != args.blocks * args.block:
        raise RuntimeError(f"Only {steps} steps completed")
    # Throughput includes all timed blocks, including slow steps and energy checks.
    rate = steps / elapsed
    if args.cuda_md:
        evaluations = frame["force_evaluations"] - warmup["force_evaluations"]
        diagnostic = (f"force_evaluations={evaluations} full_evals_per_s={evaluations / elapsed:.2f} "
                      f"propagated_total={frame['propagated']} fallbacks_total={frame['fallbacks']} "
                      f"max_residual={frame['max_residual']:.6g}")
    else:
        print(f"solver_frames={dict(counts)}")
        diagnostic = f"final_dE_meV_per_atom={1000 * (atoms.get_total_energy() - initial) / len(atoms):.6f}"
    print(
        f"steps={steps} elapsed_s={elapsed:.4f} mean_ms_per_step={1000 * mean(samples):.3f} "
        f"median_ms_per_step={1000 * median(samples):.3f} "
        f"range_ms={1000 * min(samples):.3f}..{1000 * max(samples):.3f} "
        f"outer_steps_per_s={rate:.2f} inner_steps_per_s={rate * args.respa_inner:.2f} "
        f"simulated_fs={steps * dt_fs:g} ns_per_day={0.0864 * dt_fs * rate:.3f} "
        f"{diagnostic}"
    )


if __name__ == "__main__":
    main()
