"""Compare three fields from one initial NaCl(aq) configuration and velocity set.

The short defaults exercise analysis and charge conservation. They do not
establish equilibration, crystallization or a steady-state mobility.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import Atoms, units
from ase.build import molecule
from ase.io import write
from ase.md.langevin import Langevin
from ase.optimize import FIRE
from microsolvation_playground import chem, md
from shellff import ShellffCalculator


DT_FS = 0.25
TEMPERATURE_K = 300
PAIRS = 4
CONTACT_A = 3.5  # Geometric Na-Cl contact criterion for this example.


def make_solution(seed):
    rng = np.random.default_rng(seed)
    side = 13.8
    sites = (np.indices((4, 4, 4)).reshape(3, -1).T + 0.5) * (side / 4)
    rng.shuffle(sites)
    n_water = len(sites) - 2 * PAIRS
    water = molecule("H2O").positions
    atoms = Atoms(cell=[side] * 3, pbc=True)
    for oxygen in sites[:n_water]:
        # Random rigid orientation of each water about O.
        axes, r = np.linalg.qr(rng.normal(size=(3, 3)))
        axes *= np.sign(np.diag(r))
        axes[:, 0] *= np.linalg.det(axes)
        atoms.extend(Atoms("OH2", positions=oxygen + (water - water[0]) @ axes))
    atoms.extend(Atoms(["Na"] * PAIRS + ["Cl"] * PAIRS, positions=sites[n_water:]))
    atoms.set_masses(chem.masses(atoms.numbers))
    fragments = np.r_[np.repeat(np.arange(n_water), 3), np.arange(n_water, len(sites))]
    formal = np.r_[np.zeros(3 * n_water), np.ones(PAIRS), -np.ones(PAIRS)]
    atoms.new_array("fragment_id", fragments)
    atoms.new_array("formal_q", formal)
    return atoms


def calculator(atoms, field, backend, charge_predict_tol=None, xl_charge_tol=None, xl_kappa=None,
               *, spme_grid_spacing=0.45):
    return ShellffCalculator(
        charge=0, fragment_ids=atoms.arrays["fragment_id"], formal_charges=atoms.arrays["formal_q"],
        pbc_method="spme", pbc_backend=backend, spme_grid_spacing=spme_grid_spacing,
        pcg_tol=1e-10, warm_start_order=4, electric_field=[0.0, 0.0, field],
        charge_predict_tol=charge_predict_tol, xl_charge_tol=xl_charge_tol, xl_kappa=xl_kappa,
    )


def dynamics(atoms, seed, friction=0.01):
    return Langevin(atoms, timestep=DT_FS * units.fs, temperature_K=TEMPERATURE_K,
                    friction=friction / units.fs, fixcm=False, rng=np.random.default_rng(seed))


def contacts(positions, length):
    # Minimum images in this cubic box. A connected component counts ions.
    na, cl = np.split(positions, 2)
    delta = na[:, None, :] - cl[None, :, :]
    delta -= length * np.rint(delta / length)
    distances = np.linalg.norm(delta, axis=2)
    pairs = np.argwhere(distances < CONTACT_A)
    labels = np.arange(len(positions))
    for i, j in pairs:
        labels[labels == labels[len(na) + j]] = labels[i]
    return distances.min(), len(pairs), np.bincount(labels).max()


def run_branch(start, field, args, destination):
    atoms = start.copy()
    atoms.calc = calculator(
        atoms, field, args.backend, args.charge_predict_tol, args.xl_charge_tol, args.xl_kappa,
        spme_grid_spacing=args.spme_grid_spacing,
    )
    dt_fs = DT_FS * args.respa_inner
    if args.cuda_md:
        from shellff.md import ShellffCudaMD

        dyn = ShellffCudaMD(
            atoms, dt_fs * units.fs, mixed=args.backend == "cuda-mixed",
            inner_steps=args.respa_inner, water_predictor=args.water_predictor,
            temperature_K=TEMPERATURE_K, friction=0.01 / units.fs, seed=args.seed + 3,
            electric_field=[0.0, 0.0, field], xl_charge_tol=args.xl_charge_tol,
            spme_grid_spacing=args.spme_grid_spacing,
            xl_kappa=0.8 if args.xl_kappa is None else args.xl_kappa,
        )
    elif args.respa_inner == 1:
        dyn = dynamics(atoms, args.seed + 3)
    else:
        from shellff.md import ShellffRESPA

        dyn = ShellffRESPA(
            atoms, dt_fs * units.fs, inner_steps=args.respa_inner,
            temperature_K=TEMPERATURE_K, friction=0.01 / units.fs,
            rng=np.random.default_rng(args.seed + 3),
        )
    ids = atoms.arrays["fragment_id"]
    waters = (len(atoms) - 2 * PAIRS) // 3
    names = [f"{species}_{i + 1}_e" for species, count in
             (("H2O", waters), ("Na", PAIRS), ("Cl", PAIRS)) for i in range(count)]
    destination.mkdir()
    started = perf_counter()
    with (destination / "trajectory.extxyz").open("w") as xyz, (destination / "charges.csv").open(
        "w", newline=""
    ) as data:
        rows = csv.writer(data)
        track_solver = args.charge_predict_tol is not None or args.xl_charge_tol is not None
        diagnostics = ("pcg_iters", "charge_prediction", "charge_residual") if track_solver else ()
        if args.cuda_md:
            diagnostics = ("inner_step", "force_evaluations", "propagated", "fallbacks",
                           "charge_residual", "max_residual")
        rows.writerow(["time_fs", "Ez_V_per_A", "temperature_K", "total_e", "min_NaCl_A",
                       "contacts", "largest_cluster_ions", "mean_Na_dz_A", "mean_Cl_dz_A", *names, *diagnostics])

        def sample():
            q = atoms.get_charges()
            if not np.all(np.isfinite(q)) or abs(q.sum()) > 1e-9:
                raise RuntimeError(f"Invalid total charge at step {dyn.nsteps}")
            fragment_q = np.bincount(ids, weights=q)
            time_fs = dyn.nsteps * dt_fs
            # Keep transport coordinates unwrapped. Only contacts use minimum images.
            ions = atoms.positions[-2 * PAIRS:]
            dz = ions[:, 2] - start.positions[-2 * PAIRS:, 2]
            stats = atoms.info if args.cuda_md else atoms.calc.results
            rows.writerow([time_fs, field, atoms.get_temperature(), q.sum(),
                           *contacts(ions, atoms.cell[0, 0]), dz[:PAIRS].mean(), dz[PAIRS:].mean(),
                           *fragment_q, *(stats[k] for k in diagnostics)])
            frame = atoms.copy()
            frame.info.update(time_fs=time_fs, Ez_V_per_A=field)
            frame.new_array("partial_q", q)
            write(xyz, frame, format="extxyz", write_results=False,
                  columns=["symbols", "positions", "fragment_id", "formal_q", "partial_q"])

        if args.cuda_md:
            atoms = dyn.get_atoms()
            sample()
            while dyn.nsteps < args.steps:
                atoms = dyn.get_atoms(min(args.stride, args.steps - dyn.nsteps))
                sample()
        else:
            dyn.attach(sample, interval=args.stride)
            dyn.run(args.steps)
            if dyn.nsteps % args.stride:
                sample()
    elapsed = perf_counter() - started
    print(
        f"{destination}  Ez={field:+g} V/Å  t={dyn.nsteps * dt_fs:g} fs  "
        f"{dyn.nsteps} outer steps in {elapsed:.3f} s  {dyn.nsteps / elapsed:.2f} outer steps/s  "
        f"{dyn.nsteps * args.respa_inner / elapsed:.2f} inner steps/s including output",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--backend", choices=("cpu", "cuda", "cuda-mixed"), default="cpu")
    parser.add_argument("--cuda-md", action="store_true",
                        help="GPU-resident ShellFF water/ion BAOAB branches with guarded XL")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=400, help="outer steps per field branch")
    parser.add_argument("--water-predictor", action="store_true",
                        help="predict water charge response for CUDA r-RESPA (experimental)")
    parser.add_argument("--respa-inner", type=int, default=1,
                        help="intramolecular substeps per outer step (0.25 fs each), after warmup")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--field", type=float, default=0.01, help="magnitude in V/Å")
    parser.add_argument("--spme-grid-spacing", type=float, default=0.45,
                        help="target spacing in Å for relaxation, warmup and production (default 0.45)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--charge-predict-tol", type=float, help="predict and correct the charge state")
    mode.add_argument("--xl-charge-tol", type=float, help="propagate auxiliary charges and dipoles")
    parser.add_argument("--xl-kappa", type=float, help="squared auxiliary frequency times timestep squared")
    args = parser.parse_args()
    if args.water_predictor and (not args.cuda_md or args.respa_inner < 2):
        parser.error("--water-predictor requires --cuda-md and --respa-inner >= 2")
    if args.cuda_md:
        if args.backend == "cpu" or args.charge_predict_tol is not None:
            parser.error("--cuda-md requires a CUDA backend and XL dynamics")
        if args.xl_charge_tol is None:
            args.xl_charge_tol = 1e-3
    if args.warmup < 0 or min(args.steps, args.stride, args.respa_inner) < 1 or not 0 < args.field < np.inf:
        parser.error("Use nonnegative warmup, positive steps, stride and --respa-inner, and a finite positive field.")
    if args.charge_predict_tol is not None and not 1e-10 <= args.charge_predict_tol < 1:
        parser.error("--charge-predict-tol must be in [1e-10, 1)")
    if args.xl_charge_tol is not None and not 1e-10 <= args.xl_charge_tol < 1:
        parser.error("--xl-charge-tol must be in [1e-10, 1)")
    if args.xl_kappa is not None and (args.xl_charge_tol is None or not 0 < args.xl_kappa < 4):
        parser.error("--xl-kappa requires --xl-charge-tol and must be in (0, 4)")
    if not 0 < args.spme_grid_spacing < np.inf:
        parser.error("--spme-grid-spacing must be finite and positive")
    args.out.mkdir(parents=True, exist_ok=False)
    start = make_solution(args.seed)
    start.calc = calculator(start, 0.0, args.backend, spme_grid_spacing=args.spme_grid_spacing)
    # Reduce initial packing forces before assigning thermal velocities.
    FIRE(start, logfile=None, maxstep=0.08).run(fmax=0.15, steps=120)
    start.calc.reset_warm_start()
    start.set_velocities(md.maxwell_boltzmann_velocities(
        start.numbers, start.positions, temp_k=TEMPERATURE_K, seed=args.seed + 1
    ) / units.fs)
    if args.warmup:
        dynamics(start, args.seed + 2, friction=0.03).run(args.warmup)
    print(f"Initial branch temperature {start.get_temperature():.1f} K", flush=True)
    for name, field in [("zero", 0.0), ("plus", args.field), ("minus", -args.field)]:
        run_branch(start, field, args, args.out / name)


if __name__ == "__main__":
    main()
