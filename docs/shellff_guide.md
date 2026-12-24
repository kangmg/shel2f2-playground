# ShellFF `2026.12.10` ("NA-ShellFF") — User Guide & Feature Reference

ShellFF is a **zero-topology, polarizable, charge-transfer universal force field** with a Rust core, optional CUDA acceleration, and Python and ASE bindings. It runs directly from raw atomic numbers and Cartesian coordinates (`.xyz` + optional total charge and optional 3×3 triclinic periodic `cell`) without requiring user-supplied bond tables, atom-type files, or topology setup.

---

## 1. Key Capabilities & Physics (`2026.12.10`, `shellff-typing-4`)

| Feature | Details |
|---|---|
| **General calculator** | 86 elements from H to Rn, 133 atom types in the default table |
| **GPU-resident MD** | [Flexible water with optional Na⁺ and Cl⁻](#gpu-resident-md-for-water-and-nacl) in a fixed orthorhombic periodic cell |
| **Zero-topology setup** | Automatic covalent fragment perception, valence-safe bond typing, formal charge assignment (including zwitterions, oxoanions, salts, divalent cations), and conformer-invariant `GraphReference` equilibria |
| **Electrostatics & Polarization** | Split-charge equilibration (SSQE) with geometry-dependent charge flux + Thole-damped induced dipoles + local-frame permanent dipoles ($\mu_\parallel$), axial traceless quadrupoles ($Q_{zz}$), and `cn == 2` out-of-plane / lone-pair quadrupoles ($Q_{\text{oo}}$) with exact analytical torques |
| **Intramolecular & Non-Bonded** | Unified 1–4 (`0.5`) / 1–5+ (`1.0`) Slater core penetration and 1–5+ Thole polarization; Morse bonds, Urey–Bradley/stretch-bend angles, Fourier torsions, out-of-plane wags; directional $\cos^4(\psi)$ halogen $\sigma$-hole CT (`Clc`/`Brc`/`Ic`); dispersion + exchange repulsion |
| **Run-Once 2D-Graph MPNN** | 3-layer $d=32$ 2D-Graph MPNN (`gnn.rs`, 22,704 weights) runs **once** at `setup()` (`< 0.2 ms`) to refine local chemical-environment parameters (`0.0 ms` overhead per `eval()`) |
| **3D Periodic Boundary Conditions** | Arbitrary triclinic cells, periodic fragment unwrapping, exact analytical forces & Voigt-6 stress tensor (`eV/Å³`); default **Direct Ewald** + opt-in **$O(N \log N)$ SPME** |
| **Large-System Scaling (Opt-In)** | Non-periodic: default **Exact** (cell-list + block-tiled Rayon), opt-in **$O(N)$ FMM** (`P=6` symmetric Dual-Tree), and opt-in **$O(N)$ Wolf/DSF Cutoff** |
| **MD Acceleration (Opt-In)** | Multi-step **Kolafa ASPC** warm-start extrapolation (`warm_start_order=2..6`) over dipoles + covalent & intermolecular CT edges, plus optional fixed-step **TCG** (`tcg_steps`) |

---

## 2. Quick Start

### 2.1 ASE `ShellffCalculator` (0D Clusters & 3D Periodic Cells)

`ShellffCalculator` automatically detects `atoms.pbc` (all `False` for 0D or all `True` for 3D triclinic PBC), supports exact analytical Voigt-6 stress (`atoms.get_stress()` in `eV/Å³`), and forwards any opt-in scaling or MD options (`pbc_method`, `far_field`, `warm_start_order`, `pcg_tol`, `tcg_steps`).

```python
from ase import Atoms
from ase.optimize import LBFGSLineSearch
from microsolvation_playground import ShellffCalculator

atoms = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
atoms.calc = ShellffCalculator(charge=0)

print("E (eV):", atoms.get_potential_energy())
print("F (eV/A):", atoms.get_forces())
print("Charges (e):", atoms.get_charges())
print("Dipole (e*A):", atoms.get_dipole_moment())

LBFGSLineSearch(atoms, logfile=None).run(fmax=0.01)
```

### 2.2 Native Python (`ShellffEngine`, No ASE Required)

```python
import numpy as np
from microsolvation_playground import ShellffEngine

# From .xyz file/string or raw (z, pos) arrays
eng = ShellffEngine.from_xyz("cluster.xyz", charge=0)
# eng = ShellffEngine.from_atoms(z, pos, charge=0, cell=cell)

res = eng.compute(eng.pos)
opt = eng.optimize(eng.pos, fmax=0.01, max_steps=500)
```

---

## 3. 3D Periodic Boundary Conditions (Direct Ewald & $O(N \log N)$ SPME)

Pass a `(3, 3)` lattice matrix `cell` (in Å, rows = lattice vectors $\mathbf{a}, \mathbf{b}, \mathbf{c}$) to `setup()`. Molecules straddling periodic faces are automatically detected and unwrapped for topology perception, while coordinates passed to `compute()` may be wrapped or unwrapped arbitrarily (exact wrapping invariance).

```python
import numpy as np
from microsolvation_playground.engines.shellff import ShellffEngine

# Triclinic or orthorhombic box (3x3 Angstrom, rows = a, b, c)
cell = np.array([[18.6, 0.0, 0.0], [0.0, 18.6, 0.0], [0.0, 0.0, 18.6]])
eng = ShellffEngine().setup(z, pos, charge=0, cell=cell)

# Default: Exact Direct Ewald (recommended for < ~500 atoms)
r_dir = eng.compute(pos)

# Opt-in: O(N log N) SPME (recommended for >= 500 atoms; 4.28x faster at 3,000 atoms)
r_spme = eng.compute(
    pos,
    pbc_method="spme",
    r_cut_ewald=7.5,          # real-space Ewald cutoff (A)
    r_cut_disp=9.0,           # real-space dispersion/XR cutoff (A)
    ewald_tol=1e-6,           # Ewald splitting tolerance
    spme_grid_spacing=0.65,   # target FFT mesh spacing (A)
    spme_order=6,             # 4 or 6 (6 recommended for permanent quadrupoles & smooth forces)
)

print("Energy (eV):", r_spme["energy"])
print("Forces (eV/A):", r_spme["forces"].shape)  # (N, 3)
print("Virial (eV):", r_spme["virial"].shape)    # (3, 3)
print("Stress (eV/A^3):", r_spme["stress"])      # Voigt-6: [xx, yy, zz, yz, xz, xy]
```

**Direct vs SPME Guide**:
- **`pbc_method="direct"` (default)**: Machine-precision Ewald reference; fastest for small unit cells (`< 500` atoms).
- **`pbc_method="spme"`**: Pure-Rust 3D FFT + B-spline SPME; beats Direct Ewald above `~500` atoms (`362 ms` vs `1,549 ms` at 3,000 atoms, `785 ms` at 6,084 atoms on 4 CPU threads) with **`0.0029 meV/atom`** energy and **`0.00008 eV/Å`** max force parity against Direct Ewald.
- For tighter SPME parity (`< 1e-4 eV` total), reduce `spme_grid_spacing` to `0.45–0.55` Å with `ewald_tol=1e-8`.

---

## 4. Large Non-Periodic Systems (`Exact`, `FMM`, `Wolf Cutoff`)

All three modes share the exact same short-range Slater/Thole/CT/dispersion/H-bond cell-list kernel (`fast_large.rs`) and differ only in how long-range electrostatics and polarization are evaluated:

```python
eng = ShellffEngine().setup(z, pos, charge=0)

# 1. Default Exact (all-pairs bare far-field, memory-free block-tiled Rayon)
r_exact = eng.compute(pos)

# 2. Opt-in O(N) Symmetric Cartesian FMM (P=6, exact P2P near-field)
r_fmm = eng.compute(pos, far_field="fmm", fmm_theta=0.45, fmm_leaf_size=24)

# 3. Opt-in O(N) Wolf / Damped-Shifted-Force spherical cutoff
r_cut = eng.compute(pos, far_field="cutoff", cutoff_rcut=12.0, cutoff_alpha=0.18)
```

| Mode | Scaling ($N \ge 1800$) | 3,000 at (4 thr) | 10,002 at (4 thr) | Accuracy vs Exact | Best Use Case |
|---|---:|---:|---:|---|---|
| **`exact`** *(default)* | $O(N^{1.75})$ | `465 ms` | `4,038 ms` | Exact (`0.0`) | `< 5,000` atoms, benchmarks, exact reference |
| **`fmm`** (`θ=0.45`) | **$O(N^{0.74})$** | `1,040 ms` | **`2,349 ms` (1.72×)** | `0.01–0.30 meV/at` | `≥ 5,000` atoms droplets/macromolecules needing full long-range $1/r$ physics |
| **`cutoff`** (`12 Å`) | **$O(N^{1.19})$** | **`284 ms` (1.64×)** | **`1,117 ms` (3.62×)** | Screened Wolf ($r_c=12$ Å) | Fast screening / relaxation / exploratory MD of `≥ 900` atoms |

---

## 5. Molecular Dynamics, ASPC Warm-Start & Dynamic IR

### 5.1 Accelerating MD with Kolafa ASPC & Optional TCG

During MD, atomic coordinates change smoothly between steps. Enabling `warm_start_order=4` extrapolates induced dipoles, covalent split charges, and persistent intermolecular CT edges across the last 4 steps, drastically cutting PCG iterations:

```python
# Reset history before starting a brand-new trajectory or jumping to an unrelated geometry
eng.model.reset_warm_start()

# Recommended preset A: Exact-conservation NVE MD (2.1–2.4x fewer PCG iters, identical NVE drift)
res = eng.compute(pos, warm_start_order=4, pcg_tol=1e-9)

# Recommended preset B: High-throughput NVT / NPT / fast NVE MD (fixed 3 iters, 1.5–2.0x wall-clock speedup)
res = eng.compute(pos, warm_start_order=4, tcg_steps=3)
```

> **Important**: Always call `eng.model.reset_warm_start()` when starting a new MD trajectory or switching to an unrelated conformer so stale history is not extrapolated across a discontinuous jump.

### CUDA backend for 3D periodic MD

Build the optional backend from the repository root on Linux with Rust, uv and the CUDA Toolkit installed. Set `CUDA_HOME` if the toolkit lives outside `/usr/local/cuda`. Activate a Python environment first. For a fresh checkout, `uv venv --python 3.12` followed by `source .venv/bin/activate` creates and activates one. The example targets an RTX 3080. Set `SHELLFF_CUDA_ARCH` for your GPU.

```bash
SHELLFF_CUDA_ARCH=sm_86 uv pip install --config-setting 'build-args=--features python,rayon,cuda-skip-miri' '.[ase]'
```

```python
from shellff import ShellffCalculator

atoms.calc = ShellffCalculator(
    pbc_method="spme",
    pbc_backend="cuda-mixed",
    spme_grid_spacing=0.65,
    warm_start_order=4,
    pcg_tol=1e-9,
)
```

`pbc_backend="cuda"` uses FP64. `"cuda-mixed"` evaluates the radial exchange and dispersion functions in FP32. Geometry, accumulation, electrostatics and the PCG solve stay in FP64. Direct Ewald keeps electrostatics on the CPU and only offloads exchange and dispersion.

With `pbc_method="spme"`, the GPU builds the real-space Ewald pair table and packs its coefficients into contiguous rows for the coupled PCG solve. Spline construction, spreading, cuFFT convolution, gathering and electrostatic force and stress derivatives run on the GPU. The mesh stays on the device. The same thread reuses CUDA buffers, FFT plans and the mesh influence function across steps. A change of cell, damping, grid dimensions or spline order invalidates the influence function. The CPU handles local frames, charge-transfer edges, hydrogen bonds, bonded terms and ASE integration.

CUDA SPME automatically fuses pair evaluation, charge and dipole fields, forces and virial for a propagated XL candidate with induced dipoles. This skips the global real-space pair table and reuses the force grid for the reciprocal fields. The host evaluates independent short-range and intramolecular terms while CUDA runs. A failed residual check discards the speculative electrostatics and rebuilds the full PCG operator.

Fixed cells with at least 128 atoms can reuse Verlet lists when every perpendicular cell width exceeds twice the corresponding cutoff plus twice the 1.5 bohr skin. The code rebuilds a list when any atom moves at least 0.75 bohr from its reference position or the cell or cutoff changes. Every step still applies the physical cutoffs. Smaller cells use explicit periodic images.

Run the [periodic MD benchmark](../benchmarks/periodic_md.py) from the repository root. These examples limit Rayon to two threads and OpenBLAS to one.

```bash
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python benchmarks/periodic_md.py --side 10 --block 16 --blocks 16
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python benchmarks/periodic_md.py --side 16 --block 8 --blocks 12
```

The two runs measure 3,000 and 12,288 atoms. Each follows one continuous ASE trajectory. The warmup includes setup and is reported separately. Throughput uses the total elapsed time for all subsequent blocks, including integration and energy checks. The median and range describe block averages. Use `--backend cpu` or `--backend cuda` to compare with the mixed-precision default. The initial water lattice is a timing fixture. Validate energy drift and observables on your equilibrated system before a long run.

### Experimental charge predictor for periodic MD

The optional predictor reuses the current ShellFF parameter table, topology, formal charges, charge-transfer functions and polarizabilities. It changes the numerical solution of the coupled charge and induced-dipole equations. No parameter fitting is needed.

```python
atoms.calc = ShellffCalculator(
    pbc_method="spme", pbc_backend="cuda-mixed", spme_grid_spacing=0.65,
    warm_start_order=4, pcg_tol=1e-9, charge_predict_tol=1e-6,
)
atoms.get_forces()
print(atoms.calc.results["charge_prediction"], atoms.calc.results["charge_residual"])
```

For one continuous trajectory, the first four evaluations use full PCG. The predictor extrapolates atomic chemical potentials and induced dipoles from these frames. It reconstructs transfer variables using the current geometry, including the bias of each periodic image in the applied field. Up to six PCG corrections are allowed. CUDA SPME accumulates atomic fields with each correction, saving the last real-space and mesh evaluation.

The code checks the relative residual `||Hx-b|| / ||b||` across both blocks of the coupled equations. For zero right-hand side it checks the absolute residual. A prediction that fails this check triggers full PCG at `pcg_tol`. After 15 consecutive accepted frames the next frame also uses full PCG. Both `ShellffEngine.compute()` and the ASE calculator results expose the following diagnostics.

| Key | Meaning |
|---|---|
| `charge_prediction` | `warmup`, `accepted`, `fallback` or `refresh` |
| `charge_residual` | Residual of the returned solution |
| `pcg_iters` | Total PCG iterations, including any rejected correction |

Keep the same calculator for consecutive frames. Call `reset_warm_start()` between independent trajectories. A residual threshold does not bound errors in individual charges or forces. Approximate solutions can change energy drift and transport observables. Compare forces, ion charges and field response on identical frames, then check NVE drift on an equilibrated system before long runs.

To separate the predictor's benefit from the effect of relaxing the tolerance, compare the default benchmark with both commands below.

```bash
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python benchmarks/periodic_md.py --pcg-tol 1e-6
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python benchmarks/periodic_md.py --charge-predict-tol 1e-6
```

### Experimental extended charge dynamics

`xl_charge_tol` enables a fixed-step extended dynamics mode on CPU and CUDA. It uses the existing force-field table. Standard single points and MD keep the original solver unless a mode is selected. Use a separate calculator for each trajectory and for reference single points.

```python
from ase import units
from ase.md.verlet import VelocityVerlet
from shellff import ShellffCalculator

atoms.calc = ShellffCalculator(
    fragment_ids=ids, formal_charges=formal, pbc_method="spme", pbc_backend="cuda",
    spme_grid_spacing=0.45, electric_field=(0.0, 0.0, 0.01),
    pcg_tol=1e-10, xl_charge_tol=1e-3, xl_kappa=0.8,
)
md = VelocityVerlet(atoms, timestep=0.25 * units.fs)
md.run(20)
print(atoms.calc.results["charge_prediction"], atoms.calc.results["pcg_iters"])
```

Here `ids` and `formal` are the atom-wise fragment IDs and formal charges. The first two force evaluations use full PCG to initialize auxiliary positions and velocities. Each subsequent step evaluates the electrostatic fields once for the proposed state and checks both charge and dipole equations. A `propagated` result used zero PCG iterations. A `fallback` result used full PCG and discarded the auxiliary momentum. The next evaluation completes reinitialization. Changing the cell, field, backend, Ewald settings or `xl_kappa` also restarts the history.

The implementation evolves an auxiliary potential `a_i` and induced dipole per atom. At fixed geometry the normalized split-charge coordinate `p_ij / sigma_ij + bias_ij` equals `a_j - a_i`. Each evaluation reconstructs `p_ij = sigma_ij (a_j - a_i - bias_ij)` on the current contacts. Opposite transfers preserve total charge. A Verlet update drives each auxiliary potential toward the current chemical potential and each dipole along the negative polarization gradient scaled by its polarizability. It uses the [K=5 dissipative filter in Table I](https://arxiv.org/pdf/1312.1784#page=5) once six states are available. The dimensionless `xl_kappa = (omega * dt)^2` defaults to 0.8 for these tests. Stability depends on the coupled system. The filter and guard make this an approximate dynamics scheme.

Forces and virials include the derivatives of the reconstructed transfers at fixed auxiliary state. Reported energies exclude auxiliary kinetic energy. The auxiliary motions have no physical electronic time scale. Validate field response, charge distributions, force errors and NVE drift against tight PCG before using these trajectories for science. A residual of `1e-3` is a test setting, not a per-ion error bound.

**Use one force evaluation per fixed MD step.** Repeated ASE property requests at the same coordinates use cached results. Each direct `engine.compute()` advances the history. Call `reset_warm_start()` when switching trajectories or changing the timestep. Keep optimization, finite differences and independent single points on the standard solver.

```bash
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python benchmarks/periodic_md.py --xl-charge-tol 1e-3
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python examples/nacl_field_md.py --backend cuda --xl-charge-tol 1e-3 --out runs/nacl-xl
```

### GPU-resident MD for water and NaCl

`shellff.md.ShellffCudaMD` runs one continuous, fixed-step trajectory. It uses the default ShellFF parameter table and the v3 water and ion interaction model. Enable it explicitly with a CUDA build. Standard ASE integrators keep using the calculator path.

The supported system is flexible water, optionally with Na⁺ and Cl⁻ in a neutral solution. Use an unconstrained, fully periodic cell aligned with the Cartesian axes, with each side longer than twice the charge-transfer cutoff (9 Å for this table). The cell, applied field, masses and molecular topology are fixed for the run. The engine copies the input structure, ignores its attached calculator and reads the `fragment_id` and `formal_q` arrays if present. You can also supply `fragment_ids` and `formal_charges` explicitly.

```python
from ase import units
from shellff.md import ShellffCudaMD

md = ShellffCudaMD(
    atoms, 0.25 * units.fs, mixed=True,
    electric_field=(0.0, 0.0, 0.01),  # V/Å
    temperature_K=300, friction=0.01 / units.fs, seed=10,
    spme_grid_spacing=0.45, pcg_tol=1e-10, xl_charge_tol=1e-3, xl_kappa=0.8,
)
frame = md.run(100)
print(frame["step"], frame["max_residual"], frame["fallbacks"])
snapshot = md.get_atoms()       # read the same frame
q = snapshot.get_charges()      # instantaneous per-atom partial charges in e
next_frame = md.get_atoms(100)  # continue the same trajectory to step 200
```

Omit friction and temperature for velocity Verlet. Positive friction enables BAOAB Langevin with a counter-based Philox thermostat. This thermostat has a different splitting and random stream from ASE Langevin. `run(steps)` returns unwrapped positions in Å, ASE velocities, forces in eV/Å, charges in e, the current charge residual and cumulative diagnostics. `run(0)` reads the current state. The ASE snapshot caches forces and charges. Use a separate strict calculator on a copy for energy, stress and reference comparisons. Restarting from a snapshot initializes a new charge history and random stream.

* The first two configurations use the full periodic solver. Subsequent steps use the guarded XL recurrence described above, with one force evaluation per 0.25 fs step in this example. A failed residual check discards the trial, repeats its drift and thermostat kick, solves with full PCG and restarts the history. `propagated` counts accepted XL steps. `fallbacks` counts rejected trials. `max_residual` covers returned states including initialization.
* A CUDA Graph runs the integrator, water geometry, charge transfer, hydrogen bonds, Ewald, dispersion, multipole derivatives and auxiliary updates. The GPU maintains the neighbor lists and checks their displacement skin at every full force evaluation. Host code checks a status record at least every 64 steps. Full frames cross the device boundary on startup, recovery and requested snapshots. The current lists allow 2,048 real-space neighbors and 128 donor contacts per atom. Exceeding capacity raises an error.
* `mixed=False` uses double-precision analytic pair functions and SPME. `mixed=True` uses four-point interpolation on 16 ordered type-pair tables sampled every 1/64 bohr, a warp per directed neighbor row and a batched single-precision cuFFT for four sixth-order SPME sources. State, intramolecular interactions, charge propagation and residual reductions remain double precision. The XL residual measures the active operator. Validate interpolation and grid precision independently against the double-precision path.

#### Sparse evaluation in the water engine

The CUDA engine selects these optimizations automatically. The ShellFF table, charge-transfer cutoff, electrostatic cutoffs and XL acceptance test stay fixed.

* The GPU builds two compressed sparse row (CSR) views of the transfer graph. Each active donor contact has one edge record. The hydrogen's covalent O–H transfer occupies its first outgoing entry. Incoming rows point back to the same records. A warp sums signed transfers and their force gradients per atom, conserving the charge exchanged along each edge. The candidate list includes a skin. Contact weights and biases are recomputed at the current geometry, and contacts outside the physical cutoff contribute zero.
* The spatial grid uses bins at least half the neighbor search radius wide and visits up to two bins on either side of each atom. Short axes are collapsed to avoid duplicate periodic images. If all axes collapse, rebuilding scans the atoms directly. For compact single-image mixed cells with up to 4,096 sites, each warp scans packed positions in groups of 32 and uses ballot masks to compact the inner, outer and charge-transfer lists. Both paths rebuild at half the 1.5 bohr skin.
* With mixed precision and box lengths from 44 to 1,024 bohr, the engine packs the three wrapped fractional coordinates and the site type into 16 bytes. A cell spans 2³² ticks per axis. Subtracting integer coordinates before converting to float gives the nearest image. The MD state, list construction and cutoff decisions near a boundary use the original double-precision coordinates. The inner list extends to 16 + 1.5 bohr. Pairs farther away at rebuild can only contribute repulsion and dispersion before the next rebuild. A separate kernel uses a compact radial table for them. Smaller or very long boxes use the general image enumeration path.
* The packed pair kernel accumulates a partial sum in float per lane, then sums the 32 lanes in double precision. Each donor's O–H direction and stretch response are evaluated once per step. Hydrogen-bond gradients share the charge-transfer edge list, including one accumulated contribution on the covalent edge.
* The mixed SPME path computes a grid offset and four Cartesian spline coefficients per knot once per step. It uses them for both spreading and gathering. Gathering first contracts the six points of each x column, then combines 36 columns along y and z. This retains all 216 stencil points and all four reciprocal sources.
* The mixed kernel applies each 3 × 3 dipole interaction block as a diagonal term and an outer product. It reuses the block for the current and reference states. It stores six independent quadrupole coefficients per atom. No dense atom-by-atom matrix or numerical threshold for dropping small interactions is needed.

Generate a small example with atomic charges in `trajectory.extxyz` and fragment charges in `charges.csv`. The example uses the general solver for initial relaxation and warmup. Its three field branches use the resident engine. The output stride controls frame transfers and file writes.

```bash
python examples/nacl_field_md.py --backend cuda-mixed --cuda-md --steps 400 --stride 40 --out runs/nacl-device
```

For a like-for-like timing, use the same initial frame, field, mesh, time step and velocity Verlet settings. The benchmark replicates the example into a 3,168-atom cell. The first command uses ASE XL. The second uses GPU-resident XL. Both include one warmup block before timing.

```bash
frame=runs/nacl-device/plus/trajectory.extxyz
python benchmarks/periodic_md.py --nacl-frame "$frame" --backend cuda-mixed --nve --pcg-tol 1e-10 --xl-charge-tol 1e-3 --block 32 --blocks 6
python benchmarks/periodic_md.py --nacl-frame "$frame" --backend cuda-mixed --nve --pcg-tol 1e-10 --xl-charge-tol 1e-3 --block 32 --blocks 6 --cuda-md
```

Both commands and the NaCl field example accept `--spme-grid-spacing` in Å. The NaCl default is 0.45. Try 0.65 for a smaller mesh and check the extra error in forces and ion charges against converged calculations on the same frames. In Python, pass `spme_grid_spacing=0.65` to `ShellffCudaMD`. Short timing runs cannot establish long-time transport or nucleation accuracy. Check strict force and charge errors, integration drift and sensitivity to the timestep and residual threshold before interpreting a long trajectory.

#### Experimental CUDA r-RESPA for water and NaCl

The default `inner_steps=1` updates all forces at every step. To keep the water vibrations at 0.25 fs while evaluating intermolecular forces less often, pass the **outer** interval and the number of substeps. Start with two and compare against one. The following example simulates 1 ps in a single continuous trajectory.

```python
from ase import units
from shellff.md import ShellffCudaMD

md = ShellffCudaMD(
    atoms, timestep=0.50 * units.fs, inner_steps=2, water_predictor=True,
    mixed=True, spme_grid_spacing=0.65, electric_field=(0, 0, 0.01),
    xl_charge_tol=1e-3, xl_kappa=0.8, pcg_tol=1e-10,
)
frame = md.run(2000)
print(frame["step"], frame["inner_step"], frame["force_evaluations"])
print(frame["max_residual"], frame["fallbacks"])
ion_charges = md.get_atoms().get_charges()[atoms.numbers > 8]
```

* One CUDA thread advances each O–H–H triplet using bond, bend, stretch–bend and reference charge corrections. The first and last inner kicks remove the overlap with the full outer kicks. A successful endpoint supplies the next initial fast gradient. Positive friction applies a BAOAB bath on every inner step. Rejected trials repeat the same Philox draws.
* The field, intermolecular charge transfer, polarization, mesh and other intermolecular forces update once per outer interval. Only outer frames have full forces and charges. Snapshot strides, `run(n)` and `step` count outer intervals. `inner_step` counts accepted integration substeps. `force_evaluations` includes the initial evaluation, all submitted full trials, discarded graphs after a rejection and full PCG recovery frames. The example gives 2,000 outer intervals, 4,000 inner steps and 2,001 full evaluations if there are no retries.
* With `water_predictor=True`, each water solves a local two-variable problem for its isolated covalent transfers. The resulting potential is subtracted from both PCG seed frames and added back at each trial geometry. XL propagates the remainder. The dipole update multiplies `xl_kappa` by 3 during the first three XL updates and by 2.25 thereafter. The six-frame damping coefficient is 0.009. These are experimental integration settings for this water system. They leave the parameter table, full-system residual test, field response and PCG recovery intact. The option defaults to false and requires at least two substeps.
* Three substeps use a 0.75 fs outer timestep. This can increase drift and change individual ion charges and forces even if the residual guard accepts every step. A four-step interval showed substantial drift in preliminary tests with the original XL scheme. Check the trajectory at smaller intervals before relying on transport or aggregation results.

The CLI keeps the inner timestep at 0.25 fs. The field example counts `--steps` and `--stride` in outer steps. A stride of 40 saves every 20 fs with two substeps. Read `atoms.arrays["partial_q"]` from saved extended XYZ frames. The live `md.get_atoms()` snapshot exposes the same atomic values through `get_charges()`. The CSV also records `inner_step`, `force_evaluations`, `fallbacks` and residuals. If recoveries grow rapidly, shorten the outer interval and check the result against PCG.

To inspect the last saved frame from the positive-field example above, select Na and Cl by atomic number. The fragment sums in the CSV include any charge transferred between fragments.

```python
from ase.io import read

saved = read("runs/nacl-device/plus/trajectory.extxyz", index=-1)
q = saved.arrays["partial_q"]
print(saved.info["time_fs"], q[saved.numbers == 11], q[saved.numbers == 17])
```

Use `--cuda-md --respa-inner 2 --water-predictor` with the field example or benchmark. To measure a 0.75 fs outer interval and compare with tighter same-frame PCG calculations, run the following with the CUDA wheel installed.

```bash
frame=benchmarks/cuda_water/start.extxyz
python benchmarks/periodic_md.py --nacl-frame "$frame" --cuda-md --nve \
  --respa-inner 3 --water-predictor --spme-grid-spacing 0.65 \
  --pcg-tol 1e-10 --xl-charge-tol 1e-3 --block 128 --blocks 8
python benchmarks/validate_cuda_respa.py "$frame" --inner 1 2 3
```

The validation script measures charge and force errors against double-precision PCG on a 0.35 Å mesh at the same positions. It recomputes total energy using converged PCG on the production grid, including the applied field. Keep ion positions unwrapped. These short tests can detect drift and numerical failures. Long-time observables need separate convergence checks.

#### CUDA r-RESPA measurements

The [benchmark record](../benchmarks/cuda_water/README.md) includes the starting structure, raw timings, commands and longer temperature checks, including a run with frequent PCG recovery.

On an RTX 3080, a single 3,168-atom PBC trajectory with 1,008 waters and 72 NaCl pairs was timed in eight alternating 96 fs blocks after 12 fs warmup. All builds used the same starting frame, 300 K velocity seed, +0.01 V/Å field, no bath, mixed precision, 0.65 Å mesh, XL tolerance 0.001, kappa 0.8 and PCG tolerance 1e-10. The split runs used the water predictor. Errors are maxima over 13 samples in a separate 1.152 ps trajectory for each configuration.

| Path | Inner steps/s | Full evaluations/s | ns/day | Max ion error (e) | Force RMSE (eV/Å) | Final ΔE (meV/atom) |
|---|---:|---:|---:|---:|---:|---:|
| Prior CUDA build | 1,557 | 1,557 | 33.63 | 0.00000924 | 0.000959 | −0.00422 |
| One substep | 1,653 | 1,653 | 35.71 | 0.00000924 | 0.000959 | −0.00456 |
| Two substeps | 3,149 | 1,575 | 68.02 | 0.0000715 | 0.000766 | +0.0522 |
| Three substeps | 4,567 | 1,522 | 98.65 | 0.000310 | 0.00203 | +0.171 |

With 300 K Langevin dynamics, friction 0.01/fs and seed 10, two substeps completed 10.08 ps without retries. Three substeps with kappa 0.8 triggered 196 recoveries by 3.024 ps. A second run with `xl_kappa=0.84` and more frequent snapshots completed 10.08 ps without retries. The maximum residual reached 0.000976, close to the 0.001 guard. For ion studies start with two substeps, check individual ion charges, and monitor the cumulative recovery count. No thermostat was used for the timing table. The three-substep run without a bath reached 379 K and an energy change of +1.17 meV/atom at 10.08 ps.

### Experimental multiple-time-step MD with ASE

`ShellffRESPA` splits the existing ShellFF forces into the intramolecular terms from `IntraParams` and the remaining forces. Rust integrates the intramolecular terms at short intervals. At each outer boundary the calculator evaluates the full system, including charge transfer, polarization and the electric field. The endpoint kicks subtract the part of the intramolecular impulse already applied by the inner integrator. The same force-field parameters are used throughout.

Use a fixed 3D periodic cell, positive fixed masses, an unconstrained system and one calculator per trajectory. The following trial uses four 0.25 fs inner steps per 1 fs outer interval. Use the existing per-atom fragment IDs and formal charges.

```python
from ase import units
from shellff import ShellffCalculator
from shellff.md import ShellffRESPA

atoms.calc = ShellffCalculator(
    fragment_ids=ids, formal_charges=formal,
    pbc_backend="cuda", pbc_method="spme", spme_grid_spacing=0.45,
    pcg_tol=1e-10, charge_predict_tol=1e-5, electric_field=(0.0, 0.0, 0.01),
)
dyn = ShellffRESPA(atoms, timestep=1.0 * units.fs, inner_steps=4)
dyn.run(20)
q = atoms.get_charges()
```

The Python timestep is the **outer** interval. ASE counts one step per outer interval. Observers, force evaluations and charge history advance at that cadence. Repeated charge queries use the cached endpoint. With no thermostat, one inner step gives velocity Verlet. Positive `friction` and `temperature_K` enable symmetric Langevin half steps around the deterministic integrator. Supply a seeded NumPy generator as `rng` for repeatable noise. This thermostat leaves center-of-mass motion free and has a different noise sequence from ASE Langevin.

The command-line tools keep an inner interval of 0.25 fs. For example, `--respa-inner 4` makes `--steps 100` cover 100 fs per field branch. Relaxation and initial thermalization keep their original integrators. The benchmark repeats the first saved solution frame 3×3×2, assigns independent fragment IDs and starts a single 300 K trajectory at +0.01 V/Å. Each timing includes all measured steps after warmup, with trajectory output disabled.

```bash
python examples/nacl_field_md.py --backend cuda --out runs/nacl-respa \
  --respa-inner 4 --charge-predict-tol 1e-5
python benchmarks/periodic_md.py --backend cuda --pcg-tol 1e-10 \
  --nacl-frame runs/nacl-respa/plus/trajectory.extxyz \
  --respa-inner 4 --charge-predict-tol 1e-5
```

Start with small outer intervals. Increasing the outer interval can introduce resonances and energy drift even with a tight charge residual. For a new system, compare against full PCG on the same coordinates and check energy conservation without a thermostat. Repeat transport and field-response measurements at smaller outer intervals. XL is sensitive to the outer interval because its auxiliary state advances just once per outer step. The examples above use the predictor with corrections.

### Uniform electric field and charge tracking in periodic NaCl solution

Set `electric_field=(Ex, Ey, Ez)` in V/Å on the calculator. For example, a positive field of 0.1 V/nm along z is `(0, 0, 0.01)`. This setting is available for periodic CPU and CUDA calculations. The default field is zero.

Give each water molecule and each monatomic ion a separate fragment ID. The `formal_charges` argument has one entry per **atom**. For neutral water use three zeros, for Na⁺ use +1 and for Cl⁻ use −1. ShellFF solves for atomic partial charges and induced dipoles at each geometry. Intermolecular charge transfer can change each fragment's net charge while preserving total cell charge. These partial charges are model observables and do not establish oxidation or reduction.

```python
import numpy as np
from shellff import ShellffCalculator

atoms.calc = ShellffCalculator(
    charge=0, fragment_ids=ids, formal_charges=formal,
    pbc_method="spme", pbc_backend="cuda", spme_grid_spacing=0.45,
    electric_field=(0.0, 0.0, 0.01), warm_start_order=4, pcg_tol=1e-10,
)
q_atom = atoms.get_charges()
q_fragment = np.bincount(ids, weights=q_atom)  # IDs start at zero
```

The field couples to the formal charges, split-charge transfers and total atomic dipoles. Each transfer uses the displacement to the interacting periodic image. **Keep mobile ions unwrapped during integration.** Moving a formal ion by a lattice vector changes its field energy by the work term `−q_formal E·L`. A net charged cell also has an origin-dependent field energy and a net driving force. Use neutral cells and a fixed box for the transport example. The input describes a prescribed uniform field without explicit electrodes or electrode reactions. See the [finite-field MD review](https://iopscience.iop.org/article/10.1088/2515-7655/ab9d8c) for background on polarization branches.

Run the [NaCl example](../examples/nacl_field_md.py) with a new output directory.

```bash
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python examples/nacl_field_md.py --backend cuda --out runs/ion-test
```

Add `--charge-predict-tol 1e-6` to enable the experimental predictor in each field branch and append solver diagnostics to the sampled CSV rows. Relaxation and initial thermalization keep the full solver.

The example relaxes 56 waters and four NaCl pairs in a 13.8 Å cubic cell. It runs Langevin dynamics with a 300 K bath, then starts three trajectories with identical starting coordinates, velocities and noise seeds. The fields are zero and ±0.01 V/Å along z. Each `trajectory.extxyz` stores `fragment_id`, `formal_q` and `partial_q`. Each `charges.csv` stores fragment charges, temperature, mean ion displacements and Na–Cl contacts under 3.5 Å. The largest cluster is the largest connected component in that contact graph. The short defaults test the workflow. Longer sampling and independent initial conditions are needed to study aggregation or transport.

### 5.2 Built-In NVE / Langevin MD & DACF IR Spectrum

```python
from microsolvation_playground.engines.shellff import ShellffEngine
from microsolvation_playground import md

eng = ShellffEngine.from_xyz("water_dimer.xyz", charge=0)
eng.model.reset_warm_start()

# Symplectic Velocity-Verlet NVE with ASPC-4 acceleration
traj = md.nve_velocity_verlet(
    lambda p: eng.compute(p, warm_start_order=4, pcg_tol=1e-9),
    eng.z,
    eng.pos,
    dt_fs=0.5,
    steps=4000,   # 2.0 ps
    temp_k=300.0,
)
# Dipole-Autocorrelation Function (DACF) anharmonic IR spectrum
spec = md.dacf_ir_spectrum(traj["dipoles"], dt_fs=0.5, max_cm1=4200.0)
```

---

## 6. Complete `compute()` / `eval()` Option Reference

| Keyword Argument | Default | Unit / Values | Description |
|---|---|---|---|
| `cell` | `None` | `(3, 3)` Å | Periodic lattice matrix (rows = $\mathbf{a}, \mathbf{b}, \mathbf{c}$). Overrides `setup(cell=...)` for this call. |
| `pbc_method` | `"direct"` | `"direct"` \| `"spme"` | Reciprocal-space Ewald algorithm for 3D PBC. |
| `pbc_backend` | `"cpu"` | `"cpu"` \| `"cuda"` \| `"cuda-mixed"` | CUDA requires a CUDA-enabled build and a periodic cell. Use `"spme"` to offload electrostatics. |
| `electric_field` | `None` | 3 floats in V/Å | Uniform Cartesian electric field in 3D periodic calculations. |
| `slab_axis` | `None` | `0`\|`1`\|`2`\|`"x"`\|`"y"`\|`"z"` | Variational Yeh–Berkowitz 2D slab dipole correction $E_{\text{slab}} = \frac{2\pi}{V} M_{\hat{n}}^2$ for periodic slabs with vacuum along the chosen axis (CPU Direct & SPME, exact analytical forces and stress). |
| `r_cut_ewald` | `9.525` | Å | PBC real-space Ewald / Slater / Thole cutoff (`18.0` bohr). |
| `r_cut_disp` | `12.700` | Å | PBC real-space smooth-switched dispersion / XR cutoff (`24.0` bohr). |
| `ewald_tol` | `1e-10` | dimensionless | Target Ewald splitting accuracy (determines $\kappa$ and $k_{\text{cut}}$). |
| `spme_grid_spacing` | `0.95` | Å | Target SPME FFT grid spacing (`0.55–0.65` Å recommended for production accuracy). |
| `spme_order` | `6` | `4` \| `6` | Cardinal B-spline interpolation order (`6` recommended for permanent quadrupoles). |
| `far_field` | `"exact"` | `"exact"` \| `"fmm"` \| `"cutoff"` | Non-periodic long-range solver backend. |
| `fmm_theta` | `0.45` | `(0.15, 0.85)` | FMM multipole acceptance criterion (smaller = tighter accuracy, larger = faster). |
| `fmm_leaf_size` | `24` | `int >= 4` | Maximum atoms per octree leaf in FMM. |
| `cutoff_rcut` | `12.0` | Å | Wolf/DSF spherical cutoff radius when `far_field="cutoff"`. |
| `cutoff_alpha` | `0.18` | Å⁻¹ | Wolf/DSF electrostatic damping parameter (`0.0` = undamped bare $1/r$ cutoff). |
| `warm_start_order` | `1` | `1..6` | PCG warm-start extrapolation order (`1` = previous frame; `4` = Kolafa ASPC / Lagrange). |
| `pcg_tol` | `1e-12` | dimensionless | PCG relative residual tolerance (`1e-9` ideal for production MD). |
| `charge_predict_tol` | `None` | `pcg_tol <= value < 1` | Experimental periodic predictor. Uses `warm_start_order=4` when omitted. Requires `tcg_steps=0`. |
| `xl_charge_tol` | `None` | `pcg_tol <= value < 1` | Extended periodic charge and dipole dynamics. Incompatible with `charge_predict_tol` and nonzero `tcg_steps`. |
| `xl_kappa` | `0.8` | `0 < value < 4` | Squared auxiliary angular frequency times the squared MD timestep. Requires `xl_charge_tol`. |
| `tcg_steps` | `0` | `int >= 0` | `0` = iterate until `pcg_tol`; `> 0` (e.g. `3`) = fixed-step Truncated CG with damped ASPC. |

### CPU Thread Control

ShellFF uses Rust Rayon for parallel evaluation. Control CPU core usage via environment variables before importing Python:

```bash
RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 python your_script.py
```

---

## 7. Solid, Solid–Liquid & Solid–Solid Interface Overlays (`shellff-solid-overlay-1`)

To model crystalline solids (ionic halides/oxides, solid electrolytes, zeolites, metallic slabs), **solid–liquid interfaces**, and **solid–solid heterojunctions** (e.g., oxide/metal `MgO/Ag` or bimetallic `Cu/Ag`) without modifying any built-in molecular ShellFF (`2026.12.10`) parameters, attach a lightweight JSON overlay (`overlay="my_solid.json"` or `dict`). When no overlay is attached, the hot path has zero overhead.

### What an overlay provides (all with exact analytical forces & 3×3 stress/virial)
1. **`solid_types`**: Custom bond-free (or bonded) solid atom types with ShellFF dynamic SQE charges (`q_formal`, `ct_class` in `-1, 0, +1` or `2` for **metallic image-charge conductors**, `chi`, `eta_extra`, `ct_c`) and Thole polarizability (`alpha`). Bond-free solid sites support fractional static charges (e.g., `Mg +1.55 / O -1.55`, `Ti +2.2 / O -1.1`) provided the total solid charge is an integer, and automatically zero molecular `z_val` core penetration when `ct_class == 2`, `rep_k == 0.0`, or any pair uses `replace_base: true` (unless `"z_val"` is explicitly set).
2. **`pair_overrides`**: Singularity-free **Damped Buckingham + optional shifted Morse + optional smooth Chebyshev radial basis** (`radial_coeffs_ev`, up to 12 modes with $C^2$ envelope $(1 - r/r_{\text{cut}})^3$) + optional smooth `replace_base` blending for both solid–solid (`Mg_s–O_s`, `Pt_s–Pt_s`) and solid–solvent (`Mg_s–Ow`, `O_s–Hw`, `Pt_s–Ow`) pairs:
   $$E_{\text{pair}}(r) = s(r; r_{\text{on}}, r_{\text{cut}})\!\left[A e^{-r/\rho} - \frac{C_6}{r^6 + R_0^6} + D\!\left((1 - e^{-\beta(r - r_e)})^2 - 1\right)\right] + \left(1 - \frac{r}{r_{\text{cut}}}\right)^3 \sum_{m=0}^{M-1} c_m T_m(\xi(r))$$
3. **`three_body`**: Multi-term Stillinger-Weber + bounded **Legendre angular expansion** (`ang_coeffs_ev` for $P_1 \dots P_6$) $g(r_{ij})g(r_{ik})\bigl[\lambda(\cos\theta_{jik} - \cos\theta_0)^2 + \sum_l a_l P_l(\cos\theta_{jik})\bigr]$ capturing octahedral/FCC/tetrahedral geometry and surface adsorption/H-bond angles.
4. **`eam`**: 1- or **2-channel Finnis-Sinclair density embedding** $F(\rho_0, \rho_1)$ with optional `"directed": true` asymmetric interface densities (`channel: 0` solid coordination, `channel: 1` adsorbate coordination, cross-coupling `c12_ev * rho_0 * rho_1`) for metallic and oxide surfaces.
5. **2D Slab Electrostatics (`slab_axis="z"`)**: Variational Yeh–Berkowitz dipole correction $E_{\text{slab}} = \frac{2\pi}{V} M_{\hat{n}}^2$ inside the SQE/Thole solver for asymmetric slabs with vacuum.

### On-the-fly fitting & ASE usage

```python
from ase.io import read
from shellff import (
    ShellffCalculator, SolidFrame,
    build_interface_overlay_template, fit_solid_overlay, save_overlay,
)

# 1. Load DFT/MLIP bulk + clean slab + adsorbate + interface frames (energy, forces, stress)
frames = [SolidFrame.from_ase(a) for a in read("mgo_h2o_dft.extxyz", index=":")]

# 2. Auto-build a complete solid+interface template (Chebyshev radial, Legendre 3-body, 2-ch EAM)
template = build_interface_overlay_template(frames, solid_types, n_radial=6, n_ang=4)

# 3. Fit ONLY the solid/interface overlay (base 2026.12.10 molecular params stay 100% frozen).
#    `fit_electrostatics=True` tunes solid ionicity (`q_scale`), polarizability, and CT without
#    needing reference charges; `energy_alignment="species"` preserves surface & adsorption energies.
fit = fit_solid_overlay(frames, template, fit_electrostatics=True, energy_alignment="species")
save_overlay(fit["overlay"], "mgo_water_overlay.json")

# 4. Run fast SPME MD or relaxation on an asymmetric slab with 2D dipole correction
atoms.arrays["shellff_type"] = ["Mg_s"] * n_mg + ["O_s"] * n_o + ["_"] * n_water_atoms
atoms.calc = ShellffCalculator(
    overlay="mgo_water_overlay.json", pbc_method="spme", slab_axis="z", pcg_tol=1e-9,
)
```

See [examples/fit_solid_overlay_demo.py](../examples/fit_solid_overlay_demo.py) for a complete runnable script.

---

## 8. Benchmark & Scaling Summary

See [benchmarks/README.md](../benchmarks/README.md) for full tables and vector PDFs.

![ShellFF 2026.12.6 Accuracy and Speed](../benchmarks/figures/fig1_accuracy_and_speed.png)

![ShellFF 2026.12.6 Linear Scaling and MD ASPC Acceleration](../benchmarks/figures/fig2_linear_scaling_and_md.png)

---

## 9. Scope & Honest Limitations

**Well-suited for:**
- Closed-shell neutral & ionic organic molecules, microsolvation clusters, electrolytes (`Li+`, `Na+`, `K+`, `Mg2+`, `Ca2+`, `Zn2+`, `Cl-`, `Br-`, `I-`, `ClO4-`, `BF4-`, `PF6-`, etc.), H-bonded networks, halogen-bond ($\sigma$-hole) complexes, molecular crystals, 3D periodic bulk liquids/solutions, and **bond-free crystalline solids & solid–liquid interfaces via `shellff-solid-overlay-1`**.
- Fast CPU geometry optimization, conformer ranking, harmonic & DACF anharmonic IR spectra, and picosecond–nanosecond CPU/CUDA MD.

**Outside current scope:**
- **Bond breaking / chemical reactions**: ShellFF uses a fixed covalent graph per `setup()` call (non-reactive).
- **Open-shell / multi-spin chemistry**: Element coverage does not imply explicit modeling of radical spin densities, spin-state changes or d-orbital occupations.
- **Periodic covalent-network solids without an overlay**: Default covalent bond detection rejects infinite covalent chains spanning periodic boundaries; model crystalline frameworks, oxides, or metals using bond-free `solid_types` in a `shellff-solid-overlay-1` overlay.
