# ShellFF `2026.12.7` ("NA-ShellFF") — User Guide & Feature Reference

ShellFF is a **zero-topology, polarizable, charge-transfer universal force field** implemented in pure Rust (`msp_core` / `microsolv_core`, zero external numerical crates) with Python and ASE bindings. It runs directly from raw atomic numbers and Cartesian coordinates (`.xyz` + optional total charge and optional 3×3 triclinic periodic `cell`) without requiring user-supplied bond tables, atom-type files, or topology setup.

---

## 1. Key Capabilities & Physics (`2026.12.7`, `shellff-typing-3`)

| Feature | Details |
|---|---|
| **Supported elements (21)** | `H, Li, B, C, N, O, F, Na, Mg, Si, P, S, Cl, K, Ca, Zn, Se, Br, Rb, I, Cs` (68 universal atom types) |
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

Build the optional backend on Linux with the CUDA Toolkit installed. Set `CUDA_HOME` if it lives outside `/usr/local/cuda`. For an RTX 3080, build with the following settings.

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

With `pbc_method="spme"`, the GPU builds the real-space Ewald pair table and packs its coefficients into contiguous rows for the coupled split-charge and induced-dipole solve. Spline construction, spreading, cuFFT convolution, gathering and electrostatic force and stress derivatives run on the GPU. The mesh stays on the device. The same thread reuses CUDA buffers and FFT plans across steps. This retains GPU memory between evaluations. The CPU handles local frames, charge-transfer edges, hydrogen bonds, bonded terms and ASE integration.

Fixed cells with at least 128 atoms can reuse Verlet lists when every perpendicular cell width exceeds twice the corresponding cutoff plus twice the 1.5 bohr skin. The code rebuilds a list when any atom moves at least 0.75 bohr from its reference position or the cell or cutoff changes. Every step still applies the physical cutoffs. Smaller cells use explicit periodic images.

Run the [periodic MD benchmark](../benchmarks/periodic_md.py) from the repository root. These examples limit Rayon to two threads and OpenBLAS to one.

```bash
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python benchmarks/periodic_md.py --side 10 --block 16 --blocks 16
RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python benchmarks/periodic_md.py --side 16 --block 8 --blocks 12
```

The two runs measure 3,000 and 12,288 atoms. Each follows one continuous ASE trajectory. The first block includes setup and is reported separately. Throughput uses the total elapsed time for all subsequent blocks, including integration and energy checks. The median and range describe block averages. Use `--backend cpu` or `--backend cuda` to compare with the mixed-precision default. The initial water lattice is a timing fixture. Validate energy drift and observables on your equilibrated system before a long run.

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

## 7. Benchmark & Scaling Summary

See [benchmarks/README.md](../benchmarks/README.md) for full tables and vector PDFs.

![ShellFF 2026.12.6 Accuracy and Speed](../benchmarks/figures/fig1_accuracy_and_speed.png)

![ShellFF 2026.12.6 Linear Scaling and MD ASPC Acceleration](../benchmarks/figures/fig2_linear_scaling_and_md.png)

---

## 8. Scope & Honest Limitations

**Well-suited for:**
- Closed-shell neutral & ionic organic molecules, microsolvation clusters, electrolytes (`Li+`, `Na+`, `K+`, `Mg2+`, `Ca2+`, `Zn2+`, `Cl-`, `Br-`, `I-`, `ClO4-`, `BF4-`, `PF6-`, etc.), H-bonded networks, halogen-bond ($\sigma$-hole) complexes, molecular crystals, and 3D periodic bulk liquids/solutions.
- Fast CPU geometry optimization, conformer ranking, harmonic & DACF anharmonic IR spectra, and picosecond–nanosecond CPU MD.

**Outside current scope:**
- **Bond breaking / chemical reactions**: ShellFF uses a fixed covalent graph per `setup()` call (non-reactive).
- **Open-shell / multi-spin chemistry**: Radical spin densities and transition-metal d-orbital ligand fields (elements outside the 21 supported elements, or open-shell spin states) are not parameterized.
- **Periodic covalent-network solids**: 3D PBC supports molecular crystals, liquids, and ionic solutions whose covalent fragments are finite molecules; infinite covalent chains/sheets/frameworks spanning periodic boundaries (e.g., diamond, quartz, MOFs, metals) are intentionally rejected at setup.
