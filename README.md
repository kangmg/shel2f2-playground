# ShellFF (`microsolvation-playground`)

**ShellFF `2026.12.10`** is a zero-topology, polarizable, charge-transfer force field with a Rust/CUDA core (`msp_core`), an ASE calculator, a unified MD engine (`ShellffMD`), a native Python API, and a local web playground. The general force field supports H through Rn (`Z = 1..86`), and the GPU-resident CUDA MD engine supports water, aqueous ions, solid/liquid interfaces, and general organic molecules.

- **All 86 elements (`H..Rn`)**: `Z = 1..86` (133 universal atom types: 68 organic/electrolyte types + all transition metals, main-group metals, lanthanides, and noble gases including `Pd, Al, Cu, Sn, Cr, Os, Fe, Pt, Au, He..Rn`)
- **Zero-topology**: runs directly from raw `.xyz` coordinates (+ optional total charge and 3×3 triclinic `cell`)
- **3D PBC & linear scaling**: exact triclinic Direct Ewald & $O(N \log N)$ SPME, non-periodic $O(N)$ FMM & Wolf cutoff, and Kolafa ASPC/TCG MD acceleration

---

## Install

Requires a Rust toolchain (`cargo`) and Python ≥ 3.10. Built via `pyproject.toml` (`maturin` mixed Rust/Python package):

```bash
pip install ".[ase]"      # installs `shellff`, `microsolvation_playground`, and Rust `msp_core`
# or editable dev install:
pip install -e ".[dev]"
# or with uv:
uv pip install -e ".[ase]"
```

*(Control CPU threads with `RAYON_NUM_THREADS=4`.)*

---

## Quick Start

### 1. ASE Calculator (0D Molecules / Clusters & 3D PBC)

```python
from ase.io import read
from ase.optimize import LBFGSLineSearch
from shellff import ShellffCalculator  # or: from microsolvation_playground import ShellffCalculator

atoms = read("cluster.xyz")
atoms.calc = ShellffCalculator(device="auto", mode="default")  # mode: accurate | default | fast | turbo

energy = atoms.get_potential_energy()   # eV
forces = atoms.get_forces()             # eV/A
charges = atoms.get_charges()           # e
dipole = atoms.get_dipole_moment()      # e*A (0D)

LBFGSLineSearch(atoms, logfile=None).run(fmax=0.01)
```

For **3D periodic cells** (`atoms.pbc = True`), `ShellffCalculator` automatically uses CUDA (`cuda:0`) when available (`device="auto"`), computes exact analytical Voigt-6 stress (`atoms.get_stress()` in `eV/Å³`), and lets any `None`-default parameter override the chosen `mode` preset:

```python
# Override individual knobs on top of a preset (explicit kwarg > ShellffConfig > mode preset)
atoms.calc = ShellffCalculator(
    device="auto",          # "auto" | "cpu" | "cuda" | "cuda:N"
    mode="fast",            # "accurate" | "default" | "fast" | "turbo"
    spme_order=6,           # override only SPME spline order
    pcg_tol=1e-10,          # override only PCG tolerance
)
```

### 2. Unified Molecular Dynamics (`ShellffMD`)

`ShellffMD` shares the same `device` and `mode` presets, automatically detects water/ions/solid+water vs general organic systems, and dispatches to the GPU-resident CUDA MD engine (with r-RESPA, SHAKE/RATTLE X–H constraints, HMR, and SC-XL-BOMD) or cleanly falls back to CPU/ASE dynamics:

```python
from ase.build import molecule
from shellff import ShellffMD

box = molecule("H2O", cell=[3.1, 3.1, 3.1], pbc=True).repeat((4, 4, 4))
md = ShellffMD(box, device="auto", mode="fast", temperature_K=300.0)  # friction defaults to 0.01/fs
snap = md.run(200)
atoms_final = md.get_atoms()
```

### 3. Native Python (No ASE Required)

```python
import numpy as np
from shellff import ShellffEngine  # or: from microsolvation_playground import ShellffEngine

# From .xyz file/string or raw (z, pos) arrays
eng = ShellffEngine.from_xyz("water.xyz", charge=0, mode="accurate")
# eng = ShellffEngine.from_atoms(z, pos, charge=0, cell=cell, device="auto", mode="default")

res = eng.compute(eng.pos)              # energy, forces, charges, dipole, pcg_iters
opt = eng.optimize(eng.pos, fmax=0.01)  # native Rust LBFGSLineSearch (CPU or CUDA)
```

See the **[Unified API & Parameter Reference](docs/api_reference.md)** for complete `device`, `mode` preset tables, `ShellffConfig`, every `None`-default overridable parameter, and migration notes, and [docs/shellff_guide.md](docs/shellff_guide.md) for physics, NVE/Langevin MD, DACF IR spectra, and scope/limitations.

### 4. CUDA MD CLI Example (Water & NaCl)

[Build the CUDA backend](docs/shellff_guide.md#cuda-backend-for-3d-periodic-md) on Linux, then run this example from the repository root. It writes atomic partial charges to `trajectory.extxyz` and fragment charges to `charges.csv` for zero and ±0.01 V/Å fields. Use a new output directory for each run.

```bash
python examples/nacl_field_md.py --backend cuda-mixed --cuda-md \
  --respa-inner 2 --water-predictor --steps 400 --stride 40 --out runs/nacl-cuda
```

This example advances water vibrations every 0.25 fs and updates the full forces, charge transfer and polarization every 0.50 fs. Each field branch covers 200 fs after warmup. Omit `--respa-inner 2 --water-predictor` to evaluate all forces every 0.25 fs. The GPU engine is opt-in. Regular ASE dynamics keep using the attached calculator.

See the [Python API and supported systems](docs/shellff_guide.md#gpu-resident-md-for-water-and-nacl), [charge tracking](docs/shellff_guide.md#uniform-electric-field-and-charge-tracking-in-periodic-nacl-solution) and [3,168-atom timing, accuracy and stability checks](benchmarks/cuda_water/README.md).

---

## Benchmarks

Full tables and vector PDFs are in [benchmarks/README.md](benchmarks/README.md).

| Benchmark | ShellFF `2026.12.10` | Context |
|---|---|---|
| **Element Coverage** | **`86 / 86` (`H..Rn`)** | 100% NCIAtlas (`18,365/18,365` pts, `0` unsupported) |
| **GMTKN55 WTMAD-2 (16)** | **`22.42`** kcal/mol | GFN-FF `27.22`, GFN2-xTB `16.51` |
| **Wiggle150 / S66 / IHB100x10** | **`8.35` / `0.96` / `4.55`** kcal/mol | OpenFF Sage `21.24 / 0.99 / 24.93` |
| **NCIAtlas (6 sets, 18,365 pts)** | **`2.41`** kcal/mol mean MAE *(100% cov)* | `D442` `0.92`, `R739` `1.14`, `HB375` `1.18`, `HB300SPX` `1.62`, `SH250` `5.01` |
| **tmQM Holdout (56 CSD TM, 29 metals)** | **`0.357` eV** intra E · **`0.039` eV/Å** vib F · **`0.44` Å** med RMSD | Zero-shot vs OrbMol v2 (`2026.12.9`: `0.503 eV / 0.045 eV/Å / 0.53 Å`) |
| **3D PBC DMC-ICE13 / X23b** | **`2.69`** (`3.07` opt) / **`13.97`** kJ/mol | Beats GFN2-xTB (`3.46` / `14.1–15.1`) zero-shot |
| **CPU Speed** | **`0.13 ms`** (33 at) · **`6.4 ms`** (300 at) | PBC SPME `362 ms` (3k at, `4.28×`); Cutoff `1.12 s` (10k at) |

![ShellFF 2026.12.7 Accuracy and Speed](benchmarks/figures/fig1_accuracy_and_speed.png)

---

## Local Web Playground (Optional)

Launch the browser UI for interactive microsolvation (190-solvent catalog), optimization, IR spectra, and engine comparisons (`shellff`, optional `mena`, `orbmol`, `aimnet2`):

```bash
./run.sh
# or: PYTHONPATH=python .venv/bin/python -m microsolvation_playground --port 8765
```

## Tests & Licences

```bash
PYTHONPATH=python .venv/bin/python -m pytest tests -q
```

3Dmol.js 2.5.5 is vendored under BSD-3-Clause (`static/vendor`). Optional external engines (`mena-lab`, `orb-models`, `aimnet`) carry their own licenses.
