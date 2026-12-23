# ShellFF (`microsolvation-playground`)

**ShellFF `2026.12.8`** is a zero-topology, polarizable, charge-transfer universal force field in pure Rust (`msp_core`) covering **the entire periodic table (`Z = 1..86`, `H..Rn`)** with first-class **ASE `Calculator`**, **native Python**, and **local web playground** interfaces.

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
atoms.calc = ShellffCalculator(charge=0)

energy = atoms.get_potential_energy()   # eV
forces = atoms.get_forces()             # eV/A
charges = atoms.get_charges()           # e
dipole = atoms.get_dipole_moment()      # e*A (0D)

LBFGSLineSearch(atoms, logfile=None).run(fmax=0.01)
```

For **3D periodic cells** (`atoms.pbc = True`), `ShellffCalculator` automatically computes exact analytical Voigt-6 stress (`atoms.get_stress()` in `eV/Å³`). Opt-in scaling and MD options pass straight through:

```python
# O(N log N) 3D PBC SPME + ASPC-4 MD warm-start
atoms.calc = ShellffCalculator(
    charge=0,
    pbc_method="spme",
    spme_grid_spacing=0.65,
    warm_start_order=4,
    pcg_tol=1e-9,
)

# Large non-periodic systems: far_field="fmm" or far_field="cutoff"
atoms.calc = ShellffCalculator(charge=0, far_field="fmm", fmm_theta=0.45)
```

### 2. Native Python (No ASE Required)

```python
import numpy as np
from shellff import ShellffEngine  # or: from microsolvation_playground import ShellffEngine

# From .xyz file/string or raw (z, pos) arrays
eng = ShellffEngine.from_xyz("water.xyz", charge=0)
# eng = ShellffEngine.from_atoms(z, pos, charge=0, cell=cell)

res = eng.compute(eng.pos)              # energy, forces, charges, dipole, pcg_iters
opt = eng.optimize(eng.pos, fmax=0.01)  # native Rust LBFGSLineSearch
```

See [docs/shellff_guide.md](docs/shellff_guide.md) for the complete option table, NVE/Langevin MD, DACF IR spectra, and scope/limitations.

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
