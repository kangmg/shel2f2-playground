# ShellFF Unified Python API & Parameter Reference

This document is the complete reference for the unified ShellFF Python API:
`ShellffCalculator`, `ShellffEngine`, `ShellffMD`, `ShellffConfig`, and the CUDA query helpers `cuda_is_available()` and `cuda_device_count()`.

```python
from shellff import (
    ShellffCalculator,
    ShellffEngine,
    ShellffMD,
    ShellffConfig,
    cuda_is_available,
    cuda_device_count,
)
```

---

## 1. Design Principles

1. **Unified `device` parameter** across `ShellffCalculator`, `ShellffEngine`, and `ShellffMD`:
   `"auto" | "cpu" | "cuda" | "cuda:N"`.
2. **Unified `mode` presets** across single-point, geometry optimization, and MD:
   `"accurate" | "default" | "fast" | "turbo"` (`"standard"` is an alias for `"default"`).
3. **`None`-default fine-grained overrides**:
   Every detailed numerical parameter defaults to `None` (*inherit from `mode` preset*).
   Passing any non-`None` value — including explicit `False` — overrides **only** that parameter.
   Precedence is strictly:
   ```text
   explicit keyword argument  >  ShellffConfig (non-None fields)  >  mode preset  >  default
   ```
4. **Eager validation**:
   Unknown keyword arguments (with typo hints), mutually exclusive `mode=` + `config=`, invalid devices/indices, and conflicting knobs (e.g. `constrain_xh=True` with `inner_steps > 1`, or `precision="mixed"` on CPU) raise immediately at construction time.
5. **Inspectable resolved state**:
   Every `ShellffCalculator`, `ShellffEngine`, and `ShellffMD` exposes:
   - `.config` — immutable resolved `ShellffConfig` (with `.to_dict()` and `.replace(...)`)
   - `.resolved_device` — concrete device string (`"cpu"` or `"cuda:N"`)
   - `.backend` — concrete execution backend label

---

## 2. Device Inspection & Selection

### Helpers

| Function | Return Type | Description |
|---|---|---|
| `cuda_is_available()` | `bool` | `True` when `msp_core` is built with `cuda-skip-miri` and at least one CUDA GPU is visible. |
| `cuda_device_count()` | `int` | Number of visible CUDA GPUs (`0` on CPU-only builds or machines without GPUs). |

### `device` Values

| Value | Meaning |
|---|---|
| `"auto"` *(default)* | Selects `"cuda:0"` when CUDA is available and the geometry/settings are CUDA-supported; otherwise cleanly falls back to `"cpu"`. |
| `"cpu"` | Forces CPU execution (FP64). |
| `"cuda"` | Equivalent to `"cuda:0"`. Requires CUDA availability and 3D PBC. |
| `"cuda:N"` | Pins execution (including all CUDA streams, cuFFT plans, thread-local workspace caches, and GPU-resident MD state) to GPU index `N` (`0 <= N < cuda_device_count()`). Multi-GPU safe via per-device RAII device guards and per-device caches. |

### `"auto"` Resolution Matrix

| API | Geometry / Options | CUDA Available? | Resolved Device | `.backend` |
|---|---|---|---|---|
| `ShellffCalculator` / `ShellffEngine` | 3D PBC, `slab_axis=None`, `pbc_method != "direct"` | Yes | `"cuda:0"` | `"cuda-mixed"` or `"cuda"` |
| `ShellffCalculator` / `ShellffEngine` | 0D (`pbc=False`) | Yes/No | `"cpu"` | `"cpu"` |
| `ShellffCalculator` / `ShellffEngine` | 3D PBC + `slab_axis != None` | Yes/No | `"cpu"` | `"cpu"` |
| `ShellffCalculator` / `ShellffEngine` | 3D PBC + explicit `pbc_method="direct"` | Yes/No | `"cpu"` | `"cpu"` |
| `ShellffMD` | 3D PBC orthorhombic (sides > 9 Å), unconstrained or `FixAtoms` only (supports `slab_axis`) | Yes | `"cuda:0"` | `"cuda-md"` (GPU-resident) |
| `ShellffMD` | 3D PBC triclinic or box ≤ 9 Å or non-`FixAtoms` constraints, `slab_axis=None` | Yes | `"cuda:0"` | `"respa-cuda"` or `"ase-cuda"` |
| `ShellffMD` | 0D (`pbc=False`), or no CUDA, or triclinic + `slab_axis != None` | Yes/No | `"cpu"` | `"respa-cpu"` or `"ase-cpu"` |

> **Note:** Passing explicit `device="cuda"` or `device="cuda:N"` on a 0D system (`pbc=False`) raises `ValueError` rather than silently falling back to CPU.

---

## 3. Mode Presets

All modes accept `"standard"` as an alias for `"default"`.

### 3.1 Single-Point & Optimization (`ShellffCalculator`, `ShellffEngine`)

| Parameter | `accurate` (CPU) | `accurate` (CUDA) | `default` / `standard` | `fast` | `turbo` |
|---|---|---|---|---|---|
| `precision` | `"fp64"` | `"fp64"` | `"mixed"` (CUDA) / `"fp64"` (CPU) | `"mixed"` (CUDA) / `"fp64"` (CPU) | `"mixed"` (CUDA) / `"fp64"` (CPU) |
| `pbc_method` (3D) | `"direct"` | `"spme"` | `"spme"` | `"spme"` | `"spme"` |
| `spme_order` (3D) | `6` *(if spme)* | `6` | `6` | `4` | `4` |
| `spme_grid_spacing` (3D, Å) | `0.45` *(if spme)* | `0.45` | `0.65` | `0.65` | `0.80` |
| `ewald_tol` (3D) | `1e-10` | `1e-8` | `1e-8` | `1e-8` | `1e-8` |
| `r_cut_ewald` (3D, Å) | `9.525` *(18 bohr)* | `8.47` *(16 bohr)* | `8.47` | `6.35` *(12 bohr)* | `6.35` |
| `r_cut_disp` (3D, Å) | `12.70` *(24 bohr)* | `11.64` *(22 bohr)* | `11.64` | `8.47` | `6.35` |
| `pcg_tol` | `1e-12` | `1e-10` | `1e-10` | `1e-9` | `1e-7` |
| `warm_start_order` | `1` | `1` | `4` | `4` | `4` |
| `tcg_steps` | `0` | `0` | `0` | `0` | `0` |
| `far_field` (0D) | `"exact"` | `"exact"` | `"exact"` | `"fmm"` | `"cutoff"` |
| `fmm_theta` / `fmm_leaf_size` (0D) | — | — | — | `0.45` / `32` | — |
| `cutoff_rcut` / `cutoff_alpha` (0D) | — | — | — | — | `12.0` Å / `0.25` Å⁻¹ |

### 3.2 GPU-Resident MD (`ShellffMD`, `backend="cuda-md"`)

`ShellffMD` automatically inspects the perceived fragments and classifies the system as:
- **`"water"`**: water (`H2O`), aqueous ions (`Na+`, `Cl-`, etc.), and solid+water interfaces (`solid_overlay` + `H2O`/ions).
- **`"organic"`**: any system containing non-water polyatomic molecules (e.g. DMSO, ethanol, organic electrolytes, organic+water mixtures).
- **`"pure_solid"`**: bond-free monatomic solids / ions with no covalent molecules (`inner_steps=1`, `water_predictor=False`).

#### Shared GPU-Resident Parameters Across System Kinds

| Parameter | `accurate` | `default` / `standard` | `fast` | `turbo` |
|---|---|---|---|---|
| `precision` | `"fp64"` | `"mixed"` | `"mixed"` | `"mixed"` |
| `fast_reciprocal` | `False` (4-grid) | `False` (4-grid) | `False` (4-grid) | `True` (1-grid) |
| `spme_order` | `6` | `6` | `4` | `4` |
| `spme_grid_spacing` (Å) | `0.45` | `0.65` | `0.65` | `0.65` |
| `r_cut_ewald` (Å) | `8.47` | `8.47` | `6.35` | `6.35` |
| `r_cut_disp` (Å) | `11.64` | `11.64` | `8.47` | `6.35` |
| `pcg_tol` | `1e-10` | `1e-10` | `1e-10` | `1e-10` |
| `xl_kappa` | `0.8` | `0.8` | `0.8` | `0.8` |

#### System-Kind-Specific GPU-Resident Parameters

| System Kind | Parameter | `accurate` | `default` / `standard` | `fast` | `turbo` |
|---|---|---|---|---|---|
| **`water`** *(H2O / ions / solid+water)* | `timestep` | `0.25 fs` | `0.50 fs` | `0.75 fs` | `0.75 fs` |
| | `inner_steps` | `1` | `2` | `3` | `3` |
| | `water_predictor` | `False` | `True` | `True` | `True` |
| | `xl_charge_tol` | `1e-3` | `1e-3` | `1e-3` | `1e-3` |
| | `corrector_steps` | `0` | `0` | `0` | `0` |
| **`organic`** *(general molecules)* | `timestep` | `0.25 fs` | `0.75 fs` | `1.50 fs` | `2.00 fs` |
| | `inner_steps` | `1` | `3` | `1` | `1` |
| | `constrain_xh` | `False` | `False` | `True` | `True` |
| | `hmr_mass` (amu) | `None` | `None` | `None` | `3.0` *(if safe)* |
| | `corrector_steps` | `0` | `2` | `2` | `2` |
| | `xl_charge_tol` | `1e-3` | `3e-3` | `5e-3` | `6e-3` |
| **`pure_solid`** *(bond-free solid)* | `timestep` | `0.25 fs` | `0.50 fs` | `0.75 fs` | `0.75 fs` |
| | `inner_steps` | `1` | `1` | `1` | `1` |
| | `xl_charge_tol` | `1e-3` | `1e-3` | `1e-3` | `1e-3` |

### 3.3 CPU / ASE Fallback MD (`ShellffMD`, `backend="respa-*" | "ase-*"`)

When running on CPU, 0D clusters, triclinic cells, small boxes (≤ 9 Å), or non-`FixAtoms` constraints:
- Force evaluation inherits the corresponding single-point preset (Table 3.1).
- GPU-resident-only acceleration flags default to off (`fast_reciprocal=False`, `water_predictor=False`, `constrain_xh=False`, `hmr_mass=None`, `corrector_steps=0`).
- For unconstrained 3D PBC molecules (`ShellffRESPA`), `accurate` uses `0.25 fs / inner=1`, `default` uses `0.50 fs / inner=2` (water) or `0.75 fs / inner=3` (organic), and `fast`/`turbo` use `0.75 fs / inner=3` (keeping inner substep at `0.25 fs` safely without SHAKE).
- For 0D or constrained systems (ASE `VelocityVerlet`/`Langevin`), `accurate` uses `0.25 fs / inner=1` and `default`/`fast`/`turbo` use `0.50 fs / inner=1`.

---

## 4. Complete Parameter Reference

All detailed parameters default to `None` (= inherit from `mode` preset).

### 4.1 Execution, Presets & Precision

| Parameter | Type | Default | Valid Values / Constraints | Applies To |
|---|---|---|---|---|
| `device` | `str \| None` | `"auto"` | `"auto"`, `"cpu"`, `"cuda"`, `"cuda:N"` (`N >= 0`). | Calc, Engine, MD, Config |
| `mode` | `str \| None` | `"default"` | `"accurate"`, `"default"` (`"standard"`), `"fast"`, `"turbo"`. Mutually exclusive with `config`. | Calc, Engine, MD, Config |
| `config` | `ShellffConfig \| None` | `None` | Reusable immutable configuration. Mutually exclusive with `mode`. | Calc, Engine, MD |
| `precision` | `str \| None` | `None` | `"fp64"` (double) or `"mixed"` (FP32 short-range / FP64 electrostatics, **CUDA only**). Passing `precision="mixed"` with `device="cpu"` raises `ValueError`. | Calc, Engine, MD, Config |

### 4.2 System & Topology

| Parameter | Type | Default | Description | Applies To |
|---|---|---|---|---|
| `charge` | `int \| None` | `None` | Total integer charge. Precedence: explicit `charge` > `atoms.info["charge"]` > `round(sum(formal_charges))` > `0`. | Calc, MD, Engine (`setup`) |
| `fragment_ids` | `array-like[int] \| None` | `None` | Per-atom non-negative fragment IDs. Falls back to `atoms.arrays["fragment_id"]`, else automatic covalent perception (`msp_core.detect_fragments`). | Calc, MD, Engine (`setup`) |
| `formal_charges` | `array-like[float] \| None` | `None` | Per-atom formal charges (e). Falls back to `atoms.arrays["formal_q"]`, else automatic assignment (`msp_core.formal_charges`). | Calc, MD, Engine (`setup`) |
| `overlay` | `dict \| str \| Path \| None` | `None` | Solid/interface overlay JSON spec (`shellff-solid-overlay-1` dict, JSON text, or file path). | Calc, MD, Engine |
| `atom_solid_types` | `Sequence[str \| None] \| None` | `None` | Per-atom solid overlay type names (`None`/`""` keeps built-in molecular typing). Falls back to `atoms.arrays["shellff_type"]`, else overlay `element_map`. | Calc, MD, Engine (`setup`) |

### 4.3 3D PBC Electrostatics & Cutoffs

| Parameter | Type | Unit | Default | Valid Range & Notes |
|---|---|---|---|---|
| `pbc_method` | `str \| None` | — | `None` | `"spme"` (alias `"pme"`) or `"direct"` (alias `"exact"`). |
| `spme_order` | `int \| None` | — | `None` | Cardinal B-spline order: `4` or `6`. Order `6` is exact for permanent quadrupoles; order `4` is faster. |
| `spme_grid_spacing` | `float \| None` | Å | `None` | Target FFT mesh spacing (`> 0`). Smaller = higher accuracy. |
| `ewald_tol` | `float \| None` | — | `None` | Ewald splitting tolerance in `(0, 1)`. |
| `r_cut_ewald` | `float \| None` | Å | `None` | Real-space Ewald cutoff (`> 0`). |
| `r_cut_disp` | `float \| None` | Å | `None` | Short-range exchange + dispersion cutoff (`> 0`). |
| `slab_axis` | `int \| str \| None` | — | `None` | Periodic slab vacuum axis for 2D dipole correction: `0/1/2` or `"x"/"y"/"z"` (`bool` rejected). Supported on CPU single-point and GPU-resident `ShellffMD`. |
| `electric_field` | `Sequence[float] \| None` | V/Å | `None` | Uniform Cartesian external electric field `(Ex, Ey, Ez)` under 3D PBC. |

### 4.4 Polarizable Solver & 0D Far-Field

| Parameter | Type | Unit | Default | Valid Range & Notes |
|---|---|---|---|---|
| `pcg_tol` | `float \| None` | — | `None` | Relative PCG convergence tolerance (`> 0`). |
| `warm_start_order` | `int \| None` | — | `None` | Kolafa ASPC predictor order (`1..6`). `1` = stateless/previous step; `4` = ASPC-4 MD acceleration. |
| `tcg_steps` | `int \| None` | — | `None` | Truncated Conjugate Gradient steps (`>= 0`). `0` = full PCG to `pcg_tol`. |
| `far_field` | `str \| None` | — | `None` | 0D far-field algorithm: `"exact"` ($O(N^2)$), `"fmm"` / `"tree"` ($O(N)$ Cartesian FMM), or `"cutoff"` / `"wolf"` ($O(N)$ Wolf/DSF). |
| `fmm_theta` | `float \| None` | — | `None` | FMM multipole acceptance criterion in `(0, 1)` (default `0.45` when `far_field="fmm"`). |
| `fmm_leaf_size` | `int \| None` | atoms | `None` | Maximum atoms per FMM leaf (`>= 1`, default `32`). |
| `cutoff_rcut` | `float \| None` | Å | `None` | Wolf/DSF cutoff radius (`> 0`, default `12.0` Å). |
| `cutoff_alpha` | `float \| None` | Å⁻¹ | `None` | Wolf/DSF damping parameter (`>= 0`, default `0.25` Å⁻¹). |
| `charge_predict_tol` | `float \| None` | — | `None` | Guarded atomic charge predictor tolerance for single-point periodic MD (`> 0`). Mutually exclusive with `xl_charge_tol`. *(Calculator/Engine only.)* |

### 4.5 Molecular Dynamics (`ShellffMD` & XL Polarization)

| Parameter | Type | Unit | Default | Valid Range & Notes |
|---|---|---|---|---|
| `timestep` | `float \| None` | ASE time (`units.fs`) | `None` | Outer integration timestep (`> 0`). Pass e.g. `0.5 * ase.units.fs`. |
| `inner_steps` | `int \| None` | — | `None` | r-RESPA intramolecular substeps per outer step (`>= 1`). Conflicts with `constrain_xh=True` when `> 1`. |
| `temperature_K` | `float \| None` | K | `None` | Target Langevin bath temperature (`>= 0`). If specified while `friction=None`, `friction` automatically defaults to `0.01 / units.fs`. |
| `friction` | `float \| None` | inverse ASE time | `None` | Langevin friction (`>= 0`). `0.0` (or `None` without `temperature_K`) selects NVE Velocity Verlet. Explicit `friction=0.0` with `temperature_K` raises `ValueError`. |
| `seed` | `int \| None` | — | `None` | Non-negative RNG seed for Langevin noise (default `0`). |
| `xl_charge_tol` | `float \| None` | — | `None` | Guarded extended-Lagrangian (XL-BOMD) relative charge residual threshold (`> 0`) before PCG fallback. |
| `xl_kappa` | `float \| None` | — | `None` | XL-BOMD dimensionless stiffness $(\omega \Delta t)^2 > 0$ (default `0.8`). On Calculator/Engine, requires `xl_charge_tol`. |
| `water_predictor` | `bool \| None` | — | `None` | *(GPU-resident water MD only)* Propagate potential relative to isolated-water baseline. Requires `inner_steps > 1`. |
| `fast_reciprocal` | `bool \| None` | — | `None` | *(GPU-resident MD only)* `True` enables the 1-grid fast reciprocal SPME path (vs 4-grid exact quadrupole mesh). |
| `constrain_xh` | `bool \| None` | — | `None` | *(GPU-resident organic MD only)* SHAKE/RATTLE constraints on covalent X–H bonds. Cannot combine with `inner_steps > 1`. |
| `hmr_mass` | `float \| bool \| None` | amu | `None` | *(GPU-resident organic MD only)* Hydrogen Mass Repartitioning target H mass (`> 0`, e.g. `3.0`). Pass `hmr_mass=False` (or `0`) to explicitly disable HMR in `mode="turbo"`. |
| `corrector_steps` | `int \| None` | — | `None` | *(GPU-resident MD only)* Number of SC-XL-BOMD self-consistent Jacobi corrector iterations (`>= 0`, default `2` for organic MD). |

---

## 5. `atoms.info` and `atoms.arrays` Conventions

Both `ShellffCalculator` and `ShellffMD` symmetrically recognize the following ASE metadata when explicit constructor kwargs are omitted:

| Field | Location | Type | Purpose |
|---|---|---|---|
| `"charge"` | `atoms.info["charge"]` | `int` | Total system charge. |
| `"fragment_id"` | `atoms.arrays["fragment_id"]` | `int64[N]` | Explicit covalent fragment IDs. |
| `"formal_q"` | `atoms.arrays["formal_q"]` | `float64[N]` | Explicit per-atom formal charges (e). |
| `"shellff_type"` | `atoms.arrays["shellff_type"]` | `str[N]` | Per-atom solid overlay type names (`""`, `"_"`, or `None` = molecular). |

---

## 6. Class & Method Reference

### `ShellffConfig`

Immutable frozen dataclass holding all ShellFF settings.

- `ShellffConfig(device="auto", mode="default", **overrides)` — validates all fields eagerly; fields left as `None` remain portable across 0D/3D and CPU/CUDA until resolved by a calculator, engine, or MD runner.
- `ShellffConfig.from_mode(mode="default", *, device="auto", target="calculator", system_kind="water", **overrides)` — returns a concretely resolved `ShellffConfig` (resolving `device="auto"` to `"cuda:0"` or `"cpu"`) for inspection or device-pinned reuse.
- `cfg.to_dict() -> dict` — plain dictionary of all fields.
- `cfg.replace(**overrides) -> ShellffConfig` — returns a validated copy with selected fields replaced.

### `ShellffCalculator`

ASE `Calculator` supporting `energy`, `free_energy`, `forces`, `stress` (Voigt-6 in `eV/Å³` under 3D PBC), `charges`, and `dipole` (0D).

- Properties: `.config`, `.resolved_device`, `.backend`
- Methods: `.reset_warm_start()`

### `ShellffEngine`

Native Python interface (no ASE required).

- Constructors: `ShellffEngine(device=None, overlay=None, *, mode=None, config=None, **overrides)`, `ShellffEngine.from_xyz(...)`, `ShellffEngine.from_atoms(...)`
- Properties: `.config`, `.resolved_device`, `.backend`, `.device`
- Methods:
  - `.setup(z, pos, charge=0, spin=1, fragment_ids=None, formal_charges=None, ref_pos=None, graph_bonds=None, graph_angles=None, cell=None, atom_solid_types=None)`
  - `.compute(pos, cell=None, **eval_kwargs) -> dict`
  - `.optimize(pos, fmax=0.05, max_steps=500, callback=None, cell=None, **eval_kwargs) -> dict` (forwards resolved device, mode, and eval overrides to Rust L-BFGS)
  - `.reset_warm_start()`

### `ShellffMD`

Unified MD driver dispatching between GPU-resident `_WaterMD` and CPU/ASE integrators.

- Properties: `.config`, `.resolved_device`, `.backend`, `.system_kind`, `.dt`, `.inner_steps`, `.nsteps`, `.atoms`
- Methods:
  - `.run(steps: int) -> dict` — advances by `steps` outer intervals and returns a snapshot dict with keys:
    `positions` `(N, 3)` Å, `velocities` `(N, 3)` ASE units, `forces` `(N, 3)` eV/Å, `charges` `(N,)` e, `step`, `inner_step`, `force_evaluations`, `charge_residual`, `max_residual`, `propagated`, `fallbacks`. `run(0)` reads state without advancing.
  - `.get_atoms(steps: int = 0) -> Atoms` — advances by `steps` and returns an independent `Atoms` copy with a `SinglePointCalculator` (forces, charges, and energy on CPU/ASE) and trajectory counters in `atoms.info`.
  - `.attach(func, interval: int = 1, *args, **kwargs)` — attaches an observer called every `interval` outer steps (step 0 + every multiple of `interval`). On GPU-resident runs, `run()` automatically batches GPU steps between observer intervals to preserve CUDA graph throughput while keeping `md.atoms` synchronized at every callback.

---

## 7. Backwards Compatibility & Migration

All legacy classes and keyword arguments continue to work with `DeprecationWarning` and preserved legacy defaults:

| Legacy API | Replacement |
|---|---|
| `ShellffCalculator(pbc_backend="cpu")` | `ShellffCalculator(device="cpu")` |
| `ShellffCalculator(pbc_backend="cuda")` | `ShellffCalculator(device="cuda:0", precision="fp64")` |
| `ShellffCalculator(pbc_backend="cuda-mixed")` | `ShellffCalculator(device="cuda:0", precision="mixed")` |
| `make_ase_calculator(...)` | `ShellffCalculator(...)` |
| `ShellffCudaMD(atoms, dt, mixed=True, ...)` | `ShellffMD(atoms, dt, device="cuda:0", precision="mixed", ...)` or `ShellffMD(atoms, mode="default")` |
| `ShellffRESPA(atoms, dt, inner_steps=2, ...)` | `ShellffMD(atoms, dt, device="cpu", inner_steps=2, ...)` |

---

## 8. Examples

### 8.1 0D & 3D PBC Single-Point and Optimization

```python
from ase.build import molecule
from ase.optimize import LBFGS
from shellff import ShellffCalculator, ShellffEngine

# 0D molecule: device="auto" automatically selects CPU
mol = molecule("H2O")
mol.calc = ShellffCalculator(mode="accurate")
e_mol = mol.get_potential_energy()
print(mol.calc.resolved_device, e_mol)

# 3D PBC: device="auto" uses cuda:0 if available, else cpu
box = molecule("H2O", cell=[3.1, 3.1, 3.1], pbc=True).repeat((4, 4, 4))
box.calc = ShellffCalculator(mode="default")  # or mode="fast" / "turbo"
e_box = box.get_potential_energy()
print(box.calc.resolved_device, box.calc.backend, e_box)

# Native Rust L-BFGS optimization on GPU 0 (or CPU if no GPU)
eng = ShellffEngine.from_atoms(box.numbers, box.positions, cell=box.cell.array, mode="default")
opt = eng.optimize(box.positions, fmax=0.05, max_steps=100)
```

### 8.2 Multi-GPU Selection

```python
from shellff import ShellffCalculator, cuda_device_count

if cuda_device_count() >= 2:
    calc_gpu1 = ShellffCalculator(device="cuda:1", mode="fast")
```

### 8.3 Unified `ShellffMD` (Water, General Organic, and Custom Overrides)

```python
from ase import units
from ase.build import molecule
from shellff import ShellffMD, ShellffConfig

# Bulk water NVT at 300 K (friction defaults to 0.01 / fs; timestep/inner_steps from mode="fast")
water_box = molecule("H2O", cell=[3.1, 3.1, 3.1], pbc=True).repeat((4, 4, 4))
md = ShellffMD(water_box, mode="fast", temperature_K=300.0)
print(md.resolved_device, md.backend, md.system_kind, md.config.to_dict())

energies_or_steps = []
md.attach(lambda: energies_or_steps.append(md.nsteps), interval=10)
snap = md.run(100)
atoms_final = md.get_atoms()

# General organic liquid in turbo mode, but explicitly disabling HMR
dmso_box = ...  # 3D PBC orthorhombic box (> 9 A per side)
md_org = ShellffMD(
    dmso_box,
    mode="turbo",
    hmr_mass=False,          # explicit disable overrides turbo's 3.0 amu HMR
    timestep=1.5 * units.fs, # override only timestep
    temperature_K=300.0,
)

# Reusable immutable ShellffConfig with per-call override
base_cfg = ShellffConfig(device="auto", mode="fast", spme_order=6)
calc = ShellffCalculator(config=base_cfg, pcg_tol=1e-10)
```
