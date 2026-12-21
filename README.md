# microsolvation-playground

A local web playground: one command starts a small Python server on `127.0.0.1`, the browser
page talks to it, and every calculation runs on your own machine.

- **Microsolvation** with the shellff force field (released table `2026.12.6` **"NA-ShellFF"**, `shellff-typing-3`, 68 atom types across 21 elements, 190-solvent catalog) and the Rust
  placement / iterative growth from multi-step-reactions-harness (`msp_core`, no PyTorch).
- **Geometry optimisation** with shellff (Rust L-BFGS, charges re-solved every step).
- **IR spectra** by finite differences with one of four engines: `shellff`, Mena-LAM
  (`mena-lab`), OrbMol v2 (`orb-models`) or AIMNet2 wB97M-D3 (`aimnet`), plus **dynamic MD DACF IR** (`task: "md_ir"`, NVE Velocity-Verlet or BAOAB Langevin MD with quantum-harmonic-corrected dipole-derivative autocorrelation spectra) on `shellff`. Intensities |dμ/dQ|² are **normalised so the
  strongest band is 1**; the plot shows sticks plus a Lorentzian-broadened curve. Full Hessian
  or a partial Hessian of the solute and its first solvation shell.
- **Engine comparison** on a molecule or a microsolvated cluster: IR spectra of all four engines
  overlaid (optionally with the bare solute as dashed lines, to see solvation shifts), and the
  optimised structures of all engines overlaid with pairwise RMSDs.

The design and interface contract is in [DESIGN.md](DESIGN.md).

## Install

```bash
cd microsolvation-playground
# 1. Rust extension + server environment (see crates/msp-core/README.md)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python maturin numpy pytest
(cd crates/msp-core && env -u CONDA_PREFIX VIRTUAL_ENV=$PWD/../../.venv PATH=$PWD/../../.venv/bin:$PATH \
    maturin develop --release)

# 2. Optional: Mena-LAM, OrbMol v2 and AIMNet2 for IR (CPU PyTorch, a separate venv)
uv venv --python 3.12 .venv-ml
uv pip install --python .venv-ml/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv-ml/bin/python orb-models \
    https://github.com/iatecoding/mena-lab/archive/refs/heads/main.zip
#    AIMNet2: the official package (isayevlab/aimnetcentral) pinned to 0.2.0 — aimnet >= 0.2.5 needs
#    nvalchemi-toolkit-ops >= 0.4.1, which conflicts with orb-models 0.7.0 (< 0.4); 0.2.0 keeps the CPU torch
uv pip install --python .venv-ml/bin/python "aimnet[ase]==0.2.0"

# 3. Optional: aseview (overlay of optimised structures), from the author's GitHub, main
#    branch (tested at commit 88837f2, version 1.0.0-beta.1, which has chrome="minimal"); not PyPI
uv pip install --python .venv/bin/python "aseview @ git+https://github.com/kangmg/aseview@88837f2"
```

aseview is only needed in the server environment (`.venv`); the pages are built there, never in
`.venv-ml`. Without it the page says so and uses its built-in 3Dmol viewer instead.

For an NVIDIA GPU install the CUDA build of torch in `.venv-ml` instead; the page then offers
`cuda` as a device. The default device is always `cpu`.

Model weights download on first use: Mena-LAM-s (`lam5-v1`, 35 MB, CC-BY-4.0) to
`~/.mena/models`, OrbMol v2 to `~/.cache/cached_path`, AIMNet2 `aimnet2-wb97m-d3` (members `_0`..`_3`,
4 x 8.8 MB) to `$AIMNET_CACHE_DIR` or `~/.cache/aimnet`. Tested versions in `.venv-ml`: torch 2.15.0+cpu,
aimnet 0.2.0, nvalchemi-toolkit-ops 0.3.1, warp-lang 1.20.1, orb-models 0.7.0, ase 3.30.0.

AIMNet2 (`aimnet2-wb97m-d3`) is the mean of the official four-member ensemble (energy, forces, atomic
charges), run in float64; the dipole is sum q_i (r_i − R_com). It covers H, B, C, N, O, F, Si, P, S, Cl,
As, Se, Br, I and closed-shell molecules only (multiplicity 1, any total charge): Na, K, Li, … are
reported as `aimnet2: unsupported element …` before anything runs (a failed row in a comparison;
the other engines continue). On `cpu` the AIMNet2 worker hides the GPU (`CUDA_VISIBLE_DEVICES=""`),
since aimnet's warp kernels would otherwise open a CUDA context.

## Run

```bash
./run.sh                                                                     # same as the next line
PYTHONPATH=python .venv/bin/python -m microsolvation_playground            # opens the browser
PYTHONPATH=python .venv/bin/python -m microsolvation_playground --port 9000 --no-browser
```

Options: `--port N` (default 8765, `0` = any free port), `--no-browser`, `--max-parallel N`
(jobs at once, default 2), `--ml-python PATH` (interpreter with torch; default
`$MSP_ML_PYTHON` or `.venv-ml/bin/python`).

Each job runs in its own worker subprocess, in whichever interpreter can import the engine
(`shellff` in `.venv`, `mena`/`orbmol`/`aimnet2` in `.venv-ml`), so a crash or a heavy torch import never
takes the server down; **Cancel** kills the worker.

## Using the page

1. Paste or upload an XYZ (or pick an example), set the total charge and multiplicity, **Check**.
2. **Optimise** (shellff) or **Microsolvate** with a solvent from the 190-solvent catalog
   (OrbMol v2-optimised geometries) and a molecule count. Clusters come back ranked with
   total and interaction energies (kcal/mol and eV); click a row to view it, colour atoms by
   charge, or **use as input**.
3. **IR spectrum** with the chosen engine (optionally optimised first with the same engine).
   Hover the plot for frequency and intensity; click a mode (or a band) to animate it in the 3D
   viewer at the top (its title shows engine · mode · frequency). **Hessian**: `full` (auto up to 40 atoms) or `solute + first
   shell` (partial Hessian: the solute — the fragment of atom 1 — and every solvent molecule with an
   atom within the cutoff are displaced, the rest stays fixed; 3k modes, no rotation projection,
   fixed atoms have zero displacement). The force-call count is shown before running.
4. **Compare engines** (tick it, choose engines; or use a cluster row's *IR (compare engines)* /
   *Optimise (compare engines)* buttons): one job per engine, run one after another; a failed or
   missing engine shows its error in place and does not stop the others.
   - IR: each engine optimises the input first (default), so each spectrum is at that engine's own
     minimum (the table reports how far it moved, RMSD to the input). One chart, each spectrum
     normalised to its own max = 1, fixed colours (shellff blue, Mena orange, OrbMol aqua, AIMNet2 plum); legend
     entries toggle series; sticks and stacked (offset) views; hover reads every engine at that
     wavenumber plus its nearest mode. *also bare solute* adds the isolated solute per engine as a
     dashed line. Strongest-10 mode tables per engine; clicking a row or a band animates that
     engine's (or bare solute's) mode in the 3D viewer at its own geometry; combined CSV and
     per-engine mode CSVs.
   - Optimise: aseview overlay of the final structures (Kabsch-aligned, optional grey input),
     table of energy, steps, convergence, fmax, time and pairwise heavy-atom / all-atom RMSD.
5. **Downloads**: XYZ, multi-frame XYZ (trajectory, clusters), spectrum and mode CSV, and the
   job recipe JSON.

shellff (`2026.12.6`, `shellff-typing-3`, **"NA-ShellFF"**) covers 21 elements: `H, Li, B, C, N, O, F, Na, Mg, Si, P, S, Cl, K, Ca, Zn, Se, Br, Rb, I, Cs` (68 atom types, up to 3,000+ atoms via `Solver::Auto` warm-started Jacobi-PCG + `fast_large.rs` cell-list/block-tiled Rayon, plus **full variational 3D Periodic Boundary Conditions** via `pbc.rs` — arbitrary triclinic cells, Ewald summation for charges/dipoles/permanent multipoles, multi-image short-range XR/dispersion/CT/$\sigma$-hole/H-bond, fragment unwrapping, analytical forces & stress tensor, and `make_ase_calculator()`). It operates **zero-topology directly from raw `.xyz` coordinates (+ optional total charge and optional 3×3 periodic `cell`)** via `ShellffEngine.from_xyz(xyz_text, charge=...)` / `ShellffEngine().setup(z, pos, charge=..., cell=...)` — no user topology, bond table, or atom-type file is required. Version `2026.12.6` adds permutation-invariant local-frame permanent dipoles ($\mu_{\parallel}$) & traceless quadrupoles ($Q_{zz}$) with analytical torques, unified intramolecular 1–4 (`0.5`) / 1–5+ (`1.0`) Slater core penetration + 1–5+ Thole polarization, directional $\cos^4(\psi)$-gated halogen $\sigma$-hole charge transfer (`Clc`/`Brc`/`Ic`), and a run-once 2D-Graph MPNN parameterizer (`gnn.rs`, `< 0.2 ms` once at `setup()`, `0.0 ms` per `eval()`). Rigid catalog fragments use exact OrbMol-v2 3D templates, while flexible catalog fragments and unseen molecules use conformer-invariant `GraphReference` bond/angle equilibria (`r0`, `theta0`, `q_ref` derived solely from the covalent graph and typing, giving a single consistent PES across conformers; coverage applies to non-reactive closed-shell systems with a fixed covalent graph per run). Python MD + dynamic IR utilities (`nve_velocity_verlet`, `langevin_md`, `dacf_ir_spectrum`) and the live `"md_ir"` server/UI task are available in `microsolvation_playground.md`. A cluster from microsolvation carries
its reference geometry (`ref_pos`); jobs on it rebuild the shellff model from that reference,
so energies match the microsolvation run.

## ShellFF `2026.12.6` ("NA-ShellFF") Benchmarks, Single-PES Consistency & Scaling

> **Full User Guide & API Reference**: See [docs/shellff_guide.md](docs/shellff_guide.md) for zero-topology quick-start examples, ASE `Calculator` usage, 3D PBC (`Direct` / `SPME`), large-system `FMM` & `Wolf Cutoff` selection, MD `ASPC`/`TCG` presets, complete keyword option tables, and scope/limitations.

### Training Provenance & Honest Audit

- **Clean Immutable Release (`2026.12.6`, `NA-ShellFF`)**: Fitted from `2026.12.5` on the `520`-species `train` split of `2026.12.20-orbmol-v8` (`102,066` `OrbMol v2` frames — including `openconf` neutral organic conformer ensembles & 30° torsion scans across 245 benchmark-disjoint organics, neutral/ionic clusters & $\sigma$-hole scans + `293` monomer Hessians — plus **ORCA 6.1.1 $\omega\text{B97M-V/def2-TZVPD}$** static dipoles and analytical CPHF $3\times 3$ polarizability tensors on all `469` neutral training monomers; exact `34` species / `11,264` frames held out in `holdout` with `0` dipole/polarizability labels) in two differentiable JAX L-BFGS-B stages (Stage 1: `2,984` `shellff-typing-3` physics parameters, `65` iters; Stage 2: joint table + `22,704`-weight 3-layer $d=32$ 2D-Graph MPNN, `345` iters with `gnn_l2 = 22.0`, static dipoles supervised strictly on exact ORCA DFT monomers (`1,407` components), `d_log_a`/`d_log_rep_k`/`w_bflux` pinned to `0`, unlocked `d_log_alpha` supervised by 4,221 DFT polarizability tensor components, invariant-graph GNN masking on water `Ow`/`Hw` and monatomic ions `deg == 0`, and hydrocarbon `C3-C3` torsion residuals masked) with **zero post-optimiser manual overrides** (`post_optimiser_overrides = []`, real release gate PASSED on all 11 checks against `2026.12.5`: holdout inter-E `1.066 → 0.917 kcal/mol`, intra-E `2.232 → 1.478 kcal/mol`, intra-F `0.1431 → 0.1142 eV/Å`, charge `0.0327 → 0.0244 e`, train DFT dipole `0.0516 → 0.0301 e·Å`).
- **Zero-Shot Scope & Split Transparency**: **0** frames, geometries, CCSD(T)/CBS energies, or experimental labels from `Wiggle150`, `TorsionNet500`, `GMTKN55`, `IHB100x10`, CCCBDB, or HyDRA-I were used in training. Category I subsets have `0%` covalent-graph overlap with all `554` training/catalog species; Category II subsets evaluate unseen benchmark geometries/clusters built from universal catalog solvents/ions. Note that **`HF` (`123` frames) and `Methanol` (`545` frames) are in `train`** (not holdout).
- **Same-Set Deterministic Gates**: Every number below comes from `runs/benchmarks/fair_benchmark/` (10 potentials on identical structures, charges & references), `runs/benchmarks/regression_gate.py`, and `runs/benchmarks/chem_gate.py`.

### 1. Fair 10-Potential Benchmark Overview (Same Structures, Charges & References; MAE in kcal/mol)

| Potential | Class | Core Cov. | Wiggle150 | TN100 / TN500 | GMTKN Intra(8) | GMTKN NC-Neu(5) | GMTKN NC-Ion(4) | WTMAD-2(16*) | IHB100 (eq) | IHB100x10 |
|---|---|---|---|---|---|---|---|---|---|---|
| UFF | Classical Universal FF | 1461/2262 | 56.94 | 3.15 / 3.79 | 338.45 | — | — | — | 197.93 (22/100) | 542.58 (220/1000) |
| MMFF94 | Classical Organic FF | 1640/2262 | 12.59 | 2.02 / 2.08 | 26.31 | — | — | — | 10.79 (43/100) | 10.49 (430/1000) |
| OpenFF Sage 2.2 | Classical SMIRNOFF FF | 2176/2262 | 21.24 | 1.39 / 1.46 | — | — | — | — | 12.86 | 24.93 |
| GFN-FF | Automated General FF | 2262/2262 | 37.94 | 1.41 / 1.38 | 26.57 | 24.87 | 41.51 | 27.22 | 76.09 | 74.24 |
| ShellFF `2026.12.5` | Polarizable General FF | 2262/2262 | 11.41 (`sh` 10.22) | 2.21 / 2.23 | 93.60 | 44.31 | 13.70 | 52.48 | 4.01 | 4.14 |
| **ShellFF `2026.12.6`** | **NA-ShellFF (`v3` + MPNN)** | **2262/2262** | **8.15 (`sh` 7.02)** | **1.49 / 1.56** | **55.17** | **26.39** | **11.07** | **23.11** | **4.52** | **4.72** |
| GFN2-xTB | Semi-Empirical QM | 2228/2262 | 14.60 | 0.76 / 0.77 | 23.24 | 10.97 | 4.60 | 16.51 | 2.81 (97/100) | 3.14 (967/1000) |
| AIMNet2 wB97M-D3 | MLIP (Neural) | 2250/2262 | 2.13 | 0.55 / — | 9.84 | 17.18 | — | — | 1.21 | 1.20 |
| OrbMol v2 | MLIP (Foundation) | 2262/2262 | 0.88 | 0.56 / — | 4.61 | 2.73 | 1.19 | 3.53 | 0.65 | 0.66 |
| UMA-S-1.2 omol | MLIP (Foundation) | 2262/2262 | 0.92 | 0.55 / — | 4.64 | 3.79 | 1.54 | 3.95 | 2.02 | 2.08 |

*\*WTMAD-2(16) uses Grimme's official weighting over all 16 non-bond-breaking GMTKN55 subsets (excluding `ICONF`'s 2 bond-isomer `H4P2O7` reactions outside non-reactive valence FF scope). Per-subset GMTKN55 highlights (`2026.12.5 → 2026.12.6`): `ACONF 0.81 → 0.16`, `BUT14DIOL 1.47 → 1.42`, `SCONF 4.76 → 3.25`, `MCONF 2.57 → 0.67`, `PCONF21 7.22 → 1.76`, `Amino20x4 4.41 → 1.02`, `ICONF(15 same-graph) 3.88 → 5.35`, `BHROT27 3.19 → 2.33`, `S66 1.66 → 0.96` (`HB 1.47 / Disp 0.42 / Mixed 1.00`), `S22 2.49 → 1.30`, `ADIM6 0.10 → 0.25`, `HAL59 7.25 → 4.13`, `CARBHB12 3.89 → 3.83`, `WATER27 24.01 → 15.05`, `IL16 5.32 → 4.83`, `AHB21 7.68 → 7.15`, `CHB6 4.16 → 5.53` (all same-graph single-PES gaps = `0.0`). `WTMAD-2(16) = 23.11` beats `GFN-FF` (`27.22`) by 4.11 points, `WATER27 = 15.05` beats `OpenFF` (`16.88`) & `MMFF94` (`17.04`), and `S66 = 0.96` beats `OpenFF` (`0.99`).*

### 2. Chemistry, Vibrational & Gas-Phase Regression Audit (Same Sets)

| Benchmark / Observable | Split Transparency | `2026.12.4` | `2026.12.5` | **`2026.12.6`** | Notes / Tradeoffs |
|---|---|---|---|---|---|
| **CCCBDB Dipole** (`64` gas-phase molecules, exp.) | Unseen exp. property | `0.212 D` (DMSO `2.95`) | `0.249 D` (DMSO `2.25`) | **`0.133 D`** (DMSO `3.29`, H₂O `1.76`) | **-47% vs `12.5`** (MSE `-0.032 D`; exp DMSO `3.96 D`, H₂O `1.857 D`); pure ORCA `wB97M-V/def2-TZVPD` dipole supervision |
| **CCCBDB Polarizability** (`72` gas-phase molecules, exp.) | Unseen exp. property | `0.702 Å³` | `0.496 Å³` | **`0.380 Å³`** | **-23% vs `12.5`** (MSE `-0.239 Å³`); ORCA `wB97M-V/def2-TZVPD` analytical polarizability tensors + unlocked `d_log_alpha` |
| **Same-196 Monomer IR (`>400 cm⁻¹` / all)** | Common `196` monomers (OrbMol ref.) | `22.89 / 23.32 cm⁻¹` | `22.70 / 23.87 cm⁻¹` | **`21.13 / 22.13 cm⁻¹`** | Intensity MAE **`12.58 km/mol`**, Pearson $r$ **`0.793`**, **`0` imaginary & `0` negative modes** across all 196 monomers; `293`-monomer `>400 cm⁻¹`: **`20.69`** train / **`23.35`** holdout |
| **73 Microsolvation Clusters RMSD (mean / med)** | `73` OrbMol clusters | `0.703 / 0.567 Å` | `0.672 / 0.594 Å` | **`0.714 / 0.614 Å`** | `0` bifurcated water dimers; monomer mean RMSD `0.064 Å` |
| **Acetone $C_{2v}$ Symmetry (`c2v_rmsd_A`)** | Relaxed monomer check | `0.24409 Å` (broken) | `0.00005 Å` | **`0.000048 Å`** | Exact $C_{2v}$ symmetry preserved |
| **$(\text{H}_2\text{O})_2$ Donor O–H Shift & $r(\text{O}\cdots\text{O})$** | Exp. `-56.0 cm⁻¹`, `2.976 Å` | `-141.7 cm⁻¹` | `-79.6 cm⁻¹` | **`-100.9 cm⁻¹`** (`2.858 Å`) | `0` bifurcated traps |
| **Gas-Phase Dimers & Shifts** (`NH4+·Ace`, `Li+·Bz`, `Pyr·H2O`, `HF`) | `HF` & `MeOH` in `train` | `27.7`, `39.3`, `-165.4`, `4098` | `29.0`, `32.8`, `-195.6`, `4097` | **`25.9`**, **`29.2`**, **`-157.2`**, **`4098`** | Exp.: `~26–27`, `38.3`, `-203`, `4138 cm⁻¹` (`Ace·H2O -114.6`, `Cl-·H2O -403.5`, `Li+·H2O -86.0`) |

### 3. Wall-Clock Speed Comparison (Energy + Forces, ms/eval on Same Machine)

*(Measured with `runs/benchmarks/fair_benchmark/speed_bench.py`; `2026.12.6` adds fused kernels, pre-cached `CachedFragment` + zero-alloc tiny monopole fast path, compact `MatPair`/`Pair` layouts, `fast_large.rs` cell-list + memory-free block-tiled Rayon far-field, and `< 1e-10 Eh` exact parity. Warm MD step times: `61`-at NVE MD `0.54 ms/step`, `300`-at `3.6 ms`, `900`-at `22.6 ms`, `1,800`-at `65.0 ms`, `3,000`-at `123.9 ms`, `3,002`-at macromolecule `97.2 ms`; peak RSS delta `+2.8 MB` at 33 at to `+109 MB` at 3,000 at.)*

| Engine / Hardware | Melatonin (`33` at) | Tetraglyme+LiClO₄+6H₂O (`61` at) | Water (`300` at) | Water (`900` at) | Water (`1,800` at) | Water (`3,000` at) |
|---|---|---|---|---|---|---|
| ShellFF `2026.12.5` (CPU 1t / Rayon) | `0.27 / 0.26 ms` | `0.45 / 0.35 ms` | `7.10 / 9.13 ms` | `111.97 / 56.49 ms` | `454.39 / 245.67 ms` | `1,202.66 / 637.50 ms` |
| **ShellFF `2026.12.6` (CPU 1t / Rayon)** | **`0.13 / 0.12 ms`** | **`0.47 / 0.46 ms`** | **`6.52 / 6.19 ms`** | **`114.51 / 37.69 ms`** | **`442.27 / 124.23 ms`** | **`1,097.34 / 228.72 ms`** |
| OpenFF Sage 2.2.1 (OpenMM CPU) | `2.60 ms` | N/A (`ClO4-` unsupp.) | `4.76 ms` | `3.03 ms` | `3.28 ms` | `3.68 ms` |
| GFN-FF (CPU 1t / 8t) | `7.0 / 8.0 ms` | `10.0 / 10.0 ms` | `119 / 111 ms` | `1,554 / 1,762 ms` | `18,418 / 11,924 ms` | N/A (timeout `>60s`) |
| GFN2-xTB (CPU 1t / 8t) | `27 / 20 ms` | N/A (`rc=128`) | `1,165 / 457 ms` | N/A (`rc=174`) | N/A | N/A |
| AIMNet2 wB97M-D3 (CPU / RTX 3080) | `39.2 / 57.9 ms` | N/A (`Li` unsupp.) | `390.2 / 71.8 ms` | `1,517 / 85.6 ms` | `4,238 / 112.0 ms` | `10,179 / 152.2 ms` |
| OrbMol v2 (CPU / RTX 3080) | `288.8 / 49.4 ms` | `486.3 / 46.7 ms` | `4,213 / 76.9 ms` | `— / 176.0 ms` | `— / 341.8 ms` | `— / N/A (cell err)` |
| UMA-S-1.2.1 omol (RTX 3080) | `103.3 ms` | `101.1 ms` | `160.5 ms` | `441.0 ms` | N/A (OOM 12 GB) | N/A (OOM 12 GB) |

![ShellFF 2026.12.6 Fair 10-Potential Benchmark Overview](docs/assets/shellff_2026_12_6_fair_benchmark.png)

### 4. Opt-In Linear / Quasi-Linear Scaling (PBC SPME, Non-Periodic FMM & Wolf Cutoff) & MD ASPC Acceleration

*(Default modes — Exact all-pairs non-periodic & Direct Ewald PBC, `warm_start_order=1`, `pcg_tol=1e-12`, `tcg_steps=0` — remain **100% unchanged**. All accelerated modes are pure Rust with zero new Cargo dependencies and opt-in per `compute()` / `eval()` call; benchmarked with `runs/benchmarks/fair_benchmark/linear_scaling_bench.py` on **4 CPU Rayon threads**.)*

- **3D PBC `pbc_method="spme"` ($O(N \log N)$)**: Pure-Rust mixed-radix 3D FFT + order-4/6 cardinal B-spline SPME (charges, dipoles, permanent quadrupoles, exact analytical forces & triclinic virial) + $O(N)$ triclinic periodic 3D cell-list. Beats Direct Ewald above ~500 atoms: **`361.8 ms` vs `1,549.2 ms` (`4.28×` faster) at `3,000` atoms** and **`785.1 ms` at `6,084` atoms** (`O(N^0.84)` vs `O(N^1.60)`), with **`0.0029 meV/atom` energy** and **`0.00008 eV/Å` max force** parity vs Direct Ewald.
- **Non-Periodic `far_field="fmm"` ($O(N)$) & `far_field="cutoff"` ($O(N)$)**: Algebraically symmetric Dual-Tree Cartesian FMM (`P=6`, exact P2P near-field) scales as `O(N^0.74)` (`1,507 ms` at `6,000` atoms, **`2,349 ms` vs `4,038 ms` (`1.72×` faster) at `10,002` atoms**, `dE = 0.30 meV/atom`, `max dF = 0.0030 eV/Å`); opt-in Wolf/DSF spherical cutoff (`r_cut=12 Å`) scales as `O(N^1.19)` (**`1,117 ms` at `10,002` atoms, `3.62×` faster**).
- **MD Acceleration (`warm_start_order=4`, `pcg_tol=1e-9`, `tcg_steps=3`)**: Multi-step Lagrange / Kolafa ASPC extrapolation across dipoles + covalent & intermolecular CT edges cuts steady-state PCG iterations by **2.1–2.4×** at `pcg_tol=1e-9` (exact NVE conservation) and **6.7–8.0× (`3.0` iters)** with `tcg_steps=3` (**`1.49–1.99×` wall-clock MD speedup**, `NVE σ(Etot) = 0.08–0.18 meV/atom`, PBC bulk water drift `-0.360` vs `-0.361 meV/at/ps` converged).

```python
eng = ShellffEngine().setup(z, pos, charge=0, cell=cell)
# 1) O(N log N) 3D PBC SPME
res = eng.compute(pos, pbc_method="spme", spme_grid_spacing=0.65, spme_order=6)
# 2) O(N) non-periodic FMM or Wolf cutoff (when cell=None)
res = eng.compute(pos, far_field="fmm", fmm_theta=0.45, fmm_leaf_size=24)
res = eng.compute(pos, far_field="cutoff", cutoff_rcut=12.0, cutoff_alpha=0.18)
# 3) MD ASPC + optional TCG (call eng.model.reset_warm_start() between trajectories)
res = eng.compute(pos, warm_start_order=4, pcg_tol=1e-9)   # or tcg_steps=3
```

![ShellFF 2026.12.6 Linear Scaling (FMM, Wolf Cutoff, PBC SPME) & MD ASPC Acceleration](docs/assets/shellff_2026_12_6_linear_scaling.png)

![ShellFF Rust Core Speedup & 3,002-Atom Scaling](docs/assets/shellff_2026_12_5_scaling.png)

## API (JSON, 127.0.0.1 only)

| Method | Path | |
|---|---|---|
| POST | `/api/jobs` | job spec `{"task", "structure", "params"}` → `{"id"}` |
| GET | `/api/jobs/<id>/events` | Server-Sent Events: `state`, `log`, `progress`, `frame`, `result`, `error` |
| POST | `/api/jobs/<id>/cancel` | kill the worker |
| GET | `/api/solvents`, `/api/solvents/<key>` | catalog |
| GET | `/api/engines` | availability, interpreter and devices per engine |
| POST | `/api/structure` | parse XYZ: formula, fragments, formal-charge guess, Hessian force-call estimate |
| POST | `/api/compare` | `{"task": "ir"\|"optimize", "structure", "params", "engines", "bare_solute"}` → `{"id", "jobs"}` (one child job each) |
| GET | `/api/compare/<id>` | states, per-engine numbers, combined spectra (IR) or RMSD matrices (optimise) |
| GET | `/api/compare/<id>/spectrum.csv`, `/modes.csv?key=<engine>` | combined spectra; one engine's modes |
| GET | `/api/compare/<id>/overlay.html?input=0\|1` | aseview overlay of the optimised structures |
| POST | `/api/compare/<id>/cancel` | cancel every child |

POST requests need `Content-Type: application/json` and `X-MSP: 1`; the `Host` header must be
`127.0.0.1:<port>` or `localhost:<port>` and a browser `Origin`, if sent, must be the page's own.

Job spec examples:

```json
{"task": "microsolvate", "structure": {"format": "xyz", "text": "...", "charge": -1},
 "params": {"solvent": "water", "n_solvent": 4, "seed": 0, "beam": 4, "n_out": 8}}
{"task": "ir", "structure": {"format": "xyz", "text": "...", "charge": 0, "spin": 1},
 "params": {"engine": "mena", "device": "cpu", "step": 0.01, "fwhm": 10, "optimize": true, "fmax": 0.01,
            "hessian": "auto", "shell_cutoff": 3.5}}
```

## Tests

```bash
.venv/bin/python -m pytest tests -q
```

`tests/test_ir.py` checks the IR code against a harmonic toy engine with exact answers
(diatomic frequency and intensity, 3N−6 / 3N−5 mode counts, CO2 symmetric stretch IR-inactive,
rotation invariance, normalisation, Lorentzian width); `tests/test_compare.py` covers the partial
Hessian, Cartesian modes, RMSD, comparison specs, CSV builders and the aseview overlay page;
`tests/test_aimnet2_engine.py` checks AIMNet2's element / multiplicity rejection and, when `aimnet` is
installed in `.venv-ml`, that consecutive geometries never reuse results and the water IR; `tests/test_server.py` starts the server
in a thread and runs real worker jobs (toy engine always, shellff when `msp_core` is built).

## Licences

3Dmol.js 2.5.5 is vendored in `static/vendor` (BSD-3-Clause, licence file alongside). Mena-Lab:
code Apache-2.0, weights CC-BY-4.0. orb-models: Apache-2.0; check the OrbMol weights' terms
before redistributing results commercially. aimnet: MIT; check the AIMNet2 weights' terms likewise.
