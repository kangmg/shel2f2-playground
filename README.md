# microsolvation-playground

A local web playground: one command starts a small Python server on `127.0.0.1`, the browser
page talks to it, and every calculation runs on your own machine.

- **Microsolvation** with the shellff force field (released table `2026.12.5`, `shellff-typing-2`, 68 atom types across 21 elements, 190-solvent catalog) and the Rust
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

shellff (`2026.12.5`, `shellff-typing-2`) covers 21 elements: `H, Li, B, C, N, O, F, Na, Mg, Si, P, S, Cl, K, Ca, Zn, Se, Br, Rb, I, Cs` (68 atom types, up to 3,000+ atoms via `Solver::Auto` warm-started Jacobi-PCG + Rayon). It operates **zero-topology directly from raw `.xyz` coordinates (+ optional total charge)** via `ShellffEngine.from_xyz(xyz_text, charge=...)` / `ShellffEngine().setup(z, pos, charge=...)` — no user topology, bond table, or atom-type file is required. Rigid catalog fragments use exact OrbMol-v2 3D templates, while flexible catalog fragments and unseen molecules use conformer-invariant `GraphReference` bond/angle equilibria (`r0`, `theta0`, `q_ref` derived solely from the covalent graph and typing, giving a single consistent PES across conformers; coverage applies to non-reactive closed-shell systems with a fixed covalent graph per run). Python MD + dynamic IR utilities (`nve_velocity_verlet`, `langevin_md`, `dacf_ir_spectrum`) and the live `"md_ir"` server/UI task are available in `microsolvation_playground.md`. A cluster from microsolvation carries
its reference geometry (`ref_pos`); jobs on it rebuild the shellff model from that reference,
so energies match the microsolvation run.

## ShellFF `2026.12.5` Benchmarks, Single-PES Consistency & Scaling

### Training Provenance & Honest Audit

- **Clean Immutable Release (`2026.12.5`)**: Fitted on the `275`-species `train` split of `2026.12.17-orbmol-v5` (`92,160` `OrbMol v2` frames with `float64` latent charges + `293` monomer Hessians; `34` species / `10,782` frames held out in `holdout`) in one joint L-BFGS-B stage with **zero post-optimiser manual overrides** (`post_optimiser_overrides = []`, real `before` gate against `2026.12.4`). In-optimiser physical priors/bounds are recorded verbatim in the table provenance: atomic `alpha` anchored to `2026.12.3` (`±0.08` log, curing `2026.12.4`'s 14-type bound collapse), global `bond_sigma`/`a_thole`/`s6`/`s8` anchored to `2026.12.4`, `|v6| ≤ 2.5e-4 Eh` on rotatable `sp3-sp2` torsions (curing acetone $C_{2v}$ breaking), `|v1,v2,v4| ≤ 2.5e-4 Eh` on alkane `C3-C3`, polar-H/cation `rep_k` floors, and `Mg2+/Ca2+/Zn2+` `a`/`rep_k` held fixed. *(For historical transparency: `2026.12.4` included ~30 post-optimiser overrides and an in-place update prior to immutable release enforcement; both tables share 8 fixed kernel constants in `intra.rs` for 3-body H-bond donor softening and 1–5+ H-bond damping.)*
- **Zero-Shot Scope & Split Transparency**: **0** frames, geometries, CCSD(T)/CBS energies, or experimental labels from `Wiggle150`, `TorsionNet500`, `GMTKN55`, CCCBDB, or HyDRA-I were used in training. Category I subsets have `0%` covalent-graph overlap with all `309` catalog species; Category II subsets evaluate unseen benchmark geometries/clusters built from universal catalog solvents/ions. Note that **`HF` (`123` frames) and `Methanol` (`545` frames) are in `train`** in `2026.12.17-orbmol-v5` (not holdout).
- **Same-Set Deterministic Gates**: Every number below comes from `runs/benchmarks/regression_gate.py` and `runs/benchmarks/chem_gate.py` run identically across `2026.12.3`, `2026.12.4` (v0.3.0 wheel), and `2026.12.5` (single-PES + Rayon wheel).

### 1. Category I — Strictly Unseen Zero-Shot Conformer & 360° Torsion Benchmarks (`0%` Species Overlap)

*(kcal/mol MAE; `shared / raw_xyz` shown together. In `2026.12.5`, conformer-invariant `GraphReference` collapses the `shared` vs `raw_xyz` single-PES gap to `0.0` across all same-graph GMTKN55 subsets.)*

| Benchmark Suite | `2026.12.3` (`sh / raw`) | `2026.12.4` (`sh / raw`) | **`2026.12.5` (`sh / raw`)** | Context / External Baselines |
|---|---|---|---|---|
| **Wiggle150** (`150` strained drug conformers, DLPNO-CCSD(T)/CBS) | `13.36 / 16.51` | `10.59 / 11.16` (gap `8.40`) | **`10.22 / 11.41`** (gap **`1.19`**) | `GFN-FF 37.94`, `OpenFF-Sage 27.23`, `MACE 26.60`, `GFN2-xTB 14.60`, `Orb-D3-v2 (teacher) 9.24`, `ANI-2x 4.41`, `AIMNet2 2.39` |
| **TorsionNet500** (`500 × 24` scans, mean / med / barrier) | `2.72 / 1.87 / 4.94` | `2.18 / 1.68 / 3.81` | **`2.23 / 1.73 / 3.83`** | `500/500` evaluated (`0` failures) |
| **GMTKN55 `BUT14DIOL`** (`64` 1,4-butanediol conformers) | `9.68 / 14.99` | `2.90 / 7.85` (gap `4.95`) | **`1.47 / 1.47`** (gap **`0.0`**) | `5.3×` raw-`.xyz` improvement over `12.4` |
| **GMTKN55 `SCONF`** (`17` sugar conformers) | `14.67 / 17.81` | `5.33 / 7.95` | **`4.76 / 4.76`** (gap **`0.0`**) | `0` failures |
| **GMTKN55 `MCONF`** (`51` melatonin conformers) | `2.26 / 3.05` | `1.42 / 1.99` | **`2.57 / 2.57`** (gap **`0.0`**) | Tradeoff vs `12.4`; single-PES consistent |
| **GMTKN55 `PCONF21`** (`18` tripeptide conformers) | `7.97 / 8.17` | `7.76 / 9.53` (gap `4.60`) | **`7.22 / 7.22`** (gap **`0.0`**) | `0` failures |
| **GMTKN55 `Amino20x4`** (`80` neutral amino acid conformers) | `4.49 / 6.03` | `4.49 / 5.65` | **`4.41 / 4.41`** (gap **`0.0`**) | `0` failures (`glycine_zwitterion` in `holdout` is distinct) |
| **GMTKN55 `ICONF`** (`17` inorganic; `15/17` same-graph conformers) | `5.25 / 5.80` (`4 Si` skips) | `4.54 / 2.42` (gap `2.84`) | **`3.88 / 3.88`** (gap **`0.0`**) | `17/17` evaluated (`0` skips); 2 `H4P2O7` bond-isomer reactions excluded from same-graph raw MAE (`29.4` all-17 raw) |

### 2. Category II — Non-Covalent, Vibrational, Gas-Phase & Regression Audit (Same Sets)

| Benchmark / Observable | Split Transparency | `2026.12.3` | `2026.12.4` | **`2026.12.5`** | Notes / Tradeoffs |
|---|---|---|---|---|---|
| **GMTKN55 `ACONF`** (`15` alkane conformers) | `n-pentane`/`n-hexane` in `train` | `0.24 / 0.13` | `0.72 / 0.49` | **`0.81 / 0.81`** | `shared == raw_xyz` |
| **GMTKN55 `BHROT27`** (`27` rotational barriers) | `12/40` small monomers in `train` | `4.77 / 4.88` | `3.40 / 3.62` | **`3.19 / 3.19`** | `shared == raw_xyz` |
| **GMTKN55 `S66`** (`66` dimers: `HB / Disp / Mixed`) | Catalog monomers (`cyclopentane` holdout) | `1.49` (`2.76 / 0.57 / 1.09`) | `1.70` (`2.70 / 0.73 / 1.65`) | **`1.66`** (`2.75 / 0.77 / 1.43`) | `S66_Mixed` improved (`1.65 → 1.43`) |
| **GMTKN55 `IL16`** (`16` ionic-liquid pairs) | Catalog anions + unseen cations | `6.27` | `6.83` | **`5.32`** | `~90–120 kcal/mol` binding scale |
| **GMTKN55 `WATER27`** (`27` water/ion clusters) | `H2O`/`H3O+`/`OH-` in `train` | `19.97` | `16.42` | **`24.01`** | Pure-OrbMol tradeoff (no manual `Ow/Hw` override; water dipole `1.72 D`) |
| **CCCBDB Polarizability** (`72` gas-phase molecules, exp.) | Unseen exp. property (no $\alpha$ labels) | `0.537 Å³` | `0.702 Å³` | **`0.496 Å³`** | **Best release**; `0` `alpha` types at bounds |
| **CCCBDB Dipole** (`64` gas-phase molecules, exp.) | Unseen exp. property | `0.198 D` (DMSO `4.11`) | `0.212 D` (DMSO `2.95`) | **`0.249 D`** (DMSO `2.25`) | Pure-OrbMol latent-charge under-polarity tradeoff (exp DMSO `3.96 D`) |
| **Same-196 Monomer IR (`>400 cm⁻¹` / all)** | Common `196` monomers (OrbMol ref.) | `23.32 / 23.83 cm⁻¹` | `22.89 / 23.32 cm⁻¹` | **`22.70 / 23.87 cm⁻¹`** | `293`-monomer `>400 cm⁻¹`: **`22.00`** train / **`24.82`** holdout |
| **73 Microsolvation Clusters RMSD (mean / med)** | `73` OrbMol clusters | `0.657 / 0.521 Å` | `0.703 / 0.567 Å` | **`0.672 / 0.594 Å`** | `0` bifurcated water dimers |
| **Acetone $C_{2v}$ Symmetry (`c2v_rmsd_A`)** | Relaxed monomer check | `0.00005 Å` | `0.24409 Å` (broken) | **`0.00005 Å`** | Exact $C_{2v}$ symmetry restored |
| **$(\text{H}_2\text{O})_2$ Donor O–H Shift** | Exp. `-56.0 cm⁻¹` | `-94.6 cm⁻¹` | `-141.7 cm⁻¹` | **`-79.6 cm⁻¹`** | Over-shift cured without kernel hacks |
| **Gas-Phase Dimers & Shifts** (`NH4+·Ace`, `Li+·Bz`, `Pyr·H2O`, `HF`) | `HF` & `MeOH` in `train` | `41.5`, `50.7`, `-94.7`, `3575` | `27.7`, `39.3`, `-165.4`, `4098` | **`29.0`**, **`32.8`**, **`-195.6`**, **`4097`** | Exp.: `~26–27`, `38.3`, `-203`, `4138 cm⁻¹` (`Li+/Na+/K+·Bz` underbound without manual `Car` override) |

### 3. Rust Core Performance & Zero-Topology Scaling (`v0.3.0` → `2026.12.5` Wheel)

*(Measured with `regression_gate.py --sections speed` on CPU; warm-started Jacobi-PCG, Rayon parallel pairwise/matvec, and `GraphReference` setup.)*

| System (Raw `.xyz`) | `v0.3.0` Eval (1 thr) | **`2026.12.5` Eval (1 thr / Rayon)** | Speedup | Setup (`v0.3.0` → `2026.12.5`) |
|---|---|---|---|---|
| **Solvent Droplet `300` atoms** | `9.1 ms` | **`4.6 / 4.8 ms`** | `1.9–2.0×` | `99.5 → 79.0 ms` |
| **Solvent Droplet `900` atoms** | `144.3 ms` | **`87.0 / 50.1 ms`** | **`2.9×`** | `72.7 → 62.1 ms` |
| **Solvent Droplet `1,800` atoms** | `578.1 ms` | **`286.0 / 194.5 ms`** | **`3.0×`** | `135.5 → 132.7 ms` |
| **Solvent Droplet `3,000` atoms** | `1,554.0 ms` | **`850.2 / 533.5 ms`** | **`2.9×`** | `242.7 → 229.2 ms` |
| **Macromolecule `602` atoms** | `25.5 ms` | **`12.0 / 10.5 ms`** | **`2.4×`** | `244.8 → 46.9 ms` (**`5.2×`**) |
| **Macromolecule `1,202` atoms** | `217.3 ms` | **`110.3 / 78.1 ms`** | **`2.8×`** | `791.2 → 145.6 ms` (**`5.4×`**) |
| **Macromolecule `3,002` atoms** | `1,222.0 ms` | **`708.8 / 483.0 ms`** | **`2.5×`** | `3,441.0 → 943.7 ms` (**`3.6×`**) |
| **NVE MD (`61` atoms, `0.5 fs` dt)** | `0.49 ms/step` | **`0.42 ms/step`** | `1.2×` | `E_tot` std `0.036 meV/atom` |

![ShellFF 2026.12.5 Zero-Shot Benchmarks & Chemistry Regression Audit](docs/assets/shellff_2026_12_5_benchmarks.png)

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
