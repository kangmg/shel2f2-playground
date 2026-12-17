# microsolvation-playground

A local web playground: one command starts a small Python server on `127.0.0.1`, the browser
page talks to it, and every calculation runs on your own machine.

- **Microsolvation** with the shellff force field (released table `2026.12.4`, `shellff-typing-2`, 68 atom types across 21 elements, 190-solvent catalog) and the Rust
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

shellff (`2026.12.4`, `shellff-typing-2`) covers 21 elements: `H, Li, B, C, N, O, F, Na, Mg, Si, P, S, Cl, K, Ca, Zn, Se, Br, Rb, I, Cs` (68 atom types, up to 3,000+ atoms via `Solver::Auto` Jacobi-PCG). It operates **zero-topology directly from raw `.xyz` coordinates (+ optional total charge)** via `ShellffEngine.from_xyz(xyz_text, charge=...)` / `ShellffEngine().setup(z, pos, charge=...)` — no user topology, bond table, or atom-type file is required (valence-safe covalent bonds, disconnected fragments, per-atom formal charges, and isolated equilibrium `ref_pos` from 309 reference molecules + typed equilibrium rules are perceived automatically; coverage applies to non-reactive closed-shell systems with a fixed covalent graph per run). Python MD + dynamic IR utilities (`nve_velocity_verlet`, `langevin_md`, `dacf_ir_spectrum`) and the live `"md_ir"` server/UI task are available in `microsolvation_playground.md`. A cluster from microsolvation carries
its reference geometry (`ref_pos`); jobs on it rebuild the shellff model from that reference,
so energies match the microsolvation run.

## ShellFF v0.3.0 (`2026.12.4`) Zero-Shot & External Benchmarks

### Training Hygiene & Zero-Benchmark-Maxing Audit

- **Pure Teacher Supervision Only**: Table `2026.12.4` (`2,462` universal parameters across `68` `shellff-typing-2` atom types and `21` elements) was fitted exclusively on the `275`-species `train` split of `2026.12.17-orbmol-v5` (`92,160` frames labeled 100% by `OrbMol v2` with `float64` latent atomic charges + `293` `OrbMol v2` monomer Hessians; `34` species / `10,782` frames held out in `holdout`).
- **Zero External Benchmark Contamination or Tuning**: **0** frames, geometries, CCSD(T)/CBS energies, or experimental target values from `Wiggle150`, `TorsionNet500`, `GMTKN55`, or NIST/HyDRA-I were included in the training set or used for parameter selection.
- **Exact Molecular-Graph Overlap Audit**: An automated Weisfeiler–Lehman covalent-graph isomorphism check against all `309` catalog species (`275` train + `34` holdout) cleanly separates **Category I (Strictly Unseen Zero-Shot, 0% species overlap)** from **Category II (Unseen benchmark geometries/clusters built from universal catalog solvents or ions)**.

### 1. Category I — Strictly Unseen Zero-Shot Conformer & 360° Torsion Benchmarks (`0%` Catalog Overlap)

| Benchmark Suite | Scope & Reference | Catalog Species Overlap | `2026.12.3` (`v0.2.0`) | **`2026.12.4` (`v0.3.0`)** | Baselines / Notes |
|---|---|---|---|---|---|
| **Wiggle150 (Raw `.xyz`)** | `150` high-strain drug conformers (`ado`, `bpn`, `efa`) vs DLPNO-CCSD(T)/CBS | **`0 / 3` (`0%`)** | `16.51 kcal/mol` | **`11.16 kcal/mol`** (`0/150` fails) | Zero-topology raw `.xyz`; beats `OpenFF-Sage 2.0` (`27.23`), `GFN-FF` (`37.94`), `MACE` (`26.60`), `GFN2-xTB` (`14.60`) |
| **Wiggle150 (Shared Model)** | Same `150` conformers on single per-molecule `ref_pos` | **`0 / 3` (`0%`)** | `13.36 kcal/mol` | **`10.59 kcal/mol`** (`r = 0.91–0.94`) | `Orb-D3-v2` neural teacher = `9.24 kcal/mol` |
| **TorsionNet500** | `500` drug-like fragments $\times$ `24` scan frames = `12,000` conformers | **`0 / 500` (`0%`)** | Mean `2.72` / Med `1.87` / Barrier `4.94 kcal/mol` | **Mean `2.18` / Med `1.68` / Barrier `3.81 kcal/mol`** | `500 / 500` evaluated (`0` failures) |
| **GMTKN55 `BUT14DIOL`** | `64` H-bonded conformers of 1,4-butanediol | **`0 / 65` (`0%`)** | `9.68 kcal/mol` | **`2.90 kcal/mol`** | `3.3x` error reduction (1-5+ intra H-bond + `C3:C3` separation) |
| **GMTKN55 `SCONF`** | `17` sugar conformers | **`0 / 19` (`0%`)** | `14.67 kcal/mol` | **`5.33 kcal/mol`** | `2.8x` error reduction |
| **GMTKN55 `MCONF`** | `51` melatonin conformers | **`0 / 52` (`0%`)** | `2.26 kcal/mol` | **`1.42 kcal/mol`** | `37%` error reduction |
| **GMTKN55 `PCONF21`** | `18` tripeptide backbone/sidechain conformers | **`0 / 21` (`0%`)** | `7.97 kcal/mol` | **`7.76 kcal/mol`** | `0` failures |
| **GMTKN55 `Amino20x4`** | `80` conformers across all `20` canonical neutral amino acids | **`0 / 100` (`0%`)** | `4.49 kcal/mol` | **`4.49 kcal/mol`** | `0` failures (`glycine_zwitterion` in `holdout` is distinct) |
| **GMTKN55 `ICONF`** | `17` main-group inorganic conformers (incl. `Si`, `P`, `S`, `N`, halogens) | **`0 / 27` (`0%`)** | `5.25 kcal/mol` (`4 Si` skips) | **`4.54 kcal/mol` (`0` skips)** | Full `17/17` evaluation via `shellff-typing-2` (`Si4`) |

### 2. Category II — Unseen Benchmark Conformers/Clusters Containing Universal Catalog Solvents & Ions

*(Zero external benchmark geometries or labels were used in training; small constituent solvents/ions appear in the 309-species universal catalog as noted.)*

| Benchmark / Observable | Split / Overlap Transparency | `2026.12.3` | **`2026.12.4`** | Reference (CCSD(T)/CBS or Gas-Phase Exp.) |
|---|---|---|---|---|
| **GMTKN55 `ACONF`** (`15` alkane conformers) | Unseen conformers; `n-pentane`/`n-hexane` monomers in `train` | `0.24 kcal/mol` | **`0.72 kcal/mol`** | Stereoelectronic `C3-C3` / `C3:C3` / `C3*C3` separation preserves `trans < gauche` |
| **GMTKN55 `BHROT27`** (`27` rotational barriers) | `28/40` unseen; `12/40` small monomers in `train` | `4.77 kcal/mol` | **`3.40 kcal/mol`** | W1-F12 / CCSD(T)/CBS rotational barriers |
| **GMTKN55 `S66`** (`66` non-covalent dimers) | Unseen dimer curves of catalog monomers (`cyclopentane` in `holdout`) | `1.49 kcal/mol` | **`1.70 kcal/mol`** | CCSD(T)/CBS H-bond, $\pi$–$\pi$, & dispersion dimers |
| **GMTKN55 `IL16`** (`16` ionic-liquid pairs) | Unseen ion-pair geometries; catalog anions + unseen cations | `6.27 kcal/mol` | **`6.86 kcal/mol`** | CCSD(T)/CBS ionic-liquid dissociation (`~90–120 kcal/mol` scale) |
| **GMTKN55 `WATER27`** (`27` water/ion clusters) | `H2O`/`H3O+`/`OH-` in `train`; `(H2O)_{6..20}` cluster sizes unseen | `19.97 kcal/mol` | **`17.21 kcal/mol`** | `< 1 kcal/mol` per water on 20-water clusters |
| **Internal Holdout (`34` unseen species)** | **`100% Holdout`** (`10,782` frames, never seen in L-BFGS) | — | **`E_int = 1.02 kcal/mol`**, **`F = 0.028 eV/Å`**, **`q = 0.031 e`** | `OrbMol v2` holdout gate (`0` model failures) |
| **Monomer Harmonic IR (`293` species, `>400 cm^-1`)** | `Train` (`261`) / **`Holdout`** (`32`) | `26.4` / `29.6 cm^-1` | **`22.1` / `25.3 cm^-1`** | Intensity MAE `13.99 km/mol` (`r = 0.766`); **`Holdout` Methanol** `1250 cm^-1` bend `85.1 -> 45.8 km/mol` |
| **`NH4+·Acetone` & `NH4+·H2O` (Gas-Phase HPMS)** | Unseen dimer minima of `train` ions/solvents | `41.52` (`1.26 Å`) / `26.44 kcal/mol` | **`27.71` (`1.52 Å`) / `20.68 kcal/mol`** | Exp. `~26–27` (`~1.6 Å`) & `19.9 kcal/mol` (short-range `HN+` collapse cured) |
| **`Li+ / Na+ / K+ · C6H6` Cation–$\pi$** | Axial $\eta^6$ complexes (`Li+` `z_ring: 1.54 -> 1.66 Å`) | `50.66 / 30.04 / 20.15 kcal/mol` | **`39.34 / 26.99 / 17.24 kcal/mol`** | Exp. `38.3 / 28.0 / 19.2 kcal/mol` (`MAE: 5.11 -> 1.34 kcal/mol`) |
| **`HyDRA-I` Jet-FTIR `O–H_b` Red-Shifts (`10` dimers)** | Unseen jet-FTIR complexes (`MeOH` & `Aniline` in **`Holdout`**) | `MAE = 70.6 cm^-1` (`Ace -58.6`, `Pyr -94.7`) | **`MAE = 32.4 cm^-1`** (`Ace -134.3`, `Pyr -166.2`) | Exp. `Ace·H2O = -119.0`, `Pyr·H2O = -203.0`, **`Holdout` `(MeOH)2` = `-127.2` (exp `-111.0`)** |
| **Unseen `HF` Stretch & `Cl-·H2O` vs `Li+·H2O` Shifts** | `HF` (`0` train frames, typed `Fi-HX`); ion–water IRPD | `HF 3575.4`, `Cl- -119.1`, `Li+ -120.4 cm^-1` | **`HF 4097.5`**, **`Cl- -281.1`**, **`Li+ -102.4 cm^-1`** | Exp. `HF` $\omega_e = 4138.3\text{ cm}^{-1}$; 3-body $n_B \to \sigma^*_{D\text{--}H}$ donor softening |

![Strained Conformers, GMTKN55 & Gas-Phase Benchmarks](docs/assets/shellff_2026_12_4_wiggle150_and_gmtkn55.png)

![Zero-Shot TorsionNet500 360-Degree Scans](docs/assets/shellff_2026_12_4_torsionnet500_scans.png)

![Universal Coverage, Vibrational Fidelity, 3,000-Atom Zero-Topology Scaling & MD DACF IR](docs/assets/shellff_2026_12_4_universal_coverage_ir_and_scaling.png)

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
