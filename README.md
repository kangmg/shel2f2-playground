# microsolvation-playground

A local web playground: one command starts a small Python server on `127.0.0.1`, the browser
page talks to it, and every calculation runs on your own machine.

- **Microsolvation** with the shellff force field (released table `2026.12.7` **"NA-ShellFF"**, `shellff-typing-3` + `cn=2` lone-pair quadrupole `q_oo`, 68 atom types across 21 elements, 190-solvent catalog) and the Rust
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

A cluster from microsolvation carries its reference geometry (`ref_pos`); downstream jobs on it rebuild the `shellff` model from that reference so energies stay consistent. Python MD and dynamic DACF IR helpers (`nve_velocity_verlet`, `langevin_md`, `dacf_ir_spectrum`) live in `microsolvation_playground.md`.

## ShellFF `2026.12.7` ("NA-ShellFF")

Zero-topology, polarizable, charge-transfer universal force field in pure Rust (`msp_core`) covering **21 elements** (`H, Li, B, C, N, O, F, Na, Mg, Si, P, S, Cl, K, Ca, Zn, Se, Br, Rb, I, Cs`), with **3D Periodic Boundary Conditions** (triclinic Direct Ewald & $O(N \log N)$ SPME), opt-in **$O(N)$ FMM / Wolf Cutoff**, and **Kolafa ASPC / TCG MD acceleration**.

- **User Guide & API Reference**: [docs/shellff_guide.md](docs/shellff_guide.md) *(zero-topology `.xyz`, ASE `Calculator`, 3D PBC SPME, FMM/Cutoff, MD ASPC, option tables)*
- **Full Benchmarks & Figures**: [benchmarks/README.md](benchmarks/README.md) *(10-potential comparison, scaling & MD acceleration, 3D PBC X23b/DMC-ICE13/bulk water, 6-set NCIAtlas, dipole/polarizability/IR/microsolvation)*

| Metric | ShellFF `2026.12.7` | Reference Context |
|---|---|---|
| **GMTKN55 WTMAD-2 (16)** | **`22.42`** kcal/mol | Beats `12.6` (`23.11`) & GFN-FF (`27.22`); GFN2-xTB `16.51` |
| **Wiggle150 / S66 / IHB100x10** | **`8.35` / `0.96` / `4.55`** kcal/mol | OpenFF Sage `21.24 / 0.99 / 24.93`; `12.6` IHB `4.72` |
| **NCIAtlas (6-set, 15,555 pts)** | **`2.52`** kcal/mol mean MAE | 6/6 sweep vs `12.6` (`2.85`); HB375 `1.18`, D442 `1.11` |
| **3D PBC DMC-ICE13 / X23b** | **`2.69`** (`3.07` opt) / **`13.97`** kJ/mol | Beats GFN2-xTB (`3.46` / `14.1–15.1`) & PBE-D3 (`3.43`); bulk H₂O $\rho=1.10\ \text{g/cm}^3$ |
| **Microsolvation `clusters73` / `(H₂O)₂`** | **`0.646` / `0.147` Å** RMSD | `12.6`: `0.714 / 0.203 Å`; `(H₂O)₂` $r_{\text{OO}} = 2.916\ \text{Å}$; WATER27 neu `1.74` |
| **Speed (CPU)** | **`0.13 ms`** (33 at) · **`6.4 ms`** (300 at, 4t) | PBC SPME `362 ms` (3k at, `4.28×`); Cutoff `1.12 s` (10k at) |

![ShellFF 2026.12.7 Fair 10-Potential Accuracy and Speed](benchmarks/figures/fig1_accuracy_and_speed.png)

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
