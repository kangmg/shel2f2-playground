# microsolvation-playground

A local web playground: one command starts a small Python server on `127.0.0.1`, the browser
page talks to it, and every calculation runs on your own machine.

- **Microsolvation** with the shellff force field (released table `2026.12.1`) and the Rust
  placement / iterative growth from multi-step-reactions-harness (`msp_core`, no PyTorch).
- **Geometry optimisation** with shellff (Rust L-BFGS, charges re-solved every step).
- **IR spectra** by finite differences with one of three engines: `shellff`, Mena-LAM
  (`mena-lab`) or OrbMol v2 (`orb-models`). Intensities |dμ/dQ|² are **normalised so the
  strongest band is 1**; the plot shows sticks plus a Lorentzian-broadened curve.

The design and interface contract is in [DESIGN.md](DESIGN.md).

## Install

```bash
cd microsolvation-playground
# 1. Rust extension + server environment (see crates/msp-core/README.md)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python maturin numpy pytest
(cd crates/msp-core && env -u CONDA_PREFIX VIRTUAL_ENV=$PWD/../../.venv PATH=$PWD/../../.venv/bin:$PATH \
    maturin develop --release)

# 2. Optional: Mena-LAM and OrbMol v2 for IR (CPU PyTorch, a separate venv)
uv venv --python 3.12 .venv-ml
uv pip install --python .venv-ml/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv-ml/bin/python orb-models \
    https://github.com/iatecoding/mena-lab/archive/refs/heads/main.zip
```

For an NVIDIA GPU install the CUDA build of torch in `.venv-ml` instead; the page then offers
`cuda` as a device. The default device is always `cpu`.

Model weights download on first use: Mena-LAM-s (`lam5-v1`, 35 MB, CC-BY-4.0) to
`~/.mena/models`, OrbMol v2 to `~/.cache/cached_path`.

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
(`shellff` in `.venv`, `mena`/`orbmol` in `.venv-ml`), so a crash or a heavy torch import never
takes the server down; **Cancel** kills the worker.

## Using the page

1. Paste or upload an XYZ (or pick an example), set the total charge and multiplicity, **Check**.
2. **Optimise** (shellff) or **Microsolvate** with a solvent from the 122-solvent catalog
   (OrbMol v2-optimised geometries) and a molecule count. Clusters come back ranked with
   total and interaction energies (kcal/mol and eV); click a row to view it, colour atoms by
   charge, or **use as input**.
3. **IR spectrum** with the chosen engine (optionally optimised first with the same engine).
   Hover the plot for frequency and intensity; click a mode to animate it.
4. **Downloads**: XYZ, multi-frame XYZ (trajectory, clusters), spectrum and mode CSV, and the
   job recipe JSON.

shellff covers H, Li, B, C, N, O, F, Na, P, S, Cl, K, Br. A cluster from microsolvation carries
its reference geometry (`ref_pos`); jobs on it rebuild the shellff model from that reference,
so energies match the microsolvation run.

## API (JSON, 127.0.0.1 only)

| Method | Path | |
|---|---|---|
| POST | `/api/jobs` | job spec `{"task", "structure", "params"}` → `{"id"}` |
| GET | `/api/jobs/<id>/events` | Server-Sent Events: `state`, `log`, `progress`, `frame`, `result`, `error` |
| POST | `/api/jobs/<id>/cancel` | kill the worker |
| GET | `/api/solvents`, `/api/solvents/<key>` | catalog |
| GET | `/api/engines` | availability, interpreter and devices per engine |
| POST | `/api/structure` | parse XYZ: formula, fragments, formal-charge guess |

POST requests need `Content-Type: application/json` and `X-MSP: 1`; the `Host` header must be
`127.0.0.1:<port>` or `localhost:<port>` and a browser `Origin`, if sent, must be the page's own.

Job spec examples:

```json
{"task": "microsolvate", "structure": {"format": "xyz", "text": "...", "charge": -1},
 "params": {"solvent": "water", "n_solvent": 4, "seed": 0, "beam": 4, "n_out": 8}}
{"task": "ir", "structure": {"format": "xyz", "text": "...", "charge": 0, "spin": 1},
 "params": {"engine": "mena", "device": "cpu", "step": 0.01, "fwhm": 10, "optimize": true, "fmax": 0.01}}
```

## Tests

```bash
.venv/bin/python -m pytest tests -q
```

`tests/test_ir.py` checks the IR code against a harmonic toy engine with exact answers
(diatomic frequency and intensity, 3N−6 / 3N−5 mode counts, CO2 symmetric stretch IR-inactive,
rotation invariance, normalisation, Lorentzian width); `tests/test_server.py` starts the server
in a thread and runs real worker jobs (toy engine always, shellff when `msp_core` is built).

## Licences

3Dmol.js 2.5.5 is vendored in `static/vendor` (BSD-3-Clause, licence file alongside). Mena-Lab:
code Apache-2.0, weights CC-BY-4.0. orb-models: Apache-2.0; check the OrbMol weights' terms
before redistributing results commercially.
