# microsolvation-playground — design and interface contract

A local web playground: the user runs one command, a small Python server starts on
127.0.0.1, and the browser page talks to it. All computation runs on the user's own machine.

## Scope

1. **Microsolvation** (Rust only): build solvated clusters around a solute with the
   harness's Rust placement (`qdock_lite_place_auto`) and iterative growth, relaxed with our
   force field **shellff** (released table `2026.12.1`). No PyTorch in this path.
2. **Geometry optimisation** with shellff (Rust L-BFGS), charges re-solved every step.
3. **IR spectrum** of a structure or cluster with one of three engines:
   - `shellff` (Rust): dipole = sum q_i r_i + sum mu_i (charges and induced dipoles re-solved);
   - `mena` (Mena-LAM through the `mena-lab` package): its dipole / atomic charges;
   - `orbmol` (OrbMol v2 through `orb-models`): its latent atomic charges, dipole = sum q_i r_i.
   Hessian by central finite differences of forces; dipole derivatives by central finite
   differences of the dipole; translations/rotations projected out; intensities
   |d mu / d Q|^2 **normalised to max = 1**; Lorentzian-broadened spectrum.
4. Not in scope: ORION/NEP (model file not available), MLIP-based microsolvation, ORCA, xtb.

Sources: Rust code is extracted from github.com/kangmg/multi-step-reactions-harness
(branch `feat/shellff-ssqe`, `crates/microsolv-core`, `services/microsolv`). The solvent
catalog (122 solvents with OrbMol v2 optimised geometries) comes from
`services/microsolv/microsolv/data/shellff_catalog/`.

## Layout

```
crates/msp-core/            Rust crate (pyo3 extension module `msp_core`, built with maturin)
python/microsolvation_playground/
    server.py               stdlib ThreadingHTTPServer, JSON API, Server-Sent Events
    jobs.py, worker.py      one subprocess per job, JSON-lines events
    engines/                shellff.py, mena.py, orbmol.py  (common Engine interface)
    ir.py                   finite-difference IR, engine-agnostic
    data/                   shellff table JSON, solvent catalog JSON
    static/                 index.html, js/, css/ (own design; 3D viewer)
tests/
```

## Python API of the Rust module `msp_core` (contract)

Units: Angstrom, eV, eV/Angstrom, e, e*Angstrom. Arrays are numpy float64.

```python
import msp_core
table = msp_core.ShellffTable.from_json(text)            # released table JSON
model = msp_core.ShellffModel(table, z, pos, fragment_ids, formal_charges)
r = model.eval(pos)        # dict: energy, forces (N,3), charges (N,), dipoles (N,3) induced,
                           #       dipole (3,) total = sum q r + sum mu
o = msp_core.optimize(model, pos, fmax=0.05, max_steps=500, report_every=1,
                      callback=None)   # callback(step, energy, fmax, pos) -> bool (False = stop)
                           # returns dict: pos, energy, steps, converged, fmax
c = msp_core.microsolvate(solute_z, solute_pos, solute_charge, solvent_z, solvent_pos,
                          n_solvent, table, seed=0, beam=4, n_out=8, callback=None)
                           # callback(stage: str, info: dict) for progress
                           # returns list of dicts (best first): z, pos, fragment_ids,
                           #   formal_charges, energy, interaction_energy
```

## Engine interface (Python)

```python
class Engine:
    name: str                                   # "shellff" | "mena" | "orbmol"
    def setup(self, z, pos, charge=0, spin=1, fragment_ids=None, formal_charges=None): ...
    def compute(self, pos) -> dict              # energy, forces, dipole (3,), charges (N,) or None
```

## Job spec (UI, server and saved recipes share it)

```json
{"task": "optimize" | "microsolvate" | "ir" | "singlepoint",
 "structure": {"format": "xyz", "text": "...", "charge": 0, "spin": 1},
 "params": {...}}
```

Events streamed to the page: `state`, `log`, `progress`, `frame` (positions), `result`, `error`.
