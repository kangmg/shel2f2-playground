# microsolvation-playground — design and interface contract

A local web playground: the user runs one command, a small Python server starts on
127.0.0.1, and the browser page talks to it. All computation runs on the user's own machine.

## Scope

1. **Microsolvation** (Rust only): build solvated clusters around a solute with the
   harness's Rust placement (`qdock_lite_place_auto`) and iterative growth, relaxed with our
   force field **shellff** (released table `2026.12.4`, `shellff-typing-2`, 68 atom types across 21 elements: `H, Li, B, C, N, O, F, Na, Mg, Si, P, S, Cl, K, Ca, Zn, Se, Br, Rb, I, Cs`). Zero-topology `.xyz` input automatically perceives valence-safe covalent bonds, fragments, formal charges, and isolated equilibrium `ref_pos`, and scales to 3,000+ atoms via `Solver::Auto` Jacobi-PCG. No PyTorch in this path.
2. **Geometry optimisation** with shellff (Rust L-BFGS), charges re-solved every step.
3. **IR spectrum** of a structure or cluster with one of four engines:
   - `shellff` (Rust): dipole = sum q_i r_i + sum mu_i (charges and induced dipoles re-solved);
   - `mena` (Mena-LAM through the `mena-lab` package): its dipole / atomic charges;
   - `orbmol` (OrbMol v2 through `orb-models`): its latent atomic charges, dipole = sum q_i r_i;
   - `aimnet2` (AIMNet2 `aimnet2-wb97m-d3` through `aimnet` 0.2.0, the official four-member ensemble,
     mean energy / forces / charges): dipole = sum q_i (r_i - R_com); H, B, C, N, O, F, Si, P, S, Cl,
     As, Se, Br, I only, closed shell (multiplicity 1). Members are evaluated with fresh inputs every
     call (no cached ASE results), in float64.
   Hessian by central finite differences of forces; dipole derivatives by central finite
   differences of the dipole; translations/rotations projected out; intensities
   |d mu / d Q|^2 **normalised to max = 1**; Lorentzian-broadened spectrum.
4. **Engine comparison** (`compare.py`, `jobs.Group`): one spec -> one child job per engine (and
   per bare solute), run sequentially in their own interpreters; unavailable engines become failed
   children, and so does an engine that cannot treat an element of the structure (checked in the
   server before a worker starts: `aimnet2: unsupported element Na`). IR: combined spectra on one grid (each normalised to max 1), top-10 modes, RMSD of
   each engine's pre-optimised geometry to the input. Optimise: pairwise Kabsch RMSD (heavy / all).
   Partial Hessian (PHVA) for clusters: solute (fragment of atom 0) + fragments within a cutoff.
   Engine colours are fixed (dataviz palette slots 1-3: shellff blue, mena orange, orbmol aqua; aimnet2
   plum #c434a0 / #bd2d9a, because the palette's slot 4 (yellow) fails the all-pairs gates next to
   orange; the four validate all-pairs on #ffffff, #1b1c1f and #000000).
   Normal modes of any series (each engine, each bare solute) are animated in the page's single 3D
   viewer (3Dmol) at that series' own geometry, from a mode-table row or a click on a band.
5. **aseview overlay** (`structview.py`, optional, user's package from github.com/kangmg/aseview):
   OverlayViewer for the optimised structures of an optimisation comparison, structure-only look
   (chrome minimal, no axis/cell, cinematic, black); served by the server with its own CSP and
   framed by the page. (No aseview normal-mode page: modes are animated in the top 3D viewer.)
6. Not in scope: ORION/NEP (model file not available), MLIP-based microsolvation, ORCA, xtb.

Sources: Rust code is extracted from github.com/kangmg/multi-step-reactions-harness
(branch `feat/shellff-ssqe`, `crates/microsolv-core`, `services/microsolv`). The solvent
catalog (190 universal solvents and 309 reference molecules with OrbMol v2 optimised geometries) comes from
`services/microsolv/microsolv/data/shellff_catalog/`.

## Layout

```
crates/msp-core/            Rust crate (pyo3 extension module `msp_core`, built with maturin)
python/microsolvation_playground/
    server.py               stdlib ThreadingHTTPServer, JSON API, Server-Sent Events
    jobs.py, worker.py      one subprocess per job, JSON-lines events
    engines/                shellff.py, mena.py, orbmol.py, aimnet2.py  (common Engine interface)
    ir.py                   finite-difference IR (full or partial Hessian), engine-agnostic
    md.py                   NVE Velocity-Verlet, BAOAB Langevin MD, and DACF dynamic IR spectrum
    compare.py              engine-comparison groups: child specs, summaries, CSV, RMSD
    structview.py           aseview overlay page (optional)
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
    name: str                                   # "shellff" | "mena" | "orbmol" | "aimnet2"
    def setup(self, z, pos, charge=0, spin=1, fragment_ids=None, formal_charges=None): ...
    def compute(self, pos) -> dict              # energy, forces, dipole (3,), charges (N,) or None
```

## Job spec (UI, server and saved recipes share it)

```json
{"task": "optimize" | "microsolvate" | "ir" | "md_ir" | "singlepoint",
 "structure": {"format": "xyz", "text": "...", "charge": 0, "spin": 1},
 "params": {...}}
```

Events streamed to the page: `state`, `log`, `progress`, `frame` (positions), `result`, `error`.
