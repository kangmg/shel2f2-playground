# msp-core

Rust core of microsolvation-playground, built as the Python extension module `msp_core`
(PyO3 0.22, abi3 >= 3.10). It implements the `msp_core` API of `../../DESIGN.md`.

## Build

```bash
cd microsolvation-playground
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python maturin numpy pytest
cd crates/msp-core
# maturin refuses to run when both VIRTUAL_ENV and CONDA_PREFIX are set
env -u CONDA_PREFIX VIRTUAL_ENV=$PWD/../../.venv PATH=$PWD/../../.venv/bin:$PATH \
    maturin develop --release          # features python + rayon (pyproject.toml)
```

`maturin build --release` makes a wheel instead. Without the `rayon` feature everything runs
on one thread (`cargo build --features python`).

## Tests

```bash
cargo test --release                   # Rust unit tests (single-thread build)
cargo test --release --features rayon
../../.venv/bin/python -m pytest ../../tests/test_msp_core.py -q
```

`tests/data/shellff_harness_reference.json` holds energies, forces, charges and dipoles from the
harness's own extension; regenerate it with `scripts/make_harness_reference.py` (needs a
checkout of multi-step-reactions-harness with its extension built, CPU only).

## Python API (summary)

```python
import msp_core
table = msp_core.ShellffTable.from_json(text)      # or ShellffTable.default() (2026.12.6, built in)
model = msp_core.ShellffModel(table, z, pos, fragment_ids=None, formal_charges=None)
r = model.eval(pos)          # energy, forces, charges, dipoles (atomic: induced + permanent), dipole (total), terms
msp_core.optimize(model, pos, fmax=0.05, max_steps=500, report_every=1, callback=None)
msp_core.microsolvate(solute_z, solute_pos, solute_charge, solvent_z, solvent_pos,
                      n_solvent, table, seed=0, beam=4, n_out=8, callback=None)
msp_core.detect_fragments(z, pos); msp_core.formal_charges(z, pos, total_charge)
```

- `pos` is the **reference geometry** of the model: topology, atom types, electronegativities
  and the intramolecular minimum are fixed there. `fragment_ids=None` detects fragments from
  covalent connectivity; `formal_charges` is a per-atom array, a total charge (number) or None.
- shellff supports 21 elements (`H, Li, B, C, N, O, F, Na, Mg, Si, P, S, Cl, K, Ca, Zn, Se, Br, Rb, I, Cs`) under `shellff-typing-3` ("NA-ShellFF": 68 atom types, local-frame permanent dipoles & quadrupoles, 1–4/1–5+ core penetration & 1–5+ Thole polarization, halogen $\sigma$-hole CT, run-once 2D-Graph MPNN parameterizer, built-in default table `2026.12.6`, while retaining backward compatibility with `shellff-typing-2` (`2026.12.5`) and `shellff-typing-1` (`2026.12.1`) tables); other elements raise `ValueError`.
- Charges are re-solved at every evaluation. Charge transfer between fragments is on, so a
  fragment's charge can differ slightly from its formal charge; the total is exact.
- Each microsolvate result carries `ref_pos`: `ShellffModel(table, z, ref_pos, fragment_ids,
  formal_charges)` rebuilds the exact model that produced `energy` (use it for IR on a cluster).
- Callbacks run with the GIL; the computation between them runs without it. Returning False
  stops `optimize` (result `stopped=True`) and cancels `microsolvate` (`RuntimeError`).

## Sources

Extracted from multi-step-reactions-harness (branch `feat/shellff-ssqe`, MIT):
`src/shellff/` verbatim from `crates/microsolv-core/src/shellff/`; `src/qdock.rs` and
`src/multipole_gk.rs` from the same crate (6-DOF embedding refine dropped); `src/embed.rs` is the
one constant of `nep4.rs` that qdock needs; `src/table_json.rs` mirrors
`shellff_params.param_table` + the PyO3 `shellff_typed_table`; `src/refdata.rs` ports
`reference_data.py` / `solvents.py` numbers; `src/microsolv.rs` is a simplified
`pipeline._run_iterative_growth`. `data/shellff_tables/2026.12.6.json` is the built-in default table (`2026.12.5.json` and `2026.12.1.json` are kept for backward-compatibility and historical harness parity tests).
