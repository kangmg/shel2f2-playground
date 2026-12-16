# shellff (v1 core)

Variational potential for microsolvation sampling: an intermolecular part (switched SQE,
Thole dipoles, Slater kernels, exchange repulsion, dispersion) and a built-in intramolecular
force field for flexible solutes and solvents. It implements section 4 of the microsolvation
force-field design document (v0.5, "Microsolvation 샘플링용 분자간 특화 물리 기반 포텐셜";
kept outside this repository); the intermolecular part is a port of that document's verified
NumPy prototype.

**Status: every built-in parameter is PROVISIONAL and UNFITTED** (the atom-type table and the
generic intramolecular rules). Exact gradients, integer fragment charges, the
charge-transfer direction and the stationarity of the reference geometry are structural and
hold for any parameters; absolute energies, barriers and frequencies are not production
quality until the fitting phase.

## Energy

```
E_inter = E_chg[q*, mu*] - sum_A E_iso(A; R) + E_xr + E_disp                 (interaction)
E_intra = sum_A [ E_bond + E_angle + E_torsion + E_oop                        (bonded)
                + E_xr^{1-4,1-5+} + E_disp^{1-4,1-5+}                         (non-bonded)
                + E_iso(A; R) - E_excl(A; R) - (same at R_ref) ]              (electrostatic)
E       = E_inter + E_intra
```

`E_chg` is one quadratic functional of split charges `p` (edges) and induced dipoles `mu`
whose minimum contains electrostatics, polarization and charge transfer. Because it is
solved exactly, forces need no response terms (`dq/dR`, `dmu/dR`). `E_iso(A; R)` is the same
functional of the isolated fragment `A` at its current geometry. `ShellffModel` built with
`intra: None` evaluates `E_inter` only (rigid monomers; the v0.4 behaviour).

## Model handle: build once, evaluate many

`ShellffModel::build(z, ref_pos, fragment_ids, formal_charges, ref_charges, bonds, options,
intra)` fixes, once, at the reference geometry: the bonds (covalent radii, or the explicit
`bonds` list), the atom types, the electronegativities `chi` and fragment potentials `v0`
(inverted so the isolated fragments reproduce `ref_charges`), and all intramolecular
parameters. Nothing is re-derived from an evaluated frame, so the energy is one smooth
function of the coordinates and `forces = -dE/dR` for flexible geometries (review finding:
re-deriving `chi` and the bond list per call made forces inconsistent and batch results
dependent on the first frame). Consequences:

- energies of different conformers are comparable only within one model: `r0`, `theta0`
  and the zero of the intramolecular electrostatics come from the reference geometry;
- every fragment must be one bond-connected piece at the reference (checked with a
  union-find; a stretched reference bond or two molecules under one fragment id is an
  error, because the fragment Laplacian would be singular). Evaluated frames may be
  stretched freely.

Python: `microsolv_core.ShellffModel(z, ref_pos, fragment_ids, formal_charges,
ref_charges=None, bonds=None, *, intramolecular=True, inter_ct=True, dipoles=True,
kernel="slater", solver="auto", r_on=3.0, r_off=4.5, pcg_tol=1e-10, scale14_nb=0.5,
scale14_es=0.5)` with `eval(pos)` (dict: `energy`, `forces`, `charges`, `dipoles`, `terms`,
`stats`), `eval_batch(pos_batch)` (rayon over frames, input order kept, errors name the lowest
failing frame), `decompose(pos)` (`elst`/`pol`/`ct`/`xr`/`disp` + `intra_*`, summing to the
total), `parameters()`, `topology()` and the library hooks `override_bond`,
`override_angle`, `override_torsion`. The legacy functions `shellff_eval_batch` (now
requires `ref_pos`) and `shellff_eval` (`ref_pos` defaults to the evaluated geometry: a
single point defined at that geometry) are thin wrappers and return the interaction energy
unless `intramolecular=True`.

## Intramolecular terms (`intra.rs`, `topology.rs`)

Topology: angles, proper torsions and out-of-plane centres are generated from the bond
graph; pairs inside a fragment are classified 1-2, 1-3, 1-4, 1-5+ by graph distance.
Hybridisation comes from element and coordination number (C: 4 -> sp3, 3 -> sp2, <= 2 -> sp;
three-coordinate N and two-coordinate O/S next to a pi centre count as sp2), so unknown
molecules work without a library.

| Term | Form | Generic rule (PROVISIONAL) |
|---|---|---|
| Bond | Morse `De (1 - e^{-beta (r - r0)})^2`, `beta = sqrt(k / 2 De)` | `r0` = reference; `k = 664.12 Z*_i Z*_j / r0^3` kcal/mol/A^2 (UFF); `De = 0.16 Eh x` Pauling bond order (1..3, from the reference length) |
| Angle | `k / (2 sin^2 theta0) (cos theta - cos theta0)^2`; `k (1 + cos theta)` if `theta0 > 170 deg` | `theta0` = reference; `k = 0.16 Eh/rad^2 x 0.82` per H end atom |
| Torsion | `V/2 (1 + s cos n phi)` per `i-j-k-l`, `V` split over the combinations | sp3-sp3: n = 3, `V = sqrt(V_j V_k)`, C 2.119, N 1.8, O 0.5, S 0.76 kcal/mol; O-O/S-S: n = 2, 2.0; sp2-sp2: n = 2, `5 (1 + 4.18 ln BO)`, planar minimum; sp2-sp3: n = 6, 1.0; none about sp centres or linear angles |
| Out-of-plane | `k/2 s^2`, `s = (u_a x u_b) . u_c` (three-coordinate sp2 C, N) | `k = 0.02 Eh` (0.08 for carbonyl-like C) |
| Non-bonded | same `E_xr`, `E_disp` pair function as between molecules | 1-2/1-3 excluded, 1-4 x `scale14_nb` (0.5), 1-5+ full |
| Electrostatic | `E_iso(A; R) - E_excl(A; R)` relative to the reference | see below |

Morse bonds dissociate to a plateau instead of rising without bound, the cosine-harmonic
angle has a finite gradient at 180 deg, and a torsion whose three consecutive atoms become
collinear contributes nothing there (its angle is undefined). The heteroatom sp3 barriers are
rescaled from UFF, whose values give CH3OH 0.29 instead of 1.07 kcal/mol.

**Intramolecular electrostatics.** The interaction energy subtracts the isolated-fragment
functional `E_iso(A; R)`, re-solved at every geometry; in v0.4 this cancelled the whole
conformational dependence of the intramolecular electrostatics. v0.5 adds it back as

```
E_es(A; R) = [E_iso(A; R) - sum_{ij in excl} w_ij q0_i q0_j J_ij(r_ij)] - [same at R_ref]
w = 1 (1-2, 1-3),  1 - scale14_es (1-4, default 0.5),  0 (1-5+)
```

with `q0` the fixed reference charges and `J_ij` the shielded Coulomb kernel. Reasons:

1. *Variational, exact forces.* `E_iso` is the stationary value of a functional that is
   solved anyway, so its Hellmann-Feynman gradient is exact; the exclusion term is a fixed-charge
   pair potential. No adjoint or charge-response term appears. (Removing 1-2/1-3 pairs
   from the kernel itself would not keep it positive definite; excluding them with the
   relaxed charges would need response terms.)
2. *Charges follow the conformation.* `q` and `E_iso` depend on the geometry through the
   intramolecular `J_ij`; salt bridges, intramolecular hydrogen bonds and 1-5+ contacts are
   described by the same charge model as intermolecular contacts.
3. *No double counting with the bonded terms.* At the reference `q = q0`, so the 1-2/1-3
   Coulomb forces of `E_iso` are cancelled exactly by the exclusion term: bonds and angles
   stay stationary at their reference values (a monomer without torsions or 1-4 pairs,
   e.g. water, has zero energy and zero gradient at the reference). Away from it only the
   charge relaxation and the unshielded part of the 1-4 / 1-5+ interactions remain. Leaving
   the 1-2/1-3 Coulomb in would shift the equilibria (water angle by several degrees).
4. *Intermolecular part unchanged.* `E_inter` still contains `- E_iso`, so the dissociation
   limit is exactly the sum of monomer energies and fragment charges are integers beyond
   `r_off`; the total is `E_chg[cluster] + pair terms + bonded - E_excl - const`.

Not included inside a fragment: core penetration, charge-induced-dipole coupling, and
intramolecular charge transfer beyond what the bond edges of the SQE model carry.

**Library hook.** `IntraParams::set_bond/set_angle/set_torsion` (Python `override_*`)
replace the generic values of single terms, so fitted per-molecule entries (water, MeOH,
...) can be loaded on top of the generic typing.

## Design section -> module

| Design | Content | Module |
|---|---|---|
| 4.2 | Slater kernels `f1`, `f2` (shielded Coulomb `J_ij`, core penetration), erf alternative, equal-exponent limit | `kernels.rs` |
| 4.3 | Thole `lambda3/5/7`, overlap `S(x)`, C2 quintic switch | `kernels.rs` |
| 4.3 | Edge set (bonds + donor-acceptor contacts), `q = q^f + T p`, linear system, energy, variational gradient incl. switching term `-1/2 g_b^2 dsigma_b/dR`, CT-sign diagnostic | `ssqe.rs` |
| 4.3 | Dense LU and Jacobi-preconditioned CG | `linalg.rs` |
| 4.1, 4.8, 5.1 | chi inversion against reference charges (stores `v0`), isolated-fragment energies `E_chg^iso` | `reference.rs` |
| 4.4 | Exchange repulsion `K_i K_j P(B r) e^{-B r}` | `pairwise.rs` |
| 4.5 | Tang-Toennies damped C6/C8 dispersion | `pairwise.rs` |
| 4.1 | Component split elst / pol / ct / xr / disp | `mod.rs::decompose` |
| 7.2 | Parameter container, options, validation (`eta >= 5a/16` Slater, `>= sqrt(2/pi) a` erf, CT gap floor, connected fragments, integer fragment formal charges) | `params.rs` |
| - | Provisional atom typing and table (H C N O F S Cl Br, Li+ Na+ K+, F- Cl- Br-) | `provisional.rs` |
| 4.8 | Bond graph, connectivity check, 1-2/1-3/1-4/1-5+ classes | `topology.rs` |
| 4.8 | Bonded terms, intramolecular non-bonded pairs, electrostatic exclusions, generic rules, library overrides | `intra.rs` |
| 7.2, 7.5 | Angstrom/eV model handle `ShellffModel`; PyO3 `ShellffModel`, `shellff_eval(_batch)` in `lib.rs` | `mod.rs` |

The module does not depend on the rest of the crate, so it can replace the embedding in
`nep4.rs` / `qdock.rs` later or be split into its own crate.

## Units

Kernels, parameters and the functions `interaction`, `decompose`, `ssqe::*` use **atomic
units** (bohr, hartree, e), like the prototype and like the tabulated parameters (Slater
exponents in bohr^-1, polarizabilities in bohr^3, C6 in hartree bohr^6).
`ShellffModel::eval` and the Python binding follow the crate convention: positions in
Angstrom, energies in eV, forces in eV/Angstrom, charges in e, dipoles in e Angstrom.
Conversions (`units.rs`): 1 bohr = 0.529177210903 Angstrom, 1 hartree = 27.211386245988 eV.

## Charge model conventions (from the prototype, v0.4)

- Fragments are covalently connected molecules or monatomic ions. `1^T T = 0`, so each
  fragment keeps the sum of its formal charges exactly; beyond `r_off` (4.5 A; switch
  starts at `r_on` = 3.0 A) no intermolecular edge exists and fragment charges are integers.
- Intermolecular edges connect donor-acceptor pairs only (`ct_class_i * ct_class_j = -1`),
  with softness `sigma_ij = c_i c_j S(B_ij r) f_sw(r)`, `B_ij = sqrt(a_i a_j)`.
- Edge bias `Delta_ij = (delta_i - v0_i) - (delta_j - v0_j)`: referenced to the isolated
  fragment chemical potential `v0`, which removes the intramolecular offset and the gauge
  dependence of the chi inversion.
- `delta_acceptor - delta_donor >= 12 eV` is enforced by `ShellSystem::validate`
  (`ShellOptions::min_ct_gap`; lower it only for ablation). `SolveStats::ct_sign_violations`
  counts edges whose driving force opposes the type bias.
- Charge -> dipole fields use the same Thole damping as dipole-dipole coupling and act
  between different fragments only; dipole-dipole coupling acts everywhere. Core
  penetration acts between different fragments only (Slater kernel).
- `chi` and `v0` are constants fixed at a reference geometry. The gradient is exact for
  these constants; re-inverting chi at every geometry would add a non-variational term.
- Reference charges must sum to the fragment formal charge within 1e-6 e (the remainder is
  spread evenly); per-fragment formal charges must sum to an integer.
- Alkali metals exist only as monatomic cations; a neutral or bonded Li/Na/K is an error.

## Solvers and diagnostics

Unknown count is `N + 3N`. `Solver::Auto` uses dense LU up to 160 unknowns and otherwise
CG on the symmetric positive-definite system in `(S^-1/2 p, mu)` with a Jacobi
preconditioner (warm start from a previous `SsqeSolution`). `SolveStats` (returned to
Python as `stats`) records `dense`, `pcg_iterations`, `pcg_failed`, `inter_edges` and
`ct_sign_violations`.

- If CG does not converge, `Auto` falls back to dense LU only up to
  `dense_fallback_max_unknowns` (2400, i.e. 600 atoms with dipoles) and sets `pcg_failed`;
  above that it is an error instead of a silent O(N^3) solve. `Solver::Pcg` never falls back.
- The dense path checks (Cholesky) that the Hessian block `[A, -G^T; -G, alpha^-1 - T]` is
  positive definite and returns `SingularSystem` otherwise (polarization catastrophe),
  instead of the saddle point the LU solve would produce. This is sufficient, not necessary:
  the functional only needs definiteness on the edge space. CG detects negative curvature
  only along directions the iteration visits. `check_definite: false` disables the check.
- LU pivots are rejected relative to the matrix scale (1e-12), not only when exactly zero.
- Default `pcg_tol = 1e-10` (relative residual). On a 300-atom water cluster it needs 18
  instead of 22 iterations of 1e-12 and changes the energy by 5e-10 eV; forces are
  first-order in the residual, so tighten it for finite-difference work.

## Choices made where the design was open

- Near-equal Slater exponents (`|a - b| < 1e-2 mean`): expansion about the mean exponent to
  second order in `a - b`. The general closed form cancels catastrophically (relative error
  1e-7 at a 1e-3 difference, 6e-6 at 3e-4), so lowering the threshold of the plain
  equal-exponent form makes things worse; with the second-order term both branches are
  accurate to ~3e-10 at the threshold.
- Core charge `Z` of F-/Cl-/Br- is 7 (valence electrons). The prototype's illustrative
  table used 8; tests that compare against prototype numbers pass 8 explicitly.
- Reference charges `q0` default to formal charges plus electronegativity-difference bond
  increments (water: -0.79/+0.40) when the caller supplies none. Stage 0 descriptor charges
  (MBIS or the harness provider) are the intended input.
- `E_iso` is re-solved per fragment at every geometry (dense; exact for flexible fragments
  given fixed `chi`); its dipoles vanish because a lone fragment feels no field.
- Tang-Toennies damping uses the plain `x = B_ij r` (no Slater-ISA modification).
- `eta = self-repulsion(a) + eta_extra` with the self-repulsion of the selected kernel
  (`5a/16` Slater, `sqrt(2/pi) a` erf), so the provisional table is valid for both kernels.
- The provisional tables exist twice (here and in `services/microsolv/microsolv/shellff.py`);
  `shellff_provisional_tables()` exports the Rust copy and the Python test
  `test_parameter_tables_are_identical_in_rust_and_numpy` compares them entry by entry.

## Not in v1

Permanent multipoles and virtual sites (`phi^perm`, `E^perm`), the short-range residual
`E_sr`, three-body dispersion, `Delta_ML`, fitted intramolecular library entries (only the
generic rules and the override hook exist), ring-specific and conjugation-aware torsion
rules, anharmonic angle/stretch-bend couplings, wall and reaction-field terms, the direct
(non-mutual) sampling mode, incremental rigid-move updates, neighbour lists (all pairs are
stored: O(N^2) memory and matvec), ORCA coupling, and wiring into `nep4.rs` / `qdock.rs`
scoring.

Parameter fitting lives on the Python side (`services/microsolv/microsolv/shellff_fit/`,
MLIP teachers only so far). The kernels take its result through `ParameterTable`
(`provisional.rs`: per-type rows plus `bond_sigma`, `ct_gap`; `a_thole`, `s6`, `s8` are
`ShellOptions`) via `ShellffModel::build_with_table` and the PyO3 argument `param_table`;
`ParameterTable::provisional()` is the default and reproduces the previous behaviour exactly.
The element table has two more rows, `B` and `P` (covalent boron and phosphorus: BF4-, PF6-,
phosphate esters). They are UNFITTED placeholders; no molecule without B or P is affected.

**Universal typed table** (opt-in, `typing.rs`, `typed.rs`). `typing::atom_types` assigns one of
the 58 atom types of the scheme `shellff-typing-1` (element, coordination, aromaticity, neighbour
pattern, formal charge; identical to `microsolv/shellff_typing.py`, checked by a parity test over
the whole training-set catalog). A `TypedTable` holds one row per atom type (the element columns
plus the electronegativity `chi`), the five globals, and scale factors for the generic
intramolecular rules by type tuple (`bond_types["A-B"]`, `angle_types["A-B-C"]`,
`torsion_types["B-C"]`, `improper_types[centre]`); tuples without a row use the generic rule.
`ShellffModel::build_with_typed_table` builds a model from it, with the reference charges taken
from the model's own isolated-fragment charges. From Python: `param_table` with a
`"typing_version"` key selects this path; a table of another typing scheme is refused. The fitted
tables are produced by `python -m microsolv.shellff_fit release` (global joint fit, see the
runbook); until a release exists the typed provisional table reproduces the element table.

## Tests

`cargo test --lib shellff` (`tests.rs`, `tests_intra.rs`): finite-difference gradients on
(H2O)3 + Na+/F-/Cl-, on every intramolecular term separately, on flexible monomers (ethane,
methanol, ethanol, water, glycine zwitterion, acetate, NH4+, MeCN, N-methylformamide, DMSO)
and on solvated ions/zwitterion; special geometries (eclipsed/anti torsions, near-linear
angles, stretched bonds); rotation profiles of ethane, methanol and ethanol; stationarity
of the reference; random 0.3 A displacements; translation/rotation invariance; dissociation
limit; integer fragment charges beyond `r_off`; continuity across `r_on`/`r_off` (also
cation-oxygen and without dipoles); charge-transfer direction; disconnected fragments;
solver fallback, cap and definiteness errors; decomposition sum; agreement with prototype
numbers; PCG vs dense LU. `cargo test --lib shellff -- --ignored --nocapture` prints the
timing of a 300-atom water cluster.

`services/microsolv/tests/test_shellff.py` runs the same physics through the NumPy
reference and through the PyO3 handle and compares the two (energies, forces, charges,
topology, parameter tables). It loads the extension from the installed `microsolv_core` or
from `target/release/libmicrosolv_core.so` (`cargo build --release --features python,rayon`);
set `SHELLFF_REQUIRE_RUST=1` in CI so that a missing library fails instead of skipping.
