# ShellFF `2026.12.7` Benchmarks

All evaluations below use identical structures, total charges, and reference energies across potentials (`runs/benchmarks/fair_benchmark/`). **Zero** structures, geometries, or labels from `Wiggle150`, `TorsionNet500`, `GMTKN55`, `NCIAtlas`, `X23b`, `DMC-ICE13`, or `CCCBDB` were used during training, and `post_optimiser_overrides = []`.

---

## 1. Fair 10-Potential Accuracy & Speed Comparison

*MAE in kcal/mol across identical zero-shot test structures (`2,262` core structures + `TorsionNet500`).*

| Potential | Class | Core Cov. | Wiggle150 | TN500 | WTMAD-2 (16*) | S66 | WATER27 | IHB100x10 | 300 at (ms) | 3,000 at (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UFF | Classical FF | 1461/2262 | 56.94 | 3.79 | — | 18.43 | 1215.11 | 542.58† | — | — |
| MMFF94 | Classical Organic FF | 1640/2262 | 12.59 | 2.08 | — | 2.15 | 17.04 | 10.49† | — | — |
| OpenFF Sage 2.2 | Classical SMIRNOFF FF | 2176/2262 | 21.24 | 1.46 | — | 0.99 | 16.88 | 24.93 | 4.8 | 3.7 |
| GFN-FF | Automated General FF | 2262/2262 | 37.94 | 1.38 | 27.22 | 0.82 | 58.58 | 74.24 | 111.0 | >60,000 |
| ShellFF `2026.12.5` | Polarizable General FF | 2262/2262 | 11.41 | 2.23 | 52.48 | 1.66 | 24.01 | 4.14 | 9.1 | 637.5 |
| ShellFF `2026.12.6` | NA-ShellFF (`v3` + MPNN) | 2262/2262 | 8.15 | 1.56 | 23.11 | 0.96 | 15.05 | 4.72 | 6.2 | 228.7 |
| **ShellFF `2026.12.7`** | **NA-ShellFF (`v3` + `q_oo` + MPNN)** | **2262/2262** | **8.35** | **1.57** | **22.42** | **0.96** | **15.65‡** | **4.55** | **6.4** *(4t)* | **397.2** *(4t)* |
| GFN2-xTB | Semi-Empirical QM | 2228/2262 | 14.60 | 0.77 | 16.51 | 0.73 | 3.15 | 3.14† | 457.0 | N/A |
| AIMNet2 wB97M-D3 | MLIP (CPU / RTX 3080) | 2250/2262 | 2.13 | — | — | 0.63 | 8.65 | 1.20 | 390 / 72 | 10,179 / 152 |
| OrbMol v2 | MLIP (RTX 3080) | 2262/2262 | 0.88 | — | 3.53 | 0.11 | 1.67 | 0.66 | 76.9 | N/A |
| UMA-S-1.2 omol | MLIP (RTX 3080) | 2262/2262 | 0.92 | — | 3.95 | 0.22 | 0.96 | 2.08 | 160.5 | OOM (12 GB) |

*\*WTMAD-2(16): Grimme's official weighting across all 16 non-bond-breaking GMTKN55 subsets. †Partial coverage on IHB100x10 (UFF 22%, MMFF94 43%, GFN2-xTB 96.7%). ‡WATER27 breakdown for `2026.12.5` → `2026.12.6` → `2026.12.7`: neutral `(H₂O)ₙ` (`n=2..20`, 14 rxns) **`17.70 → 3.63 → 1.74`**, `OH⁻(H₂O)ₙ` (7 rxns) `2.87 → 3.77 → 6.83`, `H₃O⁺(H₂O)ₙ` (5 rxns) `34.33 → 26.07 → 28.90` (known shared `HO` type limitation), auto-ionization `WATER27_026` (bond-breaking, 1 rxn) `-208.7 → -198.9 → -205.9` kcal/mol. Speed: `2026.12.7` was timed capped at 4 CPU threads (`0.128 ms` 1t on 33 at, `6.09 ms` 1t / `6.39 ms` 4t on 300 at, `397.2 ms` 4t on 3,000 at; `2026.12.6` 3,000-atom `228.7 ms` used uncapped 24-thread Rayon; single-thread parity confirms zero overhead from `q_oo`).*

### ShellFF Progression Across Key GMTKN55 Subsets (`2026.12.5` → `2026.12.6` → `2026.12.7`, MAE in kcal/mol)

| Subset / Group | `2026.12.5` | `2026.12.6` | **`2026.12.7`** | Change vs `12.6` |
|---|---:|---:|---:|---:|
| GMTKN55 NC-Neutral (WTMAD-2, 5 sets) | 44.31 | 26.39 | **25.14** | -4.7% |
| GMTKN55 NC-Ionic (WTMAD-2, 4 sets) | 13.70 | 11.07 | **10.17** | -8.1% |
| `S66_HB` (23 H-bonded dimers) | 2.75 | 1.47 | **1.27** | -13.6% |
| `S22` (22 non-covalent complexes) | 2.49 | 1.30 | **1.21** | -6.9% |
| `AHB21` (21 anionic H-bonds) | 7.68 | 7.15 | **5.59** | -21.8% |
| `CHB6` (6 cationic H-bonds) | 4.16 | 5.53 | **5.28** | -4.5% |
| `HAL59` (59 halogen-bonded complexes) | 7.25 | 4.13 | **3.82** | -7.5% |
| `PCONF21` (18 peptide conformers) | 7.22 | 1.76 | **1.36** | -22.7% |
| `Amino20x4` (80 amino acid conformers) | 4.41 | 1.02 | **0.95** | -6.9% |
| `BHROT27` (27 rotation barriers) | 3.19 | 2.33 | **2.26** | -3.0% |

![Fair 10-Potential Accuracy and Speed](figures/fig1_accuracy_and_speed.png)

*Vector PDF: [fig1_accuracy_and_speed.pdf](figures/fig1_accuracy_and_speed.pdf)*

---

## 2. Opt-In Linear Scaling (FMM / Wolf Cutoff / PBC SPME) & MD ASPC Acceleration

*Benchmarked on **4 CPU Rayon threads** (`RAYON_NUM_THREADS=4`). Default modes (`Exact` non-periodic, `Direct` Ewald PBC, `warm_start_order=1`, `pcg_tol=1e-12`, `tcg_steps=0`) remain 100% unchanged.*

### Non-Periodic & 3D PBC Scaling

| Mode | System Size | Wall Time (4 CPU thr) | Speedup vs Default | Empirical Slope | Accuracy vs Exact / Direct |
|---|---:|---:|---:|---:|---|
| Non-periodic `exact` *(default)* | 10,002 atoms | 4,038 ms | 1.00× | $N^{1.75}$ | Exact (`0.0`) |
| Non-periodic `fmm` (`θ=0.45`) | 10,002 atoms | **2,349 ms** | **1.72×** | **$N^{0.74}$** | `0.30 meV/at` / `0.0030 eV/Å` |
| Non-periodic `cutoff` (`12 Å`) | 10,002 atoms | **1,117 ms** | **3.62×** | **$N^{1.19}$** | Screened Wolf ($r_c=12$ Å) |
| 3D PBC `direct` *(default)* | 3,000 atoms | 1,549 ms | 1.00× | $N^{1.60}$ | Exact Ewald |
| 3D PBC `spme` (`O(N log N)`) | 3,000 atoms | **362 ms** | **4.28×** | **$N^{0.84}$** | `0.0029 meV/at` / `0.00008 eV/Å` |
| 3D PBC `spme` (`O(N log N)`) | 6,084 atoms | **785 ms** | — | **$N^{0.84}$** | — |

### 50-Step NVE MD Acceleration (`dt = 0.5 fs`, 300 K)

| System | Cold Start | Order-1 *(default)* | ASPC-4 (`tol=1e-9`) | ASPC-4 + TCG-3 | NVE $\sigma(E_{\text{tot}})$ |
|---|---|---|---|---|---|
| Electrolyte (`61` at, non-PBC) | `24.0` iters (`0.53 ms`) | `20.9` (`0.48 ms`) | `11.2` (`0.41 ms`, **1.30×**) | **`3.0`** (`0.27 ms`, **1.99×**) | `0.18 meV/at` |
| Water droplet (`300` at, non-PBC) | `20.2` iters (`7.26 ms`) | `17.0` (`6.69 ms`) | `8.6` (`5.10 ms`, **1.42×**) | **`3.0`** (`4.00 ms`, **1.82×**) | `0.08 meV/at` |
| PBC bulk water (`192` at, SPME) | `21.0` iters (`32.68 ms`) | `17.5` (`30.57 ms`) | `9.0` (`25.56 ms`, **1.28×**) | **`3.0`** (`22.00 ms`, **1.49×**) | `0.09 meV/at` (drift `-0.360` vs `-0.361 meV/at/ps`) |

![Opt-In Linear Scaling and MD ASPC Acceleration](figures/fig2_linear_scaling_and_md.png)

*Vector PDF: [fig2_linear_scaling_and_md.pdf](figures/fig2_linear_scaling_and_md.pdf)*

---

## 3. Extended 3D PBC Benchmarks & Full 6-Set NCIAtlas (Zero-Shot)

### 3D PBC Crystals & Bulk Liquid Water (Zero Periodic Training Data)

| Benchmark | Systems / Protocol | `2026.12.6` | **`2026.12.7`** | Reference Baselines | Notes |
|---|---|---:|---:|---|---|
| **X23b** (organic crystals) | 23/23 full cell+pos opt (`22.0 s`, 2t) | `13.63 kJ/mol`<br>Vol MAE: `8.68%` (ME `+4.2%`) | **`13.97 kJ/mol`** (`3.34 kcal/mol`)<br>Vol MAE: **`6.83%`** (ME **`+0.97%`**) | GFN2-xTB `14.1–15.1 kJ/mol` (`5.8%`), AIMNet2 `39.5 kJ/mol` | Beats GFN2-xTB zero-shot; volume MAE cut 21% with near-zero bias |
| **DMC-ICE13** (ice polymorphs) | 13 phases vs FN-DMC (SP / full cell+pos opt) | SP: `5.82 kJ/mol`<br>Opt: `10.33 kJ/mol` | **SP: `2.69 kJ/mol`** (`0.64 kcal/mol`)<br>**Opt: `3.07 kJ/mol`** (Ice Ih $\Delta V = +0.41\%$) | GFN1-xTB `7.89`, GFN2-xTB `3.46`, PBE-D3(BJ) `3.43`, revPBE-D3 `0.79 kJ/mol` | **-54% SP / -70% Opt**; beats GFN2-xTB & PBE-D3(BJ) zero-shot |
| **Bulk Liquid Water NPT** | 64 H₂O (192 at), 6 ps @ 300 K, 1 atm (`25.8 ms/step`, 2t) | $\rho = 1.411 \pm 0.031\ \text{g/cm}^3$<br>$r_1 = 2.74\ \text{Å}$ ($g_1 = 2.78$) | **$\rho = 1.100 \pm 0.037\ \text{g/cm}^3$** (`+10.4%`)<br>**$r_1 = 2.788\ \text{Å}$ ($g_1 = 2.60$)** | Exp.: $\rho = 0.997\ \text{g/cm}^3$, $r_1 = 2.80\ \text{Å}$ ($g_1 = 2.57$) | Density error slashed by **75%** (`+41.5% → +10.4%`); $r_1/g_1$ match exp.; shallow $r_{\min}$ (`3.94 Å`) reflects zero periodic training |

### Full 6-Set NCIAtlas Dissociation Curves (`15,555` Supported CCSD(T)/CBS Points)

*Clean 6/6 improvement across every single NCIAtlas interaction class (`-11.6%` overall MAE, `-12.4%` RMSE).*

| Set | Interaction Class | Supported Coverage | `2026.12.6` MAE | **`2026.12.7` MAE** | `2026.12.7` RMSE | `2026.12.7` Eq. MAE |
|---|---|---:|---:|---:|---:|---:|
| `HB375x10` | Organic H-bonds | 375 / 375 (`3,750` pts) | 1.30 | **1.18** kcal/mol | 1.68 kcal/mol | 1.38 kcal/mol |
| `D442x10` | London dispersion | 286 / 442 (`2,860` pts) | 1.28 | **1.11** kcal/mol | 1.78 kcal/mol | 1.09 kcal/mol |
| `R739x5` | Short-range repulsive wall | 559 / 739 (`2,795` pts) | 1.31 | **1.24** kcal/mol | 1.91 kcal/mol | 2.39 kcal/mol |
| `HB300SPXx10` | S / P / halogen H-bonds | 300 / 300 (`3,000` pts) | 1.96 | **1.62** kcal/mol | 2.43 kcal/mol | 1.61 kcal/mol |
| `IHB100x10` | Ionic H-bonds | 100 / 100 (`1,000` pts) | 4.72 | **4.55** kcal/mol | 7.71 kcal/mol | 4.37 kcal/mol |
| `SH250x10` | Sigma-hole (halogen/chalc./pnict.) | 215 / 250 (`2,150` pts) | 6.51 | **5.40** kcal/mol | 10.64 kcal/mol | 5.26 kcal/mol |
| **6-Set Mean** | — | **`15,555` pts** | **2.85** | **2.52** kcal/mol | **4.36** kcal/mol | **2.68** kcal/mol |

![Extended 3D PBC and Full NCIAtlas Benchmarks](figures/fig3_pbc_and_nciatlas.png)

*Vector PDF: [fig3_pbc_and_nciatlas.pdf](figures/fig3_pbc_and_nciatlas.pdf)*

---

## 4. Molecular Electrical, Vibrational & Microsolvation Geometry Properties

| Observable | Dataset / Reference | `2026.12.5` | `2026.12.6` | **`2026.12.7`** |
|---|---|---:|---:|---:|
| Static Dipole MAE (MSE) | CCCBDB (`64` gas-phase molecules, exp.) | `0.249 D` (`-0.203`) | `0.136 D` (`-0.031`) | **`0.143 D`** (`+0.0006` bias; H₂O **`1.909 D`**, exp `1.857 D`) |
| Isotropic Polarizability MAE | CCCBDB (`72` gas-phase molecules, exp.) | `0.496 Å³` | `0.365 Å³` | **`0.375 Å³`** |
| Monomer IR Frequency MAE (`>400 cm⁻¹`) | Common `196` monomers (OrbMol v2 ref.) | `22.70 cm⁻¹` (`r=0.755`) | `21.13 cm⁻¹` (`r=0.793`) | **`21.12 cm⁻¹`** (`20.57` train / `24.74` holdout, **`r=0.798`**, `0` imag., `0` neg.) |
| Microsolvation Cluster RMSD (mean / med) | `73` OrbMol v2 clusters (`clusters73`) | `0.672 / 0.594 Å` | `0.714 / 0.614 Å` | **`0.646 / 0.543 Å`** (-9.5% / -11.6% vs `12.6`; `0` bifurcated) |
| Water Dimer `(H₂O)₂` Geometry | CCSD(T)/CBS ($r_{\text{OO}} = 2.912\ \text{Å}$) | `RMSD 0.216 Å` | `RMSD 0.203 Å` | **$r_{\text{OO}} = 2.916\ \text{Å}$**, **`RMSD 0.147 Å`**, donor $\Delta\nu_{\text{OH}} = -93.1\ \text{cm}^{-1}$ |

---

## 5. Training Provenance & Release Gate (`2026.12.7`)

- **Physics upgrade (`q_oo`)**: Added optional, backward-compatible out-of-plane / lone-pair traceless quadrupole $Q_{\text{oo}} = q_{\text{oo}}\left(\tfrac{2}{3}\mathbf{I} - \hat{\mathbf{b}}_1\hat{\mathbf{b}}_1^\top - \hat{\mathbf{b}}_2\hat{\mathbf{b}}_2^\top\right)$ on 2-coordinate (`cn == 2`) atoms (`Ow`, `OH`, `OHc`, `Os`, `Nar`, `S2`, ...) with exact analytical torques and triclinic PBC virial/stress (`0.00%` eval overhead; defaults to `0.0` for full backward compatibility with `2026.12.5`/`2026.12.6` tables).
- **Table `2026.12.7`**: `3,040` `shellff-typing-3` physics parameters + `22,704`-weight run-once 3-layer $d=32$ 2D-Graph MPNN (`25,744` total parameters, 21 elements, 68 atom types), fitted via differentiable JAX L-BFGS-B (Stage-1 physics table with `2026.12.6` MPNN frozen, Stage-2 joint polish, Stage-3 targeted water/carboxylate/H-bond physics polish) on the `520`-species `train` split of `2026.12.22-orbmol-v9` (`104,144` OrbMol v2 float64 frames = `102,066` `v8` + `2,078` committed strictly rigid-monomer, benchmark-disjoint synthetic water-dimer 6D/flap/non-HB scans, open tetrahedral vs dense interstitial water droplets $\rho=0.95\text{–}1.58\ \text{g/cm}^3$, solute–water microsolvation networks, and anionic/cationic/neutral H-bond curves; plus `293` monomer Hessians and `469` ORCA 6.1.1 $\omega\text{B97M-V/def2-TZVPD}$ monomer dipoles & analytical polarizability tensors).
- **Release gate (11/11 passed, exact same `34` holdout species / `11,264` holdout frames, `post_optimiser_overrides = []`)**:
  - `holdout.charge_mae`: `0.02439 → 0.02297 e` (`-5.8%`)
  - `holdout.interaction_energy_mae`: `0.03978 → 0.03894 eV` (`0.898 kcal/mol`, `-2.1%`)
  - `holdout.interaction_force_mae`: `0.02692 → 0.02599 eV/Å` (`-3.4%`)
  - `train.interaction_energy_mae`: `0.07389 → 0.06603 eV` (`-10.6%`)
