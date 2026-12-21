# ShellFF `2026.12.6` ("NA-ShellFF") Benchmarks

All evaluations below use identical structures, total charges, and reference energies across potentials (`runs/benchmarks/fair_benchmark/`). **Zero** structures or labels from `Wiggle150`, `TorsionNet500`, `GMTKN55`, `NCIAtlas`, `X23b`, `DMC-ICE13`, or `CCCBDB` were used during training.

---

## 1. Fair 10-Potential Accuracy & Speed Comparison

*MAE in kcal/mol across identical zero-shot test structures (`2,262` core structures + `TorsionNet500`).*

| Potential | Class | Core Cov. | Wiggle150 | TN500 | WTMAD-2 (16*) | S66 | WATER27 | IHB100x10 | 300 at (ms) | 3,000 at (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UFF | Classical FF | 1461/2262 | 56.94 | 3.79 | — | — | — | 542.58 | — | — |
| MMFF94 | Classical Organic FF | 1640/2262 | 12.59 | 2.08 | — | — | 17.04 | 10.49† | — | — |
| OpenFF Sage 2.2 | Classical SMIRNOFF FF | 2176/2262 | 21.24 | 1.46 | — | 0.99 | 16.88 | 24.93 | 4.8 | 3.7 |
| GFN-FF | Automated General FF | 2262/2262 | 37.94 | 1.38 | 27.22 | 1.27 | 11.48 | 74.24 | 111.0 | >60,000 |
| ShellFF `2026.12.5` | Polarizable General FF | 2262/2262 | 11.41 | 2.23 | 52.48 | 1.66 | 24.01 | 4.14 | 9.1 | 637.5 |
| **ShellFF `2026.12.6`** | **NA-ShellFF (`v3` + MPNN)** | **2262/2262** | **8.15** | **1.56** | **23.11** | **0.96** | **15.05** | **4.72** | **6.2** | **228.7** |
| GFN2-xTB | Semi-Empirical QM | 2228/2262 | 14.60 | 0.77 | 16.51 | 0.77 | 11.24 | 3.14 | 457.0 | N/A |
| AIMNet2 wB97M-D3 | MLIP (CPU / RTX 3080) | 2250/2262 | 2.13 | — | — | 0.43 | 4.49 | 1.20 | 390 / 72 | 10,179 / 152 |
| OrbMol v2 | MLIP (RTX 3080) | 2262/2262 | 0.88 | — | 3.53 | 0.17 | 2.14 | 0.66 | 76.9 | N/A |
| UMA-S-1.2 omol | MLIP (RTX 3080) | 2262/2262 | 0.92 | — | 3.95 | 0.25 | 2.09 | 2.08 | 160.5 | OOM (12 GB) |

*\*WTMAD-2(16): Grimme's official weighting across all 16 non-bond-breaking GMTKN55 subsets. †MMFF94 covers 43% of IHB100x10. ShellFF `2026.12.6` beats GFN-FF on WTMAD-2(16) (23.11 vs 27.22) and Wiggle150 (8.15 vs 37.94), and beats OpenFF Sage 2.2 on S66 (0.96 vs 0.99), WATER27 (15.05 vs 16.88), Wiggle150, and IHB100x10.*

![Fair 10-Potential Accuracy and Speed](figures/fig1_accuracy_and_speed.png)

*Vector PDF: [fig1_accuracy_and_speed.pdf](figures/fig1_accuracy_and_speed.pdf)*

---

## 2. Opt-In Linear Scaling (FMM / Wolf Cutoff / PBC SPME) & MD ASPC Acceleration

*Benchmarked on **4 CPU Rayon threads** (`RAYON_NUM_THREADS=4`). Default modes (`Exact` non-periodic, `Direct` Ewald PBC, `warm_start_order=1`, `pcg_tol=1e-12`) remain 100% unchanged.*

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

| Benchmark | Systems / Protocol | ShellFF `2026.12.6` | Reference Baselines | Notes |
|---|---|---:|---|---|
| **X23b** (organic crystals) | 23/23 full cell+pos opt (`17.1 s`) | **13.63 kJ/mol** (`3.26 kcal/mol`)<br>Vol MAE: **8.68%** (ME `+4.2%`) | GFN2-xTB `14.1–15.1 kJ/mol` (`5.8%`), AIMNet2 `39.5 kJ/mol` (`9.44 kcal/mol`) | Zero-shot PBC beats GFN2-xTB & AIMNet2 on lattice energy |
| **DMC-ICE13** (ice polymorphs) | 13 phases (SP vs FN-DMC) | **5.82 kJ/mol** (`1.39 kcal/mol`) | GFN1-xTB `7.89`, GFN2-xTB `3.46`, PBE-D3(BJ) `3.43`, revPBE-D3 `0.79 kJ/mol` | Over-stabilizes high-density phases (ME `-5.6 kJ/mol`) |
| **Bulk Liquid Water NPT** | 64 H₂O (192 at), 6 ps @ 300 K, 1 atm | $\rho = 1.41 \pm 0.03\ \text{g/cm}^3$<br>$r_1(\text{O–O}) = 2.74\ \text{Å}$ ($g_1 = 2.78$) | Exp.: $\rho = 0.997\ \text{g/cm}^3$, $r_1 = 2.80\ \text{Å}$ ($g_1 = 2.57$) | Honest limitation: gas-phase-only fit over-compresses bulk water; needs condensed-phase fine-tuning |

### Full 6-Set NCIAtlas Dissociation Curves (`15,555` Supported CCSD(T)/CBS Points in `2.2 s`)

| Set | Interaction Class | Supported Coverage | Full-Curve MAE | Full-Curve RMSE | Equilibrium MAE |
|---|---|---:|---:|---:|---:|
| `HB375x10` | Organic H-bonds | 375 / 375 (`3,750` pts) | **1.30** kcal/mol | 1.81 kcal/mol | 1.51 kcal/mol |
| `D442x10` | London dispersion | 286 / 442 (`2,860` pts) | **1.28** kcal/mol | 2.20 kcal/mol | 1.17 kcal/mol |
| `R739x5` | Short-range repulsive wall | 559 / 739 (`2,795` pts) | **1.31** kcal/mol | 2.07 kcal/mol | 2.37 kcal/mol |
| `HB300SPXx10` | S / P / halogen H-bonds | 300 / 300 (`3,000` pts) | **1.96** kcal/mol | 3.04 kcal/mol | 2.01 kcal/mol |
| `IHB100x10` | Ionic H-bonds | 100 / 100 (`1,000` pts) | **4.72** kcal/mol | 7.73 kcal/mol | 4.52 kcal/mol |
| `SH250x10` | Sigma-hole (halogen/chalc./pnict.) | 215 / 250 (`2,150` pts) | **6.51** kcal/mol | 13.01 kcal/mol | 6.04 kcal/mol |
| **6-Set Mean** | — | **`15,555` pts** | **2.85** kcal/mol | **4.98** kcal/mol | **2.94** kcal/mol |

![Extended 3D PBC and Full NCIAtlas Benchmarks](figures/fig3_pbc_and_nciatlas.png)

*Vector PDF: [fig3_pbc_and_nciatlas.pdf](figures/fig3_pbc_and_nciatlas.pdf)*

---

## 4. Molecular Electrical & Vibrational Properties

| Observable | Dataset / Reference | `2026.12.5` | **`2026.12.6`** |
|---|---|---:|---:|
| Static Dipole MAE | CCCBDB (`64` gas-phase molecules, exp.) | `0.249 D` | **`0.133 D`** (-47%) |
| Isotropic Polarizability MAE | CCCBDB (`72` gas-phase molecules, exp.) | `0.496 Å³` | **`0.380 Å³`** (-23%) |
| Monomer IR Frequency MAE (`>400 cm⁻¹`) | Common `196` monomers (OrbMol v2 ref.) | `22.70 cm⁻¹` | **`21.13 cm⁻¹`** (`0` imag. modes) |
| Microsolvation Cluster RMSD (mean / med) | `73` OrbMol v2 clusters | `0.672 / 0.594 Å` | **`0.714 / 0.614 Å`** (`0` bifurcated traps) |

---

## 5. Training Provenance

- **Table `2026.12.6` (`NA-ShellFF`)**: `2,984` `shellff-typing-3` physics parameters + `22,704`-weight run-once 3-layer $d=32$ 2D-Graph MPNN (`25,688` total parameters, 21 elements, 68 atom types), fitted in two JAX L-BFGS-B stages on the `520`-species `train` split of `2026.12.20-orbmol-v8` (`102,066` OrbMol v2 frames + `293` monomer Hessians) plus **ORCA 6.1.1 $\omega\text{B97M-V/def2-TZVPD}$** static dipoles and analytical CPHF polarizability tensors on all `469` neutral training monomers (`34` species / `11,264` frames held out; `post_optimiser_overrides = []`; release gate 11/11 passed).
