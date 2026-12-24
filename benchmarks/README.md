# ShellFF `2026.12.10` Benchmarks

Zero-shot evaluations on identical structures, charges, and reference energies across all methods. Zero structures or labels from `Wiggle150`, `TorsionNet500`, `GMTKN55`, `NCIAtlas`, `X23b`, `DMC-ICE13`, `CCCBDB`, or the 56 tmQM / 17 catalysis holdout complexes appear in training. ShellFF `2026.12.10` covers the full periodic table (`Z = 1..86`, `H..Rn`, 133 atom types) trained on ~19k OrbMol v2 FP64 frames including stratified tmQM CSD transition-metal complexes (29 metals) and exact 2nd-derivative vibrational curvature (`vib_forces / vib_dipole / vib_charges`) with positive-definite intramolecular bounds (`ub_k >= 0`), while remaining bit-identical (`|dE| = 0`) to `2026.12.7` on all 21-element organic/electrolyte benchmarks.

For single-trajectory MD, see the [CUDA water and NaCl benchmark](cuda_water/README.md). It includes the starting coordinates, commands, measured integration and full force rates, and same-frame charge and force errors.

## 1. Accuracy & Speed vs Existing Potentials

*MAE in kcal/mol (`2,262` core structures + `TorsionNet500`).*

| Potential | Class | Wiggle150 | TN500 | WTMAD-2 (16) | S66 | WATER27 | IHB100x10 | 300 at (ms) | 3,000 at (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MMFF94 | Classical FF | 12.59 | 2.08 | — | 2.15 | 17.04 | 10.49* | — | — |
| OpenFF Sage 2.2 | Classical FF | 21.24 | 1.46 | — | 0.99 | 16.88 | 24.93 | 4.8 | 3.7 |
| GFN-FF | General FF | 37.94 | 1.38 | 27.22 | 0.82 | 58.58 | 74.24 | 111.0 | >60,000 |
| **ShellFF `2026.12.10`** | **Polarizable FF (CPU, `Z=1..86`)** | **8.35** | **1.57** | **22.42** | **0.96** | **15.65†** | **4.55** | **6.4** | **397** *(4t)* |
| GFN2-xTB | Semi-Empirical QM | 14.60 | 0.77 | 16.51 | 0.73 | 3.15 | 3.14* | 457.0 | N/A |
| AIMNet2 wB97M-D3 | MLIP (CPU / RTX 3080) | 2.13 | — | — | 0.63 | 8.65 | 1.20 | 390 / 72 | 10,179 / 152 |
| OrbMol v2 | MLIP (RTX 3080) | 0.88 | — | 3.53 | 0.11 | 1.67 | 0.66 | 76.9 | N/A |
| UMA-S-1.2 omol | MLIP (RTX 3080) | 0.92 | — | 3.95 | 0.22 | 0.96 | 2.08 | 160.5 | OOM |

*\*Partial coverage on IHB100x10 (MMFF94 43%, GFN2-xTB 96.7%). †WATER27 neutral `(H₂O)ₙ` (14 clusters) MAE = `1.74` kcal/mol; ionic `OH⁻` `6.83`, `H₃O⁺` `28.90` kcal/mol.*

![Accuracy and Speed](figures/fig1_accuracy_and_speed.png)

*PDF: [fig1_accuracy_and_speed.pdf](figures/fig1_accuracy_and_speed.pdf)*

## 2. Linear Scaling & MD Acceleration (4 CPU Threads)

| Mode | System | Wall Time | Speedup | Scaling | Parity vs Exact / Direct |
|---|---|---:|---:|---:|---|
| Non-periodic `exact` *(default)* | 10,002 atoms | 4,038 ms | 1.00× | $N^{1.75}$ | Exact |
| Non-periodic `fmm` (`θ=0.45`) | 10,002 atoms | **2,349 ms** | **1.72×** | **$N^{0.74}$** | `0.30 meV/at` |
| Non-periodic `cutoff` (`12 Å`) | 10,002 atoms | **1,117 ms** | **3.62×** | **$N^{1.19}$** | Wolf ($r_c=12$ Å) |
| 3D PBC `direct` *(default)* | 3,000 atoms | 1,549 ms | 1.00× | $N^{1.60}$ | Exact Ewald |
| 3D PBC `spme` (`O(N log N)`) | 3,000 / 6,084 at | **362 / 785 ms** | **4.28×** *(3k)* | **$N^{0.84}$** | `0.0029 meV/at`, `8e-5 eV/Å` |
| MD `ASPC-4` (`tol=1e-9` / `tcg=3`) | 61–300 at NVE | `8.6–11.2` / `3.0` iters | **1.3–2.0×** | — | $\sigma(E_{\text{tot}}) \le 0.18$ meV/at |

![Linear Scaling and MD Acceleration](figures/fig2_linear_scaling_and_md.png)

*PDF: [fig2_linear_scaling_and_md.pdf](figures/fig2_linear_scaling_and_md.pdf)*

## 3. Zero-Shot 3D PBC & Full 6-Set NCIAtlas

| Benchmark | Protocol | ShellFF `2026.12.10` | Reference Context |
|---|---|---:|---|
| **X23b** (23 organic crystals) | Full cell + pos opt | **13.97 kJ/mol** (`3.34 kcal/mol`) · Vol MAE **6.83%** | GFN2-xTB `14.1–15.1 kJ/mol`, AIMNet2 `39.5 kJ/mol` |
| **DMC-ICE13** (13 ice phases) | SP / full opt vs FN-DMC | **2.69 / 3.07 kJ/mol** | Beats GFN2-xTB (`3.46`) & PBE-D3(BJ) (`3.43`) |
| **Bulk Water NPT** (64 H₂O) | 6 ps @ 300 K, 1 atm | **$\rho = 1.10 \pm 0.04\ \text{g/cm}^3$**, $r_1 = 2.79\ \text{Å}$ ($g_1 = 2.60$) | Exp. `0.997 g/cm³`, `2.80 Å` (`2.57`); zero PBC training |
| **NCIAtlas** (6 sets, **18,365 / 18,365 pts, 100%**) | Dissociation curves | **2.41 kcal/mol** mean MAE (`0` unsupp, `0` err) | `D442` `0.92`, `R739` `1.14`, `HB375` `1.18`, `HB300SPX` `1.62`, `IHB100` `4.55`, `SH250` `5.01` |
| **tmQM Holdout** (56 unseen CSD TM, 29 metals) | Zero-shot vs OrbMol v2 FP64 | Intra E **`0.357 eV`**, Vib F **`0.039 eV/Å`**, Med opt RMSD **`0.439 Å`** | `2026.12.9`: `0.503 eV` (-29%), `0.045 eV/Å` (-14%), `0.528 Å` (-17%); `0/56` blowups |
| **Gas-Phase Properties** | CCCBDB / IR196 / `clusters73` | Dipole **`0.143 D`**, $\alpha$ **`0.375 Å³`**, IR **`21.1 cm⁻¹`**, RMSD **`0.65 Å`** | `(H₂O)₂` $r_{\text{OO}} = 2.916\ \text{Å}$ (CCSD(T) `2.912 Å`) |

![3D PBC and NCIAtlas Benchmarks](figures/fig3_pbc_and_nciatlas.png)

*PDF: [fig3_pbc_and_nciatlas.pdf](figures/fig3_pbc_and_nciatlas.pdf)*
