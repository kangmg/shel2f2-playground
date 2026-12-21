# ShellFF `2026.12.6` ("NA-ShellFF") Architecture, Physics & Implementation Plan

**Status:** Master design & execution plan (frozen before implementation)  
**Target release:** Immutable universal table `2026.12.6` (`typing_version = "shellff-typing-3"`, `format_version = 2`, full backwards compatibility with `shellff-typing-1` and `shellff-typing-2` tables `2026.12.1`–`2026.12.5`)  
**Repositories:**
- `/home/kangmg/projects/shel2f2` (`crates/microsolv-core`, `services/microsolv`, `runs/v2-orbmol-gpu`)
- `/home/kangmg/projects/microsolvation-playground` (`crates/msp-core`, `python/microsolvation_playground`, `runs/benchmarks`)

---

## 0. Quantitative Root-Cause Diagnosis of `2026.12.5`

Measured directly on the 9-potential fair benchmark (`runs/benchmarks/fair_benchmark/results/shellff_2026_12_5.json`) and deterministic `chem_gate.py` / `regression_gate.py`:

| Benchmark / Metric | `2026.12.5` | Primary Measured Root Cause |
|---|---:|---|
| **Amino20x4** (80) | `4.41` kcal/mol | **Missing intramolecular 1–5+ Slater core penetration & Thole polarization.** On `HIS_xaq -> HIS_xau` (ref `+7.32`, `2026.12.5` `-7.32` shared / `-10.37` raw), `intra_xr = -22.64 kcal/mol` is uncompensated because `ssqe.rs:193` disables Slater core penetration for same-fragment pairs (`inter == false`) and `ssqe.rs:251` disables charge-dipole polarization (`t3c = 0`). Adding 1–5+ core penetration *alone* (zero refitting) supplies `+13.29 kcal/mol` on `HIS` (error `14.6 -> 1.35`) and `+14.24 kcal/mol` on `ASN` (`10.9 -> 3.32`). |
| **PCONF21** (18) | `7.22` kcal/mol | Same 1–4 / 1–5+ core-penetration + polarization omission (`PCONF21_000`: `dE_xr = +14.15`, missing `dE_pen_15+ = -7.71 kcal/mol`) + discrete amide/peptide torsion blindness. |
| **SCONF** (17) | `4.76` kcal/mol | Same 1–5+ core-penetration omission (`SCONF_013`: `dE_xr = -15.27`, missing `dE_pen_15+ = +7.96 kcal/mol`) + polyol anomeric/gauche environment blindness. |
| **MCONF** (51) / **BUT14DIOL** (64) | `2.57` / `1.47` kcal/mol | Same 1–5+ intramolecular H-bond & polar-contact imbalance + hardcoded `INTRA_HB_AMP = 0.0135 Eh` Band-Aid. |
| **HAL59** (59) | `7.25` kcal/mol (`ME = -7.25`) | **Missing axial $\sigma$-hole quadrupole ($Q_{zz} > 0$) and directional $\sigma$-hole CT acceptor channel.** `Clc`/`Brc`/`Ic` are spherical monopoles with `ct_class = -1` (Lewis-base donor ONLY), so `F-I...pyr` has `E_xr = +59.43`, `E_chg = -34.02`, net `+17.76` repulsive instead of `-20.34 kcal/mol` attractive (`-39.53` error). |
| **CCCBDB Dipole** (64) | `0.249` D (`ME = -0.203` D) | **Missing local-frame permanent lone-pair/bond dipoles ($\mu_\parallel$) + discrete `chi` blindness.** Worst outliers: `DMSO` (`-1.71 D`), `acetonitrile` (`-1.16 D`), `methanesulfonamide` (`-1.10 D`), `pyrrole` (`-0.69 D`), `PhCl`/`PhBr` (`-0.64 D`), `CF3COOH` (`-0.50 D`). |
| **IHB100** (eq / `2.0 r_eq`) | `4.01` / `2.01` (`ME = +1.81` at `2.0 r_eq`) | Systematic `-0.20 D` dipole underestimation causes ion-dipole underbinding even at `2.0 r_eq` (pure long-range electrostatics, zero overlap), compounded by missing lone-pair dipoles & $\pi$-quadrupoles. |
| **S66_HB** (23) / **WATER27** (27) / **AHB21** (21) | `2.75` / `24.01` / `7.68` | Missing water/heteroatom lone-pair permanent dipole + quadrupole, hardcoded `INTER_HB_SOFT_K2`/`INTER_HB_ION_AMP` constants, and no strong anionic H-bond (`F-...HF`, `OH-...H2O`) training data. |
| **TorsionNet500** (500) / **BHROT27** (27) | `2.23` / `3.19` kcal/mol | **Discrete central-bond torsion lookup blindness.** `Car-Car` gives the same barrier to biphenyl, bifuran (`+10.0` error), and bithiophene (`+8.94` error); drug-like rotatable bonds cannot see conjugation/inductive substituents 2–3 bonds away. |
| **Large-system speed** (900–3000 at) | `56–638` ms (Rayon) | `ssqe::build_pairs` allocates and scans all $N(N-1)/2$ pairs (`~650 MB` RAM at 3000 atoms), and `pairwise::pair_terms` does a full $O(N^2)$ pass with `exp`/`tang_toennies`. |

---

## 1. Design Principles & Non-Negotiable Invariants

1. **Preserve ~0.3 ms CPU `eval()` speed on small/medium systems (33–61 atoms):** No neural network executes inside `eval()`. All learned chemical-environment parameterization runs **ONCE during `setup()`** on the 2D covalent graph.
2. **Exact Single-PES & Conformer Invariance (`single_pes_gap = 0.0`):** Every graph-derived parameter (typing, 2D-Graph MPNN residuals, `GraphReference`) depends strictly on the 2D covalent topology $(Z, \text{bonds}, q^{\text{formal}})$ — never on 3D coordinates.
3. **100% Variational Exact Analytic Forces:** Every physics term in `eval()` has an exact analytic gradient verified to `< 1e-6 eV/A` against central finite differences, and **3-way exact parity** (`Rust microsolv-core` == `Rust msp-core` == `Python NumPy` == `JAX x64` to `< 1e-10 Eh`).
4. **Zero Benchmark Leakage:** No GMTKN55, Wiggle150, TorsionNet500, NCIAtlas IHB100, or CCCBDB test-set geometries/labels enter the training dataset. All new training data is generated synthetically from catalog/chemically distinct templates and labeled locally with `OrbMol v2`.
5. **Strict Backwards Compatibility:** Tables with `typing_version = "shellff-typing-1"` or `"shellff-typing-2"` (`2026.12.1`–`2026.12.5`) continue to load and produce bit-identical energies/forces. All `2026.12.6` physics and neural parameterizer features activate cleanly under `typing_version = "shellff-typing-3"`.

---

## 2. Stage 1 — Exact First-Principles Physics Upgrades (`shellff-typing-3`)

### 2.1 Unified Intramolecular 1–4 / 1–5+ Slater Core Penetration & 1–5+ Thole Polarization

At `setup()`, compute shortest covalent topological distance $d_{\text{topo}}(i, j) \in \{1, 2, 3, \ge 4, \infty\}$ for each pair $(i, j)$ and assign two static pair weights:

| Pair class | `rep_k` / `disp` weight (existing) | Core penetration weight `pen_w` (NEW) | Charge-dipole & multipole weight `pol_w` (NEW) |
|---|---:|---:|---:|
| Inter-fragment ($d_{\text{topo}} = \infty$) | `1.0` | `1.0` | `1.0` |
| Intra 1–5+ ($d_{\text{topo}} \ge 4$) | `1.0` | `1.0` | `1.0` |
| Intra 1–4 ($d_{\text{topo}} = 3$) | `scale14_nb` (`0.5`) | `scale14_nb` (`0.5`) | `0.0` |
| Intra 1–2, 1–3 ($d_{\text{topo}} \in \{1, 2\}$) | `0.0` | `0.0` | `0.0` |

- **Storage:** Compact per-system intramolecular exclusion/weight lists (`intra_pen_pairs` or bit/u8 topological distance table for $N \le 512$, and graph-BFS `1-2 / 1-3 / 1-4` exclusion sets for $N > 512$ so memory stays $O(N)$!).
- **Core penetration in `E_chg` and `E_iso`:**
  Every pair with `pen_w > 0` contributes:
  $$\phi_i^{\text{core}} \mathrel{+}= w_{ij}^{\text{pen}} Z_j (f_{1,i}(r) - J_{ij}(r)), \quad E_{\text{core}} \mathrel{+}= w_{ij}^{\text{pen}} Z_i Z_j \left(\frac{1}{r} - f_{1,i} - f_{1,j} + J_{ij}\right).$$
  Because **both** `E_chg` and `E_iso` include intra `1-4 / 1-5+` core penetration, it cancels identically in `E_inter = E_chg - E_iso` (100% size-consistent) and enters `E_intra = ... + E_iso - es_offset` cleanly!
- **1–5+ Thole charge-dipole polarization in `E_chg` and `E_iso`:**
  `t3c = pol_w * t3`. `isolated_reference` solves the full `(q, mu)` system for fragments that have at least one `1-5+` pair (`has_intra_pol`), and `mod.rs` keeps `dipoles: opts.dipoles` for `single_frag` whenever `has_intra_pol` is true.
  - For small fragments without 1–5+ pairs (water, methanol, ions, small solvents), `pol_w == 0` intra-fragment, so `E_iso` stays monopole-only and fast!
  - For peptides, amino acids, sugars, and flexible ligands, `1-5+` polarization is variationally active in BOTH `E_chg` and `E_iso`, preserving exact size consistency and exact Hellmann-Feynman gradients!

### 2.2 Permutation-Invariant Local-Frame Permanent Dipoles ($\mu_{\parallel,i}$) & Traceless Quadrupoles ($Q_{zz,i}$)

For each atom $i$ with covalent neighbor list $\mathcal{N}(i)$ ($c_i = |\mathcal{N}(i)|$), unit bond vectors $\hat{\mathbf{b}}_{ij} = (\mathbf{r}_j - \mathbf{r}_i)/r_{ij}$, and symmetry vector $\mathbf{s}_i = -\sum_{j \in \mathcal{N}(i)} \hat{\mathbf{b}}_{ij}$:

1. **Smooth normalized axis** ($\epsilon_u = 0.15$):
   $$\mathbf{u}_i = \frac{\mathbf{s}_i}{\sqrt{|\mathbf{s}_i|^2 + \epsilon_u^2}} \quad (c_i \ge 1), \qquad \mathbf{u}_i = \mathbf{0} \quad (c_i = 0).$$
2. **Permanent local-frame dipole** (1 scalar parameter `mu_par` per atom, atomic units $e\cdot a_0$):
   $$\boldsymbol{\mu}_i^{\text{perm}}(\mathbf{R}) = \mu_{\parallel,i} \, \mathbf{u}_i.$$
   - Variational coupling into `(q, mu_ind)` via `pol_w` pairs (inter + intra 1–5+):
     $$E_{\text{dip}} = \frac{1}{2}(\boldsymbol{\mu}^{\text{ind}})^T \boldsymbol{\alpha}^{-1} \boldsymbol{\mu}^{\text{ind}} - \frac{1}{2}(\boldsymbol{\mu}^{\text{ind}})^T \mathbf{T}_{\text{all}} \boldsymbol{\mu}^{\text{ind}} - (\boldsymbol{\mu}^{\text{ind}} + \boldsymbol{\mu}^{\text{perm}})^T \mathbf{G}_{\text{pol}} q - (\boldsymbol{\mu}^{\text{ind}})^T \mathbf{T}_{\text{pol}} \boldsymbol{\mu}^{\text{perm}} - \frac{1}{2}(\boldsymbol{\mu}^{\text{perm}})^T \mathbf{T}_{\text{pol}} \boldsymbol{\mu}^{\text{perm}}.$$
   - Shifts RHS only (`chi_eff -= G_pol^T mu_perm`, dipole RHS `+= T_pol mu_perm`). Hessian `[A, -G^T; -G, alpha^-1 - T_all]` is **unchanged** and strictly SPD!
   - Molecular dipole output: $\mathbf{D} = \sum_i q_i \mathbf{r}_i + \sum_i (\boldsymbol{\mu}_i^{\text{perm}} + \boldsymbol{\mu}_i^{\text{ind}})$.
   - Exact torque gradient: $\mathbf{g}_{\mu,i} = -(\mathbf{G}_{\text{pol}} q + \mathbf{T}_{\text{pol}}(\boldsymbol{\mu}^{\text{ind}} + \boldsymbol{\mu}^{\text{perm}}))_i$, chained through $\partial \mathbf{u}_i / \partial \mathbf{s}_i$ and $\partial \hat{\mathbf{b}}_{ij} / \partial \mathbf{r}$ in $O(N_{\text{bonds}})$.

3. **Traceless local-frame quadrupole** (1 scalar parameter `q_zz` per atom, atomic units $e\cdot a_0^2$):
   $$\mathbf{Q}_i(\mathbf{R}) = \begin{cases}
   Q_{zz,i}\left(\frac{3}{2}\hat{\mathbf{b}}_1\hat{\mathbf{b}}_1^T - \frac{1}{2}\mathbf{I}\right), & c_i = 1 \text{ (axial }\sigma\text{-hole: Clc, Brc, Ic, Fc, Oco, N1, ...)}\\
   Q_{zz,i}\left(\frac{3}{2}\mathbf{u}_i\mathbf{u}_i^T - \frac{1}{2}|\mathbf{u}_i|^2\mathbf{I}\right), & c_i = 2 \text{ (lone-pair bisector: Ow, OH, Os, Nar, S2, ...)}\\
   Q_{zz,i}\left(\mathbf{I} - \sum_{k=1}^3 \hat{\mathbf{b}}_k\hat{\mathbf{b}}_k^T\right), & c_i = 3 \text{ (exact }\pi\text{-normal: Car, Cco, C2, Npl, Nam, B3, ...)}\\
   \mathbf{0}, & c_i = 0 \text{ or } c_i \ge 4.
   \end{cases}$$
   - Identically traceless ($\text{Tr}(\mathbf{Q}_i) \equiv 0$), 100% permutation-invariant, smooth everywhere!
   - Variational charge-quadrupole coupling across `pol_w` pairs ($\mathbf{d} = \mathbf{r}_i - \mathbf{r}_j$, $t_5/3 = \lambda_5/r^5$):
     $$E_{qQ} = \sum_{(i,j)} w_{ij}^{\text{pol}} \frac{t_5(r_{ij})}{3}\left(q_j\,\mathbf{d}^T\mathbf{Q}_i\mathbf{d} + q_i\,\mathbf{d}^T\mathbf{Q}_j\mathbf{d}\right).$$
   - Adds static potential $\phi_i^Q = \sum_j w_{ij}^{\text{pol}} \frac{t_5}{3}(\mathbf{d}^T\mathbf{Q}_j\mathbf{d})$ directly into `chi_eff[i]`.
   - Exact pair force uses $\nabla_{\mathbf{d}}\left(\frac{t_5}{3}\mathbf{d}^T\mathbf{Q}\mathbf{d}\right) = \frac{2}{3}t_5\mathbf{Q}\mathbf{d} - \frac{1}{3}t_7(\mathbf{d}^T\mathbf{Q}\mathbf{d})\mathbf{d}$ (exact since $\frac{d}{dr}(\lambda_5/r^5) = -5\lambda_7/r^6 = -\frac{r}{3}t_7$).
   - Exact torque accumulates symmetric $\mathbf{G}_{Q,i} = \sum_j w_{ij}^{\text{pol}}\frac{t_5}{3} q_j (\mathbf{d}\mathbf{d}^T)$ and chains cleanly through $\hat{\mathbf{b}}_{ij}$ (10 lines of code, $O(N_{\text{bonds}})$).

### 2.3 Directional $\sigma$-Hole Halogen-Bond CT Acceptor Channel

For 1-coordinate heavier halogens $X \in \{\text{Clc}, \text{Brc}, \text{Ic}\}$ bonded to $R$, with outward $\sigma$-hole unit axis $\hat{\mathbf{u}}_X = (\mathbf{r}_X - \mathbf{r}_R)/r_{RX}$, and any inter-fragment Lewis-base donor atom $B$ (`ct_class[B] == -1`) within `r_off`:
- Let $\mathbf{v} = \mathbf{r}_B - \mathbf{r}_X$, $r = |\mathbf{v}|$, $\hat{\mathbf{v}} = \mathbf{v}/r$, $\cos\psi = \hat{\mathbf{u}}_X \cdot \hat{\mathbf{v}}$.
- When $\cos\psi > 0$ and `sigma_c[X] > 0`: add an intermolecular SQE charge-transfer edge $(X, B)$ with acceptor bias $+0.5\,\text{ct\_gap}$ on $X$ (opposite to donor $B$'s $-0.5\,\text{ct\_gap}$) and angle-gated softness:
  $$\sigma_{XB} = c_{\sigma,X}\, c_B \, S\!\left(\sqrt{a_X a_B}\,r\right)\, f_{\text{sw}}(r)\, \cos^4\psi.$$
- Exact variational gradient adds $-\frac{1}{2}g_{XB}^2 \nabla_{\mathbf{R}}\sigma_{XB}$ to $(R, X, B)$ (exact angular derivative of $\cos^4\psi$ identical in structure to `add_inter_hb_donor_softening`).
- Note: equatorial H-bond acceptance by the halogen's lone pair (`ct_class[X] = -1` paired with `ct_class[H] = +1`) remains completely active and orthogonal because $\cos\psi \approx 0$ equatorially!

### 2.4 Fitted Global H-Bond Parameters (Zero Hardcoded Magic Constants)

Promote the 3 hardcoded `intra.rs` constants into `globals` of `2026.12.6.json` (with `2026.12.5` defaults when absent):
- `intra_hb_amp` (default `0.0` in v3, `0.0135` in v2) — captures only residual 1–5+ intramolecular H-bond CT now that 1–5+ core penetration + Thole polarization are exact.
- `hb_soft_k2` (default `2.55` Eh/bohr$^2$) — 3-body $n_B \to \sigma^*_{D-H}$ donor curvature softening.
- `hb_ion_amp` (default `0.145`) — anionic Stark H-bond donor softening.

---

## 3. Stage 2 — `NA-ShellFF`: Amortized Run-Once 2D-Graph-MPNN Parameterizer

### 3.1 Architecture (Pure Rust + JAX Exact Parity, Zero External ML Runtime)

Executed **ONCE during `setup()`** on the 2D covalent graph $(Z, \text{bonds}, q^{\text{formal}})$ — **0.00 ms added to `eval()`**:

- **Input Node Features** $\mathbf{x}_i^{(0)} \in \mathbb{R}^{34}$ (strictly 2D graph, 100% conformer-invariant):
  - Element one-hot (21 supported elements)
  - Coordination number one-hot (`0, 1, 2, 3, 4, >=5`, dim 6)
  - Ring-size membership bitmask (`3, 4, 5, 6`-ring, dim 4)
  - Aromatic ring mask (`5-arom`, `6-arom`, dim 2)
  - Clipped formal charge (`clamp(q_formal, -2, +2) / 2`, dim 1)
  - Plus learned atom-type embedding $\mathbf{E}_{\text{type}}[\text{type}_i] \in \mathbb{R}^{32}$ (68 types) added after the input linear projection $\mathbf{h}_i^{(0)} = \text{SiLU}(\mathbf{W}_{\text{in}}\mathbf{x}_i^{(0)} + \mathbf{b}_{\text{in}} + \mathbf{E}_{\text{type}}[\text{type}_i])$.
- **Input Edge Features** $\mathbf{e}_{ij} \in \mathbb{R}^{6}$ (symmetric in $i, j$):
  - `in_3ring`, `in_4ring`, `in_5ring`, `in_6ring`, `in_arom_ring`, `both_pi_capable`.
- **Message-Passing Layers** ($L = 3$, hidden dim $d = 32$):
  For $l = 0, 1, 2$:
  $$\mathbf{m}_{i \leftarrow j}^{(l)} = \text{SiLU}\!\left(\mathbf{W}_{m1}^{(l)}\mathbf{h}_i^{(l)} + \mathbf{W}_{m2}^{(l)}\mathbf{h}_j^{(l)} + \mathbf{W}_{me}^{(l)}\mathbf{e}_{ij} + \mathbf{b}_m^{(l)}\right),$$
  $$\mathbf{h}_i^{(l+1)} = \text{LayerNorm}^{(l)}\!\left(\mathbf{h}_i^{(l)} + \mathbf{W}_{u}^{(l)}\left[\mathbf{h}_i^{(l)} \,\Vert\, \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{i \leftarrow j}^{(l)}\right] + \mathbf{b}_u^{(l)}\right).$$
  - Total parameters: ~`18,500` floats (~150 KB JSON, **< 0.20 ms** forward pass in Rust for 50 atoms!).
- **Zero-Initialized Bounded Residual Readout Heads** (every head uses `scale * tanh(W_out h + b_out)` with `W_out = 0, b_out = 0` at initialization, guaranteeing exact starting parity with the Stage-1 physical table and safe physical bounds even on extreme OOD molecules!):
  1. **Atom Head** ($\mathbf{h}_i^{(3)} \to 10$ bounded residuals):
     - $\Delta \chi_i \in [-0.35, +0.35]$ Eh
     - $\Delta \ln a_i \in [-0.12, +0.12]$
     - $\Delta \ln \eta_{\text{extra},i} \in [-0.45, +0.45]$
     - $\Delta \ln \alpha_i \in [-0.20, +0.20]$
     - $\Delta \ln K_{\text{rep},i} \in [-0.35, +0.35]$
     - $\Delta \ln C_{6,i} \in [-0.25, +0.25]$
     - $\Delta \ln c_{\text{CT},i} \in [-0.50, +0.50]$
     - $\Delta \mu_{\parallel,i} \in [-0.45, +0.45]\,e\cdot a_0$
     - $\Delta Q_{zz,i} \in [-1.50, +1.50]\,e\cdot a_0^2$
     - $\Delta c_{\sigma,i} \in [-0.60, +0.60]$ (for 1-coord halogens)
  2. **Bond Head** (permutation-symmetric $\mathbf{z}_{ij}^{\text{sym}} = \text{SiLU}(\mathbf{W}_{bs}(\mathbf{h}_i + \mathbf{h}_j) + \mathbf{W}_{be}\mathbf{e}_{ij} + \mathbf{b}_{bs})$ and exact antisymmetric $\mathbf{z}_{ij}^{\text{anti}} = \mathbf{h}_i - \mathbf{h}_j$):
     - $\Delta \ln k_b \in [-0.40, +0.40]$ (from $\mathbf{z}^{\text{sym}}$)
     - $\Delta \ln \sigma_b \in [-0.35, +0.35]$ (from $\mathbf{z}^{\text{sym}}$)
     - $\Delta \text{flux}_b \in [-0.35, +0.35]$ Eh/bohr (from $\mathbf{w}_{\text{flux}} \cdot \mathbf{z}^{\text{anti}}$ — identically 0 for symmetric bonds!)
  3. **Torsion Head** (exact $(i,j,k,l) \leftrightarrow (l,k,j,i)$ invariant feature for each priority torsion quad / rotatable bond: $\mathbf{z}_{ijkl} = \text{SiLU}(\mathbf{W}_{tc}(\mathbf{h}_j + \mathbf{h}_k) + \mathbf{W}_{te}(\mathbf{h}_i + \mathbf{h}_l) + \mathbf{W}_{tp}(\mathbf{h}_j \odot \mathbf{h}_k) + \mathbf{W}_{tb}\mathbf{e}_{jk} + \mathbf{b}_t)$):
     - $\Delta V_1, \Delta V_2, \Delta V_3, \Delta V_4 \in [-0.012, +0.012]$ Eh (`~7.5 kcal/mol` max adjustment), distributed by the exact same priority/all-share rules!

### 3.2 Serialization & Parameter-File Schema (`format_version = 2`, `typing_version = "shellff-typing-3"`)

- Atom-type rows gain 3 optional physical columns with zero defaults for v1/v2 compatibility:
  `mu_par` (permanent axial/lone-pair dipole, $e\cdot a_0$), `q_zz` (traceless quadrupole, $e\cdot a_0^2$), `sigma_c` ($\sigma$-hole CT softness amplitude).
- `globals` gains 3 optional keys: `intra_hb_amp`, `hb_soft_k2`, `hb_ion_amp`.
- Optional top-level `"neural_param"` JSON object stores the 2D-Graph MPNN architecture & weights (`version: 1`, `hidden_dim: 32`, `n_layers: 3`, layer matrices/biases, readout scales/weights). When omitted, `gnn` is inactive (pure Stage-1 physical table).

---

## 4. Stage 3 — Large-System Fast Scaling ($N \ge 256$–$3000+$ Atoms)

Current bottleneck at 3000 atoms: `ssqe::build_pairs` allocates `4.5M` `Pair` + `MatPair` structs (`~650 MB` RAM) and runs `exp` / `slater_pair` / `thole` across every pair; `pairwise::pair_terms` loops all `4.5M` pairs computing `sqrt`, `exp`, and `tang_toennies`.

**Exact Acceleration Architecture (Zero Approximation Loss, `< 1e-10 Eh` vs Brute Force):**
1. **3D Spatial Cell-List for Short-Range Interactions** ($r < r_{\text{sr}} = 12.0$ Å $= 22.68$ bohr, where $e^{-a_{\min} r} < 10^{-14}$ and $e^{-x_{\text{thole}}} < 10^{-16}$):
   - Builds an $O(N)$ spatial hash/grid with cell edge $r_{\text{sr}} / 2$ (or $r_{\text{sr}}$).
   - **Short-range pair list** (only ~`60–120 N` pairs instead of $N^2/2$!) stores ALL pairs within $r_{\text{sr}}$ for:
     - Slater core penetration & shielded-vs-bare Coulomb correction $\Delta J_{ij} = J_{ij} - 1/r$,
     - Thole damping correction $\Delta t_3 = (\lambda_3 - 1)/r^3$, $\Delta t_5 = 3(\lambda_5 - 1)/r^5$,
     - Exchange repulsion $K_i K_j S(B r)$, Tang-Toennies damping correction $(f_n^{\text{TT}} - 1) C_n / r^n$,
     - Intermolecular CT & $\sigma$-hole CT edges (`r < r_off`), 3-body H-bond donor softening (`r < r_off`).
2. **Memory-Free Block-Tiled Rayon Far-Field Kernel** ($N \ge 256$):
   - Eliminates the `650 MB` `Pair` / `MatPair` heap allocation completely!
   - Uses cache-blocked (`64 x 64`) SoA (`x[], y[], z[], q[], mux[], muy[], muz[]`) Rayon-parallel tiled loops for bare `1/r`, `1/r^3`, `3/r^5` (`coul`/`dipole` matvec & force) and bare `C6/r^6 + C8/r^8` dispersion, plus the $O(N)$ short-range correction list!
   - Auto-vectorizes cleanly with AVX2/FMA in Rust (`f64` SoA arrays, zero branching inside inner loop!) -> projected **3x–6x speedup** and **>20x RAM reduction** at 900–3000 atoms with **< 1e-12 Eh** exactness!

---

## 5. Benchmark-Disjoint Dataset Expansion (`2026.12.20-orbmol-v6`)

Parent dataset: `2026.12.17-orbmol-v5` (309 species, 92,160 OrbMol v2 frames).  
Add a clean, strictly benchmark-disjoint expansion shard (~4,500–6,000 frames, ~4 min GPU labeling on RTX 3080 with `OrbMol v2` float64) targeting the exact blind spots identified in Section 0:

1. **Halogen-bond $\sigma$-hole dimers (~1,400 frames):**
   - Donors/$\sigma$-hole acceptors: `FCl`, `FBr`, `FI`, `Cl2`, `Br2`, `I2`, `CH3Cl`, `CH3Br`, `CH3I`, `CF3Cl`, `CF3Br`, `CF3I`, `C6H5Cl`, `C6H5Br`, `C6H5I` paired with diverse Lewis bases (`H2O`, `NH3`, `HCN`, `Me2O`, `CH2O`, `Me3N`, `acetonitrile`, `Cl-`, `Br-`) — axial distance scans (`0.80..2.0 r_eq`) + off-axis angle scans (`0, 30, 60, 90 deg` to uniquely identify $Q_{zz}$ vs isotropic charge and $\cos^4\psi$ $\sigma$-hole CT!).
   - Explicitly excludes exact `HAL59` benchmark geometries.
2. **Flexible Intramolecular 1–5+ Conformer & Conjugated Torsion Ensembles (~1,800 frames):**
   - Synthetic flexible templates (distinct from GMTKN55/Wiggle150/TorsionNet500):
     - Short peptide-model / diamide / N-acetyl-glycine-methylamide / beta-alanine-amide conformers (intramolecular 1–5+ `N-H...O=C` H-bonds & dipole-dipole foldings),
     - Polyol / hydroxy-ether / 1,3-propanediol / 2-methoxyethanol / 1,2,3-propanetriol conformers,
     - Conjugated biaryl & heteroaryl torsion scans (`2-phenylfuran`, `2-phenylthiophene`, `2-phenylpyridine`, `2,2'-bipyridine`, `N-methylbenzamide`, `methyl benzoate`, `anisole`, `styrene`, `vinyl acetate`, `2-fluoropropene` — teaching the 2D-Graph MPNN conjugation-dependent `V2` & substituent-dependent `V1/V3/V4`!).
3. **Strong Neutral & Ionic H-Bond Clusters (`0.85..2.0 r_eq`) (~1,400 frames):**
   - Anionic strong H-bonds: `F-...HF`, `F-...H2O`, `Cl-...HCl`, `OH-...H2O`, `HCOO-...HCOOH`, `CH3O-...CH3OH` radial scans (`0.85..2.0 r_eq`) + donor `D-H` stretch scans.
   - Cationic strong H-bonds: `H3O+...H2O`, `NH4+...NH3`, `CH3NH3+...H2O`, `H3O+(H2O)3`, `H2O` trimer/tetramer/hexamer clusters.
   - Long-range `1.5..2.0 r_eq` ion-molecule frames across polar solvents (`DMSO`, `acetonitrile`, `formamide`, `water`, `acetone`, `pyridine`, `pyrrole`, `PhCl`, `PhBr`) to pin down exact permanent dipoles $\mu_\parallel$ and quadrupoles $Q_{zz}$!

---

## 6. Two-Stage Differentiable Training Protocol (RTX 3080)

1. **Stage A (Stage-1 Physics Fit — L-BFGS-B on RTX 3080):**
   - Start from `2026.12.5` base + zero-initialized new physics columns (`mu_par`, `q_zz`, `sigma_c`, `intra_hb_amp`, `hb_soft_k2`, `hb_ion_amp`).
   - Same clean single-stage joint objective (`inter_energy`, `inter_forces`, `charges`, `dipole`, `intra_energy`, `intra_forces`, `vib_forces`, `vib_dipole`, `vib_charges`) with physical priors (including `alpha` anchor on `2026.12.3` + `v6` rotor box + `M2+` pinning + physical bounds on `mu_par`, `q_zz`, `sigma_c`).
   - Output: Stage-1 checkpoint `cand_v7_stage1.json` (verifies pure physics gain before MPNN!).
2. **Stage B (Stage-2 `NA-ShellFF` End-to-End 2D-Graph-MPNN Joint Fit — JAX GPU):**
   - Attach the zero-initialized 3-layer 2D-Graph MPNN (`gnn`) directly inside `jaxmodel.py` (graph message passing runs once per molecule graph per batch, gradients flow end-to-end through the linear `(q, mu)` solve and Morse/angle/torsion/multipole Hamiltonian!).
   - Optimize MPNN weights + fine-tune table parameters with L2 weight decay on MPNN weights (`lambda_gnn` tuned on the held-out 34+ species split so holdout MAE strictly improves with zero overfitting!).
   - Gate against `2026.12.5` on holdout split, stamp immutable `2026.12.6.json` + report + changelog.

---

## 7. Verification & Acceptance Gates

| Gate | Requirement |
|---|---|
| **3-Way Exact Numerical Parity** | `Rust microsolv-core` == `Rust msp-core` == `Python NumPy` == `JAX x64` to `< 1e-10 Eh` energy, `< 1e-9 Eh/bohr` force, `< 1e-10 e` charge, `< 1e-10 e*A` dipole. |
| **Finite-Difference Gradients** | Every new term (1–4/1–5+ core pen, 1–5+ Thole pol, $\mu_\parallel$ + torque, 1/2/3-coord $Q_{zz}$ + torque, $\sigma$-hole CT + angular grad, GNN-parameterized model) matches central FD to `< 1e-6 eV/A`. |
| **Conformer Single-PES Invariance** | `single_pes_gap == 0.0` (exact) on Wiggle150 / multi-conformer test; exact permutation invariance of atom ordering. |
| **Cell-List vs Brute-Force Parity** | Large-system Stage-3 fast path matches brute-force `ssqe`/`pairwise` to `< 1e-10 Eh` energy and `< 1e-9 Eh/bohr` force on 300- and 900-atom water clusters. |
| **Backward Compatibility** | All 51 existing Rust `shellff` unit tests + all existing `pytest` suites pass; `2026.12.5.json` results unchanged. |
| **Benchmark Gains (`2026.12.6` vs `2026.12.5`)** | Substantially lower MAE across `PCONF21`, `SCONF`, `Amino20x4`, `MCONF`, `HAL59`, `S66_HB`, `WATER27`, `AHB21`, `IHB100`, `TorsionNet500`, `BHROT27`, and `CCCBDB dipole`, while preserving ~0.3 ms speed at 33–61 atoms and accelerating 900–3000 atoms. |

---

## 8. Post-Review Additions Completed Before Release (`v8` Data + Speed/Memory + Variational 3D PBC)

1. **Neutral Organic Expansion (`openconf` + Modal `OrbMol v2`) & Accurate DFT Response Supervision (ORCA 6.1.1 `wB97M-V/def2-TZVPD`)**:
   - Dataset `2026.12.20-orbmol-v8` (`554` species: `520` train + exact `34` holdout, `102,066` frames, `102,535` labels):
     - `245` benchmark-disjoint neutral organic species with `openconf` conformer ensembles + 30° torsion scans + neutral/ionic clusters & $\sigma$-hole scans (`5,836` frames labeled in float64 via `mlip-linker` Modal `OrbMol v2`).
     - All `469 / 469` neutral training monomers (`0` holdout species, zero leakage) labeled with **ORCA 6.1.1 `wB97M-V/def2-TZVPD`** static dipoles and analytical CPHF $3\times 3$ polarizability tensors (`4,221` tensor components) via `orca-submit-api`.
   - Upgraded Stage-2 MPNN to 3-layer $d=32$ (`22,704` weights; `25,688` total parameters) with unlocked `d_log_alpha`, relaxed `ALPHA_BOX = 0.45`, pure ORCA DFT static dipole supervision (`dipole_teachers = ("orca_wb97mv",)`), Pauli-wall-preserving `d_log_a = d_log_rep_k = 0`, and balanced loss weights (`polarizability=3.20`, `dipole=2.40`, `intra_energy=2.15`, `inter_energy=2.00`, `charges=1.60`).
   - Final verified benchmark results: **`WTMAD-2(16) = 23.11`** (beats `GFN-FF 27.22` by 4.11 points), **`WATER27 = 15.05`** (beats `OpenFF 16.88` & `MMFF94 17.04`), **`S66 = 0.96`** (`Disp 0.42`), **`TorsionNet500 = 1.56`** (median `1.21`, `r = 0.819`), **`Wiggle150 = 8.15`** (`shared 7.02`), **`CCCBDB Dipole = 0.133 D`** (MSE `-0.032 D`, DMSO `3.29 D`, H₂O `1.76 D`), **`CCCBDB Polarizability = 0.380 Å³`** (MSE `-0.239 Å³`, beats `2026.12.5`'s `0.496 Å³`), **`IR196 (>400 cm⁻¹) = 21.13 cm⁻¹`** (`0` imaginary & `0` negative modes), all 11/11 release gates PASSED (`holdout.charge_mae = 0.0244 e`, `holdout.inter_E = 0.917 kcal/mol`, `holdout.intra_E = 1.478 kcal/mol`, `train.dipole = 0.0301 e·Å`) and all 80/80 `pytest` tests PASSED.
2. **Small- & Full-Range CPU Speed + Memory Optimization**:
   - Fused `overlap_and_tt68(x)` kernel, precomputed `sqrt_a` & `x > 44.0` short-range cutoff, pre-cached `CachedFragment` with stack-resident zero-alloc tiny monopole solver (`2 <= m <= 4`) + O(1) monatomic fast path + per-fragment PCG warm starts + skipped redundant `isolated.gradient` when `intra.is_some()`, compact `MatPair`/`Pair` layouts, inline `LocalAtomFrame.nb: [_; 6]` + flat CSR adjacency, sparse `O(E*n)` `solve_dense` & `q_formal` matvec, and zero-alloc `fast_large.rs` with per-pair short-range filter.
   - Final verified Rayon speed (`fair_benchmark/speed_bench.py`): `33 at: 0.12 ms`, `61 at: 0.46 ms` (NVE MD `0.54 ms/step`), `300 at: 6.19 ms` (warm `3.6 ms`), `900 at: 37.69 ms` (warm `22.6 ms`), `1,800 at: 124.2 ms` (warm `65.0 ms`), `3,000 at: 228.7 ms` (warm `123.9 ms`), `3,002`-at macromolecule `97.2 ms`; peak RSS delta `+2.8 MB` (33 at) to `+109 MB` (3,000 at).
3. **Exact Variational 3D Periodic Boundary Conditions (`pbc.rs`)**:
   - Arbitrary triclinic cells (`Cell` with exact reciprocal lattice, perpendicular widths, and multi-image bounds), exact tin-foil 3D Ewald summation for charges `q`, induced dipoles `mu_ind`, permanent dipoles `mu_perm`, and traceless quadrupoles `Q` with Slater core penetration, AMOEBA-Thole damping, and exact smooth-Ewald subtraction on `pol_w == 0` (1-2/1-3/1-4) pairs.
   - Multi-image exchange-repulsion, smooth-cutoff C6+C8 dispersion, intermolecular SQE charge-transfer, directional $\sigma$-hole CT, and 3-body H-bond donor softening; BFS minimum-image covalent fragment unwrapping (`unwrap_fragments`, `detect_fragments_pbc`).
   - Exact analytical forces (`< 1.2e-8 eV/Å` vs FD) and symmetric virial / Voigt-6 stress tensor (`< 1.2e-11 eV/Å³` vs ASE `calculate_numerical_stress`), exposed across `microsolv-core`, `msp-core`, `microsolv.shellff.ShellffModel.eval(pos, cell=...)`, `ShellffEngine.setup/compute(..., cell=...)`, and `make_ase_calculator()` (`ShellffASECalculator`).
