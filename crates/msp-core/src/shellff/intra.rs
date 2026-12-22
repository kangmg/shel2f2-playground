//! Intramolecular force field: Morse bonds, cosine-harmonic angles, Fourier torsions,
//! out-of-plane terms, 1-4 / 1-5+ exchange repulsion and dispersion, and the bookkeeping of
//! the intramolecular electrostatics (see the crate README, "Intramolecular terms").
//!
//! The topology and every parameter are fixed once from the reference geometry and the
//! bond list; nothing is re-derived from an evaluated frame, so the energy is a smooth
//! function of the coordinates with an exact analytic gradient.
//!
//! PROVISIONAL / UNFITTED: equilibrium bond lengths and angles are those of the reference
//! geometry, force constants and torsion barriers follow generic UFF-style rules (element,
//! hybridisation, bond order from the reference bond length). [`IntraParams`] exposes every
//! term so that a fitted per-molecule library entry can replace the generic values
//! (`set_bond`, `set_angle`, `set_torsion`). Keep the rules identical to
//! `services/microsolv/microsolv/shellff.py`.

use super::graphref::RefGeom;
use super::kernels::{erf_coulomb, slater_slater};
use super::pairwise::pair_energy;
use super::params::{
    CoulombKernel, ShellOptions, ShellSystem, ShellffError, ANGLE_FLUX_WIDTH, CHARGE_FLUX_WIDTH,
};
use super::provisional::covalent_radius;
use super::topology::{neighbour_lists, pairs_within};
use super::units::ANGSTROM_TO_BOHR;

/// 1 kcal/mol in hartree.
pub const KCAL_PER_MOL: f64 = 1.0 / 627.509_474;
/// UFF bond force constant `k = 664.12 Z*_i Z*_j / r0^3` (kcal/mol/A^2, r0 in A).
pub const BOND_K_PREFACTOR: f64 = 664.12;
/// Morse well depth of a single bond (hartree, ~100 kcal/mol), multiplied by the Pauling
/// bond order (1 to 3) estimated from the reference bond length; with `k` it fixes the
/// width.
pub const MORSE_DE: f64 = 0.16;
/// Angle force constant for two heavy end atoms (hartree/rad^2, ~100 kcal/mol/rad^2); each
/// hydrogen end atom scales it by [`ANGLE_H_FACTOR`].
pub const ANGLE_K: f64 = 0.16;
pub const ANGLE_H_FACTOR: f64 = 0.82;
/// Reference angles above this use the linear form `k (1 + cos theta)` (radians).
pub const LINEAR_ANGLE: f64 = 170.0 * std::f64::consts::PI / 180.0;
/// Torsion about an sp2-sp3 bond: `V` (kcal/mol), periodicity 6.
pub const TORSION_SP2_SP3: f64 = 1.0;
/// Torsion about an sp2-sp2 bond: `V = TORSION_SP2_SP2 (1 + 4.18 ln BO)` kcal/mol, n = 2.
pub const TORSION_SP2_SP2: f64 = 5.0;
/// Torsion about a bond between two sp3 chalcogens (O-O, S-S): n = 2, minimum at 90 deg.
pub const TORSION_CHALCOGEN: f64 = 2.0;
/// Pauling bond-order length scale (A): `BO = exp((r_single - r) / 0.3)`.
pub const BOND_ORDER_LENGTH: f64 = 0.3;
/// Out-of-plane force constants (hartree) for sp2 centres; the larger one applies to
/// carbonyl-like carbons (a one-coordinate O, S or N neighbour).
pub const IMPROPER_K: f64 = 0.02;
pub const IMPROPER_K_CARBONYL: f64 = 0.08;
/// Saturation scale `s0` of the decoupled improper wagging term `1/2 wag_k s0^2 tanh^2(s/s0)`.
pub const WAG_S0: f64 = 0.35;
/// Pseudo-Huber anharmonic damping gamma (dimensionless) of large angle deformations in `shellff-typing-2`.
pub const ANGLE_ANHARM_GAMMA: f64 = 0.45;
/// Pseudo-Huber anharmonic damping gamma (bohr^-2) of Urey-Bradley 1-3 springs in `shellff-typing-2`.
pub const UB_ANHARM_GAMMA: f64 = 0.35;
/// Amplitude (hartree) of the `1-5+` dimensionless Slater-overlap intramolecular H-bond well in `shellff-typing-2`.
pub const INTRA_HB_AMP: f64 = 0.0135;
/// Universal dimensionless Slater-overlap equilibrium `x0 = sqrt(a_i a_j) r_hb` of intramolecular H-bonds.
pub const INTRA_HB_X0: f64 = 8.05;
/// Dimensionless Slater-overlap Gaussian width of intramolecular H-bonds.
pub const INTRA_HB_SIGMA: f64 = 1.55;
/// Intermolecular 3-body H-bond donor `n_B -> sigma*_{D-H}` antibonding curvature softening `k_2` (hartree/bohr^2).
pub const INTER_HB_SOFT_K2: f64 = 2.55;
/// Saturation width `W_s` (bohr) of donor bond stretch `tanh((r_DH - r0) / W_s)` in 3-body H-bond softening.
pub const INTER_HB_SOFT_WS: f64 = 0.25;
/// Anionic Stark donor-softening amplitude for formally negative H-bond acceptors (`F-, Cl-, Br-, I-, Oco2-`).
pub const INTER_HB_ION_AMP: f64 = 0.145;
/// Characteristic screening range `R_ion` (bohr) of anionic H-bond Stark donor softening.
pub const INTER_HB_R_ION: f64 = 5.10;
/// Smooth soft-cap scale on `c_H * c_B` in 3-body H-bond donor softening.
pub const INTER_HB_CC_CAP: f64 = 0.65;

/// UFF effective charge `Z*` of the bond force-constant rule (Rappe et al. 1992, `Z = 1..=86`).
fn uff_charge(z: i32) -> f64 {
    match z {
        1 => 0.712,
        2 => 0.098,
        3 => 1.026,
        4 => 1.565,
        5 => 1.755,
        6 => 1.912,
        7 => 2.544,
        8 => 2.300,
        9 => 1.735,
        10 => 0.194,
        11 => 1.081,
        12 => 1.787,
        13 => 1.792,
        14 => 2.323,
        15 => 2.863,
        16 => 2.703,
        17 => 2.348,
        18 => 0.300,
        19 => 1.165,
        20 => 2.141,
        21 => 2.595,
        22 => 2.659,
        23 => 2.679,
        24 => 2.463,
        25..=28 => 2.430,
        29 => 1.756,
        30 => 1.308,
        31 => 1.821,
        32 => 2.789,
        33 => 2.864,
        34 => 2.764,
        35 => 2.519,
        36 => 0.452,
        37 => 1.592,
        38 => 2.449,
        39 => 3.257,
        40 => 3.667,
        41 => 3.618,
        42 | 44 => 3.400,
        43 => 3.424,
        45 => 3.508,
        46 => 3.210,
        47 => 1.956,
        48 => 1.650,
        49 => 2.070,
        50 => 2.961,
        51 => 2.704,
        52 => 2.882,
        53 => 2.650,
        54 => 0.556,
        55 => 1.573,
        56 => 2.727,
        57..=71 => 3.300,
        72 => 3.921,
        73 => 4.075,
        74..=76 => 3.700,
        77 => 3.731,
        78 => 3.382,
        79 => 2.625,
        80 => 1.750,
        81 => 2.068,
        82 => 2.846,
        83 => 2.470,
        84 => 2.330,
        85 => 2.240,
        86 => 0.583,
        _ => 2.0,
    }
}

/// sp3 torsion barrier `V_i` (kcal/mol) in the UFF form: the bond barrier is
/// `sqrt(V_j V_k)`. Carbon is the UFF value; N, O and S are set so that the rule gives the
/// experimental methyl-rotor barriers of CH3NH2 (2.0), CH3OH (1.1) and CH3SH (1.3 kcal/mol),
/// which UFF's own values (0.450, 0.018, 0.484) underestimate several-fold.
fn sp3_barrier(z: i32) -> f64 {
    match z {
        6 => 2.119,
        7 => 1.8,
        8 => 0.5,
        14 => 1.0,
        15 => 1.0,
        16 => 0.76,
        32 => 0.70,
        33 => 0.80,
        34 => 0.65,
        50 => 0.50,
        51 => 0.60,
        52 => 0.55,
        82 => 0.40,
        83 => 0.45,
        84 => 0.40,
        _ => 0.0,
    }
}

/// Hybridisation class used by the angle, torsion and out-of-plane rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hybridisation {
    /// Terminal atom or monatomic ion: never the centre of a torsion.
    Terminal,
    Sp,
    Sp2,
    Sp3,
}

/// Hybridisation from element and coordination number. Three-coordinate N and two-coordinate
/// O / S / Se next to a pi centre (amide, aniline, nitro, ester, phenol, enol) count as sp2
/// because their lone pair conjugates.
pub fn hybridisation(z: &[i32], neighbours: &[Vec<usize>]) -> Vec<Hybridisation> {
    use Hybridisation::{Sp, Sp2, Sp3, Terminal};
    let n = z.len();
    let base: Vec<Hybridisation> = (0..n)
        .map(|i| {
            let c = neighbours[i].len();
            match (z[i], c) {
                (_, 0) => Terminal,
                (6, 1 | 2) | (7, 1) => Sp,
                (5 | 6 | 13 | 31 | 49 | 81, 3) | (7, 2) | (8 | 16 | 34, 1) => Sp2,
                (5 | 6 | 7 | 8 | 14 | 15 | 16 | 34, _) => Sp3,
                (17 | 35 | 53 | 85, 2..) => Sp3,
                (_, 2..) => Sp3,
                _ => Terminal,
            }
        })
        .collect();
    let pi_centre = |j: usize| matches!((z[j], base[j]), (6 | 7, Sp | Sp2) | (8 | 16 | 34, Sp2));
    (0..n)
        .map(|i| {
            let c = neighbours[i].len();
            let conjugating = matches!((z[i], c), (7, 3) | (8 | 16 | 34, 2));
            if conjugating && neighbours[i].iter().any(|&j| pi_centre(j)) {
                Sp2
            } else {
                base[i]
            }
        })
        .collect()
}

/// Morse bond `de (1 - exp(-beta (r - r0)))^2` with `beta = sqrt(k / (2 de))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondTerm {
    pub i: usize,
    pub j: usize,
    /// Equilibrium length (bohr).
    pub r0: f64,
    /// Harmonic force constant at the minimum (hartree/bohr^2).
    pub k: f64,
    /// Well depth (hartree).
    pub de: f64,
}

/// Angle `i - j - k` (centre `j`): `k_theta / (2 sin^2 theta0) (cos theta - cos theta0)^2`,
/// or `k_theta (1 + cos theta)` for linear reference angles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleTerm {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    /// Equilibrium angle (rad).
    pub theta0: f64,
    /// Force constant (hartree/rad^2).
    pub k_theta: f64,
    pub linear: bool,
}

/// Torsion `i - j - k - l`: `v/2 (1 + sign cos(n phi))`. `sign = +1` puts the maximum at
/// `phi = 0` (staggered minimum for n = 3), `sign = -1` the minimum (planar for n = 2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorsionTerm {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub l: usize,
    pub n: u32,
    /// Barrier contribution of this term (hartree).
    pub v: f64,
    pub sign: f64,
}

/// Out-of-plane term of a three-coordinate sp2 centre: `k/2 s^2 + wag_k/2 s0^2 tanh^2(s/s0)`
/// with `s = (u_a x u_b) . u_c` and `u` the unit vectors from the centre to its neighbours
/// (`s = 0` when the centre is planar). Smooth for every geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImproperTerm {
    pub centre: usize,
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub k: f64,
    pub wag_k: f64,
}

/// Harmonic Urey-Bradley 1-3 spring `1/2 k_ub (r_ik - r0)^2` associated with an angle `i-j-k`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UreyBradleyTerm {
    pub i: usize,
    pub k: usize,
    pub r0: f64,
    pub k_ub: f64,
}

/// Symmetric Class-II valence stretch-bend coupling `k_sb ((r_ij - r_ij0) + (r_kj - r_kj0)) (-(cos - cos0) / sin0)`
/// on a non-linear angle `i-j-k`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StretchBendTerm {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub r_ij0: f64,
    pub r_kj0: f64,
    pub theta0: f64,
    pub k_sb: f64,
}

/// Reference-charge covalent charge-flux counter-term `-p0 * flux * W * tanh((r - r0) / W)`
/// cancelling the first-order charge-flux force at `r = r0` in the isolated-fragment reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluxExclusion {
    pub i: usize,
    pub j: usize,
    pub r0: f64,
    pub flux: f64,
    pub p0: f64,
}

/// Reference-charge angle charge-flux counter-term `-p0_sum * flux * W_af * tanh(-(cos - cos0) / (W_af * sin0))`
/// cancelling the first-order angle charge-flux force at `theta = theta0` in the isolated-fragment reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleFluxExclusion {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub theta0: f64,
    pub flux: f64,
    pub p0_sum: f64,
}

/// Atom pair with a weight: non-bonded pairs carry the exchange-repulsion/dispersion scale,
/// electrostatic exclusions the weight of the reference-charge counter-term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightedPair {
    pub i: usize,
    pub j: usize,
    pub weight: f64,
}

/// Options of the provisional intramolecular model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntraOptions {
    /// Scale of exchange repulsion and dispersion for 1-4 pairs (1-5+ pairs use 1).
    pub scale14_nb: f64,
    /// Scale of the reference-charge Coulomb interaction of 1-4 pairs (1-2 and 1-3 pairs are
    /// excluded, 1-5+ pairs are complete).
    pub scale14_es: f64,
}

impl Default for IntraOptions {
    fn default() -> Self {
        Self {
            scale14_nb: 0.5,
            scale14_es: 0.5,
        }
    }
}

/// Intramolecular energies (hartree).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IntraEnergies {
    pub bond: f64,
    pub angle: f64,
    pub torsion: f64,
    pub improper: f64,
    pub exchange_repulsion: f64,
    pub dispersion: f64,
    /// Intramolecular electrostatics: isolated-fragment charge functional minus the
    /// reference-charge Coulomb energy of the excluded pairs, relative to the reference
    /// geometry. Filled in by `ShellffModel`; [`IntraParams::evaluate`] returns only the
    /// exclusion part.
    pub electrostatic: f64,
}

impl IntraEnergies {
    pub fn total(&self) -> f64 {
        self.bond
            + self.angle
            + self.torsion
            + self.improper
            + self.exchange_repulsion
            + self.dispersion
            + self.electrostatic
    }
}

/// All intramolecular terms of a system (atomic units).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IntraParams {
    pub bonds: Vec<BondTerm>,
    pub angles: Vec<AngleTerm>,
    pub urey_bradley: Vec<UreyBradleyTerm>,
    pub stretch_bend: Vec<StretchBendTerm>,
    pub torsions: Vec<TorsionTerm>,
    pub impropers: Vec<ImproperTerm>,
    /// 1-4 (scaled) and 1-5+ pairs inside fragments.
    pub nb_pairs: Vec<WeightedPair>,
    /// 1-5+ topological pairs inside fragments eligible for donor-acceptor H-bond stabilization.
    pub hb_pairs: Vec<(usize, usize)>,
    /// 1-2, 1-3 and (if scaled) 1-4 pairs whose reference-charge Coulomb energy
    /// `weight q0_i q0_j J_ij(r)` is removed from the intramolecular electrostatics.
    pub es_exclusions: Vec<WeightedPair>,
    /// Reference-charge covalent charge-flux counter-terms `-p0 * Delta_b(r)`.
    pub cf_exclusions: Vec<FluxExclusion>,
    /// Reference-charge angle charge-flux counter-terms `-p0_sum * Delta_a(theta)`.
    pub af_exclusions: Vec<AngleFluxExclusion>,
    /// Reference (isolated-molecule) charges q0 used by the exclusion term.
    pub q_ref: Vec<f64>,
    /// Intramolecular electrostatic energy at the reference geometry (hartree), subtracted
    /// so that the term vanishes there.
    pub es_offset: f64,
    /// Pseudo-Huber anharmonic damping gamma for angle bending (`0.0` = pure cosine-harmonic).
    pub angle_anharm: f64,
    /// Pseudo-Huber anharmonic damping gamma for Urey-Bradley 1-3 springs (`0.0` = pure harmonic).
    pub ub_anharm: f64,
    /// Amplitude (hartree) of `1-5+` intramolecular H-bond stabilization (`0.0` = off).
    pub intra_hb_amp: f64,
    /// Polar-hydrogen covalent donor bonds `(donor_heavy, h_polar, r0_bohr)` eligible for 3-body H-bond softening.
    pub donor_bonds: Vec<(usize, usize, f64)>,
    /// Curvature amplitude `k_2` (hartree/bohr^2) of 3-body intermolecular H-bond donor softening (`0.0` = off).
    pub inter_hb_soft_k2: f64,
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn axpy(grad: &mut [V3], i: usize, scale: f64, v: V3) {
    for k in 0..3 {
        grad[i][k] += scale * v[k];
    }
}

/// Dihedral angle `phi` of `i - j - k - l` in (-pi, pi] and `d phi / d r` of the four atoms;
/// `None` if three consecutive atoms are collinear (the angle is undefined there).
pub fn dihedral(pos: &[V3], i: usize, j: usize, k: usize, l: usize) -> Option<(f64, [V3; 4])> {
    let b1 = sub(pos[j], pos[i]);
    let b2 = sub(pos[k], pos[j]);
    let b3 = sub(pos[l], pos[k]);
    let m = cross(b1, b2);
    let n = cross(b2, b3);
    let (m2, n2, b22) = (dot(m, m), dot(n, n), dot(b2, b2));
    let tiny = 1.0e-18 * b22 * b22;
    if m2 <= tiny * dot(b1, b1).max(1.0) || n2 <= tiny * dot(b3, b3).max(1.0) {
        return None;
    }
    let b2n = b22.sqrt();
    let phi = (b2n * dot(b1, n)).atan2(dot(m, n));
    let gi = m.map(|x| -b2n / m2 * x);
    let gl = n.map(|x| b2n / n2 * x);
    let (s1, s3) = (dot(b1, b2) / b22, dot(b3, b2) / b22);
    let mut gj = [0.0; 3];
    let mut gk = [0.0; 3];
    for x in 0..3 {
        gj[x] = -(1.0 + s1) * gi[x] + s3 * gl[x];
        gk[x] = s1 * gi[x] - (1.0 + s3) * gl[x];
    }
    Some((phi, [gi, gj, gk, gl]))
}

impl IntraParams {
    /// Bonded terms, intramolecular exchange repulsion/dispersion and the exclusion part of
    /// the electrostatics (returned in `electrostatic`) at `pos` (bohr); `dE/dR` is added to
    /// `grad`.
    pub fn evaluate(
        &self,
        sys: &ShellSystem,
        pos: &[V3],
        opts: &ShellOptions,
        grad: &mut [V3],
    ) -> IntraEnergies {
        let mut out = IntraEnergies::default();
        for b in &self.bonds {
            let d = sub(pos[b.i], pos[b.j]);
            let r = dot(d, d).sqrt();
            let beta = (b.k / (2.0 * b.de)).sqrt();
            let e = (-beta * (r - b.r0)).exp();
            out.bond += b.de * (1.0 - e) * (1.0 - e);
            let radial = 2.0 * b.de * beta * e * (1.0 - e) / r;
            axpy(grad, b.i, radial, d);
            axpy(grad, b.j, -radial, d);
        }
        for a in &self.angles {
            let (u, v) = (sub(pos[a.i], pos[a.j]), sub(pos[a.k], pos[a.j]));
            let (ru, rv) = (dot(u, u).sqrt(), dot(v, v).sqrt());
            let c = dot(u, v) / (ru * rv);
            let de_dc = if a.linear {
                if self.angle_anharm > 0.0 {
                    let w = (2.0 * (1.0 + c)).max(0.0);
                    let sw = (1.0 + self.angle_anharm * w).sqrt();
                    out.angle += (a.k_theta / self.angle_anharm) * (sw - 1.0);
                    a.k_theta / sw
                } else {
                    out.angle += a.k_theta * (1.0 + c);
                    a.k_theta
                }
            } else {
                let (s0, c0) = a.theta0.sin_cos();
                if self.angle_anharm > 0.0 {
                    let dc = c - c0;
                    let u2 = (dc * dc) / (s0 * s0);
                    let su = (1.0 + self.angle_anharm * u2).sqrt();
                    out.angle += (a.k_theta / self.angle_anharm) * (su - 1.0);
                    (a.k_theta / (s0 * s0)) * dc / su
                } else {
                    let kc = a.k_theta / (s0 * s0);
                    out.angle += 0.5 * kc * (c - c0) * (c - c0);
                    kc * (c - c0)
                }
            };
            for x in 0..3 {
                let gi = de_dc * (v[x] / (ru * rv) - c * u[x] / (ru * ru));
                let gk = de_dc * (u[x] / (ru * rv) - c * v[x] / (rv * rv));
                grad[a.i][x] += gi;
                grad[a.k][x] += gk;
                grad[a.j][x] -= gi + gk;
            }
        }
        for ub in &self.urey_bradley {
            let d = sub(pos[ub.i], pos[ub.k]);
            let r = dot(d, d).sqrt();
            let dr = r - ub.r0;
            let radial = if self.ub_anharm > 0.0 {
                let sub_s = (1.0 + self.ub_anharm * dr * dr).sqrt();
                out.angle += (ub.k_ub / self.ub_anharm) * (sub_s - 1.0);
                ub.k_ub * dr / (sub_s * r)
            } else {
                out.angle += 0.5 * ub.k_ub * dr * dr;
                ub.k_ub * dr / r
            };
            axpy(grad, ub.i, radial, d);
            axpy(grad, ub.k, -radial, d);
        }
        for sb in &self.stretch_bend {
            let (u, v) = (sub(pos[sb.i], pos[sb.j]), sub(pos[sb.k], pos[sb.j]));
            let (ru, rv) = (dot(u, u).sqrt(), dot(v, v).sqrt());
            let c = dot(u, v) / (ru * rv);
            let (s0, c0) = sb.theta0.sin_cos();
            let sr = (ru - sb.r_ij0) + (rv - sb.r_kj0);
            let dth = -(c - c0) / s0;
            out.angle += sb.k_sb * sr * dth;
            let g_rad = sb.k_sb * dth;
            let de_dc = -sb.k_sb * sr / s0;
            for x in 0..3 {
                let gi = g_rad * u[x] / ru + de_dc * (v[x] / (ru * rv) - c * u[x] / (ru * ru));
                let gk = g_rad * v[x] / rv + de_dc * (u[x] / (ru * rv) - c * v[x] / (rv * rv));
                grad[sb.i][x] += gi;
                grad[sb.k][x] += gk;
                grad[sb.j][x] -= gi + gk;
            }
        }
        for t in &self.torsions {
            let Some((phi, dphi)) = dihedral(pos, t.i, t.j, t.k, t.l) else {
                continue;
            };
            let nf = f64::from(t.n);
            out.torsion += 0.5 * t.v * (1.0 + t.sign * (nf * phi).cos());
            let de_dphi = -0.5 * t.v * t.sign * nf * (nf * phi).sin();
            for (atom, g) in [t.i, t.j, t.k, t.l].into_iter().zip(dphi) {
                axpy(grad, atom, de_dphi, g);
            }
        }
        for t in &self.impropers {
            let d = [t.a, t.b, t.c].map(|x| sub(pos[x], pos[t.centre]));
            let len = d.map(|v| dot(v, v).sqrt());
            let u = [0, 1, 2].map(|x| d[x].map(|c| c / len[x]));
            let s = dot(cross(u[0], u[1]), u[2]);
            let tw = (s / WAG_S0).tanh();
            out.improper += 0.5 * t.k * s * s + 0.5 * t.wag_k * WAG_S0 * WAG_S0 * tw * tw;
            let de_ds = t.k * s + t.wag_k * WAG_S0 * tw * (1.0 - tw * tw);
            let ds_du = [cross(u[1], u[2]), cross(u[2], u[0]), cross(u[0], u[1])];
            for (x, atom) in [t.a, t.b, t.c].into_iter().enumerate() {
                // d s / d r = (1 - u u^T) (d s / d u) / |d|
                let along = dot(ds_du[x], u[x]);
                let mut g = [0.0; 3];
                for c in 0..3 {
                    g[c] = de_ds * (ds_du[x][c] - along * u[x][c]) / len[x];
                }
                axpy(grad, atom, 1.0, g);
                axpy(grad, t.centre, -1.0, g);
            }
        }
        for p in &self.nb_pairs {
            let d = sub(pos[p.i], pos[p.j]);
            let r = dot(d, d).sqrt();
            let (e_xr, e_disp, radial) = pair_energy(sys, opts, p.i, p.j, r);
            out.exchange_repulsion += p.weight * e_xr;
            out.dispersion += p.weight * e_disp;
            axpy(grad, p.i, p.weight * radial / r, d);
            axpy(grad, p.j, -p.weight * radial / r, d);
        }
        if self.intra_hb_amp > 0.0 {
            for &(i, j) in &self.hb_pairs {
                if sys.ct_class[i] * sys.ct_class[j] != -1 {
                    continue;
                }
                let amp = self.intra_hb_amp * sys.ct_c[i] * sys.ct_c[j];
                if amp == 0.0 {
                    continue;
                }
                let d = sub(pos[i], pos[j]);
                let r = dot(d, d).sqrt();
                let width = (sys.slater_a[i] * sys.slater_a[j]).sqrt();
                let x = width * r;
                let dx = (x - INTRA_HB_X0) / INTRA_HB_SIGMA;
                let e_hb = -amp * (-0.5 * dx * dx).exp();
                let de_dr = -e_hb * dx / INTRA_HB_SIGMA * width;
                out.dispersion += e_hb;
                axpy(grad, i, de_dr / r, d);
                axpy(grad, j, -de_dr / r, d);
            }
        }
        for p in &self.es_exclusions {
            let d = sub(pos[p.i], pos[p.j]);
            let r = dot(d, d).sqrt();
            let (coul, dcoul) = match opts.kernel {
                CoulombKernel::Slater => slater_slater(sys.slater_a[p.i], sys.slater_a[p.j], r),
                CoulombKernel::Erf => erf_coulomb(sys.slater_a[p.i], sys.slater_a[p.j], r),
            };
            let qq = -p.weight * self.q_ref[p.i] * self.q_ref[p.j];
            out.electrostatic += qq * coul;
            axpy(grad, p.i, qq * dcoul / r, d);
            axpy(grad, p.j, -qq * dcoul / r, d);
        }
        for c in &self.cf_exclusions {
            let d = sub(pos[c.i], pos[c.j]);
            let r = dot(d, d).sqrt();
            let t = ((r - c.r0) / CHARGE_FLUX_WIDTH).tanh();
            out.electrostatic -= c.p0 * c.flux * CHARGE_FLUX_WIDTH * t;
            let radial = -c.p0 * c.flux * (1.0 - t * t) / r;
            axpy(grad, c.i, radial, d);
            axpy(grad, c.j, -radial, d);
        }
        for af in &self.af_exclusions {
            let (u, v) = (sub(pos[af.i], pos[af.j]), sub(pos[af.k], pos[af.j]));
            let (ru, rv) = (dot(u, u).sqrt(), dot(v, v).sqrt());
            let c = (dot(u, v) / (ru * rv)).clamp(-1.0, 1.0);
            let (s0, c0) = af.theta0.sin_cos();
            let x = -(c - c0) / (ANGLE_FLUX_WIDTH * s0);
            let t = x.tanh();
            out.electrostatic -= af.p0_sum * af.flux * ANGLE_FLUX_WIDTH * t;
            let de_dc = af.p0_sum * (af.flux / s0) * (1.0 - t * t);
            for ax in 0..3 {
                let gi = de_dc * (v[ax] / (ru * rv) - c * u[ax] / (ru * ru));
                let gk = de_dc * (u[ax] / (ru * rv) - c * v[ax] / (rv * rv));
                grad[af.i][ax] += gi;
                grad[af.k][ax] += gk;
                grad[af.j][ax] -= gi + gk;
            }
        }
        out
    }

    /// Exclusion part of the intramolecular electrostatics (the `electrostatic` term of
    /// [`IntraParams::evaluate`]) at the reference `geom`: virtual distances, `r0` and `theta0`
    /// for fragments with a graph reference, the reference positions otherwise.
    pub fn reference_exclusion_energy(
        &self,
        sys: &ShellSystem,
        opts: &ShellOptions,
        geom: &RefGeom,
    ) -> f64 {
        let mut e = 0.0;
        for p in &self.es_exclusions {
            let r = geom.pair_distance(p.i, p.j);
            let coul = match opts.kernel {
                CoulombKernel::Slater => slater_slater(sys.slater_a[p.i], sys.slater_a[p.j], r).0,
                CoulombKernel::Erf => erf_coulomb(sys.slater_a[p.i], sys.slater_a[p.j], r).0,
            };
            e -= p.weight * self.q_ref[p.i] * self.q_ref[p.j] * coul;
        }
        for c in &self.cf_exclusions {
            let t = ((geom.bond_length(c.i, c.j) - c.r0) / CHARGE_FLUX_WIDTH).tanh();
            e -= c.p0 * c.flux * CHARGE_FLUX_WIDTH * t;
        }
        for af in &self.af_exclusions {
            let c = geom.angle(af.i, af.j, af.k).cos();
            let (s0, c0) = af.theta0.sin_cos();
            let t = (-(c - c0) / (ANGLE_FLUX_WIDTH * s0)).tanh();
            e -= af.p0_sum * af.flux * ANGLE_FLUX_WIDTH * t;
        }
        e
    }

    fn missing(kind: &str, atoms: &[usize]) -> ShellffError {
        ShellffError::InvalidInput(format!(
            "no {kind} term on atoms {atoms:?} in this topology"
        ))
    }

    /// Replace the parameters of the bond `i - j` (atomic units; `None` keeps a value).
    pub fn set_bond(
        &mut self,
        i: usize,
        j: usize,
        r0: Option<f64>,
        k: Option<f64>,
        de: Option<f64>,
    ) -> Result<(), ShellffError> {
        let term = self
            .bonds
            .iter_mut()
            .find(|b| (b.i, b.j) == (i, j) || (b.i, b.j) == (j, i))
            .ok_or_else(|| Self::missing("bond", &[i, j]))?;
        let (r0, k, de) = (
            r0.unwrap_or(term.r0),
            k.unwrap_or(term.k),
            de.unwrap_or(term.de),
        );
        if !(r0 > 0.0 && k > 0.0 && de > 0.0 && (r0 + k + de).is_finite()) {
            return Err(ShellffError::InvalidInput(
                "bond r0, k and de must be finite and > 0".into(),
            ));
        }
        (term.r0, term.k, term.de) = (r0, k, de);
        Ok(())
    }

    /// Replace the parameters of the angle `i - j - k` (rad, hartree/rad^2).
    pub fn set_angle(
        &mut self,
        i: usize,
        j: usize,
        k: usize,
        theta0: Option<f64>,
        k_theta: Option<f64>,
    ) -> Result<(), ShellffError> {
        let term = self
            .angles
            .iter_mut()
            .find(|a| a.j == j && ((a.i, a.k) == (i, k) || (a.i, a.k) == (k, i)))
            .ok_or_else(|| Self::missing("angle", &[i, j, k]))?;
        let (theta0, k_theta) = (
            theta0.unwrap_or(term.theta0),
            k_theta.unwrap_or(term.k_theta),
        );
        if !(theta0 > 0.0
            && theta0 <= std::f64::consts::PI
            && k_theta >= 0.0
            && k_theta.is_finite())
        {
            return Err(ShellffError::InvalidInput(
                "angle theta0 must lie in (0, pi] and k_theta must be finite and >= 0".into(),
            ));
        }
        term.theta0 = theta0;
        term.k_theta = k_theta;
        term.linear = theta0 > LINEAR_ANGLE;
        Ok(())
    }

    /// Replace every torsion term on `i - j - k - l` by the Fourier series `terms`
    /// (`(n, v, sign)`, `v` in hartree).
    pub fn set_torsion(
        &mut self,
        i: usize,
        j: usize,
        k: usize,
        l: usize,
        terms: &[(u32, f64, f64)],
    ) -> Result<(), ShellffError> {
        let same = |t: &TorsionTerm| {
            (t.i, t.j, t.k, t.l) == (i, j, k, l) || (t.i, t.j, t.k, t.l) == (l, k, j, i)
        };
        if !self.torsions.iter().any(same) {
            return Err(Self::missing("torsion", &[i, j, k, l]));
        }
        if terms
            .iter()
            .any(|&(n, v, sign)| n == 0 || n > 12 || !v.is_finite() || sign.abs() != 1.0)
        {
            return Err(ShellffError::InvalidInput(
                "torsion terms need 1 <= n <= 12, finite v and sign = +-1".into(),
            ));
        }
        self.torsions.retain(|t| !same(t));
        self.torsions
            .extend(terms.iter().map(|&(n, v, sign)| TorsionTerm {
                i,
                j,
                k,
                l,
                n,
                v,
                sign,
            }));
        Ok(())
    }
}

/// Build the PROVISIONAL intramolecular model from elements, the reference geometry,
/// the bond list and the reference charges. `es_offset` is left at zero; `ShellffModel`
/// fills it in.
pub fn provisional_intra(
    z: &[i32],
    geom: &RefGeom,
    bonds: &[(usize, usize)],
    q_ref: &[f64],
    iopts: &IntraOptions,
) -> Result<IntraParams, ShellffError> {
    let n = z.len();
    if !(0.0..=1.0).contains(&iopts.scale14_nb) || !(0.0..=1.0).contains(&iopts.scale14_es) {
        return Err(ShellffError::InvalidInput(
            "1-4 scale factors must lie in [0, 1]".into(),
        ));
    }
    let neighbours = neighbour_lists(n, bonds);
    let hyb = hybridisation(z, &neighbours);
    let dist = |i: usize, j: usize| geom.bond_length(i, j);
    let mut out = IntraParams {
        q_ref: q_ref.to_vec(),
        ..IntraParams::default()
    };

    let kcal_per_a2 = KCAL_PER_MOL / (ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR);
    let bond_order = |i: usize, j: usize| -> Result<f64, ShellffError> {
        let single = covalent_radius(z[i])? + covalent_radius(z[j])?;
        Ok(
            ((single - dist(i, j) / ANGSTROM_TO_BOHR) / BOND_ORDER_LENGTH)
                .exp()
                .clamp(1.0, 3.0),
        )
    };
    for i in 0..n {
        for &j in neighbours[i].iter().filter(|&&j| j > i) {
            let r0 = dist(i, j);
            let r0_ang = r0 / ANGSTROM_TO_BOHR;
            out.bonds.push(BondTerm {
                i,
                j,
                r0,
                k: BOND_K_PREFACTOR * uff_charge(z[i]) * uff_charge(z[j]) / r0_ang.powi(3)
                    * kcal_per_a2,
                de: MORSE_DE * bond_order(i, j)?,
            });
        }
    }

    let end_factor = |a: usize| if z[a] == 1 { ANGLE_H_FACTOR } else { 1.0 };
    for (j, nb) in neighbours.iter().enumerate() {
        for (x, &i) in nb.iter().enumerate() {
            for &k in &nb[x + 1..] {
                let theta0 = geom.angle(i, j, k);
                out.angles.push(AngleTerm {
                    i,
                    j,
                    k,
                    theta0,
                    k_theta: ANGLE_K * end_factor(i) * end_factor(k),
                    linear: theta0 > LINEAR_ANGLE,
                });
            }
        }
    }

    use Hybridisation::{Sp2, Sp3};
    for j in 0..n {
        for &k in neighbours[j].iter().filter(|&&k| k > j) {
            if !matches!(hyb[j], Sp2 | Sp3) || !matches!(hyb[k], Sp2 | Sp3) {
                continue;
            }
            let quads: Vec<(usize, usize)> = neighbours[j]
                .iter()
                .filter(|&&i| i != k)
                .flat_map(|&i| {
                    neighbours[k]
                        .iter()
                        .filter(move |&&l| l != j && l != i)
                        .map(move |&l| (i, l))
                })
                .filter(|&(i, l)| {
                    geom.angle(i, j, k) <= LINEAR_ANGLE && geom.angle(j, k, l) <= LINEAR_ANGLE
                })
                .collect();
            if quads.is_empty() {
                continue;
            }
            let chalcogen = |a: usize| matches!(z[a], 8 | 16 | 34);
            let (periodicity, barrier, sign) = match (hyb[j], hyb[k]) {
                (Sp3, Sp3) if chalcogen(j) && chalcogen(k) => (2, TORSION_CHALCOGEN, 1.0),
                (Sp3, Sp3) => (3, (sp3_barrier(z[j]) * sp3_barrier(z[k])).sqrt(), 1.0),
                (Sp2, Sp2) => {
                    let order = bond_order(j, k)?;
                    (2, TORSION_SP2_SP2 * (1.0 + 4.18 * order.ln()), -1.0)
                }
                _ => (6, TORSION_SP2_SP3, -1.0),
            };
            let v = barrier * KCAL_PER_MOL / quads.len() as f64;
            for (i, l) in quads {
                out.torsions.push(TorsionTerm {
                    i,
                    j,
                    k,
                    l,
                    n: periodicity,
                    v,
                    sign,
                });
            }
        }
    }

    for c in 0..n {
        let nb = &neighbours[c];
        if hyb[c] != Sp2 || nb.len() != 3 || !matches!(z[c], 5..=7) {
            continue;
        }
        let carbonyl = z[c] == 6
            && nb
                .iter()
                .any(|&x| neighbours[x].len() == 1 && matches!(z[x], 7 | 8 | 16 | 34));
        out.impropers.push(ImproperTerm {
            centre: c,
            a: nb[0],
            b: nb[1],
            c: nb[2],
            k: if carbonyl {
                IMPROPER_K_CARBONYL
            } else {
                IMPROPER_K
            },
            wag_k: 0.0,
        });
    }

    // Pair classes inside fragments: 1-2 / 1-3 excluded, 1-4 scaled, 1-5+ complete. Every
    // fragment is bond-connected, so atoms of one fragment share a connected component.
    let component = super::topology::connected_components(n, bonds);
    let near = pairs_within(&neighbours, 3);
    let mut members: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    for (i, &c) in component.iter().enumerate() {
        members.entry(c).or_default().push(i);
    }
    for i in 0..n {
        let close = &near[i];
        let mut cursor = 0;
        for &j in members[&component[i]].iter().filter(|&&j| j > i) {
            while cursor < close.len() && close[cursor].0 < j {
                cursor += 1;
            }
            let depth = match close.get(cursor) {
                Some(&(a, d)) if a == j => d,
                _ => 4,
            };
            let (nb_weight, es_weight) = match depth {
                1 | 2 => (0.0, 1.0),
                3 => (iopts.scale14_nb, 1.0 - iopts.scale14_es),
                _ => (1.0, 0.0),
            };
            if nb_weight != 0.0 {
                out.nb_pairs.push(WeightedPair {
                    i,
                    j,
                    weight: nb_weight,
                });
            }
            if depth >= 4 {
                out.hb_pairs.push((i, j));
            }
            if es_weight != 0.0 {
                out.es_exclusions.push(WeightedPair {
                    i,
                    j,
                    weight: es_weight,
                });
            }
        }
    }
    Ok(out)
}
