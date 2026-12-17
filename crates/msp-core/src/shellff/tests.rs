//! Unit tests of the shellff kernels. Reference numbers tagged "prototype" were produced by
//! the verified NumPy prototype of the design (atomic units); numbers tagged "NumPy
//! reference" come from `services/microsolv/microsolv/shellff.py` with the same provisional
//! table and are asserted there as well.

use super::kernels::{
    erf, overlap, slater_point, slater_slater, switch, tang_toennies, EQUAL_EXPONENT_REL_TOL,
};
use super::linalg::{lu_solve, pcg};
use super::params::{Bond, CoulombKernel, ShellOptions, ShellSystem, ShellffError, Solver};
use super::reference::invert_chi;
use super::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE, HARTREE_TO_EV};
use super::{decompose, interaction, ssqe, ShellffModel};

const WATERS_BOHR: [[f64; 3]; 9] = [
    [
        0.011879784172757969,
        -0.012482100567584455,
        0.060511170667237386,
    ],
    [1.4403404330671872, -0.05061342043122309, 1.1413228251707113],
    [-1.3072186608843868, 0.08948618190805324, 1.0406637010846065],
    [0.44735283676282617, 0.319054323191708, -5.570787328506111],
    [1.7776630760922032, 0.35727240876597033, -4.585256546864276],
    [-0.9327002086061218, 0.3265202040017686, -4.497421057000909],
    [4.9521813729409985, 1.7992567496385663, 2.2555265840266587],
    [6.472828818433396, 1.637901724540715, 3.408041281757929],
    [3.568224675807227, 1.7096363869189342, 3.3045778958745613],
];
const CATION_POS: [f64; 3] = [-3.6775700629512658, 2.413395139479528, 3.04436722326806];
const ANION_POS: [f64; 3] = [0.6688000236880054, -4.956536746560976, 3.6112850606557907];

const HB_DIMER_ANG: [[f64; 3]; 6] = [
    [0.0, 0.0, 0.0],
    [0.9572, 0.0, 0.0],
    [-0.23998720840903423, 0.0, 0.9266272064859951],
    [2.91, 0.0, 0.0],
    [3.866105676347209, 0.0, 0.04575779339791599],
    [2.62599086034071, 0.0, 0.9140955358112138],
];
/// Water with one O-H along +x; the ion sits on the x axis (anions) or below O (cation).
const WATER_X_ANG: [[f64; 3]; 3] = [
    [0.0, 0.0, 0.0],
    [0.9572, 0.0, 0.0],
    [-0.23998720840903423, 0.0, 0.9266272064859951],
];
const WATER_C2V_ANG: [[f64; 3]; 3] = [
    [0.0, 0.0, 0.0],
    [0.7569503272636612, 0.0, 0.585882276618295],
    [-0.7569503272636612, 0.0, 0.585882276618295],
];

/// (z_val, slater_a, eta_extra, alpha, ct_class) of the prototype's illustrative types.
const OW: [f64; 5] = [6.0, 2.40, 0.25, 5.6, -1.0];
const HW: [f64; 5] = [1.0, 2.00, 0.30, 2.6, 1.0];
const NA: [f64; 5] = [1.0, 3.20, 0.60, 0.9, 1.0];
const F: [f64; 5] = [8.0, 1.90, 0.20, 9.0, -1.0];
const CL: [f64; 5] = [8.0, 1.55, 0.15, 27.0, -1.0];

/// Three waters plus one monatomic ion with the prototype parameters: sigma_b = 1.5,
/// c = 0.56, gap = 30 eV (prototype eV constant), chi inverted for q0 = (-0.8, 0.4, 0.4).
fn prototype_cluster(
    ion: [f64; 5],
    ion_charge: f64,
    ion_pos: [f64; 3],
    opts: &ShellOptions,
) -> (ShellSystem, Vec<[f64; 3]>) {
    let mut types = Vec::new();
    for _ in 0..3 {
        types.extend([OW, HW, HW]);
    }
    types.push(ion);
    let gap = 30.0 / 27.211386;
    let mut sys = ShellSystem {
        z_val: types.iter().map(|t| t[0]).collect(),
        frag: vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3],
        q_formal: [vec![0.0; 9], vec![ion_charge]].concat(),
        eta: types.iter().map(|t| 5.0 / 16.0 * t[1] + t[2]).collect(),
        slater_a: types.iter().map(|t| t[1]).collect(),
        alpha: types.iter().map(|t| t[3]).collect(),
        ct_class: types.iter().map(|t| t[4] as i8).collect(),
        ct_c: vec![0.56; 10],
        ct_delta: types.iter().map(|t| 0.5 * gap * t[4]).collect(),
        rep_k: vec![0.0; 10],
        c6: vec![0.0; 10],
        sqrt_q: vec![0.0; 10],
        bonds: (0..3)
            .flat_map(|w| [(3 * w, 3 * w + 1), (3 * w, 3 * w + 2)])
            .map(|(i, j)| Bond {
                i,
                j,
                sigma: 1.5,
                flux: 0.0,
                r0: 0.0,
            })
            .collect(),
        ..ShellSystem::default()
    };
    let mut pos = WATERS_BOHR.to_vec();
    pos.push(ion_pos);
    let mut q0 = [-0.8, 0.4, 0.4].repeat(3);
    q0.push(ion_charge);
    invert_chi(&mut sys, &pos, &q0, opts).unwrap();
    (sys, pos)
}

fn provisional_cluster(ion_z: i32, ion_charge: f64) -> (ShellffModel, Vec<[f64; 3]>) {
    let ion_pos = if ion_charge > 0.0 {
        CATION_POS
    } else {
        ANION_POS
    };
    let mut pos: Vec<[f64; 3]> = WATERS_BOHR.to_vec();
    pos.push(ion_pos);
    let pos_ang: Vec<[f64; 3]> = pos
        .iter()
        .map(|p| p.map(|x| x / ANGSTROM_TO_BOHR))
        .collect();
    let z = [8, 1, 1, 8, 1, 1, 8, 1, 1, ion_z];
    let frag = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3];
    let mut qf = vec![0.0; 9];
    qf.push(ion_charge);
    let model =
        ShellffModel::provisional(&z, &pos_ang, &frag, &qf, None, ShellOptions::default()).unwrap();
    (model, pos_ang)
}

fn to_bohr(pos_ang: &[[f64; 3]]) -> Vec<[f64; 3]> {
    pos_ang
        .iter()
        .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
        .collect()
}

fn max_abs_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| (0..3).map(move |k| (x[k] - y[k]).abs()))
        .fold(0.0, f64::max)
}

/// Five-point central difference of the interaction energy (atomic units).
fn fd_gradient(sys: &ShellSystem, pos: &[[f64; 3]], opts: &ShellOptions, h: f64) -> Vec<[f64; 3]> {
    let energy = |i: usize, k: usize, shift: f64| {
        let mut p = pos.to_vec();
        p[i][k] += shift;
        interaction(sys, &p, opts, None).unwrap().energy
    };
    (0..pos.len())
        .map(|i| {
            let mut g = [0.0; 3];
            for (k, gk) in g.iter_mut().enumerate() {
                *gk = (8.0 * (energy(i, k, h) - energy(i, k, -h))
                    - (energy(i, k, 2.0 * h) - energy(i, k, -2.0 * h)))
                    / (12.0 * h);
            }
            g
        })
        .collect()
}

// ------------------------------------------------------------------ kernels and linear algebra

#[test]
fn slater_coulomb_matches_quadrature_references() {
    // Closed forms verified against numerical quadrature in the design prototype.
    for (a, b, r, reference) in [
        (2.4, 2.0, 3.0, 0.32383362),
        (2.4, 2.4, 1.5, 0.54139651),
        (1.55, 2.0, 4.0, 0.24462756),
    ] {
        assert!((slater_slater(a, b, r).0 - reference).abs() < 5e-9);
        let swapped = slater_slater(b, a, r);
        assert!((slater_slater(a, b, r).0 - swapped.0).abs() < 1e-15);
        assert!((slater_slater(a, b, r).1 - swapped.1).abs() < 1e-15);
    }
}

#[test]
fn kernel_derivatives_match_finite_differences() {
    let h = 1e-5;
    let check = |f: &dyn Fn(f64) -> (f64, f64), x: f64| {
        let numeric = (f(x + h).0 - f(x - h).0) / (2.0 * h);
        assert!(
            (f(x).1 - numeric).abs() < 1e-9,
            "x={x}: {} vs {numeric}",
            f(x).1
        );
    };
    for r in [0.7, 1.9, 3.3, 6.5] {
        check(&|r| slater_point(2.1, r), r);
        check(&|r| slater_slater(2.4, 2.0, r), r);
        check(&|r| slater_slater(2.4, 2.4, r), r);
        check(&|r| super::kernels::erf_coulomb(2.4, 2.0, r), r);
        check(&overlap, r);
        check(&|r| switch(r, 1.5, 4.0), r);
        check(&|x| tang_toennies(6, x), r);
        check(&|x| tang_toennies(8, x), r);
    }
}

#[test]
fn slater_coulomb_is_stable_near_equal_exponents() {
    let (a, r) = (2.0, 3.0);
    let equal = slater_slater(a, a, r);
    // Inside the window the unequal-exponent form would lose all digits.
    for rel in [1e-12, 1e-9, 1e-6, 1e-4] {
        let near = slater_slater(a, a * (1.0 + rel), r);
        assert!(near.0.is_finite() && near.1.is_finite());
        assert!((near.0 - equal.0).abs() < 2.0 * rel * equal.0.abs() + 1e-15);
    }
    // Across the switch-over the second-order expansion and the general closed form join
    // without a step: the second difference over three points straddling the threshold
    // vanishes to the accuracy of both forms (~3e-10).
    let at = |scale: f64| slater_slater(a, a * (1.0 + scale * EQUAL_EXPONENT_REL_TOL), r);
    let (v1, v2, v3) = (at(0.997), at(0.999), at(1.001));
    assert!((v3.0 - 2.0 * v2.0 + v1.0).abs() < 5e-9 * equal.0);
    assert!((v3.1 - 2.0 * v2.1 + v1.1).abs() < 5e-8 * equal.1.abs());
    // inside the window: 50-digit reference of the general closed form at delta = 5e-3
    let inside = slater_slater(a, a * 1.005, r);
    assert!((inside.0 - 0.3199409301785498).abs() < 1e-10 * equal.0);
    assert!((inside.1 - (-0.0882892444230676)).abs() < 1e-9 * equal.1.abs());
}

#[test]
fn erf_switch_and_damping_special_values() {
    for (x, reference) in [
        (0.5, 0.5204998778130465),
        (1.0, 0.8427007929497149),
        (2.0, 0.9953222650189527),
        (3.5, 0.9999992569016276),
    ] {
        assert!((erf(x) - reference).abs() < 1e-15, "erf({x}) = {}", erf(x));
        assert!((erf(-x) + reference).abs() < 1e-15);
    }
    assert_eq!(erf(0.0), 0.0);
    assert_eq!(switch(1.0, 1.5, 4.0), (1.0, 0.0));
    assert_eq!(switch(4.0, 1.5, 4.0), (0.0, 0.0));
    assert!(switch(4.0 - 1e-9, 1.5, 4.0).0.abs() < 1e-24);
    // Both evaluation branches of the Tang-Toennies function meet at x = 2.
    for n in [6, 8] {
        let lo = tang_toennies(n, 2.0 - 1e-13).0;
        let hi = tang_toennies(n, 2.0).0;
        assert!((lo - hi).abs() < 1e-14);
        // f_n(x) ~ x^(n+1)/(n+1)! for small x.
        let small = tang_toennies(n, 1e-3).0;
        let factorial: f64 = (1..=n + 1).map(f64::from).product();
        assert!((small * factorial / 1e-3_f64.powi(n as i32 + 1) - 1.0).abs() < 2e-3);
    }
}

#[test]
fn lu_and_pcg_solve_the_same_spd_system() {
    let n = 6;
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] =
                1.0 / (1.0 + (i as f64 - j as f64).abs()) + if i == j { 2.0 } else { 0.0 };
        }
    }
    let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin() + 0.3).collect();
    let mut x_lu = b.clone();
    assert!(lu_solve(&mut a.clone(), n, &mut x_lu));
    let inv_diag: Vec<f64> = (0..n).map(|i| 1.0 / a[i * n + i]).collect();
    let mut x_cg = vec![0.0; n];
    let outcome = pcg(
        |x, out| {
            for i in 0..n {
                out[i] = (0..n).map(|j| a[i * n + j] * x[j]).sum();
            }
        },
        &inv_diag,
        &b,
        &mut x_cg,
        1e-13,
        100,
    );
    assert!(outcome.converged && outcome.iterations <= n + 1);
    for i in 0..n {
        assert!((x_lu[i] - x_cg[i]).abs() < 1e-12);
    }
    let mut singular = vec![1.0, 2.0, 2.0, 4.0];
    assert!(!lu_solve(&mut singular, 2, &mut [1.0, 1.0]));
}

// ------------------------------------------------------------------ prototype agreement

struct PrototypeCase {
    ion: [f64; 5],
    charge: f64,
    pos: [f64; 3],
    kernel: CoulombKernel,
    energy: f64,
    q: [f64; 10],
    ion_grad: [f64; 3],
    ion_mu: [f64; 3],
    o1_grad: [f64; 3],
    inter_edges: usize,
}

const PROTOTYPE_CASES: [PrototypeCase; 3] = [
    PrototypeCase {
        ion: NA,
        charge: 1.0,
        pos: CATION_POS,
        kernel: CoulombKernel::Slater,
        energy: -1.7724163660278593,
        q: [
            -0.7792217143271706,
            0.42922574143320325,
            0.3494421971082372,
            -0.796586427375036,
            0.4025144968698188,
            0.3932922750164447,
            -0.7976095820646559,
            0.42643145462988025,
            0.3725211882013042,
            0.9999903705079758,
        ],
        ion_grad: [
            0.0016163415746868852,
            -0.0023302874564695196,
            0.004090464719288743,
        ],
        ion_mu: [
            -0.0010265413192818433,
            0.0016870141930818148,
            -0.004041647483167201,
        ],
        o1_grad: [
            0.014783250219109027,
            -0.014900848498471893,
            -0.06059194652112149,
        ],
        inter_edges: 10,
    },
    PrototypeCase {
        ion: F,
        charge: -1.0,
        pos: ANION_POS,
        kernel: CoulombKernel::Slater,
        energy: -1.4088211579252974,
        q: [
            -0.8128307002048213,
            0.4112809987510983,
            0.4008116929424608,
            -0.8163840291425801,
            0.4070848124752107,
            0.4084105008692791,
            -0.7999186360234399,
            0.4015412541667279,
            0.399562140955249,
            -0.9995580347891844,
        ],
        ion_grad: [
            -0.0003764218284627478,
            -0.012305295637558035,
            0.0013787427237649478,
        ],
        ion_mu: [
            -0.005957259278581355,
            -0.06730828228886397,
            -0.013662372204841624,
        ],
        o1_grad: [
            0.00359197681102327,
            -0.017163571332300745,
            -0.03717714781851117,
        ],
        inter_edges: 12,
    },
    PrototypeCase {
        ion: CL,
        charge: -1.0,
        pos: ANION_POS,
        kernel: CoulombKernel::Erf,
        energy: -1.1432317687205908,
        q: [
            -0.8219860531101246,
            0.4193307194199671,
            0.40131278371285406,
            -0.8227524844031594,
            0.40995743889140707,
            0.41190449666959783,
            -0.8013362292150856,
            0.4006959523094554,
            0.40179604015035136,
            -0.9989226644252635,
        ],
        ion_grad: [
            -0.0007696279543881605,
            -0.00888911375088399,
            -0.0010192647962707102,
        ],
        ion_mu: [
            -0.019467570132218035,
            -0.20585703807123776,
            -0.040851941854295366,
        ],
        o1_grad: [
            0.017606042680133677,
            -0.02223531498876442,
            -0.11549738434581308,
        ],
        inter_edges: 12,
    },
];

#[test]
fn charge_functional_reproduces_numpy_prototype() {
    for solver in [Solver::Dense, Solver::Pcg] {
        for case in &PROTOTYPE_CASES {
            let opts = ShellOptions {
                kernel: case.kernel,
                solver,
                pcg_tol: 1e-14,
                ..ShellOptions::default()
            };
            let (sys, pos) = prototype_cluster(case.ion, case.charge, case.pos, &opts);
            // The prototype used eta = 5a/16 + extra with both kernels; for erf that is below
            // the Gaussian self-repulsion bound, which validation now rejects (the provisional
            // builder uses sqrt(2/pi) a + extra instead). The kernel itself is unchanged.
            assert_eq!(
                sys.validate(&opts).is_ok(),
                case.kernel == CoulombKernel::Slater
            );
            let sol = ssqe::solve(&sys, &pos, &opts, None).unwrap();
            let grad = ssqe::gradient(&sys, &sol);
            assert!(
                (sol.energy - case.energy).abs() < 1e-11,
                "{solver:?}: {}",
                sol.energy
            );
            for i in 0..10 {
                assert!((sol.q[i] - case.q[i]).abs() < 1e-11);
            }
            assert!(max_abs_diff(&[grad[9], grad[0]], &[case.ion_grad, case.o1_grad]) < 1e-11);
            assert!(max_abs_diff(&[sol.mu[9]], &[case.ion_mu]) < 1e-11);
            assert_eq!(
                sol.edges.iter().filter(|e| e.inter).count(),
                case.inter_edges
            );
            assert_eq!(sol.stats.dense, solver == Solver::Dense);
            assert_eq!(sol.stats.ct_sign_violations, 0);
        }
    }
}

// ------------------------------------------------------------------ gradients and invariance

#[test]
fn analytic_gradient_matches_finite_differences_on_ion_water_clusters() {
    for (ion_z, charge) in [(11, 1.0), (9, -1.0), (17, -1.0)] {
        let (model, pos_ang) = provisional_cluster(ion_z, charge);
        let pos = to_bohr(&pos_ang);
        for (kernel, dipoles, inter_ct) in [
            (CoulombKernel::Slater, true, true),
            (CoulombKernel::Slater, false, true),
            (CoulombKernel::Slater, true, false),
            (CoulombKernel::Erf, true, true),
        ] {
            let opts = ShellOptions {
                kernel,
                dipoles,
                inter_ct,
                ..model.options
            };
            // chi and v0 belong to the kernel they were inverted with.
            let sys = if kernel == CoulombKernel::Erf {
                let z = [8, 1, 1, 8, 1, 1, 8, 1, 1, ion_z];
                let mut qf = vec![0.0; 9];
                qf.push(charge);
                ShellffModel::provisional(&z, &pos_ang, &model.system.frag, &qf, None, opts)
                    .unwrap()
                    .system
            } else {
                model.system.clone()
            };
            let out = interaction(&sys, &pos, &opts, None).unwrap();
            let numeric = fd_gradient(&sys, &pos, &opts, 1e-3);
            let err = max_abs_diff(&out.gradient, &numeric);
            assert!(
                err < 2e-10,
                "Z={ion_z} {kernel:?} dip={dipoles} ct={inter_ct}: {err:e}"
            );
            let largest = out
                .gradient
                .iter()
                .flatten()
                .fold(0.0_f64, |m, g| m.max(g.abs()));
            assert!(largest > 1e-3, "gradient check must not be vacuous");
        }
    }
}

#[test]
fn energy_is_invariant_and_forces_are_balanced() {
    let (model, pos_ang) = provisional_cluster(17, -1.0);
    let base = model.eval(&pos_ang).unwrap();
    let mut net = [0.0; 3];
    let mut torque = [0.0; 3];
    for (p, f) in pos_ang.iter().zip(&base.forces) {
        for k in 0..3 {
            net[k] += f[k];
            torque[k] += p[(k + 1) % 3] * f[(k + 2) % 3] - p[(k + 2) % 3] * f[(k + 1) % 3];
        }
    }
    for k in 0..3 {
        assert!(net[k].abs() < 1e-10 && torque[k].abs() < 1e-10);
    }
    // Rotation about (1, 2, 3) by 0.7 rad (Rodrigues) followed by a translation.
    let norm = 14.0_f64.sqrt();
    let axis = [1.0 / norm, 2.0 / norm, 3.0 / norm];
    let (s, c) = 0.7_f64.sin_cos();
    let rotate = |v: [f64; 3]| {
        let dot = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
        let mut out = [0.0; 3];
        for k in 0..3 {
            let cross = axis[(k + 1) % 3] * v[(k + 2) % 3] - axis[(k + 2) % 3] * v[(k + 1) % 3];
            out[k] = v[k] * c + cross * s + axis[k] * dot * (1.0 - c);
        }
        out
    };
    let moved: Vec<[f64; 3]> = pos_ang
        .iter()
        .map(|&p| {
            let r = rotate(p);
            [r[0] + 3.1, r[1] - 1.7, r[2] + 0.4]
        })
        .collect();
    // chi and v0 are scalars fixed at the reference geometry, so the model can be reused.
    let other = model.eval(&moved).unwrap();
    assert!((other.energy_ev - base.energy_ev).abs() < 1e-11);
    let rotated: Vec<[f64; 3]> = base.forces.iter().map(|&f| rotate(f)).collect();
    assert!(max_abs_diff(&other.forces, &rotated) < 1e-10);
    for i in 0..pos_ang.len() {
        assert!((other.charges[i] - base.charges[i]).abs() < 1e-12);
    }
    assert!(
        max_abs_diff(
            &other.dipoles,
            &base.dipoles.iter().map(|&m| rotate(m)).collect::<Vec<_>>()
        ) < 1e-12
    );
}

#[test]
fn model_forces_match_finite_differences_in_ev_per_angstrom() {
    let (model, pos_ang) = provisional_cluster(11, 1.0);
    let out = model.eval(&pos_ang).unwrap();
    let h = 1e-4;
    for (i, k) in [(0, 2), (4, 0), (9, 1)] {
        let mut plus = pos_ang.clone();
        let mut minus = pos_ang.clone();
        plus[i][k] += h;
        minus[i][k] -= h;
        let numeric = -(model.eval(&plus).unwrap().energy_ev
            - model.eval(&minus).unwrap().energy_ev)
            / (2.0 * h);
        assert!((out.forces[i][k] - numeric).abs() < 1e-6);
    }
}

// ------------------------------------------------------------------ separation limit and switching

fn anion_water(ion_z: i32) -> ShellffModel {
    let mut pos = WATER_X_ANG.to_vec();
    pos.push([2.6, 0.0, 0.0]);
    ShellffModel::provisional(
        &[8, 1, 1, ion_z],
        &pos,
        &[0, 0, 0, 1],
        &[0.0, 0.0, 0.0, -1.0],
        None,
        ShellOptions::default(),
    )
    .unwrap()
}

#[test]
fn fragment_charges_are_exact_integers_beyond_r_off() {
    let model = anion_water(9);
    for h_bond in [4.6, 30.0] {
        let mut pos = WATER_X_ANG.to_vec();
        pos.push([0.9572 + h_bond, 0.0, 0.0]);
        let out = interaction(&model.system, &to_bohr(&pos), &model.options, None).unwrap();
        let q = &out.solution.q;
        assert_eq!(out.solution.edges.iter().filter(|e| e.inter).count(), 0);
        assert!((q[0] + q[1] + q[2]).abs() < 1e-14);
        assert!((q[3] + 1.0).abs() < 1e-14);
    }
    // Inside the switch the anion has donated a finite amount of charge.
    let mut pos = WATER_X_ANG.to_vec();
    pos.push([0.9572 + 1.8, 0.0, 0.0]);
    let q = model.eval(&pos).unwrap().charges;
    assert!(q[3] > -1.0 + 1e-3 && (q.iter().sum::<f64>() + 1.0).abs() < 1e-13);
    // Three fragments far apart: the interaction energy is pure long-range physics and
    // every fragment keeps its formal charge.
    let (cluster, _) = provisional_cluster(11, 1.0);
    let mut far = Vec::new();
    for (i, p) in WATERS_BOHR.iter().enumerate() {
        far.push([p[0] + 40.0 * (i / 3) as f64, p[1], p[2]]);
    }
    far.push([0.0, 60.0, 0.0]);
    let sol = ssqe::solve(&cluster.system, &far, &cluster.options, None).unwrap();
    for w in 0..3 {
        assert!(sol.q[3 * w..3 * w + 3].iter().sum::<f64>().abs() < 1e-14);
    }
    assert!((sol.q[9] - 1.0).abs() < 1e-14);
}

#[test]
fn energy_and_forces_are_continuous_across_the_switch() {
    let model = anion_water(9);
    let opts = model.options;
    let eval = |x: f64| {
        // x: F...H distance (bohr) along the O-H axis, slightly off-axis to avoid symmetry.
        let mut pos = to_bohr(&WATER_X_ANG);
        pos.push([0.9572 * ANGSTROM_TO_BOHR + x, 0.2, 0.1]);
        interaction(&model.system, &pos, &opts, None).unwrap()
    };
    let offset = (0.2_f64 * 0.2 + 0.1 * 0.1).sqrt();
    for r_c in [opts.r_on, opts.r_off] {
        let x_c = (r_c * r_c - offset * offset).sqrt();
        let eps = 1e-6;
        let (lo, hi) = (eval(x_c - eps), eval(x_c + eps));
        let slope = 0.5 * (lo.gradient[3][0] + hi.gradient[3][0]);
        assert!((hi.energy - lo.energy - slope * 2.0 * eps).abs() < 1e-12);
        assert!(max_abs_diff(&lo.gradient, &hi.gradient) < 1e-6);
        // C2 switch: the force derivative is continuous as well. The one-sided difference
        // quotients sit h apart, so they differ by ~h E''' (relative ~1e-3) but by no jump.
        let h = 1e-3;
        let left = (lo.gradient[3][0] - eval(x_c - eps - h).gradient[3][0]) / h;
        let right = (eval(x_c + eps + h).gradient[3][0] - hi.gradient[3][0]) / h;
        assert!(
            (left - right).abs() < 2e-3 * left.abs().max(1e-3),
            "{left} vs {right}"
        );
    }
    // The line integral of the analytic force equals the energy difference across the
    // whole switching region (trapezoid rule on a fine grid).
    let (a, b, steps) = (4.0, 9.5, 2200);
    let dx = (b - a) / steps as f64;
    let mut integral = 0.0;
    for s in 0..=steps {
        let weight = if s == 0 || s == steps { 0.5 } else { 1.0 };
        integral += weight * eval(a + dx * s as f64).gradient[3][0] * dx;
    }
    assert!((integral - (eval(b).energy - eval(a).energy)).abs() < 1e-7);
}

// ------------------------------------------------------------------ charge-transfer direction

fn net_charge(charges: &[f64], atoms: std::ops::Range<usize>) -> f64 {
    charges[atoms].iter().sum()
}

#[test]
fn charge_transfer_direction_matches_reference_signs() {
    // Water dimer: the H-bond donating molecule gains electron density
    // (lone pair -> sigma*(O-H)); prototype value -2.936 me for these parameters.
    let q0 = [-0.8, 0.4, 0.4, -0.8, 0.4, 0.4];
    let dimer = ShellffModel::provisional(
        &[8, 1, 1, 8, 1, 1],
        &HB_DIMER_ANG,
        &[0, 0, 0, 1, 1, 1],
        &[0.0; 6],
        Some(&q0),
        ShellOptions::default(),
    )
    .unwrap();
    let out = dimer.eval(&HB_DIMER_ANG).unwrap();
    assert!((net_charge(&out.charges, 0..3) * 1e3 + 2.936).abs() < 2e-3);
    assert_eq!(out.stats.ct_sign_violations, 0);

    // Ions: anions donate to water, water donates to cations (NumPy reference values, me).
    for (ion_z, charge, ion_pos, water, reference_me) in [
        (9, -1.0, [2.5072, 0.0, 0.0], WATER_X_ANG, 13.863720893572795),
        (17, -1.0, [3.1572, 0.0, 0.0], WATER_X_ANG, 4.676509737195245),
        (
            11,
            1.0,
            [0.0, 0.0, -2.25],
            WATER_C2V_ANG,
            -0.11666666120246916,
        ),
    ] {
        let mut pos = water.to_vec();
        pos.push(ion_pos);
        let model = ShellffModel::provisional(
            &[8, 1, 1, ion_z],
            &pos,
            &[0, 0, 0, 1],
            &[0.0, 0.0, 0.0, charge],
            Some(&[-0.8, 0.4, 0.4, charge]),
            ShellOptions::default(),
        )
        .unwrap();
        let out = model.eval(&pos).unwrap();
        let transferred = (out.charges[3] - charge) * 1e3;
        assert!(
            transferred * -charge > 0.0,
            "Z={ion_z}: wrong CT direction {transferred}"
        );
        assert!(
            (transferred - reference_me).abs() < 1e-7,
            "Z={ion_z}: {transferred}"
        );
        assert_eq!(out.stats.ct_sign_violations, 0);

        let parts = decompose(&model.system, &to_bohr(&pos), &model.options).unwrap();
        let total = interaction(&model.system, &to_bohr(&pos), &model.options, None).unwrap();
        assert!(parts.ct < 0.0 && parts.pol < 0.0 && parts.elst < 0.0);
        assert!((parts.elst + parts.pol + parts.ct - total.charge_functional).abs() < 1e-13);
        assert!((parts.xr - total.exchange_repulsion).abs() < 1e-15 && parts.xr > 0.0);
        assert!((parts.disp - total.dispersion).abs() < 1e-15 && parts.disp < 0.0);
    }
}

#[test]
fn gap_below_floor_and_unbiased_edges_are_rejected_or_flagged() {
    let mut model = anion_water(17);
    for delta in &mut model.system.ct_delta {
        *delta *= 5.0 / 30.0; // 5 eV gap, below the 12 eV floor
    }
    let pos = to_bohr(&[
        WATER_X_ANG[0],
        WATER_X_ANG[1],
        WATER_X_ANG[2],
        [3.1572, 0.0, 0.0],
    ]);
    let err = interaction(&model.system, &pos, &model.options, None).unwrap_err();
    assert!(matches!(err, ShellffError::InvalidInput(_)));
    // Ablation mode: with a 5 eV gap the electrostatic drive wins on some edges and the
    // diagnostic reports them.
    let ablation = ShellOptions {
        min_ct_gap: f64::NEG_INFINITY,
        ..model.options
    };
    let out = interaction(&model.system, &pos, &ablation, None).unwrap();
    assert!(out.solution.stats.ct_sign_violations > 0);
}

// ------------------------------------------------------------------ solvers

/// `n_side^3` waters on a 3.1 A grid with alternating orientation, plus Na+ and Cl-.
fn salt_water_box(n_side: usize) -> (ShellffModel, Vec<[f64; 3]>) {
    let (mut z, mut pos, mut frag, mut qf) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut id = 0_u32;
    for a in 0..n_side {
        for b in 0..n_side {
            for c in 0..n_side {
                let o = [
                    3.1 * a as f64,
                    3.1 * b as f64 + 0.2 * c as f64,
                    3.1 * c as f64,
                ];
                let flip = if (a + b + c) % 2 == 0 { 1.0 } else { -1.0 };
                for (zi, p) in [8, 1, 1].into_iter().zip(WATER_C2V_ANG) {
                    z.push(zi);
                    pos.push([o[0] + flip * p[0], o[1] + 0.3 * p[2], o[2] + flip * p[2]]);
                    frag.push(id);
                    qf.push(0.0);
                }
                id += 1;
            }
        }
    }
    for (zi, charge, p) in [(11, 1.0, [-2.4, 0.8, 1.0]), (17, -1.0, [1.4, -2.9, 1.7])] {
        z.push(zi);
        pos.push(p);
        frag.push(id);
        qf.push(charge);
        id += 1;
    }
    let model =
        ShellffModel::provisional(&z, &pos, &frag, &qf, None, ShellOptions::default()).unwrap();
    (model, pos)
}

#[test]
fn pcg_and_dense_lu_agree() {
    let (model, pos_ang) = salt_water_box(2);
    let pos = to_bohr(&pos_ang);
    let dense_opts = ShellOptions {
        solver: Solver::Dense,
        ..model.options
    };
    let pcg_opts = ShellOptions {
        solver: Solver::Pcg,
        pcg_tol: 1e-13,
        ..model.options
    };
    let dense = interaction(&model.system, &pos, &dense_opts, None).unwrap();
    let iterative = interaction(&model.system, &pos, &pcg_opts, None).unwrap();
    assert!(dense.solution.stats.dense && !iterative.solution.stats.dense);
    assert!(iterative.solution.stats.pcg_iterations > 0);
    assert!((dense.energy - iterative.energy).abs() < 1e-12);
    assert!(max_abs_diff(&dense.gradient, &iterative.gradient) < 1e-10);
    assert!(max_abs_diff(&dense.solution.mu, &iterative.solution.mu) < 1e-10);
    for i in 0..pos.len() {
        assert!((dense.solution.q[i] - iterative.solution.q[i]).abs() < 1e-10);
    }
    // Total charge is conserved by construction on both paths.
    assert!(iterative.solution.q.iter().sum::<f64>().abs() < 1e-12);
}

#[test]
fn auto_solver_uses_warm_started_pcg_for_large_systems() {
    let (model, pos_ang) = salt_water_box(3); // 83 atoms -> 332 unknowns
    let pos = to_bohr(&pos_ang);
    let cold = interaction(&model.system, &pos, &model.options, None).unwrap();
    let stats = cold.solution.stats;
    assert!(!stats.dense && stats.pcg_iterations > 0 && stats.pcg_iterations < 200);
    let mut nudged = pos.clone();
    nudged[5][0] += 0.01;
    let warm = interaction(&model.system, &nudged, &model.options, Some(&cold.solution)).unwrap();
    let restart = interaction(&model.system, &nudged, &model.options, None).unwrap();
    assert!(warm.solution.stats.pcg_iterations < restart.solution.stats.pcg_iterations);
    assert!((warm.energy - restart.energy).abs() < 1e-10);
    let dense_opts = ShellOptions {
        solver: Solver::Dense,
        ..model.options
    };
    let dense = interaction(&model.system, &pos, &dense_opts, None).unwrap();
    assert!((dense.energy - cold.energy).abs() < 1e-10);
    assert!(max_abs_diff(&dense.gradient, &cold.gradient) < 1e-9);
}

// ------------------------------------------------------------------ provisional table and validation

#[test]
fn provisional_model_matches_numpy_reference() {
    // (ion Z, charge, energy eV, q_ion, F_x(ion) eV/A, mu_z(ion) e A) from shellff.py.
    for (ion_z, charge, energy, q_ion, force_x, mu_z) in [
        (
            11,
            1.0,
            0.24347059806149338,
            0.9999903508064527,
            -0.3906190889971754,
            -0.0020281041978154903,
        ),
        (
            17,
            -1.0,
            -0.8757804377928323,
            -0.9989135631232136,
            0.050394486982849034,
            -0.02118218834194516,
        ),
    ] {
        let (model, pos_ang) = provisional_cluster(ion_z, charge);
        let out = model.eval(&pos_ang).unwrap();
        assert!((out.energy_ev - energy).abs() < 1e-10, "{}", out.energy_ev);
        assert!((out.charges[9] - q_ion).abs() < 1e-11);
        assert!((out.forces[9][0] - force_x).abs() < 1e-9);
        assert!((out.dipoles[9][2] - mu_z).abs() < 1e-11);
    }
}

#[test]
fn provisional_typing_and_reference_charges() {
    // Methanol-like fragment + ammonium-like N are typed by connectivity.
    let z = [6, 1, 1, 1, 8, 1];
    let pos = [
        [0.0, 0.0, 0.0],
        [-0.5, 0.9, 0.3],
        [-0.5, -0.9, 0.3],
        [-0.4, 0.0, -1.0],
        [1.4, 0.0, 0.2],
        [1.7, 0.0, 1.1],
    ];
    let model =
        ShellffModel::provisional(&z, &pos, &[0; 6], &[0.0; 6], None, ShellOptions::default())
            .unwrap();
    let sys = &model.system;
    assert_eq!(sys.bonds.len(), 5);
    assert_eq!(sys.ct_class, vec![0, 0, 0, 0, -1, 1]);
    assert_eq!(sys.ct_c, vec![0.0, 0.0, 0.0, 0.0, 0.56, 0.56]);
    // The isolated molecule reproduces the reference charges exactly (chi inversion).
    let out = model.eval(&pos).unwrap();
    let q0 = super::provisional::provisional_reference_charges(
        &z,
        &[0.0; 6],
        &sys.bonds.iter().map(|b| (b.i, b.j)).collect::<Vec<_>>(),
    )
    .unwrap();
    for (q, reference) in out.charges.iter().zip(&q0) {
        assert!((q - reference).abs() < 1e-12);
    }
    assert!(q0[4] < -0.5 && q0[5] > 0.3 && q0.iter().sum::<f64>().abs() < 1e-14);
    // A single fragment has no interaction energy and feels no force.
    assert!(out.energy_ev.abs() < 1e-12 * HARTREE_TO_EV);
    assert!(out.forces.iter().flatten().all(|f| f.abs() < 1e-11));
}

#[test]
fn invalid_inputs_are_reported() {
    let opts = ShellOptions::default();
    let water = WATER_X_ANG;
    let unsupported =
        ShellffModel::provisional(&[8, 1, 79], &water, &[0; 3], &[0.0; 3], None, opts);
    assert_eq!(
        unsupported.unwrap_err(),
        ShellffError::UnsupportedElement(79)
    );
    let bad_ref = ShellffModel::provisional(
        &[8, 1, 1],
        &water,
        &[0; 3],
        &[0.0; 3],
        Some(&[-0.8, 0.4, 0.5]),
        opts,
    );
    assert!(matches!(
        bad_ref.unwrap_err(),
        ShellffError::InvalidInput(_)
    ));

    let model =
        ShellffModel::provisional(&[8, 1, 1], &water, &[0; 3], &[0.0; 3], None, opts).unwrap();
    let mut soft = model.system.clone();
    soft.eta[0] = 0.1; // below the Slater self-repulsion bound
    assert!(matches!(
        soft.validate(&opts),
        Err(ShellffError::InvalidInput(_))
    ));
    let mut split = model.system.clone();
    split.frag[1] = 7; // bond would join two fragments
    assert!(matches!(
        split.validate(&opts),
        Err(ShellffError::InvalidInput(_))
    ));
    let coincident = [water[0], water[1], water[1]];
    assert!(model.eval(&coincident).is_err());
    assert!(model.eval(&water[..2]).is_err());
    let small_gap = 5.0 * EV_TO_HARTREE;
    assert!(small_gap < opts.min_ct_gap);
}

#[test]
fn parameter_table_replaces_the_provisional_defaults() {
    use super::provisional::{ParameterTable, TypeParams, CT_AMPLITUDE, TYPE_NAMES};
    use super::IntraOptions;

    let z = [8, 1, 1, 8, 1, 1];
    let frag = [0, 0, 0, 1, 1, 1];
    let qf = [0.0; 6];
    let opts = ShellOptions::default();
    let build = |table: &ParameterTable, options: ShellOptions| {
        ShellffModel::build_with_table(
            &z,
            &HB_DIMER_ANG,
            &frag,
            &qf,
            None,
            None,
            options,
            Some(IntraOptions::default()),
            table,
        )
    };
    // The default table is the provisional one, entry by entry.
    let default = ParameterTable::default();
    assert_eq!(default.types().count(), TYPE_NAMES.len());
    assert!(default.types().all(|(_, t)| t.ct_c == CT_AMPLITUDE));
    let reference = ShellffModel::build(
        &z,
        &HB_DIMER_ANG,
        &frag,
        &qf,
        None,
        None,
        opts,
        Some(IntraOptions::default()),
    )
    .unwrap();
    let same = build(&default, opts).unwrap();
    assert_eq!(same.system, reference.system);
    let e_ref = reference.eval(&HB_DIMER_ANG).unwrap();
    assert_eq!(same.eval(&HB_DIMER_ANG).unwrap().energy_ev, e_ref.energy_ev);

    // Each entry of a modified table reaches the per-atom parameters.
    let mut table = ParameterTable::provisional();
    let mut oxygen = *table.get("O").unwrap();
    oxygen.rep_k *= 1.1;
    oxygen.alpha = 6.0;
    oxygen.ct_c = 0.4;
    table.set_type("O", oxygen).unwrap();
    table.bond_sigma = 1.3;
    table.ct_gap = 25.0 * EV_TO_HARTREE;
    let options = ShellOptions {
        a_thole: 0.45,
        s6: 0.9,
        s8: 1.2,
        ..opts
    };
    let fitted = build(&table, options).unwrap();
    let s = &fitted.system;
    assert_eq!(s.rep_k[0], 1.1 * reference.system.rep_k[0]);
    assert_eq!(s.alpha[3], 6.0);
    assert_eq!((s.ct_c[0], s.ct_c[1]), (0.4, CT_AMPLITUDE));
    assert!(s.bonds.iter().all(|b| b.sigma == 1.3));
    assert!((s.ct_delta[1] - s.ct_delta[0] - 25.0 * EV_TO_HARTREE).abs() < 1e-14);
    let out = fitted.eval(&HB_DIMER_ANG).unwrap();
    assert!((out.energy_ev - e_ref.energy_ev).abs() > 1e-4);
    // Forces stay the exact derivative of the energy for a non-default table.
    let h = 1e-4;
    let mut plus = HB_DIMER_ANG;
    let mut minus = HB_DIMER_ANG;
    plus[3][0] += h;
    minus[3][0] -= h;
    let fd = -(fitted.eval(&plus).unwrap().energy_ev - fitted.eval(&minus).unwrap().energy_ev)
        / (2.0 * h);
    assert!(
        (fd - out.forces[3][0]).abs() < 1e-6,
        "{fd} vs {}",
        out.forces[3][0]
    );

    // Invalid tables are rejected.
    assert!(table.set_type("Xx", oxygen).is_err());
    let mut bad = ParameterTable::provisional();
    bad.set_type(
        "H",
        TypeParams {
            alpha: -1.0,
            ..*bad.get("H").unwrap()
        },
    )
    .unwrap();
    assert!(matches!(
        build(&bad, opts),
        Err(ShellffError::InvalidInput(_))
    ));
    let mut bad = ParameterTable::provisional();
    bad.ct_gap = 5.0 * EV_TO_HARTREE; // below the validated floor
    assert!(matches!(
        build(&bad, opts),
        Err(ShellffError::InvalidInput(_))
    ));
    let mut bad = ParameterTable::provisional();
    bad.bond_sigma = 0.0;
    assert!(build(&bad, opts).is_err());
}
