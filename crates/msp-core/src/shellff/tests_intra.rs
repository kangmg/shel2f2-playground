//! Tests of the intramolecular force field and of the model-level fixes (topology fixed at
//! the reference, solver diagnostics). Geometries are idealised z-matrix structures
//! (Angstrom); numbers tagged "NumPy reference" are asserted in
//! `services/microsolv/tests/test_shellff.py` as well.

use super::intra::{
    dihedral, hybridisation, Hybridisation, IntraOptions, IntraParams, KCAL_PER_MOL,
};
use super::params::{CoulombKernel, ShellOptions, ShellffError, Solver};
use super::topology::{
    check_fragments_connected, connected_components, neighbour_lists, pairs_within,
};
use super::units::{ANGSTROM_TO_BOHR, HARTREE_TO_EV};
use super::{interaction, ShellffModel};

const ETHANE_Z: [i32; 8] = [6, 6, 1, 1, 1, 1, 1, 1];
const ETHANE: [[f64; 3]; 8] = [
    [0.000000, 0.000000, 0.000000],
    [1.530000, 0.000000, 0.000000],
    [-0.390621, 1.017603, 0.000000],
    [-0.390621, -0.508801, -0.881270],
    [-0.390621, -0.508801, 0.881270],
    [1.920621, 0.508801, 0.881270],
    [1.920621, -1.017603, 0.000000],
    [1.920621, 0.508801, -0.881270],
];
const METHANOL_Z: [i32; 6] = [6, 8, 1, 1, 1, 1];
const METHANOL: [[f64; 3]; 6] = [
    [0.000000, 0.000000, 0.000000],
    [1.430000, 0.000000, 0.000000],
    [1.734612, -0.910391, 0.000000],
    [-0.318685, 1.042372, 0.000000],
    [-0.401319, -0.493928, 0.891069],
    [-0.401319, -0.493928, -0.891069],
];
const ETHANOL_Z: [i32; 9] = [6, 6, 8, 1, 1, 1, 1, 1, 1];
const ETHANOL: [[f64; 3]; 9] = [
    [0.000000, 0.000000, 0.000000],
    [1.520000, 0.000000, 0.000000],
    [1.961894, -1.360011, 0.000000],
    [2.921858, -1.368388, -0.000000],
    [-0.381726, 1.020973, 0.000000],
    [-0.381726, -0.510486, 0.884188],
    [-0.381726, -0.510486, -0.884188],
    [1.894512, 0.514482, -0.891108],
    [1.894512, 0.514482, 0.891108],
];
const WATER_Z: [i32; 3] = [8, 1, 1];
const WATER: [[f64; 3]; 3] = [
    [0.000000, 0.000000, 0.000000],
    [0.957200, 0.000000, 0.000000],
    [-0.239987, 0.926627, 0.000000],
];
const GLYCINE_ZW_Z: [i32; 10] = [7, 6, 6, 8, 8, 1, 1, 1, 1, 1];
const GLYCINE_ZW: [[f64; 3]; 10] = [
    [0.000000, 0.000000, 0.000000],
    [1.500000, 0.000000, 0.000000],
    [2.051887, -1.437714, 0.000000],
    [1.224705, -2.367964, -0.194949],
    [3.289061, -1.575532, 0.194949],
    [-0.352281, -0.877200, 0.409045],
    [-0.352281, 0.792844, 0.555155],
    [-0.352281, 0.084357, -0.964200],
    [1.845862, 0.532381, -0.886031],
    [1.845862, 0.532381, 0.886031],
];
const ACETATE_Z: [i32; 7] = [6, 6, 8, 8, 1, 1, 1];
const ACETATE: [[f64; 3]; 7] = [
    [0.000000, 0.000000, 0.000000],
    [1.530000, 0.000000, 0.000000],
    [2.082348, -1.132480, 0.000000],
    [2.082348, 1.132480, -0.000000],
    [-0.372802, -0.962494, 0.350319],
    [-0.372802, 0.784632, 0.658385],
    [-0.372802, 0.177862, -1.008704],
];
const AMMONIUM_Z: [i32; 5] = [7, 1, 1, 1, 1];
const AMMONIUM: [[f64; 3]; 5] = [
    [0.000000, 0.000000, 0.000000],
    [1.020000, 0.000000, 0.000000],
    [-0.340000, 0.961665, 0.000000],
    [-0.340000, -0.480833, -0.832827],
    [-0.340000, -0.480833, 0.832827],
];
const ACETONITRILE_Z: [i32; 6] = [6, 6, 7, 1, 1, 1];
const ACETONITRILE: [[f64; 3]; 6] = [
    [0.000000, 0.000000, 0.000000],
    [1.460000, 0.000000, 0.000000],
    [2.617000, -0.000020, 0.000000],
    [-0.372802, -1.024265, 0.000000],
    [-0.372802, 0.512132, 0.887039],
    [-0.372802, 0.512132, -0.887039],
];
const NMF_Z: [i32; 9] = [6, 8, 7, 1, 1, 6, 1, 1, 1];
const NMF: [[f64; 3]; 9] = [
    [0.000000, 0.000000, 0.000000],
    [1.220000, 0.000000, 0.000000],
    [-0.764648, 1.112570, 0.000000],
    [-0.591030, -0.927731, -0.000000],
    [-1.769999, 1.015766, -0.000000],
    [-0.186462, 2.442307, 0.000000],
    [-0.977120, 3.192614, -0.000000],
    [0.431848, 2.579977, -0.887039],
    [0.431848, 2.579977, 0.887039],
];
const DMSO_Z: [i32; 10] = [16, 8, 6, 6, 1, 1, 1, 1, 1, 1];
const DMSO: [[f64; 3]; 10] = [
    [0.000000, 0.000000, 0.000000],
    [1.500000, 0.000000, 0.000000],
    [-0.511228, 1.725876, 0.000000],
    [-0.511228, -0.329313, -1.694166],
    [-0.121983, 2.220652, -0.889823],
    [-1.599734, 1.782922, -0.000000],
    [-0.121983, 2.220652, 0.889823],
    [-0.121983, -1.297195, -2.010066],
    [-1.599734, -0.340198, -1.750164],
    [-0.121983, 0.449754, -2.349638],
];

type V3 = [f64; 3];

fn to_bohr(pos_ang: &[V3]) -> Vec<V3> {
    pos_ang
        .iter()
        .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
        .collect()
}

fn max_abs_diff(a: &[V3], b: &[V3]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| (0..3).map(move |k| (x[k] - y[k]).abs()))
        .fold(0.0, f64::max)
}

/// Deterministic pseudo-random numbers in [-1, 1).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn displaced(&mut self, pos: &[V3], amplitude: f64) -> Vec<V3> {
        pos.iter()
            .map(|p| p.map(|x| x + amplitude * self.next()))
            .collect()
    }
}

/// Rotate the atoms in `moving` about the axis `a -> b` by `angle` (rad).
fn rotate_about(pos: &[V3], a: usize, b: usize, moving: &[usize], angle: f64) -> Vec<V3> {
    let axis = [0, 1, 2].map(|k| pos[b][k] - pos[a][k]);
    let norm = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    let u = axis.map(|x| x / norm);
    let (s, c) = angle.sin_cos();
    let mut out = pos.to_vec();
    for &m in moving {
        let v = [0, 1, 2].map(|k| pos[m][k] - pos[b][k]);
        let ux = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let ud = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        for k in 0..3 {
            out[m][k] = pos[b][k] + v[k] * c + ux[k] * s + u[k] * ud * (1.0 - c);
        }
    }
    out
}

fn formal_charges(name: &str, n: usize) -> Vec<f64> {
    let mut qf = vec![0.0; n];
    match name {
        "glycine_zw" => {
            qf[0] = 1.0;
            qf[3] = -0.5;
            qf[4] = -0.5;
        }
        "acetate" => {
            qf[2] = -0.5;
            qf[3] = -0.5;
        }
        "ammonium" => qf[0] = 1.0,
        _ => {}
    }
    qf
}

fn molecules() -> Vec<(&'static str, Vec<i32>, Vec<V3>)> {
    vec![
        ("ethane", ETHANE_Z.to_vec(), ETHANE.to_vec()),
        ("methanol", METHANOL_Z.to_vec(), METHANOL.to_vec()),
        ("ethanol", ETHANOL_Z.to_vec(), ETHANOL.to_vec()),
        ("water", WATER_Z.to_vec(), WATER.to_vec()),
        ("glycine_zw", GLYCINE_ZW_Z.to_vec(), GLYCINE_ZW.to_vec()),
        ("acetate", ACETATE_Z.to_vec(), ACETATE.to_vec()),
        ("ammonium", AMMONIUM_Z.to_vec(), AMMONIUM.to_vec()),
        (
            "acetonitrile",
            ACETONITRILE_Z.to_vec(),
            ACETONITRILE.to_vec(),
        ),
        ("nmf", NMF_Z.to_vec(), NMF.to_vec()),
        ("dmso", DMSO_Z.to_vec(), DMSO.to_vec()),
    ]
}

fn flexible(name: &str, z: &[i32], pos: &[V3], opts: ShellOptions) -> ShellffModel {
    ShellffModel::build(
        z,
        pos,
        &vec![0; z.len()],
        &formal_charges(name, z.len()),
        None,
        None,
        opts,
        Some(IntraOptions::default()),
    )
    .unwrap()
}

fn find(name: &str) -> (Vec<i32>, Vec<V3>) {
    let (_, z, pos) = molecules().into_iter().find(|m| m.0 == name).unwrap();
    (z, pos)
}

/// Five-point central difference of the model energy (hartree/bohr).
fn fd_gradient(model: &ShellffModel, pos: &[V3], h: f64) -> Vec<V3> {
    let energy = |i: usize, k: usize, shift: f64| {
        let mut p = pos.to_vec();
        p[i][k] += shift;
        model.eval_atomic(&p, None).unwrap().energy
    };
    (0..pos.len())
        .map(|i| {
            [0, 1, 2].map(|k| {
                (8.0 * (energy(i, k, h) - energy(i, k, -h))
                    - (energy(i, k, 2.0 * h) - energy(i, k, -2.0 * h)))
                    / (12.0 * h)
            })
        })
        .collect()
}

fn gradient_error(model: &ShellffModel, pos: &[V3]) -> (f64, f64) {
    let out = model.eval_atomic(pos, None).unwrap();
    let largest = out
        .gradient
        .iter()
        .flatten()
        .fold(0.0_f64, |m, g| m.max(g.abs()));
    (
        max_abs_diff(&out.gradient, &fd_gradient(model, pos, 1.0e-3)),
        largest,
    )
}

/// Three waters around a solute (Angstrom), hydrogen-bond distances from the solute box.
fn solvated(name: &str) -> (Vec<i32>, Vec<V3>, Vec<u32>, Vec<f64>) {
    let (mut z, mut pos) = find(name);
    let n_solute = z.len();
    let mut frag = vec![0u32; n_solute];
    let mut qf = formal_charges(name, n_solute);
    let lo = [0, 1, 2].map(|k| pos.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min));
    let hi = [0, 1, 2].map(|k| pos.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max));
    let centres = [
        [hi[0] + 2.4, 0.5 * (lo[1] + hi[1]), 0.3],
        [lo[0] - 2.3, 0.2, 0.5 * (lo[2] + hi[2])],
        [0.5 * (lo[0] + hi[0]), hi[1] + 2.5, hi[2] + 0.4],
    ];
    for (w, c) in centres.iter().enumerate() {
        // Each water is rotated differently so that the contacts are not symmetric.
        let turned = rotate_about(&WATER, 0, 1, &[2], 0.7 * (w as f64 + 1.0));
        let turned = rotate_about(
            &[turned[0], turned[1], turned[2], [0.0, 0.0, 1.0]],
            0,
            3,
            &[0, 1, 2],
            1.1 * w as f64,
        );
        for (a, zi) in WATER_Z.iter().enumerate() {
            z.push(*zi);
            pos.push([0, 1, 2].map(|k| turned[a][k] + c[k]));
            frag.push(w as u32 + 1);
            qf.push(0.0);
        }
    }
    (z, pos, frag, qf)
}

// ------------------------------------------------------------------ topology and typing

#[test]
fn topology_helpers_classify_pairs_and_components() {
    // ethanol: C0 C1 O2 H3(O) H4-6(C0) H7-8(C1)
    let bonds = [
        (0, 1),
        (1, 2),
        (2, 3),
        (0, 4),
        (0, 5),
        (0, 6),
        (1, 7),
        (1, 8),
    ];
    let neighbours = neighbour_lists(9, &bonds);
    assert_eq!(neighbours[1], vec![0, 2, 7, 8]);
    let near = pairs_within(&neighbours, 3);
    let depth = |i: usize, j: usize| near[i].iter().find(|p| p.0 == j).map(|p| p.1);
    assert_eq!(depth(0, 1), Some(1));
    assert_eq!(depth(0, 2), Some(2));
    assert_eq!(depth(0, 3), Some(3));
    assert_eq!(depth(4, 3), None); // H-C-C-O-H is 1-5
    assert_eq!(depth(4, 7), Some(3));
    assert_eq!(
        connected_components(5, &[(0, 1), (3, 4)]),
        vec![0, 0, 2, 3, 3]
    );
    assert!(check_fragments_connected(&[0, 0, 1, 2, 2], &[(0, 1), (3, 4)]).is_ok());
    let err = check_fragments_connected(&[0, 0, 0, 2, 2], &[(0, 1), (3, 4)]).unwrap_err();
    assert!(err.to_string().contains("not bond-connected"));

    let (z, pos) = find("nmf");
    let model = flexible("nmf", &z, &pos, ShellOptions::default());
    let hyb = hybridisation(&z, &neighbour_lists(z.len(), &model.bonds));
    use Hybridisation::{Sp2, Sp3, Terminal};
    // C(=O), O, N (amide, conjugated), H, H, CH3 ...
    assert_eq!(&hyb[..6], &[Sp2, Sp2, Sp2, Terminal, Terminal, Sp3]);
    let intra = model.intra.as_ref().unwrap();
    assert_eq!(intra.impropers.len(), 2); // carbonyl C and amide N
    assert_eq!(intra.bonds.len(), 8);
    // amide C-N torsion: n = 2 with a planar minimum; N-CH3: n = 6
    assert!(intra
        .torsions
        .iter()
        .any(|t| (t.j, t.k) == (0, 2) && t.n == 2 && t.sign == -1.0));
    assert!(intra
        .torsions
        .iter()
        .any(|t| (t.j, t.k) == (2, 5) && t.n == 6));

    let (z, pos) = find("acetonitrile");
    let model = flexible("acetonitrile", &z, &pos, ShellOptions::default());
    let intra = model.intra.as_ref().unwrap();
    assert!(intra.torsions.is_empty()); // no torsion about a linear centre
    assert_eq!(intra.angles.iter().filter(|a| a.linear).count(), 1);
}

#[test]
fn dihedral_angle_and_its_gradient() {
    let (_, pos) = find("ethane");
    let pos = to_bohr(&pos);
    let (phi, _) = dihedral(&pos, 2, 0, 1, 6).unwrap();
    assert!((phi.abs() - std::f64::consts::PI).abs() < 1e-5); // anti H-C-C-H
    let mut rng = Lcg(7);
    let p = rng.displaced(&pos, 0.3);
    let (_, grad) = dihedral(&p, 2, 0, 1, 5).unwrap();
    let h = 1e-5;
    for (slot, atom) in [2usize, 0, 1, 5].into_iter().enumerate() {
        for k in 0..3 {
            let mut plus = p.clone();
            let mut minus = p.clone();
            plus[atom][k] += h;
            minus[atom][k] -= h;
            let numeric = (dihedral(&plus, 2, 0, 1, 5).unwrap().0
                - dihedral(&minus, 2, 0, 1, 5).unwrap().0)
                / (2.0 * h);
            assert!((grad[slot][k] - numeric).abs() < 1e-8);
        }
    }
    // collinear atoms have no dihedral angle
    let line = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
    ];
    assert!(dihedral(&line, 0, 1, 2, 3).is_none());
}

// ------------------------------------------------------------------ gradients

#[test]
fn every_intramolecular_term_matches_finite_differences() {
    let mut rng = Lcg(11);
    let mut worst = [0.0_f64; 6];
    for (name, z, pos_ang) in molecules() {
        let full = flexible(name, &z, &pos_ang, ShellOptions::default());
        let pos = rng.displaced(&to_bohr(&pos_ang), 0.25);
        let params = full.intra.clone().unwrap();
        let only = |keep: usize| {
            let mut p = IntraParams {
                q_ref: params.q_ref.clone(),
                ..IntraParams::default()
            };
            match keep {
                0 => p.bonds = params.bonds.clone(),
                1 => p.angles = params.angles.clone(),
                2 => p.torsions = params.torsions.clone(),
                3 => p.impropers = params.impropers.clone(),
                4 => p.nb_pairs = params.nb_pairs.clone(),
                _ => p.es_exclusions = params.es_exclusions.clone(),
            }
            p
        };
        for (term, slot) in worst.iter_mut().enumerate() {
            let p = only(term);
            let energy = |q: &[V3]| {
                let mut scratch = vec![[0.0; 3]; q.len()];
                p.evaluate(&full.system, q, &full.options, &mut scratch)
                    .total()
            };
            let mut grad = vec![[0.0; 3]; pos.len()];
            p.evaluate(&full.system, &pos, &full.options, &mut grad);
            let h = 1e-3;
            for i in 0..pos.len() {
                for k in 0..3 {
                    let shifted = |s: f64| {
                        let mut q = pos.clone();
                        q[i][k] += s;
                        energy(&q)
                    };
                    let numeric = (8.0 * (shifted(h) - shifted(-h))
                        - (shifted(2.0 * h) - shifted(-2.0 * h)))
                        / (12.0 * h);
                    *slot = slot.max((grad[i][k] - numeric).abs());
                }
            }
        }
    }
    println!("FD errors [bond, angle, torsion, improper, nb, es-exclusion] = {worst:?}");
    for err in worst {
        assert!(err < 2e-9, "{worst:?}");
    }
}

#[test]
fn total_gradient_matches_finite_differences_on_flexible_molecules() {
    let mut rng = Lcg(3);
    let mut worst = 0.0_f64;
    for (name, z, pos_ang) in molecules() {
        for kernel in [CoulombKernel::Slater, CoulombKernel::Erf] {
            let opts = ShellOptions {
                kernel,
                ..ShellOptions::default()
            };
            let model = flexible(name, &z, &pos_ang, opts);
            let pos = rng.displaced(&to_bohr(&pos_ang), 0.2);
            let (err, largest) = gradient_error(&model, &pos);
            assert!(largest > 1e-3, "{name}: vacuous check");
            assert!(err < 5e-9, "{name} {kernel:?}: {err:e}");
            worst = worst.max(err);
        }
    }
    println!("flexible monomers: max |analytic - FD| = {worst:e} Eh/bohr");
}

#[test]
fn gradient_is_exact_at_special_geometries() {
    // Eclipsed ethane (phi = 0), planar amide (phi = 0 / 180), linear C-C-N, stretched O-H.
    let (z, pos_ang) = find("ethane");
    let model = flexible("ethane", &z, &pos_ang, ShellOptions::default());
    let eclipsed = rotate_about(
        &to_bohr(&pos_ang),
        0,
        1,
        &[5, 6, 7],
        std::f64::consts::PI / 3.0,
    );
    let phis = [5, 6, 7].map(|l| dihedral(&eclipsed, 2, 0, 1, l).unwrap().0.abs());
    assert!(phis.iter().any(|phi| *phi < 1e-5), "{phis:?}");
    assert!(gradient_error(&model, &eclipsed).0 < 2e-9);

    for name in ["nmf", "acetonitrile"] {
        let (z, pos_ang) = find(name);
        let model = flexible(name, &z, &pos_ang, ShellOptions::default());
        let pos = to_bohr(&pos_ang);
        assert!(
            gradient_error(&model, &pos).0 < 2e-9,
            "{name} at the reference"
        );
        let mut bent = pos.clone();
        bent[2][1] += 0.05; // slightly off the reference, still (nearly) planar / linear
        assert!(gradient_error(&model, &bent).0 < 2e-9, "{name} bent");
    }

    let (z, pos_ang) = find("methanol");
    let model = flexible("methanol", &z, &pos_ang, ShellOptions::default());
    let mut pos = to_bohr(&pos_ang);
    let reference = model.eval_atomic(&pos, None).unwrap().terms.intra.bond;
    let mut previous = reference;
    for step in 1..=12 {
        // pull the hydroxyl H away from O: the Morse bond rises monotonically to its plateau
        let anchor = pos[1];
        for (x, o) in pos[2].iter_mut().zip(anchor) {
            *x += 0.1 * (*x - o);
        }
        let out = model.eval_atomic(&pos, None).unwrap();
        assert!(
            out.terms.intra.bond > previous && out.terms.intra.bond < 1.1 * super::intra::MORSE_DE
        );
        previous = out.terms.intra.bond;
        if step % 4 == 0 {
            assert!(gradient_error(&model, &pos).0 < 2e-9, "stretch step {step}");
        }
    }
}

#[test]
fn solvated_ions_and_zwitterion_match_finite_differences() {
    let mut rng = Lcg(5);
    let mut worst = 0.0_f64;
    for name in ["glycine_zw", "acetate", "ammonium", "methanol"] {
        let (z, pos_ang, frag, qf) = solvated(name);
        for dipoles in [true, false] {
            let opts = ShellOptions {
                dipoles,
                ..ShellOptions::default()
            };
            let model = ShellffModel::build(
                &z,
                &pos_ang,
                &frag,
                &qf,
                None,
                None,
                opts,
                Some(IntraOptions::default()),
            )
            .unwrap();
            let pos = rng.displaced(&to_bohr(&pos_ang), 0.15);
            let out = model.eval_atomic(&pos, None).unwrap();
            assert!(out.interaction.solution.stats.inter_edges > 0, "{name}");
            let err = max_abs_diff(&out.gradient, &fd_gradient(&model, &pos, 1e-3));
            assert!(err < 5e-9, "{name} dipoles={dipoles}: {err:e}");
            worst = worst.max(err);
            // fragment charges stay integers summed over the solute and over each water
            let solute: f64 = out.interaction.solution.q[..z.len() - 9].iter().sum();
            let total: f64 = out.interaction.solution.q.iter().sum();
            let expected: f64 = qf.iter().sum();
            assert!((total - expected).abs() < 1e-12);
            assert!((solute - expected).abs() < 0.2);
        }
    }
    println!("solvated ions/zwitterion: max |analytic - FD| = {worst:e} Eh/bohr");
}

// ------------------------------------------------------------------ physics sanity

#[test]
fn reference_geometry_is_stationary_in_bonds_and_angles() {
    // Water has no torsion and no 1-4 pair: the reference is the exact minimum, with zero
    // energy, because the 1-2 / 1-3 reference-charge Coulomb terms are excluded.
    let (z, pos_ang) = find("water");
    let model = flexible("water", &z, &pos_ang, ShellOptions::default());
    let out = model.eval_atomic(&to_bohr(&pos_ang), None).unwrap();
    assert!(out.energy.abs() < 1e-12);
    assert!(out.gradient.iter().flatten().all(|g| g.abs() < 1e-11));
    for (a, b) in out.interaction.solution.q.iter().zip(&model.ref_charges) {
        assert!((a - b).abs() < 1e-12);
    }
    // Harmonic frequencies of the right order: symmetric stretch force constant.
    let mut rng = Lcg(1);
    for _ in 0..20 {
        let moved = rng.displaced(&to_bohr(&pos_ang), 0.05);
        assert!(model.eval_atomic(&moved, None).unwrap().energy > 0.0);
    }
    // Stretching one O-H by 0.1 A costs a few kcal/mol (k ~ 1200 kcal/mol/A^2).
    let mut stretched = to_bohr(&pos_ang);
    let bond = [0, 1, 2].map(|k| stretched[1][k] - stretched[0][k]);
    let len = bond.iter().map(|x| x * x).sum::<f64>().sqrt();
    for k in 0..3 {
        stretched[1][k] += 0.1 * ANGSTROM_TO_BOHR * bond[k] / len;
    }
    let cost = model.eval_atomic(&stretched, None).unwrap().energy / KCAL_PER_MOL;
    assert!((3.0..9.0).contains(&cost), "{cost}");
}

#[test]
fn charges_follow_the_conformation() {
    let (z, pos_ang) = find("glycine_zw");
    let model = flexible("glycine_zw", &z, &pos_ang, ShellOptions::default());
    let pos = to_bohr(&pos_ang);
    let at_ref = model.eval_atomic(&pos, None).unwrap();
    // Rotate the carboxylate about C-C: the N-H...O contact opens.
    let open = rotate_about(&pos, 1, 2, &[3, 4], std::f64::consts::FRAC_PI_2);
    let opened = model.eval_atomic(&open, None).unwrap();
    let change = at_ref
        .interaction
        .solution
        .q
        .iter()
        .zip(&opened.interaction.solution.q)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        change > 1e-3,
        "charges must respond to the conformation: {change}"
    );
    assert!(opened.interaction.solution.q.iter().sum::<f64>().abs() < 1e-12);
    assert!((opened.terms.intra.electrostatic - at_ref.terms.intra.electrostatic).abs() > 1e-4);
    // A single molecule has no interaction energy, whatever its conformation.
    assert!(opened.terms.inter().abs() < 1e-12);
    assert!(gradient_error(&model, &open).0 < 5e-9);
}

/// Energy profile (kcal/mol, relative to its minimum) for a rigid rotation of `moving` about
/// the bond `a - b`.
fn rotation_profile(name: &str, a: usize, b: usize, moving: &[usize], steps: usize) -> Vec<f64> {
    let (z, pos_ang) = find(name);
    let model = flexible(name, &z, &pos_ang, ShellOptions::default());
    let pos = to_bohr(&pos_ang);
    let energies: Vec<f64> = (0..steps)
        .map(|s| {
            let angle = 2.0 * std::f64::consts::PI * s as f64 / steps as f64;
            let p = rotate_about(&pos, a, b, moving, angle);
            let out = model.eval_atomic(&p, None).unwrap();
            if std::env::var("SHELLFF_PROFILE").is_ok() && s % 6 == 0 {
                let t = out.terms.intra;
                println!(
                    "{name} {:3} tors {:7.3} xr {:7.3} disp {:7.3} es {:7.3} angle {:7.3}",
                    s * 360 / steps,
                    t.torsion / KCAL_PER_MOL,
                    t.exchange_repulsion / KCAL_PER_MOL,
                    t.dispersion / KCAL_PER_MOL,
                    t.electrostatic / KCAL_PER_MOL,
                    t.angle / KCAL_PER_MOL
                );
            }
            out.energy / KCAL_PER_MOL
        })
        .collect();
    let lowest = energies.iter().cloned().fold(f64::INFINITY, f64::min);
    energies.iter().map(|e| e - lowest).collect()
}

#[test]
fn internal_rotation_profiles_are_smooth_and_periodic() {
    // Ethane CH3 rotation: three-fold, staggered minimum, barrier of a few kcal/mol.
    let ethane = rotation_profile("ethane", 0, 1, &[5, 6, 7], 72);
    let barrier = ethane.iter().cloned().fold(0.0, f64::max);
    println!("ethane CH3 rotation barrier = {barrier:.3} kcal/mol (rigid rotor)");
    assert!(ethane[0] < 1e-6 && (ethane[12] - barrier).abs() < 1e-6); // 0 deg min, 60 deg max
    for s in 0..72 {
        assert!(
            (ethane[s] - ethane[(s + 24) % 72]).abs() < 1e-6,
            "three-fold symmetry"
        );
        assert!((ethane[s] - ethane[(s + 71) % 72]).abs() < 0.3, "smooth");
    }
    assert!((1.5..5.0).contains(&barrier), "{barrier}");

    // Methanol OH rotation: three-fold, barrier of about 1 kcal/mol.
    let methanol = rotation_profile("methanol", 0, 1, &[2], 72);
    let barrier = methanol.iter().cloned().fold(0.0, f64::max);
    println!("methanol OH rotation barrier = {barrier:.3} kcal/mol (rigid rotor)");
    let maxima = (0..72)
        .filter(|&s| methanol[s] > methanol[(s + 1) % 72] && methanol[s] > methanol[(s + 71) % 72])
        .count();
    assert_eq!(maxima, 3);
    assert!((0.2..3.0).contains(&barrier), "{barrier}");

    // Ethanol OH rotation: anti and two gauche minima.
    let ethanol = rotation_profile("ethanol", 1, 2, &[3], 72);
    let barrier = ethanol.iter().cloned().fold(0.0, f64::max);
    let minima: Vec<usize> = (0..72)
        .filter(|&s| ethanol[s] < ethanol[(s + 1) % 72] && ethanol[s] < ethanol[(s + 71) % 72])
        .collect();
    println!(
        "ethanol OH rotation: barrier = {barrier:.3} kcal/mol, minima at {:?} deg, gauche - anti = {:.3}",
        minima.iter().map(|s| s * 5).collect::<Vec<_>>(),
        ethanol[minima[1]] - ethanol[0]
    );
    assert_eq!(minima.len(), 3);
    assert!((0.2..4.0).contains(&barrier), "{barrier}");
}

#[test]
fn random_displacements_do_not_explode() {
    let mut rng = Lcg(17);
    for (name, z, pos_ang) in molecules() {
        let model = flexible(name, &z, &pos_ang, ShellOptions::default());
        for _ in 0..25 {
            // every atom moves by at most 0.3 A
            let pos = rng.displaced(&to_bohr(&pos_ang), 0.3 / 3.0_f64.sqrt() * ANGSTROM_TO_BOHR);
            let out = model.eval_atomic(&pos, None).unwrap();
            let per_atom = out.energy / KCAL_PER_MOL / z.len() as f64;
            // Bounded by the Morse wall and plateau: a few hundred kcal/mol per atom at most.
            assert!(
                out.energy.is_finite() && per_atom > -1.0 && per_atom < 300.0,
                "{name}: {per_atom}"
            );
            let largest = out
                .gradient
                .iter()
                .flatten()
                .fold(0.0_f64, |m, g| m.max(g.abs()));
            assert!(
                largest.is_finite() && largest < 5.0,
                "{name}: {largest} {:?}",
                out.terms.intra
            );
        }
    }
}

#[test]
fn intramolecular_energy_is_invariant_and_forces_are_balanced() {
    let (z, pos_ang, frag, qf) = solvated("glycine_zw");
    let model = ShellffModel::build(
        &z,
        &pos_ang,
        &frag,
        &qf,
        None,
        None,
        ShellOptions::default(),
        Some(IntraOptions::default()),
    )
    .unwrap();
    let mut rng = Lcg(23);
    let pos = rng.displaced(&to_bohr(&pos_ang), 0.2);
    let out = model.eval_atomic(&pos, None).unwrap();
    let mut net = [0.0; 3];
    let mut torque = [0.0; 3];
    for (p, g) in pos.iter().zip(&out.gradient) {
        for k in 0..3 {
            net[k] += g[k];
        }
        torque[0] += p[1] * g[2] - p[2] * g[1];
        torque[1] += p[2] * g[0] - p[0] * g[2];
        torque[2] += p[0] * g[1] - p[1] * g[0];
    }
    assert!(
        net.iter().chain(&torque).all(|x| x.abs() < 1e-10),
        "{net:?} {torque:?}"
    );
    // rigid rotation about z plus a translation
    let (s, c) = 0.83_f64.sin_cos();
    let moved: Vec<V3> = pos
        .iter()
        .map(|p| {
            [
                c * p[0] - s * p[1] + 3.0,
                s * p[0] + c * p[1] - 1.0,
                p[2] + 0.5,
            ]
        })
        .collect();
    let again = model.eval_atomic(&moved, None).unwrap();
    assert!((again.energy - out.energy).abs() < 1e-11);
    let sum = out.terms.inter() + out.terms.intra.total();
    assert!((sum - out.energy).abs() < 1e-13);
}

#[test]
fn dissociation_limit_is_the_sum_of_monomers() {
    let (z, pos_ang, frag, qf) = solvated("acetate");
    let build = |z: &[i32], pos: &[V3], frag: &[u32], qf: &[f64]| {
        ShellffModel::build(
            z,
            pos,
            frag,
            qf,
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
        )
        .unwrap()
    };
    let model = build(&z, &pos_ang, &frag, &qf);
    let mut rng = Lcg(29);
    let mut far = rng.displaced(&pos_ang, 0.1);
    for (i, p) in far.iter_mut().enumerate() {
        p[0] += 60.0 * f64::from(frag[i]); // every fragment 60 A apart
    }
    let out = model.eval(&far).unwrap();
    let mut monomers = 0.0;
    for f in 0..4u32 {
        let pick: Vec<usize> = (0..z.len()).filter(|&i| frag[i] == f).collect();
        let sub = |v: &[V3]| pick.iter().map(|&i| v[i]).collect::<Vec<V3>>();
        let zs: Vec<i32> = pick.iter().map(|&i| z[i]).collect();
        let qs: Vec<f64> = pick.iter().map(|&i| qf[i]).collect();
        let mono = build(&zs, &sub(&pos_ang), &vec![0; pick.len()], &qs);
        monomers += mono.eval(&sub(&far)).unwrap().energy_ev;
        let charge: f64 = pick.iter().map(|&i| out.charges[i]).sum();
        assert!(
            (charge - qs.iter().sum::<f64>()).abs() < 1e-13,
            "integer fragment charge"
        );
    }
    // What remains at 60 A is the charge-dipole interaction of the anion with the waters.
    assert!(
        (out.energy_ev - monomers).abs() < 2e-3,
        "{} vs {monomers}",
        out.energy_ev
    );
    assert!((out.terms.intra.total() - monomers).abs() < 1e-9);
    assert!(out.terms.inter().abs() < 2e-3);
}

#[test]
fn library_overrides_replace_generic_parameters() {
    let (z, pos_ang) = find("methanol");
    let mut model = flexible("methanol", &z, &pos_ang, ShellOptions::default());
    let pos = to_bohr(&pos_ang);
    let pos = rotate_about(&pos, 0, 1, &[2], 0.7); // off the staggered reference
    let before = model.eval_atomic(&pos, None).unwrap();
    let intra = model.intra.as_mut().unwrap();
    let r0 = intra
        .bonds
        .iter()
        .find(|b| (b.i, b.j) == (1, 2))
        .unwrap()
        .r0;
    intra.set_bond(2, 1, Some(r0 + 0.1), None, None).unwrap();
    intra.set_angle(0, 1, 2, Some(1.8), Some(0.2)).unwrap();
    // one three-fold term with a 1.2 kcal/mol barrier on H-C-O-H instead of three generic ones
    intra
        .set_torsion(3, 0, 1, 2, &[(3, 1.2 * KCAL_PER_MOL, 1.0)])
        .unwrap();
    assert!(intra.set_bond(0, 5, None, Some(-1.0), None).is_err());
    assert!(intra.set_bond(2, 3, None, None, None).is_err());
    assert!(intra.set_torsion(3, 0, 1, 2, &[(0, 1.0, 1.0)]).is_err());
    let after = model.eval_atomic(&pos, None).unwrap();
    assert!(after.terms.intra.bond > before.terms.intra.bond + 1e-4);
    assert!(after.terms.intra.angle > before.terms.intra.angle + 1e-6);
    assert!((after.terms.intra.torsion - before.terms.intra.torsion).abs() > 1e-6);
    assert!(gradient_error(&model, &pos).0 < 2e-9);
}

// ------------------------------------------------------------------ review fixes

#[test]
fn disconnected_reference_fragments_are_rejected() {
    let opts = ShellOptions::default();
    // (1) O-H stretched beyond the bond-detection cutoff in the reference geometry
    let mut stretched = WATER.to_vec();
    stretched[1][0] = 1.6;
    let err = ShellffModel::provisional(&WATER_Z, &stretched, &[0; 3], &[0.0; 3], None, opts)
        .unwrap_err();
    assert!(
        matches!(&err, ShellffError::InvalidInput(m) if m.contains("not bond-connected")),
        "{err}"
    );
    // ... but an explicit bond list defines the molecule regardless of the geometry
    let model = ShellffModel::build(
        &WATER_Z,
        &stretched,
        &[0; 3],
        &[0.0; 3],
        None,
        Some(&[(0, 1), (2, 0)]),
        opts,
        Some(IntraOptions::default()),
    )
    .unwrap();
    assert_eq!(model.bonds, vec![(0, 1), (0, 2)]);
    assert!(model.eval(&WATER).unwrap().energy_ev.is_finite());
    // (2) two waters sharing one fragment id
    let z = [8, 1, 1, 8, 1, 1];
    let mut two: Vec<V3> = WATER.to_vec();
    two.extend(WATER.iter().map(|p| [p[0] + 3.0, p[1], p[2]]));
    let err = ShellffModel::provisional(&z, &two, &[0; 6], &[0.0; 6], None, opts).unwrap_err();
    assert!(matches!(err, ShellffError::InvalidInput(_)));
    // (3) a hand-built system with a missing bond fails validation instead of solving
    let good = ShellffModel::provisional(&WATER_Z, &WATER, &[0; 3], &[0.0; 3], None, opts).unwrap();
    let mut broken = good.system.clone();
    broken.bonds.pop();
    assert!(matches!(
        broken.validate(&opts),
        Err(ShellffError::InvalidInput(_))
    ));
    assert!(interaction(&broken, &to_bohr(&WATER), &opts, None).is_err());
    assert!(
        super::reference::invert_chi(&mut broken, &to_bohr(&WATER), &[-0.8, 0.4, 0.4], &opts)
            .is_err()
    );
    // bonds between fragments and out-of-range bonds are rejected
    for bad in [[(0usize, 7usize)], [(0, 3)]] {
        let frag = [0, 0, 0, 1, 1, 1];
        assert!(
            ShellffModel::build(&z, &two, &frag, &[0.0; 6], None, Some(&bad), opts, None).is_err()
        );
    }
}

#[test]
fn forces_do_not_depend_on_the_evaluated_frame() {
    // The model is built once; a distorted frame is evaluated with the reference topology.
    let z = [8, 1, 1, 8, 1, 1];
    let mut reference: Vec<V3> = WATER.to_vec();
    reference.extend(WATER.iter().map(|p| [p[2] + 0.3, p[1] + 2.9, -p[0]]));
    let frag = [0, 0, 0, 1, 1, 1];
    for intra in [None, Some(IntraOptions::default())] {
        let model = ShellffModel::build(
            &z,
            &reference,
            &frag,
            &[0.0; 6],
            None,
            None,
            ShellOptions::default(),
            intra,
        )
        .unwrap();
        let mut rng = Lcg(41);
        let distorted = rng.displaced(&to_bohr(&reference), 0.25);
        let (err, largest) = gradient_error(&model, &distorted);
        assert!(largest > 1e-3 && err < 5e-9, "{err:e}");
    }
}

#[test]
fn integer_formal_charges_and_reference_charge_sums_are_enforced() {
    let opts = ShellOptions::default();
    let err = ShellffModel::provisional(&WATER_Z, &WATER, &[0; 3], &[0.5, 0.0, 0.0], None, opts)
        .unwrap_err();
    assert!(err.to_string().contains("expected an integer"), "{err}");
    // reference charges off by 1e-7 are renormalised, off by 1e-3 rejected
    let nearly = [-0.8, 0.4, 0.4000001];
    let model =
        ShellffModel::provisional(&WATER_Z, &WATER, &[0; 3], &[0.0; 3], Some(&nearly), opts)
            .unwrap();
    assert!(model.ref_charges.iter().sum::<f64>().abs() < 1e-15);
    let q = model.eval(&WATER).unwrap().charges;
    assert!(q.iter().sum::<f64>().abs() < 1e-13 && (q[0] - model.ref_charges[0]).abs() < 1e-12);
    let off = [-0.8, 0.4, 0.401];
    assert!(
        ShellffModel::provisional(&WATER_Z, &WATER, &[0; 3], &[0.0; 3], Some(&off), opts).is_err()
    );
    // neutral or bonded alkali atoms have no parameters: the message says what is supported
    let err = ShellffModel::provisional(&[11], &[[0.0; 3]], &[0], &[0.0], None, opts).unwrap_err();
    assert!(err.to_string().contains("monatomic cation"), "{err}");
    assert_eq!(
        ShellffModel::provisional(&[92], &[[0.0; 3]], &[0], &[0.0], None, opts).unwrap_err(),
        ShellffError::UnsupportedElement(92)
    );
    // coincident atoms
    let model =
        ShellffModel::provisional(&WATER_Z, &WATER, &[0; 3], &[0.0; 3], None, opts).unwrap();
    let err = model.eval(&[WATER[0], WATER[1], WATER[1]]).unwrap_err();
    assert!(err.to_string().contains("coincide"), "{err}");
}

/// `n_side^3` waters on a jittered grid (Angstrom).
fn water_box(n_side: usize) -> (Vec<i32>, Vec<V3>, Vec<u32>) {
    let mut rng = Lcg(77);
    let (mut z, mut pos, mut frag) = (Vec::new(), Vec::new(), Vec::new());
    for a in 0..n_side {
        for b in 0..n_side {
            for c in 0..n_side {
                let turned = rotate_about(&WATER, 0, 1, &[2], 3.0 * rng.next());
                let shift = [a, b, c].map(|x| 3.1 * x as f64 + 0.2 * rng.next());
                for (k, zi) in WATER_Z.iter().enumerate() {
                    z.push(*zi);
                    pos.push([0, 1, 2].map(|x| turned[k][x] + shift[x]));
                    frag.push((z.len() - 1) as u32 / 3);
                }
            }
        }
    }
    (z, pos, frag)
}

#[test]
fn solver_fallback_is_reported_and_capped() {
    let (z, pos, frag) = water_box(2);
    let n = z.len();
    let build = |opts: ShellOptions| {
        ShellffModel::build(&z, &pos, &frag, &vec![0.0; n], None, None, opts, None).unwrap()
    };
    let dense = build(ShellOptions {
        solver: Solver::Dense,
        ..ShellOptions::default()
    })
    .eval(&pos)
    .unwrap();
    assert!(dense.stats.dense && !dense.stats.pcg_failed && dense.stats.pcg_iterations == 0);
    // PCG forced to fail (one iteration allowed): Auto falls back to dense LU and says so
    let starved = ShellOptions {
        dense_max_unknowns: 0,
        pcg_max_iter: 1,
        ..ShellOptions::default()
    };
    let fallback = build(starved).eval(&pos).unwrap();
    assert!(fallback.stats.dense && fallback.stats.pcg_failed);
    assert!((fallback.energy_ev - dense.energy_ev).abs() < 1e-12);
    // ... unless the system is larger than the fallback cap
    let capped = build(ShellOptions {
        dense_fallback_max_unknowns: 4 * n - 1,
        ..starved
    })
    .eval(&pos)
    .unwrap_err();
    assert!(
        matches!(&capped, ShellffError::SingularSystem(m) if m.contains("dense_fallback_max_unknowns"))
    );
    // Solver::Pcg never falls back
    let strict = build(ShellOptions {
        solver: Solver::Pcg,
        pcg_max_iter: 1,
        ..ShellOptions::default()
    })
    .eval(&pos);
    assert!(matches!(strict, Err(ShellffError::SingularSystem(_))));
    // converged PCG agrees with dense LU at the default tolerance
    let iterative = build(ShellOptions {
        solver: Solver::Pcg,
        ..ShellOptions::default()
    })
    .eval(&pos)
    .unwrap();
    assert!(!iterative.stats.dense && iterative.stats.pcg_iterations > 0);
    assert!((iterative.energy_ev - dense.energy_ev).abs() < 1e-9);
    assert!(max_abs_diff(&iterative.forces, &dense.forces) < 1e-7);
}

#[test]
fn indefinite_systems_are_reported_instead_of_returning_a_saddle() {
    // Without Thole damping two polarizable anions at 1 A are past the polarization
    // catastrophe: alpha^-1 - T has a negative eigenvalue.
    let z = [17, 35];
    let pos = [[0.0, 0.0, 0.0], [1.0, 0.2, 0.1]];
    let opts = ShellOptions {
        a_thole: 1.0e3, // damping switched off for all practical purposes
        ..ShellOptions::default()
    };
    let model = ShellffModel::provisional(&z, &pos, &[0, 1], &[-1.0, -1.0], None, opts).unwrap();
    let err = model.eval(&pos).unwrap_err();
    assert!(
        matches!(&err, ShellffError::SingularSystem(m) if m.contains("not positive definite")),
        "{err}"
    );
    let unchecked = ShellOptions {
        check_definite: false,
        ..opts
    };
    let saddle = ShellffModel {
        options: unchecked,
        ..model.clone()
    };
    assert!(
        saddle.eval(&pos).is_ok(),
        "the unchecked LU solve returns the saddle point"
    );
    let pcg = ShellffModel {
        options: ShellOptions {
            solver: Solver::Pcg,
            ..opts
        },
        ..model
    };
    assert!(pcg.eval(&pos).is_err(), "CG detects the negative curvature");
    // the erf kernel needs the Gaussian self-repulsion bound
    let erf = ShellOptions {
        kernel: CoulombKernel::Erf,
        ..ShellOptions::default()
    };
    let good = ShellffModel::provisional(&WATER_Z, &WATER, &[0; 3], &[0.0; 3], None, erf).unwrap();
    let mut soft = good.system.clone();
    soft.eta[1] = 5.0 / 16.0 * soft.slater_a[1] + 0.3; // fine for Slater, too soft for erf
    assert!(soft.validate(&ShellOptions::default()).is_ok());
    assert!(matches!(
        soft.validate(&erf),
        Err(ShellffError::InvalidInput(_))
    ));
}

#[test]
fn decomposition_sums_to_the_total() {
    for name in ["glycine_zw", "ammonium", "acetate"] {
        let (z, pos_ang, frag, qf) = solvated(name);
        let model = ShellffModel::build(
            &z,
            &pos_ang,
            &frag,
            &qf,
            None,
            None,
            ShellOptions::default(),
            Some(IntraOptions::default()),
        )
        .unwrap();
        let mut rng = Lcg(53);
        let pos = rng.displaced(&pos_ang, 0.08);
        let total = model.eval(&pos).unwrap();
        let parts = model.decompose(&pos).unwrap();
        let inter =
            parts.inter.elst + parts.inter.pol + parts.inter.ct + parts.inter.xr + parts.inter.disp;
        assert!((inter - total.terms.inter()).abs() < 1e-10, "{name}");
        assert!(
            (inter + parts.intra.total() - total.energy_ev).abs() < 1e-10,
            "{name}"
        );
        assert!((total.terms.total() - total.energy_ev).abs() < 1e-12);
        assert!(
            parts.inter.pol < 0.0
                && parts.inter.ct < 0.0
                && parts.inter.disp < 0.0
                && parts.inter.xr > 0.0
        );
        assert!((parts.inter.xr - total.terms.exchange_repulsion).abs() < 1e-12);
    }
}

#[test]
fn short_contact_scan_stays_finite_and_repulsive() {
    // Water O approaching Na+ and Cl- approaching a water H, down to 1.0 A.
    for (ion_z, charge, target) in [(11, 1.0, 0usize), (17, -1.0, 1)] {
        let z = [8, 1, 1, ion_z];
        let direction: V3 = if target == 0 {
            [0.0, 0.0, -1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let place = |r: f64| {
            let mut pos = WATER.to_vec();
            pos.push([0, 1, 2].map(|k| WATER[target][k] + r * direction[k]));
            pos
        };
        let model = ShellffModel::provisional(
            &z,
            &place(2.4),
            &[0, 0, 0, 1],
            &[0.0, 0.0, 0.0, charge],
            None,
            ShellOptions::default(),
        )
        .unwrap();
        let mut energies = Vec::new();
        for step in 0..=24 {
            let r = 1.0 + 0.1 * step as f64;
            let out = model.eval(&place(r)).unwrap();
            assert!(
                out.energy_ev.is_finite() && out.forces.iter().flatten().all(|f| f.is_finite())
            );
            assert!(out.charges.iter().sum::<f64>() - charge < 1e-12);
            energies.push(out.energy_ev);
        }
        let lowest = energies.iter().cloned().fold(f64::INFINITY, f64::min);
        let at = energies.iter().position(|&e| e == lowest).unwrap();
        // a bound minimum at a physical contact distance and a repulsive wall inside it
        assert!(
            (5..=20).contains(&at),
            "Z={ion_z}: minimum at {} A",
            1.0 + 0.1 * at as f64
        );
        assert!(
            lowest < -0.2 && energies[0] > lowest + 1.0,
            "Z={ion_z}: {energies:?}"
        );
        let fd_model = model.clone();
        let (err, _) = gradient_error(&fd_model, &to_bohr(&place(1.3)));
        assert!(err < 5e-9, "Z={ion_z} at 1.3 A: {err:e}");
    }
}

#[test]
fn switch_is_continuous_for_cation_oxygen_and_without_dipoles() {
    for dipoles in [true, false] {
        let opts = ShellOptions {
            dipoles,
            ..ShellOptions::default()
        };
        let z = [8, 1, 1, 11];
        let mut reference = WATER.to_vec();
        reference.push([0.0, 0.0, -2.3]);
        let model = ShellffModel::provisional(
            &z,
            &reference,
            &[0, 0, 0, 1],
            &[0.0, 0.0, 0.0, 1.0],
            None,
            opts,
        )
        .unwrap();
        let eval = |r: f64| {
            // Na+ ... O distance r (bohr), slightly off the C2 axis
            let mut pos = to_bohr(&WATER);
            let x = 0.3;
            pos.push([x, 0.1, -(r * r - x * x - 0.01).sqrt()]);
            model.eval_atomic(&pos, None).unwrap()
        };
        for r_c in [opts.r_on, opts.r_off] {
            let eps = 1e-6;
            let (lo, hi) = (eval(r_c - eps), eval(r_c + eps));
            let edges = |o: &super::AtomicEvaluation| o.interaction.solution.stats.inter_edges;
            if r_c == opts.r_off {
                assert!(edges(&lo) > edges(&hi), "the Na-O edge disappears at r_off");
            }
            let dr_dz = -(r_c * r_c - 0.1_f64).sqrt() / r_c; // d r / d z of the ion
            let slope = 0.5 * (lo.gradient[3][2] + hi.gradient[3][2]) / dr_dz;
            assert!(
                (hi.energy - lo.energy - slope * 2.0 * eps).abs() < 1e-11,
                "dipoles={dipoles}"
            );
            assert!(
                max_abs_diff(&hi.gradient, &lo.gradient) < 1e-6,
                "dipoles={dipoles}"
            );
        }
    }
}

#[test]
fn units_of_the_public_result_are_consistent() {
    let (z, pos_ang) = find("ethanol");
    let model = flexible("ethanol", &z, &pos_ang, ShellOptions::default());
    let mut rng = Lcg(61);
    let pos = rng.displaced(&pos_ang, 0.1);
    let out = model.eval(&pos).unwrap();
    let atomic = model.eval_atomic(&to_bohr(&pos), None).unwrap();
    assert!((out.energy_ev - atomic.energy * HARTREE_TO_EV).abs() < 1e-12);
    let scale = -HARTREE_TO_EV * ANGSTROM_TO_BOHR;
    for (f, g) in out.forces.iter().zip(&atomic.gradient) {
        for k in 0..3 {
            assert!((f[k] - g[k] * scale).abs() < 1e-11);
        }
    }
    assert!((out.terms.intra.torsion - atomic.terms.intra.torsion * HARTREE_TO_EV).abs() < 1e-12);
}

/// Stage timings for a 300-atom water cluster; run with
/// `cargo test --release --lib shellff -- --ignored --nocapture timing`.
#[test]
#[ignore = "timing report, not a correctness test"]
fn timing_of_a_300_atom_water_cluster() {
    use std::time::Instant;
    let (mut z, mut pos, mut frag) = water_box(5);
    z.truncate(300);
    pos.truncate(300);
    frag.truncate(300);
    let model = ShellffModel::build(
        &z,
        &pos,
        &frag,
        &vec![0.0; z.len()],
        None,
        None,
        ShellOptions::default(),
        Some(IntraOptions::default()),
    )
    .unwrap();
    let bohr = to_bohr(&pos);
    let best = |f: &mut dyn FnMut()| {
        (0..5)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .fold(f64::INFINITY, f64::min)
    };
    let (sys, opts) = (&model.system, &model.options);
    let sol = super::ssqe::solve(sys, &bohr, opts, None).unwrap();
    println!(
        "solve     {:6.2} ms ({} PCG iterations)",
        best(&mut || {
            super::ssqe::solve(sys, &bohr, opts, None).unwrap();
        }),
        sol.stats.pcg_iterations
    );
    println!(
        "gradient  {:6.2} ms",
        best(&mut || {
            super::ssqe::gradient(sys, &sol);
        })
    );
    println!(
        "isolated  {:6.2} ms",
        best(&mut || {
            super::reference::isolated_reference(sys, &bohr, opts).unwrap();
        })
    );
    println!(
        "pairwise  {:6.2} ms",
        best(&mut || {
            let mut g = vec![[0.0; 3]; bohr.len()];
            super::pairwise::pair_terms(sys, &bohr, opts, &mut g);
        })
    );
    println!(
        "total     {:6.2} ms",
        best(&mut || {
            model.eval(&pos).unwrap();
        })
    );
}
