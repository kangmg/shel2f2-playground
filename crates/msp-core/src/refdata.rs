//! Per-element reference data and the Stage-0 "minimal" descriptor formulas that qdock-lite
//! placement needs (alpha0, C6, Pauli exponents, solvent footprint).
//!
//! Ported from multi-step-reactions-harness `services/microsolv/microsolv/reference_data.py`
//! (`D4_ALPHA0`, `D4_C6_REF`, `compute_fractional_cn`, `compute_pauli_exponents`) and
//! `services/microsolv/microsolv/solvents.py` (`_compute_vdw_area_and_volume`,
//! `get_cached_solvent_shell_metrics` -> `d_occ_A`), MIT.

use crate::multipole_gk::{covalent_radius as covalent_radius_ref, vdw_radius};

/// D4 reference static dipole polarizability alpha0 (bohr^3); 24.0 for unlisted elements.
pub fn ref_alpha0(z: i32) -> f64 {
    match z {
        1 => 2.75, 2 => 1.38, 3 => 24.0, 4 => 12.0, 5 => 13.5, 6 => 9.8, 7 => 7.4, 8 => 5.4,
        9 => 3.8, 10 => 2.67, 11 => 28.0, 12 => 20.0, 13 => 24.0, 14 => 22.0, 15 => 19.5,
        16 => 18.0, 17 => 14.6, 18 => 11.08, 19 => 38.0, 20 => 32.0, 21 => 35.0, 22 => 32.0,
        23 => 30.0, 24 => 28.0, 25 => 28.0, 26 => 26.0, 27 => 25.0, 28 => 24.0, 29 => 22.0,
        30 => 21.0, 31 => 26.0, 32 => 25.0, 33 => 24.0, 34 => 23.0, 35 => 20.5, 36 => 16.74,
        37 => 44.0, 38 => 38.0, 42 => 34.0, 44 => 30.0, 45 => 29.0, 46 => 26.0, 47 => 26.0,
        50 => 32.0, 53 => 32.0, 55 => 52.0, 56 => 46.0, 74 => 36.0, 77 => 30.0, 78 => 29.0,
        79 => 28.0, 80 => 25.0,
        _ => 24.0,
    }
}

/// D4 reference homonuclear C6 (hartree bohr^6); 90.0 for unlisted elements.
pub fn ref_c6(z: i32) -> f64 {
    match z {
        1 => 2.8, 2 => 1.46, 3 => 45.0, 4 => 35.0, 5 => 38.0, 6 => 26.0, 7 => 18.0, 8 => 12.5,
        9 => 8.5, 10 => 6.38, 11 => 62.0, 12 => 58.0, 13 => 75.0, 14 => 85.0, 15 => 72.0,
        16 => 68.0, 17 => 55.0, 18 => 64.3, 19 => 110.0, 20 => 115.0, 22 => 130.0, 24 => 115.0,
        25 => 115.0, 26 => 108.0, 27 => 102.0, 28 => 98.0, 29 => 92.0, 30 => 85.0, 33 => 105.0,
        34 => 108.0, 35 => 102.0, 36 => 129.6, 37 => 150.0, 42 => 165.0, 44 => 148.0,
        45 => 142.0, 46 => 130.0, 47 => 128.0, 50 => 175.0, 53 => 185.0, 55 => 210.0,
        74 => 195.0, 77 => 172.0, 78 => 165.0, 79 => 162.0,
        _ => 90.0,
    }
}

/// D3/D4-style smooth fractional coordination number (`compute_fractional_cn`).
pub fn fractional_cn(z: &[i32], pos: &[[f64; 3]]) -> Vec<f64> {
    let n = z.len();
    let mut cn = vec![0.0; n];
    if n <= 1 {
        return cn;
    }
    let rcov: Vec<f64> = z.iter().map(|&zi| covalent_radius_ref(zi)).collect();
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let d = dist(pos[i], pos[j]);
            let d = if d > 1e-8 { d } else { 1.0 };
            let ratio = (rcov[i] + rcov[j]) * (4.0 / 3.0) / d;
            cn[i] += 1.0 / (1.0 + (-16.0 * (ratio - 1.0)).exp());
        }
    }
    cn
}

/// STO-4G Pauli decay exponents (bohr^-1) from alpha0 and CN (`compute_pauli_exponents`).
pub fn pauli_exponents(z: &[i32], alpha0: &[f64], cn: &[f64]) -> Vec<f64> {
    z.iter()
        .zip(alpha0)
        .zip(cn)
        .map(|((&zi, &a), &c)| {
            let base = 2.05 * a.clamp(0.5, 120.0).powf(-0.22) * (1.0 + 0.035 * c.clamp(0.0, 8.0));
            if zi == 1 {
                (base * 1.15).clamp(1.45, 2.2)
            } else {
                base.clamp(0.75, 2.1)
            }
        })
        .collect()
}

/// Minimal descriptor of one molecule for qdock: `(alpha0, c6, pauli_exp)`.
pub fn descriptor(z: &[i32], pos: &[[f64; 3]]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let alpha0: Vec<f64> = z.iter().map(|&zi| ref_alpha0(zi)).collect();
    let c6: Vec<f64> = z.iter().map(|&zi| ref_c6(zi)).collect();
    let cn = fractional_cn(z, pos);
    let exp = pauli_exponents(z, &alpha0, &cn);
    (alpha0, c6, exp)
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// `_fibonacci_sphere_pts(n)` of `solvents.py`.
fn fibonacci_sphere(n: usize) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let idx = i as f64 + 0.5;
            let phi = (1.0 - 2.0 * idx / n as f64).acos();
            let theta = std::f64::consts::PI * (1.0 + 5.0_f64.sqrt()) * idx;
            [phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos()]
        })
        .collect()
}

/// 64-point Fibonacci VdW surface area (A^2) and Gauss-divergence volume (A^3).
pub fn vdw_area_and_volume(z: &[i32], pos: &[[f64; 3]]) -> (f64, f64) {
    let n = z.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let com = centroid(pos);
    let c: Vec<[f64; 3]> = pos
        .iter()
        .map(|p| [p[0] - com[0], p[1] - com[1], p[2] - com[2]])
        .collect();
    let radii: Vec<f64> = z.iter().map(|&zi| vdw_radius(zi)).collect();
    let sphere = fibonacci_sphere(64);
    let (mut area, mut vol) = (0.0, 0.0);
    for i in 0..n {
        let ri = radii[i];
        let w = 4.0 * std::f64::consts::PI * ri * ri / sphere.len() as f64;
        for u in &sphere {
            let pt = [c[i][0] + ri * u[0], c[i][1] + ri * u[1], c[i][2] + ri * u[2]];
            let exposed = (0..n).all(|j| {
                j == i || dist(c[i], c[j]) > ri + radii[j] || dist(pt, c[j]) >= radii[j]
            });
            if exposed {
                area += w;
                vol += (w / 3.0) * (c[i][0] * u[0] + c[i][1] * u[1] + c[i][2] * u[2] + ri);
            }
        }
    }
    (area, vol.max(1.0))
}

pub fn centroid(pos: &[[f64; 3]]) -> [f64; 3] {
    let n = pos.len().max(1) as f64;
    let mut c = [0.0; 3];
    for p in pos {
        for k in 0..3 {
            c[k] += p[k] / n;
        }
    }
    c
}

/// Protic solvent: an H bonded (covalent radii) to N, O or F.
pub fn is_protic(z: &[i32], pos: &[[f64; 3]]) -> bool {
    (0..z.len()).any(|h| {
        z[h] == 1
            && (0..z.len()).any(|a| {
                matches!(z[a], 7 | 8 | 9)
                    && dist(pos[h], pos[a])
                        <= 1.25 * (covalent_radius_ref(1) + covalent_radius_ref(z[a]))
            })
    })
}

/// Solvent occupancy distance `d_occ_A` of the harness solvent shell metrics, capped at 4.2 A
/// as in the fixed-count placement path.
pub fn solvent_d_occ(z: &[i32], pos: &[[f64; 3]]) -> f64 {
    let (_, vol) = vdw_area_and_volume(z, pos);
    let r_vol = (3.0 * vol / (4.0 * std::f64::consts::PI)).cbrt();
    let r_probe = (if is_protic(z, pos) { 0.85 } else { 0.90 } * r_vol).max(1.40);
    let d_solv = 2.0 * r_probe;
    (0.88 * d_solv).max(2.55).min(4.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_descriptor_is_sane() {
        let z = [8, 1, 1];
        let pos = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]];
        let (a0, c6, ex) = descriptor(&z, &pos);
        assert_eq!(a0, vec![5.4, 2.75, 2.75]);
        assert_eq!(c6, vec![12.5, 2.8, 2.8]);
        assert!(ex.iter().all(|e| (0.75..=2.2).contains(e)));
        let (area, vol) = vdw_area_and_volume(&z, &pos);
        assert!(area > 20.0 && area < 60.0, "{area}");
        assert!(vol > 10.0 && vol < 40.0, "{vol}");
        let d = solvent_d_occ(&z, &pos);
        assert!((2.55..=4.2).contains(&d));
        assert!(is_protic(&z, &pos));
    }
}
