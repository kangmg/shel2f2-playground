//! Pairwise terms: density-overlap exchange repulsion and Tang-Toennies damped C6/C8
//! dispersion. [`pair_terms`] sums them over atoms of different fragments; the same pair
//! function serves the intramolecular 1-4 / 1-5+ pairs (see `intra.rs`). Both share the
//! range parameter `B_ij = sqrt(a_i a_j)` with the charge functional.

use super::kernels::{overlap, tang_toennies};
use super::params::{ShellOptions, ShellSystem};

/// Pairwise energies (hartree).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairEnergies {
    pub exchange_repulsion: f64,
    pub dispersion: f64,
}

/// `(E_xr, E_disp, d(E_xr + E_disp)/dr)` of one atom pair at distance `r` (bohr):
/// `E_xr = K_i K_j S(B r)` and `E_disp = -sum_{n=6,8} s_n f_n^TT(B r) C_n / r^n`.
pub fn pair_energy(
    sys: &ShellSystem,
    opts: &ShellOptions,
    i: usize,
    j: usize,
    r: f64,
) -> (f64, f64, f64) {
    let r2 = r * r;
    let width = (sys.slater_a[i] * sys.slater_a[j]).sqrt();
    let x = width * r;

    let amplitude = sys.rep_k[i] * sys.rep_k[j];
    let (s, ds_dx) = overlap(x);
    let mut radial = amplitude * ds_dx * width;

    let c6_pair = (sys.c6[i] * sys.c6[j]).sqrt();
    let c6 = opts.s6 * c6_pair;
    let c8 = opts.s8 * 3.0 * c6_pair * sys.sqrt_q[i] * sys.sqrt_q[j];
    let r6 = r2 * r2 * r2;
    let r8 = r6 * r2;
    let (f6, df6) = tang_toennies(6, x);
    let (f8, df8) = tang_toennies(8, x);
    radial -= (df6 * width - 6.0 * f6 / r) * c6 / r6 + (df8 * width - 8.0 * f8 / r) * c8 / r8;
    (amplitude * s, -(f6 * c6 / r6 + f8 * c8 / r8), radial)
}

/// Sum [`pair_energy`] over all pairs of different fragments, adding `dE/dR` to `grad`.
pub fn pair_terms(
    sys: &ShellSystem,
    pos: &[[f64; 3]],
    opts: &ShellOptions,
    grad: &mut [[f64; 3]],
) -> PairEnergies {
    let n = sys.n_atoms();
    #[cfg(feature = "rayon")]
    if n >= 256 {
        use rayon::prelude::*;
        let n_chunks = 16usize;
        let step = n.div_ceil(n_chunks);
        let ranges: Vec<(usize, usize)> = (0..n_chunks)
            .filter_map(|c| {
                let s = c * step;
                (s < n).then_some((s, ((c + 1) * step).min(n)))
            })
            .collect();
        let parts: Vec<(PairEnergies, Vec<[f64; 3]>)> = crate::run_in_rayon_pool(|| {
            ranges
                .into_par_iter()
                .map(|(r0, r1)| {
                    let mut loc_e = PairEnergies::default();
                    let mut loc_g = vec![[0.0; 3]; n];
                    for i in r0..r1 {
                        for j in (i + 1)..n {
                            if sys.frag[i] == sys.frag[j] {
                                continue;
                            }
                            let d = [
                                pos[i][0] - pos[j][0],
                                pos[i][1] - pos[j][1],
                                pos[i][2] - pos[j][2],
                            ];
                            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                            let (e_xr, e_disp, radial) = pair_energy(sys, opts, i, j, r);
                            loc_e.exchange_repulsion += e_xr;
                            loc_e.dispersion += e_disp;
                            for k in 0..3 {
                                let gk = radial * d[k] / r;
                                loc_g[i][k] += gk;
                                loc_g[j][k] -= gk;
                            }
                        }
                    }
                    (loc_e, loc_g)
                })
                .collect()
        });
        let mut out = PairEnergies::default();
        for (pe, lg) in parts {
            out.exchange_repulsion += pe.exchange_repulsion;
            out.dispersion += pe.dispersion;
            for (g, src) in grad.iter_mut().zip(&lg) {
                g[0] += src[0];
                g[1] += src[1];
                g[2] += src[2];
            }
        }
        return out;
    }

    let mut out = PairEnergies::default();
    for i in 0..n {
        for j in (i + 1)..n {
            if sys.frag[i] == sys.frag[j] {
                continue;
            }
            let d = [
                pos[i][0] - pos[j][0],
                pos[i][1] - pos[j][1],
                pos[i][2] - pos[j][2],
            ];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let (e_xr, e_disp, radial) = pair_energy(sys, opts, i, j, r);
            out.exchange_repulsion += e_xr;
            out.dispersion += e_disp;
            for k in 0..3 {
                let gk = radial * d[k] / r;
                grad[i][k] += gk;
                grad[j][k] -= gk;
            }
        }
    }
    out
}
