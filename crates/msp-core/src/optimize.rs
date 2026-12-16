//! Small generic L-BFGS over Cartesian coordinates (Angstrom, eV), ASE-style: two-loop
//! recursion, initial inverse Hessian `1/alpha` (alpha = 70 eV/A^2), the step scaled so that no
//! atom moves more than `max_step`, and an energy safeguard (step halving and memory reset when
//! the energy rises).

use std::collections::VecDeque;

/// Energy and forces at a geometry.
pub struct Eval {
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
}

/// Largest per-atom force norm.
pub fn fmax_of(forces: &[[f64; 3]]) -> f64 {
    forces
        .iter()
        .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
        .fold(0.0, f64::max)
}

#[derive(Clone, Copy, Debug)]
pub struct LbfgsOptions {
    pub memory: usize,
    /// Largest displacement of one atom per step (Angstrom).
    pub max_step: f64,
    /// Initial Hessian guess (eV/A^2).
    pub alpha: f64,
    /// Energy rise (eV) tolerated before a step is halved.
    pub energy_tol: f64,
    /// Step halvings tried before an uphill step is accepted anyway.
    pub max_backtrack: usize,
}

impl Default for LbfgsOptions {
    fn default() -> Self {
        Self {
            memory: 20,
            max_step: 0.2,
            alpha: 70.0,
            energy_tol: 1e-4,
            max_backtrack: 4,
        }
    }
}

/// L-BFGS state; `step` advances one iteration.
pub struct Lbfgs<F>
where
    F: FnMut(&[[f64; 3]]) -> Result<Eval, String>,
{
    f: F,
    pub opts: LbfgsOptions,
    pub pos: Vec<[f64; 3]>,
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
    pub steps: usize,
    pub n_evals: usize,
    s_hist: VecDeque<Vec<f64>>,
    y_hist: VecDeque<Vec<f64>>,
    rho_hist: VecDeque<f64>,
}

fn flat(v: &[[f64; 3]]) -> Vec<f64> {
    v.iter().flatten().copied().collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl<F> Lbfgs<F>
where
    F: FnMut(&[[f64; 3]]) -> Result<Eval, String>,
{
    pub fn new(mut f: F, pos: Vec<[f64; 3]>, opts: LbfgsOptions) -> Result<Self, String> {
        let e = f(&pos)?;
        Ok(Self {
            f,
            opts,
            pos,
            energy: e.energy,
            forces: e.forces,
            steps: 0,
            n_evals: 1,
            s_hist: VecDeque::new(),
            y_hist: VecDeque::new(),
            rho_hist: VecDeque::new(),
        })
    }

    pub fn fmax(&self) -> f64 {
        fmax_of(&self.forces)
    }

    fn reset(&mut self) {
        self.s_hist.clear();
        self.y_hist.clear();
        self.rho_hist.clear();
    }

    /// Search direction `-H g` (g = -forces).
    fn direction(&self) -> Vec<f64> {
        let mut q: Vec<f64> = flat(&self.forces).iter().map(|x| -x).collect();
        let m = self.s_hist.len();
        let mut a = vec![0.0; m];
        for i in (0..m).rev() {
            a[i] = self.rho_hist[i] * dot(&self.s_hist[i], &q);
            for (qk, yk) in q.iter_mut().zip(&self.y_hist[i]) {
                *qk -= a[i] * yk;
            }
        }
        let h0 = if m > 0 {
            let y = &self.y_hist[m - 1];
            let s = &self.s_hist[m - 1];
            (dot(s, y) / dot(y, y)).clamp(0.1 / self.opts.alpha, 10.0 / self.opts.alpha)
        } else {
            1.0 / self.opts.alpha
        };
        for qk in q.iter_mut() {
            *qk *= h0;
        }
        for i in 0..m {
            let b = self.rho_hist[i] * dot(&self.y_hist[i], &q);
            for (qk, sk) in q.iter_mut().zip(&self.s_hist[i]) {
                *qk += sk * (a[i] - b);
            }
        }
        q.iter().map(|x| -x).collect()
    }

    /// One iteration. Errors of the energy function propagate.
    pub fn step(&mut self) -> Result<(), String> {
        let g: Vec<f64> = flat(&self.forces).iter().map(|x| -x).collect();
        let mut d = self.direction();
        if dot(&d, &g) >= 0.0 {
            self.reset();
            d = g.iter().map(|x| -x / self.opts.alpha).collect();
        }
        let longest = d
            .chunks(3)
            .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
            .fold(0.0, f64::max);
        if longest > self.opts.max_step {
            let s = self.opts.max_step / longest;
            d.iter_mut().for_each(|x| *x *= s);
        }
        let mut scale = 1.0;
        let mut tries = 0;
        let (new_pos, new_eval) = loop {
            let trial: Vec<[f64; 3]> = self
                .pos
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    [
                        p[0] + scale * d[3 * i],
                        p[1] + scale * d[3 * i + 1],
                        p[2] + scale * d[3 * i + 2],
                    ]
                })
                .collect();
            let e = (self.f)(&trial);
            self.n_evals += 1;
            match e {
                Ok(ev)
                    if ev.energy.is_finite()
                        && (ev.energy <= self.energy + self.opts.energy_tol
                            || tries >= self.opts.max_backtrack) =>
                {
                    break (trial, ev)
                }
                Err(err) if tries >= self.opts.max_backtrack => return Err(err),
                _ => {
                    tries += 1;
                    scale *= 0.5;
                    self.reset();
                }
            }
        };
        let s: Vec<f64> = flat(&new_pos)
            .iter()
            .zip(flat(&self.pos))
            .map(|(a, b)| a - b)
            .collect();
        let y: Vec<f64> = flat(&new_eval.forces)
            .iter()
            .zip(flat(&self.forces))
            .map(|(fnew, fold)| -(fnew - fold))
            .collect();
        let sy = dot(&s, &y);
        if sy > 1e-12 {
            if self.s_hist.len() == self.opts.memory {
                self.s_hist.pop_front();
                self.y_hist.pop_front();
                self.rho_hist.pop_front();
            }
            self.s_hist.push_back(s);
            self.y_hist.push_back(y);
            self.rho_hist.push_back(1.0 / sy);
        }
        self.pos = new_pos;
        self.energy = new_eval.energy;
        self.forces = new_eval.forces;
        self.steps += 1;
        Ok(())
    }
}

/// Result of [`minimize`].
#[derive(Clone, Debug)]
pub struct MinimizeResult {
    pub pos: Vec<[f64; 3]>,
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
    pub steps: usize,
    pub converged: bool,
    pub fmax: f64,
}

/// Run L-BFGS until `fmax` or `max_steps`.
pub fn minimize<F>(
    f: F,
    pos: Vec<[f64; 3]>,
    fmax: f64,
    max_steps: usize,
    opts: LbfgsOptions,
) -> Result<MinimizeResult, String>
where
    F: FnMut(&[[f64; 3]]) -> Result<Eval, String>,
{
    let mut opt = Lbfgs::new(f, pos, opts)?;
    while opt.fmax() > fmax && opt.steps < max_steps {
        opt.step()?;
    }
    let fm = opt.fmax();
    Ok(MinimizeResult {
        converged: fm <= fmax,
        fmax: fm,
        steps: opt.steps,
        energy: opt.energy,
        forces: opt.forces,
        pos: opt.pos,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Anisotropic quadratic plus a quartic term: converges from a displaced start.
    #[test]
    fn minimizes_quartic_bowl() {
        let f = |p: &[[f64; 3]]| -> Result<Eval, String> {
            let k = [1.0, 5.0, 20.0];
            let mut e = 0.0;
            let mut forces = vec![[0.0; 3]; p.len()];
            for (i, x) in p.iter().enumerate() {
                for c in 0..3 {
                    let v = x[c] - 0.3 * i as f64;
                    e += 0.5 * k[c] * v * v + 0.1 * v.powi(4);
                    forces[i][c] = -(k[c] * v + 0.4 * v.powi(3));
                }
            }
            Ok(Eval { energy: e, forces })
        };
        let r = minimize(f, vec![[1.0, -1.0, 0.5], [2.0, 0.0, -0.7]], 1e-6, 500, LbfgsOptions::default())
            .unwrap();
        assert!(r.converged, "fmax {}", r.fmax);
        assert!(r.energy.abs() < 1e-10);
    }
}
