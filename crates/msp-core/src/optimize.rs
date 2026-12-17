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
    /// Probe internal Hessian curvature at stationary points to escape symmetry-trapped saddles.
    pub escape_saddles: bool,
}

impl Default for LbfgsOptions {
    fn default() -> Self {
        Self {
            memory: 20,
            max_step: 0.2,
            alpha: 70.0,
            energy_tol: 1e-4,
            max_backtrack: 4,
            escape_saddles: true,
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
        for (i, &ai) in a.iter().enumerate().take(m) {
            let b = self.rho_hist[i] * dot(&self.y_hist[i], &q);
            for (qk, sk) in q.iter_mut().zip(&self.s_hist[i]) {
                *qk += sk * (ai - b);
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

    /// Detect a symmetry-trapped saddle point via matrix-free internal-coordinate Lanczos +
    /// locally optimal conjugate-gradient (LOBPCG) refinement and, when one or more internal
    /// Hessian eigenvalues lie below `curvature_tol` (eV/A^2), step downhill along a
    /// symmetry-breaking combination of the negative-curvature modes.
    pub fn try_escape_saddle(&mut self, curvature_tol: f64) -> Result<bool, String> {
        let n = self.pos.len();
        if n < 2 {
            return Ok(false);
        }
        let n3 = 3 * n;
        let tr = tr_orthonormal_basis(&self.pos);
        let n_int = n3.saturating_sub(tr.len());
        if n_int == 0 {
            return Ok(false);
        }

        // Deterministic symmetry-breaking seed vector projected into internal coordinates.
        let mut q0 = deterministic_seed(n3, 0x9E37_79B9_7F4A_7C15);
        project_out(&mut q0, &tr);
        if !normalize_vec(&mut q0) {
            return Ok(false);
        }

        let k_max = 256.min(n_int);
        let eps = 1.0e-3;
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k_max);
        let mut h_vecs: Vec<Vec<f64>> = Vec::with_capacity(k_max);
        basis.push(q0);

        for j in 0..k_max {
            let hv = self.hess_vec_internal(&basis[j], &tr, eps)?;
            let mut next = hv.clone();
            project_out(&mut next, &basis);
            project_out(&mut next, &basis); // second pass keeps Krylov basis orthogonal to machine precision
            h_vecs.push(hv);

            if j + 1 < k_max && normalize_vec(&mut next) {
                basis.push(next);
            } else {
                break;
            }
        }

        let m = basis.len();
        let mut diag = vec![0.0; m];
        let mut off = vec![0.0; m];
        for r in 0..m {
            diag[r] = dot(&basis[r], &h_vecs[r]);
            if r + 1 < m {
                off[r] = 0.5 * (dot(&basis[r], &h_vecs[r + 1]) + dot(&basis[r + 1], &h_vecs[r]));
            }
        }
        let pairs = tridiag_eigenpairs(&diag, &off);
        if pairs.is_empty() || !pairs[0].0.is_finite() {
            return Ok(false);
        }

        let lift = |y: &[f64]| -> Option<Vec<f64>> {
            let mut v = vec![0.0; n3];
            for (&yj, qj) in y.iter().zip(&basis) {
                for (vk, &qk) in v.iter_mut().zip(qj) {
                    *vk += yj * qk;
                }
            }
            project_out(&mut v, &tr);
            normalize_vec(&mut v).then_some(v)
        };

        let mut cand_dirs: Vec<Vec<f64>> = Vec::new();
        let neg: Vec<&(f64, Vec<f64>)> = pairs
            .iter()
            .filter(|(lam, _)| lam.is_finite() && *lam < curvature_tol)
            .take(16)
            .collect();

        if !neg.is_empty() {
            if neg.len() > 1 {
                // Incommensurate combination breaks all simultaneous rotor/umbrella saddles in 1 pass.
                let mut v_comb = vec![0.0; n3];
                for (idx, (_, y)) in neg.iter().enumerate() {
                    if let Some(vy) = lift(y) {
                        let w = if idx % 2 == 0 { 1.0 } else { -1.0 } / ((idx + 1) as f64).sqrt();
                        for ( dst, &src) in v_comb.iter_mut().zip(&vy) {
                            *dst += w * src;
                        }
                    }
                }
                project_out(&mut v_comb, &tr);
                if normalize_vec(&mut v_comb) {
                    cand_dirs.push(v_comb);
                }
            }
            if let Some(v0) = lift(&neg[0].1) {
                cand_dirs.push(v0);
            }
        } else if n_int > m {
            // For large systems (n_int > 256), unshifted Krylov focuses on stiff bond stretches (~100 eV/A^2)
            // and can miss small negative torsion eigenvalues (~ -1e-3 eV/A^2). Deflate converged positive
            // Ritz modes (residual <= 1e-2 * lam => <1% overlap with negative modes) and run matrix-free LOBPCG.
            let mut deflated = tr.clone();
            for (lam, y) in &pairs {
                if *lam > 1.0e-2 {
                    if let Some(vy) = lift(y) {
                        let mut h_vy = vec![0.0; n3];
                        for (&yj, hj) in y.iter().zip(&h_vecs) {
                            for (dst, &src) in h_vy.iter_mut().zip(hj) {
                                *dst += yj * src;
                            }
                        }
                        project_out(&mut h_vy, &tr);
                        let res_sq: f64 = h_vy
                            .iter()
                            .zip(&vy)
                            .map(|(hv_k, v_k)| {
                                let d = hv_k - *lam * v_k;
                                d * d
                            })
                            .sum();
                        if res_sq.sqrt() <= 1.0e-2 * *lam {
                            deflated.push(vy);
                        }
                    }
                }
            }
            let mut lobpcg_neg: Vec<Vec<f64>> = Vec::new();
            for pass in 0..2u64 {
                let mut v = deterministic_seed(n3, 0xD1B5_4A32_D192_ED03 ^ pass.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                if pass == 0 {
                    if let Some(v_soft) = lift(&pairs[0].1) {
                        for (vk, &sk) in v.iter_mut().zip(&v_soft) {
                            *vk = 0.7 * sk + 0.3 * *vk;
                        }
                    }
                }
                project_out(&mut v, &deflated);
                if !normalize_vec(&mut v) {
                    break;
                }
                if let Some((lam_ref, v_ref)) =
                    self.lobpcg_min_eigenpair(v, &tr, &deflated, eps, curvature_tol, 128)?
                {
                    if lam_ref.is_finite() && lam_ref < curvature_tol {
                        deflated.push(v_ref.clone());
                        lobpcg_neg.push(v_ref);
                        continue;
                    }
                }
                break;
            }
            if lobpcg_neg.len() > 1 {
                let mut v_comb = vec![0.0; n3];
                for (idx, vy) in lobpcg_neg.iter().enumerate() {
                    let w = if idx % 2 == 0 { 1.0 } else { -1.0 } / ((idx + 1) as f64).sqrt();
                    for (dst, &src) in v_comb.iter_mut().zip(vy) {
                        *dst += w * src;
                    }
                }
                project_out(&mut v_comb, &tr);
                if normalize_vec(&mut v_comb) {
                    cand_dirs.push(v_comb);
                }
            }
            if let Some(v0) = lobpcg_neg.into_iter().next() {
                cand_dirs.push(v0);
            }
        }

        if cand_dirs.is_empty() {
            return Ok(false);
        }

        let mut best: Option<(Vec<[f64; 3]>, Eval)> = None;
        for dir in &cand_dirs {
            for &sgn in &[1.0, -1.0] {
                for &amp in &[0.004, 0.01, 0.025, 0.06, 0.15, 0.30, 0.50, 0.75] {
                    let trial = displace(&self.pos, dir, sgn * amp);
                    if let Ok(ev) = (self.f)(&trial) {
                        self.n_evals += 1;
                        let ref_e = best.as_ref().map_or(self.energy - 1.0e-11, |b| b.1.energy);
                        if ev.energy.is_finite() && ev.energy < ref_e {
                            best = Some((trial, ev));
                        }
                    }
                }
            }
        }
        if let Some((new_pos, new_eval)) = best {
            self.pos = new_pos;
            self.energy = new_eval.energy;
            self.forces = new_eval.forces;
            self.steps += 1;
            self.reset();
            return Ok(true);
        }
        Ok(false)
    }

    fn hess_vec_internal(&mut self, q: &[f64], tr: &[Vec<f64>], eps: f64) -> Result<Vec<f64>, String> {
        let pos_p = displace(&self.pos, q, eps);
        let pos_m = displace(&self.pos, q, -eps);
        let ev_p = (self.f)(&pos_p)?;
        let ev_m = (self.f)(&pos_m)?;
        self.n_evals += 2;
        let fp = flat(&ev_p.forces);
        let fm = flat(&ev_m.forces);
        let mut hv: Vec<f64> = fp
            .iter()
            .zip(&fm)
            .map(|(a, b)| -(a - b) / (2.0 * eps))
            .collect();
        project_out(&mut hv, tr);
        Ok(hv)
    }

    /// Parameter-free locally optimal block-1 conjugate-gradient (LOBPCG) Rayleigh-quotient
    /// minimizer in internal coordinates (`2` force evaluations per iteration).
    fn lobpcg_min_eigenpair(
        &mut self,
        mut v: Vec<f64>,
        tr: &[Vec<f64>],
        deflated: &[Vec<f64>],
        eps: f64,
        curvature_tol: f64,
        max_iter: usize,
    ) -> Result<Option<(f64, Vec<f64>)>, String> {
        let mut hv = self.hess_vec_internal(&v, tr, eps)?;
        let mut lam = dot(&v, &hv);
        let mut p_prev: Option<(Vec<f64>, Vec<f64>)> = None;

        for iter in 0..max_iter {
            let mut r: Vec<f64> = hv.iter().zip(&v).map(|(h, x)| h - lam * x).collect();
            project_out(&mut r, deflated);
            let rnorm = dot(&r, &r).sqrt();
            if rnorm < 1.0e-8 || (iter >= 12 && lam < 2.0 * curvature_tol && rnorm < 5.0e-3) {
                break;
            }
            // Orthonormal trial basis U = [v, u, (optional p)] with known H*U
            let mut u = r;
            let cv = dot(&u, &v);
            for (uk, &vk) in u.iter_mut().zip(&v) {
                *uk -= cv * vk;
            }
            project_out(&mut u, deflated);
            if !normalize_vec(&mut u) {
                break;
            }
            let hu = self.hess_vec_internal(&u, tr, eps)?;

            let mut vecs = vec![v, u];
            let mut hvecs = vec![hv, hu];
            if let Some((mut p, mut hp)) = p_prev.take() {
                // Orthonormalize p against [v, u] carrying hp = H*p along by linearity
                for idx in 0..2 {
                    let c = dot(&p, &vecs[idx]);
                    for (pk, &bk) in p.iter_mut().zip(&vecs[idx]) {
                        *pk -= c * bk;
                    }
                    for (hpk, &hbk) in hp.iter_mut().zip(&hvecs[idx]) {
                        *hpk -= c * hbk;
                    }
                }
                let pn = dot(&p, &p).sqrt();
                if pn > 1.0e-8 {
                    for pk in &mut p {
                        *pk /= pn;
                    }
                    for hpk in &mut hp {
                        *hpk /= pn;
                    }
                    vecs.push(p);
                    hvecs.push(hp);
                }
            }
            let dim = vecs.len();
            let mut small = vec![vec![0.0; dim]; dim];
            for a in 0..dim {
                for b in a..dim {
                    let val = 0.5 * (dot(&vecs[a], &hvecs[b]) + dot(&vecs[b], &hvecs[a]));
                    small[a][b] = val;
                    small[b][a] = val;
                }
            }
            let sp = eigenpairs_sym(&small);
            let (new_lam, coeffs) = &sp[0];
            let n3 = vecs[0].len();
            let mut new_v = vec![0.0; n3];
            let mut new_hv = vec![0.0; n3];
            for (c, (vec_i, hvec_i)) in coeffs.iter().zip(vecs.iter().zip(&hvecs)) {
                for k in 0..n3 {
                    new_v[k] += c * vec_i[k];
                    new_hv[k] += c * hvec_i[k];
                }
            }
            let vn = dot(&new_v, &new_v).sqrt();
            if vn < 1.0e-12 {
                return Ok(None);
            }
            for k in 0..n3 {
                new_v[k] /= vn;
                new_hv[k] /= vn;
            }
            // Conjugate search direction p = c_1 u (+ c_2 p_old)
            let mut p_dir = vec![0.0; n3];
            let mut hp_dir = vec![0.0; n3];
            for idx in 1..dim {
                let c = coeffs[idx];
                for k in 0..n3 {
                    p_dir[k] += c * vecs[idx][k];
                    hp_dir[k] += c * hvecs[idx][k];
                }
            }
            p_prev = Some((p_dir, hp_dir));
            lam = *new_lam;
            v = new_v;
            hv = new_hv;
        }
        Ok(Some((lam, v)))
    }
}

fn deterministic_seed(n3: usize, mut state: u64) -> Vec<f64> {
    let mut out = vec![0.0; n3];
    for val in &mut out {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        *val = (z as f64 / u64::MAX as f64) - 0.5;
    }
    out
}

fn normalize_vec(v: &mut [f64]) -> bool {
    let nrm = dot(v, v).sqrt();
    if nrm > 1.0e-10 {
        for x in v {
            *x /= nrm;
        }
        true
    } else {
        false
    }
}

fn displace(pos: &[[f64; 3]], dir: &[f64], scale: f64) -> Vec<[f64; 3]> {
    pos.iter()
        .enumerate()
        .map(|(i, p)| {
            [
                p[0] + scale * dir[3 * i],
                p[1] + scale * dir[3 * i + 1],
                p[2] + scale * dir[3 * i + 2],
            ]
        })
        .collect()
}

fn project_out(v: &mut [f64], basis: &[Vec<f64>]) {
    for b in basis {
        let c = dot(v, b);
        for (vk, &bk) in v.iter_mut().zip(b) {
            *vk -= c * bk;
        }
    }
}

fn tr_orthonormal_basis(pos: &[[f64; 3]]) -> Vec<Vec<f64>> {
    let n = pos.len();
    if n == 0 {
        return Vec::new();
    }
    let inv_n = 1.0 / n as f64;
    let mut com = [0.0; 3];
    for p in pos {
        com[0] += p[0] * inv_n;
        com[1] += p[1] * inv_n;
        com[2] += p[2] * inv_n;
    }
    let mut raw: Vec<Vec<f64>> = Vec::with_capacity(6);
    for axis in 0..3 {
        let mut v = vec![0.0; 3 * n];
        for i in 0..n {
            v[3 * i + axis] = 1.0;
        }
        raw.push(v);
    }
    for axis in 0..3 {
        let mut v = vec![0.0; 3 * n];
        for (i, p) in pos.iter().enumerate() {
            let r = [p[0] - com[0], p[1] - com[1], p[2] - com[2]];
            let cr = match axis {
                0 => [0.0, -r[2], r[1]],
                1 => [r[2], 0.0, -r[0]],
                _ => [-r[1], r[0], 0.0],
            };
            v[3 * i] = cr[0];
            v[3 * i + 1] = cr[1];
            v[3 * i + 2] = cr[2];
        }
        raw.push(v);
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(6);
    for mut v in raw {
        project_out(&mut v, &basis);
        let nrm = dot(&v, &v).sqrt();
        if nrm > 1e-6 {
            for x in &mut v {
                *x /= nrm;
            }
            basis.push(v);
        }
    }
    basis
}

/// Implicit Wilkinson-shift QL eigensolver (`tql2`) for symmetric tridiagonal matrices (`O(m^2)`).
fn tridiag_eigenpairs(diag: &[f64], off_sub: &[f64]) -> Vec<(f64, Vec<f64>)> {
    let n = diag.len();
    if n == 0 {
        return Vec::new();
    }
    let mut d = diag.to_vec();
    let mut e = off_sub.to_vec();
    e[n - 1] = 0.0;
    let mut z = vec![vec![0.0; n]; n];
    for (i, row) in z.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= 1.0e-15 * dd.max(1.0e-30) {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut underflow = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r_i = f.hypot(g);
                e[i + 1] = r_i;
                if r_i == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r_i;
                c = g / r_i;
                g = d[i + 1] - p;
                let r_shift = (d[i] - g) * s + 2.0 * c * b;
                p = s * r_shift;
                d[i + 1] = g + p;
                g = c * r_shift - b;
                for row in &mut z {
                    let zi1 = row[i + 1];
                    let zi = row[i];
                    row[i + 1] = s * zi + c * zi1;
                    row[i] = c * zi - s * zi1;
                }
            }
            if !underflow {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    let mut out: Vec<(f64, Vec<f64>)> = (0..n)
        .map(|col| (d[col], (0..n).map(|r| z[r][col]).collect()))
        .collect();
    out.sort_by(|x, y| x.0.total_cmp(&y.0));
    out
}

fn eigenpairs_sym(mat: &[Vec<f64>]) -> Vec<(f64, Vec<f64>)> {
    let m = mat.len();
    let mut a = mat.to_vec();
    let mut v = vec![vec![0.0; m]; m];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..35 {
        let mut max_off = 0.0_f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p][q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() <= 1.0e-14 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in &mut a {
                    let (arp, arq) = (row[p], row[q]);
                    row[p] = c * arp - s * arq;
                    row[q] = s * arp + c * arq;
                }
                let (row_p, row_q) = (a[p].clone(), a[q].clone());
                for k in 0..m {
                    a[p][k] = c * row_p[k] - s * row_q[k];
                    a[q][k] = s * row_p[k] + c * row_q[k];
                }
                for row in &mut v {
                    let (vrp, vrq) = (row[p], row[q]);
                    row[p] = c * vrp - s * vrq;
                    row[q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1.0e-13 {
            break;
        }
    }
    let mut out: Vec<(f64, Vec<f64>)> = (0..m)
        .map(|col| (a[col][col], (0..m).map(|r| v[r][col]).collect()))
        .collect();
    out.sort_by(|x, y| x.0.total_cmp(&y.0));
    out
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

/// Run L-BFGS until `fmax` or `max_steps` (escaping symmetry-trapped saddle points when `opts.escape_saddles`).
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
    let mut eff_fmax = fmax;
    let mut escapes = 0usize;
    let post_escape_tol = 5.0e-4;
    loop {
        while opt.fmax() > eff_fmax && opt.steps < max_steps {
            opt.step()?;
        }
        if opts.escape_saddles
            && opt.fmax() <= eff_fmax
            && opt.steps < max_steps
            && escapes < 6
            && opt.try_escape_saddle(-2.0e-4)?
        {
            escapes += 1;
            eff_fmax = eff_fmax.min(post_escape_tol);
            continue;
        }
        break;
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

    /// Symmetry-trapped internal saddle (`fmax == 0` at start, D3h planar 4-atom umbrella transition state):
    /// escapes to the C3v pyramidal global minimum.
    #[test]
    fn escapes_symmetry_trapped_internal_saddle() {
        let f = |p: &[[f64; 3]]| -> Result<Eval, String> {
            let mut e = 0.0;
            let mut forces = vec![[0.0; 3]; 4];
            for j in 1..4 {
                let d = [p[j][0] - p[0][0], p[j][1] - p[0][1], p[j][2] - p[0][2]];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let dr = r - 1.0;
                e += 10.0 * dr * dr;
                let g = 20.0 * dr / r;
                for c in 0..3 {
                    forces[j][c] -= g * d[c];
                    forces[0][c] += g * d[c];
                }
            }
            for (a, b) in [(1usize, 2usize), (2, 3), (3, 1)] {
                let d = [p[a][0] - p[b][0], p[a][1] - p[b][1], p[a][2] - p[b][2]];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let dr = r - 3.0_f64.sqrt();
                e += 2.0 * dr * dr;
                let g = 4.0 * dr / r;
                for c in 0..3 {
                    forces[a][c] -= g * d[c];
                    forces[b][c] += g * d[c];
                }
            }
            // Rotation- & translation-invariant signed pyramidal volume `u = ((r1-r0) x (r2-r0)) . (r3-r0)`:
            let d1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
            let d2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
            let d3 = [p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2]];
            let c12 = [
                d1[1] * d2[2] - d1[2] * d2[1],
                d1[2] * d2[0] - d1[0] * d2[2],
                d1[0] * d2[1] - d1[1] * d2[0],
            ];
            let c23 = [
                d2[1] * d3[2] - d2[2] * d3[1],
                d2[2] * d3[0] - d2[0] * d3[2],
                d2[0] * d3[1] - d2[1] * d3[0],
            ];
            let c31 = [
                d3[1] * d1[2] - d3[2] * d1[1],
                d3[2] * d1[0] - d3[0] * d1[2],
                d3[0] * d1[1] - d3[1] * d1[0],
            ];
            let u = c12[0] * d3[0] + c12[1] * d3[1] + c12[2] * d3[2];
            e += -2.0 * u * u + 4.0 * u.powi(4);
            let du = -4.0 * u + 16.0 * u.powi(3);
            for c in 0..3 {
                forces[1][c] -= du * c23[c];
                forces[2][c] -= du * c31[c];
                forces[3][c] -= du * c12[c];
                forces[0][c] += du * (c23[c] + c31[c] + c12[c]);
            }
            Ok(Eval { energy: e, forces })
        };
        let s3_2 = 0.5 * 3.0_f64.sqrt();
        let saddle_start = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-0.5, s3_2, 0.0],
            [-0.5, -s3_2, 0.0],
        ];
        assert!(fmax_of(&f(&saddle_start).unwrap().forces) < 1e-10);
        let r = minimize(f, saddle_start.clone(), 1e-4, 400, LbfgsOptions::default()).unwrap();
        assert!(r.converged);
        assert!(r.energy < -0.05, "expected saddle escape, got E={}", r.energy);

        // Also escapes when called with the default loose fmax = 0.05 (playground "Optimise" default):
        let r_loose = minimize(f, saddle_start, 0.05, 400, LbfgsOptions::default()).unwrap();
        assert!(r_loose.converged);
        assert!(r_loose.energy < -0.05, "expected saddle escape at fmax=0.05, got E={}", r_loose.energy);
    }

    /// High-dimensional (96-atom = 32-trimer 3D cluster, `n_int = 282 > 256`) multi-saddle system
    /// with stiff +90 eV/A^2 intramolecular bond stretches, soft intermolecular modes, and two
    /// simultaneous small negative internal eigenvalues: escapes both saddles via Krylov + deflated LOBPCG.
    #[test]
    fn escapes_high_dimensional_multi_mode_saddle() {
        let f = |p: &[[f64; 3]]| -> Result<Eval, String> {
            let n_mol = p.len() / 3;
            let mut e = 0.0;
            let mut forces = vec![[0.0; 3]; p.len()];
            for m in 0..n_mol {
                let i0 = 3 * m;
                let i1 = i0 + 1;
                let i2 = i0 + 2;
                // Two stiff intramolecular bonds (0-1 and 0-2, k = 90 eV/A^2, r0 = 1.0 A):
                for b in [i1, i2] {
                    let d = [p[b][0] - p[i0][0], p[b][1] - p[i0][1], p[b][2] - p[i0][2]];
                    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
                    let dr = r - 1.0;
                    e += 45.0 * dr * dr;
                    let g = 90.0 * dr / r;
                    for c in 0..3 {
                        forces[b][c] -= g * d[c];
                        forces[i0][c] += g * d[c];
                    }
                }
                // H-H distance (1-2): for trimers 3 and 27, linear 1-0-2 (r12 = 2.0 A) is a weak
                // symmetric bending saddle (E ~ -0.08*(2 - r12) + 0.40*(2 - r12)^2? Wait: use
                // u = 2.0 - r12 >= 0 -> instead use cross-product area^2 or r12 double-well around 1.8 A!):
                let d12 = [p[i2][0] - p[i1][0], p[i2][1] - p[i1][1], p[i2][2] - p[i1][2]];
                let r12 = (d12[0] * d12[0] + d12[1] * d12[1] + d12[2] * d12[2]).sqrt().max(1e-12);
                let dr12 = r12 - 1.6;
                if m == 3 {
                    // Symmetric double-well 1: minimum at dr12 = +-0.25 (E_min = -0.04^2/(4*0.32) = -0.00125)
                    e += -0.04 * dr12 * dr12 + 0.32 * dr12.powi(4);
                    let g = (-0.08 * dr12 + 1.28 * dr12.powi(3)) / r12;
                    for c in 0..3 {
                        forces[i2][c] -= g * d12[c];
                        forces[i1][c] += g * d12[c];
                    }
                } else if m == 27 {
                    // Symmetric double-well 2 (distinct eigenvalue): minimum at dr12 = +-sqrt(3/32) (E_min = -0.0028125)
                    e += -0.06 * dr12 * dr12 + 0.32 * dr12.powi(4);
                    let g = (-0.12 * dr12 + 1.28 * dr12.powi(3)) / r12;
                    for c in 0..3 {
                        forces[i2][c] -= g * d12[c];
                        forces[i1][c] += g * d12[c];
                    }
                } else {
                    e += 8.0 * dr12 * dr12;
                    let g = 16.0 * dr12 / r12;
                    for c in 0..3 {
                        forces[i2][c] -= g * d12[c];
                        forces[i1][c] += g * d12[c];
                    }
                }
            }
            // Soft 3D intermolecular network connecting central atoms along 4x4x2 lattice edges:
            for ix in 0..4usize {
                for iy in 0..4usize {
                    for iz in 0..2usize {
                        let m = (iz * 4 + iy) * 4 + ix;
                        let a = 3 * m;
                        for (nx, ny, nz) in [(ix + 1, iy, iz), (ix, iy + 1, iz), (ix, iy, iz + 1)] {
                            if nx < 4 && ny < 4 && nz < 2 {
                                let b = 3 * ((nz * 4 + ny) * 4 + nx);
                                let d = [p[b][0] - p[a][0], p[b][1] - p[a][1], p[b][2] - p[a][2]];
                                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
                                let dr = r - 3.2;
                                e += 1.5 * dr * dr;
                                let g = 3.0 * dr / r;
                                for c in 0..3 {
                                    forces[b][c] -= g * d[c];
                                    forces[a][c] += g * d[c];
                                }
                            }
                        }
                    }
                }
            }
            // Couple spectator trimer orientations weakly to neighbors (leaving saddle trimers 3 and 27 pure saddles):
            for m in 0..(n_mol - 1) {
                if m == 3 || m + 1 == 3 || m == 27 || m + 1 == 27 {
                    continue;
                }
                for off in [1usize, 2usize] {
                    let a = 3 * m + off;
                    let b = 3 * (m + 1) + off;
                    let d = [p[b][0] - p[a][0], p[b][1] - p[a][1], p[b][2] - p[a][2]];
                    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
                    let r0 = if (m + 1) % 4 != 0 {
                        3.2
                    } else if (m + 1) % 16 != 0 {
                        (3.2_f64.powi(2) * 9.0 + 3.2_f64.powi(2)).sqrt()
                    } else {
                        (3.2_f64.powi(2) * 9.0 * 2.0 + 3.2_f64.powi(2)).sqrt()
                    };
                    let dr = r - r0;
                    e += 0.5 * dr * dr;
                    let g = 1.0 * dr / r;
                    for c in 0..3 {
                        forces[b][c] -= g * d[c];
                        forces[a][c] += g * d[c];
                    }
                }
            }
            Ok(Eval { energy: e, forces })
        };
        // Exact stationary point: each trimer has r(0-1) = 1.0, r(0-2) = 1.0, r(1-2) = 1.6
        // => H at (+-0.8, 0.6, 0.0) around central atom (0, 0, 0), centers on 3.2 A 4x4x2 grid.
        let mut start = Vec::with_capacity(96);
        for iz in 0..2usize {
            for iy in 0..4usize {
                for ix in 0..4usize {
                    let cx = 3.2 * ix as f64;
                    let cy = 3.2 * iy as f64;
                    let cz = 3.2 * iz as f64;
                    start.push([cx, cy, cz]);
                    start.push([cx - 0.8, cy + 0.6, cz]);
                    start.push([cx + 0.8, cy + 0.6, cz]);
                }
            }
        }
        assert!(fmax_of(&f(&start).unwrap().forces) < 1e-10);
        let r = minimize(f, start, 1e-4, 600, LbfgsOptions::default()).unwrap();
        assert!(r.converged, "did not converge: steps={}, E={}", r.steps, r.energy);
        for (m, min_disp) in [(3usize, 0.20_f64), (27usize, 0.25_f64)] {
            let p1 = r.pos[3 * m + 1];
            let p2 = r.pos[3 * m + 2];
            let r12 = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + (p2[2] - p1[2]).powi(2)).sqrt();
            assert!(
                (r12 - 1.6).abs() > min_disp,
                "trimer {m} remained trapped near saddle: r12={r12}"
            );
        }
        assert!(
            r.energy < -0.0039,
            "expected both double-well saddles escaped (E_min = -0.0040625), got E={}",
            r.energy
        );
    }
}
