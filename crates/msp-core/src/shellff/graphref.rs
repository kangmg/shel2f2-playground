//! Graph-canonical reference: intramolecular parameters that depend on the covalent graph
//! only, never on the conformer a model is built from.
//!
//! By default a model takes its equilibrium bond lengths and angles, Urey-Bradley and
//! stretch-bend reference lengths, reference charges, `v0`, the `chi` gauge and the
//! intramolecular electrostatic offset from the reference geometry, so two conformers of one
//! molecule used as references give two different potential energy surfaces. A
//! [`GraphReference`] supplies canonical equilibrium bond lengths and angles for whole
//! fragments (e.g. from atom-type rules); for those fragments every reference quantity
//! follows from the graph:
//!
//! * `r0`, `theta0`, the bond order (Morse depth, sp2-sp2 torsion barrier) and the
//!   linear-angle flags come from the supplied values;
//! * Urey-Bradley and stretch-bend reference lengths follow from them by the law of cosines;
//! * reference charges, `v0`, the `chi` gauge and the electrostatic offset are those of the
//!   isolated fragment on a virtual distance matrix: `r0` for 1-2 pairs, the law of cosines
//!   for 1-3 pairs and the shortest path through 1-2 / 1-3 links for every other pair.
//!
//! The reference coordinates of such a fragment serve bond detection only. Fragments without
//! entries keep the geometric reference, so models without a graph reference are unchanged.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use super::kernels::{erf_coulomb, slater_pair, slater_slater};
use super::linalg::{lu_solve, pcg};
use super::params::{CoulombKernel, ShellOptions, ShellSystem, ShellffError};
use super::topology::{check_fragments_connected, neighbour_lists};

type V3 = [f64; 3];

/// Fragments up to this size solve the virtual isolated-fragment problem by dense LU; larger
/// ones by conjugate gradients.
const MAX_DENSE_ATOMS: usize = 400;
/// Relative residual of the conjugate-gradient path.
const VIRTUAL_PCG_TOL: f64 = 1.0e-12;

fn bond_key(i: usize, j: usize) -> (usize, usize) {
    if i < j {
        (i, j)
    } else {
        (j, i)
    }
}

fn angle_key(i: usize, j: usize, k: usize) -> (usize, usize, usize) {
    if i < k {
        (i, j, k)
    } else {
        (k, j, i)
    }
}

/// Canonical equilibrium bond lengths (bohr) and angles (rad) of some fragments, keyed by
/// atom indices of the model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphReference {
    bond_r0: HashMap<(usize, usize), f64>,
    angle_theta0: HashMap<(usize, usize, usize), f64>,
}

impl GraphReference {
    pub fn new() -> Self {
        Self::default()
    }

    /// Equilibrium length (bohr) of the bond `i - j`.
    pub fn set_bond(&mut self, i: usize, j: usize, r0: f64) -> Result<(), ShellffError> {
        if i == j || !(r0 > 0.0 && r0.is_finite()) {
            return Err(ShellffError::InvalidInput(format!(
                "graph reference bond ({i}, {j}): distinct atoms and a finite r0 > 0 needed"
            )));
        }
        self.bond_r0.insert(bond_key(i, j), r0);
        Ok(())
    }

    /// Equilibrium angle (rad) of `i - j - k` (centre `j`).
    pub fn set_angle(
        &mut self,
        i: usize,
        j: usize,
        k: usize,
        theta0: f64,
    ) -> Result<(), ShellffError> {
        if i == j || j == k || i == k || !(theta0 > 0.0 && theta0 <= std::f64::consts::PI) {
            return Err(ShellffError::InvalidInput(format!(
                "graph reference angle ({i}, {j}, {k}): distinct atoms and theta0 in (0, pi] needed"
            )));
        }
        self.angle_theta0.insert(angle_key(i, j, k), theta0);
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.bond_r0.is_empty() && self.angle_theta0.is_empty()
    }

    pub fn bond_r0(&self, i: usize, j: usize) -> Option<f64> {
        self.bond_r0.get(&bond_key(i, j)).copied()
    }

    pub fn angle_theta0(&self, i: usize, j: usize, k: usize) -> Option<f64> {
        self.angle_theta0.get(&angle_key(i, j, k)).copied()
    }
}

/// Dense virtual distance matrix of one canonical fragment.
#[derive(Clone, Debug)]
struct VirtualFragment {
    n: usize,
    dist: Vec<f64>,
}

/// Reference geometry of a model build: positions, plus the graph reference of the fragments
/// it covers.
#[derive(Clone, Debug)]
pub struct RefGeom {
    /// Reference positions (bohr).
    pos: Vec<V3>,
    graph: GraphReference,
    /// `(virtual fragment, row)` of every atom of a canonical fragment.
    slot: Vec<Option<(usize, usize)>>,
    frags: Vec<VirtualFragment>,
}

#[derive(PartialEq)]
struct Visit(f64, usize);

impl Eq for Visit {}

impl Ord for Visit {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0).then_with(|| other.1.cmp(&self.1))
    }
}

impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn dijkstra(links: &[Vec<(usize, f64)>], source: usize, dist: &mut [f64]) {
    dist.fill(f64::INFINITY);
    dist[source] = 0.0;
    let mut heap = BinaryHeap::from([Visit(0.0, source)]);
    while let Some(Visit(d, a)) = heap.pop() {
        if d > dist[a] {
            continue;
        }
        for &(b, w) in &links[a] {
            let nd = d + w;
            if nd < dist[b] {
                dist[b] = nd;
                heap.push(Visit(nd, b));
            }
        }
    }
}

fn law_of_cosines(r1: f64, r2: f64, theta: f64) -> f64 {
    (r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * theta.cos()).max(0.0).sqrt()
}

impl VirtualFragment {
    fn build(atoms: &[usize], neigh: &[Vec<usize>], graph: &GraphReference) -> Self {
        let n = atoms.len();
        let row: HashMap<usize, usize> = atoms.iter().enumerate().map(|(r, &a)| (a, r)).collect();
        let mut d12: Vec<(usize, usize, f64)> = Vec::new();
        let mut d13: HashMap<(usize, usize), f64> = HashMap::new();
        for &j in atoms {
            let nb = &neigh[j];
            for &b in nb.iter().filter(|&&b| b > j) {
                let r0 = graph.bond_r0(j, b).expect("checked bond coverage");
                d12.push((row[&j], row[&b], r0));
            }
            for (x, &i) in nb.iter().enumerate() {
                for &k in &nb[x + 1..] {
                    let d = law_of_cosines(
                        graph.bond_r0(i, j).expect("checked bond coverage"),
                        graph.bond_r0(k, j).expect("checked bond coverage"),
                        graph.angle_theta0(i, j, k).expect("checked angle coverage"),
                    );
                    let key = bond_key(row[&i], row[&k]);
                    let e = d13.entry(key).or_insert(d);
                    *e = e.min(d);
                }
            }
        }
        let mut links: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut d13_sorted: Vec<((usize, usize), f64)> = d13.into_iter().collect();
        d13_sorted.sort_unstable_by_key(|&(k, _)| k);
        for &((a, b), d) in &d13_sorted {
            links[a].push((b, d));
            links[b].push((a, d));
        }
        for &(a, b, d) in &d12 {
            links[a].push((b, d));
            links[b].push((a, d));
        }
        let mut dist = vec![0.0; n * n];
        let run = |dist: &mut [f64]| {
            #[cfg(feature = "rayon")]
            if n >= 256 {
                use rayon::prelude::*;
                crate::run_in_rayon_pool(|| {
                    dist.par_chunks_mut(n)
                        .enumerate()
                        .for_each(|(s, row)| dijkstra(&links, s, row));
                });
                return;
            }
            for (s, row) in dist.chunks_mut(n).enumerate() {
                dijkstra(&links, s, row);
            }
        };
        run(&mut dist);
        // Exact 1-3 and 1-2 values (a ring may offer a shorter detour), then a symmetric
        // matrix independent of the summation order along a path.
        for &((a, b), d) in &d13_sorted {
            dist[a * n + b] = d;
            dist[b * n + a] = d;
        }
        for &(a, b, d) in &d12 {
            dist[a * n + b] = d;
            dist[b * n + a] = d;
        }
        for a in 0..n {
            for b in (a + 1)..n {
                let d = dist[a * n + b].min(dist[b * n + a]);
                dist[a * n + b] = d;
                dist[b * n + a] = d;
            }
        }
        Self { n, dist }
    }
}

impl RefGeom {
    /// Purely geometric reference at `pos` (bohr).
    pub fn from_positions(pos: &[V3]) -> Self {
        Self {
            pos: pos.to_vec(),
            graph: GraphReference::default(),
            slot: vec![None; pos.len()],
            frags: Vec::new(),
        }
    }

    /// Reference at `pos` (bohr) with the topology `bonds`; fragments whose bonds all carry a
    /// `graph` entry use the graph reference. Fails if an entry is not a bond / angle of the
    /// topology, if a fragment is covered partly, or if a covered fragment lacks an angle.
    pub fn new(
        pos: &[V3],
        frag: &[u32],
        bonds: &[(usize, usize)],
        graph: Option<&GraphReference>,
    ) -> Result<Self, ShellffError> {
        let n = pos.len();
        let Some(graph) = graph.filter(|g| !g.is_empty()) else {
            return Ok(Self::from_positions(pos));
        };
        let bad = |msg: String| Err(ShellffError::InvalidInput(msg));
        let bond_set: HashSet<(usize, usize)> = bonds.iter().map(|&(i, j)| bond_key(i, j)).collect();
        if let Some(&(i, j)) = graph.bond_r0.keys().find(|k| !bond_set.contains(k)) {
            return bad(format!(
                "graph reference bond ({i}, {j}) is not a covalent bond of the topology"
            ));
        }
        if let Some(&(i, j, k)) = graph
            .angle_theta0
            .keys()
            .find(|&&(i, j, k)| !bond_set.contains(&bond_key(i, j)) || !bond_set.contains(&bond_key(j, k)))
        {
            return bad(format!(
                "graph reference angle ({i}, {j}, {k}) is not a bond angle of the topology"
            ));
        }
        let mut coverage: HashMap<u32, (usize, usize)> = HashMap::new();
        for &(i, j) in bonds {
            let c = coverage.entry(frag[i]).or_default();
            c.1 += 1;
            if graph.bond_r0(i, j).is_some() {
                c.0 += 1;
            }
        }
        let mut canonical_frags: Vec<u32> = Vec::new();
        for (&f, &(covered, total)) in &coverage {
            if covered == total {
                canonical_frags.push(f);
            } else if covered > 0 {
                return bad(format!(
                    "fragment {f}: the graph reference covers {covered} of its {total} bonds"
                ));
            }
        }
        canonical_frags.sort_unstable();
        if canonical_frags.is_empty() {
            return Ok(Self::from_positions(pos));
        }
        check_fragments_connected(frag, bonds)?;
        let neigh = neighbour_lists(n, bonds);
        let mut slot = vec![None; n];
        let mut frags = Vec::with_capacity(canonical_frags.len());
        for &f in &canonical_frags {
            let atoms: Vec<usize> = (0..n).filter(|&a| frag[a] == f).collect();
            for &j in &atoms {
                let nb = &neigh[j];
                for (x, &i) in nb.iter().enumerate() {
                    for &k in &nb[x + 1..] {
                        if graph.angle_theta0(i, j, k).is_none() {
                            return bad(format!(
                                "fragment {f}: graph reference lacks the angle ({i}, {j}, {k})"
                            ));
                        }
                    }
                }
            }
            for (r, &a) in atoms.iter().enumerate() {
                slot[a] = Some((frags.len(), r));
            }
            frags.push(VirtualFragment::build(&atoms, &neigh, graph));
        }
        Ok(Self {
            pos: pos.to_vec(),
            graph: graph.clone(),
            slot,
            frags,
        })
    }

    /// Reference positions (bohr).
    pub fn positions(&self) -> &[V3] {
        &self.pos
    }

    /// `true` if any fragment uses the graph reference.
    pub fn has_canonical(&self) -> bool {
        !self.frags.is_empty()
    }

    /// `true` if `atom` belongs to a fragment with a graph reference.
    pub fn is_canonical(&self, atom: usize) -> bool {
        self.slot[atom].is_some()
    }

    fn euclidean(&self, a: usize, b: usize) -> f64 {
        let (p, q) = (self.pos[a], self.pos[b]);
        let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    }

    /// Reference length (bohr) of the bond `i - j`.
    pub fn bond_length(&self, i: usize, j: usize) -> f64 {
        if self.is_canonical(i) {
            self.graph.bond_r0(i, j).expect("canonical fragments cover every bond")
        } else {
            self.euclidean(i, j)
        }
    }

    /// Reference angle (rad) of the bonded triple `i - j - k`.
    pub fn angle(&self, i: usize, j: usize, k: usize) -> f64 {
        if self.is_canonical(j) {
            return self
                .graph
                .angle_theta0(i, j, k)
                .expect("canonical fragments cover every angle");
        }
        let (pi, pj, pk) = (self.pos[i], self.pos[j], self.pos[k]);
        let u = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
        let v = [pk[0] - pj[0], pk[1] - pj[1], pk[2] - pj[2]];
        let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        (dot(u, v) / (dot(u, u) * dot(v, v)).sqrt())
            .clamp(-1.0, 1.0)
            .acos()
    }

    /// Reference 1-3 distance (bohr) of the bonded triple `i - j - k`.
    pub fn distance13(&self, i: usize, j: usize, k: usize) -> f64 {
        if self.is_canonical(j) {
            law_of_cosines(self.bond_length(i, j), self.bond_length(k, j), self.angle(i, j, k))
        } else {
            self.euclidean(i, k)
        }
    }

    /// Reference distance (bohr) of two atoms of one fragment.
    pub fn pair_distance(&self, a: usize, b: usize) -> f64 {
        match (self.slot[a], self.slot[b]) {
            (Some((f, ra)), Some((g, rb))) if f == g => {
                let vf = &self.frags[f];
                vf.dist[ra * vf.n + rb]
            }
            _ => self.euclidean(a, b),
        }
    }
}

/// Charges, chemical potentials, and charge-functional energy of the isolated fragment `sub`
/// on virtual pair distances `dist(x, y)` (bohr). Includes `1-4`/`1-5+` Slater core penetration
/// when `sub.v3_physics` is active.
pub fn virtual_isolated_full(
    sub: &ShellSystem,
    dist: impl Fn(usize, usize) -> f64,
    opts: &ShellOptions,
) -> Result<(Vec<f64>, Vec<f64>, f64), ShellffError> {
    let n = sub.n_atoms();
    let with_core = sub.v3_physics && opts.core_penetration && opts.kernel == CoulombKernel::Slater;
    let mut a = vec![0.0; n * n];
    let mut phi_core = vec![0.0; n];
    let mut e_core = 0.0;
    let empty_near: &[(u32, u8)] = &[];
    for x in 0..n {
        a[x * n + x] = sub.eta[x];
        let near = if with_core {
            sub.intra_near.get(x).map_or(empty_near, Vec::as_slice)
        } else {
            empty_near
        };
        let mut cur = 0usize;
        for y in (x + 1)..n {
            let r = dist(x, y);
            let pen_w = if with_core {
                while cur < near.len() && (near[cur].0 as usize) < y {
                    cur += 1;
                }
                if cur < near.len() && (near[cur].0 as usize) == y {
                    if near[cur].1 == 3 { sub.intra_pen_14 } else { 0.0 }
                } else {
                    1.0
                }
            } else {
                0.0
            };
            let j = if pen_w > 0.0 {
                let a_min = sub.slater_a[x].min(sub.slater_a[y]);
                if a_min * r > 42.0 {
                    1.0 / r
                } else {
                    let [coul, _, f1x, _, f1y, _] = slater_pair(sub.slater_a[x], sub.slater_a[y], r);
                    phi_core[x] += sub.z_val[y] * pen_w * (f1x - coul);
                    phi_core[y] += sub.z_val[x] * pen_w * (f1y - coul);
                    e_core += sub.z_val[x] * sub.z_val[y] * pen_w * (1.0 / r - f1x - f1y + coul);
                    coul
                }
            } else {
                match opts.kernel {
                    CoulombKernel::Slater => slater_slater(sub.slater_a[x], sub.slater_a[y], r).0,
                    CoulombKernel::Erf => erf_coulomb(sub.slater_a[x], sub.slater_a[y], r).0,
                }
            };
            a[x * n + y] = j;
            a[y * n + x] = j;
        }
    }
    let chi_eff: Vec<f64> = sub.chi.iter().zip(&phi_core).map(|(c, p)| c + p).collect();
    let hard = |q: &[f64], out: &mut [f64]| {
        for (x, o) in out.iter_mut().enumerate() {
            *o = a[x * n..(x + 1) * n].iter().zip(q).map(|(p, v)| p * v).sum();
        }
    };
    let singular = || {
        ShellffError::SingularSystem(
            "graph reference: isolated-fragment charge equations are singular".into(),
        )
    };
    let q: Vec<f64> = if n <= MAX_DENSE_ATOMS {
        // (I + L A) q = q^f - L chi_eff with L the sigma-weighted bond Laplacian.
        let mut mat = vec![0.0; n * n];
        for x in 0..n {
            mat[x * n + x] = 1.0;
        }
        let mut rhs = sub.q_formal.clone();
        for b in &sub.bonds {
            let dchi = b.sigma * (chi_eff[b.i] - chi_eff[b.j]);
            rhs[b.i] -= dchi;
            rhs[b.j] += dchi;
            for c in 0..n {
                let d = b.sigma * (a[b.i * n + c] - a[b.j * n + c]);
                mat[b.i * n + c] += d;
                mat[b.j * n + c] -= d;
            }
        }
        if !lu_solve(&mut mat, n, &mut rhs) {
            return Err(singular());
        }
        rhs
    } else {
        // Symmetric positive-definite form in u = S^-1/2 p (see `ssqe::solve_pcg`).
        let root: Vec<f64> = sub.bonds.iter().map(|b| b.sigma.sqrt()).collect();
        let spread = |u: &[f64], q: &mut [f64]| {
            q.fill(0.0);
            for (b, e) in sub.bonds.iter().enumerate() {
                q[e.i] += root[b] * u[b];
                q[e.j] -= root[b] * u[b];
            }
        };
        let mut pot = vec![0.0; n];
        hard(&sub.q_formal, &mut pot);
        let rhs: Vec<f64> = sub
            .bonds
            .iter()
            .enumerate()
            .map(|(b, e)| -root[b] * (chi_eff[e.i] + pot[e.i] - chi_eff[e.j] - pot[e.j]))
            .collect();
        let inv_diag: Vec<f64> = sub
            .bonds
            .iter()
            .map(|e| {
                let curv = a[e.i * n + e.i] + a[e.j * n + e.j] - 2.0 * a[e.i * n + e.j];
                1.0 / (1.0 + e.sigma * curv)
            })
            .collect();
        let mut x = vec![0.0; sub.bonds.len()];
        let (mut qp, mut w) = (vec![0.0; n], vec![0.0; n]);
        let outcome = pcg(
            |u, out| {
                spread(u, &mut qp);
                hard(&qp, &mut w);
                for (b, e) in sub.bonds.iter().enumerate() {
                    out[b] = u[b] + root[b] * (w[e.i] - w[e.j]);
                }
            },
            &inv_diag,
            &rhs,
            &mut x,
            VIRTUAL_PCG_TOL,
            20 * n + 200,
        );
        if !outcome.converged {
            return Err(singular());
        }
        let mut dq = vec![0.0; n];
        spread(&x, &mut dq);
        sub.q_formal.iter().zip(&dq).map(|(f, d)| f + d).collect()
    };
    let mut aq = vec![0.0; n];
    hard(&q, &mut aq);
    let mut energy: f64 = e_core + (0..n).map(|x| q[x] * (chi_eff[x] + 0.5 * aq[x])).sum::<f64>();
    let v: Vec<f64> = (0..n).map(|x| chi_eff[x] + aq[x]).collect();
    for b in &sub.bonds {
        let g = v[b.i] - v[b.j];
        energy += 0.5 * b.sigma * g * g;
    }
    if !energy.is_finite() || q.iter().any(|val| !val.is_finite()) {
        return Err(singular());
    }
    Ok((q, v, energy))
}

/// Charges and charge-functional energy of the isolated fragment `sub` (no dipoles, no
/// intermolecular edges, covalent biases zero as at `r0` / `theta0`) with the pair distances
/// `dist(x, y)` (bohr) instead of positions.
pub fn virtual_isolated(
    sub: &ShellSystem,
    dist: impl Fn(usize, usize) -> f64,
    opts: &ShellOptions,
) -> Result<(Vec<f64>, f64), ShellffError> {
    let (q, _, energy) = virtual_isolated_full(sub, dist, opts)?;
    Ok((q, energy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shellff::{IntraOptions, ShellOptions, ShellffModel, Solver, TypedTable};
    use crate::shellff::units::ANGSTROM_TO_BOHR;

    struct DceSample {
        z: Vec<i32>,
        frag: Vec<u32>,
        qf: Vec<f64>,
        anti: Vec<[f64; 3]>,
        gauche: Vec<[f64; 3]>,
    }

    fn sample_dichloroethane_pair() -> DceSample {
        // Cl-CH2-CH2-Cl: anti (180 deg) vs gauche (~65 deg), with slightly stretched bonds on anti.
        let z = vec![17, 6, 6, 17, 1, 1, 1, 1];
        let frag = vec![0; 8];
        let qf = vec![0.0; 8];
        let anti: Vec<[f64; 3]> = vec![
            [1.72, -1.42, 0.00],
            [0.58, 0.05, 0.00],
            [-0.58, -0.05, 0.00],
            [-1.72, 1.42, 0.00],
            [0.93, 0.59, 0.90],
            [0.93, 0.59, -0.90],
            [-0.93, -0.59, 0.90],
            [-0.93, -0.59, -0.90],
        ];
        // Rotate fragment C2(Cl,H,H) around C1-C2 axis by ~115 deg -> gauche conformer
        let mut gauche = anti.clone();
        let phi = 115.0_f64.to_radians();
        let (s, c) = phi.sin_cos();
        let axis = {
            let v = [anti[2][0] - anti[1][0], anti[2][1] - anti[1][1], anti[2][2] - anti[1][2]];
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / n, v[1] / n, v[2] / n]
        };
        let rot = |p: [f64; 3]| -> [f64; 3] {
            let v = [p[0] - anti[2][0], p[1] - anti[2][1], p[2] - anti[2][2]];
            let dot = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
            let cr = [
                axis[1] * v[2] - axis[2] * v[1],
                axis[2] * v[0] - axis[0] * v[2],
                axis[0] * v[1] - axis[1] * v[0],
            ];
            [
                anti[2][0] + v[0] * c + cr[0] * s + axis[0] * dot * (1.0 - c),
                anti[2][1] + v[1] * c + cr[1] * s + axis[1] * dot * (1.0 - c),
                anti[2][2] + v[2] * c + cr[2] * s + axis[2] * dot * (1.0 - c),
            ]
        };
        for idx in [3, 6, 7] {
            gauche[idx] = rot(anti[idx]);
        }
        DceSample {
            z,
            frag,
            qf,
            anti,
            gauche,
        }
    }

    fn dce_graph_ref() -> GraphReference {
        let mut g = GraphReference::new();
        let r_ccl = 1.787 * ANGSTROM_TO_BOHR;
        let r_cc = 1.520 * ANGSTROM_TO_BOHR;
        let r_ch = 1.090 * ANGSTROM_TO_BOHR;
        let tet = 109.4712_f64.to_radians();
        g.set_bond(0, 1, r_ccl).unwrap();
        g.set_bond(1, 2, r_cc).unwrap();
        g.set_bond(2, 3, r_ccl).unwrap();
        g.set_bond(1, 4, r_ch).unwrap();
        g.set_bond(1, 5, r_ch).unwrap();
        g.set_bond(2, 6, r_ch).unwrap();
        g.set_bond(2, 7, r_ch).unwrap();
        for &(i, j, k) in &[
            (0, 1, 2), (0, 1, 4), (0, 1, 5), (2, 1, 4), (2, 1, 5), (4, 1, 5),
            (1, 2, 3), (1, 2, 6), (1, 2, 7), (3, 2, 6), (3, 2, 7), (6, 2, 7),
        ] {
            g.set_angle(i, j, k, tet).unwrap();
        }
        g
    }

    #[test]
    fn graph_reference_gives_identical_pes_across_conformers_and_matches_fd() {
        let DceSample {
            z,
            frag,
            qf,
            anti,
            gauche,
        } = sample_dichloroethane_pair();
        let g = dce_graph_ref();
        let table = TypedTable::provisional();
        let opts = ShellOptions::default();

        let m_anti = ShellffModel::build_with_typed_table_graph(
            &z,
            &anti,
            &frag,
            &qf,
            None,
            None,
            opts,
            Some(IntraOptions::default()),
            &table,
            Some(&g),
        )
        .unwrap();
        let m_gauche = ShellffModel::build_with_typed_table_graph(
            &z,
            &gauche,
            &frag,
            &qf,
            None,
            None,
            opts,
            Some(IntraOptions::default()),
            &table,
            Some(&g),
        )
        .unwrap();

        for (a, b) in m_anti.ref_charges.iter().zip(&m_gauche.ref_charges) {
            assert!((a - b).abs() < 1e-13, "ref_charges differ: {a} vs {b}");
        }
        assert!(
            (m_anti.intra.as_ref().unwrap().es_offset - m_gauche.intra.as_ref().unwrap().es_offset)
                .abs()
                < 1e-13
        );

        let e_aa = m_anti.eval(&anti).unwrap();
        let e_ga = m_gauche.eval(&anti).unwrap();
        assert!(
            (e_aa.energy_ev - e_ga.energy_ev).abs() < 1e-12,
            "single-PES energy mismatch on anti: {} vs {}",
            e_aa.energy_ev,
            e_ga.energy_ev
        );
        let e_ag = m_anti.eval(&gauche).unwrap();
        let e_gg = m_gauche.eval(&gauche).unwrap();
        assert!(
            (e_ag.energy_ev - e_gg.energy_ev).abs() < 1e-12,
            "single-PES energy mismatch on gauche: {} vs {}",
            e_ag.energy_ev,
            e_gg.energy_ev
        );

        // Analytic vs central finite-difference forces on gauche
        let h = 1.0e-5;
        for a in 0..z.len() {
            for k in 0..3 {
                let mut p_plus = gauche.clone();
                let mut p_minus = gauche.clone();
                p_plus[a][k] += h;
                p_minus[a][k] -= h;
                let fd = -(m_anti.eval(&p_plus).unwrap().energy_ev
                    - m_anti.eval(&p_minus).unwrap().energy_ev)
                    / (2.0 * h);
                let diff = (e_ag.forces[a][k] - fd).abs();
                assert!(
                    diff < 1e-5,
                    "FD mismatch atom {a} axis {k}: analytic={} fd={} diff={diff}",
                    e_ag.forces[a][k],
                    fd
                );
            }
        }
    }

    #[test]
    fn sequential_eval_warm_starts_pcg_and_matches_cold() {
        // 16 waters = 48 atoms -> 192 unknowns > dense_max_unknowns (160), exercises PCG warm start.
        let mut z = Vec::new();
        let mut frag = Vec::new();
        let mut qf = Vec::new();
        let mut pos = Vec::new();
        for ix in 0..4 {
            for iy in 0..4 {
                let fid = (ix * 4 + iy) as u32;
                let cx = ix as f64 * 3.1;
                let cy = iy as f64 * 3.1;
                let cz = ((ix + iy) % 2) as f64 * 0.4;
                z.extend_from_slice(&[8, 1, 1]);
                frag.extend_from_slice(&[fid, fid, fid]);
                qf.extend_from_slice(&[0.0, 0.0, 0.0]);
                pos.push([cx, cy, cz]);
                pos.push([cx + 0.76, cy + 0.59, cz]);
                pos.push([cx - 0.76, cy + 0.59, cz]);
            }
        }
        let table = TypedTable::provisional();
        let opts = ShellOptions {
            solver: Solver::Auto,
            ..ShellOptions::default()
        };
        let model = ShellffModel::build_with_typed_table(
            &z,
            &pos,
            &frag,
            &qf,
            None,
            None,
            opts,
            Some(IntraOptions::default()),
            &table,
        )
        .unwrap();
        let r0 = model.eval(&pos).unwrap();
        assert!(!r0.stats.dense);
        assert!(r0.stats.pcg_iterations > 1);

        let mut pos2 = pos.clone();
        pos2[0][0] += 0.002;
        pos2[1][1] -= 0.002;
        let r_warm = model.eval(&pos2).unwrap();
        let pos2_bohr: Vec<[f64; 3]> = pos2
            .iter()
            .map(|p| p.map(|x| x * ANGSTROM_TO_BOHR))
            .collect();
        let r_cold = model.eval_atomic(&pos2_bohr, None).unwrap();
        assert!(!r_warm.stats.dense);
        assert!(
            r_warm.stats.pcg_iterations <= r0.stats.pcg_iterations,
            "expected warm start ({}) <= cold ({})",
            r_warm.stats.pcg_iterations,
            r0.stats.pcg_iterations
        );
        let cold_ev = r_cold.energy * crate::shellff::units::HARTREE_TO_EV;
        assert!(
            (r_warm.energy_ev - cold_ev).abs() < 1e-9,
            "warm ({}) vs cold ({}) energy mismatch",
            r_warm.energy_ev,
            cold_ev
        );
    }
}
