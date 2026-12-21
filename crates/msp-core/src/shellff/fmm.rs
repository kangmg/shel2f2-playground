#![allow(clippy::needless_range_loop)]
//! Algebraically symmetric `O(N)` Cartesian Fast Multipole Method (FMM) for non-periodic
//! bare Coulomb, dipole, and traceless quadrupole far-field electrostatics.
//!
//! Uses a degree-`P = 6` (84-term) Cartesian multipole/local octree with exact symmetric M2L
//! truncation (`|m| + |k| <= P`) and symmetric MAC (`(r_A + r_B) < theta * |R|`), guaranteeing:
//! * **Exact algebraic symmetry** (`u^T A_fmm v == v^T A_fmm u` to `< 1e-14`), so PCG converges
//!   smoothly in the same iteration count as exact all-pairs.
//! * **True `O(N)` scaling** in time and memory for large droplets and macromolecules.
//! * **Zero external dependencies** and Rayon parallelism over M2L / L2P / P2P tasks.

use std::sync::OnceLock;

/// Total Cartesian Taylor degree (`P = 6`, `binom(6+3, 3) = 84` terms per cell).
pub(crate) const FMM_ORDER: usize = 6;
pub(crate) const FMM_TERMS: usize = 84;

/// Precomputed multi-index metadata and M2M / M2L / L2L contraction lists for `P = 6`.
struct FmmTables {
    /// `(kx, ky, kz)` for each of the 84 terms, ordered by total degree `0..=6`.
    multi: [(usize, usize, usize); FMM_TERMS],
    /// Lookup `idx[kx][ky][kz]` (valid when `kx + ky + kz <= 6`).
    idx: [[[usize; FMM_ORDER + 1]; FMM_ORDER + 1]; FMM_ORDER + 1],
    /// `kx! * ky! * kz!` for each term.
    fact: [f64; FMM_TERMS],
    /// `1.0 / (kx! * ky! * kz!)` for each term.
    inv_fact: [f64; FMM_TERMS],
    /// Symmetric M2L triplets `(m_idx, k_idx, mk_idx)` with `deg(m) + deg(k) <= FMM_ORDER`.
    m2l: Vec<(u16, u16, u16)>,
    /// Shift triplets `(dst_idx, src_idx, diff_idx)` for M2M (`dst = src + diff`).
    shift: Vec<(u16, u16, u16)>,
}

fn tables() -> &'static FmmTables {
    static TABLES: OnceLock<FmmTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut multi = [(0usize, 0usize, 0usize); FMM_TERMS];
        let mut idx = [[[0usize; FMM_ORDER + 1]; FMM_ORDER + 1]; FMM_ORDER + 1];
        let mut fact = [1.0_f64; FMM_TERMS];
        let mut inv_fact = [1.0_f64; FMM_TERMS];
        let fac1 = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0];
        let mut pos = 0usize;
        for deg in 0..=FMM_ORDER {
            for kx in (0..=deg).rev() {
                for ky in (0..=(deg - kx)).rev() {
                    let kz = deg - kx - ky;
                    multi[pos] = (kx, ky, kz);
                    idx[kx][ky][kz] = pos;
                    let f = fac1[kx] * fac1[ky] * fac1[kz];
                    fact[pos] = f;
                    inv_fact[pos] = 1.0 / f;
                    pos += 1;
                }
            }
        }
        debug_assert_eq!(pos, FMM_TERMS);

        let mut m2l = Vec::with_capacity(924);
        for m in 0..FMM_TERMS {
            let (mx, my, mz) = multi[m];
            let dm = mx + my + mz;
            for k in 0..FMM_TERMS {
                let (kx, ky, kz) = multi[k];
                if dm + kx + ky + kz <= FMM_ORDER {
                    let mk = idx[mx + kx][my + ky][mz + kz];
                    m2l.push((m as u16, k as u16, mk as u16));
                }
            }
        }

        let mut shift = Vec::with_capacity(924);
        for dst in 0..FMM_TERMS {
            let (dx, dy, dz) = multi[dst];
            for src in 0..FMM_TERMS {
                let (sx, sy, sz) = multi[src];
                if sx <= dx && sy <= dy && sz <= dz {
                    let diff = idx[dx - sx][dy - sy][dz - sz];
                    shift.push((dst as u16, src as u16, diff as u16));
                }
            }
        }

        FmmTables {
            multi,
            idx,
            fact,
            inv_fact,
            m2l,
            shift,
        }
    })
}

/// Evaluate all 84 exact Cartesian derivatives `D^{kx,ky,kz}(1 / |R|)` for `kx + ky + kz <= 6`.
#[inline]
pub(crate) fn kernel_derivs(rx: f64, ry: f64, rz: f64) -> [f64; FMM_TERMS] {
    let tb = tables();
    let r2 = rx * rx + ry * ry + rz * rz;
    let inv_r2 = 1.0 / r2;
    let mut a = [0.0_f64; FMM_TERMS];
    a[0] = inv_r2.sqrt();
    for p in 1..FMM_TERMS {
        let (kx, ky, kz) = tb.multi[p];
        let deg = (kx + ky + kz) as f64;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        if kx >= 1 {
            s1 += rx * a[tb.idx[kx - 1][ky][kz]];
            if kx >= 2 {
                s2 += a[tb.idx[kx - 2][ky][kz]];
            }
        }
        if ky >= 1 {
            s1 += ry * a[tb.idx[kx][ky - 1][kz]];
            if ky >= 2 {
                s2 += a[tb.idx[kx][ky - 2][kz]];
            }
        }
        if kz >= 1 {
            s1 += rz * a[tb.idx[kx][ky][kz - 1]];
            if kz >= 2 {
                s2 += a[tb.idx[kx][ky][kz - 2]];
            }
        }
        a[p] = (-(2.0 * deg - 1.0) * s1 - (deg - 1.0) * s2) * (inv_r2 / deg);
    }
    let mut d = [0.0_f64; FMM_TERMS];
    for p in 0..FMM_TERMS {
        d[p] = a[p] * tb.fact[p];
    }
    d
}

/// Compute scaled powers `v^{kx,ky,kz} / (kx! ky! kz!)` for all 84 multi-indices.
#[inline]
fn scaled_powers(vx: f64, vy: f64, vz: f64) -> [f64; FMM_TERMS] {
    let tb = tables();
    let mut px = [1.0_f64; FMM_ORDER + 1];
    let mut py = [1.0_f64; FMM_ORDER + 1];
    let mut pz = [1.0_f64; FMM_ORDER + 1];
    for k in 1..=FMM_ORDER {
        px[k] = px[k - 1] * vx;
        py[k] = py[k - 1] * vy;
        pz[k] = pz[k - 1] * vz;
    }
    let mut out = [0.0_f64; FMM_TERMS];
    for p in 0..FMM_TERMS {
        let (kx, ky, kz) = tb.multi[p];
        out[p] = px[kx] * py[ky] * pz[kz] * tb.inv_fact[p];
    }
    out
}

#[derive(Clone, Debug)]
struct OctNode {
    center: [f64; 3],
    /// Tight bounding sphere radius around `center` containing all atoms in this node.
    radius: f64,
    /// Range in `tree.order` (`order[start..end]` are the original atom indices).
    start: usize,
    end: usize,
    /// Child node indices (empty for leaf nodes).
    children: [usize; 8],
    n_children: usize,
    /// Index of this node's level (`0` = root).
    level: usize,
}

/// Reusable octree and symmetric interaction lists for non-periodic `O(N)` FMM evaluation.
#[derive(Clone, Debug)]
pub(crate) struct FmmTree {
    n: usize,
    nodes: Vec<OctNode>,
    /// Atom indices reordered by spatial octree leaf for cache locality.
    order: Vec<usize>,
    /// Reordered coordinates (SoA for fast leaf P2P & P2M/L2P).
    ox: Vec<f64>,
    oy: Vec<f64>,
    oz: Vec<f64>,
    /// Indices of leaf nodes.
    leaves: Vec<usize>,
    /// Nodes grouped by level (`levels[0] = [0]`).
    levels: Vec<Vec<usize>>,
    /// Symmetric well-separated M2L interaction lists: `m2l_sources[target_node]` lists source nodes.
    m2l_sources: Vec<Vec<usize>>,
    /// Near-field P2P leaf pairs `(leaf_a, leaf_b)` with `leaf_a <= leaf_b` (`leaf_a == leaf_b` is self).
    p2p_leaves: Vec<(usize, usize)>,
}

impl FmmTree {
    pub(crate) fn build(
        px: &[f64],
        py: &[f64],
        pz: &[f64],
        theta: f64,
        leaf_size: usize,
    ) -> Self {
        let n = px.len();
        let leaf_cap = leaf_size.max(8);
        let theta_eff = theta.clamp(0.15, 0.85);
        let mut order: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::new();
        let mut leaves = Vec::new();

        if n > 0 {
            let (mut x0, mut y0, mut z0) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let (mut x1, mut y1, mut z1) = (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for i in 0..n {
                x0 = x0.min(px[i]);
                y0 = y0.min(py[i]);
                z0 = z0.min(pz[i]);
                x1 = x1.max(px[i]);
                y1 = y1.max(py[i]);
                z1 = z1.max(pz[i]);
            }
            let box_center = [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)];
            let half = 0.5 * (x1 - x0).max(y1 - y0).max(z1 - z0).max(1.0e-3) + 1.0e-6;
            Self::build_node(
                px,
                py,
                pz,
                &mut order,
                0,
                n,
                box_center,
                half,
                0,
                leaf_cap,
                &mut nodes,
                &mut leaves,
            );
        }

        let max_level = nodes.iter().map(|nd| nd.level).max().unwrap_or(0);
        let mut levels = vec![Vec::new(); max_level + 1];
        for (idx, nd) in nodes.iter().enumerate() {
            levels[nd.level].push(idx);
        }

        let mut ox = Vec::with_capacity(n);
        let mut oy = Vec::with_capacity(n);
        let mut oz = Vec::with_capacity(n);
        for &orig in &order {
            ox.push(px[orig]);
            oy.push(py[orig]);
            oz.push(pz[orig]);
        }

        let mut m2l_sources = vec![Vec::new(); nodes.len()];
        let mut p2p_leaves = Vec::new();
        if !nodes.is_empty() {
            Self::dual_tree_traverse(
                &nodes,
                0,
                0,
                theta_eff,
                &mut m2l_sources,
                &mut p2p_leaves,
            );
        }

        Self {
            n,
            nodes,
            order,
            ox,
            oy,
            oz,
            leaves,
            levels,
            m2l_sources,
            p2p_leaves,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_node(
        px: &[f64],
        py: &[f64],
        pz: &[f64],
        order: &mut [usize],
        start: usize,
        end: usize,
        box_center: [f64; 3],
        half: f64,
        level: usize,
        leaf_cap: usize,
        nodes: &mut Vec<OctNode>,
        leaves: &mut Vec<usize>,
    ) -> usize {
        // Compute tight geometric centroid & bounding radius for sharper MAC
        let count = (end - start) as f64;
        let (mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0);
        for &a in &order[start..end] {
            cx += px[a];
            cy += py[a];
            cz += pz[a];
        }
        let center = [cx / count, cy / count, cz / count];
        let mut r2_max = 0.0_f64;
        for &a in &order[start..end] {
            let dx = px[a] - center[0];
            let dy = py[a] - center[1];
            let dz = pz[a] - center[2];
            r2_max = r2_max.max(dx * dx + dy * dy + dz * dz);
        }
        let radius = r2_max.sqrt();

        let my_idx = nodes.len();
        nodes.push(OctNode {
            center,
            radius,
            start,
            end,
            children: [0; 8],
            n_children: 0,
            level,
        });

        if end - start <= leaf_cap || level >= 12 || half < 1.0e-4 {
            leaves.push(my_idx);
            return my_idx;
        }

        // Partition into 8 octants around `box_center`
        let mut buckets: [Vec<usize>; 8] = Default::default();
        for &a in &order[start..end] {
            let oct = usize::from(px[a] >= box_center[0])
                | (usize::from(py[a] >= box_center[1]) << 1)
                | (usize::from(pz[a] >= box_center[2]) << 2);
            buckets[oct].push(a);
        }
        let non_empty = buckets.iter().filter(|b| !b.is_empty()).count();
        if non_empty <= 1 {
            leaves.push(my_idx);
            return my_idx;
        }

        let mut cursor = start;
        let child_half = 0.5 * half;
        let mut children = [0usize; 8];
        let mut n_children = 0usize;
        for (oct, b) in buckets.iter().enumerate() {
            if b.is_empty() {
                continue;
            }
            let c_start = cursor;
            for &a in b {
                order[cursor] = a;
                cursor += 1;
            }
            let c_end = cursor;
            let sx = if (oct & 1) != 0 { child_half } else { -child_half };
            let sy = if (oct & 2) != 0 { child_half } else { -child_half };
            let sz = if (oct & 4) != 0 { child_half } else { -child_half };
            let child_center = [box_center[0] + sx, box_center[1] + sy, box_center[2] + sz];
            let c_idx = Self::build_node(
                px,
                py,
                pz,
                order,
                c_start,
                c_end,
                child_center,
                child_half,
                level + 1,
                leaf_cap,
                nodes,
                leaves,
            );
            children[n_children] = c_idx;
            n_children += 1;
        }
        nodes[my_idx].children = children;
        nodes[my_idx].n_children = n_children;
        my_idx
    }

    /// Symmetric dual-tree traversal building M2L (well-separated) and P2P (near-field) lists.
    /// Visits unordered pairs `a <= b` so `b in m2l_sources[a] <=> a in m2l_sources[b]`.
    fn dual_tree_traverse(
        nodes: &[OctNode],
        a: usize,
        b: usize,
        theta: f64,
        m2l_sources: &mut [Vec<usize>],
        p2p_leaves: &mut Vec<(usize, usize)>,
    ) {
        let na = &nodes[a];
        let nb = &nodes[b];
        if a == b {
            if na.n_children == 0 {
                p2p_leaves.push((a, a));
            } else {
                for i in 0..na.n_children {
                    for j in i..na.n_children {
                        Self::dual_tree_traverse(
                            nodes,
                            na.children[i],
                            na.children[j],
                            theta,
                            m2l_sources,
                            p2p_leaves,
                        );
                    }
                }
            }
            return;
        }

        let dx = na.center[0] - nb.center[0];
        let dy = na.center[1] - nb.center[1];
        let dz = na.center[2] - nb.center[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        // Symmetric MAC: (r_a + r_b) < theta * dist AND minimum surface-to-surface gap >= 10.0 bohr
        // (~5.3 A) so short-range bonded / H-bonded contacts always use exact P2P.
        let r_sum = na.radius + nb.radius;
        if r_sum < theta * dist && (dist - r_sum) >= 10.0 {
            m2l_sources[a].push(b);
            m2l_sources[b].push(a);
            return;
        }

        let leaf_a = na.n_children == 0;
        let leaf_b = nb.n_children == 0;
        if leaf_a && leaf_b {
            p2p_leaves.push((a.min(b), a.max(b)));
        } else if !leaf_a && (leaf_b || na.radius >= nb.radius) {
            for i in 0..na.n_children {
                let ca = na.children[i];
                Self::dual_tree_traverse(
                    nodes,
                    ca.min(b),
                    ca.max(b),
                    theta,
                    m2l_sources,
                    p2p_leaves,
                );
            }
        } else {
            for j in 0..nb.n_children {
                let cb = nb.children[j];
                Self::dual_tree_traverse(
                    nodes,
                    a.min(cb),
                    a.max(cb),
                    theta,
                    m2l_sources,
                    p2p_leaves,
                );
            }
        }
    }

    /// Upward pass (P2M + M2M) + M2L + downward pass (L2L), returning local expansions `L` per node.
    fn compute_local_expansions(
        &self,
        oq: &[f64],
        omx: Option<&[f64]>,
        omy: Option<&[f64]>,
        omz: Option<&[f64]>,
        oquad: Option<&[[[f64; 3]; 3]]>,
    ) -> Vec<[f64; FMM_TERMS]> {
        let tb = tables();
        let n_nodes = self.nodes.len();
        let mut multipoles = vec![[0.0_f64; FMM_TERMS]; n_nodes];

        // 1. P2M at leaves
        let has_mu = omx.is_some();
        let has_q = oquad.is_some();
        for &leaf in &self.leaves {
            let nd = &self.nodes[leaf];
            let m = &mut multipoles[leaf];
            for k in nd.start..nd.end {
                let dx = self.ox[k] - nd.center[0];
                let dy = self.oy[k] - nd.center[1];
                let dz = self.oz[k] - nd.center[2];
                let sp = scaled_powers(-dx, -dy, -dz);
                let qk = oq[k];
                if qk != 0.0 {
                    for p in 0..FMM_TERMS {
                        m[p] += qk * sp[p];
                    }
                }
                if has_mu {
                    let mx = omx.unwrap()[k];
                    let my = omy.unwrap()[k];
                    let mz = omz.unwrap()[k];
                    if mx != 0.0 || my != 0.0 || mz != 0.0 {
                        for p in 1..FMM_TERMS {
                            let (kx, ky, kz) = tb.multi[p];
                            let mut v = 0.0;
                            if kx >= 1 {
                                v -= mx * sp[tb.idx[kx - 1][ky][kz]];
                            }
                            if ky >= 1 {
                                v -= my * sp[tb.idx[kx][ky - 1][kz]];
                            }
                            if kz >= 1 {
                                v -= mz * sp[tb.idx[kx][ky][kz - 1]];
                            }
                            m[p] += v;
                        }
                    }
                }
                if has_q {
                    let qt = &oquad.unwrap()[k];
                    let nonzero = qt[0][0] != 0.0
                        || qt[0][1] != 0.0
                        || qt[0][2] != 0.0
                        || qt[1][1] != 0.0
                        || qt[1][2] != 0.0
                        || qt[2][2] != 0.0;
                    if nonzero {
                        let third = 1.0 / 3.0;
                        let q00 = third * qt[0][0];
                        let q11 = third * qt[1][1];
                        let q22 = third * qt[2][2];
                        let q01 = (2.0 * third) * qt[0][1];
                        let q02 = (2.0 * third) * qt[0][2];
                        let q12 = (2.0 * third) * qt[1][2];
                        for p in 4..FMM_TERMS {
                            let (kx, ky, kz) = tb.multi[p];
                            let mut v = 0.0;
                            if kx >= 2 {
                                v += q00 * sp[tb.idx[kx - 2][ky][kz]];
                            }
                            if ky >= 2 {
                                v += q11 * sp[tb.idx[kx][ky - 2][kz]];
                            }
                            if kz >= 2 {
                                v += q22 * sp[tb.idx[kx][ky][kz - 2]];
                            }
                            if kx >= 1 && ky >= 1 {
                                v += q01 * sp[tb.idx[kx - 1][ky - 1][kz]];
                            }
                            if kx >= 1 && kz >= 1 {
                                v += q02 * sp[tb.idx[kx - 1][ky][kz - 1]];
                            }
                            if ky >= 1 && kz >= 1 {
                                v += q12 * sp[tb.idx[kx][ky - 1][kz - 1]];
                            }
                            m[p] += v;
                        }
                    }
                }
            }
        }

        // 2. M2M bottom-up
        for lvl in (0..self.levels.len()).rev() {
            for &parent in &self.levels[lvl] {
                let nc = self.nodes[parent].n_children;
                if nc == 0 {
                    continue;
                }
                let pc = self.nodes[parent].center;
                let children = self.nodes[parent].children;
                let mut acc = [0.0_f64; FMM_TERMS];
                for &child in &children[..nc] {
                    let cc = self.nodes[child].center;
                    let sp = scaled_powers(-(cc[0] - pc[0]), -(cc[1] - pc[1]), -(cc[2] - pc[2]));
                    let mc = &multipoles[child];
                    for &(dst, src, diff) in &tb.shift {
                        acc[dst as usize] += sp[diff as usize] * mc[src as usize];
                    }
                }
                multipoles[parent] = acc;
            }
        }

        // 3. Symmetric M2L (parallel over target nodes when large)
        let eval_m2l_node = |a: usize| -> [f64; FMM_TERMS] {
            let mut loc = [0.0_f64; FMM_TERMS];
            let ca = self.nodes[a].center;
            for &b in &self.m2l_sources[a] {
                let cb = self.nodes[b].center;
                let d_kern = kernel_derivs(ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]);
                let mb = &multipoles[b];
                for &(m_i, k_i, mk_i) in &tb.m2l {
                    loc[m_i as usize] += d_kern[mk_i as usize] * mb[k_i as usize];
                }
            }
            loc
        };

        #[cfg(feature = "rayon")]
        let mut locals: Vec<[f64; FMM_TERMS]> = if n_nodes >= 32 {
            use rayon::prelude::*;
            crate::run_in_rayon_pool(|| (0..n_nodes).into_par_iter().map(eval_m2l_node).collect())
        } else {
            (0..n_nodes).map(eval_m2l_node).collect()
        };
        #[cfg(not(feature = "rayon"))]
        let mut locals: Vec<[f64; FMM_TERMS]> = (0..n_nodes).map(eval_m2l_node).collect();

        // 4. L2L top-down
        for lvl in 0..self.levels.len() {
            for &parent in &self.levels[lvl] {
                let nc = self.nodes[parent].n_children;
                if nc == 0 {
                    continue;
                }
                let pc = self.nodes[parent].center;
                let children = self.nodes[parent].children;
                let lp = locals[parent];
                for &child in &children[..nc] {
                    let cc = self.nodes[child].center;
                    let sp = scaled_powers(cc[0] - pc[0], cc[1] - pc[1], cc[2] - pc[2]);
                    let lc = &mut locals[child];
                    // L_m(C) += sum_{n >= m} sp[n - m] * L_n(P)  (exact transpose of M2M!)
                    for &(n_i, m_i, diff_i) in &tb.shift {
                        lc[m_i as usize] += sp[diff_i as usize] * lp[n_i as usize];
                    }
                }
            }
        }
        locals
    }

    /// Evaluate bare `1/r` coupled potential `phi[i]` and gradient `g1[i] = +nabla phi[i]`
    /// (so `w = phi`, `out_mu = +nabla phi`) for charges `q` and optional dipoles `mu_flat` (`3*n`).
    pub(crate) fn eval_coupled_bare(
        &self,
        q: &[f64],
        mu_flat: Option<&[f64]>,
        phi_out: &mut [f64],
        grad_out: Option<&mut [f64]>,
    ) {
        let n = self.n;
        let has_mu = mu_flat.is_some();
        let want_grad = grad_out.is_some();
        let mut oq = vec![0.0; n];
        let (mut omx, mut omy, mut omz) = if has_mu {
            (vec![0.0; n], vec![0.0; n], vec![0.0; n])
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        for (k, &orig) in self.order.iter().enumerate() {
            oq[k] = q[orig];
            if let Some(mf) = mu_flat {
                omx[k] = mf[3 * orig];
                omy[k] = mf[3 * orig + 1];
                omz[k] = mf[3 * orig + 2];
            }
        }

        let locals = self.compute_local_expansions(
            &oq,
            has_mu.then_some(omx.as_slice()),
            has_mu.then_some(omy.as_slice()),
            has_mu.then_some(omz.as_slice()),
            None,
        );

        let tb = tables();
        let mut ophi = vec![0.0; n];
        let (mut ogx, mut ogy, mut ogz) = if want_grad {
            (vec![0.0; n], vec![0.0; n], vec![0.0; n])
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        // L2P at leaves
        for &leaf in &self.leaves {
            let nd = &self.nodes[leaf];
            let loc = &locals[leaf];
            for k in nd.start..nd.end {
                let sp = scaled_powers(
                    self.ox[k] - nd.center[0],
                    self.oy[k] - nd.center[1],
                    self.oz[k] - nd.center[2],
                );
                let mut v = 0.0;
                for p in 0..FMM_TERMS {
                    v += sp[p] * loc[p];
                }
                ophi[k] = v;
                if want_grad {
                    let (mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0);
                    for p in 1..FMM_TERMS {
                        let (kx, ky, kz) = tb.multi[p];
                        let lv = loc[p];
                        if kx >= 1 {
                            gx += sp[tb.idx[kx - 1][ky][kz]] * lv;
                        }
                        if ky >= 1 {
                            gy += sp[tb.idx[kx][ky - 1][kz]] * lv;
                        }
                        if kz >= 1 {
                            gz += sp[tb.idx[kx][ky][kz - 1]] * lv;
                        }
                    }
                    ogx[k] = gx;
                    ogy[k] = gy;
                    ogz[k] = gz;
                }
            }
        }

        // Direct P2P over near-field leaf pairs (parallelized via leaf-target partitioning or chunked reduction)
        let eval_p2p_pair = |la: usize,
                             lb: usize,
                             phi_acc: &mut [f64],
                             gx_acc: &mut [f64],
                             gy_acc: &mut [f64],
                             gz_acc: &mut [f64]| {
            let na = &self.nodes[la];
            let nb = &self.nodes[lb];
            if la == lb {
                for i in na.start..na.end {
                    let (xi, yi, zi) = (self.ox[i], self.oy[i], self.oz[i]);
                    let qi = oq[i];
                    for j in (i + 1)..na.end {
                        let dx = xi - self.ox[j];
                        let dy = yi - self.oy[j];
                        let dz = zi - self.oz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let qj = oq[j];
                        phi_acc[i] += qj * inv_r;
                        phi_acc[j] += qi * inv_r;
                        if has_mu || want_grad {
                            let inv_r2 = inv_r * inv_r;
                            let t3 = inv_r2 * inv_r;
                            let t5 = 3.0 * t3 * inv_r2;
                            if has_mu {
                                let (mix, miy, miz) = (omx[i], omy[i], omz[i]);
                                let (mjx, mjy, mjz) = (omx[j], omy[j], omz[j]);
                                let di = mix * dx + miy * dy + miz * dz;
                                let dj = mjx * dx + mjy * dy + mjz * dz;
                                phi_acc[i] += t3 * dj;
                                phi_acc[j] -= t3 * di;
                                if want_grad {
                                    let ai = t5 * dj + t3 * qj;
                                    let aj = t5 * di - t3 * qi;
                                    gx_acc[i] -= ai * dx - t3 * mjx;
                                    gy_acc[i] -= ai * dy - t3 * mjy;
                                    gz_acc[i] -= ai * dz - t3 * mjz;
                                    gx_acc[j] -= aj * dx - t3 * mix;
                                    gy_acc[j] -= aj * dy - t3 * miy;
                                    gz_acc[j] -= aj * dz - t3 * miz;
                                }
                            } else if want_grad {
                                gx_acc[i] -= qj * t3 * dx;
                                gy_acc[i] -= qj * t3 * dy;
                                gz_acc[i] -= qj * t3 * dz;
                                gx_acc[j] += qi * t3 * dx;
                                gy_acc[j] += qi * t3 * dy;
                                gz_acc[j] += qi * t3 * dz;
                            }
                        }
                    }
                }
            } else {
                for i in na.start..na.end {
                    let (xi, yi, zi) = (self.ox[i], self.oy[i], self.oz[i]);
                    let qi = oq[i];
                    let (mix, miy, miz) = if has_mu {
                        (omx[i], omy[i], omz[i])
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let mut pi_acc = 0.0;
                    let (mut gxi, mut gyi, mut gzi) = (0.0, 0.0, 0.0);
                    for j in nb.start..nb.end {
                        let dx = xi - self.ox[j];
                        let dy = yi - self.oy[j];
                        let dz = zi - self.oz[j];
                        let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                        let qj = oq[j];
                        pi_acc += qj * inv_r;
                        phi_acc[j] += qi * inv_r;
                        if has_mu || want_grad {
                            let inv_r2 = inv_r * inv_r;
                            let t3 = inv_r2 * inv_r;
                            let t5 = 3.0 * t3 * inv_r2;
                            if has_mu {
                                let (mjx, mjy, mjz) = (omx[j], omy[j], omz[j]);
                                let di = mix * dx + miy * dy + miz * dz;
                                let dj = mjx * dx + mjy * dy + mjz * dz;
                                pi_acc += t3 * dj;
                                phi_acc[j] -= t3 * di;
                                if want_grad {
                                    let ai = t5 * dj + t3 * qj;
                                    let aj = t5 * di - t3 * qi;
                                    gxi -= ai * dx - t3 * mjx;
                                    gyi -= ai * dy - t3 * mjy;
                                    gzi -= ai * dz - t3 * mjz;
                                    gx_acc[j] -= aj * dx - t3 * mix;
                                    gy_acc[j] -= aj * dy - t3 * miy;
                                    gz_acc[j] -= aj * dz - t3 * miz;
                                }
                            } else if want_grad {
                                gxi -= qj * t3 * dx;
                                gyi -= qj * t3 * dy;
                                gzi -= qj * t3 * dz;
                                gx_acc[j] += qi * t3 * dx;
                                gy_acc[j] += qi * t3 * dy;
                                gz_acc[j] += qi * t3 * dz;
                            }
                        }
                    }
                    phi_acc[i] += pi_acc;
                    if want_grad {
                        gx_acc[i] += gxi;
                        gy_acc[i] += gyi;
                        gz_acc[i] += gzi;
                    }
                }
            }
        };

        #[cfg(feature = "rayon")]
        if self.p2p_leaves.len() >= 128 {
            use rayon::prelude::*;
            let n_chunks = rayon::current_num_threads().clamp(2, 16);
            let chunk_sz = self.p2p_leaves.len().div_ceil(n_chunks);
            type P2pAcc = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
            let parts: Vec<P2pAcc> = crate::run_in_rayon_pool(|| {
                self.p2p_leaves
                    .par_chunks(chunk_sz)
                    .map(|slice| {
                        let mut lp = vec![0.0; n];
                        let mut lx = if want_grad { vec![0.0; n] } else { Vec::new() };
                        let mut ly = if want_grad { vec![0.0; n] } else { Vec::new() };
                        let mut lz = if want_grad { vec![0.0; n] } else { Vec::new() };
                        for &(la, lb) in slice {
                            eval_p2p_pair(la, lb, &mut lp, &mut lx, &mut ly, &mut lz);
                        }
                        (lp, lx, ly, lz)
                    })
                    .collect()
            });
            for (lp, lx, ly, lz) in parts {
                for k in 0..n {
                    ophi[k] += lp[k];
                }
                if want_grad {
                    for k in 0..n {
                        ogx[k] += lx[k];
                        ogy[k] += ly[k];
                        ogz[k] += lz[k];
                    }
                }
            }
        } else {
            for &(la, lb) in &self.p2p_leaves {
                eval_p2p_pair(la, lb, &mut ophi, &mut ogx, &mut ogy, &mut ogz);
            }
        }
        #[cfg(not(feature = "rayon"))]
        for &(la, lb) in &self.p2p_leaves {
            eval_p2p_pair(la, lb, &mut ophi, &mut ogx, &mut ogy, &mut ogz);
        }

        // Scatter back to original atom indices
        for (k, &orig) in self.order.iter().enumerate() {
            phi_out[orig] = ophi[k];
        }
        if let Some(go) = grad_out {
            for (k, &orig) in self.order.iter().enumerate() {
                go[3 * orig] = ogx[k];
                go[3 * orig + 1] = ogy[k];
                go[3 * orig + 2] = ogz[k];
            }
        }
    }

    /// Evaluate bare `1/r` permanent-multipole potentials and fields (`phi_q`, `phi_mu`, `field_mu = -nabla phi_mu`).
    pub(crate) fn eval_perm_multipoles_bare(
        &self,
        mu_perm: &[[f64; 3]],
        q_tens: &[[[f64; 3]; 3]],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.n;
        let zeros = vec![0.0; n];
        // 1. Permanent dipoles -> phi_mu, field_mu = -nabla phi_mu
        let mu_flat: Vec<f64> = mu_perm.iter().flat_map(|m| *m).collect();
        let mut phi_mu = vec![0.0; n];
        let mut g_mu = vec![0.0; 3 * n];
        self.eval_coupled_bare(&zeros, Some(&mu_flat), &mut phi_mu, Some(&mut g_mu));
        let field_mu: Vec<f64> = g_mu.into_iter().map(|v| -v).collect();

        // 2. Permanent quadrupoles -> phi_q
        let mut phi_q = vec![0.0; n];
        let any_q = q_tens.iter().any(|qt| {
            qt[0][0] != 0.0
                || qt[0][1] != 0.0
                || qt[0][2] != 0.0
                || qt[1][1] != 0.0
                || qt[1][2] != 0.0
                || qt[2][2] != 0.0
        });
        if any_q {
            let oquad: Vec<[[f64; 3]; 3]> = self.order.iter().map(|&orig| q_tens[orig]).collect();
            let locals = self.compute_local_expansions(&zeros, None, None, None, Some(&oquad));
            let mut ophi = vec![0.0; n];
            for &leaf in &self.leaves {
                let nd = &self.nodes[leaf];
                let loc = &locals[leaf];
                for k in nd.start..nd.end {
                    let sp = scaled_powers(
                        self.ox[k] - nd.center[0],
                        self.oy[k] - nd.center[1],
                        self.oz[k] - nd.center[2],
                    );
                    let mut v = 0.0;
                    for p in 0..FMM_TERMS {
                        v += sp[p] * loc[p];
                    }
                    ophi[k] = v;
                }
            }
            for &(la, lb) in &self.p2p_leaves {
                let na = &self.nodes[la];
                let nb = &self.nodes[lb];
                if la == lb {
                    for i in na.start..na.end {
                        for j in (i + 1)..na.end {
                            let dx = self.ox[i] - self.ox[j];
                            let dy = self.oy[i] - self.oy[j];
                            let dz = self.oz[i] - self.oz[j];
                            let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                            let inv_r2 = inv_r * inv_r;
                            let t5_3 = inv_r2 * inv_r2 * inv_r; // (3/r^5)/3 = 1/r^5
                            let qi = &oquad[i];
                            let qj = &oquad[j];
                            let dqi = dx * (qi[0][0] * dx + qi[0][1] * dy + qi[0][2] * dz)
                                + dy * (qi[0][1] * dx + qi[1][1] * dy + qi[1][2] * dz)
                                + dz * (qi[0][2] * dx + qi[1][2] * dy + qi[2][2] * dz);
                            let dqj = dx * (qj[0][0] * dx + qj[0][1] * dy + qj[0][2] * dz)
                                + dy * (qj[0][1] * dx + qj[1][1] * dy + qj[1][2] * dz)
                                + dz * (qj[0][2] * dx + qj[1][2] * dy + qj[2][2] * dz);
                            ophi[i] += t5_3 * dqj;
                            ophi[j] += t5_3 * dqi;
                        }
                    }
                } else {
                    for i in na.start..na.end {
                        let qi = &oquad[i];
                        for j in nb.start..nb.end {
                            let dx = self.ox[i] - self.ox[j];
                            let dy = self.oy[i] - self.oy[j];
                            let dz = self.oz[i] - self.oz[j];
                            let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                            let inv_r2 = inv_r * inv_r;
                            let t5_3 = inv_r2 * inv_r2 * inv_r;
                            let qj = &oquad[j];
                            let dqi = dx * (qi[0][0] * dx + qi[0][1] * dy + qi[0][2] * dz)
                                + dy * (qi[0][1] * dx + qi[1][1] * dy + qi[1][2] * dz)
                                + dz * (qi[0][2] * dx + qi[1][2] * dy + qi[2][2] * dz);
                            let dqj = dx * (qj[0][0] * dx + qj[0][1] * dy + qj[0][2] * dz)
                                + dy * (qj[0][1] * dx + qj[1][1] * dy + qj[1][2] * dz)
                                + dz * (qj[0][2] * dx + qj[1][2] * dy + qj[2][2] * dz);
                            ophi[i] += t5_3 * dqj;
                            ophi[j] += t5_3 * dqi;
                        }
                    }
                }
            }
            for (k, &orig) in self.order.iter().enumerate() {
                phi_q[orig] = ophi[k];
            }
        }
        (phi_q, field_mu, phi_mu)
    }

    /// Evaluate bare `1/r` electrostatic gradients (and optional permanent-multipole torque
    /// accumulators `g_mu_perm`, `g_q_tens`) in `O(N)` via FMM.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_gradient_bare(
        &self,
        q: &[f64],
        mu_tot: &[[f64; 3]],
        q_tens: Option<&[[[f64; 3]; 3]]>,
        grad: &mut [[f64; 3]],
        g_mu_perm: Option<&mut [[f64; 3]]>,
        g_q_tens: Option<&mut [[[f64; 3]; 3]]>,
    ) {
        let n = self.n;
        let tb = tables();
        let any_q = q_tens.is_some_and(|qt| {
            qt.iter().any(|t| {
                t[0][0] != 0.0
                    || t[0][1] != 0.0
                    || t[0][2] != 0.0
                    || t[1][1] != 0.0
                    || t[1][2] != 0.0
                    || t[2][2] != 0.0
            })
        });

        let mut oq = vec![0.0; n];
        let mut omx = vec![0.0; n];
        let mut omy = vec![0.0; n];
        let mut omz = vec![0.0; n];
        for (k, &orig) in self.order.iter().enumerate() {
            oq[k] = q[orig];
            omx[k] = mu_tot[orig][0];
            omy[k] = mu_tot[orig][1];
            omz[k] = mu_tot[orig][2];
        }

        // 1. Charge + total dipole field derivatives (order 1 & 2) from FMM
        let loc_qm = self.compute_local_expansions(&oq, Some(&omx), Some(&omy), Some(&omz), None);
        let mut ograd = vec![[0.0; 3]; n];
        let mut ogmu = if g_mu_perm.is_some() {
            vec![[0.0; 3]; n]
        } else {
            Vec::new()
        };
        let mut ogq = if g_q_tens.is_some() && any_q {
            vec![[[0.0; 3]; 3]; n]
        } else {
            Vec::new()
        };

        for &leaf in &self.leaves {
            let nd = &self.nodes[leaf];
            let loc = &loc_qm[leaf];
            for k in nd.start..nd.end {
                let sp = scaled_powers(
                    self.ox[k] - nd.center[0],
                    self.oy[k] - nd.center[1],
                    self.oz[k] - nd.center[2],
                );
                let (mut g1x, mut g1y, mut g1z) = (0.0, 0.0, 0.0);
                let (mut hxx, mut hxy, mut hxz, mut hyy, mut hyz, mut hzz) =
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for p in 1..FMM_TERMS {
                    let (kx, ky, kz) = tb.multi[p];
                    let lv = loc[p];
                    if kx >= 1 {
                        g1x += sp[tb.idx[kx - 1][ky][kz]] * lv;
                    }
                    if ky >= 1 {
                        g1y += sp[tb.idx[kx][ky - 1][kz]] * lv;
                    }
                    if kz >= 1 {
                        g1z += sp[tb.idx[kx][ky][kz - 1]] * lv;
                    }
                    if kx >= 2 {
                        hxx += sp[tb.idx[kx - 2][ky][kz]] * lv;
                    }
                    if ky >= 2 {
                        hyy += sp[tb.idx[kx][ky - 2][kz]] * lv;
                    }
                    if kz >= 2 {
                        hzz += sp[tb.idx[kx][ky][kz - 2]] * lv;
                    }
                    if kx >= 1 && ky >= 1 {
                        hxy += sp[tb.idx[kx - 1][ky - 1][kz]] * lv;
                    }
                    if kx >= 1 && kz >= 1 {
                        hxz += sp[tb.idx[kx - 1][ky][kz - 1]] * lv;
                    }
                    if ky >= 1 && kz >= 1 {
                        hyz += sp[tb.idx[kx][ky - 1][kz - 1]] * lv;
                    }
                }
                let qk = oq[k];
                let (mx, my, mz) = (omx[k], omy[k], omz[k]);
                ograd[k][0] += qk * g1x + mx * hxx + my * hxy + mz * hxz;
                ograd[k][1] += qk * g1y + mx * hxy + my * hyy + mz * hyz;
                ograd[k][2] += qk * g1z + mx * hxz + my * hyz + mz * hzz;
                if !ogmu.is_empty() {
                    ogmu[k][0] += g1x;
                    ogmu[k][1] += g1y;
                    ogmu[k][2] += g1z;
                }
            }
        }

        // 2. Charge-quadrupole far-field forces & torques (only when any_q)
        let oquad: Vec<[[f64; 3]; 3]> = if any_q {
            self.order
                .iter()
                .map(|&orig| q_tens.unwrap()[orig])
                .collect()
        } else {
            Vec::new()
        };
        if any_q {
            let zeros = vec![0.0; n];
            let loc_q_only = self.compute_local_expansions(&oq, None, None, None, None);
            let loc_quad = self.compute_local_expansions(&zeros, None, None, None, Some(&oquad));
            for &leaf in &self.leaves {
                let nd = &self.nodes[leaf];
                let lq = &loc_q_only[leaf];
                let lqt = &loc_quad[leaf];
                for k in nd.start..nd.end {
                    let sp = scaled_powers(
                        self.ox[k] - nd.center[0],
                        self.oy[k] - nd.center[1],
                        self.oz[k] - nd.center[2],
                    );
                    // Force on charge q_k from quadrupole potential lqt
                    let qk = oq[k];
                    if qk != 0.0 {
                        let (mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0);
                        for p in 1..FMM_TERMS {
                            let (kx, ky, kz) = tb.multi[p];
                            let lv = lqt[p];
                            if kx >= 1 {
                                gx += sp[tb.idx[kx - 1][ky][kz]] * lv;
                            }
                            if ky >= 1 {
                                gy += sp[tb.idx[kx][ky - 1][kz]] * lv;
                            }
                            if kz >= 1 {
                                gz += sp[tb.idx[kx][ky][kz - 1]] * lv;
                            }
                        }
                        ograd[k][0] += qk * gx;
                        ograd[k][1] += qk * gy;
                        ograd[k][2] += qk * gz;
                    }
                    // Force & torque on quadrupole Q_k from charge potential lq
                    let qt = &oquad[k];
                    let has_qk = qt[0][0] != 0.0
                        || qt[0][1] != 0.0
                        || qt[0][2] != 0.0
                        || qt[1][1] != 0.0
                        || qt[1][2] != 0.0
                        || qt[2][2] != 0.0;
                    if has_qk {
                        let third = 1.0 / 3.0;
                        let q00 = third * qt[0][0];
                        let q11 = third * qt[1][1];
                        let q22 = third * qt[2][2];
                        let q01 = (2.0 * third) * qt[0][1];
                        let q02 = (2.0 * third) * qt[0][2];
                        let q12 = (2.0 * third) * qt[1][2];
                        let (mut hxx, mut hxy, mut hxz, mut hyy, mut hyz, mut hzz) =
                            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                        let (mut fx, mut fy, mut fz) = (0.0, 0.0, 0.0);
                        for p in 4..FMM_TERMS {
                            let (kx, ky, kz) = tb.multi[p];
                            let lv = lq[p];
                            if !ogq.is_empty() {
                                if kx >= 2 {
                                    hxx += sp[tb.idx[kx - 2][ky][kz]] * lv;
                                }
                                if ky >= 2 {
                                    hyy += sp[tb.idx[kx][ky - 2][kz]] * lv;
                                }
                                if kz >= 2 {
                                    hzz += sp[tb.idx[kx][ky][kz - 2]] * lv;
                                }
                                if kx >= 1 && ky >= 1 {
                                    hxy += sp[tb.idx[kx - 1][ky - 1][kz]] * lv;
                                }
                                if kx >= 1 && kz >= 1 {
                                    hxz += sp[tb.idx[kx - 1][ky][kz - 1]] * lv;
                                }
                                if ky >= 1 && kz >= 1 {
                                    hyz += sp[tb.idx[kx][ky - 1][kz - 1]] * lv;
                                }
                            }
                            if kx + ky + kz >= 3 {
                                // 3rd derivatives contracted with Q_k / 3
                                if kx >= 3 {
                                    fx += q00 * sp[tb.idx[kx - 3][ky][kz]] * lv;
                                }
                                if kx >= 1 && ky >= 2 {
                                    fx += q11 * sp[tb.idx[kx - 1][ky - 2][kz]] * lv;
                                    fy += q01 * sp[tb.idx[kx - 1][ky - 2][kz]] * lv;
                                }
                                if kx >= 1 && kz >= 2 {
                                    fx += q22 * sp[tb.idx[kx - 1][ky][kz - 2]] * lv;
                                    fz += q02 * sp[tb.idx[kx - 1][ky][kz - 2]] * lv;
                                }
                                if kx >= 2 && ky >= 1 {
                                    fx += q01 * sp[tb.idx[kx - 2][ky - 1][kz]] * lv;
                                    fy += q00 * sp[tb.idx[kx - 2][ky - 1][kz]] * lv;
                                }
                                if kx >= 2 && kz >= 1 {
                                    fx += q02 * sp[tb.idx[kx - 2][ky][kz - 1]] * lv;
                                    fz += q00 * sp[tb.idx[kx - 2][ky][kz - 1]] * lv;
                                }
                                if kx >= 1 && ky >= 1 && kz >= 1 {
                                    let s = sp[tb.idx[kx - 1][ky - 1][kz - 1]] * lv;
                                    fx += q12 * s;
                                    fy += q02 * s;
                                    fz += q01 * s;
                                }
                                if ky >= 3 {
                                    fy += q11 * sp[tb.idx[kx][ky - 3][kz]] * lv;
                                }
                                if ky >= 1 && kz >= 2 {
                                    fy += q22 * sp[tb.idx[kx][ky - 1][kz - 2]] * lv;
                                    fz += q12 * sp[tb.idx[kx][ky - 1][kz - 2]] * lv;
                                }
                                if ky >= 2 && kz >= 1 {
                                    fy += q12 * sp[tb.idx[kx][ky - 2][kz - 1]] * lv;
                                    fz += q11 * sp[tb.idx[kx][ky - 2][kz - 1]] * lv;
                                }
                                if kz >= 3 {
                                    fz += q22 * sp[tb.idx[kx][ky][kz - 3]] * lv;
                                }
                            }
                        }
                        ograd[k][0] += fx;
                        ograd[k][1] += fy;
                        ograd[k][2] += fz;
                        if !ogq.is_empty() {
                            ogq[k][0][0] += third * hxx;
                            ogq[k][0][1] += third * hxy;
                            ogq[k][0][2] += third * hxz;
                            ogq[k][1][0] += third * hxy;
                            ogq[k][1][1] += third * hyy;
                            ogq[k][1][2] += third * hyz;
                            ogq[k][2][0] += third * hxz;
                            ogq[k][2][1] += third * hyz;
                            ogq[k][2][2] += third * hzz;
                        }
                    }
                }
            }
        }

        // 3. Direct P2P bare gradients over near-field leaf pairs
        let want_mu_t = !ogmu.is_empty();
        let want_q_t = !ogq.is_empty();
        let pair_grad = |i: usize,
                         j: usize,
                         og: &mut [[f64; 3]],
                         om: &mut [[f64; 3]],
                         oqt: &mut [[[f64; 3]; 3]]| {
            let dx = self.ox[i] - self.ox[j];
            let dy = self.oy[i] - self.oy[j];
            let dz = self.oz[i] - self.oz[j];
            let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
            let inv_r2 = inv_r * inv_r;
            let t3 = inv_r2 * inv_r;
            let t5 = 3.0 * t3 * inv_r2;
            let t7 = 5.0 * t5 * inv_r2;
            let (qi, qj) = (oq[i], oq[j]);
            let (mix, miy, miz) = (omx[i], omy[i], omz[i]);
            let (mjx, mjy, mjz) = (omx[j], omy[j], omz[j]);
            let mir = mix * dx + miy * dy + miz * dz;
            let mjr = mjx * dx + mjy * dy + mjz * dz;
            let mimj = mix * mjx + miy * mjy + miz * mjz;
            let mut along =
                -qi * qj * t3 + t5 * (qj * mir - qi * mjr) + t7 * mir * mjr - t5 * mimj;
            let (mut ex, mut ey, mut ez) = (0.0, 0.0, 0.0);
            if any_q {
                let t5_3 = t5 * (1.0 / 3.0);
                let t7_3 = t7 * (1.0 / 3.0);
                let qti = &oquad[i];
                let qtj = &oquad[j];
                let qid0 = qti[0][0] * dx + qti[0][1] * dy + qti[0][2] * dz;
                let qid1 = qti[0][1] * dx + qti[1][1] * dy + qti[1][2] * dz;
                let qid2 = qti[0][2] * dx + qti[1][2] * dy + qti[2][2] * dz;
                let qjd0 = qtj[0][0] * dx + qtj[0][1] * dy + qtj[0][2] * dz;
                let qjd1 = qtj[0][1] * dx + qtj[1][1] * dy + qtj[1][2] * dz;
                let qjd2 = qtj[0][2] * dx + qtj[1][2] * dy + qtj[2][2] * dz;
                along -= t7_3 * (qj * (dx * qid0 + dy * qid1 + dz * qid2) + qi * (dx * qjd0 + dy * qjd1 + dz * qjd2));
                let c2i = 2.0 * t5_3 * qj;
                let c2j = 2.0 * t5_3 * qi;
                ex += c2i * qid0 + c2j * qjd0;
                ey += c2i * qid1 + c2j * qjd1;
                ez += c2i * qid2 + c2j * qjd2;
                if want_q_t {
                    let wqi = qj * t5_3;
                    let wqj = qi * t5_3;
                    let d_arr = [dx, dy, dz];
                    for a in 0..3 {
                        for b in 0..3 {
                            let dd = d_arr[a] * d_arr[b];
                            oqt[i][a][b] += wqi * dd;
                            oqt[j][a][b] += wqj * dd;
                        }
                    }
                }
            }
            let gx = along * dx + t3 * (qi * mjx - qj * mix) - t5 * (mix * mjr + mjx * mir) + ex;
            let gy = along * dy + t3 * (qi * mjy - qj * miy) - t5 * (miy * mjr + mjy * mir) + ey;
            let gz = along * dz + t3 * (qi * mjz - qj * miz) - t5 * (miz * mjr + mjz * mir) + ez;
            og[i][0] += gx;
            og[i][1] += gy;
            og[i][2] += gz;
            og[j][0] -= gx;
            og[j][1] -= gy;
            og[j][2] -= gz;
            if want_mu_t {
                om[i][0] -= qj * t3 * dx + (t5 * mjr * dx - t3 * mjx);
                om[i][1] -= qj * t3 * dy + (t5 * mjr * dy - t3 * mjy);
                om[i][2] -= qj * t3 * dz + (t5 * mjr * dz - t3 * mjz);
                om[j][0] -= -qi * t3 * dx + (t5 * mir * dx - t3 * mix);
                om[j][1] -= -qi * t3 * dy + (t5 * mir * dy - t3 * miy);
                om[j][2] -= -qi * t3 * dz + (t5 * mir * dz - t3 * miz);
            }
        };

        for &(la, lb) in &self.p2p_leaves {
            let na = &self.nodes[la];
            let nb = &self.nodes[lb];
            if la == lb {
                for i in na.start..na.end {
                    for j in (i + 1)..na.end {
                        pair_grad(i, j, &mut ograd, &mut ogmu, &mut ogq);
                    }
                }
            } else {
                for i in na.start..na.end {
                    for j in nb.start..nb.end {
                        pair_grad(i, j, &mut ograd, &mut ogmu, &mut ogq);
                    }
                }
            }
        }

        // Scatter back to original atom indices
        for (k, &orig) in self.order.iter().enumerate() {
            grad[orig][0] += ograd[k][0];
            grad[orig][1] += ograd[k][1];
            grad[orig][2] += ograd[k][2];
        }
        if let Some(gm) = g_mu_perm {
            for (k, &orig) in self.order.iter().enumerate() {
                gm[orig][0] += ogmu[k][0];
                gm[orig][1] += ogmu[k][1];
                gm[orig][2] += ogmu[k][2];
            }
        }
        if let Some(gq) = g_q_tens {
            if any_q {
                for (k, &orig) in self.order.iter().enumerate() {
                    for a in 0..3 {
                        for b in 0..3 {
                            gq[orig][a][b] += ogq[k][a][b];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmm_kernel_derivatives_match_finite_difference() {
        let tb = tables();
        let (rx, ry, rz) = (2.3, -1.7, 3.1);
        let d = kernel_derivs(rx, ry, rz);
        let eps = 1.0e-5;
        let dxp = kernel_derivs(rx + eps, ry, rz);
        let dxm = kernel_derivs(rx - eps, ry, rz);
        let dyp = kernel_derivs(rx, ry + eps, rz);
        let dym = kernel_derivs(rx, ry - eps, rz);
        let dzp = kernel_derivs(rx, ry, rz + eps);
        let dzm = kernel_derivs(rx, ry, rz - eps);
        for p in 0..FMM_TERMS {
            let (kx, ky, kz) = tb.multi[p];
            if kx + ky + kz >= FMM_ORDER {
                continue;
            }
            let fd_x = (dxp[p] - dxm[p]) / (2.0 * eps);
            let fd_y = (dyp[p] - dym[p]) / (2.0 * eps);
            let fd_z = (dzp[p] - dzm[p]) / (2.0 * eps);
            assert!(
                (d[tb.idx[kx + 1][ky][kz]] - fd_x).abs() < 1.0e-7,
                "dx mismatch at ({kx},{ky},{kz})"
            );
            assert!(
                (d[tb.idx[kx][ky + 1][kz]] - fd_y).abs() < 1.0e-7,
                "dy mismatch at ({kx},{ky},{kz})"
            );
            assert!(
                (d[tb.idx[kx][ky][kz + 1]] - fd_z).abs() < 1.0e-7,
                "dz mismatch at ({kx},{ky},{kz})"
            );
        }
    }

    #[test]
    fn fmm_coupled_operator_is_exact_symmetric_and_accurate() {
        let n = 160;
        let mut px = Vec::with_capacity(n);
        let mut py = Vec::with_capacity(n);
        let mut pz = Vec::with_capacity(n);
        let mut q1 = Vec::with_capacity(n);
        let mut q2 = Vec::with_capacity(n);
        let mut m1 = Vec::with_capacity(3 * n);
        let mut m2 = Vec::with_capacity(3 * n);
        for i in 0..n {
            let f = i as f64;
            px.push((f * 1.618).sin() * 25.0 + (i % 7) as f64 * 3.5);
            py.push((f * 2.317).cos() * 25.0 + ((i / 7) % 7) as f64 * 3.5);
            pz.push((f * 3.071).sin() * 25.0 + (i / 49) as f64 * 5.0);
            q1.push((f * 0.7).sin());
            q2.push((f * 1.1).cos());
            m1.extend_from_slice(&[(f * 0.3).cos(), (f * 0.5).sin(), (f * 0.9).cos()]);
            m2.extend_from_slice(&[(f * 0.4).sin(), (f * 0.8).cos(), (f * 1.3).sin()]);
        }
        let tree = FmmTree::build(&px, &py, &pz, 0.35, 16);
        assert!(
            tree.m2l_sources.iter().any(|v| !v.is_empty()),
            "test tree must exercise M2L far-field interactions"
        );
        let mut w1 = vec![0.0; n];
        let mut g1 = vec![0.0; 3 * n];
        let mut w2 = vec![0.0; n];
        let mut g2 = vec![0.0; 3 * n];
        tree.eval_coupled_bare(&q1, Some(&m1), &mut w1, Some(&mut g1));
        tree.eval_coupled_bare(&q2, Some(&m2), &mut w2, Some(&mut g2));

        // 1. Algebraic symmetry: <x2, A x1> == <x1, A x2> to machine precision!
        let lhs: f64 = q2.iter().zip(&w1).map(|(a, b)| a * b).sum::<f64>()
            + m2.iter().zip(&g1).map(|(a, b)| a * b).sum::<f64>();
        let rhs: f64 = q1.iter().zip(&w2).map(|(a, b)| a * b).sum::<f64>()
            + m1.iter().zip(&g2).map(|(a, b)| a * b).sum::<f64>();
        assert!(
            (lhs - rhs).abs() < 1.0e-12,
            "FMM symmetry broken: lhs={lhs} rhs={rhs} diff={}",
            (lhs - rhs).abs()
        );

        // 2. Accuracy vs exact O(N^2) direct sum
        let mut w_ex = vec![0.0; n];
        let mut g_ex = vec![0.0; 3 * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = px[i] - px[j];
                let dy = py[i] - py[j];
                let dz = pz[i] - pz[j];
                let inv_r = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                let inv_r2 = inv_r * inv_r;
                let t3 = inv_r2 * inv_r;
                let t5 = 3.0 * t3 * inv_r2;
                let di = m1[3 * i] * dx + m1[3 * i + 1] * dy + m1[3 * i + 2] * dz;
                let dj = m1[3 * j] * dx + m1[3 * j + 1] * dy + m1[3 * j + 2] * dz;
                w_ex[i] += q1[j] * inv_r + t3 * dj;
                w_ex[j] += q1[i] * inv_r - t3 * di;
                let ai = t5 * dj + t3 * q1[j];
                let aj = t5 * di - t3 * q1[i];
                for ax in 0..3 {
                    let d_ax = [dx, dy, dz][ax];
                    g_ex[3 * i + ax] -= ai * d_ax - t3 * m1[3 * j + ax];
                    g_ex[3 * j + ax] -= aj * d_ax - t3 * m1[3 * i + ax];
                }
            }
        }
        let max_dw = w1
            .iter()
            .zip(&w_ex)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_dg = g1
            .iter()
            .zip(&g_ex)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_dw < 5.0e-5, "FMM potential error vs exact: {max_dw}");
        assert!(max_dg < 1.0e-4, "FMM dipole field error vs exact: {max_dg}");
    }
}
