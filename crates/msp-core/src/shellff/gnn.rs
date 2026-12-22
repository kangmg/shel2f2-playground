//! Amortized run-once 2D-Graph-MPNN parameterizer (`NA-ShellFF`).
//!
//! Runs ONCE at model construction (`setup()`) on the 2D covalent graph `(Z, bonds, q_formal)`
//! with zero 3D coordinate dependence, guaranteeing exact single-PES conformer invariance and
//! zero extra runtime cost per `eval()`. Predicts bounded, zero-initialized continuous residuals
//! around the universal `shellff-typing-3` physical base table for per-atom, per-bond, and
//! 4-atom torsion parameters.

use super::params::ShellffError;
use super::provisional::LEGACY_ELEMENTS_21;
use super::topology::neighbour_lists;
use super::typing::{self, ATOM_TYPES, V3_ATOM_TYPE_COUNT};

pub const NODE_FEAT_DIM: usize = 34;
pub const EDGE_FEAT_DIM: usize = 6;
pub const ATOM_OUT_DIM: usize = 10;
pub const TORS_OUT_DIM: usize = 4;
pub const GNN_SCHEMA_VERSION: u32 = 1;

/// Physical hard bounds on bounded `scale * tanh(...)` residual heads.
pub const ATOM_RESIDUAL_SCALES: [f64; ATOM_OUT_DIM] = [
    0.35, // 0: d_chi (Eh)
    0.12, // 1: d_log_a
    0.45, // 2: d_log_eta_extra
    0.20, // 3: d_log_alpha
    0.35, // 4: d_log_rep_k
    0.25, // 5: d_log_c6
    0.50, // 6: d_log_ct_c
    0.45, // 7: d_mu_par (e bohr)
    1.50, // 8: d_q_zz (e bohr^2)
    0.60, // 9: d_sigma_c
];
pub const BOND_K_SCALE_BOUND: f64 = 0.40;
pub const BOND_SIGMA_SCALE_BOUND: f64 = 0.35;
pub const BOND_FLUX_BOUND: f64 = 0.35;
pub const TORS_V_BOUND: f64 = 0.012; // Eh (~7.5 kcal/mol)
const LN_EPS: f64 = 1.0e-5;

/// One message-passing layer of the 2D-Graph MPNN (`hidden_dim = d`).
#[derive(Clone, Debug, PartialEq)]
pub struct MpnnLayer {
    /// `W_m1` (`d * d`), row-major.
    pub w_m1: Vec<f64>,
    /// `W_m2` (`d * d`), row-major.
    pub w_m2: Vec<f64>,
    /// `W_me` (`d * EDGE_FEAT_DIM`), row-major.
    pub w_me: Vec<f64>,
    /// `b_m` (`d`).
    pub b_m: Vec<f64>,
    /// `W_u1` (`d * d`), row-major.
    pub w_u1: Vec<f64>,
    /// `W_u2` (`d * d`), row-major.
    pub w_u2: Vec<f64>,
    /// `b_u` (`d`).
    pub b_u: Vec<f64>,
    /// LayerNorm scale `gamma` (`d`).
    pub ln_g: Vec<f64>,
    /// LayerNorm shift `beta` (`d`).
    pub ln_b: Vec<f64>,
}

/// Complete pure-Rust weights of the run-once 2D-Graph MPNN parameterizer.
#[derive(Clone, Debug, PartialEq)]
pub struct NeuralParamModel {
    pub version: u32,
    pub hidden_dim: usize,
    /// Input projection `W_in` (`d * NODE_FEAT_DIM`), `b_in` (`d`), `type_emb` (`68 * d`).
    pub w_in: Vec<f64>,
    pub b_in: Vec<f64>,
    pub type_emb: Vec<f64>,
    pub layers: Vec<MpnnLayer>,
    /// Atom residual head: `W_a1` (`d * d`), `b_a1` (`d`), `W_a2` (`10 * d`), `b_a2` (`10`).
    pub w_a1: Vec<f64>,
    pub b_a1: Vec<f64>,
    pub w_a2: Vec<f64>,
    pub b_a2: Vec<f64>,
    /// Bond residual head: `W_bs` (`d * d`), `W_be` (`d * EDGE_FEAT_DIM`), `b_bs` (`d`),
    /// `w_bk` (`d`), `b_bk`, `w_bsig` (`d`), `b_bsig`, `w_bflux` (`d`).
    pub w_bs: Vec<f64>,
    pub w_be: Vec<f64>,
    pub b_bs: Vec<f64>,
    pub w_bk: Vec<f64>,
    pub b_bk: f64,
    pub w_bsig: Vec<f64>,
    pub b_bsig: f64,
    pub w_bflux: Vec<f64>,
    /// Torsion residual head: `W_tc` (`d * d`), `W_te` (`d * d`), `W_tp` (`d * d`),
    /// `W_tb` (`d * EDGE_FEAT_DIM`), `b_t` (`d`), `W_t2` (`4 * d`), `b_t2` (`4`).
    pub w_tc: Vec<f64>,
    pub w_te: Vec<f64>,
    pub w_tp: Vec<f64>,
    pub w_tb: Vec<f64>,
    pub b_t: Vec<f64>,
    pub w_t2: Vec<f64>,
    pub b_t2: Vec<f64>,
}

/// Output of one graph forward pass (cached once at `setup()`).
#[derive(Clone, Debug)]
pub struct GraphResiduals {
    /// Final node embeddings `h` (`n_atoms` x `hidden_dim`), retained for torsion readouts.
    pub h: Vec<Vec<f64>>,
    /// Per-bond symmetric edge features (`n_bonds` x `EDGE_FEAT_DIM`).
    pub bond_feats: Vec<[f64; EDGE_FEAT_DIM]>,
    /// Per-atom bounded residuals `[d_chi, d_log_a, d_log_eta_extra, d_log_alpha, d_log_rep_k,
    /// d_log_c6, d_log_ct_c, d_mu_par, d_q_zz, d_sigma_c]`.
    pub atom: Vec<[f64; ATOM_OUT_DIM]>,
    /// Per-bond bounded residuals `[d_log_k, d_log_sigma, d_flux]` oriented `bonds[b].0 -> bonds[b].1`.
    pub bond: Vec<[f64; 3]>,
}

#[inline]
fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn matvec_add(w: &[f64], x: &[f64], rows: usize, cols: usize, out: &mut [f64]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s = 0.0;
        for c in 0..cols {
            s += row[c] * x[c];
        }
        out[r] += s;
    }
}

fn layer_norm(x: &[f64], g: &[f64], b: &[f64], out: &mut [f64]) {
    let d = x.len() as f64;
    let mean = x.iter().sum::<f64>() / d;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / d;
    let inv_std = 1.0 / (var + LN_EPS).sqrt();
    for i in 0..x.len() {
        out[i] = g[i] * ((x[i] - mean) * inv_std) + b[i];
    }
}

/// Deterministic, purely 2D graph node and edge features (zero coordinate dependence).
pub fn graph_features(
    z: &[i32],
    bonds: &[(usize, usize)],
    formal_charges: &[f64],
    atom_types: &[&str],
) -> (Vec<[f64; NODE_FEAT_DIM]>, Vec<[f64; EDGE_FEAT_DIM]>, Vec<usize>) {
    let n = z.len();
    let neigh = neighbour_lists(n, bonds);
    let arom = typing::aromatic_atoms(z, &neigh);
    let mut node_ring_mask = vec![0u8; n];
    let mut edge_feats = Vec::with_capacity(bonds.len());
    for &(i, j) in bonds {
        let mut ef = [0.0; EDGE_FEAT_DIM];
        if let Some(ring) = typing::ring_through(&neigh, i, j) {
            let rlen = ring.len();
            if (3..=6).contains(&rlen) {
                let bit = rlen - 3;
                ef[bit] = 1.0;
                node_ring_mask[i] |= 1u8 << bit;
                node_ring_mask[j] |= 1u8 << bit;
            }
            if arom[i] != 0 && arom[j] != 0 {
                ef[4] = 1.0;
            }
        }
        if typing::is_pi_capable_type(atom_types[i]) && typing::is_pi_capable_type(atom_types[j]) {
            ef[5] = 1.0;
        }
        edge_feats.push(ef);
    }
    let mut node_feats = Vec::with_capacity(n);
    let mut type_ids = Vec::with_capacity(n);
    for i in 0..n {
        let mut nf = [0.0; NODE_FEAT_DIM];
        if let Some(e_idx) = LEGACY_ELEMENTS_21.iter().position(|&el| el == z[i]) {
            nf[e_idx] = 1.0;
        }
        let cn_slot = neigh[i].len().min(5);
        nf[21 + cn_slot] = 1.0;
        for bit in 0..4 {
            if (node_ring_mask[i] & (1u8 << bit)) != 0 {
                nf[27 + bit] = 1.0;
            }
        }
        if (arom[i] & 1) != 0 {
            nf[31] = 1.0;
        }
        if (arom[i] & 2) != 0 {
            nf[32] = 1.0;
        }
        nf[33] = (formal_charges[i] / 2.0).clamp(-1.0, 1.0);
        node_feats.push(nf);
        type_ids.push(typing::type_index(atom_types[i]).unwrap_or(0));
    }
    (node_feats, edge_feats, type_ids)
}

impl NeuralParamModel {
    /// Zero-initialized model with `hidden_dim` and `n_layers` (outputs exact zero residuals).
    pub fn zeros(hidden_dim: usize, n_layers: usize) -> Self {
        let d = hidden_dim;
        let layers = (0..n_layers)
            .map(|_| MpnnLayer {
                w_m1: vec![0.0; d * d],
                w_m2: vec![0.0; d * d],
                w_me: vec![0.0; d * EDGE_FEAT_DIM],
                b_m: vec![0.0; d],
                w_u1: vec![0.0; d * d],
                w_u2: vec![0.0; d * d],
                b_u: vec![0.0; d],
                ln_g: vec![1.0; d],
                ln_b: vec![0.0; d],
            })
            .collect();
        Self {
            version: GNN_SCHEMA_VERSION,
            hidden_dim: d,
            w_in: vec![0.0; d * NODE_FEAT_DIM],
            b_in: vec![0.0; d],
            type_emb: vec![0.0; ATOM_TYPES.len() * d],
            layers,
            w_a1: vec![0.0; d * d],
            b_a1: vec![0.0; d],
            w_a2: vec![0.0; ATOM_OUT_DIM * d],
            b_a2: vec![0.0; ATOM_OUT_DIM],
            w_bs: vec![0.0; d * d],
            w_be: vec![0.0; d * EDGE_FEAT_DIM],
            b_bs: vec![0.0; d],
            w_bk: vec![0.0; d],
            b_bk: 0.0,
            w_bsig: vec![0.0; d],
            b_bsig: 0.0,
            w_bflux: vec![0.0; d],
            w_tc: vec![0.0; d * d],
            w_te: vec![0.0; d * d],
            w_tp: vec![0.0; d * d],
            w_tb: vec![0.0; d * EDGE_FEAT_DIM],
            b_t: vec![0.0; d],
            w_t2: vec![0.0; TORS_OUT_DIM * d],
            b_t2: vec![0.0; TORS_OUT_DIM],
        }
    }

    /// Validate array dimensions and finiteness.
    pub fn validate(&self) -> Result<(), ShellffError> {
        let bad = |msg: String| Err(ShellffError::InvalidInput(format!("neural_param: {msg}")));
        if self.version != GNN_SCHEMA_VERSION {
            return bad(format!(
                "unsupported version {} (expected {GNN_SCHEMA_VERSION})",
                self.version
            ));
        }
        let d = self.hidden_dim;
        if d == 0 || d > 256 {
            return bad(format!("invalid hidden_dim {d}"));
        }
        let check = |name: &str, v: &[f64], want: usize| -> Result<(), ShellffError> {
            if v.len() != want {
                return bad(format!("{name} has len {}, expected {want}", v.len()));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return bad(format!("{name} contains non-finite values"));
            }
            Ok(())
        };
        check("w_in", &self.w_in, d * NODE_FEAT_DIM)?;
        check("b_in", &self.b_in, d)?;
        let valid_emb_len =
            self.type_emb.len() == ATOM_TYPES.len() * d || self.type_emb.len() == V3_ATOM_TYPE_COUNT * d;
        if !valid_emb_len {
            return bad(format!(
                "type_emb has len {}, expected {} or {}",
                self.type_emb.len(),
                V3_ATOM_TYPE_COUNT * d,
                ATOM_TYPES.len() * d
            ));
        }
        if self.type_emb.iter().any(|x| !x.is_finite()) {
            return bad("type_emb contains non-finite values".into());
        }
        for (l, layer) in self.layers.iter().enumerate() {
            check(&format!("layers[{l}].w_m1"), &layer.w_m1, d * d)?;
            check(&format!("layers[{l}].w_m2"), &layer.w_m2, d * d)?;
            check(&format!("layers[{l}].w_me"), &layer.w_me, d * EDGE_FEAT_DIM)?;
            check(&format!("layers[{l}].b_m"), &layer.b_m, d)?;
            check(&format!("layers[{l}].w_u1"), &layer.w_u1, d * d)?;
            check(&format!("layers[{l}].w_u2"), &layer.w_u2, d * d)?;
            check(&format!("layers[{l}].b_u"), &layer.b_u, d)?;
            check(&format!("layers[{l}].ln_g"), &layer.ln_g, d)?;
            check(&format!("layers[{l}].ln_b"), &layer.ln_b, d)?;
        }
        check("w_a1", &self.w_a1, d * d)?;
        check("b_a1", &self.b_a1, d)?;
        check("w_a2", &self.w_a2, ATOM_OUT_DIM * d)?;
        check("b_a2", &self.b_a2, ATOM_OUT_DIM)?;
        check("w_bs", &self.w_bs, d * d)?;
        check("w_be", &self.w_be, d * EDGE_FEAT_DIM)?;
        check("b_bs", &self.b_bs, d)?;
        check("w_bk", &self.w_bk, d)?;
        check("w_bsig", &self.w_bsig, d)?;
        check("w_bflux", &self.w_bflux, d)?;
        if !(self.b_bk.is_finite() && self.b_bsig.is_finite()) {
            return bad("b_bk and b_bsig must be finite".into());
        }
        check("w_tc", &self.w_tc, d * d)?;
        check("w_te", &self.w_te, d * d)?;
        check("w_tp", &self.w_tp, d * d)?;
        check("w_tb", &self.w_tb, d * EDGE_FEAT_DIM)?;
        check("b_t", &self.b_t, d)?;
        check("w_t2", &self.w_t2, TORS_OUT_DIM * d)?;
        check("b_t2", &self.b_t2, TORS_OUT_DIM)?;
        Ok(())
    }

    /// Run the 2D-Graph MPNN once on the covalent graph.
    pub fn predict(
        &self,
        z: &[i32],
        bonds: &[(usize, usize)],
        formal_charges: &[f64],
        atom_types: &[&str],
    ) -> GraphResiduals {
        let n = z.len();
        let d = self.hidden_dim;
        let (node_feats, bond_feats, type_ids) =
            graph_features(z, bonds, formal_charges, atom_types);

        let mut h: Vec<Vec<f64>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut v = self.b_in.clone();
            matvec_add(&self.w_in, &node_feats[i], d, NODE_FEAT_DIM, &mut v);
            let emb_end = (type_ids[i] + 1) * d;
            if emb_end <= self.type_emb.len() {
                let emb = &self.type_emb[type_ids[i] * d..emb_end];
                for k in 0..d {
                    v[k] = silu(v[k] + emb[k]);
                }
            } else {
                for val in &mut v {
                    *val = silu(*val);
                }
            }
            h.push(v);
        }

        let mut msg = vec![0.0; d];
        let mut tmp = vec![0.0; d];
        for layer in &self.layers {
            let mut agg = vec![vec![0.0; d]; n];
            for (b_idx, &(i, j)) in bonds.iter().enumerate() {
                let ef = &bond_feats[b_idx];
                // message i <- j
                msg.copy_from_slice(&layer.b_m);
                matvec_add(&layer.w_m1, &h[i], d, d, &mut msg);
                matvec_add(&layer.w_m2, &h[j], d, d, &mut msg);
                matvec_add(&layer.w_me, ef, d, EDGE_FEAT_DIM, &mut msg);
                for k in 0..d {
                    agg[i][k] += silu(msg[k]);
                }
                // message j <- i
                msg.copy_from_slice(&layer.b_m);
                matvec_add(&layer.w_m1, &h[j], d, d, &mut msg);
                matvec_add(&layer.w_m2, &h[i], d, d, &mut msg);
                matvec_add(&layer.w_me, ef, d, EDGE_FEAT_DIM, &mut msg);
                for k in 0..d {
                    agg[j][k] += silu(msg[k]);
                }
            }
            let mut h_next = vec![vec![0.0; d]; n];
            for i in 0..n {
                tmp.copy_from_slice(&layer.b_u);
                matvec_add(&layer.w_u1, &h[i], d, d, &mut tmp);
                matvec_add(&layer.w_u2, &agg[i], d, d, &mut tmp);
                for k in 0..d {
                    tmp[k] += h[i][k];
                }
                layer_norm(&tmp, &layer.ln_g, &layer.ln_b, &mut h_next[i]);
            }
            h = h_next;
        }

        // Atom readout head
        let mut atom = Vec::with_capacity(n);
        let mut raw_a = [0.0; ATOM_OUT_DIM];
        for hi in &h {
            tmp.copy_from_slice(&self.b_a1);
            matvec_add(&self.w_a1, hi, d, d, &mut tmp);
            for v in &mut tmp {
                *v = silu(*v);
            }
            raw_a.copy_from_slice(&self.b_a2);
            matvec_add(&self.w_a2, &tmp, ATOM_OUT_DIM, d, &mut raw_a);
            let mut out_a = [0.0; ATOM_OUT_DIM];
            for c in 0..ATOM_OUT_DIM {
                out_a[c] = ATOM_RESIDUAL_SCALES[c] * raw_a[c].tanh();
            }
            atom.push(out_a);
        }

        // Bond readout head
        let mut bond = Vec::with_capacity(bonds.len());
        let mut hsum = vec![0.0; d];
        for (b_idx, &(i, j)) in bonds.iter().enumerate() {
            for k in 0..d {
                hsum[k] = h[i][k] + h[j][k];
            }
            tmp.copy_from_slice(&self.b_bs);
            matvec_add(&self.w_bs, &hsum, d, d, &mut tmp);
            matvec_add(&self.w_be, &bond_feats[b_idx], d, EDGE_FEAT_DIM, &mut tmp);
            for v in &mut tmp {
                *v = silu(*v);
            }
            let mut rk = self.b_bk;
            let mut rs = self.b_bsig;
            let mut rf = 0.0;
            for k in 0..d {
                rk += self.w_bk[k] * tmp[k];
                rs += self.w_bsig[k] * tmp[k];
                rf += self.w_bflux[k] * (h[i][k] - h[j][k]) * tmp[k];
            }
            bond.push([
                BOND_K_SCALE_BOUND * rk.tanh(),
                BOND_SIGMA_SCALE_BOUND * rs.tanh(),
                BOND_FLUX_BOUND * rf.tanh(),
            ]);
        }

        GraphResiduals {
            h,
            bond_feats,
            atom,
            bond,
        }
    }

    /// Evaluate the exact `(i,j,k,l) <-> (l,k,j,i)`-invariant torsion residual `[dv1, dv2, dv3, dv4]` (Eh).
    pub fn predict_torsion(
        &self,
        res: &GraphResiduals,
        i: usize,
        j: usize,
        k: usize,
        l: usize,
        bond_jk_feat: &[f64; EDGE_FEAT_DIM],
    ) -> [f64; TORS_OUT_DIM] {
        let d = self.hidden_dim;
        let mut hc = vec![0.0; d];
        let mut he = vec![0.0; d];
        let mut hp = vec![0.0; d];
        for m in 0..d {
            hc[m] = res.h[j][m] + res.h[k][m];
            he[m] = res.h[i][m] + res.h[l][m];
            hp[m] = res.h[j][m] * res.h[k][m];
        }
        let mut z = self.b_t.clone();
        matvec_add(&self.w_tc, &hc, d, d, &mut z);
        matvec_add(&self.w_te, &he, d, d, &mut z);
        matvec_add(&self.w_tp, &hp, d, d, &mut z);
        matvec_add(&self.w_tb, bond_jk_feat, d, EDGE_FEAT_DIM, &mut z);
        for v in &mut z {
            *v = silu(*v);
        }
        let mut raw = [0.0; TORS_OUT_DIM];
        raw.copy_from_slice(&self.b_t2);
        matvec_add(&self.w_t2, &z, TORS_OUT_DIM, d, &mut raw);
        let mut out = [0.0; TORS_OUT_DIM];
        for c in 0..TORS_OUT_DIM {
            out[c] = TORS_V_BOUND * raw[c].tanh();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded_model(d: usize, n_layers: usize) -> NeuralParamModel {
        let mut m = NeuralParamModel::zeros(d, n_layers);
        let mut state: u64 = 0x5EED_2026_1206;
        let mut next = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            (u - 0.5) * 0.4
        };
        let fill = |v: &mut [f64], f: &mut dyn FnMut() -> f64| {
            for x in v.iter_mut() {
                *x = f();
            }
        };
        fill(&mut m.w_in, &mut next);
        fill(&mut m.b_in, &mut next);
        fill(&mut m.type_emb, &mut next);
        for l in &mut m.layers {
            fill(&mut l.w_m1, &mut next);
            fill(&mut l.w_m2, &mut next);
            fill(&mut l.w_me, &mut next);
            fill(&mut l.b_m, &mut next);
            fill(&mut l.w_u1, &mut next);
            fill(&mut l.w_u2, &mut next);
            fill(&mut l.b_u, &mut next);
        }
        fill(&mut m.w_a1, &mut next);
        fill(&mut m.b_a1, &mut next);
        fill(&mut m.w_a2, &mut next);
        fill(&mut m.b_a2, &mut next);
        fill(&mut m.w_bs, &mut next);
        fill(&mut m.w_be, &mut next);
        fill(&mut m.b_bs, &mut next);
        fill(&mut m.w_bk, &mut next);
        m.b_bk = next();
        fill(&mut m.w_bsig, &mut next);
        m.b_bsig = next();
        fill(&mut m.w_bflux, &mut next);
        fill(&mut m.w_tc, &mut next);
        fill(&mut m.w_te, &mut next);
        fill(&mut m.w_tp, &mut next);
        fill(&mut m.w_tb, &mut next);
        fill(&mut m.b_t, &mut next);
        fill(&mut m.w_t2, &mut next);
        fill(&mut m.b_t2, &mut next);
        m
    }

    #[test]
    fn zero_model_emits_exact_zeros() {
        let m = NeuralParamModel::zeros(16, 3);
        m.validate().unwrap();
        let z = [6, 8, 1, 1, 1, 1];
        let bonds = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)];
        let fc = [0.0; 6];
        let types = typing::atom_types(&z, &bonds, Some(&fc)).unwrap();
        let res = m.predict(&z, &bonds, &fc, &types);
        for a in &res.atom {
            assert!(a.iter().all(|&x| x == 0.0));
        }
        for b in &res.bond {
            assert!(b.iter().all(|&x| x == 0.0));
        }
        let tv = m.predict_torsion(&res, 2, 0, 1, 5, &res.bond_feats[0]);
        assert!(tv.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn mpnn_is_permutation_invariant_and_flux_antisymmetric() {
        let m = seeded_model(16, 3);
        m.validate().unwrap();
        // Ethanol: C(0)-C(1)-O(2)-H(3) + H(4,5,6) on C0, H(7,8) on C1
        let z = [6, 6, 8, 1, 1, 1, 1, 1, 1];
        let bonds = [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5), (0, 6), (1, 7), (1, 8)];
        let fc = [0.0; 9];
        let types = typing::atom_types(&z, &bonds, Some(&fc)).unwrap();
        let res = m.predict(&z, &bonds, &fc, &types);

        // Reverse atom ordering (permutation p[old] = 8 - old)
        let n = z.len();
        let p = |i: usize| n - 1 - i;
        let z2: Vec<i32> = (0..n).map(|k| z[p(k)]).collect();
        let bonds2: Vec<(usize, usize)> = bonds
            .iter()
            .rev()
            .map(|&(a, b)| {
                let (u, v) = (p(a), p(b));
                if u < v { (u, v) } else { (v, u) }
            })
            .collect();
        let types2 = typing::atom_types(&z2, &bonds2, Some(&fc)).unwrap();
        let res2 = m.predict(&z2, &bonds2, &fc, &types2);

        for i in 0..n {
            for c in 0..ATOM_OUT_DIM {
                assert!(
                    (res.atom[i][c] - res2.atom[p(i)][c]).abs() < 1e-13,
                    "atom {i} col {c} mismatch"
                );
            }
        }
        // Bond (1, 2) in original -> (6, 7) in reversed with flipped orientation (p(1)=7 > p(2)=6)!
        let b_orig = 1usize; // (1, 2)
        let b_rev = bonds2.iter().position(|&b| b == (6, 7)).unwrap();
        assert!((res.bond[b_orig][0] - res2.bond[b_rev][0]).abs() < 1e-13);
        assert!((res.bond[b_orig][1] - res2.bond[b_rev][1]).abs() < 1e-13);
        // Flux must negate identically when bond orientation flips!
        assert!((res.bond[b_orig][2] + res2.bond[b_rev][2]).abs() < 1e-13);

        // Torsion (0, 1, 2, 3) vs reversed (3, 2, 1, 0)
        let t1 = m.predict_torsion(&res, 0, 1, 2, 3, &res.bond_feats[b_orig]);
        let t2 = m.predict_torsion(&res, 3, 2, 1, 0, &res.bond_feats[b_orig]);
        for c in 0..TORS_OUT_DIM {
            assert!((t1[c] - t2[c]).abs() < 1e-14);
        }
    }
}
