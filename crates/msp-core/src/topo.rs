//! Fragment detection and per-atom formal charges for inputs that carry only a total charge.
//!
//! In Split-Charge Equilibration (`shellff`), per-atom `formal_charges` (`q_formal`) serve both as
//! the integer fragment-charge conservation constraint AND as the split-charge atomic baseline
//! `q_i = q_formal[i] + sum_{b in i} s_{i,b} p_b`. Therefore zwitterions (`betaine`, amino-acid
//! zwitterions, `taurine`), formal charge-separated neutral groups (`R-NO2`, `R3N+-O-`), and
//! multi-ion salts (`[NH4+][acetate-]`, `2 Na+ + 2 acetate-`, `[EMIM+][TFSI-]`) require their true
//! per-functional-group formal charges even when the system's net `total_charge` is zero.

use crate::shellff::provisional::detect_bonds;
use crate::shellff::topology::neighbour_lists;
use crate::shellff::typing;

/// Fragment ids (0, 1, ... in order of first atom) from covalent connectivity, using the
/// shellff bond rule (`1.3 x` sum of covalent radii; alkali atoms never bond).
pub fn detect_fragments(z: &[i32], pos: &[[f64; 3]]) -> Result<Vec<u32>, String> {
    let n = z.len();
    let bonds = detect_bonds(z, pos, &vec![0; n]).map_err(|e| e.to_string())?;
    let neigh = neighbour_lists(n, &bonds);
    let mut frag = vec![u32::MAX; n];
    let mut next = 0u32;
    for start in 0..n {
        if frag[start] != u32::MAX {
            continue;
        }
        let mut stack = vec![start];
        frag[start] = next;
        while let Some(a) = stack.pop() {
            for &b in &neigh[a] {
                if frag[b] == u32::MAX {
                    frag[b] = next;
                    stack.push(b);
                }
            }
        }
        next += 1;
    }
    Ok(frag)
}

/// Natural charge of a monatomic ion supported by the shellff typing (Li+, Na+, K+, F-, Cl-,
/// Br-), else `None`.
fn monatomic_ion_charge(z: i32) -> Option<f64> {
    match z {
        3 | 11 | 19 => Some(1.0),
        9 | 17 | 35 => Some(-1.0),
        _ => None,
    }
}

type PolyatomicFormal = (Vec<f64>, Vec<&'static str>, Vec<Vec<usize>>);

/// Intrinsic Lewis / `shellff-typing-1` per-atom formal charges of one connected polyatomic
/// fragment, plus its typed atom labels and bond neighbour lists.
fn intrinsic_polyatomic_formal(
    sub_z: &[i32],
    sub_pos: &[[f64; 3]],
) -> Result<PolyatomicFormal, String> {
    let m = sub_z.len();
    let bonds = detect_bonds(sub_z, sub_pos, &vec![0; m]).map_err(|e| e.to_string())?;
    let neigh = neighbour_lists(m, &bonds);
    let arom = typing::aromatic_atoms(sub_z, &neigh);
    let types = typing::atom_types(sub_z, &bonds, None).map_err(|e| e.to_string())?;
    let mut q = vec![0.0; m];

    // 1. Direct single-center formal charges from shellff-typing-1
    for i in 0..m {
        match types[i] {
            "N4+" | "O3+" | "Nno2" => q[i] += 1.0,
            "B4" | "P6" | "Ns-" | "Ox-" => q[i] -= 1.0,
            _ => {}
        }
    }

    // 2. Resonance-shared oxygens grouped by parent heavy atom: Oco2-, Oso3-, Opo2-, Ono2
    for x in 0..m {
        let mut oco2 = Vec::new();
        let mut oso3 = Vec::new();
        let mut opo2 = Vec::new();
        let mut ono2 = Vec::new();
        for &nb in &neigh[x] {
            if neigh[nb].len() == 1 {
                match types[nb] {
                    "Oco2-" => oco2.push(nb),
                    "Oso3-" => oso3.push(nb),
                    "Opo2-" => opo2.push(nb),
                    "Ono2" => ono2.push(nb),
                    _ => {}
                }
            }
        }
        if !oco2.is_empty() {
            // Carboxylate (k=2 -> -1 total, -0.5 each); carbonate (k=3 -> -2 total, -2/3 each)
            let tot = -((oco2.len() as f64) - 1.0).max(1.0);
            let share = tot / (oco2.len() as f64);
            for idx in oco2 {
                q[idx] += share;
            }
        }
        if !oso3.is_empty() {
            // Sulfonate / alkyl-sulfate (k=3 -> -1 total, -1/3 each); sulfate SO4^2- (k=4 -> -2 total)
            let tot = -((oso3.len() as f64) - 2.0).max(1.0);
            let share = tot / (oso3.len() as f64);
            for idx in oso3 {
                q[idx] += share;
            }
        }
        if !opo2.is_empty() {
            // Dialkyl phosphate (k=2 -> -1 total, -0.5 each); monoalkyl (k=3 -> -2); PO4^3- (k=4 -> -3)
            let tot = -((opo2.len() as f64) - 1.0).max(1.0);
            let share = tot / (opo2.len() as f64);
            for idx in opo2 {
                q[idx] += share;
            }
        }
        if !ono2.is_empty() {
            if types[x] == "N4+" {
                // Amine N-oxide R3N+-O-
                for idx in ono2 {
                    q[idx] -= 1.0;
                }
            } else if types[x] == "Nno2" {
                // Nitro R-NO2 (k=2 -> -1 total, -0.5 each) or nitrate NO3- (k=3 -> -2 total, -2/3 each)
                let tot = -((ono2.len() as f64) - 1.0).max(1.0);
                let share = tot / (ono2.len() as f64);
                for idx in ono2 {
                    q[idx] += share;
                }
            }
        }
    }

    // 3. Cationic aromatic nitrogen rings (Nar+: pyridinium, imidazolium, EMIM+, BMIM+)
    // Group Nar+ atoms per connected aromatic ring component; each cationic ring carries +1.0.
    let mut visited_arom = vec![false; m];
    for start in 0..m {
        if arom[start] == 0 || visited_arom[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        visited_arom[start] = true;
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &v in &neigh[u] {
                if arom[v] != 0 && !visited_arom[v] {
                    visited_arom[v] = true;
                    stack.push(v);
                }
            }
        }
        let nar_plus: Vec<usize> = comp.into_iter().filter(|&u| types[u] == "Nar+").collect();
        if !nar_plus.is_empty() {
            let share = 1.0 / (nar_plus.len() as f64);
            for u in nar_plus {
                q[u] += share;
            }
        }
    }

    // 4. Guanidinium centers: non-aromatic C(cn=3) bonded to three 3-coordinate Npl atoms
    for c in 0..m {
        if sub_z[c] == 6
            && neigh[c].len() == 3
            && arom[c] == 0
            && neigh[c]
                .iter()
                .all(|&nb| sub_z[nb] == 7 && neigh[nb].len() == 3 && types[nb] == "Npl")
        {
            // Match catalog convention: share +1 across NH2 Npl atoms if any, else all 3 Npl
            let nh2_n: Vec<usize> = neigh[c]
                .iter()
                .copied()
                .filter(|&nb| neigh[nb].iter().filter(|&&h| sub_z[h] == 1).count() == 2)
                .collect();
            let carriers = if nh2_n.is_empty() {
                neigh[c].clone()
            } else {
                nh2_n
            };
            let share = 1.0 / (carriers.len() as f64);
            for nb in carriers {
                q[nb] += share;
            }
        }
    }

    // 5. Pseudohalides & thiolates: dicyanamide N(CN)2-, azide N3-, SCN-/OCN-, CN-, RS-
    if m == 2 {
        // Cyanide CN-
        if (sub_z[0] == 6 && sub_z[1] == 7) || (sub_z[0] == 7 && sub_z[1] == 6) {
            let c_idx = if sub_z[0] == 6 { 0 } else { 1 };
            q[c_idx] -= 1.0;
        }
    } else if m == 3 {
        // Azide N3- (N=N+=N-) or SCN- / OCN-
        for mid in 0..3 {
            if neigh[mid].len() == 2 {
                let (a, b) = (neigh[mid][0], neigh[mid][1]);
                if sub_z[mid] == 7 && sub_z[a] == 7 && sub_z[b] == 7 {
                    q[mid] += 1.0;
                    q[a] -= 1.0;
                    q[b] -= 1.0;
                } else if sub_z[mid] == 6 {
                    if sub_z[a] == 7 && matches!(sub_z[b], 8 | 16) {
                        q[b] -= 1.0;
                    } else if sub_z[b] == 7 && matches!(sub_z[a], 8 | 16) {
                        q[a] -= 1.0;
                    }
                }
            }
        }
    }
    for i in 0..m {
        // Dicyanamide N(CN)2-: central N2 bonded to two C1 nitrile carbons
        if sub_z[i] == 7
            && neigh[i].len() == 2
            && types[i] == "N2"
            && neigh[i].iter().all(|&c| {
                sub_z[c] == 6
                    && neigh[c].len() == 2
                    && neigh[c].iter().any(|&t| sub_z[t] == 7 && neigh[t].len() == 1)
            })
        {
            q[i] -= 1.0;
        }
        // Thiolate RS-: terminal S bonded to sp3 or aromatic C (excludes C=S thioketones/CS2)
        if sub_z[i] == 16 && neigh[i].len() == 1 {
            let x = neigh[i][0];
            if (sub_z[x] == 6 && (neigh[x].len() >= 4 || arom[x] != 0)) || sub_z[x] == 1 {
                q[i] -= 1.0;
            }
        }
    }

    Ok((q, types, neigh))
}

/// Add residual charge `delta` onto chemically appropriate carrier atoms of a fragment
/// (never onto `HN+` or generic `H` atoms when a heavy carrier exists).
fn distribute_residual_on_fragment(
    qf: &mut [f64],
    frag: &[usize],
    sub_z: &[i32],
    types: &[&str],
    neigh: &[Vec<usize>],
    delta: f64,
) {
    if frag.len() == 1 {
        qf[frag[0]] += delta;
        return;
    }
    let sign = if delta > 0.0 { '+' } else { '-' };
    // Exclude HN+ so ammonium-like hydrogens never steal formal charge from heavy atoms
    let mut carriers: Vec<usize> = (0..frag.len())
        .filter(|&k| sub_z[k] > 1 && types[k].ends_with(sign))
        .collect();
    if carriers.is_empty() && delta < 0.0 {
        // Prefer terminal O / S / N (e.g. phenoxide ArO-, deprotonated amide/sulfonamide)
        carriers = (0..frag.len())
            .filter(|&k| matches!(sub_z[k], 7 | 8 | 16) && neigh[k].len() == 1)
            .collect();
    }
    if carriers.is_empty() && delta < 0.0 {
        // Next prefer 2-coordinate anionic N (e.g. deprotonated heterocycle/sulfonamide)
        carriers = (0..frag.len())
            .filter(|&k| sub_z[k] == 7 && neigh[k].len() == 2)
            .collect();
    }
    if carriers.is_empty() && delta > 0.0 {
        // Prefer heteroatoms N / O / S / P, or 3-coordinate carbocation C2
        carriers = (0..frag.len())
            .filter(|&k| matches!(sub_z[k], 7 | 8 | 15 | 16) || types[k] == "C2")
            .collect();
    }
    if carriers.is_empty() {
        carriers = (0..frag.len()).filter(|&k| sub_z[k] > 1).collect();
    }
    if carriers.is_empty() {
        carriers = (0..frag.len()).collect();
    }
    let share = delta / (carriers.len() as f64);
    for k in carriers {
        qf[frag[k]] += share;
    }
}

/// Per-atom formal charges summing to `total_charge`.
///
/// Assigns exact intrinsic Lewis / `shellff-typing-1` formal charges to every monatomic and
/// polyatomic fragment first (so zwitterions, nitro compounds, and neutral multi-ion salts like
/// `[NH4+][acetate-]` or `2 Na+ + 2 acetate-` get their exact per-atom SSQE baselines even when
/// `total_charge == 0`), and reconciles any remaining integer difference evenly across eligible
/// polyatomic fragments.
pub fn assign_formal_charges(
    z: &[i32],
    pos: &[[f64; 3]],
    fragment_ids: &[u32],
    total_charge: f64,
) -> Result<Vec<f64>, String> {
    let n = z.len();
    let mut qf = vec![0.0; n];
    if n == 0 {
        return Ok(qf);
    }
    let n_frag = fragment_ids.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut atoms: Vec<Vec<usize>> = vec![Vec::new(); n_frag];
    for (i, &f) in fragment_ids.iter().enumerate() {
        atoms[f as usize].push(i);
    }

    struct PolyMeta {
        frag_idx: usize,
        sub_z: Vec<i32>,
        types: Vec<&'static str>,
        neigh: Vec<Vec<usize>>,
        net_q: f64,
    }
    let mut poly_list: Vec<PolyMeta> = Vec::new();

    for (f_idx, frag) in atoms.iter().enumerate() {
        if frag.is_empty() {
            continue;
        }
        if frag.len() == 1 {
            if let Some(q) = monatomic_ion_charge(z[frag[0]]) {
                qf[frag[0]] = q;
            }
            continue;
        }
        let sub_z: Vec<i32> = frag.iter().map(|&a| z[a]).collect();
        let sub_pos: Vec<[f64; 3]> = frag.iter().map(|&a| pos[a]).collect();
        let (sub_q, types, neigh) = intrinsic_polyatomic_formal(&sub_z, &sub_pos)?;
        let mut net_q = 0.0;
        for (k, &a) in frag.iter().enumerate() {
            qf[a] = sub_q[k];
            net_q += sub_q[k];
        }
        poly_list.push(PolyMeta {
            frag_idx: f_idx,
            sub_z,
            types,
            neigh,
            net_q,
        });
    }

    let current_sum: f64 = qf.iter().sum();
    let remaining = total_charge - current_sum;
    if remaining.abs() < 1e-9 {
        return Ok(qf);
    }

    if poly_list.is_empty() {
        // Only monatomic fragments present: place residual on uncharged monatomic atoms first,
        // or the first non-empty fragment.
        let uncharged: Vec<usize> = atoms
            .iter()
            .filter(|a| a.len() == 1 && monatomic_ion_charge(z[a[0]]).is_none())
            .map(|a| a[0])
            .collect();
        if !uncharged.is_empty() {
            let rem_int = remaining.round() as isize;
            if (remaining - rem_int as f64).abs() < 1e-6 && rem_int.unsigned_abs() <= uncharged.len()
            {
                let step = if rem_int > 0 { 1.0 } else { -1.0 };
                for &a in uncharged.iter().take(rem_int.unsigned_abs()) {
                    qf[a] += step;
                }
                return Ok(qf);
            }
            let share = remaining / (uncharged.len() as f64);
            for a in uncharged {
                qf[a] += share;
            }
            return Ok(qf);
        }
        if let Some(first) = atoms.iter().find(|a| !a.is_empty()) {
            qf[first[0]] += remaining;
        }
        return Ok(qf);
    }

    // Reconcile integer residual across neutral/eligible polyatomic fragments in +-1 integer steps
    // so e.g. `2 Na+ + 2 phenoxide-` (remaining = -2) gives -1 to each phenoxide instead of 0 and -2.
    let rem_int = remaining.round() as isize;
    if (remaining - rem_int as f64).abs() < 1e-6 && rem_int != 0 {
        let step = if rem_int > 0 { 1.0 } else { -1.0 };
        // Prefer currently-neutral polyatomic fragments sorted largest-first
        let mut order: Vec<usize> = (0..poly_list.len()).collect();
        order.sort_by(|&a, &b| {
            let na = poly_list[a].net_q.abs() < 1e-6;
            let nb = poly_list[b].net_q.abs() < 1e-6;
            nb.cmp(&na)
                .then_with(|| atoms[poly_list[b].frag_idx].len().cmp(&atoms[poly_list[a].frag_idx].len()))
        });
        for k in 0..(rem_int.unsigned_abs()) {
            let pm = &poly_list[order[k % order.len()]];
            let frag = &atoms[pm.frag_idx];
            distribute_residual_on_fragment(&mut qf, frag, &pm.sub_z, &pm.types, &pm.neigh, step);
        }
        return Ok(qf);
    }

    // Fallback non-integer residual: place on largest polyatomic fragment
    let pm = poly_list
        .iter()
        .max_by_key(|p| atoms[p.frag_idx].len())
        .unwrap();
    distribute_residual_on_fragment(
        &mut qf,
        &atoms[pm.frag_idx],
        &pm.sub_z,
        &pm.types,
        &pm.neigh,
        remaining,
    );
    Ok(qf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn na_water_fragments_and_charges() {
        let z = [11, 8, 1, 1];
        let pos = [
            [0.0, 0.0, 0.0],
            [2.3, 0.0, 0.0],
            [2.9, 0.76, 0.0],
            [2.9, -0.76, 0.0],
        ];
        let f = detect_fragments(&z, &pos).unwrap();
        assert_eq!(f, vec![0, 1, 1, 1]);
        let q = assign_formal_charges(&z, &pos, &f, 1.0).unwrap();
        assert_eq!(q, vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn hydroxide_charge_on_oxygen() {
        let z = [8, 1];
        let pos = [[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]];
        let f = detect_fragments(&z, &pos).unwrap();
        let q = assign_formal_charges(&z, &pos, &f, -1.0).unwrap();
        assert!((q.iter().sum::<f64>() + 1.0).abs() < 1e-12);
        assert_eq!(q[0], -1.0);
        assert_eq!(q[1], 0.0);
    }

    #[test]
    fn neutral_ammonium_acetate_salt_and_multi_ion_salt_keep_ionic_charges() {
        // NH4+ (5 atoms) + HCOO- (4 atoms) at total_charge = 0
        let z = [7, 1, 1, 1, 1, 6, 8, 8, 1];
        let pos = [
            [0.0, 0.0, 0.0],
            [0.6, 0.6, 0.6],
            [-0.6, -0.6, 0.6],
            [-0.6, 0.6, -0.6],
            [0.6, -0.6, -0.6],
            [5.0, 0.0, 0.0],
            [5.6, 1.05, 0.0],
            [5.6, -1.05, 0.0],
            [3.9, 0.0, 0.0],
        ];
        let f = detect_fragments(&z, &pos).unwrap();
        assert_eq!(f, vec![0, 0, 0, 0, 0, 1, 1, 1, 1]);
        let q = assign_formal_charges(&z, &pos, &f, 0.0).unwrap();
        assert_eq!(q, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5, 0.0]);

        // 2 Na+ + 2 HCOO- at total_charge = 0
        let z2 = [11, 11, 6, 8, 8, 1, 6, 8, 8, 1];
        let pos2 = [
            [-5.0, 0.0, 0.0],
            [15.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.6, 1.05, 0.0],
            [0.6, -1.05, 0.0],
            [-1.1, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [8.6, 1.05, 0.0],
            [8.6, -1.05, 0.0],
            [6.9, 0.0, 0.0],
        ];
        let f2 = detect_fragments(&z2, &pos2).unwrap();
        let q2 = assign_formal_charges(&z2, &pos2, &f2, 0.0).unwrap();
        assert_eq!(q2, vec![1.0, 1.0, 0.0, -0.5, -0.5, 0.0, 0.0, -0.5, -0.5, 0.0]);
    }

    #[test]
    fn zwitterion_and_nitro_and_nitrate_formal_charges_are_exact() {
        // Glycine zwitterion: +H3N-CH2-COO- (Q = 0)
        let z_gly = [7, 1, 1, 1, 6, 1, 1, 6, 8, 8];
        let pos_gly = [
            [0.0, 0.0, 0.0],
            [-0.5, 0.8, 0.4],
            [-0.5, -0.8, 0.4],
            [-0.5, 0.0, -0.9],
            [1.48, 0.0, 0.0],
            [1.85, 0.88, 0.5],
            [1.85, -0.88, 0.5],
            [2.05, 0.0, -1.42],
            [1.35, 0.0, -2.45],
            [3.30, 0.0, -1.45],
        ];
        let fg = detect_fragments(&z_gly, &pos_gly).unwrap();
        let qg = assign_formal_charges(&z_gly, &pos_gly, &fg, 0.0).unwrap();
        assert_eq!(qg, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5]);

        // Nitromethane: CH3-NO2 (Q = 0)
        let z_nm = [6, 1, 1, 1, 7, 8, 8];
        let pos_nm = [
            [0.0, 0.0, 0.0],
            [-0.5, 0.9, 0.3],
            [-0.5, -0.9, 0.3],
            [-0.5, 0.0, -1.0],
            [1.49, 0.0, 0.0],
            [2.05, 1.08, 0.0],
            [2.05, -1.08, 0.0],
        ];
        let fnm = detect_fragments(&z_nm, &pos_nm).unwrap();
        let qnm = assign_formal_charges(&z_nm, &pos_nm, &fnm, 0.0).unwrap();
        assert_eq!(qnm, vec![0.0, 0.0, 0.0, 0.0, 1.0, -0.5, -0.5]);

        // Nitrate: NO3- (Q = -1)
        let z_no3 = [7, 8, 8, 8];
        let pos_no3 = [
            [0.0, 0.0, 0.0],
            [1.25, 0.0, 0.0],
            [-0.625, 1.0825, 0.0],
            [-0.625, -1.0825, 0.0],
        ];
        let fno3 = detect_fragments(&z_no3, &pos_no3).unwrap();
        let qno3 = assign_formal_charges(&z_no3, &pos_no3, &fno3, -1.0).unwrap();
        assert!((qno3[0] - 1.0).abs() < 1e-12);
        for &qk in &qno3[1..4] {
            assert!((qk + 2.0 / 3.0).abs() < 1e-12);
        }
    }
}
