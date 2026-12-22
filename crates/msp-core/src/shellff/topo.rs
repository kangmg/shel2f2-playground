//! Fragment detection and per-atom formal charges for raw-XYZ inputs carrying only a total charge.

use super::provisional::detect_bonds;
use super::topology::neighbour_lists;
use super::typing;

/// Fragment ids (0, 1, ... in order of first atom) from valence-safe covalent connectivity.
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

/// Natural charge of a monatomic ion supported by `shellff-typing-2`.
pub fn monatomic_ion_charge(z: i32) -> Option<f64> {
    match z {
        3 | 11 | 19 | 37 | 55 => Some(1.0),
        12 | 20 | 30 => Some(2.0),
        9 | 17 | 35 | 53 => Some(-1.0),
        _ => None,
    }
}

type PolyatomicFormal = (Vec<f64>, Vec<&'static str>, Vec<Vec<usize>>);

/// Intrinsic Lewis / `shellff-typing-2` per-atom formal charges of one connected polyatomic fragment.
fn intrinsic_polyatomic_formal(
    sub_z: &[i32],
    sub_pos: &[[f64; 3]],
) -> Result<PolyatomicFormal, String> {
    let m = sub_z.len();
    let bonds = detect_bonds(sub_z, sub_pos, &vec![0; m]).map_err(|e| e.to_string())?;
    let neigh = neighbour_lists(m, &bonds);
    let (arom, rings) = typing::aromatic_rings(sub_z, &neigh);
    let (_, comp_charges) = typing::cationic_aromatic_info(sub_z, &neigh, &rings);
    let types = typing::atom_types(sub_z, &bonds, None).map_err(|e| e.to_string())?;
    let mut q = vec![0.0; m];

    let is_hyper_hal = |x: usize| matches!(sub_z[x], 17 | 35 | 53) && neigh[x].len() >= 2;
    let is_ozone_centre = |x: usize| {
        sub_z[x] == 8
            && neigh[x].len() == 2
            && neigh[x].iter().all(|&nb| sub_z[nb] == 8 && neigh[nb].len() == 1)
    };

    // 1. Direct single-center formal charges
    for i in 0..m {
        match types[i] {
            "N4+" | "O3+" | "Nno2" => q[i] += 1.0,
            "B4" | "Ns-" => q[i] -= 1.0,
            // 6-coordinate PF6- carries -1, whereas 5-coordinate neutral phosphoranes (PF5, PCl5) carry 0
            "P6" if neigh[i].len() >= 6 => q[i] -= 1.0,
            "Ox-"
                if !(neigh[i].len() == 1
                    && (is_hyper_hal(neigh[i][0]) || is_ozone_centre(neigh[i][0]))) =>
            {
                q[i] -= 1.0
            }
            _ => {}
        }
        if is_ozone_centre(i) {
            q[i] += 1.0;
            for &nb in &neigh[i] {
                q[nb] -= 0.5;
            }
        }
    }

    // 2. Resonance-shared oxygens grouped by parent heavy atom: Oco2-, Oso3-, Opo2-, Ono2, hypervalent XO_k-
    for x in 0..m {
        let mut oco2 = Vec::new();
        let mut oso3 = Vec::new();
        let mut opo2 = Vec::new();
        let mut ono2 = Vec::new();
        let mut ohal = Vec::new();
        for &nb in &neigh[x] {
            if neigh[nb].len() == 1 {
                match types[nb] {
                    "Oco2-" => oco2.push(nb),
                    "Oso3-" => oso3.push(nb),
                    "Opo2-" => opo2.push(nb),
                    "Ono2" => ono2.push(nb),
                    "Ox-" if is_hyper_hal(x) => ohal.push(nb),
                    _ => {}
                }
            }
        }
        // Require cn(C) >= 3 so linear sp O=C=O (CO2) / O=C=S (COS) stay neutral (0), while R-COO- (-1) & CO3^2- (-2) get anions
        if !oco2.is_empty() && neigh[x].len() >= 3 {
            let tot = -((oco2.len() as f64) - 1.0).max(1.0);
            let share = tot / (oco2.len() as f64);
            for idx in oco2 {
                q[idx] += share;
            }
        }
        // Require cn(S) >= 4 so trigonal planar SO3 stays neutral (0), while R-SO3-/HSO4- (-1) & SO4^2- (-2) get anions
        if !oso3.is_empty() && neigh[x].len() >= 4 {
            let tot = -((oso3.len() as f64) - 2.0).max(1.0);
            let share = tot / (oso3.len() as f64);
            for idx in oso3 {
                q[idx] += share;
            }
        }
        if !opo2.is_empty() {
            let tot = -((opo2.len() as f64) - 1.0).max(1.0);
            let share = tot / (opo2.len() as f64);
            for idx in opo2 {
                q[idx] += share;
            }
        }
        if !ono2.is_empty() {
            if matches!(types[x], "N4+" | "Nar+") {
                for idx in ono2 {
                    q[idx] -= 1.0;
                }
            } else if types[x] == "Nno2" {
                let tot = -((ono2.len() as f64) - 1.0).max(1.0);
                let share = tot / (ono2.len() as f64);
                for idx in ono2 {
                    q[idx] += share;
                }
            } else if types[x] == "N2" && ono2.len() == 2 {
                for idx in ono2 {
                    q[idx] -= 0.5;
                }
            }
        }
        if !ohal.is_empty() {
            // Unprotonated ClO4-/ClO3-/ClO2-/IO4- carry -1; protonated oxyacids (HClO4, HClO3, HIO4) have -OH neutralizing -1
            let n_oh = neigh[x]
                .iter()
                .filter(|&&nb| matches!(types[nb], "OH" | "OHc"))
                .count();
            if n_oh == 0 {
                let share = -1.0 / (ohal.len() as f64);
                for idx in ohal {
                    q[idx] += share;
                }
            }
        }
    }

    // 3. Cationic aromatic nitrogen rings (Nar+ grouped by edge-fused Hückel excess)
    for (carriers, excess) in comp_charges {
        let share = (excess as f64) / (carriers.len() as f64);
        for u in carriers {
            q[u] += share;
        }
    }

    // 4. Guanidinium centers
    for c in 0..m {
        if sub_z[c] == 6
            && neigh[c].len() == 3
            && arom[c] == 0
            && neigh[c]
                .iter()
                .all(|&nb| sub_z[nb] == 7 && neigh[nb].len() == 3 && types[nb] == "Npl")
        {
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
        if (sub_z[0] == 6 && sub_z[1] == 7) || (sub_z[0] == 7 && sub_z[1] == 6) {
            let c_idx = if sub_z[0] == 6 { 0 } else { 1 };
            q[c_idx] -= 1.0;
        }
    } else if m == 3 {
        for mid in 0..3 {
            if neigh[mid].len() == 2 {
                let (a, b) = (neigh[mid][0], neigh[mid][1]);
                if sub_z[mid] == 7 && sub_z[a] == 7 && sub_z[b] == 7 {
                    q[mid] += 1.0;
                    q[a] -= 1.0;
                    q[b] -= 1.0;
                } else if sub_z[mid] == 6 {
                    if sub_z[a] == 7 && matches!(sub_z[b], 8 | 16 | 34) {
                        q[b] -= 1.0;
                    } else if sub_z[b] == 7 && matches!(sub_z[a], 8 | 16 | 34) {
                        q[a] -= 1.0;
                    }
                }
            }
        }
    }
    for i in 0..m {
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
        if matches!(sub_z[i], 16 | 34) && neigh[i].len() == 1 {
            let x = neigh[i][0];
            if (sub_z[x] == 6 && (neigh[x].len() >= 4 || arom[x] != 0)) || sub_z[x] == 1 {
                q[i] -= 1.0;
            }
        }
        // Organic azides R-N=N+=N- (m > 3): middle 2-coordinate N gets +1, terminal 1-coordinate N gets -1 (net 0)
        if m > 3 && sub_z[i] == 7 && neigh[i].len() == 2 {
            let (a, b) = (neigh[i][0], neigh[i][1]);
            if sub_z[a] == 7 && sub_z[b] == 7 {
                if neigh[a].len() == 1 && neigh[b].len() == 2 {
                    q[i] += 1.0;
                    q[a] -= 1.0;
                } else if neigh[b].len() == 1 && neigh[a].len() == 2 {
                    q[i] += 1.0;
                    q[b] -= 1.0;
                }
            }
        }
    }

    Ok((q, types, neigh))
}

/// Whether `z` is a metal center (alkaline-earth, Al/Ga/In/Tl, Sn/Pb, transition metal, lanthanide).
fn is_metal_center(z: i32) -> bool {
    matches!(z, 4 | 13 | 21..=29 | 31 | 38..=50 | 56..=82)
}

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
    let mut carriers: Vec<usize> = if delta > 0.0 {
        // On organometallic / oxometal fragments (e.g. OsO4, CrO4^2-, Pd complexes), positive
        // residual formal charge belongs on the metal center(s) first.
        let metals: Vec<usize> = (0..frag.len())
            .filter(|&k| is_metal_center(sub_z[k]))
            .collect();
        if !metals.is_empty() {
            metals
        } else {
            (0..frag.len())
                .filter(|&k| sub_z[k] > 1 && types[k].ends_with(sign))
                .collect()
        }
    } else {
        (0..frag.len())
            .filter(|&k| sub_z[k] > 1 && types[k].ends_with(sign))
            .collect()
    };
    if carriers.is_empty() && delta < 0.0 {
        carriers = (0..frag.len())
            .filter(|&k| matches!(sub_z[k], 7 | 8 | 16 | 34) && neigh[k].len() == 1)
            .collect();
    }
    if carriers.is_empty() && delta < 0.0 {
        carriers = (0..frag.len())
            .filter(|&k| sub_z[k] == 7 && neigh[k].len() == 2)
            .collect();
    }
    if carriers.is_empty() && delta > 0.0 {
        carriers = (0..frag.len())
            .filter(|&k| matches!(sub_z[k], 7 | 8 | 15 | 16 | 34) || types[k] == "C2")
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

    // If positive charge remains and there are uncharged monatomic metal fragments (e.g. Fe2+ + 6 H2O),
    // place the positive charge on those metal centers before touching neutral ligands/solvent.
    if remaining > 1e-9 {
        let uncharged_metals: Vec<usize> = atoms
            .iter()
            .filter(|a| {
                a.len() == 1
                    && monatomic_ion_charge(z[a[0]]).is_none()
                    && is_metal_center(z[a[0]])
            })
            .map(|a| a[0])
            .collect();
        if !uncharged_metals.is_empty() {
            let share = remaining / (uncharged_metals.len() as f64);
            for a in uncharged_metals {
                qf[a] += share;
            }
            return Ok(qf);
        }
    }

    if poly_list.is_empty() {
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

    let rem_int = remaining.round() as isize;
    if (remaining - rem_int as f64).abs() < 1e-6 && rem_int != 0 {
        let step = if rem_int > 0 { 1.0 } else { -1.0 };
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
