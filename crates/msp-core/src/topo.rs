//! Fragment detection and per-atom formal charges for inputs that carry only a total charge.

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

/// Per-atom formal charges summing to `total_charge`.
///
/// Monatomic fragments of Li/Na/K/F/Cl/Br take their ionic charge; the remainder goes to the
/// largest polyatomic fragment (or the first fragment). Inside a polyatomic fragment the charge
/// is shared evenly by the atoms whose shellff type is charged with the right sign (e.g. the
/// two `Oco2-` of a carboxylate, `N4+` of an ammonium); without such atoms it is shared by the
/// heavy atoms. shellff only requires integer fragment sums: the split charges equilibrate the
/// distribution inside a fragment.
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
    let mut remaining = total_charge;
    for frag in &atoms {
        if frag.len() == 1 {
            if let Some(q) = monatomic_ion_charge(z[frag[0]]) {
                qf[frag[0]] = q;
                remaining -= q;
            }
        }
    }
    if remaining.abs() < 1e-9 {
        return Ok(qf);
    }
    let target = atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.len() > 1)
        .max_by_key(|(_, a)| a.len())
        .map(|(k, _)| k)
        .unwrap_or(0);
    let frag = &atoms[target];
    if frag.len() == 1 {
        qf[frag[0]] += remaining;
        return Ok(qf);
    }
    let sub_z: Vec<i32> = frag.iter().map(|&a| z[a]).collect();
    let sub_pos: Vec<[f64; 3]> = frag.iter().map(|&a| pos[a]).collect();
    let bonds = detect_bonds(&sub_z, &sub_pos, &vec![0; frag.len()]).map_err(|e| e.to_string())?;
    let types = typing::atom_types(&sub_z, &bonds, None).map_err(|e| e.to_string())?;
    let sign = if remaining > 0.0 { '+' } else { '-' };
    let mut carriers: Vec<usize> = (0..frag.len())
        .filter(|&k| types[k].ends_with(sign))
        .collect();
    if carriers.is_empty() {
        carriers = (0..frag.len()).filter(|&k| sub_z[k] > 1).collect();
    }
    if carriers.is_empty() {
        carriers = (0..frag.len()).collect();
    }
    let share = remaining / carriers.len() as f64;
    for k in carriers {
        qf[frag[k]] += share;
    }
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
        assert_eq!(q[1], 0.0);
    }
}
