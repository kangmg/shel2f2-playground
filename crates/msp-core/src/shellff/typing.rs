//! Atom and bond typing of the universal parameter table (scheme `shellff-typing-1`).
//!
//! The types are a deterministic function of the molecular graph: element, number of
//! neighbours, the neighbours' elements and coordination, and ring aromaticity. Formal charges
//! are used only to validate monatomic ions; no geometry enters. The rules are documented in
//! `services/microsolv/microsolv/shellff_typing.py`, which implements them a second time; the
//! Python test `test_shellff_typing.py` compares both on every catalog molecule. Changing a
//! rule, a name or a class requires a new [`TYPING_VERSION`] in both files.

use super::params::ShellffError;
use super::topology::neighbour_lists;

/// Version tag of the typing rules; a typed parameter table made for another version is refused.
pub const TYPING_VERSION: &str = "shellff-typing-1";

/// `(name, atomic number, charge-transfer class)` of every atom type (-1 donor, +1 acceptor).
pub const ATOM_TYPES: [(&str, i32, i8); 58] = [
    ("Hw", 1, 1),
    ("HO", 1, 1),
    ("HN", 1, 1),
    ("HN+", 1, 1),
    ("HS", 1, 1),
    ("HC", 1, 0),
    ("HCa", 1, 0),
    ("HX", 1, 0),
    ("C3", 6, 0),
    ("Cco", 6, 0),
    ("Car", 6, 0),
    ("C2", 6, 0),
    ("C1", 6, 0),
    ("N4+", 7, 0),
    ("Nno2", 7, 0),
    ("Nar+", 7, 0),
    ("Npl", 7, -1),
    ("Nam", 7, -1),
    ("N3", 7, -1),
    ("Nar", 7, -1),
    ("Ns-", 7, -1),
    ("N2", 7, -1),
    ("N1", 7, -1),
    ("Ow", 8, -1),
    ("OH", 8, -1),
    ("OHc", 8, -1),
    ("Os", 8, -1),
    ("Oes", 8, -1),
    ("Oco", 8, -1),
    ("Oco2-", 8, -1),
    ("Ono2", 8, -1),
    ("Oso", 8, -1),
    ("Oso2", 8, -1),
    ("Oso3-", 8, -1),
    ("Opo", 8, -1),
    ("Opo2-", 8, -1),
    ("Ox-", 8, -1),
    ("O3+", 8, 0),
    ("Fc", 9, -1),
    ("Fi", 9, -1),
    ("F-", 9, -1),
    ("Clc", 17, -1),
    ("Cl-", 17, -1),
    ("Brc", 35, -1),
    ("Br-", 35, -1),
    ("B4", 5, 0),
    ("B3", 5, 0),
    ("P6", 15, 0),
    ("P4", 15, 0),
    ("P3", 15, 0),
    ("S1", 16, -1),
    ("Sar", 16, -1),
    ("S2", 16, -1),
    ("Sso", 16, -1),
    ("Sso2", 16, 0),
    ("Li+", 3, 1),
    ("Na+", 11, 1),
    ("K+", 19, 1),
];

/// Index of a type name in [`ATOM_TYPES`].
pub fn type_index(name: &str) -> Option<usize> {
    ATOM_TYPES.iter().position(|t| t.0 == name)
}

/// Charge-transfer class of a type (-1 donor, +1 acceptor, 0 none).
pub fn ct_class(name: &str) -> i8 {
    type_index(name).map_or(0, |k| ATOM_TYPES[k].2)
}

fn invalid(msg: String) -> ShellffError {
    ShellffError::InvalidInput(msg)
}

fn is_chalcogen(z: i32) -> bool {
    matches!(z, 8 | 16)
}

/// Smallest ring through the bond `a-b` with at most six atoms (breadth-first from `a` to `b`
/// without the bond itself; neighbours are visited in index order).
fn ring_through(neigh: &[Vec<usize>], a: usize, b: usize) -> Option<Vec<usize>> {
    const UNSEEN: usize = usize::MAX;
    const ROOT: usize = usize::MAX - 1;
    let mut parent = vec![UNSEEN; neigh.len()];
    parent[a] = ROOT;
    let mut frontier = vec![a];
    for _ in 0..5 {
        let mut next = Vec::new();
        for &u in &frontier {
            for &v in &neigh[u] {
                if (u == a && v == b) || parent[v] != UNSEEN {
                    continue;
                }
                parent[v] = u;
                if v == b {
                    let mut path = vec![b];
                    while parent[*path.last().expect("non-empty")] != ROOT {
                        path.push(parent[*path.last().expect("non-empty")]);
                    }
                    return Some(path);
                }
                next.push(v);
            }
        }
        frontier = next;
    }
    None
}

/// Per atom: 0, or a bit mask of the aromatic ring sizes it belongs to (1: five, 2: six).
pub fn aromatic_atoms(z: &[i32], neigh: &[Vec<usize>]) -> Vec<u8> {
    let cn = |i: usize| neigh[i].len();
    let exocyclic_chalcogen = |i: usize| neigh[i].iter().any(|&j| is_chalcogen(z[j]) && cn(j) == 1);
    let member = |i: usize, size: usize| match z[i] {
        6 => cn(i) == 3 && !exocyclic_chalcogen(i),
        7 => cn(i) == 2 || cn(i) == 3,
        _ => size == 5 && is_chalcogen(z[i]) && cn(i) == 2,
    };
    let lone_pair_donor =
        |i: usize| (z[i] == 7 && cn(i) == 3) || (is_chalcogen(z[i]) && cn(i) == 2);
    let mut out = vec![0u8; z.len()];
    let mut seen: Vec<Vec<usize>> = Vec::new();
    for a in 0..z.len() {
        for &b in &neigh[a] {
            if b < a {
                continue;
            }
            let Some(ring) = ring_through(neigh, a, b) else {
                continue;
            };
            let size = ring.len();
            if size != 5 && size != 6 {
                continue;
            }
            let mut key = ring.clone();
            key.sort_unstable();
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            if !ring.iter().all(|&i| member(i, size)) {
                continue;
            }
            if size == 5 && !ring.iter().any(|&i| lone_pair_donor(i)) {
                continue;
            }
            for &i in &ring {
                out[i] |= if size == 5 { 1 } else { 2 };
            }
        }
    }
    out
}

/// Type name of every atom. `formal_charges` are only checked for monatomic ions.
pub fn atom_types(
    z: &[i32],
    bonds: &[(usize, usize)],
    formal_charges: Option<&[f64]>,
) -> Result<Vec<&'static str>, ShellffError> {
    let n = z.len();
    if bonds.iter().any(|&(i, j)| i >= n || j >= n) {
        return Err(invalid(format!("a bond is out of range for {n} atoms")));
    }
    let neigh = neighbour_lists(n, bonds);
    let cn = |i: usize| neigh[i].len();
    let arom = aromatic_atoms(z, &neigh);
    let terminal_chalcogens = |i: usize| {
        neigh[i]
            .iter()
            .filter(|&&j| is_chalcogen(z[j]) && cn(j) == 1)
            .count()
    };
    let carbonyl_c = |i: usize| z[i] == 6 && cn(i) == 3 && terminal_chalcogens(i) >= 1;
    let unsaturated = |i: usize| (z[i] == 6 && cn(i) <= 3) || (z[i] == 7 && cn(i) <= 2);
    let cationic_aromatic_n = |i: usize| {
        if !(z[i] == 7 && cn(i) == 3 && arom[i] != 0) {
            return false;
        }
        if arom[i] & 2 != 0 {
            return true;
        }
        neigh[i].iter().any(|&c| {
            z[c] == 6
                && arom[c] != 0
                && neigh[c]
                    .iter()
                    .any(|&m| m != i && z[m] == 7 && cn(m) == 3 && arom[m] != 0)
        })
    };
    let nitrogen = |i: usize| -> &'static str {
        match cn(i) {
            0 | 1 => "N1",
            2 => {
                if arom[i] != 0 {
                    "Nar"
                } else if neigh[i].iter().all(|&j| z[j] == 16) {
                    "Ns-"
                } else {
                    "N2"
                }
            }
            3 => {
                if terminal_chalcogens(i) >= 2 {
                    "Nno2"
                } else if arom[i] != 0 {
                    if cationic_aromatic_n(i) {
                        "Nar+"
                    } else {
                        "Npl"
                    }
                } else if neigh[i].iter().any(|&j| carbonyl_c(j)) {
                    "Nam"
                } else if neigh[i].iter().any(|&j| unsaturated(j)) {
                    "Npl"
                } else {
                    "N3"
                }
            }
            _ => "N4+",
        }
    };
    let oxygen = |i: usize| -> &'static str {
        match cn(i) {
            1 => {
                let x = neigh[i][0];
                match z[x] {
                    6 => {
                        if cn(x) >= 4 {
                            "Ox-"
                        } else if terminal_chalcogens(x) >= 2 {
                            "Oco2-"
                        } else {
                            "Oco"
                        }
                    }
                    7 => "Ono2",
                    16 => match terminal_chalcogens(x) {
                        0 | 1 => "Oso",
                        2 => "Oso2",
                        _ => "Oso3-",
                    },
                    15 => {
                        if terminal_chalcogens(x) <= 1 {
                            "Opo"
                        } else {
                            "Opo2-"
                        }
                    }
                    _ => "Ox-",
                }
            }
            2 => {
                let hydrogens = neigh[i].iter().filter(|&&j| z[j] == 1).count();
                if hydrogens == 2 {
                    return "Ow";
                }
                let acyl = neigh[i].iter().any(|&j| {
                    carbonyl_c(j) || (matches!(z[j], 15 | 16) && terminal_chalcogens(j) >= 1)
                });
                if hydrogens == 1 {
                    if acyl {
                        "OHc"
                    } else {
                        "OH"
                    }
                } else if acyl || neigh[i].iter().any(|&j| z[j] == 15) {
                    "Oes"
                } else {
                    "Os"
                }
            }
            _ => "O3+",
        }
    };
    let heavy = |i: usize| -> Result<&'static str, ShellffError> {
        Ok(match z[i] {
            6 => match cn(i) {
                0..=2 => "C1",
                3 => {
                    if carbonyl_c(i) {
                        "Cco"
                    } else if arom[i] != 0 {
                        "Car"
                    } else {
                        "C2"
                    }
                }
                _ => "C3",
            },
            7 => nitrogen(i),
            8 => oxygen(i),
            9 => {
                if z[neigh[i][0]] == 6 {
                    "Fc"
                } else {
                    "Fi"
                }
            }
            17 => "Clc",
            35 => "Brc",
            5 => {
                if cn(i) >= 4 {
                    "B4"
                } else {
                    "B3"
                }
            }
            15 => match cn(i) {
                0..=3 => "P3",
                4 => "P4",
                _ => "P6",
            },
            16 => match cn(i) {
                1 => "S1",
                2 => {
                    if arom[i] != 0 {
                        "Sar"
                    } else {
                        "S2"
                    }
                }
                3 => "Sso",
                _ => "Sso2",
            },
            other => {
                return Err(invalid(format!(
                    "atom {i}: element Z={other} has no shellff atom type"
                )))
            }
        })
    };
    let mut out: Vec<&'static str> = vec![""; n];
    for i in 0..n {
        if z[i] == 1 {
            continue;
        }
        if cn(i) == 0 {
            let (name, charge) = match z[i] {
                3 => ("Li+", 1.0),
                11 => ("Na+", 1.0),
                19 => ("K+", 1.0),
                9 => ("F-", -1.0),
                17 => ("Cl-", -1.0),
                35 => ("Br-", -1.0),
                other => {
                    return Err(invalid(format!(
                        "atom {i}: an isolated atom of Z={other} has no shellff atom type"
                    )))
                }
            };
            if formal_charges.is_some_and(|q| (q[i] - charge).abs() > 1.0e-6) {
                return Err(invalid(format!(
                    "atom {i}: a monatomic Z={} is supported only as {name} (formal charge {charge:+})",
                    z[i]
                )));
            }
            out[i] = name;
        } else if matches!(z[i], 3 | 11 | 19) {
            return Err(invalid(format!(
                "atom {i}: Z={} is supported only as a monatomic cation (no bonds)",
                z[i]
            )));
        } else {
            out[i] = heavy(i)?;
        }
    }
    for i in 0..n {
        if z[i] != 1 {
            continue;
        }
        if cn(i) != 1 {
            return Err(invalid(format!(
                "atom {i}: hydrogen with {} bonds has no shellff atom type",
                cn(i)
            )));
        }
        let x = neigh[i][0];
        out[i] = match z[x] {
            8 => {
                if out[x] == "Ow" {
                    "Hw"
                } else {
                    "HO"
                }
            }
            7 => {
                if out[x] == "N4+" || out[x] == "Nar+" {
                    "HN+"
                } else {
                    "HN"
                }
            }
            16 => "HS",
            6 => {
                if cn(x) >= 4 {
                    "HC"
                } else {
                    "HCa"
                }
            }
            _ => "HX",
        };
    }
    Ok(out)
}

/// Key of a bond type: the two atom types, sorted.
pub fn bond_key(a: &str, b: &str) -> String {
    if a <= b {
        format!("{a}-{b}")
    } else {
        format!("{b}-{a}")
    }
}

/// Key of an angle type: `end-centre-end` with the ends sorted.
pub fn angle_key(a: &str, centre: &str, c: &str) -> String {
    if a <= c {
        format!("{a}-{centre}-{c}")
    } else {
        format!("{c}-{centre}-{a}")
    }
}

/// Key of the torsions about the bond `b-c` (any end atoms).
pub fn torsion_key(b: &str, c: &str) -> String {
    bond_key(b, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn types(z: &[i32], bonds: &[(usize, usize)]) -> Vec<&'static str> {
        atom_types(z, bonds, None).unwrap()
    }

    #[test]
    fn water_and_methanol() {
        assert_eq!(types(&[8, 1, 1], &[(0, 1), (0, 2)]), ["Ow", "Hw", "Hw"]);
        let t = types(
            &[6, 8, 1, 1, 1, 1],
            &[(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)],
        );
        assert_eq!(t, ["C3", "OH", "HC", "HC", "HC", "HO"]);
    }

    #[test]
    fn carboxylate_and_ions() {
        // formate: C(=O)O- with one H
        let t = types(&[6, 8, 8, 1], &[(0, 1), (0, 2), (0, 3)]);
        assert_eq!(t, ["Cco", "Oco2-", "Oco2-", "HCa"]);
        assert_eq!(atom_types(&[11], &[], Some(&[1.0])).unwrap(), ["Na+"]);
        assert_eq!(atom_types(&[17], &[], Some(&[-1.0])).unwrap(), ["Cl-"]);
    }

    #[test]
    fn table_is_consistent() {
        for (k, (name, _, class)) in ATOM_TYPES.iter().enumerate() {
            assert_eq!(type_index(name), Some(k));
            assert!((-1..=1).contains(class));
        }
        assert_eq!(bond_key("OH", "C3"), bond_key("C3", "OH"));
        assert_eq!(angle_key("HC", "C3", "OH"), angle_key("OH", "C3", "HC"));
        assert_eq!(torsion_key("OH", "C3"), torsion_key("C3", "OH"));
    }
}
