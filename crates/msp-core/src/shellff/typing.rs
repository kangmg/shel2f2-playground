//! Atom and bond typing of the universal parameter table (scheme `shellff-typing-2`,
//! backwards-compatible loader support for `shellff-typing-1`).
//!
//! The types are a deterministic function of the molecular graph: element, number of
//! neighbours, the neighbours' elements and coordination, and ring aromaticity. Formal charges
//! are used only to validate monatomic ions; no geometry enters. The rules are documented in
//! `services/microsolv/microsolv/shellff_typing.py`, which implements them a second time; the
//! Python test `test_shellff_typing.py` compares both on every catalog molecule. Changing a
//! rule, a name or a class requires a new [`TYPING_VERSION`] in both files.

use super::params::ShellffError;
use super::topology::neighbour_lists;

/// Version tag of the v2 typing rules (`2026.12.4` .. `2026.12.5`).
pub const TYPING_VERSION: &str = "shellff-typing-2";
/// Version tag of the v3 physics + NA-ShellFF typing rules (`2026.12.6` .. `2026.12.7`).
pub const TYPING_VERSION_V3: &str = "shellff-typing-3";
/// Version tag of the v4 all-element (`Z = 1..=86`, `H..Rn`) typing rules (`2026.12.8+`).
pub const TYPING_VERSION_V4: &str = "shellff-typing-4";
/// Legacy v1 typing tag (58 atom types, tables `2026.12.0` .. `2026.12.3`).
pub const LEGACY_TYPING_VERSION: &str = "shellff-typing-1";
/// Number of atom types in `shellff-typing-1` (first 58 entries of [`ATOM_TYPES`]).
pub const LEGACY_ATOM_TYPE_COUNT: usize = 58;
/// Number of atom types in `shellff-typing-2` / `shellff-typing-3` (first 68 entries of [`ATOM_TYPES`]).
pub const V3_ATOM_TYPE_COUNT: usize = 68;

/// Whether `version` is supported by this build (`shellff-typing-1`, `-2`, `-3`, or `-4`).
pub fn is_supported_typing_version(version: &str) -> bool {
    version == TYPING_VERSION_V4
        || version == TYPING_VERSION_V3
        || version == TYPING_VERSION
        || version == LEGACY_TYPING_VERSION
}

/// Whether `version` enables v2+ physics (anharmonic angles/UB, 3-body H-bond softening, v2 torsions).
pub fn is_v2_or_newer(version: &str) -> bool {
    version == TYPING_VERSION || version == TYPING_VERSION_V3 || version == TYPING_VERSION_V4
}

/// Whether `version` enables v3+ physics (unified 1-4/1-5+ core penetration & 1-5+ Thole polarization,
/// local-frame permanent dipoles & traceless quadrupoles, directional sigma-hole CT, run-once 2D-Graph MPNN).
pub fn is_v3_physics(version: &str) -> bool {
    version == TYPING_VERSION_V3 || version == TYPING_VERSION_V4
}

/// Whether `version` enables full periodic-table (`Z = 1..=86`) typing.
pub fn is_v4_all_elements(version: &str) -> bool {
    version == TYPING_VERSION_V4
}

/// `(name, atomic number, charge-transfer class)` of every atom type (-1 donor, +1 acceptor).
/// Indices `0..68` are preserved verbatim from `shellff-typing-2`/`-3`; indices `68..133` add
/// all remaining elements `Z = 1..=86` (`H..Rn`, using `"Osm"` for Osmium `Z=76` to avoid
/// colliding with ether oxygen `"Os"`).
pub const ATOM_TYPES: [(&str, i32, i8); 133] = [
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
    ("Clo", 17, 0),
    ("Ic", 53, -1),
    ("I-", 53, -1),
    ("Si4", 14, 0),
    ("Se2", 34, -1),
    ("Rb+", 37, 1),
    ("Cs+", 55, 1),
    ("Mg2+", 12, 1),
    ("Ca2+", 20, 1),
    ("Zn2+", 30, 1),
    ("He", 2, 0),
    ("Be", 4, 1),
    ("Ne", 10, 0),
    ("Al", 13, 1),
    ("Ar", 18, 0),
    ("Sc", 21, 1),
    ("Ti", 22, 1),
    ("V", 23, 1),
    ("Cr", 24, 1),
    ("Mn", 25, 1),
    ("Fe", 26, 1),
    ("Co", 27, 1),
    ("Ni", 28, 1),
    ("Cu", 29, 1),
    ("Ga", 31, 1),
    ("Ge", 32, 0),
    ("As", 33, 0),
    ("Kr", 36, 0),
    ("Sr", 38, 1),
    ("Y", 39, 1),
    ("Zr", 40, 1),
    ("Nb", 41, 1),
    ("Mo", 42, 1),
    ("Tc", 43, 1),
    ("Ru", 44, 1),
    ("Rh", 45, 1),
    ("Pd", 46, 1),
    ("Ag", 47, 1),
    ("Cd", 48, 1),
    ("In", 49, 1),
    ("Sn", 50, 1),
    ("Sb", 51, 0),
    ("Te", 52, -1),
    ("Xe", 54, 0),
    ("Ba", 56, 1),
    ("La", 57, 1),
    ("Ce", 58, 1),
    ("Pr", 59, 1),
    ("Nd", 60, 1),
    ("Pm", 61, 1),
    ("Sm", 62, 1),
    ("Eu", 63, 1),
    ("Gd", 64, 1),
    ("Tb", 65, 1),
    ("Dy", 66, 1),
    ("Ho", 67, 1),
    ("Er", 68, 1),
    ("Tm", 69, 1),
    ("Yb", 70, 1),
    ("Lu", 71, 1),
    ("Hf", 72, 1),
    ("Ta", 73, 1),
    ("W", 74, 1),
    ("Re", 75, 1),
    ("Osm", 76, 1),
    ("Ir", 77, 1),
    ("Pt", 78, 1),
    ("Au", 79, 1),
    ("Hg", 80, 1),
    ("Tl", 81, 1),
    ("Pb", 82, 1),
    ("Bi", 83, 0),
    ("Po", 84, -1),
    ("At", 85, -1),
    ("Rn", 86, 0),
];

/// Element-level atom type for the 65 periodic-table elements added in `shellff-typing-4`.
pub fn periodic_element_type(z: i32) -> Option<&'static str> {
    match z {
        2 => Some("He"),
        4 => Some("Be"),
        10 => Some("Ne"),
        13 => Some("Al"),
        18 => Some("Ar"),
        21 => Some("Sc"),
        22 => Some("Ti"),
        23 => Some("V"),
        24 => Some("Cr"),
        25 => Some("Mn"),
        26 => Some("Fe"),
        27 => Some("Co"),
        28 => Some("Ni"),
        29 => Some("Cu"),
        31 => Some("Ga"),
        32 => Some("Ge"),
        33 => Some("As"),
        36 => Some("Kr"),
        38 => Some("Sr"),
        39 => Some("Y"),
        40 => Some("Zr"),
        41 => Some("Nb"),
        42 => Some("Mo"),
        43 => Some("Tc"),
        44 => Some("Ru"),
        45 => Some("Rh"),
        46 => Some("Pd"),
        47 => Some("Ag"),
        48 => Some("Cd"),
        49 => Some("In"),
        50 => Some("Sn"),
        51 => Some("Sb"),
        52 => Some("Te"),
        54 => Some("Xe"),
        56 => Some("Ba"),
        57 => Some("La"),
        58 => Some("Ce"),
        59 => Some("Pr"),
        60 => Some("Nd"),
        61 => Some("Pm"),
        62 => Some("Sm"),
        63 => Some("Eu"),
        64 => Some("Gd"),
        65 => Some("Tb"),
        66 => Some("Dy"),
        67 => Some("Ho"),
        68 => Some("Er"),
        69 => Some("Tm"),
        70 => Some("Yb"),
        71 => Some("Lu"),
        72 => Some("Hf"),
        73 => Some("Ta"),
        74 => Some("W"),
        75 => Some("Re"),
        76 => Some("Osm"),
        77 => Some("Ir"),
        78 => Some("Pt"),
        79 => Some("Au"),
        80 => Some("Hg"),
        81 => Some("Tl"),
        82 => Some("Pb"),
        83 => Some("Bi"),
        84 => Some("Po"),
        85 => Some("At"),
        86 => Some("Rn"),
        _ => None,
    }
}

/// Index of a type name in [`ATOM_TYPES`].
pub fn type_index(name: &str) -> Option<usize> {
    ATOM_TYPES.iter().position(|t| t.0 == name)
}

/// Atomic number `Z` of a known atom type.
pub fn type_z(name: &str) -> Option<i32> {
    type_index(name).map(|k| ATOM_TYPES[k].1)
}

/// Charge-transfer class of a type (-1 donor, +1 acceptor, 0 none).
pub fn ct_class(name: &str) -> i8 {
    type_index(name).map_or(0, |k| ATOM_TYPES[k].2)
}

fn invalid(msg: String) -> ShellffError {
    ShellffError::InvalidInput(msg)
}

fn is_chalcogen(z: i32) -> bool {
    matches!(z, 8 | 16 | 34)
}

/// Smallest ring through the bond `a-b` with at most six atoms (breadth-first from `a` to `b`
/// without the bond itself; neighbours are visited in index order).
pub fn ring_through(neigh: &[Vec<usize>], a: usize, b: usize) -> Option<Vec<usize>> {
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

/// Aromatic atom bitmask (`1` for 5-ring, `2` for 6-ring) AND the sorted unique elementary
/// 5/6-membered aromatic rings.
pub fn aromatic_rings(z: &[i32], neigh: &[Vec<usize>]) -> (Vec<u8>, Vec<Vec<usize>>) {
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
    let mut rings: Vec<Vec<usize>> = Vec::new();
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
            let mut key = ring;
            key.sort_unstable();
            if rings.contains(&key) {
                continue;
            }
            if !key.iter().all(|&i| member(i, size)) {
                continue;
            }
            if size == 5 && !key.iter().any(|&i| lone_pair_donor(i)) {
                continue;
            }
            for &i in &key {
                out[i] |= if size == 5 { 1 } else { 2 };
            }
            rings.push(key);
        }
    }
    (out, rings)
}

/// Per atom: 0, or a bit mask of the aromatic ring sizes it belongs to (1: five, 2: six).
pub fn aromatic_atoms(z: &[i32], neigh: &[Vec<usize>]) -> Vec<u8> {
    aromatic_rings(z, neigh).0
}

/// Positive formal Hückel pi-electron excess `(N_pi - (|V_comp| + N_5))` per edge-fused aromatic
/// ring system, and per-atom `Nar+` flag for 3-coordinate cationic aromatic nitrogens.
pub fn cationic_aromatic_info(
    z: &[i32],
    neigh: &[Vec<usize>],
    rings: &[Vec<usize>],
) -> (Vec<bool>, Vec<(Vec<usize>, usize)>) {
    let n = z.len();
    let mut is_cat_nar = vec![false; n];
    let mut comp_charges: Vec<(Vec<usize>, usize)> = Vec::new();
    if rings.is_empty() {
        return (is_cat_nar, comp_charges);
    }
    let pi = |u: usize| -> usize {
        let c = neigh[u].len();
        if (z[u] == 7 && c == 3) || (is_chalcogen(z[u]) && c == 2) {
            2
        } else {
            1
        }
    };
    let nr = rings.len();
    let mut visited = vec![false; nr];
    for start in 0..nr {
        if visited[start] {
            continue;
        }
        let mut comp_r = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(ra) = stack.pop() {
            comp_r.push(ra);
            for rb in 0..nr {
                if !visited[rb]
                    && rings[ra].iter().filter(|u| rings[rb].contains(u)).count() >= 2
                {
                    visited[rb] = true;
                    stack.push(rb);
                }
            }
        }
        let mut verts: Vec<usize> = comp_r.iter().flat_map(|&ri| rings[ri].iter().copied()).collect();
        verts.sort_unstable();
        verts.dedup();
        let n5 = comp_r.iter().filter(|&&ri| rings[ri].len() == 5).count();
        let n_pi: usize = verts.iter().map(|&u| pi(u)).sum();
        let neutral_pi = verts.len() + n5;
        if n_pi > neutral_pi {
            let excess = n_pi - neutral_pi;
            let mut carriers = Vec::new();
            for &ri in &comp_r {
                let r_pi: usize = rings[ri].iter().map(|&u| pi(u)).sum();
                if r_pi > 6 {
                    for &u in &rings[ri] {
                        if z[u] == 7 && neigh[u].len() == 3 && !is_cat_nar[u] {
                            is_cat_nar[u] = true;
                            carriers.push(u);
                        }
                    }
                }
            }
            if !carriers.is_empty() {
                carriers.sort_unstable();
                comp_charges.push((carriers, excess));
            }
        }
    }
    (is_cat_nar, comp_charges)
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
    let (arom, rings) = aromatic_rings(z, &neigh);
    let (cat_nar, _) = cationic_aromatic_info(z, &neigh, &rings);
    let terminal_chalcogens = |i: usize| {
        neigh[i]
            .iter()
            .filter(|&&j| is_chalcogen(z[j]) && cn(j) == 1)
            .count()
    };
    let carbonyl_c = |i: usize| z[i] == 6 && cn(i) == 3 && terminal_chalcogens(i) >= 1;
    let unsaturated = |i: usize| (z[i] == 6 && cn(i) <= 3) || (z[i] == 7 && cn(i) <= 2);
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
                    if cat_nar[i] {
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
            17 => {
                if cn(i) >= 2 {
                    "Clo"
                } else {
                    "Clc"
                }
            }
            35 => "Brc",
            53 => "Ic",
            14 => "Si4",
            34 => "Se2",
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
                if let Some(t) = periodic_element_type(other) {
                    t
                } else {
                    return Err(invalid(format!(
                        "atom {i}: element Z={other} has no shellff atom type"
                    )));
                }
            }
        })
    };
    let mut out: Vec<&'static str> = vec![""; n];
    for i in 0..n {
        if z[i] == 1 {
            continue;
        }
        if cn(i) == 0 {
            if let Some(t) = periodic_element_type(z[i]) {
                out[i] = t;
                continue;
            }
            let (name, charge) = match z[i] {
                3 => ("Li+", 1.0),
                11 => ("Na+", 1.0),
                19 => ("K+", 1.0),
                37 => ("Rb+", 1.0),
                55 => ("Cs+", 1.0),
                12 => ("Mg2+", 2.0),
                20 => ("Ca2+", 2.0),
                30 => ("Zn2+", 2.0),
                9 => ("F-", -1.0),
                17 => ("Cl-", -1.0),
                35 => ("Br-", -1.0),
                53 => ("I-", -1.0),
                5 => {
                    out[i] = "B3";
                    continue;
                }
                6 => {
                    out[i] = "C1";
                    continue;
                }
                7 => {
                    out[i] = "N1";
                    continue;
                }
                8 => {
                    out[i] = "Ox-";
                    continue;
                }
                14 => {
                    out[i] = "Si4";
                    continue;
                }
                15 => {
                    out[i] = "P3";
                    continue;
                }
                16 => {
                    out[i] = "S1";
                    continue;
                }
                34 => {
                    out[i] = "Se2";
                    continue;
                }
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
        } else if matches!(z[i], 3 | 11 | 12 | 19 | 20 | 30 | 37 | 55) {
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
            out[i] = "HX";
            continue;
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
pub fn angle_key(a: &str, centre: &str, c: str_ref::Str) -> String {
    if a <= c {
        format!("{a}-{centre}-{c}")
    } else {
        format!("{c}-{centre}-{a}")
    }
}

mod str_ref {
    pub type Str<'a> = &'a str;
}

/// Legacy bond-pair key of the torsions about `b-c` (any end atoms).
pub fn torsion_key(b: &str, c: &str) -> String {
    bond_key(b, c)
}

/// Whether `t` is an unsaturated/pi-capable heavy atom type (used to distinguish acyclic
/// `C2=C2` / `C2=N2` double bonds from conjugated `=CH-CH=` single bonds).
pub fn is_pi_capable_type(t: &str) -> bool {
    matches!(
        t,
        "C2" | "Car"
            | "Cco"
            | "C1"
            | "N2"
            | "Nar"
            | "Nar+"
            | "Npl"
            | "Nam"
            | "Nno2"
            | "N1"
            | "Oco"
            | "Oco2-"
            | "Ono2"
            | "S1"
            | "B3"
    )
}

/// Graph-aware torsion key for central bond `j-k` (`shellff-typing-2`):
/// - `"A~B"` when `j-k` lies in a <=6-membered ring (intra-ring planarity/puckering),
/// - `"A=B"` when `j-k` is an acyclic forced `C2=C2` / `C2=N2` double bond,
/// - `"C3-C3"` / `"C3:C3"` / `"C3*C3"` for acyclic `sp3-sp3` carbon-carbon bonds carrying 0, 1, or 2
///   polar heteroatom ends (`Z not in {1, 6, 14}`), separating hydrocarbon anti preference from
///   1-end polar substitution and the vicinal 1,2-diheteroatom stereoelectronic gauche effect,
/// - `"A-B"` otherwise for acyclic rotatable single/conjugated bonds.
pub fn torsion_key_at(neigh: &[Vec<usize>], types: &[&str], j: usize, k: usize) -> String {
    let (lo, hi) = if types[j] <= types[k] {
        (types[j], types[k])
    } else {
        (types[k], types[j])
    };
    if ring_through(neigh, j, k).is_some() {
        return format!("{lo}~{hi}");
    }
    let is_c2n2 = |t: &str| matches!(t, "C2" | "N2");
    if is_c2n2(types[j]) && is_c2n2(types[k]) {
        let forced_j = neigh[j]
            .iter()
            .filter(|&&w| w != k)
            .all(|&w| !is_pi_capable_type(types[w]));
        let forced_k = neigh[k]
            .iter()
            .filter(|&&w| w != j)
            .all(|&w| !is_pi_capable_type(types[w]));
        if forced_j || forced_k {
            return format!("{lo}={hi}");
        }
    }
    if lo == "C3" && hi == "C3" {
        let has_het = |u: usize, other: usize| {
            neigh[u]
                .iter()
                .any(|&w| w != other && !matches!(type_z(types[w]), Some(1 | 6 | 14)))
        };
        let n_het = usize::from(has_het(j, k)) + usize::from(has_het(k, j));
        return match n_het {
            0 => "C3-C3".to_string(),
            1 => "C3:C3".to_string(),
            _ => "C3*C3".to_string(),
        };
    }
    format!("{lo}-{hi}")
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
