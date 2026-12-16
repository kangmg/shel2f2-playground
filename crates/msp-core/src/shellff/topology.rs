//! Bond-graph utilities: connectivity of fragments, neighbour lists and topological pair
//! classes (1-2, 1-3, 1-4, 1-5+). The topology is built once from the reference bonds and
//! never re-derived from an evaluated geometry, so energies stay smooth functions of the
//! coordinates.

use super::params::ShellffError;

/// Neighbour list of every atom (sorted, without duplicates).
pub fn neighbour_lists(n: usize, bonds: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(i, j) in bonds {
        if i < n && j < n && i != j {
            neighbours[i].push(j);
            neighbours[j].push(i);
        }
    }
    for list in &mut neighbours {
        list.sort_unstable();
        list.dedup();
    }
    neighbours
}

/// Connected-component label of every atom (union-find over the bonds). Labels are the
/// smallest atom index of the component.
pub fn connected_components(n: usize, bonds: &[(usize, usize)]) -> Vec<usize> {
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for &(i, j) in bonds {
        if i >= n || j >= n {
            continue;
        }
        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
        // The smaller index becomes the root, so labels do not depend on the bond order.
        if a < b {
            parent[b] = a;
        } else {
            parent[a] = b;
        }
    }
    (0..n).map(|i| find(&mut parent, i)).collect()
}

/// Every fragment must be one bond-connected piece. Otherwise the bond Laplacian of the
/// fragment is singular: the split charges cannot move charge between the pieces, the
/// electronegativity inversion has no solution and the "fragment charge" is not the charge
/// of a molecule.
pub fn check_fragments_connected(
    frag: &[u32],
    bonds: &[(usize, usize)],
) -> Result<(), ShellffError> {
    let n = frag.len();
    let component = connected_components(n, bonds);
    let mut first_of: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for i in 0..n {
        let first = *first_of.entry(frag[i]).or_insert(i);
        if component[i] != component[first] {
            let mut pieces: Vec<usize> = (0..n)
                .filter(|&a| frag[a] == frag[i])
                .map(|a| component[a])
                .collect();
            pieces.sort_unstable();
            pieces.dedup();
            return Err(ShellffError::InvalidInput(format!(
                "fragment {} is not bond-connected at the reference: atoms {} and {} lie in \
                 different pieces ({} pieces in total). Give every molecule and every \
                 monatomic ion its own fragment id, use an unstretched reference geometry or \
                 pass the bond list explicitly",
                frag[i],
                first,
                i,
                pieces.len()
            )));
        }
    }
    Ok(())
}

/// Topological distance (number of bonds, capped at `max_depth`) between bonded-graph
/// neighbours: `within[i]` lists `(j, distance)` for every `j != i` reachable in at most
/// `max_depth` bonds, sorted by `j`. Shortest paths win, as in ring systems where a pair
/// can be reached both ways.
pub fn pairs_within(neighbours: &[Vec<usize>], max_depth: u8) -> Vec<Vec<(usize, u8)>> {
    let n = neighbours.len();
    let mut depth = vec![u8::MAX; n];
    let mut out = Vec::with_capacity(n);
    for start in 0..n {
        let mut found: Vec<(usize, u8)> = Vec::new();
        let mut frontier = vec![start];
        depth[start] = 0;
        for d in 1..=max_depth {
            let mut next = Vec::new();
            for &a in &frontier {
                for &b in &neighbours[a] {
                    if depth[b] == u8::MAX {
                        depth[b] = d;
                        found.push((b, d));
                        next.push(b);
                    }
                }
            }
            frontier = next;
        }
        depth[start] = u8::MAX;
        for &(b, _) in &found {
            depth[b] = u8::MAX;
        }
        found.sort_unstable();
        out.push(found);
    }
    out
}
