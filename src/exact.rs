//! Exact answers, from a full search.

use crate::graph::Graph;
use rayon::prelude::*;

/// How many nodes are at each distance from a node, starting with itself.
pub fn shells(graph: &Graph, from: u32, seen: &mut [bool]) -> Vec<u32> {
    seen.fill(false);
    seen[from as usize] = true;
    let (mut frontier, mut shells) = (vec![from], vec![]);
    while !frontier.is_empty() {
        shells.push(frontier.len() as u32);
        let mut next = Vec::new();
        for node in frontier {
            for &neighbor in graph.neighbors(node as usize) {
                if !std::mem::replace(&mut seen[neighbor as usize], true) {
                    next.push(neighbor);
                }
            }
        }
        frontier = next;
    }
    shells
}

/// `shells` for each of these nodes.
pub fn all_shells(graph: &Graph, nodes: &[u32]) -> Vec<Vec<u32>> {
    nodes.par_iter().map_init(|| vec![false; graph.n_nodes()], |seen, &node| shells(graph, node, seen)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_from_its_end_and_middle() {
        let graph = Graph::from_edges(6, &[(0, 1), (1, 2), (2, 3), (3, 4)]);
        assert_eq!(all_shells(&graph, &[0, 2, 5]), [vec![1, 1, 1, 1, 1], vec![1, 2, 2], vec![1]]);
    }

    #[test]
    fn a_cycle_counts_the_far_side_once() {
        let graph = Graph::from_edges(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]);
        assert_eq!(all_shells(&graph, &[0]), [vec![1, 2, 1]]);
    }
}
