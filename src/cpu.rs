//! HyperBall on the CPU, as simply as possible. For checking the GPU's results.

use crate::graph::Graph;
use crate::hll::{self, Estimator};
use crate::measures::Totals;
use rayon::prelude::*;

/// What to count, and with which counters.
struct Start<'a> {
    precision: u8,
    seed: u64,
    /// Whether each node counts, if not all do.
    counted: Option<&'a [bool]>,
}

/// Every node's totals, and how many steps it took.
pub fn run(graph: &Graph, precision: u8, seed: u64, max_steps: usize) -> (Vec<Totals>, usize) {
    run_watched(graph, precision, seed, max_steps, |_| {})
}

/// The same, showing the totals to `watch` after each step.
pub fn run_watched(
    graph: &Graph,
    precision: u8,
    seed: u64,
    max_steps: usize,
    watch: impl FnMut(&[Totals]),
) -> (Vec<Totals>, usize) {
    run_from(graph, Start { precision, seed, counted: None }, max_steps, watch)
}

/// Every node's totals, counting only some of the nodes, or all if None.
pub fn run_counting(graph: &Graph, precision: u8, seed: u64, counted: Option<&[bool]>) -> Vec<Totals> {
    run_from(graph, Start { precision, seed, counted }, usize::MAX, |_| {}).0
}

fn run_from(graph: &Graph, start: Start, max_steps: usize, mut watch: impl FnMut(&[Totals])) -> (Vec<Totals>, usize) {
    let Start { precision, seed, counted } = start;
    let counts = |node: usize| counted.is_none_or(|counted| counted[node]);
    let (n, size) = (graph.n_nodes(), hll::words(precision));
    let estimator = Estimator::new(precision);
    let mut counters = vec![0u64; n * size];
    let counting = counters.par_chunks_exact_mut(size).enumerate().filter(|(node, _)| counts(*node));
    counting.for_each(|(node, counter)| hll::start(counter, node as u32, precision, seed));
    let mut next = counters.clone();
    let mut totals: Vec<Totals> = (0..n).map(|node| Totals::start(counts(node))).collect();
    for step in 1..=max_steps {
        let changed = next
            .par_chunks_exact_mut(size)
            .zip(&mut totals)
            .enumerate()
            .map(|(node, (joined, totals))| {
                let own = &counters[node * size..(node + 1) * size];
                joined.copy_from_slice(own);
                for &neighbor in graph.neighbors(node) {
                    let other = &counters[neighbor as usize * size..(neighbor as usize + 1) * size];
                    joined.iter_mut().zip(other).for_each(|(a, &b)| *a = hll::larger(*a, b));
                }
                let changed = joined != own;
                if changed {
                    totals.add(step, totals.last, estimator.count(joined));
                }
                changed
            })
            .reduce(|| false, |a, b| a | b);
        std::mem::swap(&mut counters, &mut next);
        watch(&totals);
        if !changed {
            return (totals, step);
        }
    }
    (totals, max_steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(n: u32) -> Graph {
        Graph::from_edges(n as usize, &(1..n).map(|i| (i - 1, i)).collect::<Vec<_>>())
    }

    #[test]
    fn it_stops_when_nothing_is_new() {
        // Nine steps from end to end, and one that finds nothing
        assert_eq!(run(&path(10), 12, 0, usize::MAX).1, 10);
    }

    #[test]
    fn it_stops_at_the_limit() {
        let (totals, steps) = run(&path(10), 12, 0, 3);
        assert_eq!(steps, 3);
        assert!((totals[0].last - 4.0).abs() < 0.1, "the end of a path reaches four nodes in three steps");
    }

    #[test]
    fn seeds_give_different_estimates_and_the_same_seed_the_same() {
        let graph = path(300);
        let last = |seed| run(&graph, 4, seed, usize::MAX).0[0].last;
        assert_eq!(last(1), last(1));
        assert_ne!(last(1), last(2));
    }

    #[test]
    fn watching_sees_every_step() {
        let mut reach = Vec::new();
        let (_, steps) = run_watched(&path(6), 12, 0, usize::MAX, |totals| reach.push(totals[0].last.round()));
        assert_eq!(reach, [2.0, 3.0, 4.0, 5.0, 6.0, 6.0]);
        assert_eq!(steps, reach.len());
    }
}
