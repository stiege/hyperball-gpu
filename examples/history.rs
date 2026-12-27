//! Compare the correction with Cohen's estimators, which count from a sketch's history (HIP):
//! history GRAPH PRECISION SEEDS [nodes=100]
//!
//! For harmonic centrality, against exact answers. HyperBall's counters only show what a whole
//! step added, or, at more cost, what each neighbour added, so those are the batches here: their
//! sizes are estimated by maximum likelihood from the counter before and after. The error's clock
//! is the sum of count x batch, and knowing the size of the component pins its end.
//!
//! Then the same for full all-distances sketches, simulated for the same nodes, with their size.

use hyperball_gpu::exact::all_shells;
use hyperball_gpu::graph::Graph;
use hyperball_gpu::hll::{self, Estimator};
use hyperball_gpu::measures::{Sums, Totals};
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::path::Path;

/// The most likely number of new items to have turned one counter into another.
fn batch_size(before: &[u64], after: &[u64]) -> f64 {
    let (mut same, mut changed) = ([0u32; 64], [0u32; 64]);
    let bytes = |words: &[u64]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let (before, after) = (bytes(before), bytes(after));
    for (&b, &a) in before.iter().zip(&after) {
        if a == b {
            same[a as usize] += 1
        } else {
            changed[a as usize] += 1
        }
    }
    if changed.iter().all(|&c| c == 0) {
        return 0.0;
    }
    let exposure = |rank: usize| 0.5f64.powi(rank as i32);
    let fixed: f64 = (0..64).map(|r| same[r] as f64 * exposure(r)).sum();
    let slope = |per_register: f64| {
        let term = |r: usize| changed[r] as f64 * exposure(r) * (-1.0 / (-per_register * exposure(r)).exp_m1() - 2.0);
        (0..64).filter(|&r| changed[r] > 0).map(term).sum::<f64>() - fixed
    };
    let (mut low, mut high) = (1e-6f64, 1e9f64);
    for _ in 0..60 {
        let middle = (low * high).sqrt();
        if slope(middle) > 0.0 {
            low = middle
        } else {
            high = middle
        }
    }
    low * before.len() as f64
}

/// A running count from history, with the sums for harmonic centrality.
#[derive(Clone, Default)]
struct History {
    count: f64,
    clock: f64,
    inverses: f64,
    clock_inverses: f64,
}

impl History {
    /// Neighbours are known exactly, so the walk starts after the first step.
    fn after_first_step(degree: usize) -> Self {
        History { count: 1.0 + degree as f64, inverses: degree as f64, ..History::default() }
    }

    fn add(&mut self, step: usize, batch: f64) {
        self.count += batch;
        let tick = self.count * batch;
        self.clock += tick;
        self.inverses += batch / step as f64;
        self.clock_inverses += tick / step as f64;
    }

    fn pinned(&self, component: usize) -> f64 {
        if self.clock == 0.0 {
            return self.inverses;
        }
        self.inverses - (self.count - component as f64) / self.clock * self.clock_inverses
    }
}

/// What's kept for a node of the sample.
#[derive(Clone)]
struct Watched {
    totals: Totals,
    by_step: History,
    by_neighbour: History,
}

/// The counters after another step, for every node.
fn join_all(graph: &Graph, counters: &[u64], next: &mut [u64], size: usize) -> bool {
    let changed = next.par_chunks_exact_mut(size).enumerate().map(|(node, joined)| {
        let own = &counters[node * size..][..size];
        joined.copy_from_slice(own);
        for &neighbor in graph.neighbors(node) {
            let other = &counters[neighbor as usize * size..][..size];
            joined.iter_mut().zip(other).for_each(|(a, &b)| *a = hll::larger(*a, b));
        }
        joined != own
    });
    changed.reduce(|| false, |a, b| a | b)
}

/// Add up a step, one neighbour at a time.
fn neighbour_by_neighbour(graph: &Graph, counters: &[u64], node: usize, size: usize, mut add: impl FnMut(f64)) {
    let mut joined = counters[node * size..][..size].to_vec();
    for &neighbor in graph.neighbors(node) {
        let other = &counters[neighbor as usize * size..][..size];
        let next: Vec<u64> = joined.iter().zip(other).map(|(&a, &b)| hll::larger(a, b)).collect();
        if next != joined {
            add(batch_size(&joined, &next));
            joined = next;
        }
    }
}

fn hyperball(graph: &Graph, sample: &[u32], precision: u8, seed: u64) -> Vec<Watched> {
    let (size, estimator) = (hll::words(precision), Estimator::new(precision));
    let mut counters = vec![0u64; graph.n_nodes() * size];
    counters.par_chunks_exact_mut(size).enumerate().for_each(|(v, c)| hll::start(c, v as u32, precision, seed));
    let mut next = counters.clone();
    let start = |&node: &u32| {
        let history = History::after_first_step(graph.degree(node as usize));
        let totals = Totals { first: 1.0, last: 1.0, ..Totals::default() };
        Watched { totals, by_step: history.clone(), by_neighbour: history }
    };
    let mut watched: Vec<Watched> = sample.iter().map(start).collect();
    for step in 1.. {
        let changed = join_all(graph, &counters, &mut next, size);
        watched.par_iter_mut().zip(sample).for_each(|(watched, &node)| {
            let row = node as usize * size;
            let (before, after) = (&counters[row..][..size], &next[row..][..size]);
            if before == after {
                return;
            }
            watched.totals.add(step, watched.totals.last, estimator.count(after));
            if step > 1 {
                watched.by_step.add(step, batch_size(before, after));
                let by_neighbour = &mut watched.by_neighbour;
                neighbour_by_neighbour(graph, &counters, node as usize, size, |batch| by_neighbour.add(step, batch));
            }
        });
        std::mem::swap(&mut counters, &mut next);
        if !changed {
            break;
        }
    }
    watched
}

/// Nodes by distance from one, and how many are at each distance.
fn search(graph: &Graph, from: u32) -> (Vec<u32>, Vec<u32>) {
    let mut seen = vec![false; graph.n_nodes()];
    seen[from as usize] = true;
    let (mut order, mut shells, mut start) = (vec![from], vec![1], 0);
    while start < order.len() {
        let end = order.len();
        for i in start..end {
            for &neighbor in graph.neighbors(order[i] as usize) {
                if !std::mem::replace(&mut seen[neighbor as usize], true) {
                    order.push(neighbor);
                }
            }
        }
        start = end;
        if order.len() > end {
            shells.push((order.len() - end) as u32);
        }
    }
    (order, shells)
}

fn rank(node: u32, seed: u64) -> u64 {
    let mut x = (node as u64 ^ (seed << 32)).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// A bottom-k all-distances sketch of the node that `order` starts from: how many entries it has,
/// and the estimate of harmonic centrality from its history, plain and pinned.
fn all_distances(order: &[u32], shells: &[u32], k: usize, seed: u64) -> (usize, f64, f64) {
    let (mut smallest, mut entries, mut history) = (BinaryHeap::with_capacity(k + 1), 0, History::default());
    let mut at = 0;
    for (distance, &nodes) in shells.iter().enumerate() {
        for &node in &order[at..at + nodes as usize] {
            let rank = rank(node, seed);
            let full = smallest.len() == k;
            if full && rank >= *smallest.peek().expect("k is at least 1") {
                continue;
            }
            let chance = if full { smallest.pop().expect("it's full") as f64 / u64::MAX as f64 } else { 1.0 };
            smallest.push(rank);
            entries += 1;
            if distance > 0 {
                history.add(distance, 1.0 / chance);
            }
        }
        at += nodes as usize;
    }
    (entries, history.inverses, history.pinned(order.len() - 1))
}

/// The nodes to compare, and what's known about them.
struct Sample {
    nodes: Vec<u32>,
    exact: Vec<f64>,
    component: usize,
}

impl Sample {
    fn take(graph: &Graph, count: usize) -> Self {
        let component = *graph.component_size.iter().max().expect("a graph with nodes");
        let inside: Vec<u32> =
            (0..graph.n_nodes() as u32).filter(|&v| graph.component_size[v as usize] == component).collect();
        let nodes: Vec<u32> = (0..count).map(|i| inside[i * 1_000_003 % inside.len()]).collect();
        let exact = all_shells(graph, &nodes).iter().map(|s| Sums::exact(s).inverses).collect();
        Sample { nodes, exact, component: component as usize }
    }
}

/// The mean error, in %, of each estimate from HyperBall's counters.
fn hyperball_errors(graph: &Graph, sample: &Sample, precision: u8, seeds: u64) -> [f64; 6] {
    let mut errors = [0.0; 6];
    for seed in 1..=seeds {
        let run = hyperball(graph, &sample.nodes, precision, seed);
        for ((watched, exact), &node) in run.iter().zip(&sample.exact).zip(&sample.nodes) {
            let Watched { totals, by_step, by_neighbour } = watched;
            let found = [
                totals.plain().inverses,
                totals.corrected(graph.degree(node as usize), sample.component).inverses,
                by_step.inverses,
                by_step.pinned(sample.component),
                by_neighbour.inverses,
                by_neighbour.pinned(sample.component),
            ];
            errors.iter_mut().zip(found).for_each(|(sum, f)| *sum += (f / exact - 1.0).abs());
        }
    }
    errors.map(|sum| 100.0 * sum / (seeds * sample.nodes.len() as u64) as f64)
}

/// The mean number of entries in an all-distances sketch, and the mean errors, in %, of its
/// estimates from history, plain and pinned.
fn all_distances_errors(graph: &Graph, sample: &Sample, k: usize, seeds: u64) -> (f64, f64, f64) {
    let of_node = |(&node, &exact): (&u32, &f64)| {
        let (order, shells) = search(graph, node);
        (1..=seeds).map(move |seed| {
            let (entries, plain, pinned) = all_distances(&order, &shells, k, seed);
            (entries as f64, (plain / exact - 1.0).abs(), (pinned / exact - 1.0).abs())
        })
    };
    let runs: Vec<_> = sample.nodes.par_iter().zip(&sample.exact).flat_map_iter(of_node).collect();
    let mean = |part: fn(&(f64, f64, f64)) -> f64| runs.iter().map(part).sum::<f64>() / runs.len() as f64;
    (mean(|r| r.0), 100.0 * mean(|r| r.1), 100.0 * mean(|r| r.2))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let graph = Graph::load(Path::new(&args[0])).expect("a graph from convert");
    let (precision, seeds) = (args[1].parse().expect("a precision"), args[2].parse().expect("a number"));
    let sample = Sample::take(&graph, args.get(3).map_or(100, |n| n.parse().expect("a number")));
    let name = Path::new(&args[0]).file_stem().unwrap().to_string_lossy().into_owned();

    println!("graph,sketch,bytes,estimate,error");
    let names =
        ["plain", "corrected", "history", "history corrected", "history by neighbour", "by neighbour corrected"];
    for (estimate, error) in names.iter().zip(hyperball_errors(&graph, &sample, precision, seeds)) {
        println!("{name},hyperball p={precision},{},{estimate},{error:.3}", 1 << precision);
    }
    for k in [16, 64, 256] {
        let (entries, plain, pinned) = all_distances_errors(&graph, &sample, k, seeds);
        // An entry is at least a node's number and a distance: five bytes
        println!("{name},all-distances k={k},{:.0},history,{plain:.3}", 5.0 * entries);
        println!("{name},all-distances k={k},{:.0},history corrected,{pinned:.3}", 5.0 * entries);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_are_sized_from_the_counter_before_and_after() {
        let precision = 10;
        let counter = |nodes: std::ops::Range<u32>| {
            let mut all = vec![0; hll::words(precision)];
            for node in nodes {
                let mut one = vec![0; hll::words(precision)];
                hll::start(&mut one, node, precision, 0);
                all.iter_mut().zip(one).for_each(|(a, o)| *a = hll::larger(*a, o));
            }
            all
        };
        let before = counter(0..50_000);
        assert_eq!(batch_size(&before, &before), 0.0);
        for (batch, allowed) in [(2_000, 0.5), (50_000, 0.15), (500_000, 0.15)] {
            let found = batch_size(&before, &counter(0..50_000 + batch));
            assert!((found / batch as f64 - 1.0).abs() < allowed, "{found:.0} for {batch}");
        }
    }

    #[test]
    fn a_sketch_of_everything_is_exact() {
        let graph = Graph::from_edges(6, &[(0, 1), (1, 2), (2, 3), (1, 4), (4, 5)]);
        let (order, shells) = search(&graph, 0);
        assert_eq!(shells, [1, 1, 2, 2]);
        let (entries, plain, pinned) = all_distances(&order, &shells, 100, 1);
        let exact = 1.0 + 2.0 / 2.0 + 2.0 / 3.0;
        assert_eq!(entries, 6);
        assert!((plain - exact).abs() < 1e-12 && (pinned - exact).abs() < 1e-12);
    }
}
