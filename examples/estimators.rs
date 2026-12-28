//! Would better counts, or a more exact clock, make the correction more accurate?
//! estimators GRAPH SEEDS [nodes=200]
//!
//! The correction takes a count's error to move like Brownian motion in time count^2. That's right
//! for large balls; the exact time is `clock`, below. And it's proved for the best estimate of a
//! count, which is maximum likelihood, where HyperLogLog++ switches between two others.
//!
//! A node's counter after t steps depends only on which nodes are in its ball. So a search from
//! each node of a sample rebuilds the counters that HyperBall would have, and every estimate is
//! given the same ones. Prints the mean relative errors for each seed.

use hyperball_gpu::exact::all_shells;
use hyperball_gpu::graph::Graph;
use hyperball_gpu::hll::Estimator;
use hyperball_gpu::measures::Sums;
use rayon::prelude::*;
use std::path::Path;

const PRECISIONS: [u8; 3] = [6, 8, 10];
const ESTIMATES: [&str; 3] = ["in use", "likelihood", "ertl"];
const CLOCKS: [&str; 3] = ["none", "square", "exact"];
/// How far too high the likelihood estimate is for large sets, times the registers.
/// `scripts/clock.py` measures it.
const LIKELIHOOD_BIAS: f64 = 1.0;

/// What `hll::start` does to a node, for seeds above 0.
fn hash(node: u32, seed: u64) -> u64 {
    let mut x = (node as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x = (x ^ (x >> 31)) ^ seed;
    x = (x ^ (x >> 31)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 29)
}

/// A counter, a byte a register.
struct Counter {
    precision: u8,
    registers: Vec<u8>,
}

impl Counter {
    fn new(precision: u8) -> Self {
        Counter { precision, registers: vec![0; 1 << precision] }
    }

    /// Count an item, and say whether that changed anything.
    fn add(&mut self, hash: u64) -> bool {
        let rank = ((hash >> self.precision) | (1 << (63 - self.precision))).trailing_zeros() as u8 + 1;
        let register = &mut self.registers[(hash & ((1 << self.precision) - 1)) as usize];
        let higher = rank > *register;
        *register = rank.max(*register);
        higher
    }

    fn words(&self) -> Vec<u64> {
        self.registers.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("eight"))).collect()
    }

    /// The three estimates of how many items it has counted.
    fn estimates(&self, in_use: &Estimator) -> [f64; 3] {
        let ranks = Ranks::of(&self.registers);
        let ertl = ranks.ertl();
        [in_use.count(&self.words()), ranks.likelihood(ertl) / (1.0 + LIKELIHOOD_BIAS / ranks.registers), ertl]
    }
}

/// 2^-rank: a register that sees r items on average has a rank up to this with chance e^(-r 2^-rank).
fn exposure(rank: usize) -> f64 {
    0.5f64.powi(rank as i32)
}

/// How many registers hold each rank.
struct Ranks {
    held: [f64; 65],
    registers: f64,
}

impl Ranks {
    fn of(registers: &[u8]) -> Self {
        let mut held = [0.0; 65];
        registers.iter().for_each(|&rank| held[rank as usize] += 1.0);
        Ranks { held, registers: registers.len() as f64 }
    }

    /// The ranks above 0 that some register holds: how many do, and the rank's exposure.
    fn seen(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        (1..65).filter(|&k| self.held[k] > 0.0).map(|k| (self.held[k], exposure(k)))
    }

    /// The most likely number of items, by Newton's method from a guess that's near it.
    fn likelihood(&self, guess: f64) -> f64 {
        let fixed = self.held[0] + self.seen().map(|(held, r)| held * r).sum::<f64>();
        // In 1 / (items a register) the slope of the likelihood is nearly a straight line
        let mut inverse = self.registers / guess.max(0.5);
        for _ in 0..50 {
            let (mut value, mut slope) = (-fixed, 0.0);
            for (held, r) in self.seen() {
                let grown = (r / inverse).exp_m1();
                value += held * r / grown;
                slope += held * (r / inverse / grown).powi(2) * (grown + 1.0);
            }
            let next = (inverse - value / slope).max(1e-300);
            let done = (next / inverse - 1.0).abs() < 1e-9;
            inverse = next;
            if done {
                break;
            }
        }
        self.registers / inverse
    }

    /// Ertl's improved estimate (arXiv 1702.01284), without its term for registers that are full.
    fn ertl(&self) -> f64 {
        let (mut x, mut y) = (self.held[0] / self.registers, 1.0);
        let mut sigma = x;
        loop {
            x *= x;
            let next = sigma + x * y;
            if next == sigma {
                break;
            }
            (sigma, y) = (next, 2.0 * y);
        }
        let sum: f64 = self.seen().map(|(held, r)| held * r).sum();
        self.registers.powi(2) / (2.0 * std::f64::consts::LN_2) / (sum + self.registers * sigma)
    }
}

/// The variance of the best estimate of a count: the registers over the Fisher information in one
/// about how many items it sees, less the count.
fn clock(count: f64, registers: f64) -> f64 {
    let items = count / registers;
    let of_rank = |k: usize| {
        let r = exposure(k);
        let chance = -(-items * r).exp() * (-items * r).exp_m1();
        let score = r * (1.0 / (items * r).exp_m1() - 1.0);
        if chance > 1e-300 {
            chance * score * score
        } else {
            0.0
        }
    };
    let information = (-items).exp() + (1..65).map(of_rank).sum::<f64>();
    registers / information - count
}

/// A node's counts, from the first step, wherever they changed.
#[derive(Default)]
struct Counts(Vec<(usize, f64)>);

impl Counts {
    /// The sums from the counts as they are.
    fn plain(&self) -> Sums {
        let first = self.0[0].1 - 1.0;
        let mut sums = Sums { distances: first, inverses: first };
        for pair in self.0.windows(2) {
            let (step, new) = (pair[1].0 as f64, pair[1].1 - pair[0].1);
            sums.distances += step * new;
            sums.inverses += new / step;
        }
        sums
    }

    /// With the errors at both ends taken out, and what a clock says they imply between.
    fn corrected(&self, degree: usize, component: usize, clock: impl Fn(f64) -> f64) -> Sums {
        if component <= degree + 1 {
            return Sums { distances: degree as f64, inverses: degree as f64 };
        }
        let (first, last) = (self.0[0].1, self.0[self.0.len() - 1].1);
        let near = first - (degree + 1) as f64;
        let drift = (last - component as f64) - near;
        let (from, to) = (clock(first), clock(last));
        let slope = if to > from { drift / (to - from) } else { 0.0 };
        Counts(self.0.iter().map(|&(step, c)| (step, c - near - slope * (clock(c) - from))).collect()).plain()
    }
}

/// A node of the sample, and what's within each number of steps of it.
struct Watched {
    degree: usize,
    component: usize,
    exact: Sums,
    /// Every node it can reach, nearest first, and where each step ends.
    order: Vec<u32>,
    ends: Vec<usize>,
}

/// The relative errors of harmonic centrality and total distance.
type Errors = (f64, f64);

impl Watched {
    fn new(graph: &Graph, node: u32, exact: Sums) -> Self {
        let mut seen = vec![false; graph.n_nodes()];
        seen[node as usize] = true;
        let (mut order, mut ends) = (vec![node], vec![0]);
        while ends[ends.len() - 1] < order.len() {
            let start = ends[ends.len() - 1];
            ends.push(order.len());
            for at in start..order.len() {
                let new = graph.neighbors(order[at] as usize).iter();
                order.extend(new.filter(|&&v| !std::mem::replace(&mut seen[v as usize], true)));
            }
        }
        let component = graph.component_size[node as usize] as usize;
        Watched { degree: graph.degree(node as usize), component, exact, order, ends }
    }

    /// Its counts from each estimate, as HyperBall would have them.
    fn counts(&self, precision: u8, seed: u64) -> [Counts; 3] {
        let (mut counter, in_use) = (Counter::new(precision), Estimator::new(precision));
        let mut counts: [Counts; 3] = Default::default();
        for (step, ends) in self.ends.windows(2).enumerate() {
            let shell = &self.order[ends[0]..ends[1]];
            let changed = shell.iter().fold(false, |changed, &node| counter.add(hash(node, seed)) | changed);
            if step == 1 || (step > 1 && changed) {
                counts.iter_mut().zip(counter.estimates(&in_use)).for_each(|(c, count)| c.0.push((step, count)));
            }
        }
        counts
    }

    fn error(&self, found: Sums) -> Errors {
        let relative = |found: f64, exact: f64| (found / exact - 1.0).abs();
        (relative(found.inverses, self.exact.inverses), relative(found.distances, self.exact.distances))
    }

    /// The errors for each estimate, and in that for each clock.
    fn errors(&self, precision: u8, seed: u64) -> Vec<Errors> {
        let exact = |count| clock(count, (1u32 << precision) as f64);
        let with_clocks = |counts: &Counts| {
            let square = counts.corrected(self.degree, self.component, |count| count * count);
            [counts.plain(), square, counts.corrected(self.degree, self.component, exact)]
        };
        let counts = self.counts(precision, seed);
        counts.iter().flat_map(with_clocks).map(|sums| self.error(sums)).collect()
    }
}

/// The same nodes as in `accuracy`.
fn sample(graph: &Graph, wanted: usize) -> Vec<Watched> {
    let largest = *graph.component_size.iter().max().expect("a graph with nodes");
    let inside: Vec<u32> =
        (0..graph.n_nodes() as u32).filter(|&v| graph.component_size[v as usize] == largest).collect();
    let step = 1_000_003 % inside.len().max(1);
    let nodes: Vec<u32> = (0..wanted.min(inside.len())).map(|i| inside[i * step % inside.len()]).collect();
    let exact = all_shells(graph, &nodes);
    nodes.par_iter().zip(exact).map(|(&node, shells)| Watched::new(graph, node, Sums::exact(&shells))).collect()
}

/// The mean errors for each estimate and clock.
fn means(sample: &[Watched], precision: u8, seed: u64) -> Vec<Errors> {
    let errors: Vec<Vec<Errors>> = sample.par_iter().map(|node| node.errors(precision, seed)).collect();
    let mean = |which: usize, part: fn(&Errors) -> f64| {
        errors.iter().map(|of_node| part(&of_node[which])).sum::<f64>() / errors.len() as f64
    };
    (0..ESTIMATES.len() * CLOCKS.len()).map(|which| (mean(which, |e| e.0), mean(which, |e| e.1))).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let graph = Graph::load(Path::new(&args[0])).expect("a graph from convert");
    let seeds: u64 = args[1].parse().expect("a number");
    let sample = sample(&graph, args.get(2).map_or(200, |n| n.parse().expect("a number")));
    let name = Path::new(&args[0]).file_stem().expect("a file").to_string_lossy();
    for (precision, seed) in PRECISIONS.iter().flat_map(|&p| (1..=seeds).map(move |s| (p, s))) {
        for (which, (harmonic, distance)) in means(&sample, precision, seed).into_iter().enumerate() {
            let (estimate, clock) = (ESTIMATES[which / CLOCKS.len()], CLOCKS[which % CLOCKS.len()]);
            println!("{name},{precision},{seed},{estimate},{clock},{harmonic:.6},{distance:.6}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyperball_gpu::{cpu, hll};

    fn counter(items: u32, precision: u8, seed: u64) -> Counter {
        let mut counter = Counter::new(precision);
        (0..items).for_each(|item| {
            counter.add(hash(item, seed));
        });
        counter
    }

    #[test]
    fn a_counter_is_the_one_hyperball_uses() {
        for (node, seed) in [(0, 1), (7, 1), (123_456, 99)] {
            let (mut mine, mut expected) = (Counter::new(8), vec![0; hll::words(8)]);
            mine.add(hash(node, seed));
            hll::start(&mut expected, node, 8, seed);
            assert_eq!(mine.words(), expected);
        }
    }

    #[test]
    fn sums_are_those_of_a_whole_run() {
        // A path with a few shortcuts, so that there are many steps
        let mut edges: Vec<(u32, u32)> = (1..400).map(|i| (i - 1, i)).collect();
        edges.extend((0..40).map(|i| (i * 7, i * 9 + 3)));
        let graph = Graph::from_edges(400, &edges);
        let (totals, _) = cpu::run(&graph, 8, 3, usize::MAX);
        for node in [0u32, 57, 399] {
            let watched = Watched::new(&graph, node, Sums::default());
            let [in_use, ..] = watched.counts(8, 3);
            let (degree, totals) = (graph.degree(node as usize), &totals[node as usize]);
            let found = [in_use.plain(), in_use.corrected(degree, 400, |count| count * count)];
            for (found, expected) in found.iter().zip([totals.plain(), totals.corrected(degree, 400)]) {
                assert!((found.distances / expected.distances - 1.0).abs() < 1e-9, "{found:?} for {expected:?}");
                assert!((found.inverses / expected.inverses - 1.0).abs() < 1e-9, "{found:?} for {expected:?}");
            }
        }
    }

    /// Where the likelihood stops rising, by bisection.
    fn most_likely(ranks: &Ranks) -> f64 {
        let slope = |count: f64| {
            let term = |(held, r): (f64, f64)| held * r * (1.0 / (count / ranks.registers * r).exp_m1() - 1.0);
            ranks.seen().map(term).sum::<f64>() - ranks.held[0]
        };
        let (mut low, mut high) = (1e-3f64, 1e9f64);
        for _ in 0..80 {
            let middle = (low * high).sqrt();
            *(if slope(middle) > 0.0 { &mut low } else { &mut high }) = middle;
        }
        low
    }

    #[test]
    fn the_likelihood_is_solved_at_every_size() {
        for (precision, seed) in [(6, 1), (8, 2), (10, 3)] {
            for items in (0..19).map(|power| 1 << power).chain([300_000]) {
                let ranks = Ranks::of(&counter(items, precision, seed).registers);
                let (near, expected) = (ranks.ertl(), most_likely(&ranks));
                assert!((near / items as f64 - 1.0).abs() < 5.0 / ranks.registers.sqrt(), "{near} for {items}");
                for guess in [near, near / 2.0, near * 2.0] {
                    let found = ranks.likelihood(guess);
                    assert!((found / expected - 1.0).abs() < 1e-6, "{found} for {expected}, p={precision}");
                }
            }
        }
    }

    #[test]
    fn the_clock_goes_as_the_square_for_large_sets() {
        assert!((clock(4e8, 1024.0) / clock(1e8, 1024.0) - 16.0).abs() < 1e-3);
        // and is about half that for a quarter as many items as registers
        let share = clock(256.0, 1024.0) / 256f64.powi(2) / (clock(1e8, 1024.0) / 1e16);
        assert!((share - 0.4876).abs() < 1e-3, "{share}");
    }
}
