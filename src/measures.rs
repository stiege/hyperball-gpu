//! Centralities from the counts, plain and corrected.
//!
//! Counts of nested sets made with one hash have related errors. If A is inside B, with a and b
//! members, Cov(a', b') = a^2 s^2, with s the relative standard error of a count. So the error of
//! a node's count, as its ball grows, moves like Brownian motion does in time a^2. It is known at
//! two times: after the first step, when the ball is the node's neighbours, and at the end, when
//! it is its component. What's expected between the two is the straight line (a Brownian bridge).

use crate::graph::{Core, Graph};

/// What a run adds up for a node.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Totals {
    /// The count after the first step.
    pub first: f64,
    /// The count at the end.
    pub last: f64,
    /// For steps t from the second, with a' the count: t (a'_t - a'_{t-1}), added up.
    pub distances: f64,
    /// (a'_t - a'_{t-1}) / t
    pub inverses: f64,
    /// The same two for a'^2.
    pub square_distances: f64,
    /// (a'^2_t - a'^2_{t-1}) / t
    pub square_inverses: f64,
    /// The same two for a'^3.
    pub cube_distances: f64,
    /// (a'^3_t - a'^3_{t-1}) / t
    pub cube_inverses: f64,
}

impl Totals {
    /// Before the first step, when a node has at most counted itself.
    pub(crate) fn start(counted: bool) -> Self {
        let own = if counted { 1.0 } else { 0.0 };
        Totals { first: own, last: own, ..Totals::default() }
    }

    /// Add what a step found: the counts before it and after it.
    pub fn add(&mut self, step: usize, before: f64, now: f64) {
        if step == 1 {
            self.first = now;
        } else {
            let (t, new, new_squares) = (step as f64, now - before, now * now - before * before);
            let new_cubes = now * now * now - before * before * before;
            self.distances += t * new;
            self.inverses += new / t;
            self.square_distances += t * new_squares;
            self.square_inverses += new_squares / t;
            self.cube_distances += t * new_cubes;
            self.cube_inverses += new_cubes / t;
        }
        self.last = now;
    }

    /// The sums as HyperBall gives them.
    pub fn plain(&self) -> Sums {
        let first = self.first - 1.0;
        Sums { distances: first + self.distances, inverses: first + self.inverses }
    }

    /// Scaled so that the last count comes out as the size of the component.
    pub fn scaled(&self, component: usize) -> Sums {
        let (plain, others) = (self.plain(), self.last - 1.0);
        let scale = if others > 0.0 { (component as f64 - 1.0) / others } else { 1.0 };
        Sums { distances: plain.distances * scale, inverses: plain.inverses * scale }
    }

    /// With the first step's share known exactly.
    pub fn from_first(&self, degree: usize) -> Sums {
        Sums { distances: degree as f64 + self.distances, inverses: degree as f64 + self.inverses }
    }

    /// With the errors at both ends taken out, and what they imply between.
    pub fn corrected(&self, degree: usize, component: usize) -> Sums {
        let known = 1.0 + degree as f64;
        if component as f64 <= known {
            return Sums { distances: degree as f64, inverses: degree as f64 };
        }
        let drift = (self.last - component as f64) - (self.first - known);
        let span = self.last * self.last - self.first * self.first;
        let slope = if span > 0.0 { drift / span } else { 0.0 };
        Sums {
            distances: degree as f64 + self.distances - slope * self.square_distances,
            inverses: degree as f64 + self.inverses - slope * self.square_inverses,
        }
    }
}

/// The variance of a count from 2^precision registers, as a share of its square, for large sets
/// (Flajolet et al., 2007, theorem 1).
fn relative_variance(precision: u8) -> f64 {
    let registers = (1u32 << precision) as f64;
    let constant: f64 = match precision {
        4 => 1.106,
        5 => 1.070,
        6 => 1.054,
        7 => 1.046,
        _ => 1.03896,
    };
    constant * constant / registers
}

impl Totals {
    /// How much too high the corrected sums are on average.
    ///
    /// The correction measures its line in the squares of the counts, whose errors are related to
    /// the one that it takes away. For a ball with a share x of all that a node reaches, that leaves
    /// 2 s^2 x (1 - x) of its size, to second order. It's far below the error of a single run, but
    /// averaging runs doesn't reduce it.
    pub fn bias(&self, precision: u8) -> Sums {
        if self.last <= 0.0 {
            return Sums::default();
        }
        let of =
            |squares: f64, cubes: f64| 2.0 * relative_variance(precision) * (squares - cubes / self.last) / self.last;
        Sums {
            distances: of(self.square_distances, self.cube_distances),
            inverses: of(self.square_inverses, self.cube_inverses),
        }
    }
}

/// The corrected sums of every node of an undirected graph, from a run's totals.
///
/// # Panics
/// If the graph is directed. Use [`centralities`], which works for both.
pub fn corrected(graph: &Graph, totals: &[Totals]) -> Vec<Sums> {
    assert!(graph.core.is_none(), "the correction for a directed graph needs a second run");
    let of =
        |(node, totals): (usize, &Totals)| totals.corrected(graph.degree(node), graph.component_size[node] as usize);
    totals.iter().enumerate().map(of).collect()
}

/// The corrected sums of every node of a directed graph, from the totals of a run and of another
/// that counted only strays: the nodes that don't reach the core.
///
/// What reaches a node that the core reaches is everything that reaches the core, whose number is
/// known, and some strays. There are few of those, so counting them adds little error. For the
/// other nodes only the first step is known.
fn corrected_directed(graph: &Graph, core: &Core, totals: &[Totals], strays: &[f64]) -> Vec<Sums> {
    let of = |(node, totals): (usize, &Totals)| {
        if core.reached[node] {
            totals.corrected(graph.degree(node), core.size as usize + strays[node].round() as usize)
        } else {
            totals.from_first(graph.degree(node))
        }
    };
    totals.iter().enumerate().map(of).collect()
}

/// The corrected sums of every node of any graph, averaged over a run for each seed.
///
/// Averaging runs is as accurate as one run with that many times the registers, in the memory of
/// one. `run` is given a seed and which nodes to count, or None for all, and returns the totals from
/// counters with 2^`precision` registers. The correction's small bias is taken out too.
pub fn centralities<E>(
    graph: &Graph,
    precision: u8,
    seeds: &[u64],
    mut run: impl FnMut(u64, Option<&[bool]>) -> Result<Vec<Totals>, E>,
) -> Result<Vec<Sums>, E> {
    let strays: Vec<f64> = match (&graph.core, seeds.first()) {
        (Some(core), Some(&seed)) => {
            let stray: Vec<bool> = core.reaches.iter().map(|reaches| !reaches).collect();
            run(seed, Some(&stray))?.iter().map(|totals| totals.last).collect()
        }
        _ => vec![],
    };
    let mut mean = vec![Sums::default(); graph.n_nodes()];
    for &seed in seeds {
        let totals = run(seed, None)?;
        let sums = match &graph.core {
            Some(core) => corrected_directed(graph, core, &totals, &strays),
            None => corrected(graph, &totals),
        };
        for (node, (mean, sums)) in mean.iter_mut().zip(sums).enumerate() {
            // Only where both ends were corrected
            let corrected = graph.core.as_ref().is_none_or(|core| core.reached[node]);
            let bias = if corrected { totals[node].bias(precision) } else { Sums::default() };
            mean.distances += (sums.distances - bias.distances) / seeds.len() as f64;
            mean.inverses += (sums.inverses - bias.inverses) / seeds.len() as f64;
        }
    }
    Ok(mean)
}

/// Of a node's distances to the others it reaches, and of 1 / distance: harmonic centrality.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sums {
    /// The total distance. Closeness centrality is 1 / this.
    pub distances: f64,
    /// Harmonic centrality.
    pub inverses: f64,
}

impl Sums {
    /// From how many nodes are at each distance, starting with the node itself.
    pub fn exact(shells: &[u32]) -> Self {
        let mut sums = Sums::default();
        for (t, &nodes) in shells.iter().enumerate().skip(1) {
            sums.distances += t as f64 * nodes as f64;
            sums.inverses += nodes as f64 / t as f64;
        }
        sums
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Totals from a node's counts, starting with itself.
    fn totals(counts: &[f64]) -> Totals {
        let mut totals = Totals { first: 1.0, last: 1.0, ..Totals::default() };
        for t in 1..counts.len() {
            totals.add(t, counts[t - 1], counts[t]);
        }
        totals
    }

    fn close(found: Sums, expected: Sums) {
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9 * b.abs().max(1.0);
        assert!(near(found.distances, expected.distances), "{found:?} for {expected:?}");
        assert!(near(found.inverses, expected.inverses), "{found:?} for {expected:?}");
    }

    #[test]
    fn exact_sums_by_hand() {
        // 2 nodes at one step, 3 at two and 1 at three
        let sums = Sums::exact(&[1, 2, 3, 1]);
        assert_eq!(sums.distances, 2.0 + 6.0 + 3.0);
        assert_eq!(sums.inverses, 2.0 + 1.5 + 1.0 / 3.0);
    }

    #[test]
    fn exact_counts_give_exact_sums_whatever_the_estimate() {
        let (counts, exact) = (totals(&[1.0, 3.0, 6.0, 7.0]), Sums::exact(&[1, 2, 3, 1]));
        close(counts.plain(), exact);
        close(counts.scaled(7), exact);
        close(counts.from_first(2), exact);
        close(counts.corrected(2, 7), exact);
    }

    #[test]
    fn the_correction_undoes_an_error_that_follows_the_line() {
        // An error that's 0.5 at first, and grows with the square of the count from there
        let exact: [f64; 4] = [1.0, 11.0, 500.0, 1001.0];
        let mut counts = exact;
        // Solve count = exact + 0.5 + slope (count^2 - first^2) for each count
        let (slope, first) = (2e-5, 11.5f64);
        for (count, exact) in counts.iter_mut().zip(exact).skip(1) {
            for _ in 0..100 {
                *count = exact + 0.5 + slope * (*count * *count - first * first);
            }
        }
        let expected = Sums::exact(&[1, 10, 489, 501]);
        close(totals(&counts).corrected(10, 1001), expected);
        assert!((totals(&counts).plain().distances / expected.distances - 1.0).abs() > 0.01);
    }

    #[test]
    fn a_node_on_its_own_has_nothing() {
        let alone = totals(&[1.0]);
        for sums in [alone.plain(), alone.scaled(1), alone.from_first(0), alone.corrected(0, 1)] {
            assert_eq!(sums, Sums::default());
        }
    }

    #[test]
    fn a_node_next_to_everything_is_known_exactly() {
        // The counts are wrong, but don't matter
        assert_eq!(totals(&[1.0, 4.7]).corrected(4, 5), Sums { distances: 4.0, inverses: 4.0 });
    }
}
