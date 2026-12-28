//! The GPU against the CPU, and both against full searches.
use hyperball_gpu::cpu;
use hyperball_gpu::exact::all_shells;
use hyperball_gpu::graph::Graph;
use hyperball_gpu::measures::{Sums, Totals};

/// Deterministic noise.
struct Random(u64);
impl Random {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as u32
    }
}

fn random(n: u32, edges: usize) -> Graph {
    let mut random = Random(7);
    Graph::from_edges(n as usize, &(0..edges).map(|_| (random.below(n), random.below(n))).collect::<Vec<_>>())
}

#[cfg(feature = "cuda")]
fn path(n: u32) -> Graph {
    Graph::from_edges(n as usize, &(1..n).map(|i| (i - 1, i)).collect::<Vec<_>>())
}

/// Two hubs that share some of their neighbours, with a path hanging off, and some lone nodes.
#[cfg(feature = "cuda")]
fn hubs() -> Graph {
    let mut edges: Vec<(u32, u32)> = (2..6000).map(|i| (0, i)).collect();
    edges.extend((4000..12_000).map(|i| (1, i)));
    edges.extend((12_000..12_040).map(|i| (i - 1, i)));
    Graph::from_edges(12_050, &edges)
}

#[test]
fn estimates_are_close_to_exact_and_corrections_closer() {
    let graph = random(3000, 6000);
    let nodes: Vec<u32> = (0..3000).collect();
    let exact: Vec<Sums> = all_shells(&graph, &nodes).iter().map(|s| Sums::exact(s)).collect();
    let (totals, _) = cpu::run(&graph, 10, 0, 1000);
    let error = |f: &dyn Fn(usize, &Totals) -> Sums| {
        let off = |i: usize| (f(i, &totals[i]).inverses / exact[i].inverses.max(1.0) - 1.0).abs();
        (0..3000).filter(|&i| graph.degree(i) > 0).map(off).sum::<f64>() / 3000.0
    };
    let plain = error(&|_, t| t.plain());
    let corrected = error(&|i, t| t.corrected(graph.degree(i), graph.component_size[i] as usize));
    assert!(plain < 0.1, "{plain}");
    assert!(corrected < plain, "{corrected} for {plain}");
}

#[cfg(feature = "cuda")]
#[test]
fn the_gpu_gives_the_same_as_the_cpu() {
    use hyperball_gpu::cuda::{Gpu, Options};
    for (name, graph) in [("random", random(5000, 9000)), ("path", path(300)), ("hubs", hubs())] {
        let gpu = Gpu::new(&graph).unwrap();
        for precision in [4u8, 6, 8, 10, 12] {
            let (expected, steps) = cpu::run(&graph, precision, 3, 10_000);
            for skip_unchanged in [false, true] {
                let options = Options { precision, seed: 3, max_steps: 10_000, skip_unchanged };
                let found = gpu.run(&options).unwrap();
                let at = format!("{name} p={precision} skipping={skip_unchanged}");
                assert_eq!(found.steps.len(), steps, "{at}");
                for (node, (a, b)) in found.totals.iter().zip(&expected).enumerate() {
                    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
                    assert!(
                        close(a.first, b.first)
                            && close(a.last, b.last)
                            && close(a.distances, b.distances)
                            && close(a.square_inverses, b.square_inverses)
                            && close(a.cube_inverses, b.cube_inverses),
                        "{at} node {node}: {a:?} for {b:?}"
                    );
                }
            }
        }
    }
}

/// A web of sorts: a core, nodes that only lead in, and more that are only led to.
fn web() -> Graph {
    let mut random = Random(11);
    let mut links: Vec<(u32, u32)> = (0..5000).map(|_| (random.below(1000), random.below(1000))).collect();
    links.extend((1000..1500).map(|from| (from, random.below(1000))));
    links.extend((0..4000).map(|_| (random.below(1500), 1500 + random.below(1500))));
    links.extend((3000..3300).map(|from| (from, 1500 + random.below(1500)))); // strays
    links.extend((3301..3340).map(|i| (i - 1, i))); // a path on its own
    links.extend((0..3000).map(|from| (from, 5))); // a hub
    Graph::from_links(3400, &links)
}

/// For each node, the sums over those that reach it.
fn exact_inward(graph: &Graph) -> Vec<Sums> {
    let nodes: Vec<u32> = (0..graph.n_nodes() as u32).collect();
    all_shells(graph, &nodes).iter().map(|shells| Sums::exact(shells)).collect()
}

fn mean_error(graph: &Graph, found: &[Sums], exact: &[Sums]) -> f64 {
    let reached: Vec<usize> = (0..graph.n_nodes()).filter(|&i| graph.core.as_ref().unwrap().reached[i]).collect();
    let off = |&i: &usize| (found[i].inverses / exact[i].inverses - 1.0).abs();
    reached.iter().map(off).sum::<f64>() / reached.len() as f64
}

#[test]
fn directed_corrections_are_close_and_averages_closer() {
    use hyperball_gpu::measures::centralities;
    let graph = web();
    let exact = exact_inward(&graph);
    let error = |precision: u8, seeds: std::ops::Range<u64>| {
        let run = |seed, counted: Option<&[bool]>| Ok::<_, ()>(cpu::run_counting(&graph, precision, seed, counted));
        mean_error(&graph, &centralities(&graph, precision, &seeds.collect::<Vec<_>>(), run).unwrap(), &exact)
    };
    let plain: f64 = (1..9)
        .map(|seed| {
            let sums: Vec<Sums> = cpu::run(&graph, 6, seed, usize::MAX).0.iter().map(|t| t.plain()).collect();
            mean_error(&graph, &sums, &exact) / 8.0
        })
        .sum();
    let corrected: f64 = (1..9).map(|seed| error(6, seed..seed + 1) / 8.0).sum();
    let averaged: f64 = (0..8).map(|group| error(6, 1 + 8 * group..9 + 8 * group) / 8.0).sum();
    assert!(corrected < plain / 2.0, "{corrected} for {plain}");
    assert!(averaged < corrected / 1.8, "{averaged} for {corrected}");
}

#[cfg(feature = "cuda")]
#[test]
fn the_gpu_gives_the_same_as_the_cpu_on_directed_graphs() {
    use hyperball_gpu::cuda::{Gpu, Options};
    let graph = web();
    let gpu = Gpu::new(&graph).unwrap();
    let strays: Vec<bool> = graph.core.as_ref().unwrap().reaches.iter().map(|reaches| !reaches).collect();
    for (precision, skip_unchanged) in [(4, true), (6, false), (8, true), (10, true)] {
        let options = Options { precision, seed: 3, max_steps: usize::MAX, skip_unchanged };
        for counted in [None, Some(&strays[..])] {
            let expected = cpu::run_counting(&graph, precision, 3, counted);
            let found = gpu.run_counting(&options, counted).unwrap().totals;
            for (node, (a, b)) in found.iter().zip(&expected).enumerate() {
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
                let same = close(a.first, b.first) && close(a.last, b.last) && close(a.inverses, b.inverses);
                assert!(same, "p={precision} some={} node {node}: {a:?} for {b:?}", counted.is_some());
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn the_gpu_gives_the_same_as_the_cpu_after_every_step() {
    use hyperball_gpu::cuda::{Gpu, Options};
    for (name, graph) in [("random", random(5000, 9000)), ("path", path(300)), ("hubs", hubs())] {
        let gpu = Gpu::new(&graph).unwrap();
        for (max_steps, skip_unchanged) in [(0, true), (3, true), (10_000, false), (10_000, true)] {
            let options = Options { precision: 8, seed: 3, max_steps, skip_unchanged };
            let mut run = gpu.start(&options).unwrap();
            let mut steps = 0;
            cpu::run_watched(&graph, 8, 3, max_steps, |expected| {
                steps += 1;
                let at = format!("{name} limit={max_steps} skipping={skip_unchanged} step {steps}");
                assert!(run.step().unwrap().is_some(), "{at}");
                for (node, (a, b)) in run.totals().unwrap().iter().zip(expected).enumerate() {
                    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
                    assert!(
                        close(a.last, b.last) && close(a.distances, b.distances),
                        "{at} node {node}: {a:?} for {b:?}"
                    );
                }
            });
            assert!(run.step().unwrap().is_none(), "{name} limit={max_steps}: it should be over after {steps}");
            assert!(run.step().unwrap().is_none(), "{name} limit={max_steps}: and stay over");
        }
    }
}

/// On a real graph, if it's there: cargo test --release -- --ignored
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs data/graphs/web-Google.graph"]
fn the_gpu_gives_the_same_as_the_cpu_on_a_web_graph() {
    use hyperball_gpu::cuda::{Gpu, Options};
    let graph = Graph::load(std::path::Path::new("data/graphs/web-Google.graph")).unwrap();
    let (expected, steps) = cpu::run(&graph, 8, 1, usize::MAX);
    let options = Options { precision: 8, seed: 1, max_steps: usize::MAX, skip_unchanged: true };
    let found = Gpu::new(&graph).unwrap().run(&options).unwrap();
    assert_eq!(found.steps.len(), steps);
    for (a, b) in found.totals.iter().zip(&expected) {
        assert!((a.last - b.last).abs() <= 1e-9 * b.last, "{a:?} for {b:?}");
        assert!((a.inverses - b.inverses).abs() <= 1e-9 * b.inverses.abs().max(1.0), "{a:?} for {b:?}");
    }
}
