//! Compare estimates with exact answers for a sample of nodes:
//! accuracy GRAPH PRECISION[,PRECISION...] [nodes=1000] [seeds=10]
//!
//! For each seed and each estimator (as HyperBall gives it, scaled to the right total, with the
//! first step exact, and with both ends corrected), prints the relative error of harmonic centrality and of the sum of
//! distances (closeness is its inverse): the mean size, the bias, and the Spearman correlation
//! of harmonic centrality with the exact one. Nodes are drawn from the largest component, or in a
//! directed graph, from those that the core reaches.
use hyperball_gpu::cuda::{Gpu, Options};
use hyperball_gpu::exact::all_shells;
use hyperball_gpu::graph::Graph;
use hyperball_gpu::measures::{Sums, Totals};
use std::collections::HashMap;
use std::path::Path;

type Estimate = fn(&Totals, usize, usize) -> Sums;
const ESTIMATES: [(&str, Estimate); 4] = [
    ("plain", |t, _, _| t.plain()),
    ("scaled", |t, _, component| t.scaled(component)),
    ("first", |t, degree, _| t.from_first(degree)),
    ("both", |t, degree, component| t.corrected(degree, component)),
];

fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut ranks = vec![0.0; values.len()];
    let mut at = 0;
    while at < order.len() {
        let tied = order[at..].iter().take_while(|&&i| values[i] == values[order[at]]).count();
        order[at..at + tied].iter().for_each(|&i| ranks[i] = at as f64 + (tied - 1) as f64 / 2.0);
        at += tied;
    }
    ranks
}

fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let (a, b, middle) = (ranks(a), ranks(b), (a.len() - 1) as f64 / 2.0);
    let sum = |f: &dyn Fn(usize) -> f64| (0..a.len()).map(f).sum::<f64>();
    let both = sum(&|i| (a[i] - middle) * (b[i] - middle));
    both / (sum(&|i| (a[i] - middle).powi(2)) * sum(&|i| (b[i] - middle).powi(2))).sqrt()
}

/// Mean size and mean of the relative errors.
fn errors(found: &[f64], exact: &[f64]) -> (f64, f64) {
    let relative: Vec<f64> = found.iter().zip(exact).map(|(f, e)| f / e - 1.0).collect();
    let n = relative.len() as f64;
    (relative.iter().map(|e| e.abs()).sum::<f64>() / n, relative.iter().sum::<f64>() / n)
}

/// The nodes to draw from.
fn population(graph: &Graph) -> Vec<u32> {
    let nodes = 0..graph.n_nodes() as u32;
    match &graph.core {
        Some(core) => nodes.filter(|&v| core.reached[v as usize]).collect(),
        None => {
            let largest = *graph.component_size.iter().max().expect("a graph with nodes");
            nodes.filter(|&v| graph.component_size[v as usize] == largest).collect()
        }
    }
}

/// How many nodes reach each of these, as well as it's known without searching.
fn known_totals(graph: &Graph, nodes: &[u32], gpu: &Gpu, options: &Options) -> Vec<usize> {
    let Some(core) = &graph.core else {
        return nodes.iter().map(|&v| graph.component_size[v as usize] as usize).collect();
    };
    let stray: Vec<bool> = core.reaches.iter().map(|reaches| !reaches).collect();
    let strays = gpu.run_counting(options, Some(&stray)).expect("the counters fit on the GPU").totals;
    nodes.iter().map(|&v| core.size as usize + strays[v as usize].last.round() as usize).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let named: HashMap<&str, &str> = args[2..].iter().filter_map(|a| a.split_once('=')).collect();
    let get = |name: &str, default: usize| named.get(name).map_or(default, |v| v.parse().expect("a number"));
    let graph = Graph::load(Path::new(&args[0])).expect("a graph from convert");
    let inside = population(&graph);
    // Evenly spread through a shuffled order, the same every time
    let step = 1_000_003 % inside.len().max(1);
    let nodes: Vec<u32> = (0..get("nodes", 1000).min(inside.len())).map(|i| inside[i * step % inside.len()]).collect();
    let exact: Vec<Sums> = all_shells(&graph, &nodes).iter().map(|s| Sums::exact(s)).collect();
    let harmonic: Vec<f64> = exact.iter().map(|s| s.inverses).collect();
    let distances: Vec<f64> = exact.iter().map(|s| s.distances).collect();
    let gpu = Gpu::new(&graph).expect("the graph fits on the GPU");
    println!(
        "graph,precision,seed,estimate,harmonic_error,harmonic_bias,distance_error,distance_bias,harmonic_spearman"
    );
    let precisions: Vec<u8> = args[1].split(',').map(|p| p.parse().expect("a precision")).collect();
    for (precision, seed) in precisions.iter().flat_map(|&p| (1..=get("seeds", 10) as u64).map(move |s| (p, s))) {
        let options = Options { precision, seed, max_steps: usize::MAX, skip_unchanged: true };
        let totals = gpu.run(&options).expect("the counters fit on the GPU").totals;
        let known = known_totals(&graph, &nodes, &gpu, &options);
        for (name, estimate) in ESTIMATES {
            let found: Vec<Sums> = nodes
                .iter()
                .zip(&known)
                .map(|(&v, &total)| estimate(&totals[v as usize], graph.degree(v as usize), total))
                .collect();
            let found_harmonic: Vec<f64> = found.iter().map(|s| s.inverses).collect();
            let found_distances: Vec<f64> = found.iter().map(|s| s.distances).collect();
            let (h, hb) = errors(&found_harmonic, &harmonic);
            let (d, db) = errors(&found_distances, &distances);
            let stem = Path::new(&args[0]).file_stem().unwrap().to_string_lossy().into_owned();
            println!(
                "{stem},{precision},{seed},{name},{h:.5},{hb:.5},{d:.5},{db:.5},{:.5}",
                spearman(&found_harmonic, &harmonic)
            );
        }
    }
}
