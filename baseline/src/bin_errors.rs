//! How far WebGraph's harmonic centralities are from exact, on the nodes that `accuracy` uses:
//! errors GRAPH PRECISION SEEDS
//!
//! Without weights WebGraph 0.7.1 hashes the nodes' numbers and doesn't use the seed, so every
//! run is the same. With them it counts random items, so each node gets a weight of 1.
use baseline::to_webgraph;
use dsi_progress_logger::no_logging;
use hyperball_gpu::exact::all_shells;
use hyperball_gpu::graph::Graph;
use hyperball_gpu::measures::Sums;
use rand::SeedableRng;
use std::path::Path;
use webgraph::graphs::csr_graph::CsrGraph;
use webgraph::traits::*;
use webgraph_algo::distances::hyperball::HyperBallBuilder;

const NODES: usize = 500;

/// Nodes of the largest component, as in `accuracy`.
fn sample(graph: &Graph) -> Vec<u32> {
    let largest = graph.component_size.iter().max().expect("a graph with nodes");
    let inside: Vec<u32> = (0..graph.n_nodes() as u32).filter(|&v| graph.component_size[v as usize] == *largest).collect();
    (0..NODES).map(|i| inside[i * (1_000_003 % inside.len()) % inside.len()]).collect()
}

/// The mean relative error over the sample in one run.
fn error(graph: &CsrGraph, precision: u32, seed: u64, exact: &[(u32, f64)]) -> anyhow::Result<f64> {
    let (degrees, ones) = (graph.build_dcf(), vec![1usize; graph.num_nodes()]);
    let mut run = HyperBallBuilder::with_hyper_log_log8(graph, Some(graph), &degrees, precision, Some(&ones))?
        .sum_of_inverse_distances(true)
        .build(no_logging![]);
    run.run_until_done(rand::rngs::SmallRng::seed_from_u64(seed), no_logging![])?;
    let found = run.harmonic_centralities()?;
    let off = |&(node, exact): &(u32, f64)| (found[node as usize] as f64 / exact - 1.0).abs();
    Ok(exact.iter().map(off).sum::<f64>() / exact.len() as f64)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (precision, seeds): (u32, u64) = (args[1].parse()?, args[2].parse()?);
    let graph = Graph::load(Path::new(&args[0]))?;
    let nodes = sample(&graph);
    let harmonic = all_shells(&graph, &nodes).into_iter().map(|shells| Sums::exact(&shells).inverses);
    let exact: Vec<(u32, f64)> = nodes.iter().copied().zip(harmonic).collect();
    let graph = to_webgraph(&graph);
    let errors = (1..=seeds).map(|seed| error(&graph, precision, seed, &exact)).collect::<anyhow::Result<Vec<_>>>()?;
    let mean = errors.iter().sum::<f64>() / seeds as f64;
    let variance = errors.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / (seeds as f64 - 1.0);
    let spread = (variance / seeds as f64).sqrt();
    println!("{} p={precision} seeds={seeds} webgraph mean error {mean:.4} +- {spread:.4}", args[0]);
    Ok(())
}
