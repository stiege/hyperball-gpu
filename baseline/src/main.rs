//! WebGraph's own HyperBall on a graph saved by `convert`:
//! baseline GRAPH PRECISION REPEATS
//!
//! It gets the graph as plain arrays in memory, byte-sized registers ("hll8"), and the graph as
//! its own transpose, so it can skip nodes that haven't changed. Filling the counters is timed, as
//! for the GPU.
use baseline::to_webgraph;
use dsi_progress_logger::no_logging;
use hyperball_gpu::graph::Graph;
use rand::SeedableRng;
use std::path::Path;
use std::time::Instant;
use webgraph::graphs::csr_graph::CsrGraph;
use webgraph::traits::*;
use webgraph_algo::distances::hyperball::HyperBallBuilder;

/// (seconds, steps)
fn time(graph: &CsrGraph, precision: u32) -> anyhow::Result<(f64, usize)> {
    let degrees = graph.build_dcf();
    let mut run = HyperBallBuilder::with_hyper_log_log8(graph, Some(graph), &degrees, precision, None)?
        .sum_of_distances(true)
        .sum_of_inverse_distances(true)
        .build(no_logging![]);
    let started = Instant::now();
    run.run_until_done(rand::rngs::SmallRng::seed_from_u64(1), no_logging![])?;
    Ok((started.elapsed().as_secs_f64(), run.neighborhood_function()?.len() - 1))
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (precision, repeats): (u32, usize) = (args[1].parse()?, args[2].parse()?);
    let graph = to_webgraph(&Graph::load(Path::new(&args[0]))?);
    let runs = (0..repeats).map(|_| time(&graph, precision)).collect::<anyhow::Result<Vec<_>>>()?;
    let (seconds, steps) = runs.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).expect("at least one repeat");
    let threads = rayon::current_num_threads();
    println!("{} p={precision} hll8 threads={threads} seconds={seconds:.4} steps={steps}", args[0]);
    Ok(())
}
