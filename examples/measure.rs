//! Time runs on a graph, and optionally save the totals:
//! measure GRAPH PRECISION [seeds=1] [skip=1] [repeats=3] [steps=0] [out=FILE]
use hyperball_gpu::cuda::{Gpu, Options};
use hyperball_gpu::graph::Graph;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let named: HashMap<&str, &str> = args[2..].iter().filter_map(|a| a.split_once('=')).collect();
    let get = |name: &str, default: usize| named.get(name).map_or(default, |v| v.parse().expect("a number"));
    let graph = Graph::load(Path::new(&args[0])).expect("a graph from convert");
    let started = Instant::now();
    let gpu = Gpu::new(&graph).expect("the graph fits on the GPU");
    let upload = started.elapsed().as_secs_f64();
    for seed in 0..get("seeds", 1) as u64 {
        let options = Options {
            precision: args[1].parse().expect("a precision"),
            seed,
            max_steps: match get("steps", 0) {
                0 => usize::MAX,
                limit => limit,
            },
            skip_unchanged: get("skip", 1) != 0,
        };
        let mut best: Option<hyperball_gpu::cuda::Outcome> = None;
        for _ in 0..get("repeats", 3) {
            let run = gpu.run(&options).expect("the counters fit on the GPU");
            if best.as_ref().is_none_or(|b| run.seconds < b.seconds) {
                best = Some(run);
            }
        }
        let run = best.expect("at least one repeat");
        let joined: u64 = run.steps.iter().map(|s| s.joined as u64).sum();
        println!(
            "{} p={} seed={seed} skip={} upload={upload:.3} seconds={:.4} steps={} joined-per-step={:.3}",
            args[0],
            args[1],
            options.skip_unchanged,
            run.seconds,
            run.steps.len(),
            joined as f64 / run.steps.len() as f64 / graph.n_nodes() as f64
        );
        if get("verbose", 0) != 0 {
            for (i, step) in run.steps.iter().enumerate() {
                println!("  step {} joined {} changed {} {:.4} s", i + 1, step.joined, step.changed, step.seconds);
            }
        }
    }
}
