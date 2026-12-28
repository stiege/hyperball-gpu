//! Harmonic centrality on a web graph too big for everything else here, such as Common Crawl's:
//! webgraph LINKS.txt.gz NODES PRECISION RUNS SAMPLE OUT_DIR
//!
//! LINKS is sorted, with nodes numbered from 0. Writes the mean over the runs, plain and corrected,
//! as 32-bit floats (plain.f32, corrected.f32), again whenever the number of runs doubles. Then
//! compares with exact searches for SAMPLE nodes (exact.csv): half of them drawn at random from
//! those that the core reaches, and half spread evenly over the logarithm of their rank.
use hyperball_gpu::cuda::{Gpu, Options};
use hyperball_gpu::exact::shells;
use hyperball_gpu::graph::{Core, Graph};
use hyperball_gpu::measures::{Sums, Totals};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

/// Estimates of harmonic centrality, added up over runs.
struct Estimates {
    precision: u8,
    runs: usize,
    plain: Vec<f64>,
    corrected: Vec<f64>,
}

impl Estimates {
    fn add(&mut self, graph: &Graph, core: &Core, totals: &[Totals], strays: &[u32]) {
        self.runs += 1;
        let corrected = |node: usize| match core.reached[node] {
            true => {
                let sums = totals[node].corrected(graph.degree(node), (core.size + strays[node]) as usize);
                sums.inverses - totals[node].bias(self.precision).inverses
            }
            false => totals[node].from_first(graph.degree(node)).inverses,
        };
        self.plain.par_iter_mut().zip(totals).for_each(|(sum, totals)| *sum += totals.plain().inverses);
        self.corrected.par_iter_mut().enumerate().for_each(|(node, sum)| *sum += corrected(node));
    }

    fn write(&self, directory: &Path) -> std::io::Result<()> {
        for (name, sums) in [("plain.f32", &self.plain), ("corrected.f32", &self.corrected)] {
            let means: Vec<f32> = sums.par_iter().map(|sum| (sum / self.runs as f64) as f32).collect();
            std::fs::write(directory.join(name), bytemuck::cast_slice::<f32, u8>(&means))?;
        }
        Ok(())
    }
}

fn estimate(graph: &Graph, core: &Core, precision: u8, runs: u64, out: &Path) -> Estimates {
    let since = Instant::now();
    let gpu = Gpu::new(graph).expect("the graph fits on the GPU");
    let run = |seed, counted: Option<&[bool]>| {
        let options = Options { precision, seed, max_steps: usize::MAX, skip_unchanged: true };
        let outcome = gpu.run_counting(&options, counted).expect("the counters fit on the GPU");
        eprintln!(
            "[{:.0} s] seed {seed}: {} steps in {:.1} s",
            since.elapsed().as_secs_f64(),
            outcome.steps.len(),
            outcome.seconds
        );
        outcome.totals
    };
    let stray: Vec<bool> = core.reaches.iter().map(|reaches| !reaches).collect();
    let strays: Vec<u32> = run(1, Some(&stray)).iter().map(|totals| totals.last.round() as u32).collect();
    let mut estimates =
        Estimates { precision, runs: 0, plain: vec![0.0; graph.n_nodes()], corrected: vec![0.0; graph.n_nodes()] };
    for seed in 1..=runs {
        estimates.add(graph, core, &run(seed, None), &strays);
        if seed.is_power_of_two() || seed == runs {
            estimates.write(out).expect("the results can be written");
        }
    }
    estimates
}

fn sample(core: &Core, estimates: &Estimates, size: usize) -> Vec<u32> {
    let reached: Vec<u32> = (0..core.reached.len() as u32).filter(|&v| core.reached[v as usize]).collect();
    let step = 1_000_003 * 97 % reached.len().max(1);
    let mut nodes: Vec<u32> = (0..size / 2).map(|i| reached[i * step % reached.len()]).collect();
    let mut ranked = reached;
    ranked.par_sort_unstable_by(|&a, &b| estimates.corrected[b as usize].total_cmp(&estimates.corrected[a as usize]));
    let spread =
        (0..size - size / 2).map(|i| (ranked.len() as f64).powf(i as f64 / (size - size / 2) as f64) as usize - 1);
    nodes.extend(spread.map(|rank| ranked[rank]));
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

fn compare(graph: &Graph, nodes: &[u32], estimates: &Estimates, out: &Path) -> std::io::Result<()> {
    let search = |seen: &mut Vec<bool>, &node: &u32| {
        let exact = Sums::exact(&shells(graph, node, seen)).inverses;
        eprintln!("node {node}: {exact:.1}");
        exact
    };
    let exact: Vec<f64> = nodes.par_iter().map_init(|| vec![false; graph.n_nodes()], search).collect();
    let mut file = BufWriter::new(File::create(out.join("exact.csv"))?);
    writeln!(file, "node,exact,plain,corrected")?;
    let (mut plain_error, mut corrected_error) = (0.0, 0.0);
    for (&node, exact) in nodes.iter().zip(&exact) {
        let mean = |sums: &[f64]| sums[node as usize] / estimates.runs as f64;
        let (plain, corrected) = (mean(&estimates.plain), mean(&estimates.corrected));
        plain_error += (plain / exact - 1.0).abs() / nodes.len() as f64;
        corrected_error += (corrected / exact - 1.0).abs() / nodes.len() as f64;
        writeln!(file, "{node},{exact},{plain},{corrected}")?;
    }
    println!(
        "mean error over {} nodes: plain {:.3} %, corrected {:.3} %",
        nodes.len(),
        100.0 * plain_error,
        100.0 * corrected_error
    );
    file.flush()
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize| args[i].parse::<usize>().expect("a number");
    let (out, since) = (Path::new(&args[5]), Instant::now());
    let graph = Graph::from_sorted_links(Path::new(&args[0]), number(1))?;
    let core = graph.core.as_ref().expect("it's directed");
    let reached = core.reached.iter().filter(|&&reached| reached).count();
    println!(
        "{} nodes, {} links, read in {:.0} s; {} reach the core and it reaches {reached}",
        graph.n_nodes(),
        graph.targets.len(),
        since.elapsed().as_secs_f64(),
        core.size
    );
    let estimates = estimate(&graph, core, number(2) as u8, number(3) as u64, out);
    compare(&graph, &sample(core, &estimates, number(4)), &estimates, out)
}
