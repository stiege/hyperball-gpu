//! Estimate the centrality of every node of a graph.

use hyperball_gpu::graph::Graph;
use hyperball_gpu::measures::{centralities, Sums, Totals};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const USAGE: &str = "\
Usage: hyperball-gpu GRAPH OUT.csv [--directed] [--precision P] [--runs N] [--cpu]

GRAPH is an edge list (two node numbers a line, may be gzipped) or a file from `convert`.
OUT.csv gets a line for each node:

  node            its number in the edge list
  harmonic        harmonic centrality: the sum of 1 / distance to every node it can reach
  total_distance  the sum of the distances; 1 / this is closeness centrality
  mean_distance   the same, divided by how many nodes it can reach (not with --directed)

  --directed      take each line as a link from the first node to the second, and measure
                  distances along links to each node, from those that can reach it. Otherwise
                  directions are ignored
  --precision P   from 4 to 12 (default 10). Counters take 2^P bytes a node, twice over, and the
                  error is about halved by adding 2
  --runs N        average this many runs (default 1). As accurate as one run with N times the
                  bytes, in the memory of one
  --cpu           don't use the GPU";

struct Arguments {
    graph: String,
    out: String,
    precision: u8,
    runs: u64,
    directed: bool,
    cpu: bool,
}

impl Arguments {
    fn parse(mut words: impl Iterator<Item = String>) -> Result<Self, String> {
        let (mut files, mut precision, mut runs) = (Vec::new(), 10, 1);
        let (mut directed, mut cpu) = (false, false);
        while let Some(word) = words.next() {
            match word.as_str() {
                "--cpu" => cpu = true,
                "--directed" => directed = true,
                "--precision" => precision = precision_from(words.next())?,
                "--runs" => runs = runs_from(words.next())?,
                _ if word.starts_with('-') => return Err(format!("unknown option {word}\n\n{USAGE}")),
                _ => files.push(word),
            }
        }
        let [graph, out] = <[String; 2]>::try_from(files).map_err(|_| USAGE.to_string())?;
        Ok(Arguments { graph, out, precision, runs, directed, cpu })
    }
}

fn precision_from(word: Option<String>) -> Result<u8, String> {
    let precision = word.and_then(|word| word.parse().ok()).filter(|p| (4..=12).contains(p));
    precision.ok_or("--precision takes a number from 4 to 12".into())
}

fn runs_from(word: Option<String>) -> Result<u64, String> {
    let runs = word.and_then(|word| word.parse().ok()).filter(|&runs| runs > 0);
    runs.ok_or("--runs takes a number from 1".into())
}

#[cfg(feature = "cuda")]
fn on_gpu(graph: &Graph, precision: u8, seeds: &[u64]) -> Result<Vec<Sums>, String> {
    use hyperball_gpu::cuda::{Gpu, Options};
    let estimate = || {
        let gpu = Gpu::new(graph)?;
        centralities(graph, seeds, |seed, counted| {
            let options = Options { precision, seed, max_steps: usize::MAX, skip_unchanged: true };
            Ok(gpu.run_counting(&options, counted)?.totals)
        })
    };
    let failed = |e: cudarc::driver::DriverError| {
        format!(
            "the GPU can't do this: {e}\nIf it's short of memory, try a lower --precision with more --runs, or --cpu"
        )
    };
    estimate().map_err(failed)
}

#[cfg(not(feature = "cuda"))]
fn on_gpu(_: &Graph, _: u8, _: &[u64]) -> Result<Vec<Sums>, String> {
    Err("this was built without the GPU: use --cpu".into())
}

fn on_cpu(graph: &Graph, precision: u8, seeds: &[u64]) -> Result<Vec<Sums>, String> {
    let run = |seed, counted: Option<&[bool]>| -> Result<Vec<Totals>, String> {
        Ok(hyperball_gpu::cpu::run_counting(graph, precision, seed, counted))
    };
    centralities(graph, seeds, run)
}

fn load(path: &str, directed: bool) -> Result<Graph, String> {
    let read = match (path.ends_with(".graph"), directed) {
        (true, _) => Graph::load,
        (false, true) => Graph::from_link_list,
        (false, false) => Graph::from_edge_list,
    };
    let graph = read(Path::new(path)).map_err(|e| format!("can't read {path}: {e}"))?;
    match (graph.core.is_some(), directed) {
        (true, false) => Err(format!("{path} was saved as a directed graph: add --directed")),
        (false, true) => Err(format!("{path} was saved as an undirected graph")),
        _ => Ok(graph),
    }
}

fn write(path: &str, graph: &Graph, sums: &[Sums]) -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    if graph.core.is_some() {
        writeln!(out, "node,harmonic,total_distance")?;
        for (id, sums) in graph.ids.iter().zip(sums) {
            writeln!(out, "{id},{:.6},{:.1}", sums.inverses, sums.distances)?;
        }
        return out.flush();
    }
    writeln!(out, "node,harmonic,total_distance,mean_distance")?;
    for ((id, sums), size) in graph.ids.iter().zip(sums).zip(&graph.component_size) {
        let mean = sums.distances / (size - 1).max(1) as f64;
        writeln!(out, "{id},{:.6},{:.1},{mean:.6}", sums.inverses, sums.distances)?;
    }
    out.flush()
}

fn run() -> Result<(), String> {
    let arguments = Arguments::parse(std::env::args().skip(1))?;
    let graph = load(&arguments.graph, arguments.directed)?;
    match arguments.directed {
        true => eprintln!("{} nodes, {} links", graph.n_nodes(), graph.targets.len()),
        false => eprintln!("{} nodes, {} edges", graph.n_nodes(), graph.targets.len() / 2),
    }
    let seeds: Vec<u64> = (0..arguments.runs).collect();
    let started = Instant::now();
    let estimate = if arguments.cpu { on_cpu } else { on_gpu };
    let sums = estimate(&graph, arguments.precision, &seeds)?;
    eprintln!("estimated in {:.2} s", started.elapsed().as_secs_f64());
    write(&arguments.out, &graph, &sums).map_err(|e| format!("can't write {}: {e}", arguments.out))
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Arguments, String> {
        Arguments::parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn options_go_anywhere() {
        let arguments = parse("--cpu a.txt --precision 8 b.csv --directed --runs 4").unwrap();
        assert_eq!((arguments.graph.as_str(), arguments.out.as_str()), ("a.txt", "b.csv"));
        assert_eq!((arguments.precision, arguments.runs), (8, 4));
        assert!(arguments.cpu && arguments.directed);
    }

    #[test]
    fn mistakes_are_explained() {
        for (line, expected) in [
            ("a.txt", "Usage"),
            ("a b c", "Usage"),
            ("a b --gpu", "--gpu"),
            ("a b --precision 13", "4 to 12"),
            ("a b --runs 0", "from 1"),
        ] {
            assert!(parse(line).err().unwrap().contains(expected), "{line}");
        }
    }
}
