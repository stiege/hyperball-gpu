//! Estimate the centrality of every node of a graph.

use hyperball_gpu::graph::Graph;
use hyperball_gpu::measures::{corrected, Totals};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const USAGE: &str = "\
Usage: hyperball-gpu GRAPH OUT.csv [--precision P] [--cpu]

GRAPH is an edge list (two node numbers a line, may be gzipped) or a file from `convert`.
Directions are ignored. OUT.csv gets a line for each node:

  node            its number in the edge list
  harmonic        harmonic centrality: the sum of 1 / distance to every node it can reach
  total_distance  the sum of the distances; 1 / this is closeness centrality
  mean_distance   the same, divided by how many nodes it can reach

  --precision P   from 4 to 12 (default 10). Counters take 2^P bytes a node, twice over, and the
                  error is about halved by adding 2
  --cpu           don't use the GPU";

struct Arguments {
    graph: String,
    out: String,
    precision: u8,
    cpu: bool,
}

impl Arguments {
    fn parse(mut words: impl Iterator<Item = String>) -> Result<Self, String> {
        let (mut files, mut precision, mut cpu) = (Vec::new(), 10, false);
        while let Some(word) = words.next() {
            match word.as_str() {
                "--cpu" => cpu = true,
                "--precision" => precision = precision_from(words.next())?,
                _ if word.starts_with('-') => return Err(format!("unknown option {word}\n\n{USAGE}")),
                _ => files.push(word),
            }
        }
        let [graph, out] = <[String; 2]>::try_from(files).map_err(|_| USAGE.to_string())?;
        Ok(Arguments { graph, out, precision, cpu })
    }
}

fn precision_from(word: Option<String>) -> Result<u8, String> {
    let precision = word.and_then(|word| word.parse().ok()).filter(|p| (4..=12).contains(p));
    precision.ok_or("--precision takes a number from 4 to 12".into())
}

#[cfg(feature = "cuda")]
fn on_gpu(graph: &Graph, precision: u8) -> Result<Vec<Totals>, String> {
    use hyperball_gpu::cuda::{Gpu, Options};
    let options = Options { precision, seed: 0, max_steps: usize::MAX, skip_unchanged: true };
    let run = Gpu::new(graph).and_then(|gpu| gpu.run(&options));
    run.map(|outcome| outcome.totals)
        .map_err(|e| format!("the GPU can't do this: {e}\nTry a lower --precision if it's short of memory, or --cpu"))
}

#[cfg(not(feature = "cuda"))]
fn on_gpu(_: &Graph, _: u8) -> Result<Vec<Totals>, String> {
    Err("this was built without the GPU: use --cpu".into())
}

fn load(path: &str) -> Result<Graph, String> {
    let read = if path.ends_with(".graph") { Graph::load } else { Graph::from_edge_list };
    read(Path::new(path)).map_err(|e| format!("can't read {path}: {e}"))
}

fn write(path: &str, graph: &Graph, totals: &[Totals]) -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    writeln!(out, "node,harmonic,total_distance,mean_distance")?;
    for ((id, sums), size) in graph.ids.iter().zip(corrected(graph, totals)).zip(&graph.component_size) {
        let mean = sums.distances / (size - 1).max(1) as f64;
        writeln!(out, "{id},{:.6},{:.1},{mean:.6}", sums.inverses, sums.distances)?;
    }
    out.flush()
}

fn run() -> Result<(), String> {
    let arguments = Arguments::parse(std::env::args().skip(1))?;
    let graph = load(&arguments.graph)?;
    eprintln!("{} nodes, {} edges", graph.n_nodes(), graph.targets.len() / 2);
    let started = Instant::now();
    let totals = if arguments.cpu {
        hyperball_gpu::cpu::run(&graph, arguments.precision, 0, usize::MAX).0
    } else {
        on_gpu(&graph, arguments.precision)?
    };
    eprintln!("estimated in {:.2} s", started.elapsed().as_secs_f64());
    write(&arguments.out, &graph, &totals).map_err(|e| format!("can't write {}: {e}", arguments.out))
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
        let arguments = parse("--cpu a.txt --precision 8 b.csv").unwrap();
        assert_eq!((arguments.graph.as_str(), arguments.out.as_str()), ("a.txt", "b.csv"));
        assert_eq!((arguments.precision, arguments.cpu), (8, true));
    }

    #[test]
    fn mistakes_are_explained() {
        for (line, expected) in
            [("a.txt", "Usage"), ("a b c", "Usage"), ("a b --gpu", "--gpu"), ("a b --precision 13", "4 to 12")]
        {
            assert!(parse(line).err().unwrap().contains(expected), "{line}");
        }
    }
}
