//! Read an edge list and save it in this crate's format, which loads faster:
//! convert EDGES.txt.gz OUT.graph
use hyperball_gpu::graph::Graph;
use std::path::Path;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let graph = Graph::from_edge_list(Path::new(&args[0]))?;
    let largest = graph.component_size.iter().max().unwrap_or(&0);
    let most = (0..graph.n_nodes()).map(|node| graph.degree(node)).max().unwrap_or(0);
    println!(
        "{} nodes {} arcs {} largest-component {largest} max-degree {most}",
        args[1],
        graph.n_nodes(),
        graph.targets.len()
    );
    graph.save(Path::new(&args[1]))
}
