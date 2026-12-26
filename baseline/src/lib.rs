//! What the two programs share.
use hyperball_gpu::graph::Graph;
use webgraph::graphs::csr_graph::CsrGraph;

/// The graph as WebGraph's plain arrays, its fastest format.
pub fn to_webgraph(graph: &Graph) -> CsrGraph {
    let offsets: Box<[usize]> = graph.offsets.iter().map(|&o| o as usize).collect();
    let targets: Box<[usize]> = graph.targets.iter().map(|&t| t as usize).collect();
    // Safety: the offsets ascend and end at the number of targets.
    unsafe { CsrGraph::from_parts(offsets, targets) }
}
