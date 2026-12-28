//! HyperBall (Boldi and Vigna, 2013) on the GPU: closeness and harmonic centrality of every
//! node of a graph, estimated in as many passes over it as its diameter.
//!
//! Every node keeps a HyperLogLog counter of the nodes within t steps. Joining the neighbours'
//! counters gives the count for t + 1.
//!
//! ```
//! use hyperball_gpu::{cpu, graph::Graph, measures::corrected};
//!
//! // A path of four nodes
//! let graph = Graph::from_edges(4, &[(0, 1), (1, 2), (2, 3)]);
//! let (totals, _steps) = cpu::run(&graph, 10, 0, usize::MAX);
//! let centralities = corrected(&graph, &totals);
//! assert!((centralities[0].distances - 6.0).abs() < 0.1); // 1 + 2 + 3
//! assert!((centralities[1].inverses - 2.5).abs() < 0.1); // 1 + 1 + 1/2
//! ```
//!
//! For directed graphs, and to average several runs, see [`measures::centralities`].
//!
//! With the `cuda` feature, `cuda::Gpu` gives the same totals, much faster.

#![warn(missing_docs)]

mod bias;
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod exact;
pub mod graph;
#[doc(hidden)]
pub mod hll;
pub mod measures;
