# hyperball-gpu

How central is every node of a large graph? This estimates the closeness and
harmonic centrality of all of them at once, on an NVIDIA GPU, with
[HyperBall](https://arxiv.org/abs/1308.2144) (Boldi and Vigna, 2013) and a
correction that removes most of its error.

![Average error and speed on six graphs](docs/images/comparison.png)

*At the default precision, against exact answers for 500 nodes of each graph, and
against [WebGraph](https://github.com/vigna/webgraph-rs), the reference
implementation, on the same laptop. [Details](docs/BENCHMARKS.md).*

- **Fast.** Orkut, with 3 million people and 117 million friendships, takes 3.7
  seconds on a laptop's GPU.
- **Accurate.** HyperBall's error is mostly one error, shared by every node.
  It can be worked out and taken away, in undirected graphs and in directed ones like
  the web: [how the correction works](docs/METHOD.md).
- **Checked.** The GPU gives the same answers as a simple CPU version, and both
  are tested against exact searches.

## Use

You need [Rust](https://rustup.rs) 1.82 or later, and for the GPU, the
[CUDA toolkit](https://developer.nvidia.com/cuda-downloads) (for `nvcc`) and an
NVIDIA card from the RTX 20 series or later.

```sh
cargo install hyperball-gpu
curl -O https://snap.stanford.edu/data/web-Google.txt.gz
hyperball-gpu web-Google.txt.gz centrality.csv
```

```
875713 nodes, 4322051 edges
estimated in 0.53 s
```

The input is an edge list: two node numbers a line, gzipped or not, with
directions ignored. The output has a line for each node:

| Column | Meaning |
|---|---|
| `node` | Its number in the edge list |
| `harmonic` | Harmonic centrality: the sum of 1 / distance to every node it can reach |
| `total_distance` | The sum of the distances. Closeness centrality is 1 / this |
| `mean_distance` | The same, divided by how many nodes it can reach |

`--precision P` trades accuracy for memory and time. Counters take 2<sup>P</sup>
bytes a node, twice over, so a 16 GB card holds about 7 million nodes at the
default of 10, and 100 million at 6, less what the graph needs.

`--runs N` averages N runs, which is about as accurate as one with N times the bytes, in
the memory of one.

`--directed` takes each line as a link from the first node to the second. Distances are
then measured along links *to* each node, from those that can reach it, which is what
makes a web page important. There's no `mean_distance`, since how many nodes reach each
one isn't known exactly.

These two aren't in version 0.1.0 on crates.io. Until the next release, install with
`cargo install --git https://github.com/stiege/hyperball-gpu`.

Without an NVIDIA GPU, build with `--no-default-features` and run with `--cpu`.
It gives the same answers, slowly: it's there to check the GPU, and for small
graphs. [WebGraph](https://github.com/vigna/webgraph-rs) is much faster on a CPU.

### From Rust

```rust
use hyperball_gpu::cuda::{Gpu, Options};
use hyperball_gpu::{graph::Graph, measures::corrected};

let graph = Graph::from_edges(4, &[(0, 1), (1, 2), (2, 3)]);
let options = Options { precision: 10, seed: 0, max_steps: usize::MAX, skip_unchanged: true };
let run = Gpu::new(&graph)?.run(&options)?;
let centralities = corrected(&graph, &run.totals); // distances and inverses, for each node
```

Or take a step at a time, to see the counts after each or to choose when to stop:

```rust
let gpu = Gpu::new(&graph)?;
let mut run = gpu.start(&options)?;
while let Some(step) = run.step()? {
    let totals = run.totals()?; // totals[node].last: how many nodes are within this many steps
}
```

For a directed graph, or to average runs, use `Graph::from_links` and
[`measures::centralities`](https://github.com/stiege/hyperball-gpu/blob/main/src/measures.rs).

`totals` copies 64 bytes a node from the GPU, so leave it out of steps where you
don't need it. The correction is only right once `step` has found nothing new.

## Limits

- The graph and the counters have to fit in the GPU's memory.
- In a directed graph, only nodes that can be reached from its core get the full
  correction. In web graphs that's most of them.
- It has been run on two GPUs, an RTX 3080 Ti Laptop and an L40S.

## Development

```sh
cargo test --release                        # with a GPU
cargo test --release --no-default-features  # without
```

GitHub runs the second. It has no GPUs, so run the first before changing
`src/cuda.rs` or `src/kernels/`.

| Where | What |
|---|---|
| `src/kernels/hyperball.cu`, `src/cuda.rs` | HyperBall on the GPU |
| `src/cpu.rs` | The same on the CPU, as simply as possible |
| `src/measures.rs` | The centralities, and the correction |
| `src/bin/` | The command |
| `examples/`, `scripts/` | The tools behind the [benchmarks](docs/BENCHMARKS.md) |
| `baseline/` | WebGraph's HyperBall, timed on the same graphs |
| `proofs/` | A proof in Lean of [why the correction works](docs/METHOD.md#why-a-random-walk). Check it with `lake env lean` in a project with Mathlib 4.37.1 |

A paper on the method is in preparation.

## Licence

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), whichever you prefer. The
HyperLogLog++ bias tables are [clarkduvall's](NOTICE.md), under MIT.
