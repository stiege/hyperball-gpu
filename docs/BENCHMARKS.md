# Benchmarks

Six graphs from [SNAP](https://snap.stanford.edu/data/), taken as undirected, on
one laptop: an Intel i7-12700H (20 threads), 32 GB of memory and an NVIDIA RTX
3080 Ti Laptop GPU with 16 GB.

## Accuracy

The average relative error in harmonic centrality, in %, for 500 random nodes of
the largest component, against exact searches. Averages are over 100 hashes, or 20
for roadNet-CA. *Scaled* multiplies every count by what makes the last one right.

| Graph | Precision | HyperBall | Scaled | Corrected |
| --- | ---: | ---: | ---: | ---: |
| web-Google | 6 | 8.45 | 1.84 | **1.49** |
| web-Google | 8 | 5.09 | 0.98 | **0.75** |
| web-Google | 10 | 1.96 | 0.49 | **0.40** |
| cit-Patents | 6 | 9.22 | 1.20 | **0.97** |
| cit-Patents | 8 | 3.93 | 0.57 | **0.48** |
| cit-Patents | 10 | 2.64 | 0.32 | **0.24** |
| wiki-topcats | 6 | 8.90 | 1.39 | **1.24** |
| wiki-topcats | 8 | 4.75 | 0.70 | **0.61** |
| wiki-topcats | 10 | 2.27 | 0.38 | **0.32** |
| LiveJournal | 6 | 10.29 | 1.54 | **1.21** |
| LiveJournal | 8 | 4.02 | 0.69 | **0.58** |
| LiveJournal | 10 | 2.59 | 0.33 | **0.30** |
| Orkut | 6 | 9.04 | 1.65 | **1.37** |
| Orkut | 8 | 4.18 | 0.79 | **0.69** |
| Orkut | 10 | 2.51 | 0.38 | **0.31** |
| roadNet-CA | 6 | 6.33 | 4.03 | **3.06** |
| roadNet-CA | 8 | 3.91 | 2.69 | **1.62** |
| roadNet-CA | 10 | 1.78 | 1.12 | **0.70** |

## Directed graphs

The same for three web graphs with their links kept one-way, for 500 random nodes of
those that the core reaches, over 100 hashes. Distances are to each node, from those that
reach it.

| Graph | Precision | HyperBall | Scaled | Corrected |
| --- | ---: | ---: | ---: | ---: |
| web-Google | 6 | 8.33 | 1.40 | **1.11** |
| web-Google | 8 | 4.39 | 0.79 | **0.59** |
| web-Google | 10 | 2.05 | 0.42 | **0.33** |
| web-Stanford | 6 | 9.82 | 2.49 | **1.91** |
| web-Stanford | 8 | 5.13 | 1.24 | **0.96** |
| web-Stanford | 10 | 2.07 | 0.54 | **0.46** |
| web-NotreDame | 6 | 9.90 | 1.92 | **1.60** |
| web-NotreDame | 8 | 4.20 | 0.99 | **0.82** |
| web-NotreDame | 10 | 2.25 | 0.48 | **0.36** |

`scripts/directed.sh` makes these, from graphs saved with
`convert data/raw/NAME.txt.gz data/graphs/NAME-directed.graph directed`.

### Common Crawl

[Common Crawl](https://commoncrawl.org/web-graphs) publishes harmonic centralities for its
graphs of the web, computed with WebGraph's HyperBall. The one for October to December
2026 has 126 million domains and 1.5 billion links. We averaged 256 runs at precision 6
on one NVIDIA L40S. That took 51 minutes and 32 GB of its memory. Errors are against exact
searches for 195 domains:

| | Mean error, % | Worst, % |
| --- | ---: | ---: |
| Published | 2.15 | 2.45 |
| HyperBall, 256 runs | 0.87 | 1.01 |
| Corrected, 256 runs | **0.053** | **0.22** |

The published error is nearly the same for every domain, so the order hardly differs.
Ours used four times as many registers in all. `examples/webgraph.rs` makes these, and
`results/commoncrawl-sample.csv` has the scores compared.

## Against counting from history

The average relative error in harmonic centrality, in %, for 100 nodes at
precision 8 (256 bytes a counter), over 8 to 60 hashes.
[Cohen's method](METHOD.md#counting-from-history) is *history*, here in batches of
a step. On the right are her full all-distances sketches, with k = 64, which also
keep a sample of nodes and their distances.

| Graph | HyperBall | History | Corrected | History, corrected | Full sketch, history | Full sketch, corrected | Full sketch, bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| web-Google | 5.13 | 4.47 | 0.71 | **0.61** | 5.84 | 1.06 | 3351 |
| cit-Patents | 3.74 | 3.48 | 0.49 | **0.40** | 7.91 | 0.64 | 3836 |
| wiki-topcats | 5.24 | 4.77 | 0.60 | **0.56** | 5.94 | 0.84 | 3589 |
| LiveJournal | 3.25 | 3.41 | 0.56 | **0.48** | 5.44 | 0.69 | 3902 |
| Orkut | 3.79 | 3.79 | 0.61 | **0.54** | 6.71 | 0.83 | 3763 |
| roadNet-CA | 3.42 | 3.42 | 1.47 | **1.23** | 3.83 | 2.07 | 3627 |

`scripts/history.sh` makes these, and `scripts/history_error.py` tests the theory
by simulation.

## Other estimates and the exact clock

Would the correction gain from better counts, or from
[the exact clock](METHOD.md#why-a-random-walk)? These are changes to its error, in % of
that error, averaged over the six graphs and precisions 6, 8 and 10. Every version had
the same counters, for 200 nodes and 20 to 100 hashes.

| Change | Harmonic centrality | Total distance |
| --- | ---: | ---: |
| The exact clock | 0.0 | 0.0 |
| [Ertl's estimate](https://arxiv.org/abs/1702.01284) | +0.4 | +0.1 |
| Maximum likelihood, the best estimate there is | −1.5 | −2.0 |

So it stays as it is: maximum likelihood takes an iterative solution for every count.
`scripts/estimators.sh` makes the results and `scripts/estimators.py` the tables.
`scripts/clock.py` tests the clock by simulation.

## Speed

Seconds to estimate the harmonic centrality and total distance of every node.
*All* visits every node at every step; *skip*, the default, leaves out what can't
have changed.

| Graph | Precision | WebGraph (CPU) | GPU, all | GPU, skip | Times faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| web-Google | 6 | 0.45 | 0.10 | 0.08 | 5.5 |
| web-Google | 8 | 1.42 | 0.15 | 0.09 | 16.4 |
| web-Google | 10 | 4.71 | 0.51 | 0.31 | 15.1 |
| cit-Patents | 6 | 2.82 | 0.39 | 0.30 | 9.4 |
| cit-Patents | 8 | 6.64 | 0.60 | 0.39 | 17.0 |
| cit-Patents | 10 | 24.06 | 2.06 | 1.21 | 19.9 |
| wiki-topcats | 6 | 0.63 | 0.12 | 0.09 | 7.3 |
| wiki-topcats | 8 | 1.90 | 0.22 | 0.14 | 13.7 |
| wiki-topcats | 10 | 8.57 | 1.07 | 0.63 | 13.6 |
| LiveJournal | 6 | 2.63 | 0.49 | 0.34 | 7.6 |
| LiveJournal | 8 | 7.19 | 0.93 | 0.58 | 12.4 |
| LiveJournal | 10 | 27.39 | 3.48 | 2.18 | 12.6 |
| Orkut | 6 | 6.45 | 0.54 | 0.39 | 16.3 |
| Orkut | 8 | 17.68 | 1.10 | 0.85 | 20.9 |
| Orkut | 10 | 62.34 | 5.04 | 3.67 | 17.0 |
| roadNet-CA | 6 | 12.03 | 3.36 | 2.72 | 4.4 |
| roadNet-CA | 8 | 40.36 | 6.37 | 5.15 | 7.8 |
| roadNet-CA | 10 | 196.21\* | 17.94 | 11.88 | 16.5 |

\* One run, while other programs used about 3.5 of the 20 threads.

WebGraph 0.7.1 had the graph as plain arrays in memory, byte-sized registers, the
graph as its own transpose so that it could skip unchanged nodes, and a build for
this processor. Times are the best of two for WebGraph and of up to three for the
GPU. They include filling the counters, but not loading the graph; copying it to
the GPU takes 0.1 to 0.3 s.

The correction isn't tied to the GPU, and would help a CPU implementation as much.

## Run them yourself

```sh
mkdir -p data/raw data/graphs     # then put SNAP's files in data/raw
cargo build --release --examples
for graph in data/raw/*.txt.gz; do
    name=$(basename $graph .txt.gz)
    target/release/examples/convert $graph data/graphs/${name%.ungraph}.graph
done
scripts/accuracy.sh > results/accuracy.csv
scripts/speed.sh gpu > results/speed-gpu.txt
(cd baseline && RUSTFLAGS="-C target-cpu=native" cargo build --release)
scripts/speed.sh cpu > results/speed-cpu.txt
uv run --with pandas,matplotlib,numpy python scripts/figures.py
```

`scripts/quiet.py`, which `speed.sh` uses, notes how much of the processor
everything else took, and tries again if it was too much. To check WebGraph's own
accuracy, `baseline/target/release/errors` gives each node a weight of 1: without
weights, version 0.7.1 hashes the nodes' numbers whatever the seed, so repeating a
run repeats the estimates.

`scripts/nested_error.py` tests the theory by simulation.
