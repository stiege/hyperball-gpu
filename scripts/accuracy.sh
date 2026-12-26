#!/bin/sh
# The errors in the paper's table. Usage: scripts/accuracy.sh > results/accuracy.csv
for graph in web-Google cit-Patents wiki-topcats soc-LiveJournal1 com-orkut; do
    target/release/examples/accuracy data/graphs/$graph.graph 6,8,10 nodes=500 seeds=100
done
target/release/examples/accuracy data/graphs/roadNet-CA.graph 6,8,10 nodes=500 seeds=20  # 850 steps a run
