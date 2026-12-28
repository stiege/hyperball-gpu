#!/bin/sh
# Errors on directed graphs. Usage: scripts/directed.sh > results/directed.csv
for graph in web-Google web-Stanford web-NotreDame; do
    target/release/examples/accuracy data/graphs/$graph-directed.graph 6,8,10 nodes=500 seeds=100
done
