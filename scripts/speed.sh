#!/bin/sh
# Every graph and precision on the GPU, with and without skipping, or WebGraph on the CPU.
# Usage: scripts/speed.sh gpu|cpu > results/speed-gpu.txt
set -u
quiet="python3 scripts/quiet.py"
for graph in web-Google cit-Patents wiki-topcats soc-LiveJournal1 com-orkut roadNet-CA; do
    for precision in 6 8 10; do
        file=data/graphs/$graph.graph
        if [ "$1" = gpu ]; then
            for skip in 1 0; do $quiet target/release/examples/measure $file $precision skip=$skip repeats=3; done
        else
            $quiet baseline/target/release/baseline $file $precision 2
        fi
    done
done
