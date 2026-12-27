#!/bin/sh
# The comparison with counting from history. Usage: scripts/history.sh > results/history.csv
while read graph seeds; do
    target/release/examples/history data/graphs/$graph.graph 8 $seeds 100
done <<END
web-Google 60
cit-Patents 30
wiki-topcats 40
soc-LiveJournal1 20
com-orkut 15
roadNet-CA 8
END
