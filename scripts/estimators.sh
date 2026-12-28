#!/bin/sh
# Other estimates and the exact clock. Usage: scripts/estimators.sh > results/estimators.csv
echo graph,precision,seed,estimate,clock,harmonic_error,distance_error
while read graph seeds; do
    target/release/examples/estimators data/graphs/$graph.graph $seeds 200
done <<END
web-Google 100
cit-Patents 100
wiki-topcats 100
soc-LiveJournal1 60
com-orkut 60
roadNet-CA 20
END
