# How the correction works

## HyperBall

A node's *ball* of radius *t* is everything within *t* steps of it. HyperBall
gives each node a small counter, a
[HyperLogLog](https://en.wikipedia.org/wiki/HyperLogLog), which estimates how
many different nodes it has been shown. Joining a node's counter with its
neighbours' gives its next ball, so a few passes over the graph give the size of
every ball of every node. How much a ball grows at each step says how many nodes
are at that distance, and the centralities follow.

With 1,024 registers a count is typically 3% off.

## The errors are related

You might hope that errors at different steps, and for different nodes, would
average out. They don't. Each ball contains the one before, and all the counters
use the same hash. If it happens to make one count too high, the next will be too
high as well.

For one node, the error is a **random walk** as its ball grows, and the walk's
clock is the square of the ball's size. That can be proved for a slightly
idealised counter, and real ones follow it closely.

![The error as a random walk, before and after correction](images/walks.png)

At the end, every node in a connected component has the same ball: the whole
component. So they all have the same error, and it dominates their centralities.
In four runs out of five, all 500 nodes that we sampled from a graph were wrong in
the same direction.

## Two points are known

In an undirected graph, two of the balls needn't be estimated:

- **The first** is the node and its neighbours: 1 + its degree.
- **The last** is its component, whose size a single search gives.

So the walk's position is known at both ends, and the best guess in between is the
straight line that joins them, in the walk's own time. Take that away, and what's
left is on the right above. With *ĉ* for a count and *e* for its error:

> corrected(t) = ĉ(t) − e(1) − (ĉ(t)² − ĉ(1)²) / (ĉ(T)² − ĉ(1)²) × (e(T) − e(1))

It costs nothing much: two more sums for each node, and no more passes.

## Does it work?

Here is the error in the size of 300 nodes' balls in Google's web graph, over 60
hashes. The dots are measured. The lines are what the theory predicts, with
nothing fitted.

![Measured errors against the theory](images/balls.png)

*Scaled* is the obvious alternative: multiply every count by whatever makes the
last one right. It's nearly as good for big balls, but makes small ones worse than
leaving them alone. The correction never does.

Most of a node's distance is to nodes that it reaches when its ball is already
large, so its centralities gain the most. The average error in harmonic
centrality falls by 5 to 11 times on web, citation and social graphs, and by 2 to
2.5 on a road network ([numbers](BENCHMARKS.md)).

## Counting from history

[Cohen (2015)](https://arxiv.org/abs/1306.3284) found another way to improve
estimates like these: add up what's new each time a counter changes, given what it
already held, instead of estimating from its latest state. Used alone in HyperBall
it helps little, because the shared error is still there. But its error is a random
walk too, so it can be pinned in the same way, and the two together are 7 to 18%
more accurate than the correction alone. It needs more work for every counter that
changes, so it isn't in the GPU version. [The comparison](BENCHMARKS.md#against-counting-from-history).

## What it's for

It doesn't change how nodes rank, because an error they all share never did. It
matters when you need the values: to compare graphs, or one graph over time.
