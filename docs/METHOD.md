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
clock is the square of the ball's size. That can be [proved](#why-a-random-walk), and
real counts follow it closely.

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

## Directed graphs

On the web, what matters is who links to a page, so its centrality is about the
distances *to* it from the pages that can reach it. The first step is still known: how
many pages link to it. The last isn't, because each page may be reached from a
different set.

But most of it is. Take a page *h* in the web's core, the largest part where every page
can reach every other. Whatever *h* reaches is also reached by everything that reaches
*h*. So one search from *h* against the links gives most of the last count, for every
page that *h* reaches. What's missing is the *strays*, which reach a page but not *h*. A
second run of HyperBall counts only those, and as there are few, the error in counting
them is small.

On three web graphs the average error in harmonic centrality falls by 4.5 to 7.5 times
([numbers](BENCHMARKS.md#directed-graphs)).

## Averaging runs, and a bias

Averaging several runs with small counters is about as good as one run with big ones,
and takes less memory. It does show up a small bias, though. The correction reads the
walk's clock from the counts, whose errors are related to the one it's removing. For a
ball that holds a share *x* of all that a node reaches, that leaves 2*s*²*x*(1 − *x*) of its
size on average, where *s* is the relative error of a count.

It's far less than the error of a single run, but averaging doesn't shrink it, so
`measures::centralities` subtracts it. On web-Google, 1,024 runs with 64 registers were
0.131% too high on average without that, and 0.002% with it.

## Counting from history

[Cohen (2015)](https://arxiv.org/abs/1306.3284) found another way to improve
estimates like these: add up what's new each time a counter changes, given what it
already held, instead of estimating from its latest state. Used alone in HyperBall
it helps little, because the shared error is still there. But its error is a random
walk too, so it can be pinned in the same way, and the two together are 7 to 18%
more accurate than the correction alone. It needs more work for every counter that
changes, so it isn't in the GPU version. [The comparison](BENCHMARKS.md#against-counting-from-history).

## Why a random walk?

Take a set *A* inside a set *B*. *B*'s counter is *A*'s, joined with that of the items
only *B* has. So it's *A*'s counter seen through noise, and says nothing about *A*'s
error that *A*'s own counter doesn't. For the best possible estimates, it follows that
the errors of the two counts have the whole variance of *A*'s in common:

> Cov(error of *A*, error of *B*) = Var(error of *A*)

which is how a random walk behaves. This holds for any counter that can be joined so
that counts add, not just HyperLogLog. The statistics is textbook; we haven't seen it
used for sketches. [`proofs/ErrorLaw.lean`](../proofs/ErrorLaw.lean) is a proof that a
computer has checked, for registers with finitely many values, HyperLogLog's
included. It covers the law itself, but not the step from it to estimates made from
many registers, which is approximate.

HyperLogLog's usual estimate isn't the best possible, but its standard error is
1.039/√m with *m* registers, against 1.037/√m for the best.

For sets not much larger than the number of registers, the clock isn't quite the
square. The exact one is known, and
[makes no difference](BENCHMARKS.md#other-estimates-and-the-exact-clock) to
centralities, which come almost entirely from larger balls.

## What it's for

It doesn't change how nodes rank, because an error they all share never did. It
matters when you need the values: to compare graphs, or one graph over time.
