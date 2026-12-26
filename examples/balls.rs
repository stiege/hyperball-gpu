//! Errors in the size of a node's ball, by how much of the component it covers:
//! balls GRAPH PRECISION SEEDS [nodes=300]
//!
//! Prints a line for each node and step: the ball's share of the component, then the mean
//! square relative error over the seeds, as counted, scaled, and corrected at both ends.
use hyperball_gpu::cpu::run_watched;
use hyperball_gpu::exact::all_shells;
use hyperball_gpu::graph::Graph;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let graph = Graph::load(Path::new(&args[0])).expect("a graph from convert");
    let (precision, seeds) = (args[1].parse().expect("a precision"), args[2].parse::<u64>().expect("a number"));
    let nodes = args.get(3).map_or(300, |n| n.parse().expect("a number"));
    let largest = *graph.component_size.iter().max().expect("nodes");
    let inside: Vec<u32> =
        (0..graph.n_nodes() as u32).filter(|&v| graph.component_size[v as usize] == largest).collect();
    let sample: Vec<u32> = (0..nodes).map(|i| inside[i * 1_000_003 % inside.len()]).collect();
    let balls: Vec<Vec<f64>> = all_shells(&graph, &sample)
        .iter()
        .map(|shells| {
            shells
                .iter()
                .scan(0.0, |sum, &s| {
                    *sum += s as f64;
                    Some(*sum)
                })
                .collect()
        })
        .collect();
    let n = largest as f64;
    let mut squares: Vec<Vec<[f64; 3]>> = balls.iter().map(|b| vec![[0.0; 3]; b.len()]).collect();
    for seed in 1..=seeds {
        let mut counts: Vec<Vec<f64>> = sample.iter().map(|_| vec![1.0]).collect();
        run_watched(&graph, precision, seed, usize::MAX, |totals| {
            counts.iter_mut().zip(&sample).for_each(|(c, &v)| c.push(totals[v as usize].last));
        });
        for ((counts, exact), squares) in counts.iter().zip(&balls).zip(&mut squares) {
            let (first, last) = (counts[1], counts[counts.len() - 1]);
            let (start, end) = (first - exact[1], last - n);
            for t in 1..exact.len() {
                let count = counts[t.min(counts.len() - 1)];
                let along = (count * count - first * first) / (last * last - first * first);
                let both = count - start - along * (end - start);
                for (square, found) in squares[t].iter_mut().zip([count, count * n / last, both]) {
                    *square += (found / exact[t] - 1.0).powi(2) / seeds as f64;
                }
            }
        }
    }
    println!("step,share,plain,scaled,both");
    for (exact, squares) in balls.iter().zip(&squares) {
        for t in 1..exact.len() {
            println!("{t},{:.6},{:.4e},{:.4e},{:.4e}", exact[t] / n, squares[t][0], squares[t][1], squares[t][2]);
        }
    }
}
