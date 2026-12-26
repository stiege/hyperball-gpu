"""The charts in docs/images, from results/ and one simulation.

Usage: uv run --with pandas,matplotlib,numpy python scripts/figures.py [FOLDER [pdf]]
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
GRAPHS = {"web-Google": "web-Google", "cit-Patents": "cit-Patents", "wiki-topcats": "wiki-topcats",
          "soc-LiveJournal1": "LiveJournal", "com-orkut": "Orkut", "roadNet-CA": "roadNet-CA"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOURS = {"plain": "#8c8c8c", "scaled": "#f47230", "both": "#257de0"}
NAMES = {"plain": "HyperBall", "scaled": "Scaled", "both": "Corrected"}
STYLE = {"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
         "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.axisbelow": True, "svg.fonttype": "none"}


def accuracy():
    """Mean errors by graph, precision and estimate."""
    rows = pd.read_csv(RESULTS / "accuracy.csv")
    rows = rows[rows.graph != "graph"]
    number = [c for c in rows.columns if c not in ("graph", "estimate")]
    rows[number] = rows[number].astype(float)
    return rows.groupby(["graph", "precision", "estimate"], sort=False)[number[2:]].mean()


def speed():
    """{(graph, precision): seconds and steps, for "cpu", and the GPU's "skip" and "all"}."""
    times = {}
    for name in ("speed-gpu.txt", "speed-cpu.txt"):
        for line in open(RESULTS / name):
            found = re.search(r"graphs/(\S+)\.graph p=(\d+).* seconds=([\d.]+) steps=(\d+)", line)
            kind = "cpu" if "hll8" in line else "skip" if "skip=true" in line else "all"
            run = times.setdefault((found[1], int(found[2])), {})
            run[kind], run[kind + "_steps"] = float(found[3]), int(found[4])
    return times


def simulated_counts(sizes, runs, precision=8, seed=3):
    """HyperLogLog counts of nested sets of these sizes, a row for each hash."""
    m, rng = 1 << precision, np.random.default_rng(seed)
    ranks, counts = np.zeros((runs, m)), []
    for ring in np.diff(sizes, prepend=0):
        # The largest rank of Poisson(ring / m) items in each register
        new = np.ceil(np.log2(ring / m) - np.log2(-np.log(rng.random((runs, m)))))
        ranks = np.maximum(ranks, new)
        counts.append(0.7213 / (1 + 1.079 / m) * m * m / np.exp2(-ranks).sum(1))
    return np.array(counts).T


def walks():
    """The error of one node's count as its ball grows, for a number of hashes."""
    n, runs = 1_000_000, 40
    sizes = np.linspace(0.01, 1, 60) * n
    counts = simulated_counts(sizes, runs)
    errors = counts - sizes
    first, last = counts[:, :1], counts[:, -1:]
    along = (counts**2 - first**2) / (last**2 - first**2)
    corrected = errors - errors[:, :1] - along * (errors[:, -1:] - errors[:, :1])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    titles = ("As counted: a random walk", "Corrected: pinned at both ends")
    for ax, values, title, colour in zip(axes, (errors, corrected), titles, (COLOURS["plain"], COLOURS["both"])):
        ax.plot(sizes / n, 100 * values.T / n, color=colour, lw=0.8, alpha=0.55)
        ax.set(title=title, xlabel="Share of the component in the ball", xlim=(0, 1.01))
        ax.grid(axis="y", color=GRID, lw=0.7)
    axes[0].set_ylabel("Error, % of the component")
    fig.text(0.995, 0.01, "Simulated: 40 hashes, 256 registers", ha="right", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return fig


def balls():
    """Error in a ball's size against its share of the component: measured, and in theory."""
    rows = pd.read_csv(RESULTS / "balls-web-Google.csv")
    rows = rows[(rows.share > 1e-3) & (rows.share < 0.995)]
    share, deviation = np.linspace(0.001, 0.999, 400), 1.04 / np.sqrt(256)
    theory = {"plain": np.ones_like(share), "scaled": np.sqrt(2 * (1 - share)), "both": np.sqrt(1 - share**2)}
    found = rows.groupby(pd.cut(rows.share, np.linspace(0, 1, 13)), observed=True)
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for name, colour in COLOURS.items():
        ax.plot(share, 100 * deviation * theory[name], color=colour, lw=1.6)
        ax.plot(found.share.mean(), 100 * np.sqrt(found[name].mean()), "o", ms=6, color=colour, mec="white", mew=1,
                label=NAMES[name])
    ax.set(xlabel="Share of the component in the ball", ylabel="Root mean square error, %", ylim=(0, 10.4), xlim=(0, 1))
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.legend(frameon=False, fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), handletextpad=0.2)
    fig.tight_layout()
    return fig


def bars(ax, values, colour, place=(0, 0.5), label=None):
    offset, height = place
    at = np.arange(len(values)) + offset
    ax.barh(at, values, height=height, color=colour, label=label)
    for y, value in zip(at, values):
        ax.annotate(f"{value:.2f}" if value < 10 else f"{value:.0f}", (value, y), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=MUTED)


def comparison():
    """Error and speed at precision 10 for every graph."""
    means, times, precision = accuracy(), speed(), 10
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    for name, offset in (("plain", -0.19), ("both", 0.19)):
        errors = [100 * means.loc[(graph, precision, name)].harmonic_error for graph in GRAPHS]
        bars(left, errors, COLOURS[name], (offset, 0.34), NAMES[name])
    left.set(title="Average error in harmonic centrality, %", yticks=range(len(GRAPHS)), yticklabels=GRAPHS.values())
    left.set_xlim(0, 3.1)
    left.legend(frameon=False, fontsize=8, loc="lower right")
    left.invert_yaxis()
    faster = [times[graph, precision]["cpu"] / times[graph, precision]["skip"] for graph in GRAPHS]
    bars(right, faster, COLOURS["both"])
    right.set(title="Times faster than WebGraph on 20 threads", xlim=(0, 23))
    for ax in (left, right):
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])
    left.tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    return fig


def main(folder="docs/images", kind="png"):
    plt.rcParams.update(STYLE)
    for chart in (walks, balls, comparison):
        chart().savefig(Path(folder) / f"{chart.__name__}.{kind}", dpi=200, facecolor="white")


if __name__ == "__main__":
    main(*sys.argv[1:])
