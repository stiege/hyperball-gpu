"""Fill in the tables of docs/BENCHMARKS.md from results/.

Usage: uv run --with pandas,matplotlib,numpy python scripts/tables.py
"""
import re

import figures

PAGE = figures.RESULTS.parent / "docs" / "BENCHMARKS.md"


def table(heading, rows):
    return "\n".join(f"| {' | '.join(row)} |" for row in (heading, ["---", *["---:"] * (len(heading) - 1)], *rows))


def accuracy():
    means = figures.accuracy()
    for graph, name in figures.GRAPHS.items():
        for precision in (6, 8, 10):
            errors = [100 * means.loc[(graph, precision, e)].harmonic_error for e in figures.COLOURS]
            yield [name, str(precision), *(f"{e:.2f}" for e in errors[:-1]), f"**{errors[-1]:.2f}**"]


def speed():
    times = figures.speed()
    for graph, name in figures.GRAPHS.items():
        for precision in (6, 8, 10):
            t = times[graph, precision]
            busy = "\\*" if (graph, precision) == ("roadNet-CA", 10) else ""
            yield [name, str(precision), f"{t['cpu']:.2f}{busy}", f"{t['all']:.2f}", f"{t['skip']:.2f}",
                   f"{t['cpu'] / t['skip']:.1f}"]


def main():
    tables = [table(["Graph", "Precision", "HyperBall", "Scaled", "Corrected"], accuracy()),
              table(["Graph", "Precision", "WebGraph (CPU)", "GPU, all", "GPU, skip", "Times faster"], speed())]
    page = PAGE.read_text()
    for name, rows in zip(("ACCURACY", "SPEED"), tables):
        page = page.replace(f"@@{name}@@", rows)
    kept = iter(tables)
    page = re.sub(r"(?:^\|.*\n?)+", lambda _: next(kept) + "\n", page, flags=re.M)
    PAGE.write_text(page)


if __name__ == "__main__":
    main()
