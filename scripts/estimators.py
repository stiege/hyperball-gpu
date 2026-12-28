"""What other estimates and the exact clock change, from results/estimators.csv.

Usage: uv run --with pandas python scripts/estimators.py
"""
import pandas as pd

NAMES = {"soc-LiveJournal1": "LiveJournal", "com-orkut": "Orkut"}


def change(errors, estimate, clock):
    """In %, from the method in use, for each graph and precision."""
    return 100 * (errors[estimate, clock] / errors["in use", "square"] - 1)


def main():
    results = pd.read_csv("results/estimators.csv").replace({"graph": NAMES})
    for measure in ("harmonic_error", "distance_error"):
        errors = results.groupby(["graph", "precision", "estimate", "clock"], sort=False)[measure].mean()
        errors = errors.unstack(["estimate", "clock"])
        table = pd.DataFrame({
            "in use, %": 100 * errors["in use", "square"],
            "exact clock": change(errors, "in use", "exact"),
            "Ertl": change(errors, "ertl", "square"),
            "likelihood": change(errors, "likelihood", "square"),
            "likelihood, exact clock": change(errors, "likelihood", "exact"),
        })
        print(f"\n{measure}: the error in use, and changes to it in %\n{table.round(3).to_string()}")
        print(f"means: {table.iloc[:, 1:].mean().round(2).to_dict()}")


if __name__ == "__main__":
    main()
