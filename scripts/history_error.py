"""Counting from a sketch's history (Cohen's HIP) when items arrive in batches, as in HyperBall.

Given a counter before and after a batch, the batch's size is estimated by maximum likelihood.
Theory: if a batch takes the count from b to c, the estimate's variance is c (c - b) s^2, against
(c^2 - b^2) s^2 for the difference of two ordinary counts. Batches are uncorrelated, so the
running total's error is a random walk, with those variances as its clock. Knowing the final
total, it can be pinned at the end like any other.

Usage: uv run --with numpy python scripts/history_error.py
"""
import numpy as np

P, TRIALS, N = 8, 3000, 1_000_000
M = 1 << P
ALPHA = 0.7213 / (1 + 1.079 / M)


def ranks_of(rng, members):
    """Ranks of the registers after this many new items: the largest of Poisson(members / M)."""
    with np.errstate(divide="ignore"):
        return np.maximum(np.ceil(np.log2(members / M) - np.log2(-np.log(rng.random((TRIALS, M))))), 0)


def count(ranks):
    return ALPHA * M * M / np.exp2(-ranks).sum(1)


def batch_size(before, after):
    """Maximum likelihood, by bisection on the log of the size."""
    same, exposure = before == after, np.exp2(-after)
    fixed = (exposure * same).sum(1)
    low, high = np.full(TRIALS, 1.0), np.full(TRIALS, 1e8)
    for _ in range(35):
        middle = np.sqrt(low * high)
        x = middle[:, None] / M * exposure
        slope = (np.where(same, 0, exposure * (1 / -np.expm1(-x) - 2))).sum(1) - fixed
        low, high = np.where(slope > 0, middle, low), np.where(slope > 0, high, middle)
    return np.where(same.all(1), 0, np.sqrt(low * high))


def main():
    rng = np.random.default_rng(1)
    s2 = 1.04**2 / M
    print("growth a step | error left at the end and halfway, against ordinary counts there (theory)")
    for growth in (1.03, 1.2, 2, 10):
        start = 20_000
        sizes = [start]
        while sizes[-1] < N:
            sizes.append(min(N, max(sizes[-1] + 1, round(sizes[-1] * growth))))
        sizes = np.array(sizes, float)
        ranks = ranks_of(rng, start)
        total, totals, plain = np.full(TRIALS, sizes[0]), [], []
        for ring in np.diff(sizes):
            after = np.maximum(ranks, ranks_of(rng, ring))
            total = total + batch_size(ranks, after)
            ranks = after
            totals.append(total)
            plain.append(count(ranks))
        totals, plain, ends = np.array(totals), np.array(plain), sizes[1:]
        clock = np.cumsum(ends * np.diff(sizes))
        half = np.argmin(abs(ends - N / 2)) if growth < 10 else len(ends) - 2
        pinned = totals - (clock / clock[-1])[:, None] * (totals[-1] - N)
        ordinary = np.sqrt(s2) * ends
        error = lambda x, i: np.sqrt(np.mean((x[i] - ends[i])**2)) / ordinary[i]
        theory = np.sqrt(clock) / ends
        left = np.sqrt(clock[half] * (1 - clock[half] / clock[-1])) / ends[half]
        mine = np.sqrt(1 - (ends[half] / N)**2)
        print(f"{growth:5} ({len(ends):3} steps) | history, end {error(totals, -1):.2f} ({theory[-1]:.2f})  "
              f"at {ends[half] / N:.0%}: history {error(totals, half):.2f} ({theory[half]:.2f}), "
              f"history pinned {error(pinned, half):.2f} ({left:.2f}), ordinary corrected ({mine:.2f})")


if __name__ == "__main__":
    main()
