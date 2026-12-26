"""How the errors of HyperLogLog counts of nested sets are related.

Theory: for sets A inside B with a and b members, counted with the same hash,
Cov(a', b') = a^2 s^2, where s is the relative standard error. The errors are then those
of a Brownian motion at "time" a^2. Counts are made by drawing the registers of each
ring (B minus A) independently and joining them, which is what hashing does.

Usage: uv run --with numpy python scripts/nested_error.py
"""
import numpy as np

P, TRIALS = 10, 20_000
M = 1 << P
SIZES = np.array([1_000, 10_000, 50_000, 100_000, 200_000, 400_000, 700_000, 1_000_000])  # nested
ALPHA = 0.7213 / (1 + 1.079 / M)


def registers(rng, members, trials):
    """Ranks after hashing this many new members: the largest of Poisson(members / M) geometrics."""
    u = rng.random((trials, M))
    # P(max <= k) = exp(-lam 2^-k), so k = -log2(-ln u / lam), rounded up
    with np.errstate(divide="ignore"):
        return np.maximum(np.ceil(np.log2(members / M) - np.log2(-np.log(u))), 0)


def estimate(ranks):
    """HyperLogLog with linear counting for small sets (bias in between is below 1% at these sizes)."""
    raw = ALPHA * M * M / np.exp2(-ranks).sum(1)
    zeros = (ranks == 0).sum(1)
    linear = M * np.log(M / np.maximum(zeros, 0.5))
    return np.where((zeros > 0) & (raw < 2.5 * M), linear, raw)


def main():
    rng = np.random.default_rng(1)
    counts = []
    for _ in range(TRIALS // 1000):
        ranks, row = np.zeros((1000, M)), []
        for ring in np.diff(SIZES, prepend=0):
            ranks = np.maximum(ranks, registers(rng, ring, 1000))
            row.append(estimate(ranks))
        counts.append(np.array(row).T)
    counts = np.concatenate(counts)
    covariance = np.cov(counts.T)
    s2 = np.diag(covariance) / SIZES**2
    print("relative standard error:", np.sqrt(s2).round(4), f"(1.04/sqrt(M) = {1.04 / np.sqrt(M):.4f})")
    print("\nCov(a', b') / (a^2 s^2), which should be 1; rows a, columns b")
    print(np.array([[covariance[i, j] / (SIZES[i]**2 * s2[-1]) if j >= i else np.nan
                     for j in range(len(SIZES))] for i in range(len(SIZES))]).round(2))
    n, error = float(SIZES[-1]), counts - SIZES
    print("\nstandard error left after correcting with what is known, as a share of the uncorrected")
    a, first = float(SIZES[1]), error[:, 1]
    for i in range(2, len(SIZES) - 1):
        t = float(SIZES[i])
        from_first = error[:, i] - first
        from_last = error[:, i] - (t / n)**2 * error[:, -1]
        scaled = counts[:, i] * n / counts[:, -1] - t
        bridge = error[:, i] - first - (t**2 - a**2) / (n**2 - a**2) * (error[:, -1] - first)
        predicted = np.sqrt((t**2 - a**2) * (n**2 - t**2) / (n**2 - a**2)) / t
        predicted_scaled = np.sqrt(2 * (1 - t / n))
        base = error[:, i].std()
        print(f"  {t:>9,.0f}: first {from_first.std() / base:.2f}  last {from_last.std() / base:.2f}  "
              f"both {bridge.std() / base:.2f} (theory {predicted:.2f})  "
              f"scaled {scaled.std() / base:.2f} (theory {predicted_scaled:.2f})")


if __name__ == "__main__":
    main()
