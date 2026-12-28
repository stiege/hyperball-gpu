"""The errors of the best counts of nested sets, small and large, by simulation.

Theory: for sets A inside B, with a and b members shared among M registers by a hash,
Cov(a', b') = Var(a') = V(a), where V(c) = M / I(c / M) - c, and I(r) is the Fisher information
in one register about how many items, r on average, it sees. V tends to s^2 c^2 for large c.

Usage: uv run --with numpy python scripts/clock.py
"""
import numpy as np

M, TRIALS, TOP = 256, 150_000, 40
RANKS = np.arange(TOP + 1)
EXPOSURE = 2.0**-RANKS


def ranks_given(items):
    """The chance of each rank for a register that sees Poisson(items), and its derivative."""
    above, below = np.exp(-items * EXPOSURE), np.where(RANKS == 0, 0, np.exp(-2 * items * EXPOSURE))
    return above - below, 2 * EXPOSURE * below - EXPOSURE * above


def information(items):
    chance, slope = ranks_given(items)
    possible = chance > 1e-300
    return (slope[possible] ** 2 / chance[possible]).sum()


def variance(count):
    return M / information(count / M) - count


def best(registers, count):
    """The maximum likelihood estimate, to first order."""
    chance, slope = ranks_given(count / M)
    return count + (slope / np.maximum(chance, 1e-300))[registers].sum(1) / information(count / M)


def filled(rng, members):
    """Registers after hashing exactly this many items, many times over."""
    seen = rng.multinomial(members, np.full(M, 1 / M), TRIALS)
    with np.errstate(divide="ignore"):
        rank = np.ceil(-np.log2(-np.expm1(np.log(rng.random(seen.shape)) / np.maximum(seen, 1))))
    return np.where(seen == 0, 0, np.clip(rank, 1, TOP)).astype(int)


def bias(rng, trials=200_000, registers=64):
    """How far too high the likelihood estimate is for large sets, times the registers."""
    items = 2 ** (14 + rng.random(trials))  # over an octave, as HyperLogLog's errors ripple with it
    ranks = np.clip(np.ceil(np.log2(items[:, None] / rng.exponential(size=(trials, registers)))), 1, 49)
    r = 2.0**-ranks
    low, high = items / 8, items * 8
    for _ in range(40):
        middle = np.sqrt(low * high)
        rising = (r / np.expm1(np.minimum(middle[:, None] * r, 700))).sum(1) > r.sum(1)
        low, high = np.where(rising, middle, low), np.where(rising, high, middle)
    return registers * (low / items - 1).mean()


def main():
    rng = np.random.default_rng(0)
    square = 1 / information(1e4) / 1e8 / M  # s^2
    print("a / M  b / a  Var(a') / V(a)  Cov(a', b') / V(a)  noise in that  V(a) / (s^2 a^2)")
    for load in (0.25, 1, 3, 10, 100):
        for ratio in (2, 10):
            a, b = int(load * M), int(load * M) * ratio
            inside = filled(rng, a)
            errors = best(inside, a) - a, best(np.maximum(inside, filled(rng, b - a)), b) - b
            (var, cov), _ = np.cov(*errors) / variance(a)
            noise = (variance(b) / variance(a) / TRIALS) ** 0.5
            print(f"{load:5}  {ratio:5}  {var:14.3f}  {cov:18.3f}  {noise:13.3f}  {variance(a) / square / a**2:16.3f}")
    print(f"\nbias of the likelihood estimate x registers: {bias(rng):.2f}")


if __name__ == "__main__":
    main()
