"""How much of the finish time follows each transplanted part? Resample initializations."""
import sys
from pathlib import Path

import numpy as np

CAP = 24064
ARMS = ("adam", "input", "recurrent", "output")


def carried(X, Y, iX, iY):
    """Share per arm. The scoring future never touches the transplanted one, so shared data noise drops out."""
    d0, d1 = (Y - X).T
    num = ((iX - X[:, :1]) - (iY - Y[:, :1])) * d1[:, None] / 2
    return num, d0 * d1


def seeds(base, others):
    """Covariance of each new time with the mean of the two known ones, over the variance of one time."""
    c = np.c_[base, others].astype(float)
    def f(k):
        v = c[k] - c[k].mean(0)
        return np.r_[(v[:, 0] * v[:, 1]).mean(), (v[:, 2:] * v[:, :2].mean(1, keepdims=True)).mean(0)] / (v ** 2).mean(0).mean()
    return f


def table(names, f, n, g):
    est, draws = f(np.arange(n)), np.array([f(k) for k in g.integers(0, n, (10000, n))])
    for name, e, (lo, hi) in zip(names, est, np.percentile(draws, [2.5, 97.5], axis=0).T, strict=True):
        print(f"  {name:34s} {e:6.3f} [{lo:.3f}, {hi:.3f}]")
    return draws


def main(new, old):
    g = np.random.default_rng(5733000)
    Z = [np.load(new / f"twin-{j}.npz") for j in range(128)]
    X, Y, iX, iY = (np.stack([z[k] for z in Z]).astype(float) for k in ("X", "Y", "into_X", "into_Y"))
    num, den = carried(X, Y, iX, iY)
    d = Y - X
    print("# Twins at 2,048. Same initial weights, different early data")
    print(f"  difference between twins repeats across futures, r = {np.corrcoef(d.T)[0, 1]:.3f}, rms difference {np.sqrt(den.mean()):.0f} updates")
    print("  relative weight distance in/rec/out", np.mean([z["gap"] for z in Z], 0).round(3))
    print("Share of the twin's finish time that moves with the part")
    names = [*ARMS, "sum of the three matrices", "recurrent minus next best"]
    def f(k):
        s = num[k].sum(0) / den[k].sum()
        return np.r_[s, s[1:].sum(), s[2] - max(s[0], s[1], s[3])]
    table(names, f, 128, g)
    live = (np.c_[X, Y] < CAP).all(1)
    print(f"  all four parent futures finished, n={live.sum()}:", (num[live].sum(0) / den[live].sum()).round(3))
    parents = np.r_[X[:, 0], Y[:, 0]].mean()
    print("Mean delay of the chimera against its parents, updates")
    table(ARMS, lambda k: (iX[k].mean(0) + iY[k].mean(0)) / 2 - (X[k, 0] + Y[k, 0]).mean() / 2, 128, g)
    print(f"  parents finish at {parents:.0f} on average, misses {(np.c_[iX, iY] == CAP).mean():.3f}")

    fork = Path(old)
    a = np.stack([np.load(fork / f"fresh/fresh-{j}.npz")["clock"][0] for j in range(128)])
    F = np.stack([np.load(fork / f"forks/fork-{i}.npz")["clock"][0] for i in range(32, 64)])
    base = np.r_[a, F[:, 0], F[:, 1]].astype(float)
    S = [np.load(new / f"seed-{n}.npz") for n in range(192)]
    intact, align = (np.stack([np.load(new / f"{k}-{n}.npz")["clock"] for n in range(192)]) for k in ("intact", "align"))
    print("\n# Starting weights at 0. Share of all variance in finish time")
    q = seeds(base, np.c_[intact, np.stack([z["share"] for z in S]), np.stack([z["replace"] for z in S]), align])
    names = ["two published futures", "intact start, this pipeline", *(f"only {n} matrix shared" for n in ARMS[1:]), *(f"all but {n} shared" for n in ARMS[1:]), "units relabeled everywhere", "units relabeled in recurrent only"]
    table(names, q, 192, g)
    print("  mean finish: intact", intact.mean().round(), "relabeled everywhere, recurrent only", align.mean(0).round())
    d = abs(align[:, 0] - intact)
    print(f"  relabeled everywhere against intact on the same data: r = {np.corrcoef(align[:, 0], intact)[0, 1]:.3f}, median gap {np.median(d):.0f}")
    print("CPU seconds", round(sum(float(z["cpu"]) for z in (*Z, *S))))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
