"""Read a family's later accuracy from its raw weights at 2,048. Every score is on held-out twins."""
import sys
from pathlib import Path

import numpy as np

PARTS = {"input": slice(0, 16), "recurrent": slice(16, 272), "output": slice(272, 432)}
LAMS = 10.0 ** np.arange(-4, 4)


def load(d, j):
    Z = [np.load(Path(d) / f"family-{j}-{b}.npz") for b in range(16)]
    return np.concatenate([z["states"] for z in Z]).astype(float), np.concatenate([z["acc"] for z in Z])


def late(acc):
    """Mean over the checks from 12,288 to 16,384."""
    return acc[:, 19:28].mean(1)


def solve(X, y, lams=LAMS):
    """Ridge coefficients for every penalty, relative to the mean coordinate variance."""
    m, c = X.mean(0), y.mean()
    u, s, v = np.linalg.svd(X - m, full_matrices=False)
    k = (s ** 2).sum() / len(s)
    return m, c, np.stack([v.T @ (s / (s ** 2 + l * k) * (u.T @ (y - c))) for l in lams])


def fit(X, y):
    """Choose the penalty by five inner folds, then use every row given."""
    f, err = np.arange(len(y)) % 5, 0
    for k in range(5):
        m, c, B = solve(X[f != k], y[f != k])
        err = err + ((c + (X[f == k] - m) @ B.T - y[f == k][:, None]) ** 2).sum(0)
    m, c, B = solve(X, y)
    return m, c, B[int(np.argmin(err))]


def held(X, y, folds=8):
    f, p = np.arange(len(y)) % folds, np.empty(len(y))
    for k in range(folds):
        m, c, b = fit(X[f != k], y[f != k])
        p[f == k] = c + (X[f == k] - m) @ b
    return p


def r2(y, p, k=slice(None)):
    return 1 - ((y[k] - p[k]) ** 2).sum() / ((y[k] - y[k].mean()) ** 2).sum()


def main(d):
    g = np.random.default_rng(5743000)
    for j in map(int, sys.argv[2:]):
        S, acc = load(d, j)
        W, y = S[:, 0], late(acc)
        t = acc[:, 0]
        print(f"# Start {5724000 + j}: later accuracy {y.mean():.3f}, sd {y.std():.3f}, range {y.min():.3f} to {y.max():.3f}")
        p = held(W, y)
        ci = np.percentile([r2(y, p, g.integers(0, 512, 512)) for _ in range(4000)], [2.5, 97.5])
        print(f"  all 432 weights         {r2(y, p):.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
        for n, s in PARTS.items():
            print(f"  {n + ' weights only':23s} {r2(y, held(W[:, s], y)):.3f}")
        print(f"  accuracy at 2,560       {r2(y, held(t[:, None], y)):.3f}")
        print(f"  shuffled outcomes       {r2(q := g.permutation(y), held(W, q)):.3f}")
        print("  twins used for fitting: " + ", ".join(f"{n} {r2(y[-128:], (lambda a: a[1] + (W[-128:] - a[0]) @ a[2])(fit(W[:n], y[:n]))):.3f}" for n in (48, 96, 192, 384)))


if __name__ == "__main__":
    main(sys.argv[1])
