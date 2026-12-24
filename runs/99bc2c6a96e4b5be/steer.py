"""Nudge unseen twins along the frozen direction, or along random natural ones, and train them on a new future."""
import sys
from pathlib import Path

import numpy as np

from family import curves, grow
from read import fit, late, load


def directions(W, y, g, count):
    """Change in weights that accompanies one standard deviation of the fitted reading, and random ones of equal length."""
    m, _, b = fit(W, y)
    X = W - m
    z = X @ b
    d = X.T @ z / len(z) / z.std()
    r = X.T @ g.standard_normal((len(X), count))
    return d, r.T / np.linalg.norm(r, axis=0)[:, None] * np.linalg.norm(d)


def main(fam, j, k, out):
    S, acc = load(fam, j)
    d, rand = directions(S[:, 0], late(acc), np.random.default_rng([5744000 + j, k]), 1)
    u = grow(j, 1000 + k)
    moved = [u.copy() for _ in range(5)]
    for v, step in zip(moved[1:], (2 * d, -2 * d, 2 * rand[0], -2 * rand[0]), strict=True):
        v[0] += step.astype("f")
    np.savez(Path(out) / f"steer-{j}-{k}.npz", acc=curves(moved, j, 1), size=np.linalg.norm(d) / np.linalg.norm(u[0]))


if __name__ == "__main__":
    for k in sys.argv[4:]:
        main(sys.argv[1], int(sys.argv[2]), int(k), sys.argv[3])
